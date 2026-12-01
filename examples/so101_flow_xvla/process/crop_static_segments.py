"""
LeRobot v3.0 数据集「静止段裁剪」脚本
==========================================================================

职责
----
读取一个 LeRobot v3.0 数据集, 逐 episode 找出「画面和机器人状态都没有变化」的
连续帧区间 (静止段), 主要针对每个 episode 的 **开头与结尾** 冗余等待, 把它们裁掉,
并写出两个新数据集 + 一份裁剪日志:

    1. <output>/<name>_trimmed  裁剪后的数据集 (去掉静止段, 保留有效动作)
    2. <output>/<name>_removed  被裁掉的片段 (每个静止段独立成一个 episode)
    3. <output>/<name>_trim_log.json  详细的裁剪日志

三个产物都是 LeRobot v3.0 格式 (parquet + mp4 + meta), 可直接用 LeRobotDataset 加载,
方便你直观查看被裁掉的视频与状态数据。

「静止」如何判定
----------------
相邻两帧 (i, i+1) 被视为 "静止对", 当且仅当:

    * 机器人状态静止: 6 个关节的最大绝对变化 max_j |state[i+1,j] - state[i,j]| < 阈值
    * (可选) 画面静止: 每个相机相邻帧的平均灰度差 < 阈值, 且所有相机都满足
                      (取所有相机的最大灰度差参与比较)

默认开启 --state-only: **只要机器人状态静止就判为静止并裁掉**, 忽略画面变化;
若希望画面也静止才算静止, 用 --no-state-only 关闭。

一段连续的静止对 (p..q) 对应一段 "冻结帧块" [p, q+1] (含两端), 这就是可裁剪区间。
按位置分为三类: start (开头) / internal (中间) / end (结尾)。

阈值模式 (--mode)
-----------------
    absolute (默认)  固定物理阈值, 判断 "物理上是否真的停住了", 跨 episode 可比:
                     --state-thresh 0.3  --image-thresh 2.5
    relative         相对该 episode 自身的变化幅度, 自适应不同动作大小:
                     阈值 = --rel-coef × 该 episode 的平均逐帧变化值 (默认 0.1)
    both             两种判据同时满足才算静止 (最严格, 最保守)

阈值为何不是 0.05 / 0.5
------------------------
实测本数据集 (pickup_demo) 的停机噪声底:
  * 机械臂停车时关节逐帧抖动约 0.09–0.18 度 (舵机量化/回差),
  * 画面静止时相邻帧平均灰度差约 0.5–2.0 (0–255 灰阶, 含编码噪声),
而真正运动时关节变化 > 1、灰度差 > 3。因此 0.05 度 / 0.5 灰阶 低于噪声底,
会把所有静止帧误判为"有变化", 几乎检不出静止段; 采用 0.3 / 2.5 可稳定分离
"真静止" 与 "真运动"。

默认只裁剪首尾; 中间静止段需要显式加 --trim-internal。
默认要求连续静止 ≥ 0.2 秒 (--min-static-frames, 30fps 即 6 帧) 才裁剪。

用法
----
    # 先干跑一遍 (只分析 + 出 log, 不写数据集, 用来校准阈值)
    python crop_static_segments.py --no-write

    # 正式裁剪 (默认绝对阈值, 只裁首尾)
    python crop_static_segments.py

    # 同时裁剪中间静止段, 输出到自定义目录
    python crop_static_segments.py --trim-internal -o D:\\out

    # 相对阈值模式
    python crop_static_segments.py --mode relative --rel-coef 0.1

数据集根目录默认取 DEFAULT_DATASET, 输出默认写到本脚本同级的 output/ 下。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

try:
    import av  # PyAV: 解码 mp4
except ImportError:  # pragma: no cover
    print("需要 PyAV: pip install av", file=sys.stderr)
    raise


# ==========================================================================
# 一、可调参数
# ==========================================================================
# 默认数据集根目录 (LeRobot v3.0)
DEFAULT_DATASET = str(Path(__file__).resolve().parent.parent / "record" / "datasets" / "pickup_demo")

# 分析用的灰度缩放比例 (与 compute_video_features.py 保持一致)。
# 逐帧灰度差在半分辨率上计算, 提速且几乎不影响结果。
ANALYSIS_SCALE = 0.5

# LeRobot 自动管理的字段 (不放进我们自己构造的 features, 由框架补全)
DEFAULT_FEATURE_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}

# 静止段的三种位置
KIND_START = "start"        # 开头静止段
KIND_END = "end"            # 结尾静止段
KIND_INTERNAL = "internal"  # 中间静止段 (需 --trim-internal)


# ==========================================================================
# 二、读取数据集元信息
# ==========================================================================
def load_info(dataset_root: Path) -> dict:
    """读取 meta/info.json (fps / features / 路径模板等)。"""
    with open(dataset_root / "meta" / "info.json", "r", encoding="utf-8") as f:
        return json.load(f)


def get_video_keys(info: dict) -> list[str]:
    """从 features 中筛出所有 dtype 为 video 的相机键。"""
    return [k for k, v in info["features"].items() if v.get("dtype") == "video"]


def load_episodes(dataset_root: Path) -> list[dict]:
    """
    读取所有 meta/episodes/**/*.parquet, 返回每个 episode 的元信息。
    关键字段: episode_index / length / tasks, data/chunk_index|file_index,
    以及各相机的 videos/<key>/chunk_index|file_index|from_timestamp|to_timestamp。
    """
    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"未找到 episodes 元数据: {dataset_root / 'meta' / 'episodes'}")
    episodes: list[dict] = []
    for ef in ep_files:
        for row in pq.read_table(ef).to_pylist():
            episodes.append(row)
    episodes.sort(key=lambda r: int(r["episode_index"]))
    return episodes


# ==========================================================================
# 三、读取每个 episode 的状态 / 动作序列
# ==========================================================================
def load_episode_arrays(dataset_root: Path, info: dict, episodes: list[dict],
                        progress) -> dict[int, dict]:
    """
    返回 {episode_index: {"state":(N,6), "action":(N,6), "task":str, "length":int}}。
    按 (data/chunk_index, data/file_index) 分组, 同一个 parquet 只读一次。
    """
    data_tpl = info["data_path"]
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for ep in episodes:
        ci, fi = ep.get("data/chunk_index"), ep.get("data/file_index")
        if ci is None or fi is None:
            continue
        groups[(int(ci), int(fi))].append(ep)

    out: dict[int, dict] = {}
    for (ci, fi) in sorted(groups.keys()):
        rel = Path(data_tpl.format(chunk_index=ci, file_index=fi))
        data_file = dataset_root / rel
        if not data_file.exists():
            raise FileNotFoundError(f"数据文件不存在: {data_file}")
        progress(f"  读取状态 {rel} ({len(groups[(ci, fi)])} episodes)")
        table = pq.read_table(
            data_file, columns=["observation.state", "action", "episode_index"]
        )
        states = np.asarray(table["observation.state"].to_numpy(zero_copy_only=False).tolist(),
                            dtype=np.float64)
        actions = np.asarray(table["action"].to_numpy(zero_copy_only=False).tolist(),
                             dtype=np.float64)
        ep_all = np.asarray(table["episode_index"].to_numpy(zero_copy_only=False), dtype=np.int64)

        for ep in groups[(ci, fi)]:
            ei = int(ep["episode_index"])
            mask = ep_all == ei
            tasks = ep.get("tasks")
            task = tasks[0] if isinstance(tasks, list) and tasks else tasks
            out[ei] = {
                "state": states[mask],
                "action": actions[mask],
                "task": task,
                "length": int(ep["length"]),
            }
    return out


# ==========================================================================
# 四、逐帧画面变化量 (灰度帧间差)
# ==========================================================================
def compute_image_diffs(dataset_root: Path, info: dict, video_keys: list[str],
                        episodes: list[dict], analysis_scale: float,
                        progress) -> dict[int, np.ndarray]:
    """
    返回 {episode_index: image_diff} , image_diff 长度 N-1, image_diff[i] 为
    第 i 帧与第 i+1 帧的 **所有相机中最大的** 平均灰度差 (画面都没变化才算是静止,
    所以取最大)。无相机数据的帧记为 inf (视为未知 -> 不判为静止)。

    与 compute_video_features.py 相同: 每个 mp4 只解码一次, 再按时间戳把帧
    分派给各 episode。半分辨率灰度图用于提速。
    """
    fps = float(info["fps"])
    tol = 0.5 / fps
    video_tpl = info["video_path"]

    result: dict[int, np.ndarray] = {}
    for ep in episodes:
        n = int(ep["length"])
        result[int(ep["episode_index"])] = np.full(max(n - 1, 0), -np.inf, dtype=np.float64)

    for vk in video_keys:
        tpl = video_tpl.replace("{video_key}", vk)
        groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for ep in episodes:
            ci, fi = ep.get(f"videos/{vk}/chunk_index"), ep.get(f"videos/{vk}/file_index")
            if ci is None or fi is None:
                continue
            groups[(int(ci), int(fi))].append(ep)

        for (ci, fi) in sorted(groups.keys()):
            eps = sorted(groups[(ci, fi)], key=lambda e: float(e[f"videos/{vk}/from_timestamp"]))
            segs = []
            for ep in eps:
                segs.append({
                    "from": float(ep[f"videos/{vk}/from_timestamp"]),
                    "to": float(ep[f"videos/{vk}/to_timestamp"]),
                    "idx": int(ep["episode_index"]),
                    "prev": None,
                    "k": 0,  # 已经接收到的帧数, 用作该 episode 内的帧下标
                })
            rel = Path(tpl.format(chunk_index=ci, file_index=fi))
            video_file = dataset_root / rel
            if not video_file.exists():
                progress(f"  [警告] 视频缺失, 跳过: {video_file}")
                continue

            progress(f"  解码画面 {rel} ({len(eps)} episodes)")
            container = av.open(str(video_file))
            stream = container.streams.video[0]
            try:
                stream.thread_type = "AUTO"
            except Exception:
                pass
            time_base = float(stream.time_base) if stream.time_base else 1.0 / fps
            idx = 0
            try:
                for frame in container.decode(stream):
                    t = frame.time
                    if t is None:
                        t = float(frame.pts * time_base) if frame.pts is not None else None
                    if t is None:
                        continue
                    while idx < len(segs) and t >= segs[idx]["to"] - tol:
                        idx += 1
                    if idx >= len(segs):
                        break
                    seg = segs[idx]
                    if t < seg["from"] - tol:
                        continue
                    try:
                        gray = frame.to_ndarray(format="gray")
                        if analysis_scale != 1.0:
                            gray = cv2.resize(gray, None, fx=analysis_scale, fy=analysis_scale,
                                              interpolation=cv2.INTER_AREA)
                    except Exception:
                        continue
                    if seg["prev"] is not None:
                        d = float(cv2.absdiff(gray, seg["prev"]).mean())
                        arr = result[seg["idx"]]
                        k = seg["k"]
                        if 0 <= k - 1 < len(arr):
                            arr[k - 1] = max(arr[k - 1], d)  # 取所有相机的最大差
                    seg["prev"] = gray
                    seg["k"] += 1
            finally:
                container.close()

    # 仍未收到的帧差 (-inf) 视为未知, 记为 inf (不判静止)
    for arr in result.values():
        arr[~np.isfinite(arr)] = np.inf
    return result


# ==========================================================================
# 五、静止判定与区间切分
# ==========================================================================
def compute_pair_static(state_diffs: np.ndarray, image_diffs: np.ndarray, mode: str,
                        state_thresh: float, image_thresh: float,
                        rel_coef: float, state_only: bool = False) -> tuple[np.ndarray, dict]:
    """
    返回 (static_pairs, thresholds_used)。
    static_pairs[i] = True 表示第 i 帧与第 i+1 帧被判定为静止。

    state_only=True 时只要求机器人状态静止, 忽略画面变化 (只要机器人动作停住即判为静止)。
    """
    thr = {"mode": mode, "state_only": state_only}

    def abs_ok():
        ok = state_diffs < state_thresh
        if not state_only:
            ok = ok & (image_diffs < image_thresh)
        return ok

    if mode == "absolute":
        static = abs_ok()
        thr["state"] = state_thresh
        if not state_only:
            thr["image"] = image_thresh
    else:
        # 相对阈值: 以该 episode 自身的平均逐帧变化为基准
        s_finite = state_diffs[np.isfinite(state_diffs)]
        i_finite = image_diffs[np.isfinite(image_diffs)]
        s_ref = float(s_finite.mean()) if s_finite.size else 0.0
        i_ref = float(i_finite.mean()) if i_finite.size else 0.0
        s_rel, i_rel = rel_coef * s_ref, rel_coef * i_ref
        rel_ok = state_diffs < s_rel
        if not state_only:
            rel_ok = rel_ok & (image_diffs < i_rel)
        thr.update({"state": s_rel, "image": i_rel, "rel_coef": rel_coef,
                    "state_ref_mean": round(s_ref, 6), "image_ref_mean": round(i_ref, 6)})
        static = rel_ok & abs_ok() if mode == "both" else rel_ok
        if mode == "both":
            thr["abs_state"] = state_thresh
            thr["abs_image"] = image_thresh
    return static, thr


def find_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """找出布尔数组里所有连续 True 的区间, 返回 [(start, end_inclusive), ...]。"""
    runs: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def find_removable(pair_static: np.ndarray, n_frames: int, trim_start: bool, trim_end: bool,
                   trim_internal: bool, min_static_frames: int,
                   min_keep_frames: int, boundary_tol: int = 0) -> tuple[list[tuple[int, int, str]], str | None]:
    """
    把静止对转换为可裁剪的帧区间 [(start, end_exclusive, kind), ...]。
    连续静止对 [p..q] => 冻结帧块 [p, q+1] (含两端) => 区间 [p, q+2)。

    首尾判定使用容差 boundary_tol: 静止段起点距 0 在 boundary_tol 帧内即视为「开头段」
    (并把裁剪起点扩到 0), 终点距末尾在 boundary_tol 帧内即视为「结尾段」(并把裁剪终点
    扩到末尾)。这样录制起始/结束时的那几帧抖动不会导致整段静止被误判为「中间段」。
    过滤条件: 类型开关 / 最短长度 / 至少保留 min_keep_frames 帧。
    返回 (removable, skip_reason)。若不做任何裁剪, skip_reason 说明原因。
    """
    if n_frames < 2 or pair_static.size == 0:
        return [], None  # 太短, 无从裁剪, 不算异常

    last_pair = n_frames - 2
    raw: list[tuple[int, int, str]] = []
    for (p, q) in find_true_runs(pair_static):
        if p <= boundary_tol:
            kind = KIND_START
        elif q >= last_pair - boundary_tol:
            kind = KIND_END
        else:
            kind = KIND_INTERNAL
        if kind == KIND_START and not trim_start:
            continue
        if kind == KIND_END and not trim_end:
            continue
        if kind == KIND_INTERNAL and not trim_internal:
            continue
        start = 0 if kind == KIND_START else p    # 开头段: 连同前面几帧抖动一起裁掉
        end = n_frames if kind == KIND_END else q + 2  # 结尾段: 裁到末尾
        end = min(end, n_frames)
        if end - start < min_static_frames:
            continue
        raw.append((start, end, kind))

    if not raw:
        return [], None

    # 合并重叠/相邻区间, 避免重复计算与碎片
    raw.sort(key=lambda r: r[0])
    removable: list[tuple[int, int, str]] = []
    for s, e, k in raw:
        if removable and s <= removable[-1][1]:
            ps, pe, pk = removable[-1]
            removable[-1] = (ps, max(pe, e), pk)
        else:
            removable.append((s, e, k))

    total_keep = n_frames - sum(e - s for s, e, _ in removable)
    if total_keep < min_keep_frames or total_keep < 1:
        return [], f"裁剪后仅剩 {total_keep} 帧 (< min_keep_frames={min_keep_frames}), 放弃裁剪"
    return removable, None


def complement_ranges(n_frames: int, removable: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    """求 removable 在 [0, n_frames) 内的补集区间 (即保留段)。"""
    keeps: list[tuple[int, int]] = []
    cur = 0
    for (s, e, _) in sorted(removable, key=lambda r: r[0]):
        if s > cur:
            keeps.append((cur, s))
        cur = max(cur, e)
    if cur < n_frames:
        keeps.append((cur, n_frames))
    return keeps


# ==========================================================================
# 六、按区间读取某相机的连续帧 (用于写出)
# ==========================================================================
class SegmentReader:
    """
    逐帧读取某 episode 在某个相机 mp4 中的连续画面 (RGB uint8, HWC)。
    先 seek 到该 episode 起点, 再按时间戳跳过前置帧、到达终点时停止。
    每次 next() 返回一帧, 内存占用 O(1)。
    """

    def __init__(self, video_file: Path, from_ts: float, to_ts: float, n_frames: int, fps: float):
        self.container = av.open(str(video_file))
        self.stream = self.container.streams.video[0]
        try:
            self.stream.thread_type = "AUTO"
        except Exception:
            pass
        self.tb = float(self.stream.time_base) if self.stream.time_base else 1.0 / fps
        self.from_ts = from_ts
        self.to_ts = to_ts
        self.n = n_frames
        self.tol = 0.5 / fps
        try:
            self.container.seek(int(round(from_ts / self.tb)), stream=self.stream)
        except Exception:
            pass  # seek 失败则从头解码, 由时间戳过滤保证正确
        self.iter = self.container.decode(self.stream)
        self.count = 0

    def next(self) -> np.ndarray:
        if self.count >= self.n:
            raise StopIteration
        for frame in self.iter:
            t = frame.time
            if t is None:
                t = float(frame.pts * self.tb) if frame.pts is not None else None
            if t is None:
                continue
            if t < self.from_ts - self.tol:
                continue
            if t >= self.to_ts - self.tol:
                raise StopIteration
            self.count += 1
            return frame.to_ndarray(format="rgb24")
        raise StopIteration

    def close(self) -> None:
        try:
            self.container.close()
        except Exception:
            pass


# ==========================================================================
# 七、写出数据集
# ==========================================================================
def build_output_features(info: dict) -> dict:
    """从源 features 里剔除 LeRobot 自动字段, 得到写新数据集时需传入的 features。"""
    feats: dict = {}
    for k, v in info["features"].items():
        if k in DEFAULT_FEATURE_KEYS:
            continue
        f = dict(v)
        if "shape" in f:
            f["shape"] = tuple(f["shape"])  # validate_features 用 tuple 比较
        feats[k] = f
    return feats


def rmtree_retry(root: Path, attempts: int = 5, delay: float = 1.0) -> None:
    """Windows 上删除目录: 文件可能被其他进程 (资源管理器/杀毒/残留句柄)
    短暂占用而报 WinError 32, 这里重试几次。"""
    for i in range(attempts):
        try:
            shutil.rmtree(root)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def make_dataset(out_dir: Path, name: str, features: dict, info: dict,
                 video_keys: list[str], overwrite: bool):
    """创建一个写模式的 LeRobotDataset, 输出到 <out_dir>/<name>。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = out_dir / name
    if root.exists():
        if overwrite:
            rmtree_retry(root)
        else:
            raise FileExistsError(f"输出目录已存在 (用 --overwrite 覆盖): {root}")
    return LeRobotDataset.create(
        repo_id=f"local/{name}",
        fps=int(info["fps"]),
        features=features,
        root=root,
        robot_type=info.get("robot_type"),
        use_videos=bool(video_keys),
    )


# ==========================================================================
# 八、主流程
# ==========================================================================
def main():
    default_out = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(description="LeRobot v3.0 数据集静止段裁剪")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="源数据集根目录 (LeRobot v3.0)")
    parser.add_argument("-o", "--output-dir", default=str(default_out),
                        help=f"输出目录 (默认 {default_out})")
    parser.add_argument("--mode", choices=["absolute", "relative", "both"], default="absolute",
                        help="静止判定模式 (默认 absolute)")
    parser.add_argument("--state-only", action=argparse.BooleanOptionalAction, default=True,
                        help="只要机器人状态静止就判定为静止并裁掉 (忽略画面变化), 默认开启; "
                             "用 --no-state-only 恢复为要求画面也静止")
    parser.add_argument("--state-thresh", type=float, default=0.3,
                        help="绝对模式: 关节最大逐帧变化阈值 (默认 0.3)")
    parser.add_argument("--image-thresh", type=float, default=2.5,
                        help="绝对模式: 平均灰度帧间差阈值 (默认 2.5)")
    parser.add_argument("--rel-coef", type=float, default=0.1,
                        help="相对模式: 阈值 = 系数 × 该 episode 平均逐帧变化值 (默认 0.1)")
    parser.add_argument("--min-static-frames", type=int, default=6,
                        help="静止段至少多少帧才裁剪, 30fps 下 6 帧≈0.2 秒 (默认 6)")
    parser.add_argument("--min-keep-frames", type=int, default=10,
                        help="裁剪后每个 episode 至少保留多少帧 (默认 10)")
    parser.add_argument("--boundary-tol-sec", type=float, default=0.5,
                        help="首尾静止段判定的容差秒数: 静止段距开头/结尾在此范围内即视为"
                             "开头/结尾段 (默认 0.5)。用于兼容录制起始的抖动帧")
    parser.add_argument("--trim-start", action=argparse.BooleanOptionalAction, default=True,
                        help="裁剪开头静止段 (默认开启)")
    parser.add_argument("--trim-end", action=argparse.BooleanOptionalAction, default=True,
                        help="裁剪结尾静止段 (默认开启)")
    parser.add_argument("--trim-internal", action=argparse.BooleanOptionalAction, default=False,
                        help="是否也裁剪中间静止段 (默认关闭)")
    parser.add_argument("--analysis-scale", type=float, default=ANALYSIS_SCALE,
                        help=f"画面分析缩放比例 (默认 {ANALYSIS_SCALE})")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 个 episode (0 = 全部, 便于测试)")
    parser.add_argument("--no-write", action="store_true",
                        help="只分析并输出 log, 不写数据集 (干跑)")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出数据集目录已存在时覆盖")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists():
        print(f"数据集目录不存在: {dataset_root}", file=sys.stderr)
        sys.exit(1)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = dataset_root.name  # 例如 pickup_demo

    def progress(msg: str):
        print(msg, flush=True)

    t0 = time.time()
    progress(f"源数据集: {dataset_root}")
    info = load_info(dataset_root)
    fps = float(info["fps"])
    video_keys = get_video_keys(info)
    episodes = load_episodes(dataset_root)
    if args.limit and args.limit > 0:
        episodes = episodes[: args.limit]
    progress(f"fps={fps}, 相机={video_keys}, 待处理 episode={len(episodes)}")

    arrays = load_episode_arrays(dataset_root, info, episodes, progress)
    progress("分析画面帧间差 (解码灰度视频)...")
    image_diffs = compute_image_diffs(dataset_root, info, video_keys, episodes,
                                      args.analysis_scale, progress)

    # ---- 逐 episode 检测静止段, 汇总区间 ----
    progress("检测静止段...")
    boundary_tol = max(0, int(round(args.boundary_tol_sec * fps)))
    ep_plan: list[dict] = []       # 每个 episode 的裁剪方案
    total_keep = total_rem = 0
    n_ep_with_trim = 0
    for ep in episodes:
        ei = int(ep["episode_index"])
        rec = arrays[ei]
        n = rec["length"]
        state, action, task = rec["state"], rec["action"], rec["task"]

        state_diffs = (np.abs(np.diff(state, axis=0)).max(axis=1)
                       if n >= 2 else np.zeros(0, dtype=np.float64))
        image_diff = image_diffs.get(ei, np.zeros(0, dtype=np.float64))

        pair_static, thr_used = compute_pair_static(
            state_diffs, image_diff, args.mode,
            args.state_thresh, args.image_thresh, args.rel_coef, args.state_only)

        removable, skip_reason = find_removable(
            pair_static, n, args.trim_start, args.trim_end, args.trim_internal,
            args.min_static_frames, args.min_keep_frames, boundary_tol)
        keeps = complement_ranges(n, removable)

        kept_frames = sum(e - s for s, e in keeps)
        rem_frames = sum(e - s for s, e, _ in removable)
        if removable:
            n_ep_with_trim += 1
        total_keep += kept_frames
        total_rem += rem_frames

        # 每个裁剪段的诊断信息 (均值变化量, 便于人工复核)
        rem_detail = []
        for (s, e, kind) in removable:
            sd = state_diffs[s:e - 1] if e - 1 <= len(state_diffs) else state_diffs[s:]
            idd = image_diff[s:e - 1] if e - 1 <= len(image_diff) else image_diff[s:]
            rem_detail.append({
                "start": s, "end": e, "frames": e - s, "kind": kind,
                "mean_state_diff": round(float(sd.mean()), 5) if sd.size else None,
                "mean_image_diff": round(float(idd[np.isfinite(idd)].mean()), 5)
                if np.isfinite(idd).any() else None,
            })

        ep_plan.append({
            "episode_index": ei, "task": task, "length": n,
            "kept_segments": [{"start": s, "end": e, "frames": e - s} for s, e in keeps],
            "removed_segments": rem_detail,
            "thresholds_used": thr_used,
            "skip_reason": skip_reason,
        })

        mark = "裁" if removable else "  "
        extra = f" ({skip_reason})" if skip_reason else ""
        progress(f"  [{mark}] ep={ei:<3} 帧 {n:<4} 保留 {kept_frames:<4} 裁掉 {rem_frames:<4}"
                 f"{extra}")

    progress("-" * 60)
    progress(f"检测完成: 有裁剪的 episode={n_ep_with_trim}/{len(episodes)}, "
             f"保留帧={total_keep}, 裁掉帧={total_rem}")

    outputs_info = {"trimmed": None, "removed": None}

    # ---- 正式写出 ----
    if not args.no_write:
        features = build_output_features(info)
        trimmed_name = f"{base_name}_trimmed"
        removed_name = f"{base_name}_removed"
        progress(f"创建输出数据集: {out_dir / trimmed_name}")
        progress(f"创建输出数据集: {out_dir / removed_name}")
        trimmed_ds = make_dataset(out_dir, trimmed_name, features, info, video_keys, args.overwrite)
        removed_ds = make_dataset(out_dir, removed_name, features, info, video_keys, args.overwrite)

        ep_meta = {int(e["episode_index"]): e for e in episodes}
        video_tpl = info["video_path"]

        for plan in ep_plan:
            ei = plan["episode_index"]
            rec = arrays[ei]
            n = rec["length"]
            state, action, task = rec["state"], rec["action"], rec["task"]
            ep = ep_meta[ei]

            # 逐帧目标: dest 0=保留(trimmed), 1=裁掉(removed); seg_id 段编号
            dest = np.zeros(n, dtype=np.int8)
            seg_id = np.zeros(n, dtype=np.int32)
            for sid, seg in enumerate(plan["kept_segments"]):
                seg_id[seg["start"]:seg["end"]] = sid
            for sid, seg in enumerate(plan["removed_segments"]):
                seg_id[seg["start"]:seg["end"]] = sid
                dest[seg["start"]:seg["end"]] = 1

            if n == 0:
                continue

            # 为每个相机建立 episode 内的连续帧读取器
            readers: dict[str, SegmentReader] = {}
            ok = True
            for vk in video_keys:
                ci = ep.get(f"videos/{vk}/chunk_index")
                fi = ep.get(f"videos/{vk}/file_index")
                if ci is None or fi is None:
                    continue
                rel = Path(video_tpl.replace("{video_key}", vk).format(chunk_index=int(ci),
                                                                       file_index=int(fi)))
                readers[vk] = SegmentReader(
                    dataset_root / rel,
                    float(ep[f"videos/{vk}/from_timestamp"]),
                    float(ep[f"videos/{vk}/to_timestamp"]),
                    n, fps)

            prev = None  # (dest, seg_id) 上一个已写入的段
            try:
                for i in range(n):
                    rgb = {}
                    for vk in video_keys:
                        if vk in readers:
                            rgb[vk] = readers[vk].next()
                    d, sid = int(dest[i]), int(seg_id[i])
                    if prev is not None and (d, sid) != prev:
                        prev_ds = trimmed_ds if prev[0] == 0 else removed_ds
                        if prev_ds.has_pending_frames():
                            prev_ds.save_episode(parallel_encoding=False)
                    frame = {
                        "task": task,
                        "observation.state": np.asarray(state[i], dtype=np.float32),
                        "action": np.asarray(action[i], dtype=np.float32),
                    }
                    for vk, img in rgb.items():
                        frame[vk] = img
                    ds = trimmed_ds if d == 0 else removed_ds
                    ds.add_frame(frame)
                    prev = (d, sid)
                if prev is not None:
                    prev_ds = trimmed_ds if prev[0] == 0 else removed_ds
                    if prev_ds.has_pending_frames():
                        prev_ds.save_episode(parallel_encoding=False)
            except StopIteration:
                ok = False
                progress(f"  [错误] ep={ei} 视频帧数不足 (预期 {n}), 放弃该 episode 未保存的段")
                # 丢弃两个数据集里尚未保存的缓冲, 避免脏数据
                for ds in (trimmed_ds, removed_ds):
                    if ds.has_pending_frames():
                        ds.clear_episode_buffer()
            except Exception as e:  # noqa: BLE001
                ok = False
                progress(f"  [错误] ep={ei} 写入失败: {e}")
                for ds in (trimmed_ds, removed_ds):
                    if ds.has_pending_frames():
                        ds.clear_episode_buffer()
            finally:
                for r in readers.values():
                    r.close()
            plan["write_ok"] = ok

        trimmed_ds.finalize()
        removed_ds.finalize()
        outputs_info["trimmed"] = str(out_dir / trimmed_name)
        outputs_info["removed"] = str(out_dir / removed_name)
        outputs_info["trimmed_episodes"] = trimmed_ds.meta.total_episodes
        outputs_info["trimmed_frames"] = trimmed_ds.meta.total_frames
        outputs_info["removed_episodes"] = removed_ds.meta.total_episodes
        outputs_info["removed_frames"] = removed_ds.meta.total_frames
        progress(f"裁剪后数据集: {trimmed_ds.meta.total_episodes} episodes, "
                 f"{trimmed_ds.meta.total_frames} 帧 -> {outputs_info['trimmed']}")
        progress(f"被裁数据集  : {removed_ds.meta.total_episodes} episodes, "
                 f"{removed_ds.meta.total_frames} 帧 -> {outputs_info['removed']}")

    # ---- 写日志 ----
    log = {
        "source_dataset": str(dataset_root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "video_keys": video_keys,
        "parameters": {
            "mode": args.mode,
            "state_only": args.state_only,
            "state_thresh": args.state_thresh,
            "image_thresh": args.image_thresh,
            "rel_coef": args.rel_coef,
            "min_static_frames": args.min_static_frames,
            "min_keep_frames": args.min_keep_frames,
            "trim_start": args.trim_start,
            "trim_end": args.trim_end,
            "trim_internal": args.trim_internal,
            "analysis_scale": args.analysis_scale,
            "dry_run": args.no_write,
        },
        "summary": {
            "source_episodes": len(episodes),
            "source_frames": int(sum(rec["length"] for rec in arrays.values())) if not args.limit else total_keep + total_rem,
            "episodes_with_trim": n_ep_with_trim,
            "kept_frames_total": total_keep,
            "removed_frames_total": total_rem,
        },
        "outputs": outputs_info,
        "episodes": ep_plan,
    }
    log_path = out_dir / f"{base_name}_trim_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    progress("-" * 60)
    progress(f"完成, 用时 {time.time() - t0:.1f}s")
    progress(f"裁剪日志: {log_path}")


if __name__ == "__main__":
    main()
