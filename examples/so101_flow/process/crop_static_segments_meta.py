"""
LeRobot v3.0 数据集「静止段裁剪」——仅重写元数据版 (快速)
==========================================================================

与 crop_static_segments.py 的区别
---------------------------------
crop_static_segments.py 用 LeRobotDataset.create + add_frame + save_episode
**逐帧重新编码视频**, 一个数据集要跑很久。

本脚本 **不重新编码任何视频**: 它直接复用源数据集的 mp4 (硬链接 / 复制),
只重写 data parquet 与 meta/* 元数据, 因此速度极快 (通常几秒)。

可行性依据: LeRobot v3.0 读取视频时, 帧时间 = episode 的
`videos/<key>/from_timestamp + 局部时间戳`, 而局部时间戳 = frame_index/fps。
因此把同一个 mp4 的一段子区间「当成」一个新 episode, 只要改
`from_timestamp` / `to_timestamp` / `length` / `dataset_from_index` 即可,
视频无需改动。

本脚本 **不依赖 crop_static_segments.py**: 静止检测逻辑 (状态/画面判定、
区间切分) 已内联在下方, 可独立运行。

产物 (与 crop_static_segments.py 一致):
    1. <output>/<name>_trimmed  裁剪后的数据集 (去掉静止段)
    2. <output>/<name>_removed  被裁掉的片段 (每个静止段独立成一个 episode)
    3. <output>/<name>_trim_log.json  裁剪日志

用法
----
    # 校准阈值: 只分析, 不写数据集
    python crop_static_segments_meta.py --no-write

    # 正式生成
    python crop_static_segments_meta.py

    # 输出到 D:\\out, 视频用复制而不是硬链接 (跨盘时)
    python crop_static_segments_meta.py -o D:\\out --video-mode copy
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import av  # PyAV: 仅在需要画面分析 (--no-state-only) 时用到
except ImportError:  # pragma: no cover
    av = None

from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats  # noqa: E402
from lerobot.datasets.io_utils import (  # noqa: E402
    load_stats,
    write_stats,
    write_table_one_row_group_per_episode,
)

# ==========================================================================
# 一、常量
# ==========================================================================
# 默认数据集根目录 (LeRobot v3.0)
DEFAULT_DATASET = str(Path(__file__).resolve().parent.parent / "record" / "datasets" / "tape_to_shelf")

# 分析用的灰度缩放比例 (逐帧灰度差在半分辨率上计算, 提速且几乎不影响结果)
ANALYSIS_SCALE = 0.5

# 静止段的三种位置
KIND_START = "start"        # 开头静止段
KIND_END = "end"            # 结尾静止段
KIND_INTERNAL = "internal"  # 中间静止段 (需 --trim-internal)

# 每个统计子键 (与源 episodes parquet 一致)
STAT_KEYS = ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]

# LeRobot 自动管理的字段 (不是真实的 observation/action 特征)
AUTO_FEATURE_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


# ==========================================================================
# 二、读取数据集元信息 / 状态序列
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
# 三、逐帧画面变化量 (灰度帧间差)
# ==========================================================================
def compute_image_diffs(dataset_root: Path, info: dict, video_keys: list[str],
                        episodes: list[dict], analysis_scale: float,
                        progress) -> dict[int, np.ndarray]:
    """
    返回 {episode_index: image_diff} , image_diff 长度 N-1, image_diff[i] 为
    第 i 帧与第 i+1 帧的 **所有相机中最大的** 平均灰度差 (画面都没变化才算是静止,
    所以取最大)。无相机数据的帧记为 inf (视为未知 -> 不判为静止)。
    每个 mp4 只解码一次, 再按时间戳把帧分派给各 episode。半分辨率灰度图用于提速。
    """
    if av is None:
        raise RuntimeError("未安装 PyAV, 无法做画面分析; 请 pip install av 或使用 --state-only")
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
# 四、静止判定与区间切分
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
                   trim_internal: bool, min_static_frames: int, min_keep_frames: int,
                   boundary_tol: int = 0) -> tuple[list[tuple[int, int, str]], str | None]:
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
        start = 0 if kind == KIND_START else p           # 开头段: 连同前面几帧抖动一起裁掉
        end = n_frames if kind == KIND_END else q + 2    # 结尾段: 裁到末尾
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


def rmtree_retry(root: Path, attempts: int = 5, delay: float = 1.0) -> None:
    """Windows 上删除目录: 文件可能被其他进程短暂占用而报 WinError 32, 这里重试几次。"""
    for i in range(attempts):
        try:
            shutil.rmtree(root)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


# ==========================================================================
# 五、读取源数据
# ==========================================================================
def read_full_data(dataset_root: Path, progress) -> pa.Table:
    """
    读取所有 data/*/*.parquet, 拼成一张表并 **按 index 排序**。
    排序后第 i 行就是全局 index=i 的帧, 于是某 episode 的行区间 = 其
    [dataset_from_index, dataset_to_index)。
    """
    files = sorted((dataset_root / "data").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到数据文件: {dataset_root / 'data'}")
    progress(f"读取 {len(files)} 个 data parquet ...")
    table = pa.concat_tables([pq.read_table(f) for f in files])
    order = np.argsort(table.column("index").to_numpy(zero_copy_only=False), kind="stable")
    if not np.array_equal(order, np.arange(len(order))):
        table = table.take(pa.array(order))
    return table


def override_columns(seg: pa.Table, new_ep: int, global_start: int, fps: float) -> pa.Table:
    """把一段帧的 timestamp/frame_index/episode_index/index 改成新 episode 的局部值。"""
    length = seg.num_rows
    ts = pa.array((np.arange(length, dtype=np.float32) / np.float32(fps)), type=pa.float32())
    fi = pa.array(np.arange(length, dtype=np.int64))
    ei = pa.array(np.full(length, int(new_ep), dtype=np.int64))
    idx = pa.array(np.arange(global_start, global_start + length, dtype=np.int64))
    tbl = seg
    for name, arr in (("timestamp", ts), ("frame_index", fi),
                      ("episode_index", ei), ("index", idx)):
        i = tbl.schema.get_field_index(name)
        tbl = tbl.set_column(i, name, arr)
    return tbl


# ==========================================================================
# 六、统计信息 (数值特征精确重算; 视频特征复用源 episode 统计)
# ==========================================================================
def compute_segment_stats(seg: pa.Table, features: dict, video_keys: list[str],
                          src_ep: dict) -> dict:
    """
    返回 {feature: {stat: np.ndarray}}。
      * 数值特征 (action / observation.state / timestamp / ...): 用新 episode 的
        实际数据精确重算;
      * 视频特征: 直接复用源 episode 的统计 (不解码视频)。
    """
    stats: dict = {}
    for feat, ft in features.items():
        dtype = ft.get("dtype")
        if dtype in ("video", "image", "string", "language"):
            continue
        col = seg.column(feat)
        if pa.types.is_fixed_size_list(col.type) or pa.types.is_list(col.type):
            vals = col.to_numpy(zero_copy_only=False).tolist()
        else:
            vals = col.to_numpy(zero_copy_only=False)
        arr = np.asarray(vals, dtype=np.float64)
        stats[feat] = get_feature_stats(arr, axis=0, keepdims=(arr.ndim == 1))

    for vk in video_keys:
        stats[vk] = {k: np.asarray(src_ep[f"stats/{vk}/{k}"]) for k in STAT_KEYS}
    return stats


def build_episode_row(new_ep: int, length: int, global_start: int, s: int, e: int,
                      fps: float, src_ep: dict, video_keys: list[str],
                      ep_stats: dict) -> dict:
    """构造 episodes parquet 的一行。"""
    tasks = src_ep.get("tasks")
    if not isinstance(tasks, list):
        tasks = [tasks] if tasks is not None else []

    row: dict = {
        "episode_index": int(new_ep),
        "tasks": tasks,
        "length": int(length),
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": int(global_start),
        "dataset_to_index": int(global_start + length),
    }
    for vk in video_keys:
        src_from = float(src_ep[f"videos/{vk}/from_timestamp"])
        row[f"videos/{vk}/chunk_index"] = int(src_ep[f"videos/{vk}/chunk_index"])
        row[f"videos/{vk}/file_index"] = int(src_ep[f"videos/{vk}/file_index"])
        row[f"videos/{vk}/from_timestamp"] = src_from + s / fps
        row[f"videos/{vk}/to_timestamp"] = src_from + e / fps
    for feat, feat_stats in ep_stats.items():
        for k, v in feat_stats.items():
            row[f"stats/{feat}/{k}"] = np.asarray(v).tolist()
    row["meta/episodes/chunk_index"] = 0
    row["meta/episodes/file_index"] = 0
    return row


# ==========================================================================
# 七、复用原始视频 (硬链接 / 复制, 保持相同相对路径)
# ==========================================================================
def link_videos(src_root: Path, dst_root: Path, mode: str, progress) -> int:
    src_videos = src_root / "videos"
    if not src_videos.exists():
        return 0
    n = 0
    for f in sorted(src_videos.rglob("*.mp4")):
        rel = f.relative_to(src_videos)
        dst = dst_root / "videos" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(f, dst)
        else:
            try:
                if dst.exists():
                    dst.unlink()
                os.link(f, dst)
            except OSError:
                progress(f"  [提示] 硬链接失败, 改为复制: {rel}")
                shutil.copy2(f, dst)
        n += 1
    return n


# ==========================================================================
# 八、写出一个数据集
# ==========================================================================
def write_dataset(name: str, episode_specs: list[dict], full_data: pa.Table,
                  src_ep_meta: dict[int, dict], dataset_root: Path, out_dir: Path,
                  info: dict, video_keys: list[str], overwrite: bool,
                  video_mode: str, progress) -> dict:
    """
    episode_specs: [{"src_epi": int, "segments": [(s, e), ...]}, ...] 按输出顺序。
    返回该数据集的统计摘要。
    """
    root = out_dir / name
    if root.exists():
        if overwrite:
            rmtree_retry(root)
        else:
            raise FileExistsError(f"输出目录已存在 (用 --overwrite 覆盖): {root}")

    fps = float(info["fps"])
    features = info["features"]
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

    n_vid = link_videos(dataset_root, root, video_mode, progress)
    progress(f"  [{name}] 复用视频文件 {n_vid} 个 ({video_mode})")

    tables: list[pa.Table] = []
    ep_rows: list[dict] = []
    numeric_stats_list: list[dict] = []
    global_start = 0
    new_ep = 0

    for spec in episode_specs:
        src_epi = int(spec["src_epi"])
        src_ep = src_ep_meta[src_epi]
        from_idx = int(src_ep["dataset_from_index"])
        ep_len = int(src_ep["length"])
        ep_slice = full_data.slice(from_idx, ep_len)
        if ep_slice.num_rows != ep_len:
            raise ValueError(f"ep={src_epi} 行数不符: {ep_slice.num_rows} != {ep_len}")

        for (s, e) in spec["segments"]:
            length = e - s
            if length <= 0:
                continue
            seg = ep_slice.slice(s, length)
            tbl = override_columns(seg, new_ep, global_start, fps)
            ep_stats = compute_segment_stats(tbl, features, video_keys, src_ep)
            ep_rows.append(build_episode_row(new_ep, length, global_start, s, e, fps,
                                             src_ep, video_keys, ep_stats))
            numeric_stats_list.append(
                {k: v for k, v in ep_stats.items() if k not in video_keys})
            tables.append(tbl)
            global_start += length
            new_ep += 1

    if not tables:
        raise ValueError(f"[{name}] 没有可写出的帧 (全部被裁掉?)")

    # --- data parquet (每 episode 一个 row group, 且行序 == 全局 index 序) ---
    data_table = pa.concat_tables(tables)
    data_table = data_table.replace_schema_metadata(full_data.schema.metadata)
    write_table_one_row_group_per_episode(
        data_table, root / "data" / "chunk-000" / "file-000.parquet")

    # --- meta/episodes ---
    pq.write_table(pa.Table.from_pylist(ep_rows),
                   root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    # --- meta/info.json (复制源并更新总量) ---
    out_info = dict(info)
    out_info["total_episodes"] = new_ep
    out_info["total_frames"] = global_start
    out_info["splits"] = {"train": f"0:{new_ep}"}
    with open(root / "meta" / "info.json", "w", encoding="utf-8") as f:
        json.dump(out_info, f, ensure_ascii=False, indent=2)

    # --- meta/tasks.parquet (原样复制) ---
    shutil.copy2(dataset_root / "meta" / "tasks.parquet", root / "meta" / "tasks.parquet")

    # --- meta/stats.json: 数值特征精确聚合; 视频特征沿用源全局统计 ---
    src_global = load_stats(dataset_root) or {}
    global_stats = dict(src_global)
    global_stats.update(aggregate_stats(numeric_stats_list))
    write_stats(global_stats, root)

    progress(f"  [{name}] {new_ep} episodes, {global_start} 帧 -> {root}")
    return {"root": str(root), "episodes": new_ep, "frames": global_start}


# ==========================================================================
# 九、静止检测
# ==========================================================================
def detect_segments(args, dataset_root: Path, info: dict, video_keys: list[str],
                    episodes: list[dict], arrays: dict, progress) -> list[dict]:
    image_diffs: dict = {}
    if not args.state_only:
        progress("分析画面帧间差 (解码灰度视频)...")
        image_diffs = compute_image_diffs(dataset_root, info, video_keys, episodes,
                                          args.analysis_scale, progress)

    progress("检测静止段...")
    fps = float(info["fps"])
    boundary_tol = max(0, int(round(args.boundary_tol_sec * fps)))
    plans: list[dict] = []
    n_trim = total_keep = total_rem = 0
    for ep in episodes:
        ei = int(ep["episode_index"])
        rec = arrays[ei]
        n = rec["length"]
        state = rec["state"]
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
        n_trim += 1 if removable else 0
        total_keep += kept_frames
        total_rem += rem_frames

        rem_detail = [{"start": s, "end": e, "frames": e - s, "kind": k}
                      for (s, e, k) in removable]
        plans.append({
            "episode_index": ei, "task": rec["task"], "length": n,
            "kept_segments": [{"start": s, "end": e, "frames": e - s} for s, e in keeps],
            "removed_segments": rem_detail,
            "thresholds_used": thr_used,
            "skip_reason": skip_reason,
            "_keeps": keeps,
            "_removes": [(s, e) for s, e, _ in removable],
        })
        mark = "裁" if removable else "  "
        extra = f" ({skip_reason})" if skip_reason else ""
        progress(f"  [{mark}] ep={ei:<3} 帧 {n:<4} 保留 {kept_frames:<4} 裁掉 {rem_frames:<4}{extra}")

    progress("-" * 60)
    progress(f"检测完成: 有裁剪 episode={n_trim}/{len(episodes)}, "
             f"保留帧={total_keep}, 裁掉帧={total_rem}")
    return plans


# ==========================================================================
# 十、主流程
# ==========================================================================
def main():
    default_out = Path(__file__).resolve().parent / "output_meta"
    parser = argparse.ArgumentParser(description="LeRobot v3.0 静止段裁剪 (仅重写元数据, 复用原始视频)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="源数据集根目录 (LeRobot v3.0)")
    parser.add_argument("-o", "--output-dir", default=str(default_out),
                        help=f"输出目录 (默认 {default_out})")
    parser.add_argument("--video-mode", choices=["link", "copy"], default="link",
                        help="视频复用方式: link=硬链接 (默认, 最快) / copy=复制")
    parser.add_argument("--mode", choices=["absolute", "relative", "both"], default="absolute",
                        help="静止判定模式 (默认 absolute)")
    parser.add_argument("--state-only", action=argparse.BooleanOptionalAction, default=True,
                        help="只要机器人状态静止就判为静止并裁掉 (忽略画面), 默认开启")
    parser.add_argument("--state-thresh", type=float, default=0.3,
                        help="绝对模式: 关节最大逐帧变化阈值 (默认 0.3)")
    parser.add_argument("--image-thresh", type=float, default=2.5,
                        help="绝对模式: 平均灰度帧间差阈值 (默认 2.5)")
    parser.add_argument("--rel-coef", type=float, default=0.1,
                        help="相对模式: 阈值 = 系数 × 该 episode 平均逐帧变化值 (默认 0.1)")
    parser.add_argument("--min-static-frames", type=int, default=6,
                        help="静止段至少多少帧才裁剪 (默认 6)")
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
                        help="只处理前 N 个 episode (0 = 全部)")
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
    base_name = dataset_root.name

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
    progress(f"fps={fps}, 相机={video_keys}, episode={len(episodes)}")

    arrays = load_episode_arrays(dataset_root, info, episodes, progress)
    plans = detect_segments(args, dataset_root, info, video_keys, episodes, arrays, progress)

    outputs_info = {"trimmed": None, "removed": None}
    if not args.no_write:
        src_ep_meta = {int(e["episode_index"]): e for e in episodes}
        full_data = read_full_data(dataset_root, progress)

        progress("写出 trimmed 数据集 (仅重写元数据)...")
        trimmed_specs = [{"src_epi": p["episode_index"], "segments": p["_keeps"]}
                         for p in plans if p["_keeps"]]
        trimmed_info = write_dataset(
            f"{base_name}_trimmed", trimmed_specs, full_data, src_ep_meta, dataset_root,
            out_dir, info, video_keys, args.overwrite, args.video_mode, progress)

        progress("写出 removed 数据集 (仅重写元数据)...")
        removed_specs = [{"src_epi": p["episode_index"], "segments": p["_removes"]}
                         for p in plans if p["_removes"]]
        removed_info = None
        if removed_specs:
            removed_info = write_dataset(
                f"{base_name}_removed", removed_specs, full_data, src_ep_meta, dataset_root,
                out_dir, info, video_keys, args.overwrite, args.video_mode, progress)

        outputs_info["trimmed"] = trimmed_info
        outputs_info["removed"] = removed_info

    # ---- 写日志 (去掉内部字段) ----
    log_plans = []
    for p in plans:
        q = {k: v for k, v in p.items() if not k.startswith("_")}
        log_plans.append(q)
    log = {
        "source_dataset": str(dataset_root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "video_keys": video_keys,
        "mode": "metadata-only",
        "parameters": {
            "mode": args.mode,
            "state_only": args.state_only,
            "state_thresh": args.state_thresh,
            "image_thresh": args.image_thresh,
            "rel_coef": args.rel_coef,
            "min_static_frames": args.min_static_frames,
            "min_keep_frames": args.min_keep_frames,
            "boundary_tol_sec": args.boundary_tol_sec,
            "trim_start": args.trim_start,
            "trim_end": args.trim_end,
            "trim_internal": args.trim_internal,
            "analysis_scale": args.analysis_scale,
            "video_mode": args.video_mode,
            "dry_run": args.no_write,
        },
        "summary": {
            "source_episodes": len(episodes),
            "source_frames": int(sum(rec["length"] for rec in arrays.values())),
            "episodes_with_trim": sum(1 for p in plans if p["_removes"]),
            "kept_frames_total": sum(e - s for p in plans for s, e in p["_keeps"]),
            "removed_frames_total": sum(e - s for p in plans for s, e in p["_removes"]),
        },
        "outputs": outputs_info,
        "episodes": log_plans,
    }
    log_path = out_dir / f"{base_name}_trim_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    progress("-" * 60)
    progress(f"完成, 用时 {time.time() - t0:.1f}s")
    progress(f"裁剪日志: {log_path}")


if __name__ == "__main__":
    main()
