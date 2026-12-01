"""
LeRobot v3.0 数据集「视频特征计算」脚本 (第一步: 计算)
==========================================================================

职责
----
本脚本只做「测量」: 解码数据集里的视频, 逐 episode、逐相机计算一组与图像
质量相关的原始特征 (帧数、亮度、对比度、清晰度、帧间运动量等), 并把结果
保存成 JSON 特征文件。它 **不做任何好坏判定**。

判定 / 筛选由配套脚本 ``filter_video_features.py`` 完成。这样拆分的理由:

    1. 计算最耗时 (需要把全部视频解码一遍), 只跑一次并落盘;
    2. 之后想调整判定阈值时, 只需重跑筛选脚本 (毫秒级), 无需重新解码视频;
    3. 特征文件可复用/可归档, 便于对比不同阈值下的筛选结果。

计算的特征 (每个 episode × 每个相机)
-------------------------------------
    expected_frames / decoded_frames / missing_frames
        应有帧数 / 实际解码帧数 / 缺失帧数 (视频损坏或丢帧)
    missing_ratio
        缺失帧占比
    brightness
        平均亮度 (灰度均值) 的均值 / 最小 / 最大
    contrast_luma_std_mean
        帧内灰度标准差的平均 (对比度)
    dark_frame_ratio / overexposed_frame_ratio
        "过暗" / "过曝" 帧的占比
    sharpness_laplacian_var
        拉普拉斯方差的分布 (均值 / p10 / 中位数 / p90), 越小越模糊
    blurry_frame_ratio / low_contrast_frame_ratio
        "模糊" / "低对比度" 帧的占比
    motion
        相邻帧平均灰度差 (运动量) 的均值 / 中位数, 以及 "冻结帧" 占比

输出 (默认)
-----------
    <数据集根目录>/feature/videos_feature.json
    例如 <repo>/record/datasets/pickup_demo/feature/videos_feature.json

用法
----
    python compute_video_features.py                            # 使用默认数据集
    python compute_video_features.py <数据集根目录>
    python compute_video_features.py <数据集根目录> -o <输出json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

try:
    import av  # PyAV: 用于解码 mp4
except ImportError:  # pragma: no cover
    print("需要 PyAV: pip install av", file=sys.stderr)
    raise


# ==========================================================================
# 一、可调参数
# ==========================================================================
# 注意: 下面这些阈值属于「测量阶段」的阈值 —— 它们决定 "什么样的帧算是一个
#       问题帧", 只影响特征文件里 *_ratio 的数值, 不影响 episode 的好坏判定。
#       "问题帧占到多少比例才算质量问题" 由筛选脚本 filter_video_features.py
#       决定。两套阈值分开, 便于独立调参。

DARK_LUMA = 30.0          # 平均亮度 < 该值 => 记为一帧 "过暗"
BRIGHT_LUMA = 225.0       # 平均亮度 > 该值 => 记为一帧 "过曝"
BLUR_LAPVAR = 150.0       # 拉普拉斯方差 < 该值 => 记为一帧 "模糊" (在 ANALYSIS_SCALE 缩放下计算)
LOW_CONTRAST_STD = 12.0   # 帧内灰度标准差 < 该值 => 记为一帧 "低对比度"
FROZEN_DIFF = 1.0         # 相邻帧平均灰度差 < 该值 => 记为一对 "冻结帧"

# 分析分辨率缩放比例。为提速, 所有逐帧指标都在缩放后的灰度图上计算。
# 0.5 表示半分辨率 (实测速度提升约 3 倍):
#   - 亮度 / 对比度 / 帧间差 几乎不受缩放影响;
#   - 拉普拉斯方差会随缩放而放大, 上面的 BLUR_LAPVAR 已按 0.5 校准。
ANALYSIS_SCALE = 0.5

# 默认数据集根目录 (LeRobot v3.0)
DEFAULT_DATASET = str(Path(__file__).resolve().parent.parent / "record" / "datasets" / "pickup_demo")


# ==========================================================================
# 二、读取数据集元信息
# ==========================================================================
def load_info(dataset_root: Path) -> dict:
    """读取 meta/info.json, 其中包含 fps、features 定义、video_path 模板等。"""
    info_path = dataset_root / "meta" / "info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_video_keys(info: dict) -> list[str]:
    """从 features 中筛出所有 dtype 为 video 的相机键, 例如 observation.images.top。"""
    return [k for k, v in info["features"].items() if v.get("dtype") == "video"]


def load_episodes(dataset_root: Path) -> list[dict]:
    """
    读取所有 meta/episodes/**/*.parquet, 返回每个 episode 的元信息列表。

    LeRobot v3.0 中, 每个 episode 的关键字段包括:
        episode_index / length / tasks
        videos/<video_key>/chunk_index   视频所在分块
        videos/<video_key>/file_index    视频文件序号
        videos/<video_key>/from_timestamp / to_timestamp
            该 episode 在所属 mp4 中的时间区间 (多个 episode 会拼接进同一个 mp4)
    """
    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"未找到 episodes 元数据: {dataset_root / 'meta' / 'episodes'}")

    episodes: list[dict] = []
    for ef in ep_files:
        table = pq.read_table(ef)
        for row in table.to_pylist():
            episodes.append(row)
    episodes.sort(key=lambda r: r["episode_index"])
    return episodes


# ==========================================================================
# 三、小工具
# ==========================================================================
def pct(values: list[float], q: float) -> float | None:
    """求百分位数 (q 为 0~100), 空列表返回 None。"""
    if not values:
        return None
    return float(np.percentile(values, q))


def safe_mean(values: list[float]) -> float | None:
    """求均值, 空列表返回 None (避免 ZeroDivisionError)。"""
    return float(np.mean(values)) if values else None


# ==========================================================================
# 四、单个 episode + 单个相机的特征累积器
# ==========================================================================
class CameraAccumulator:
    """
    逐帧累积某个 (episode, 相机) 的图像统计量。

    为了后续能算出"问题帧占比"和分布类指标 (中位数/分位数), 这里把每一帧的
    亮度均值、灰度标准差、拉普拉斯方差, 以及相邻帧差都存进列表, 最后统一求值。
    """

    def __init__(self, expected_frames: int):
        self.expected_frames = expected_frames  # 该 episode 应有的帧数 (= meta 里的 length)
        self.count = 0                          # 实际解码到的帧数
        self.luma_means: list[float] = []       # 每帧平均亮度
        self.luma_stds: list[float] = []        # 每帧灰度标准差 (对比度)
        self.lapvars: list[float] = []          # 每帧拉普拉斯方差 (清晰度)
        self.diffs: list[float] = []            # 相邻帧平均灰度差 (运动量)
        self.dark_frames = 0                    # 过暗帧数
        self.bright_frames = 0                  # 过曝帧数
        self.blurry_frames = 0                  # 模糊帧数
        self.low_contrast_frames = 0            # 低对比度帧数
        self.frozen_pairs = 0                   # "冻结帧对"数 (相邻两帧几乎无变化)
        self._prev_gray: np.ndarray | None = None  # 上一帧灰度图, 用于计算帧间差

    def add(self, gray: np.ndarray) -> None:
        """
        累积一帧。传入的 gray 已经是按 ANALYSIS_SCALE 缩放后的单通道灰度图
        (缩放在解码循环里完成一次, 避免在这里重复缩放)。
        """
        # ---- 逐帧标量指标 ----
        mean = float(gray.mean())                                        # 亮度
        std = float(gray.std())                                          # 对比度
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())           # 清晰度

        self.count += 1
        self.luma_means.append(mean)
        self.luma_stds.append(std)
        self.lapvars.append(lap_var)

        # ---- 按测量阈值累计 "问题帧"(仅计数, 不做判定) ----
        if mean < DARK_LUMA:
            self.dark_frames += 1
        if mean > BRIGHT_LUMA:
            self.bright_frames += 1
        if lap_var < BLUR_LAPVAR:
            self.blurry_frames += 1
        if std < LOW_CONTRAST_STD:
            self.low_contrast_frames += 1

        # ---- 相邻帧差 (运动量) ----
        if self._prev_gray is not None:
            diff = float(cv2.absdiff(gray, self._prev_gray).mean())
            self.diffs.append(diff)
            if diff < FROZEN_DIFF:
                self.frozen_pairs += 1
        self._prev_gray = gray

    def result(self) -> dict:
        """把累积结果整理成该相机的特征字典 (纯数值, 不含好坏判定)。"""
        n = max(self.count, 1)
        missing = max(self.expected_frames - self.count, 0)              # 缺失帧数
        frozen_ratio = (self.frozen_pairs / len(self.diffs)) if self.diffs else 0.0
        motion_mean = safe_mean(self.diffs)

        return {
            "expected_frames": self.expected_frames,
            "decoded_frames": self.count,
            "missing_frames": missing,
            "missing_ratio": round(missing / max(self.expected_frames, 1), 4),

            # 亮度: 均值 / 最小 / 最大
            "brightness": {
                "mean": round(safe_mean(self.luma_means) or 0.0, 2),
                "min": round(min(self.luma_means), 2) if self.luma_means else None,
                "max": round(max(self.luma_means), 2) if self.luma_means else None,
            },
            # 对比度: 帧内灰度标准差的平均
            "contrast_luma_std_mean": round(safe_mean(self.luma_stds) or 0.0, 2),

            # 问题帧占比
            "dark_frame_ratio": round(self.dark_frames / n, 4),
            "overexposed_frame_ratio": round(self.bright_frames / n, 4),
            "blurry_frame_ratio": round(self.blurry_frames / n, 4),
            "low_contrast_frame_ratio": round(self.low_contrast_frames / n, 4),

            # 清晰度: 拉普拉斯方差分布
            "sharpness_laplacian_var": {
                "mean": round(safe_mean(self.lapvars) or 0.0, 2),
                "p10": round(pct(self.lapvars, 10) or 0.0, 2),
                "median": round(pct(self.lapvars, 50) or 0.0, 2),
                "p90": round(pct(self.lapvars, 90) or 0.0, 2),
            },

            # 运动量: 帧间差统计
            "motion": {
                "mean_interframe_diff": round(motion_mean, 3) if motion_mean is not None else None,
                "median_interframe_diff": round(pct(self.diffs, 50) or 0.0, 3) if self.diffs else None,
                "frozen_frame_ratio": round(frozen_ratio, 4),
            },
        }


# ==========================================================================
# 五、视频解码与特征提取
# ==========================================================================
def episode_progress_line(done: int, total: int, ep_idx: int, res: dict) -> str:
    """格式化单行 episode 进度, 例如:
    [ 28/54] ep=27  帧 449/449  亮度 120  清晰 335  帧间差 2.27"""
    if "error" in res:
        return f"    [{done:>3}/{total}] ep={ep_idx:<3} 错误: {res['error']}"
    m = res["motion"]
    return (f"    [{done:>3}/{total}] ep={ep_idx:<3} "
            f"帧 {res['decoded_frames']}/{res['expected_frames']}  "
            f"亮度 {res['brightness']['mean']:.0f}  "
            f"清晰 {res['sharpness_laplacian_var']['median']:.0f}  "
            f"帧间差 {m['mean_interframe_diff']:.2f}")


def analyze_video_key(dataset_root: Path, info: dict, video_key: str,
                      episodes: list[dict], progress) -> dict[int, dict]:
    """
    分析某个相机 (video_key) 下所有 episode 的视频, 返回
    ``{episode_index: camera_feature_dict}``。

    关键优化: LeRobot v3.0 会把多个 episode 拼接进同一个 mp4 文件, 因此本函数
    先按 (chunk_index, file_index) 分组, 每个视频文件 **只解码一次**, 再依据
    各 episode 的 [from_timestamp, to_timestamp] 区间, 把每帧分派给对应 episode。
    这样避免了为每个 episode 重复解码同一段视频。

    每完成一个 episode 立即通过 progress() 打印一行进度。
    """
    fps = float(info["fps"])
    video_path_tpl = info["video_path"].replace("{video_key}", video_key)
    tol = 0.5 / fps          # 时间戳容差 (半帧), 用于判断帧落在哪一段
    total = len(episodes)

    # 按 (chunk_index, file_index) 把 episode 分组, 即"同一个 mp4 里的所有 episode"
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for ep in episodes:
        ci = ep.get(f"videos/{video_key}/chunk_index")
        fi = ep.get(f"videos/{video_key}/file_index")
        if ci is None or fi is None:
            continue  # 该 episode 没有这个相机
        groups[(int(ci), int(fi))].append(ep)

    results: dict[int, dict] = {}
    done = 0  # 已完成的 episode 数 (用于进度显示)

    # 按 (chunk, file) 顺序逐个视频文件处理
    for (ci, fi) in sorted(groups.keys()):
        eps = groups[(ci, fi)]
        # 按起始时间排序, 保证与视频里的实际顺序一致
        eps_sorted = sorted(eps, key=lambda e: e[f"videos/{video_key}/from_timestamp"])

        # 每个分段: [from_timestamp, to_timestamp, episode_index, 累积器]
        segments = []
        for ep in eps_sorted:
            frm = float(ep[f"videos/{video_key}/from_timestamp"])
            to = float(ep[f"videos/{video_key}/to_timestamp"])
            expected = int(ep["length"])
            acc = CameraAccumulator(expected_frames=expected)
            segments.append([frm, to, int(ep["episode_index"]), acc])

        rel = Path(video_path_tpl.format(chunk_index=ci, file_index=fi))
        video_file = dataset_root / rel
        progress(f"  解码 {video_key} {rel} ({len(eps)} episodes)")

        # 视频文件缺失: 直接为这些 episode 记录错误
        if not video_file.exists():
            for seg in segments:
                results[seg[2]] = {"error": f"视频文件不存在: {video_file}"}
                done += 1
                progress(episode_progress_line(done, total, seg[2], results[seg[2]]))
            continue

        def finalize(seg):
            """收尾一个 episode: 生成特征、记录结果、更新进度。"""
            nonlocal done
            res = seg[3].result()
            results[seg[2]] = res
            done += 1
            progress(episode_progress_line(done, total, seg[2], res))

        # 打开 mp4 并启用解码多线程
        container = av.open(str(video_file))
        stream = container.streams.video[0]
        try:
            stream.thread_type = "AUTO"
        except Exception:
            pass
        time_base = float(stream.time_base) if stream.time_base else 1.0 / fps
        idx = 0  # 当前正在累积的 segment 下标
        try:
            for frame in container.decode(stream):
                # 取帧时间戳 (优先 frame.time, 退化到 pts * time_base)
                t = frame.time
                if t is None:
                    t = float(frame.pts * time_base) if frame.pts is not None else None
                if t is None:
                    continue

                # 先按时间顺序收尾所有已经结束的 episode (保证进度按顺序输出)
                while idx < len(segments) and t >= segments[idx][1] - tol:
                    finalize(segments[idx])
                    idx += 1
                if idx >= len(segments):
                    break

                seg = segments[idx]
                # 只有落在当前 episode 时间区间内的帧才累积
                if t >= seg[0] - tol:
                    try:
                        gray = frame.to_ndarray(format="gray")  # 直接解成灰度, 比 bgr24 快
                        # 只缩放一次, 之后所有逐帧指标都在半分辨率上计算 (提速核心)
                        if ANALYSIS_SCALE != 1.0:
                            gray = cv2.resize(
                                gray, None,
                                fx=ANALYSIS_SCALE, fy=ANALYSIS_SCALE,
                                interpolation=cv2.INTER_AREA,
                            )
                        seg[3].add(gray)
                    except Exception:
                        continue
        finally:
            container.close()

        # 文件末尾收尾剩余 episode
        while idx < len(segments):
            finalize(segments[idx])
            idx += 1

    return results


# ==========================================================================
# 六、主流程
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="LeRobot v3.0 数据集视频特征计算 (第一步)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="LeRobot v3.0 数据集根目录")
    parser.add_argument("-o", "--output", default=None,
                        help="输出特征 JSON 路径 "
                             "(默认 <数据集根目录>/feature/videos_feature.json)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists():
        print(f"数据集目录不存在: {dataset_root}", file=sys.stderr)
        sys.exit(1)

    # 默认输出到 <数据集根目录>/feature/videos_feature.json
    output_path = Path(args.output) if args.output else (
        dataset_root / "feature" / "videos_feature.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建 feature 目录

    def progress(msg: str):
        print(msg, flush=True)

    t0 = time.time()
    progress(f"数据集: {dataset_root}")

    info = load_info(dataset_root)
    video_keys = get_video_keys(info)
    episodes = load_episodes(dataset_root)
    progress(f"fps={info['fps']}, 相机={video_keys}, episode 总数={len(episodes)}")

    # 逐相机解码并提取特征: {video_key: {episode_index: camera_feature}}
    per_camera: dict[str, dict[int, dict]] = {}
    for vk in video_keys:
        progress(f"[相机] {vk}")
        per_camera[vk] = analyze_video_key(dataset_root, info, vk, episodes, progress)

    # 按 episode 汇总各相机的特征
    episode_features = []
    total_frames = 0
    total_missing = 0
    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        cameras: dict[str, dict] = {}
        for vk in video_keys:
            cam_res = per_camera[vk].get(ep_idx)
            if cam_res is not None:
                cameras[vk] = cam_res
        if not cameras:
            continue

        for cam in cameras.values():
            total_frames += cam.get("decoded_frames", 0)
            total_missing += cam.get("missing_frames", 0)

        video_keys_present = [k for k in video_keys if k in cameras]
        episode_features.append({
            "episode_index": ep_idx,
            "task": (ep.get("tasks") or [None])[0] if isinstance(ep.get("tasks"), list) else ep.get("tasks"),
            "length_frames": int(ep["length"]),
            # episode 时长 = 第一个相机的时间区间长度
            "duration_s": round(
                float(ep[f"videos/{video_keys_present[0]}/to_timestamp"]) -
                float(ep[f"videos/{video_keys_present[0]}/from_timestamp"]), 3
            ) if video_keys_present else None,
            "cameras": cameras,
        })

    # 特征文件: 只包含"测量结果", 不含任何好坏判定
    feature_report = {
        "dataset_path": str(dataset_root),
        "codebase_version": info.get("codebase_version"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fps": info.get("fps"),
        "video_keys": video_keys,
        "analysis_scale": ANALYSIS_SCALE,
        "total_episodes": len(episode_features),
        # 测量阶段阈值一并记录, 便于回溯本次特征是怎么算出来的
        "measurement_thresholds": {
            "dark_luma": DARK_LUMA,
            "bright_luma": BRIGHT_LUMA,
            "blur_laplacian_var": BLUR_LAPVAR,
            "low_contrast_std": LOW_CONTRAST_STD,
            "frozen_interframe_diff": FROZEN_DIFF,
        },
        "stats": {
            "total_decoded_frames": total_frames,
            "total_missing_frames": total_missing,
        },
        "episodes": episode_features,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(feature_report, f, ensure_ascii=False, indent=2)

    progress("-" * 60)
    progress(f"完成, 用时 {time.time() - t0:.1f}s")
    progress(f"episode={len(episode_features)}  解码帧={total_frames}  缺失帧={total_missing}")
    progress(f"特征已写入: {output_path}")
    progress(f"下一步: python filter_video_features.py {dataset_root}")


if __name__ == "__main__":
    main()
