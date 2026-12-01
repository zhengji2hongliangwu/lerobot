"""
LeRobot v3.0 数据集「机器人状态特征计算」脚本 (第一步: 计算)
==========================================================================

职责
----
本脚本只做「测量」: 读取数据集 ``data/chunk-*/file-*.parquet`` 里的机器人
状态序列 ``observation.state`` (以及 ``action``), 逐 episode 计算一组与训练
质量 / 数据扰动相关的数值特征, 并保存成 JSON 特征文件。它 **不做任何好坏判定**。

判定 / 筛选由配套脚本 ``filter_state_features.py`` 完成。这样拆分的理由:
    1. 读取全部状态数据只需一次, 结果落盘可复用;
    2. 之后调整判定阈值时, 只需重跑筛选脚本 (毫秒级), 无需重新读 parquet。

计算的特征 (每个 episode, 逐关节 + 整段汇总)
---------------------------------------------
    duration_s / frames
        episode 时长与帧数
    state.min / max / mean / std / range
        各关节状态的下界/上界/均值/标准差/行程 (max-min), 即"上下限"统计
    state.vel_mean_abs / vel_max_abs / vel_p95_abs
        各关节速度 (单位: 状态单位/秒) 的 平均绝对值 / 峰值 / 95 分位
    state.acc_mean_abs / acc_max_abs
        各关节加速度 (单位: 状态单位/秒^2) 的 平均绝对值 / 峰值
    motion.mean_norm / max_norm
        整段运动量 (各关节速度的 L2 范数) 的均值 / 峰值, 用于判断"是否静止不动"
    motion.static_ratio
        整段所有关节都几乎不动的帧占比 (帧间位移 < STATIC_VEL)
    tracking.mean_abs_action_state_error
        各关节 |action - state| 的平均值, 反映指令跟随误差 (指标异常可作为扰动线索)

输出 (默认)
-----------
    <数据集根目录>/feature/states_feature.json
    例如 <repo>/record/datasets/pickup_demo/feature/states_feature.json

用法
----
    python compute_state_features.py                          # 使用默认数据集
    python compute_state_features.py <数据集根目录>
    python compute_state_features.py <数据集根目录> -o <输出json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


# ==========================================================================
# 一、可调参数
# ==========================================================================
# 这些是「测量阶段」参数 —— 只影响特征里记录的数值 (如静止帧判定), 不决定
# episode 好坏。"多少算问题" 由筛选脚本 filter_state_features.py 决定。

# 静止判定: 某帧速度绝对值低于该值 (状态单位/秒) 视为"该关节这一帧没动"。
STATIC_VEL = 0.5

# 默认数据集根目录 (LeRobot v3.0)
DEFAULT_DATASET = str(Path(__file__).resolve().parent.parent / "record" / "datasets" / "pickup_demo")


# ==========================================================================
# 二、读取数据集元信息
# ==========================================================================
def load_info(dataset_root: Path) -> dict:
    """读取 meta/info.json (fps / features / data_path 模板等)。"""
    with open(dataset_root / "meta" / "info.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_episodes(dataset_root: Path) -> list[dict]:
    """
    读取所有 meta/episodes/**/*.parquet, 返回每个 episode 的元信息。

    与状态特征相关的字段:
        episode_index / length / tasks
        data/chunk_index / data/file_index    该 episode 所在的数据文件
        dataset_from_index / dataset_to_index 在数据文件中的行区间 [from, to)
    """
    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"未找到 episodes 元数据: {dataset_root / 'meta' / 'episodes'}")
    episodes: list[dict] = []
    for ef in ep_files:
        for row in pq.read_table(ef).to_pylist():
            episodes.append(row)
    episodes.sort(key=lambda r: r["episode_index"])
    return episodes


# ==========================================================================
# 三、单个 episode 的状态特征计算
# ==========================================================================
def compute_episode_state_features(state: np.ndarray, action: np.ndarray | None,
                                   ts: np.ndarray, fps: float) -> dict:
    """
    根据一个 episode 的状态序列计算特征。

    参数:
        state  : (N, D) 各帧各关节状态
        action : (N, D) 各帧各关节指令 (可为 None)
        ts     : (N,)   各帧时间戳 (秒)
        fps    : 数据集帧率 (时间戳异常时用它估算 dt)

    返回该 episode 的状态特征字典。
    """
    n, d = state.shape
    dt_fallback = 1.0 / max(fps, 1e-6)

    # ---- 帧间时间间隔 dt (优先用时间戳, 异常时退化到 1/fps) ----
    if n >= 2:
        dt = np.diff(ts)
        if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
            dt = np.full(n - 1, dt_fallback, dtype=np.float64)
        else:
            dt = np.clip(dt, 1e-6, None)
    else:
        dt = np.zeros(0)

    # ---- 速度 v = Δstate / dt  (单位: 状态单位/秒) ----
    if n >= 2:
        vel = np.diff(state, axis=0) / dt[:, None]           # (N-1, D)
    else:
        vel = np.zeros((0, d))

    # ---- 加速度 a = Δvel / dt  (单位: 状态单位/秒^2) ----
    if vel.shape[0] >= 2:
        dt_v = 0.5 * (dt[:-1] + dt[1:])                      # (N-2,)
        acc = np.diff(vel, axis=0) / dt_v[:, None]           # (N-2, D)
    else:
        acc = np.zeros((0, d))

    # ---- 逐关节统计 ----
    v_abs = np.abs(vel) if vel.size else np.zeros((0, d))
    a_abs = np.abs(acc) if acc.size else np.zeros((0, d))

    def col_mean(m, default=0.0):
        return [round(float(m[:, j].mean()), 4) if m.shape[0] else default for j in range(d)]

    def col_max(m, default=0.0):
        return [round(float(m[:, j].max()), 4) if m.shape[0] else default for j in range(d)]

    def col_p95(m, default=0.0):
        return [round(float(np.percentile(m[:, j], 95)), 4) if m.shape[0] else default
                for j in range(d)]

    # ---- 整段运动量 (各关节速度的 L2 范数) ----
    if vel.shape[0]:
        motion_norm = np.linalg.norm(vel, axis=1)            # (N-1,)
        motion_mean = float(motion_norm.mean())
        motion_max = float(motion_norm.max())
        # 静止帧: 所有关节这一刻位移都小于 STATIC_VEL
        static_ratio = float((v_abs.max(axis=1) < STATIC_VEL).mean())
    else:
        motion_mean = motion_max = 0.0
        static_ratio = 1.0

    # ---- 指令跟随误差 (扰动线索) ----
    if action is not None and action.shape == state.shape:
        track = np.abs(action - state).mean(axis=0)          # 逐关节
        track_overall = float(np.abs(action - state).mean())
    else:
        track = [None] * d
        track_overall = None

    return {
        "frames": n,
        "duration_s": round(float(ts[-1] - ts[0]), 3) if n >= 2 else 0.0,
        "state": {
            "min": [round(float(state[:, j].min()), 4) for j in range(d)],
            "max": [round(float(state[:, j].max()), 4) for j in range(d)],
            "mean": [round(float(state[:, j].mean()), 4) for j in range(d)],
            "std": [round(float(state[:, j].std()), 4) for j in range(d)],
            "range": [round(float(state[:, j].max() - state[:, j].min()), 4) for j in range(d)],
            "vel_mean_abs": col_mean(v_abs),
            "vel_max_abs": col_max(v_abs),
            "vel_p95_abs": col_p95(v_abs),
            "acc_mean_abs": col_mean(a_abs),
            "acc_max_abs": col_max(a_abs),
        },
        "motion": {
            "mean_norm": round(motion_mean, 4),
            "max_norm": round(motion_max, 4),
            "static_ratio": round(static_ratio, 4),
        },
        "tracking": {
            "mean_abs_action_state_error": [None if v is None else round(v, 4) for v in track],
            "mean_overall": None if track_overall is None else round(track_overall, 4),
        },
    }


# ==========================================================================
# 四、小工具
# ==========================================================================
def episode_progress_line(done: int, total: int, ep_idx: int, res: dict) -> str:
    """格式化单行 episode 进度, 例如:
    [ 28/54] ep=27  帧 449  行程 96.3  速度峰值 210.5  加速度峰值 1840.2"""
    st = res["state"]
    span = max(st["range"]) if st["range"] else 0.0     # 最大关节行程
    vmax = max(st["vel_max_abs"]) if st["vel_max_abs"] else 0.0
    amax = max(st["acc_max_abs"]) if st["acc_max_abs"] else 0.0
    return (f"    [{done:>3}/{total}] ep={ep_idx:<3} 帧 {res['frames']:<4} "
            f"行程 {span:.1f}  速度峰值 {vmax:.1f}  加速度峰值 {amax:.1f}")


# ==========================================================================
# 五、主流程
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="LeRobot v3.0 机器人状态特征计算 (第一步)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="LeRobot v3.0 数据集根目录")
    parser.add_argument("-o", "--output", default=None,
                        help="输出特征 JSON 路径 "
                             "(默认 <数据集根目录>/feature/states_feature.json)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists():
        print(f"数据集目录不存在: {dataset_root}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output) if args.output else (
        dataset_root / "feature" / "states_feature.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(msg: str):
        print(msg, flush=True)

    t0 = time.time()
    progress(f"数据集: {dataset_root}")

    info = load_info(dataset_root)
    fps = float(info["fps"])
    state_names = info["features"]["observation.state"].get("names")
    data_path_tpl = info["data_path"]           # data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet
    episodes = load_episodes(dataset_root)
    progress(f"fps={fps}, 关节数={len(state_names) if state_names else '?'}, episode 总数={len(episodes)}")

    # 按 (chunk_index, file_index) 分组: 同一个 parquet 里的多个 episode 只读一次
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for ep in episodes:
        ci = ep.get("data/chunk_index")
        fi = ep.get("data/file_index")
        if ci is None or fi is None:
            continue
        groups[(int(ci), int(fi))].append(ep)

    episode_features: list[dict] = []
    total = len(episodes)
    done = 0

    for (ci, fi) in sorted(groups.keys()):
        eps = sorted(groups[(ci, fi)], key=lambda e: int(e["dataset_from_index"]))
        rel = Path(data_path_tpl.format(chunk_index=ci, file_index=fi))
        data_file = dataset_root / rel
        progress(f"  读取 {rel} ({len(eps)} episodes)")

        if not data_file.exists():
            for ep in eps:
                episode_features.append({
                    "episode_index": int(ep["episode_index"]),
                    "task": (ep.get("tasks") or [None])[0] if isinstance(ep.get("tasks"), list) else ep.get("tasks"),
                    "error": f"数据文件不存在: {data_file}",
                })
                done += 1
            continue

        # 一次读入整个 parquet, 只取需要的列
        table = pq.read_table(
            data_file, columns=["observation.state", "action", "timestamp", "episode_index"]
        )
        states = np.asarray(table["observation.state"].to_numpy(zero_copy_only=False).tolist(),
                            dtype=np.float64)
        actions = np.asarray(table["action"].to_numpy(zero_copy_only=False).tolist(),
                             dtype=np.float64)
        ts_all = np.asarray(table["timestamp"].to_numpy(zero_copy_only=False), dtype=np.float64)
        ep_all = np.asarray(table["episode_index"].to_numpy(zero_copy_only=False), dtype=np.int64)

        for ep in eps:
            ep_idx = int(ep["episode_index"])
            # 用 episode_index 列精确选取该 episode 的行。
            # 注意: 不能用 dataset_from_index 直接索引本文件, 因为它是「全局」行号
            # (包含之前数据文件的行), 且每个 episode 的 timestamp 都从 0 重新开始。
            mask = ep_all == ep_idx
            state = states[mask]
            action = actions[mask]
            ts = ts_all[mask]

            if state.shape[0] == 0:
                episode_features.append({
                    "episode_index": ep_idx,
                    "task": (ep.get("tasks") or [None])[0] if isinstance(ep.get("tasks"), list) else ep.get("tasks"),
                    "error": f"在 {rel} 中未找到 episode_index={ep_idx} 的行",
                })
                done += 1
                continue

            res = compute_episode_state_features(state, action, ts, fps)
            res = {
                "episode_index": ep_idx,
                "task": (ep.get("tasks") or [None])[0] if isinstance(ep.get("tasks"), list) else ep.get("tasks"),
                "length_frames": int(ep["length"]),
                **res,
            }
            # 行数不一致时给出提示 (元数据与实际数据不匹配)
            if state.shape[0] != int(ep["length"]):
                res["warning"] = f"实际帧数 {state.shape[0]} 与 meta.length {int(ep['length'])} 不一致"

            episode_features.append(res)
            done += 1
            progress(episode_progress_line(done, total, ep_idx, res))

    episode_features.sort(key=lambda r: r["episode_index"])

    # ---- 数据集整体参考范围 (各关节在所有 episode 上的 min/max) ----
    valid = [e for e in episode_features if "state" in e]
    d = len(state_names) if state_names else (len(valid[0]["state"]["min"]) if valid else 0)
    global_min = [min(e["state"]["min"][j] for e in valid) for j in range(d)] if valid else []
    global_max = [max(e["state"]["max"][j] for e in valid) for j in range(d)] if valid else []
    global_vel_max = [max(e["state"]["vel_max_abs"][j] for e in valid) for j in range(d)] if valid else []
    global_acc_max = [max(e["state"]["acc_max_abs"][j] for e in valid) for j in range(d)] if valid else []

    feature_report = {
        "dataset_path": str(dataset_root),
        "codebase_version": info.get("codebase_version"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fps": fps,
        "state_names": state_names,
        "static_vel": STATIC_VEL,
        "total_episodes": len(episode_features),
        # 全局参考范围, 便于人工设定筛选阈值
        "global_reference": {
            "state_min": global_min,
            "state_max": global_max,
            "vel_max_abs": global_vel_max,
            "acc_max_abs": global_acc_max,
        },
        "episodes": episode_features,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(feature_report, f, ensure_ascii=False, indent=2)

    # ---- 控制台打印分布摘要, 便于标定筛选阈值 ----
    progress("-" * 60)
    progress(f"完成, 用时 {time.time() - t0:.1f}s  episode={len(episode_features)}")
    names = state_names or [f"j{j}" for j in range(d)]
    progress("各关节全局状态范围 [min, max]:")
    for j, nm in enumerate(names):
        progress(f"    {nm:<20} [{global_min[j]:8.2f}, {global_max[j]:8.2f}]  "
                 f"速度峰值 {global_vel_max[j]:8.2f}  加速度峰值 {global_acc_max[j]:9.2f}")
    if valid:
        vm = sorted(max(e["state"]["vel_max_abs"]) for e in valid)
        am = sorted(max(e["state"]["acc_max_abs"]) for e in valid)
        progress(f"各 episode 最大速度峰值: 中位数 {vm[len(vm)//2]:.1f}  最大 {vm[-1]:.1f}")
        progress(f"各 episode 最大加速度峰值: 中位数 {am[len(am)//2]:.1f}  最大 {am[-1]:.1f}")
    progress(f"特征已写入: {output_path}")
    progress(f"下一步: python filter_state_features.py {dataset_root}")


if __name__ == "__main__":
    main()
