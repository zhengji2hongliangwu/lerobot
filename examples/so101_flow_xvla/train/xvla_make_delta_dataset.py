#!/usr/bin/env python
# ============================================================================
# 末端位姿数据的 delta 统计 / per-step 残差数据集（仅分析用）
# ============================================================================
# ⚠️ 重要：本脚本生成的是 **per-row 残差**：
#       Δ[t] = action[t] - observation.state[t]        （同一帧）
#   它 **不能** 用于 pi05 的 chunk-relative delta 训练。
#   pi05 的 delta 是「动作块内所有步都减同一个当前 state」：
#       Δ[t, k] = action[t+k] - state[t]
#   这种语义依赖查询帧 t，无法按行写进 parquet，只能在加载时转换
#   （见 xvla_train_ee_delta.py / xvla_ee_delta_config.yaml）。
#
# 本脚本的用途：
#   1) --stats-only：只统计 per-step 残差的分布（mean/std/quantile），
#      用于检查 action 与 state 的对齐/标定偏差；
#   2) 不加 --stats-only：生成一个 per-step 残差数据集，
#      仅供可视化/离线分析，训练入口会识别 meta/delta_actions.json 并拒绝加载。
#
# 用法：
#   # 只统计（推荐）
#   python xvla_make_delta_dataset.py --src <绝对数据集> --stats-only
#
#   # 生成分析用数据集
#   python xvla_make_delta_dataset.py --src <绝对数据集> --dst <输出目录>
# ============================================================================

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MARKER_NAME = "delta_actions.json"
STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def _compute_stats(values: np.ndarray) -> dict[str, list[float]]:
    """按列计算 LeRobot 使用的统计量。"""
    stats: dict[str, list[float]] = {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [float(values.shape[0])],
    }
    for key, q in QUANTILES.items():
        stats[key] = np.quantile(values, q, axis=0).tolist()
    return stats


def _gripper_mask(action_names: list[str] | None, dim: int) -> np.ndarray:
    """返回需要做 delta 的维度掩码（gripper 维为 False）。"""
    mask = np.ones(dim, dtype=bool)
    if action_names:
        for i, name in enumerate(action_names[:dim]):
            if "gripper" in str(name).lower():
                mask[i] = False
    else:
        # 没有维度名时按约定：最后一维是 gripper
        mask[-1] = False
    return mask


def _read_action_names(info: dict) -> list[str] | None:
    action = (info.get("features") or {}).get("action") or {}
    names = action.get("names")
    if isinstance(names, dict) and all(isinstance(g, (list, tuple)) for g in names.values()):
        names = [n for g in names.values() for n in g]
    return list(names) if names else None


def _link_or_copy(src: Path, dst: Path) -> None:
    """优先硬链接（同盘零拷贝），失败则复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        import os

        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _link_tree(src: Path, dst: Path) -> None:
    """递归硬链接/复制整棵目录（用于 videos/）。"""
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            _link_or_copy(item, target)


def _convert_data_parquet(path: Path, dst_path: Path, dim: int, mask: np.ndarray) -> np.ndarray:
    """重写单个 data parquet 的 action 列，返回该文件的 delta action（用于全局统计）。"""
    table = pq.read_table(path)
    action = np.stack(table.column("action").to_pylist()).astype(np.float64)
    state = np.stack(table.column("observation.state").to_pylist()).astype(np.float64)
    if action.shape[1] != dim or state.shape[1] != dim:
        raise ValueError(f"{path}: action/state 维度与 info.json（{dim}）不一致")

    delta = action.copy()
    delta[:, mask] = action[:, mask] - state[:, mask]

    field = table.schema.field("action")
    flat = pa.array(delta.reshape(-1).astype(np.float32), type=field.type.value_type)
    new_column = pa.FixedSizeListArray.from_arrays(flat, list_size=field.type.list_size)
    table = table.set_column(table.schema.get_field_index("action"), field, new_column)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_path)
    return delta


def _convert_episodes_parquet(
    src_path: Path, dst_path: Path, delta_actions: np.ndarray, dim: int
) -> None:
    """重算每个 episode 的 stats/action/*。"""
    table = pq.read_table(src_path)
    from_idx = table.column("dataset_from_index").to_pylist()
    to_idx = table.column("dataset_to_index").to_pylist()

    per_episode_stats = []
    for start, end in zip(from_idx, to_idx, strict=True):
        per_episode_stats.append(_compute_stats(delta_actions[start:end]))

    for stat_key in STAT_KEYS:
        col_name = f"stats/action/{stat_key}"
        if col_name not in table.column_names:
            continue
        field = table.schema.field(col_name)
        values = [ep[stat_key] for ep in per_episode_stats]
        # count 在 episodes 里是 list<int64>
        if stat_key == "count":
            values = [[int(v[0])] for v in values]
        new_column = pa.array(values, type=field.type)
        table = table.set_column(table.schema.get_field_index(col_name), field, new_column)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_path)


def _read_action_state(src_root: Path) -> tuple[np.ndarray, np.ndarray]:
    actions, states = [], []
    for file in sorted((src_root / "data").rglob("*.parquet")):
        table = pq.read_table(file, columns=["action", "observation.state"])
        actions.append(np.stack(table.column("action").to_pylist()).astype(np.float64))
        states.append(np.stack(table.column("observation.state").to_pylist()).astype(np.float64))
    if not actions:
        raise FileNotFoundError(f"未找到 data parquet: {src_root / 'data'}")
    return np.concatenate(actions, axis=0), np.concatenate(states, axis=0)


def _print_stats(title: str, values: np.ndarray) -> None:
    stats = _compute_stats(values)
    print(title)
    for key in ("mean", "std", "min", "max"):
        print(f"  {key:4s}: {[round(float(x), 5) for x in stats[key]]}")


def _chunk_relative_delta(
    actions: np.ndarray, states: np.ndarray, mask: np.ndarray, chunk_size: int, max_samples: int = 500
) -> np.ndarray:
    """Δ[t,k] = action[t+k] - state[t]（gripper 维除外），复刻训练时的真实目标。"""
    n = len(actions)
    n_win = max(1, n - chunk_size + 1)
    step = max(1, n_win // max_samples)
    idx = np.arange(0, n_win, step)
    chunks = []
    for k in range(chunk_size):
        delta = actions[idx + k].copy()
        delta[:, mask] = actions[idx + k][:, mask] - states[idx][:, mask]
        chunks.append(delta)
    return np.concatenate(chunks, axis=0)


def convert(
    src_root: Path,
    dst_root: Path | None = None,
    overwrite: bool = False,
    stats_only: bool = False,
    chunk_size: int = 30,
) -> None:
    """
    stats_only=True：只打印 per-step 残差 与 chunk-relative delta 的统计量；
    stats_only=False：额外生成 per-step 残差数据集（仅分析用，不能用于训练）。
    """
    if not (src_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"不是 LeRobot 数据集（缺少 meta/info.json）: {src_root}")

    info = json.loads((src_root / "meta" / "info.json").read_text())
    dim = int(np.prod(info["features"]["action"]["shape"]))
    action_names = _read_action_names(info)
    mask = _gripper_mask(action_names, dim)

    actions, states = _read_action_state(src_root)
    print(f"[delta] source : {src_root}")
    print(f"[delta] action dim={dim}, action names={action_names}")
    print(f"[delta] gripper dims={[i for i, m in enumerate(mask) if not m]}")
    print(f"[delta] frames={len(actions)}")

    # (a) 每帧自己的残差：Δ[t] = a[t] - s[t]
    per_step = actions.copy()
    per_step[:, mask] = actions[:, mask] - states[:, mask]
    _print_stats("[delta] per-step residual Δ[t]=a[t]-s[t]（本脚本生成的数据集用的就是它）", per_step)

    # (b) 训练真正使用的 chunk-relative delta：Δ[t,k] = a[t+k] - s[t]
    chunk_delta = _chunk_relative_delta(actions, states, mask, chunk_size)
    _print_stats(
        f"[delta] chunk-relative Δ[t,k]=a[t+k]-s[t]（chunk_size={chunk_size}，训练目标）", chunk_delta
    )

    if stats_only:
        print("[delta] stats-only：未写数据集")
        return

    if dst_root is None:
        raise ValueError("非 stats-only 模式必须指定 --dst")
    if dst_root.exists() and any(dst_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"目标目录已存在且非空（加 --overwrite 覆盖）: {dst_root}")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    delta_dims = [i for i, keep in enumerate(mask) if keep]
    gripper_dims = [i for i, keep in enumerate(mask) if not keep]

    print(f"[delta] 目标目录 : {dst_root}（⚠️ per-step 残差数据集，仅供分析，不能用于训练）")

    # 1) data/*.parquet：重写 action 并累计 delta 值
    delta_chunks = []
    for src_file in sorted((src_root / "data").rglob("*.parquet")):
        rel = src_file.relative_to(src_root)
        delta_chunks.append(_convert_data_parquet(src_file, dst_root / rel, dim, mask))
    delta_all = np.concatenate(delta_chunks, axis=0)

    # 2) meta/：复制并重算 action stats
    shutil.copytree(src_root / "meta", dst_root / "meta", dirs_exist_ok=True)
    stats = json.loads((src_root / "meta" / "stats.json").read_text())
    stats["action"] = _compute_stats(delta_all)
    (dst_root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2))

    for src_file in sorted((src_root / "meta" / "episodes").rglob("*.parquet")):
        rel = src_file.relative_to(src_root)
        _convert_episodes_parquet(src_file, dst_root / rel, delta_all, dim)

    # 3) videos/：硬链接或复制，不重新编码
    if (src_root / "videos").is_dir():
        _link_tree(src_root / "videos", dst_root / "videos")

    # 4) 标记文件：训练入口据此拒绝 per-step 残差数据集
    marker = {
        "format": "ee6d_per_step_residual_v1",
        "source_root": str(src_root.resolve()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "action_dim": dim,
        "action_names": action_names,
        "delta_dims": delta_dims,
        "gripper_dims": gripper_dims,
        "state_reference": "observation.state (same frame)",
        "note": (
            "per-row residual delta=action[t]-state[t]; NOT pi05 chunk-relative. "
            "analysis only; use the absolute dataset with xvla_train_ee_delta.py for training."
        ),
    }
    (dst_root / "meta" / MARKER_NAME).write_text(json.dumps(marker, indent=2))

    print("[delta] action stats (delta vs 原绝对值):")
    for key in ("mean", "std"):
        print(f"  {key:5s} delta : {[round(float(x), 5) for x in stats['action'][key]]}")
    print(f"[delta] 完成，共 {delta_all.shape[0]} 帧 -> {dst_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 / 生成 per-step 残差数据集（仅分析用）")
    parser.add_argument("--src", required=True, help="源数据集根目录（含 meta/data/videos）")
    parser.add_argument("--dst", default=None, help="输出数据集根目录（stats-only 时可省略）")
    parser.add_argument("--overwrite", action="store_true", help="目标存在时覆盖")
    parser.add_argument("--stats-only", action="store_true", help="只打印统计量，不写数据集（推荐）")
    parser.add_argument("--chunk-size", type=int, default=30, help="统计 chunk-relative delta 时用的动作块长度")
    args = parser.parse_args()

    convert(
        Path(args.src),
        Path(args.dst) if args.dst else None,
        overwrite=args.overwrite,
        stats_only=args.stats_only,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
