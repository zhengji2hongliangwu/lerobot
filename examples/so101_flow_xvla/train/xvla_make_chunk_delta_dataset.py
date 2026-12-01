#!/usr/bin/env python
# ============================================================================
# 生成固定 chunk 长度的 EE delta 数据集（pi05/OpenPI 风格，离线预计算）
# ============================================================================
# 输入：绝对动作数据集（action/state 均为 10 维绝对末端位姿）
# 输出：同一数据集，但 action 变成 [chunk_size * 10] 的扁平 chunk：
#
#   Δ[t,k,d] = action[t+k,d] - observation.state[t,d]   (d=0..8)
#   Δ[t,k,9] = action[t+k,9]                            (gripper 绝对值)
#
#   action[t] = flatten([Δ[t,0], Δ[t,1], ..., Δ[t,K-1]])   # 300 维
#
# 末尾不足 K 步的帧用「重复最后一个 action」补齐（与 LeRobot 内置
# delta_timestamps 的 episode 边界行为一致）。
#
# 同时重算：
#   · meta/stats.json 的 action 统计量（300 维）
#   · meta/episodes/*/stats/action/*（300 维）
#   · meta/chunk_delta.json：10 维逐通道 mean/std/min/max/q01/q99 + 元信息
#
# 图像/视频不动（逐行一一对应，硬链接复用）。
#
# 用法：
#   python xvla_make_chunk_delta_dataset.py \
#     --src /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d \
#     --dst /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d_chunk30_delta \
#     --chunk-size 30
# ============================================================================

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MARKER_NAME = "chunk_delta.json"
STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def _compute_stats(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values, dtype=np.float64)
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


def _read_action_names(info: dict) -> list[str] | None:
    action = (info.get("features") or {}).get("action") or {}
    names = action.get("names")
    if isinstance(names, dict) and all(isinstance(g, (list, tuple)) for g in names.values()):
        names = [n for g in names.values() for n in g]
    return list(names) if names else None


def _default_names(dim: int) -> list[str]:
    return [
        "arm.pos.x_m",
        "arm.pos.y_m",
        "arm.pos.z_m",
        "arm.rot6d.R00",
        "arm.rot6d.R10",
        "arm.rot6d.R20",
        "arm.rot6d.R01",
        "arm.rot6d.R11",
        "arm.rot6d.R21",
        "arm.gripper_norm",
    ][:dim]


def _gripper_mask(action_names: list[str] | None, dim: int) -> np.ndarray:
    mask = np.ones(dim, dtype=bool)
    if action_names:
        for i, name in enumerate(action_names[:dim]):
            if "gripper" in str(name).lower():
                mask[i] = False
    else:
        mask[-1] = False
    return mask


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _link_tree(src: Path, dst: Path) -> None:
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            _link_or_copy(item, target)


def _build_chunks(
    actions: np.ndarray,
    states: np.ndarray,
    episode_index: np.ndarray,
    frame_index: np.ndarray,
    mask: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """返回 (N, chunk_size, D) 的 chunk-relative delta。"""
    n, dim = actions.shape
    out = np.empty((n, chunk_size, dim), dtype=np.float32)

    for ep in np.unique(episode_index):
        rows = np.where(episode_index == ep)[0]
        rows = rows[np.argsort(frame_index[rows])]
        ep_actions = actions[rows]
        ep_states = states[rows]
        length = len(rows)

        for t in range(length):
            future = np.minimum(np.arange(chunk_size), length - 1 - t) + t
            chunk = ep_actions[future].copy()
            chunk[:, mask] -= ep_states[t, mask]
            out[rows[t]] = chunk.astype(np.float32)

    return out


def _write_data_files(
    src_root: Path,
    dst_root: Path,
    action_all: np.ndarray,
    chunk_size: int,
    dim: int,
) -> None:
    """按原文件顺序切分并重写 data/*.parquet 的 action 列。"""
    offset = 0
    list_size = chunk_size * dim
    for src_file in sorted((src_root / "data").rglob("*.parquet")):
        rel = src_file.relative_to(src_root)
        table = pq.read_table(src_file)
        n_rows = table.num_rows
        block = action_all[offset : offset + n_rows]
        offset += n_rows

        flat = pa.array(block.reshape(-1).astype(np.float32), type=pa.float32())
        new_column = pa.FixedSizeListArray.from_arrays(flat, list_size=list_size)
        new_field = pa.field("action", pa.list_(pa.float32(), list_size))

        idx = table.schema.get_field_index("action")
        table = table.set_column(idx, new_field, new_column)

        dst_file = dst_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst_file)

    if offset != action_all.shape[0]:
        raise RuntimeError(f"data 行数不一致: 写入 {offset}, 实际 {action_all.shape[0]}")


def _rewrite_episode_stats(
    src_root: Path, dst_root: Path, action_all: np.ndarray
) -> None:
    for src_file in sorted((src_root / "meta" / "episodes").rglob("*.parquet")):
        rel = src_file.relative_to(src_root)
        table = pq.read_table(src_file)
        starts = table.column("dataset_from_index").to_pylist()
        ends = table.column("dataset_to_index").to_pylist()

        per_episode = [_compute_stats(action_all[s:e]) for s, e in zip(starts, ends, strict=True)]

        for stat_key in STAT_KEYS:
            col = f"stats/action/{stat_key}"
            if col not in table.column_names:
                continue
            field = table.schema.field(col)
            values = [ep[stat_key] for ep in per_episode]
            if stat_key == "count":
                values = [[int(v[0])] for v in values]
            table = table.set_column(
                table.schema.get_field_index(col), field, pa.array(values, type=field.type)
            )

        dst_file = dst_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst_file)


def convert(
    src_root: Path,
    dst_root: Path,
    chunk_size: int = 30,
    overwrite: bool = False,
) -> None:
    if not (src_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"不是 LeRobot 数据集（缺少 meta/info.json）: {src_root}")

    info = json.loads((src_root / "meta" / "info.json").read_text())
    dim = int(np.prod(info["features"]["action"]["shape"]))
    action_names = _read_action_names(info) or _default_names(dim)
    mask = _gripper_mask(action_names, dim)

    files = sorted((src_root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到 data parquet: {src_root / 'data'}")

    tables = [pq.read_table(f) for f in files]
    table = pa.concat_tables(tables)
    actions = np.stack(table.column("action").to_pylist()).astype(np.float64)
    states = np.stack(table.column("observation.state").to_pylist()).astype(np.float64)
    episode_index = np.asarray(table.column("episode_index").to_pylist())
    frame_index = np.asarray(table.column("frame_index").to_pylist())

    if actions.shape[1] != dim or states.shape[1] != dim:
        raise ValueError(f"action/state 维度与 info.json（{dim}）不一致")

    print(f"[chunk-delta] source      : {src_root}")
    print(f"[chunk-delta] frames      : {len(actions)}")
    print(f"[chunk-delta] chunk_size  : {chunk_size}")
    print(f"[chunk-delta] action dim  : {dim}, gripper dims={np.where(~mask)[0].tolist()}")

    chunks = _build_chunks(actions, states, episode_index, frame_index, mask, chunk_size)
    action_all = chunks.reshape(len(actions), chunk_size * dim)

    # 10 维逐通道统计（训练归一化真正使用的）
    flat_dims = chunks.reshape(-1, dim)
    delta_stats = _compute_stats(flat_dims)

    if dst_root.exists() and any(dst_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"目标目录已存在且非空（加 --overwrite 覆盖）: {dst_root}")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    _write_data_files(src_root, dst_root, action_all, chunk_size, dim)

    # meta/：复制后更新 info / stats / episodes
    shutil.copytree(src_root / "meta", dst_root / "meta", dirs_exist_ok=True)

    info["features"]["action"]["shape"] = [chunk_size * dim]
    info["features"]["action"]["names"] = [
        f"chunk{k}.{name}" for k in range(chunk_size) for name in action_names
    ]
    (dst_root / "meta" / "info.json").write_text(json.dumps(info, indent=2))

    stats_path = src_root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats["action"] = _compute_stats(action_all)
    (dst_root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2))

    _rewrite_episode_stats(src_root, dst_root, action_all)

    if (src_root / "videos").is_dir():
        _link_tree(src_root / "videos", dst_root / "videos")

    marker = {
        "format": "ee6d_chunk_delta_v1",
        "source_root": str(src_root.resolve()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "chunk_size": chunk_size,
        "action_dim": dim,
        "action_layout": "flatten([delta_k0, ..., delta_kK-1])",
        "action_names": action_names,
        "diff_mask": mask.tolist(),
        "gripper_dims": np.where(~mask)[0].tolist(),
        "padding": "repeat_last_action",
        "state_reference": "observation.state[t] (query frame)",
        "stats": delta_stats,
        "note": (
            "delta[t,k]=action[t+k]-state[t] for non-gripper dims; "
            "gripper kept absolute; train with xvla_train_ee_chunk_delta.py"
        ),
    }
    (dst_root / "meta" / MARKER_NAME).write_text(json.dumps(marker, indent=2))

    print("[chunk-delta] 10-dim delta stats:")
    for key in ("mean", "std", "min", "max"):
        print(f"  {key:4s}: {[round(float(x), 5) for x in delta_stats[key]]}")
    print(f"[chunk-delta] 完成 -> {dst_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成固定 chunk 长度的 EE delta 数据集")
    parser.add_argument("--src", required=True, help="绝对动作数据集根目录")
    parser.add_argument("--dst", required=True, help="输出数据集根目录")
    parser.add_argument("--chunk-size", type=int, default=30, help="动作块长度（默认 30）")
    parser.add_argument("--overwrite", action="store_true", help="目标存在时覆盖")
    args = parser.parse_args()

    convert(
        Path(args.src),
        Path(args.dst),
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
