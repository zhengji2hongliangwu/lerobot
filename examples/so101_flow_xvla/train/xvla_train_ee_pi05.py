#!/usr/bin/env python
# ============================================================================
# X-VLA EE6D 训练入口：pi05 / OpenPI 归一化口径完全对齐
# ============================================================================
# 数据集与 xvla_train_ee_chunk_delta.py 完全相同（预计算 chunk-delta）：
#   action[300] = flatten([Δ[t,0], ..., Δ[t,29]])
#   Δ[t,k] = action[t+k] - state[t]（gripper 维除外）
#   统计量在生成数据集时重算（meta/chunk_delta.json）
#
# 本入口不改任何旧文件，只在导入后覆盖 3 个开关，使行为与 OpenPI 一致：
#   1) state 也做 z-score（pi05 无条件归一化 state）
#   2) 归一化公式改为 (x - mean) / (std + 1e-6)（OpenPI Normalize 原式）
#   3) 损失权重统一为 XYZ×1.0 / ROT×1.0（pi05 全维统一 MSE）
#
# 仍然无法对齐的一项（X-VLA 头部硬约束）：
#   gripper 不归一化、保持 [0,1] 走 BCE。pi05 会对 gripper 也 z-score 并用 MSE。
#   要改需要自定义 action space，会偏离 xvla-base 的预训练头。
#
# 用法：
#   bash run_xvla_train_ee_pi05.sh
#   python xvla_train_ee_pi05.py --config_path ./xvla_ee_pi05_config.yaml
# ============================================================================

from __future__ import annotations

import os

# 必须在 import 实现模块之前设置：模块导入时会读取这个开关
os.environ.setdefault("XVLA_NORMALIZE_STATE", "1")

import torch  # noqa: E402

import xvla_chunk_delta_processor as _cdp  # noqa: E402
import xvla_train_ee_chunk_delta as _impl  # noqa: E402
from lerobot.policies.xvla.action_hub import EE6DActionSpace  # noqa: E402

# 1) state 无条件归一化：_install_chunk_hooks 在调用时读模块全局，改这里即生效
_impl.NORMALIZE_STATE = True


# 2) OpenPI Normalize 的精确公式：(x - mean) / (std + 1e-6)
#    ChunkDeltaNormStep / UnnormStep 内部通过模块全局名调用 _stats_tensors，
#    因此替换该名字即可同时作用于归一化与反归一化（互为精确逆运算）。
def _pi05_stats_tensors(
    mean: list[float], std: list[float], dims: int, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = torch.tensor(mean[:dims], dtype=like.dtype, device=like.device)
    s = torch.tensor(std[:dims], dtype=like.dtype, device=like.device) + 1e-6
    return m, s


_cdp._stats_tensors = _pi05_stats_tensors

# 3) 统一损失权重：z-score 后各维已是 O(1)，pi05 对全维用同一权重
EE6DActionSpace.XYZ_SCALE = float(os.environ.get("XVLA_XYZ_SCALE", "1.0"))
EE6DActionSpace.ROT_SCALE = float(os.environ.get("XVLA_ROT_SCALE", "1.0"))

print(
    "[pi05-align] state z-score = ON | eps = std + 1e-6 | "
    f"loss XYZ={EE6DActionSpace.XYZ_SCALE} ROT={EE6DActionSpace.ROT_SCALE} | "
    "gripper = [0,1] + BCE（X-VLA 头部约束，不归一化）"
)

if __name__ == "__main__":
    _impl._best._base.main()
