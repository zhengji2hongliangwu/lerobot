#!/usr/bin/env python
# ============================================================================
# X-VLA EE6D 训练入口：state + action 都归一化（pi0 式）
# ============================================================================
# 数据：xvla_make_chunk_delta_dataset.py 生成的预计算 chunk-delta 数据集
#   action[300] = flatten([Δ[t,0], ..., Δ[t,29]])
#
# 预处理（ChunkDeltaNormStep）：
#   1) 缓存原始 observation.state（给后处理还原用）
#   2) observation.state 做 z-score（10 维，统计量来自数据集）
#   3) action 前 9 维做 z-score，gripper 保持 [0,1]
#
# 后处理：
#   1) ChunkDeltaUnnormStep：action 前 9 维反归一化
#   2) AbsoluteActionsProcessorStep：用「原始 state」执行 absolute = Δ + state
#
# 与 xvla_train_ee_chunk_delta.py 的区别：只是把 state 也归一化了。
# 注意：xvla-base 预训练时 STATE=IDENTITY，本变体改变了 proprio 尺度。
#
# 用法：
#   bash run_xvla_train_ee_norm.sh
#   python xvla_train_ee_norm.py --config_path ./xvla_ee_norm_config.yaml
# ============================================================================

from __future__ import annotations

import os

# 必须在 import 实现模块之前设置，模块导入时会读取这个开关
os.environ["XVLA_NORMALIZE_STATE"] = "1"

import xvla_train_ee_chunk_delta as _impl  # noqa: E402

# 双保险：即使模块已被 import，也强制打开
_impl.NORMALIZE_STATE = True

if __name__ == "__main__":
    _impl._best._base.main()
