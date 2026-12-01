#!/usr/bin/env python
# ============================================================================
# pi05 对齐（state + action 归一化）EE6D checkpoint 推理 / 验证
# 对应训练入口：run_xvla_train_ee_pi05.sh（chunk-delta + state z-score + 统一权重）
# ============================================================================
# 等价于：
#   python xvla_ee_infer.py --expected-mode chunk_delta <你的参数>
#
# 用法：
#   python infer_ee_pi05.py \
#     --policy-path <output>/checkpoints/best/pretrained_model \
#     --max-frames 100 --device cuda
#
#   # 导出绝对位姿 + 可选 IK
#   python infer_ee_pi05.py --policy-path <...> \
#     --ik-config ./infer_config.yaml --dump-json ./rollout.json
#
# 说明：
#   · checkpoint 的 preprocessor 会把 state / action 都归一化；
#   · 后处理先用原始 state 做 absolute = Δ + state，再输出绝对位姿；
#   · 与 infer_ee_norm.py 的 checkpoint 格式相同（normalize_state=True），
#     本脚本只是把「pi05 对齐」这条产物线单独命名，便于对号入座；
#   · 如果误传了其他动作模式的 checkpoint，脚本会直接报错。
# ============================================================================

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xvla_ee_infer  # noqa: E402

if __name__ == "__main__":
    sys.argv = [sys.argv[0], *sys.argv[1:], "--expected-mode", "chunk_delta"]
    xvla_ee_infer.main()
