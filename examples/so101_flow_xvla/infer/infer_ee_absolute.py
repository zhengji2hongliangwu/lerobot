#!/usr/bin/env python
# ============================================================================
# 绝对动作 EE6D checkpoint 推理 / 验证（对应 run_xvla_train_ee.sh）
# ============================================================================
# 等价于：
#   python xvla_ee_infer.py --expected-mode absolute <你的参数>
#
# 用法：
#   python infer_ee_absolute.py \
#     --policy-path <output>/checkpoints/best/pretrained_model \
#     --max-frames 100 --device cuda
#
#   # 导出绝对位姿 + 可选 IK
#   python infer_ee_absolute.py --policy-path <...> \
#     --ik-config ./infer_config.yaml --dump-json ./rollout.json
#
# 说明：
#   · 该 checkpoint 直接输出绝对末端位姿，后处理不做 delta 还原；
#   · 如果误传了 delta / chunk_delta 的 checkpoint，脚本会直接报错。
# ============================================================================

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xvla_ee_infer  # noqa: E402

if __name__ == "__main__":
    sys.argv = [sys.argv[0], *sys.argv[1:], "--expected-mode", "absolute"]
    xvla_ee_infer.main()
