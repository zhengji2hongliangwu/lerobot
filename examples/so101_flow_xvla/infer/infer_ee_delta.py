#!/usr/bin/env python
# ============================================================================
# 加载时 delta（chunk-relative）EE6D checkpoint 推理 / 验证
# 对应 run_xvla_train_ee_delta.sh
# ============================================================================
# 等价于：
#   python xvla_ee_infer.py --expected-mode delta <你的参数>
#
# 用法：
#   python infer_ee_delta.py \
#     --policy-path <output>/checkpoints/best/pretrained_model \
#     --max-frames 100 --device cuda
#
#   # 更频繁重规划（推荐部署用 5~10，抑制 30 步开环漂移）
#   python infer_ee_delta.py --policy-path <...> --n-action-steps 10
#
# 说明：
#   · 模型输出 Δ，后处理自动执行 absolute = Δ + observation.state；
#   · checkpoint 里已带 Relative/AbsoluteActionsProcessorStep，直接加载即可；
#   · 如果误传了 absolute / chunk_delta 的 checkpoint，脚本会直接报错。
# ============================================================================

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xvla_ee_infer  # noqa: E402

if __name__ == "__main__":
    sys.argv = [sys.argv[0], *sys.argv[1:], "--expected-mode", "delta"]
    xvla_ee_infer.main()
