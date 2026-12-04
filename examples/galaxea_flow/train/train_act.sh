#!/usr/bin/env bash
# ============================================================================
# ACT 微调启动脚本 —— 调用同目录 train.py（YAML 驱动）
# ============================================================================
# 用法（在仓库根目录）：
#   bash examples/galaxea_flow/train/train_act.sh
#   CONFIG=examples/galaxea_flow/train/train_act.yaml \
#   bash examples/galaxea_flow/train/train_act.sh --steps=5000 --batch_size=4
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${CONFIG:-examples/galaxea_flow/train/train_act.yaml}"

echo "=========================================="
echo " ACT finetune"
echo " config: ${CONFIG}"
echo " extra : $*"
echo "=========================================="

python examples/galaxea_flow/train/train.py --config "${CONFIG}" "$@"
