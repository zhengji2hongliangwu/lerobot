#!/usr/bin/env bash
# ============================================================================
# X-VLA EE6D 训练：state + action 都归一化（pi0 式）
# ============================================================================
# 入口：xvla_train_ee_norm.py（内部强制 XVLA_NORMALIZE_STATE=1）
# 数据：预计算 chunk-delta（action=300 维）
#
# 用法：
#   bash run_xvla_train_ee_norm.sh
#   bash run_xvla_train_ee_norm.sh --steps=100 --batch_size=8
#   CONFIG_PATH=./other.yaml bash run_xvla_train_ee_norm.sh
# ============================================================================

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-lxinhZyaQbBOWbcnFbfdX}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

CONFIG_PATH="${CONFIG_PATH:-./xvla_ee_norm_config.yaml}"

echo "=========================================="
echo " X-VLA EE6D train (state + action normalized, best-by-eval)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " extra args: $*"
echo "=========================================="

python "${SCRIPT_DIR}/xvla_train_ee_norm.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
