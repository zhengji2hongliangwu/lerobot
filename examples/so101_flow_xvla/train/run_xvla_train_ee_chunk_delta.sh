#!/usr/bin/env bash
# ============================================================================
# X-VLA EE6D 预计算 chunk-delta 训练启动脚本（pi05 风格 + eval_loss best 保存）
# ============================================================================
# 数据集必须先用 xvla_make_chunk_delta_dataset.py 生成：
#   action[300] = flatten([Δ[t,0], ..., Δ[t,29]])
#   Δ[t,k] = action[t+k] - state[t]（gripper 维除外）
#
# 用法：
#   bash run_xvla_train_ee_chunk_delta.sh
#   bash run_xvla_train_ee_chunk_delta.sh --steps=100 --batch_size=1
#   CONFIG_PATH=./other.yaml bash run_xvla_train_ee_chunk_delta.sh
#
# 训练结束后推理 / 验证：
#   python xvla_ee_infer.py --policy-path <output_dir>/checkpoints/best/pretrained_model
#   python xvla_ee_infer.py --policy-path <...> --dump-json ./rollout.json
# ============================================================================

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# 环境准备
# ---------------------------------------------------------------------------
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

# 权重与 tokenizer 已缓存时强制离线（需要下载新权重/数据时注释掉）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

export SWANLAB_API_KEY="${SWANLAB_API_KEY:-lxinhZyaQbBOWbcnFbfdX}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# ---------------------------------------------------------------------------
# 配置默认值
# ---------------------------------------------------------------------------
CONFIG_PATH="${CONFIG_PATH:-./xvla_ee_chunk_delta_config.yaml}"

# ---------------------------------------------------------------------------
# 启动训练
# ---------------------------------------------------------------------------
echo "=========================================="
echo " X-VLA EE6D chunk-delta training (best-by-eval)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " extra args: $*"
echo "=========================================="

python "${SCRIPT_DIR}/xvla_train_ee_chunk_delta.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
