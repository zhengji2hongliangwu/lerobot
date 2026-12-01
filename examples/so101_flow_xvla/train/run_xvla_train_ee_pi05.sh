#!/usr/bin/env bash
# ============================================================================
# X-VLA EE6D 预计算 chunk-delta 训练启动脚本 · pi05/OpenPI 归一化对齐版
# ============================================================================
# 与 run_xvla_train_ee_chunk_delta.sh 的差别：
#   入口换成 xvla_train_ee_pi05.py，它会强制：
#     · state 也做 z-score（OpenPI Normalize 无条件归一化 state）
#     · (x - mean) / (std + 1e-6)（OpenPI Normalize 原式）
#     · 损失权重 XYZ×1.0 / ROT×1.0（pi05 全维统一 MSE）
#   数据集仍是 chunk30 delta（gripper 保持 [0,1] + BCE，X-VLA 头部约束）。
#
# 用法：
#   bash run_xvla_train_ee_pi05.sh
#   bash run_xvla_train_ee_pi05.sh --steps=100 --batch_size=1
#   CONFIG_PATH=./other.yaml bash run_xvla_train_ee_pi05.sh
#
# 训练结束后推理 / 验证：
#   python xvla_ee_infer.py --policy-path <output_dir>/checkpoints/best/pretrained_model
#   python ../../../../xvla_lerobot_ex/my_infer/infer_ee_pi05.py --policy-path <...>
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

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

export SWANLAB_API_KEY="${SWANLAB_API_KEY:-lxinhZyaQbBOWbcnFbfdX}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# pi05 对齐开关（入口内部已强制，这里显式写出便于排查）
export XVLA_NORMALIZE_STATE=1
export XVLA_XYZ_SCALE="${XVLA_XYZ_SCALE:-1.0}"
export XVLA_ROT_SCALE="${XVLA_ROT_SCALE:-1.0}"

# ---------------------------------------------------------------------------
# 配置默认值
# ---------------------------------------------------------------------------
CONFIG_PATH="${CONFIG_PATH:-./xvla_ee_pi05_config.yaml}"

# ---------------------------------------------------------------------------
# 启动训练
# ---------------------------------------------------------------------------
echo "=========================================="
echo " X-VLA EE6D pi05-aligned training (best-by-eval)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " extra args: $*"
echo "=========================================="

python "${SCRIPT_DIR}/xvla_train_ee_pi05.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
