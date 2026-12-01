#!/usr/bin/env bash
# ============================================================================
# X-VLA 末端位姿 delta-action 训练启动脚本（pi05 风格 + eval_loss best 保存）
# ============================================================================
# delta 语义（加载时按 chunk 计算，与 OpenPI/pi05 一致）：
#   Δ[t,k] = action[t+k] - observation.state[t]   （k=0..29，gripper 维除外）
#   推理时：absolute = Δ + state[t]
#   训练数据直接用绝对动作数据集（pickup_put_trimmed_ee_rot6d），无需离线转换。
#
# 用法：
#   bash run_xvla_train_ee_delta.sh                              # 使用 xvla_ee_delta_config.yaml
#   bash run_xvla_train_ee_delta.sh --steps=100 --batch_size=1   # 临时覆盖任意 CLI 参数
#   CONFIG_PATH=./other_delta.yaml bash run_xvla_train_ee_delta.sh
#
# 说明：
#   · 入口是 xvla_train_ee_delta.py：校验数据集为绝对动作，插入
#     RelativeActionsProcessorStep(enabled=True) + AbsoluteActionsProcessorStep；
#   · 周期 checkpoint 按 save_freq 保存；eval_loss 刷新最低时另存 checkpoints/best。
#
# 训练结束后推理 / 验证：
#   python xvla_ee_infer.py --policy-path <output_dir>/checkpoints/best/pretrained_model
#   python xvla_ee_infer.py --policy-path <...> --dump-json ./rollout.json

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

# ---------------------------------------------------------------------------
# 配置默认值
# ---------------------------------------------------------------------------
CONFIG_PATH="${CONFIG_PATH:-./xvla_ee_delta_config.yaml}"

# ---------------------------------------------------------------------------
# 启动训练
# ---------------------------------------------------------------------------
echo "=========================================="
echo " X-VLA EE6D delta-action training (best-by-eval)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " extra args: $*"
echo "=========================================="

python "${SCRIPT_DIR}/xvla_train_ee_delta.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
