#!/usr/bin/env bash
# ============================================================================
# X-VLA 末端位姿（EE6D）训练启动脚本 —— 保存 eval_loss 最优模型（best）
# ============================================================================
# 用法：
#   bash run_xvla_train_ee.sh                              # 使用 xvla_ee_config.yaml
#   bash run_xvla_train_ee.sh --steps=100 --batch_size=1   # 临时覆盖任意 CLI 参数
#   CONFIG_PATH=./other.yaml bash run_xvla_train_ee.sh     # 换配置
#
# 说明：
#   · 入口是 xvla_train_best.py（与 run_xvla_train_best.sh 同一套逻辑）：
#     周期 checkpoint 照常按 save_freq 保存；此外每当 eval_loss 刷新历史最低，
#     就把当前模型独立落盘到 checkpoints/best/pretrained_model（覆盖式），
#     并写 checkpoints/best_model.json。
#   · 末端位姿相关配置全部在 xvla_ee_config.yaml（action_mode=ee6d 等）。
#   · CLI 参数优先级高于 yaml。
#
# 训练结束后用最优模型评测/部署：
#   --policy.path=<output_dir>/checkpoints/best/pretrained_model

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

# 权重与 tokenizer 已缓存时强制离线，避免每次启动联网校验超时。
# 需要下载新权重/数据时注释掉这两行。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

# SwanLab / WandB 日志后端（无外网时把 yaml 里 wandb.mode 改成 offline）
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-lxinhZyaQbBOWbcnFbfdX}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# ---------------------------------------------------------------------------
# 配置默认值
# ---------------------------------------------------------------------------
CONFIG_PATH="${CONFIG_PATH:-./xvla_ee_config.yaml}"

# ---------------------------------------------------------------------------
# 启动训练
# ---------------------------------------------------------------------------
echo "=========================================="
echo " X-VLA EE6D training (save best-by-eval)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " extra args: $*"
echo "=========================================="

python "${SCRIPT_DIR}/xvla_train_best.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
