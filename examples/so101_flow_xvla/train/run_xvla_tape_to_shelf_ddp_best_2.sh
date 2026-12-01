#!/usr/bin/env bash
# ============================================================================
# X-VLA 双卡训练启动脚本（tape_to_shelf_trimmed，DDP + 保存 eval_loss 最低模型）
# ============================================================================
# 用法：
#   bash run_xvla_tape_to_shelf_ddp.sh                          # 默认 2 卡 + tape_to_shelf 配置
#   bash run_xvla_tape_to_shelf_ddp.sh --batch_size=16          # 保持等效 batch=32
#   bash run_xvla_tape_to_shelf_ddp.sh --steps=500              # 冒烟
#   NPROC_PER_NODE=2 CUDA_VISIBLE_DEVICES=2,1 bash run_xvla_tape_to_shelf_ddp.sh
#   CONFIG_PATH=./xxx.yaml bash run_xvla_tape_to_shelf_ddp.sh   # 换成别的 yaml
#
# 说明：
#   · 入口仍是 xvla_train_best.py —— 每当 eval_loss 刷新历史最低，就把当前模型独立落盘到
#     checkpoints/best/（覆盖式），并写 best_model.json；周期 checkpoint 逻辑不变。
#   · 用 torchrun 启动：所有 parallelism 字段留默认时，resolve() 会自动填
#     dp_replicate=NPROC_PER_NODE、dp_shard=1，即纯 DDP（权重每卡一份）。
#     不要传 --parallelism.dp_shard（FSDP 分片场景下 best 无法仅由主进程保存，会跳过落盘）。
#   · batch_size 是每张卡的 batch。yaml 里是 32，双卡等效 64；
#     想保持单卡等效 32 就追加 --batch_size=16（学习率也可维持 yaml 的 1e-4）。
#   · CLI 参数优先级高于 yaml，可任意追加/覆盖。
#
# 训练结束后用最优模型评测/部署：
#   --policy.path=<output_dir>/checkpoints/best/pretrained_model

# 若被 sh(dash) 执行，自动改用 bash 重新执行自身
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# 环境准备（与 run_xvla_train_best.sh 保持一致）
# ---------------------------------------------------------------------------
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

# 关键：facebook/bart-large tokenizer 与 lerobot/xvla-base 权重均已在本地 HF 缓存，
# 强制离线避免启动时联网校验失败（需要下载新权重时注释掉下面两行）。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# SwanLab / WandB：日志后端。无外网时把 yaml 里的 wandb.mode 改为 offline
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-lxinhZyaQbBOWbcnFbfdX}"

# 双卡时每个进程的线程数建议减半（默认 2 进程 × 4 workers）
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# ---------------------------------------------------------------------------
# 配置默认值
# ---------------------------------------------------------------------------
# 卡号：当前 GPU2 空闲、GPU1 约 29GB 空闲；GPU0/3 已被其他进程占用，按需改
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"

NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
CONFIG_PATH="${CONFIG_PATH:-./xvla_tape_to_shelf_config_best_2.yaml}"

# ---------------------------------------------------------------------------
# 前置检查
# ---------------------------------------------------------------------------
if ! command -v torchrun >/dev/null 2>&1; then
    echo "[error] 未找到 torchrun，请先 conda activate lerobot（或确认 torch 已安装）" >&2
    exit 1
fi

if [ ! -f "${CONFIG_PATH}" ]; then
    echo "[error] 配置文件不存在: ${CONFIG_PATH}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 启动训练（torchrun --standalone 自动选空闲端口，单机无需手工指定 rendezvous）
# ---------------------------------------------------------------------------
echo "=========================================="
echo " X-VLA training (DDP + save best-by-eval checkpoint)"
echo " config: ${CONFIG_PATH}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " NPROC_PER_NODE=${NPROC_PER_NODE}"
echo " extra args: $*"
echo "=========================================="

torchrun --standalone --nproc-per-node "${NPROC_PER_NODE}" \
    "${SCRIPT_DIR}/xvla_train_best.py" \
    --config_path "${CONFIG_PATH}" \
    --wandb.backend=swanlab \
    "$@"
