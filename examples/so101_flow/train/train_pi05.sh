#!/usr/bin/env bash
# ============================================================================
# π₀.₅（pi05）微调 —— LeRobot 官方 lerobot-train
# ============================================================================
# 用法（在仓库根目录）：
#   bash train/train_pi05.sh
#   DATASET_ROOT=record/datasets/pickup_demo OUTPUT_DIR=outputs/pi05_so101 \
#   BATCH_SIZE=8 STEPS=20000 bash train/train_pi05.sh
# ============================================================================
set -euo pipefail

# 切到仓库根目录（脚本位于 train/）
cd "$(dirname "$0")/.."

DATASET_ROOT="${DATASET_ROOT:-record/datasets/pickup_demo}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pi05_so101}"
JOB_NAME="${JOB_NAME:-pi05_so101}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
STEPS="${STEPS:-20000}"
SAVE_FREQ="${SAVE_FREQ:-2000}"

echo "=========================================="
echo " π05 finetune"
echo " dataset: ${DATASET_ROOT}"
echo " output : ${OUTPUT_DIR}"
echo " batch  : ${BATCH_SIZE}  steps: ${STEPS}"
echo "=========================================="

lerobot-train \
  --dataset.repo_id=local/so101_pickup \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --rename_map='{"observation.images.top": "observation.images.image", "observation.images.wrist": "observation.images.image2"}' \
  --policy.empty_cameras=1 \
  --policy.n_action_steps=10 \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --batch_size="${BATCH_SIZE}" \
  --num_workers="${NUM_WORKERS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed=1000
