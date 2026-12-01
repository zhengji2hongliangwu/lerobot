# SO-101 × π₀.₅ 最小流程（examples）

本目录是 SO-101 机械臂的 **π₀.₅ 最小全流程示例**，位于 lerobot 仓库的 `examples/` 下：

标定 → 数采 → 回放 → 质量评估 → 数据处理 → 可视化 → π₀.₅ 训练 → 实机推理

每个步骤只保留一个经典示例。完整的 X-VLA 版本见分支 `so101_flow_xvla` 的 `examples/so101_flow_xvla/`。

## 安装

先在 **lerobot 仓库根目录** 安装 LeRobot（本示例依赖仓库内的 `src/lerobot`）：

```powershell
pip install -e ".[core_scripts]"
pip install -e ".[feetech]"
pip install -e ".[dataset]"
pip install -e ".[viz]"
pip install -e ".[pi]"          # π₀.₅ 依赖
pip install -e ".[training]"    # 训练：accelerate / wandb / swanlab
```

再安装本示例的额外依赖：

```powershell
cd examples/so101_flow
pip install -r requirements.txt
```

π₀.₅ 使用 gated 的 `google/paligemma-3b-pt-224` tokenizer：先在 Hugging Face 接受许可，再 `hf auth login`。
国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`。

## 硬件约定

| 项目 | 默认值 |
|---|---|
| Leader 主控臂 | `COM9`，`leader_arm_R12260614` |
| Follower 从动臂 | `COM10`，`follower_arm_R07260614` |
| 相机 wrist | index `0`，640×480@30 MJPG |
| 相机 top | index `2`，640×480@30 MJPG |
| 数据集 fps | 30 |

以下命令默认在 **本目录**（`examples/so101_flow`）执行。

## 1. 标定

```powershell
lerobot-calibrate --robot.type=so101_follower  --robot.port=COM10  --robot.id=follower_arm_R07260614
lerobot-calibrate --teleop.type=so101_leader   --teleop.port=COM9  --teleop.id=leader_arm_R12260614
```

## 2. 采集

```powershell
lerobot-record `
  --robot.type=so101_follower `
  --robot.port=COM10 `
  --robot.id=follower_arm_R07260614 `
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }" `
  --teleop.type=so101_leader `
  --teleop.port=COM9 `
  --teleop.id=leader_arm_R12260614 `
  --dataset.repo_id=local/so101_pickup `
  --dataset.root=record/datasets/pickup_demo `
  --dataset.num_episodes=5 `
  --dataset.single_task="pick up the object" `
  --dataset.fps=30 `
  --dataset.streaming_encoding=true `
  --dataset.push_to_hub=false `
  --display_data=true
```

产物：`record/datasets/pickup_demo/`（`data/` + `videos/` + `meta/`）。

## 3. 回放

```powershell
lerobot-replay `
  --robot.type=so101_follower --robot.port=COM10 --robot.id=follower_arm_R07260614 `
  --dataset.repo_id=local/so101_pickup `
  --dataset.root=record/datasets/pickup_demo `
  --dataset.episode=0
```

## 4. 质量评估

```powershell
python quality/compute_state_features.py record/datasets/pickup_demo
python quality/filter_state_features.py  record/datasets/pickup_demo
```

输出 `<dataset>/feature/states_feature.json` 与 `states_quality.json`（`good / marginal / bad` + 0~100 分）。

## 5. 数据处理（裁剪首尾静止段）

```powershell
python process/crop_static_segments_meta.py record/datasets/pickup_demo --no-write
python process/crop_static_segments_meta.py record/datasets/pickup_demo
```

输出 `process/output_meta/pickup_demo_trimmed/`、`pickup_demo_removed/`、`pickup_demo_trim_log.json`。

## 6. 可视化

```powershell
lerobot-dataset-viz --repo-id test --root process/output_meta/pickup_demo_trimmed --episode-index 0
```

## 7. 训练 π₀.₅

```bash
bash train/train_pi05.sh
```

可用环境变量覆盖：

```bash
DATASET_ROOT=record/datasets/pickup_demo OUTPUT_DIR=outputs/pi05_so101 BATCH_SIZE=8 bash train/train_pi05.sh
```

关键设置：`--policy.type=pi05`、`--policy.pretrained_path=lerobot/pi05_base`、
`--rename_map`（`top/wrist` → `image/image2`）、`--policy.empty_cameras=1`、`bfloat16`、`gradient_checkpointing`。
产物默认在 `outputs/pi05_so101/`。

## 8. 实机推理

```powershell
lerobot-rollout `
  --strategy.type=base `
  --policy.path=outputs/pi05_so101/checkpoints/last/pretrained_model `
  --robot.type=so101_follower `
  --robot.port=COM10 `
  --robot.id=follower_arm_R07260614 `
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }" `
  --rename_map='{"observation.images.top": "observation.images.image", "observation.images.wrist": "observation.images.image2"}' `
  --task="pick up the object" `
  --duration=60
```

## 一致性约束

- 采集、训练、推理的 `fps` 必须一致（30）。
- 相机键固定为 `observation.images.wrist` / `observation.images.top`，训练与推理都用 `--rename_map` 映射。
- 数据集需要 `meta/stats.json` 含 `q01/q99`（0.6.x 的 `lerobot-record` 会自动生成）。
- `record/datasets/`、`outputs/` 等数据与产物已在 `.gitignore` 中排除，请勿提交。
