# SO-101 × X-VLA 完整流程（examples）

本目录是 SO-101 机械臂的 **X-VLA 完整流水线**，位于 lerobot 仓库的 `examples/` 下，包含：

标定 → 数采 → 回放 → 质量评估（状态 + 视频）→ 数据处理（裁剪 / 关节角→末端位姿 / URDF 检查）→
可视化 → X-VLA 训练 → 推理（关节空间 / 末端位姿）

只想要 **π₀.₅ 最小版** 时，请用分支 `so101_flow_pi05` 的 `examples/so101_flow/`。

## 目录

```
examples/so101_flow_xvla/
├─ so101_kin.py               共享 URDF FK/IK（record/replay/infer 共用）
├─ requirements.txt
├─ record/                    标定 + 录制（YAML 驱动，可存末端位姿列）
├─ replay/                    数据集动作回放（自动识别关节/末端动作）
├─ quality/                   状态/视频质量测量与离群判定
├─ process/
│  ├─ crop_static_segments*.py       静止段裁剪
│  ├─ joint_to_ee/                   关节角 → 末端位姿（URDF FK）
│  └─ urdf_check/                    URDF ↔ 实机检查
├─ visualize/                 数据集可视化说明
├─ train/                     X-VLA 训练入口与启动脚本
└─ infer/                     X-VLA 实机推理 / 离线验证 / bench
```

## 安装

在 **lerobot 仓库根目录** 安装 LeRobot：

```powershell
pip install -e ".[core_scripts]"
pip install -e ".[feetech]"
pip install -e ".[dataset]"
pip install -e ".[viz]"
pip install -e ".[xvla]"      # X-VLA
pip install -e ".[pi]"        # π₀.₅（若也用 pi05）
pip install -e ".[training]"  # 训练：accelerate / wandb / swanlab
```

再安装本示例依赖：

```powershell
cd examples/so101_flow_xvla
pip install -r requirements.txt
```

日志后端：`train/` 下的脚本默认使用 `--wandb.backend=swanlab`（依赖已包含在 `.[training]` 中，
也可单独 `pip install swanlab`）；改用 WandB 时把参数改成 `--wandb.backend=wandb`。
后端切换只依赖 `common/wandb_utils.py`，不需要改核心代码。

## 硬件约定

| 项目 | 默认值 |
|---|---|
| Leader 主控臂 | `COM9`，`leader_arm_R12260614` |
| Follower 从动臂 | `COM10`，`follower_arm_R07260614` |
| 相机 wrist | index `0`，640×480@30 MJPG |
| 相机 top | index `2`，640×480@30 MJPG |
| 数据集 fps | 30 |

以下命令默认在本目录（`examples/so101_flow_xvla`）执行。

## 1. 标定与采集

```powershell
cd record
python calibrate.py
python record.py --config pickup.yaml
```

产物在 `record/datasets/<name>/`。录制按键：`→` 保存，`←` 重录，`ESC` 结束。

## 2. 回放

```powershell
cd ../replay
python replay.py --root ../record/datasets/pickup_put --episodes 0 2
```

## 3. 质量评估

```powershell
cd ../quality
python compute_state_features.py  ../record/datasets/pickup_put
python filter_state_features.py   ../record/datasets/pickup_put
python compute_video_features.py  ../record/datasets/pickup_put
python filter_video_features.py   ../record/datasets/pickup_put
```

## 4. 数据处理

```powershell
cd ../process

# 裁掉首尾静止段（先干跑）
python crop_static_segments_meta.py ../record/datasets/pickup_put --no-write
python crop_static_segments_meta.py ../record/datasets/pickup_put

# 关节角 → 末端位姿（先干跑核对）
python joint_to_ee/convert_joint_to_ee.py ../record/datasets/pickup_put `
    -c joint_to_ee/config/so101_ee.yaml --no-write
python joint_to_ee/convert_joint_to_ee.py ../record/datasets/pickup_put `
    -c joint_to_ee/config/so101_ee.yaml
```

URDF 与实机对不上时先跑 `urdf_check/urdf_viewer.py` / `urdf_probe.py`，再调 IK。

## 5. 可视化

```powershell
lerobot-dataset-viz --repo-id test --root process/output_meta/pickup_put_trimmed --episode-index 0
```

## 6. 训练 X-VLA

```bash
cd ../train
# 先改 yaml：dataset.root / policy.path / domain_id / output_dir
bash run_xvla_train_best.sh
```

产物在 `output_dir`，最优权重在 `checkpoints/best/pretrained_model`。
细节见 `train/README.md`。

## 7. 推理

```powershell
cd ../infer

python infer.py                                              # 默认配置
python infer.py --config configs/infer_ee_chunk_delta_real.yaml
python infer.py --policy-path ../outputs/... --device cuda --episodes 3

# 离线验证（不连硬件）
python xvla_ee_infer.py --policy-path <checkpoint> --max-frames 100 --device cuda
```

细节见 `infer/README.md`。

## 关键约束

- `fps`、相机键、关节顺序、`use_degrees` 必须贯穿采集/训练/推理。
- 末端动作空间：`ee.pose_format`、`ee.joints`、`ee.joint_unit` 三处必须一致。
- `domain_id` 选择 X-VLA 的 soft prompt 域；SO-101 单臂可优先试 `18`（AIRBOT）。
- `record/datasets/`、`process/output_meta/`、`process/joint_to_ee/output_ee/`、`train` 输出、
  `infer/reports` 等已在 `.gitignore` 中排除（reports 为历史结果，可按需保留）。
