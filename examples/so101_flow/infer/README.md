# 实机推理（π₀.₅）

使用 LeRobot 官方 `lerobot-rollout`，加载训练好的 checkpoint 在 follower 上闭环运行。
在仓库根目录执行。

## 前置

- follower 已标定，`--robot.id` 与标定时一致
- 相机序号、fps 与训练数据一致（wrist=0、top=2、30fps）
- 训练产物：`outputs/pi05_so101/checkpoints/last/pretrained_model`

## 运行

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

## 参数说明

| 参数 | 含义 |
|---|---|
| `--strategy.type=base` | 自主运行，不录制数据 |
| `--policy.path` | 本地 checkpoint 目录（含 `config.json` 与权重） |
| `--robot.type=so101_follower` | SO-101 从动臂 |
| `--robot.cameras` | 相机键必须与训练数据一致 |
| `--rename_map` | 把 `top/wrist` 映射到 π₀.₅ 的 `image/image2` |
| `--task` | 语言指令，需与采集时的 `single_task` 保持一致 |
| `--duration` | 运行秒数；首次调试建议 `30` |

## 注意

- 首次运行先把 `--duration` 设为 30 秒，手放在电源附近，确认动作方向与幅度正常。
- 若动作明显滞后或抖动，可在命令中加 `--inference.type=rtc`（π₀/π₀.₅ 支持 Real-Time Chunking），
  但仍建议先用默认 `sync` 跑通。
- 推理的 fps、相机键、`--rename_map` 必须与训练时完全一致，否则输入会对不上。
