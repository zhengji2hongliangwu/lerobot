# 采集

Galaxea R1 Pro 的数据目前通过 **Galaxea 原生采集 → 转换为 LeRobot v3.0** 得到，
转换结果即本示例使用的数据集：

```
/home/nvidia/jizheng/r1pro-data-convert/output/data
```

转换后的结构：

```
data/
├─ meta/info.json          # fps、features、action/state 名称
├─ meta/tasks.parquet
├─ data/chunk-000/file-000.parquet
├─ videos/observation.images.<camera>/...
└─ images/observation.images.<camera>/...
```

默认数据：1 个 episode、386 帧、15 fps、20 维 action。

## 用 LeRobot 录制

本目录自带 [record.py](record.py) 与 [record.yaml](record.yaml)：脚本读取 YAML，
构造机器人与数据集配置，再调用 LeRobot 官方的
`lerobot.scripts.lerobot_record.record()`，不复制采集逻辑。

```bash
cd <lerobot 仓库根目录>
python examples/galaxea_flow/record/record.py
```

常用覆盖：

```bash
python examples/galaxea_flow/record/record.py --root datasets/pick_demo --episodes 3
python examples/galaxea_flow/record/record.py --task "pick up the cup" --no-display
python examples/galaxea_flow/record/record.py --resume    # 续录已有数据集
```

`record.yaml` 里可改机器人 YAML（默认 `../robot.yaml`）、相机、fps、回合数与
保存目录。产物在 `record/datasets/<name>/`。

### 遥操作器

Galaxea R1 Pro 目前**没有内置的 LeRobot teleoperator**，因此 `record.yaml` 的
`teleop` 默认为 `null`，脚本会直接提示退出。若已有注册为 `TeleoperatorConfig`
的遥操作设备，填写即可：

```yaml
teleop:
  type: so101_leader
  port: /dev/ttyACM0
  id: leader_arm
```

### 注意

- 录制用的 `../robot.yaml` 已打开 `wrist_left/wrist_right/head_left/head_right`
  并保留 `torso_joint1..4`，动作键与训练数据一致。
- 首次上机把 `robot.yaml` 的 `max_relative_target` 保持在小值（如 `0.05`）。
- 头部相机是 h264，需要 `pip install av`；不需要时可从 `cameras` / `image_streams`
  中删掉。
- `--dataset.fps` 必须与后续训练/推理一致（本示例为 15）。
- 回放与分析命令见 `../replay/`、`../quality/`。
