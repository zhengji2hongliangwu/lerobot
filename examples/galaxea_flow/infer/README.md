# 实机推理

使用训练好的策略驱动 Galaxea R1 Pro。机器人侧需要与数据集一致的 20 维动作空间
（双臂 + 双夹爪 + `torso_joint1..4`），并启用与训练数据相同的相机。

本目录自带 [infer.py](infer.py) 与 [infer.yaml](infer.yaml)：脚本读取 YAML，
构造机器人与策略配置，再调用 LeRobot 官方的
`lerobot.scripts.lerobot_rollout.rollout()` 执行闭环控制。

## 命令

```bash
cd <lerobot 仓库根目录>
python examples/galaxea_flow/infer/infer.py
```

常用覆盖：

```bash
python examples/galaxea_flow/infer/infer.py --policy-path /path/to/pretrained_model
python examples/galaxea_flow/infer/infer.py --task "pick up the cup" --duration 30
python examples/galaxea_flow/infer/infer.py --device cpu --no-display
```

`infer.yaml` 默认读取：

- `policy.path`：`examples/galaxea_flow/train/outputs/act_r1pro/checkpoints/last/pretrained_model`
- `robot.config_path`：`../robot.yaml`（已打开 4 路相机，保留 `torso_joint1..4`）

## 注意

- 推理和训练的 `fps`、相机键必须一致（本示例为 15）。
- 首次运行建议把 `robot.yaml` 的 `max_relative_target` 调到 `0.02`~`0.05`，
  确认动作范围后再放宽。
- 头部相机是 h264，需要 `pip install av`；没有头部图像时可从
  `image_streams` 中删掉 `head_left/head_right`，但必须与训练数据一致。
