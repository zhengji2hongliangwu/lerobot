# 训练

数据集为 LeRobot v3.0，可直接微调。本目录自带 [train.py](train.py) 与
[train_act.yaml](train_act.yaml)：脚本读取 YAML 后调用 LeRobot 官方的
`lerobot.scripts.lerobot_train`，不在本目录复制训练逻辑。下面以 ACT 为例。

## 命令

```bash
cd <lerobot 仓库根目录>
python examples/galaxea_flow/train/train.py
```

或使用配套 shell 脚本（同样调用 `train.py`）：

```bash
bash examples/galaxea_flow/train/train_act.sh --steps=5000 --batch_size=4
```

CLI 参数优先级高于 YAML，可覆盖任意字段：

```bash
python examples/galaxea_flow/train/train.py \
  --steps=20000 --batch_size=8 \
  --dataset.root=/path/to/dataset \
  --output_dir=examples/galaxea_flow/train/outputs/act_r1pro
```

## train_act.yaml 关键项

| 字段 | 说明 |
|---|---|
| `dataset.root` | 本地数据集根目录（含 `meta/` `data/` `videos/`） |
| `policy.type` | `act`；也可改 `pi05` 等 |
| `output_dir` | 训练产物目录（相对仓库根目录） |
| `batch_size` / `steps` | 按显存与数据量调整 |

## 数据约定

- `observation.state` / `action`：20 维（双臂 14 + 双夹爪 2 + 躯干 4）
- 图像：`observation.images.wrist_left` / `wrist_right` / `head_left` / `head_right`
- `fps: 15`

ACT 会使用数据集中的全部 `observation.images.*`。显存不足时可先减少相机
（在转换阶段只保留腕部），或改用 `--policy.type=pi05` 等更大模型时按需调整。

## 输出

```
examples/galaxea_flow/train/outputs/act_r1pro/
├─ checkpoints/last/pretrained_model/
├─ checkpoints/<step>/pretrained_model/
└─ train_config.json
```

推理时把 `infer/infer.yaml` 的 `policy.path` 指向 `checkpoints/last/pretrained_model`
（默认已是该路径）。

## 环境

需要 Python 3.12 的 LeRobot 训练环境：

```bash
pip install -e ".[training]"
```
