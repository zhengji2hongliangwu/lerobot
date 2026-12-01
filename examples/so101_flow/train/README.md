# 训练 π₀.₅（pi05）

用一个脚本 + 官方 `lerobot-train` 完成微调，不依赖任何自定义训练入口。

## 前置

- Linux GPU 机器或 WSL（π₀.₅ 需要 CUDA）
- 已安装 LeRobot 与 π₀.₅ 依赖：

```bash
pip install -e ".[pi]"
```

- 已在 Hugging Face 接受 `google/paligemma-3b-pt-224` 许可并登录：`hf auth login`
- 数据集是 LeRobot v3.0 格式，`meta/stats.json` 带 `q01/q99`

## 运行

在仓库根目录：

```bash
bash train/train_pi05.sh
```

可覆盖环境变量：

```bash
DATASET_ROOT=record/datasets/pickup_demo \
OUTPUT_DIR=outputs/pi05_so101 \
BATCH_SIZE=8 \
STEPS=20000 \
bash train/train_pi05.sh
```

## 脚本里的关键参数

| 参数 | 作用 |
|---|---|
| `--policy.type=pi05` | 选择 π₀.₅ 策略 |
| `--policy.pretrained_path=lerobot/pi05_base` | 从官方基座微调 |
| `--dataset.root` | 本地数据集根目录 |
| `--rename_map` | `top/wrist` → π₀.₅ 的 `image/image2` |
| `--policy.empty_cameras=1` | 补齐第 3 路图像输入 |
| `--policy.n_action_steps=10` | 每个 chunk 执行 10 步 |
| `--policy.dtype=bfloat16` | 降低显存占用 |
| `--policy.gradient_checkpointing=true` | 进一步省显存 |
| `--batch_size` | 按显存调整（24GB 建议 4~8） |

相机键映射必须与采集时一致：

```text
observation.images.top   -> observation.images.image
observation.images.wrist -> observation.images.image2
```

## 输出

```
outputs/pi05_so101/
├─ checkpoints/last/pretrained_model/
├─ checkpoints/<step>/pretrained_model/
├─ train_config.json
└─ wandb/（默认关闭）
```

推理时使用：

```text
--policy.path=outputs/pi05_so101/checkpoints/last/pretrained_model
```

## 常见问题

- **训练第一步报 quantile 统计缺失**：数据集 `stats.json` 没有 `q01/q99`，用 0.6.1 的
  `lerobot-record` 重录，或先用 `lerobot-edit-dataset` 重算统计。
- **显存不足**：调小 `BATCH_SIZE`，保持 `gradient_checkpointing` 与 `bfloat16`。
- **下载基座超时**：设置 `HF_ENDPOINT=https://hf-mirror.com`；已在本地缓存时可加
  `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
