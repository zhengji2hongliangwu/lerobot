# 数据可视化

使用 LeRobot 官方 `lerobot-dataset-viz` 逐帧查看视频与状态曲线。

```bash
pip install -e ".[dataset]"

lerobot-dataset-viz \
  --repo-id test \
  --root /home/nvidia/jizheng/r1pro-data-convert/output/data \
  --episode-index 0
```

| 参数 | 含义 |
|---|---|
| `--repo-id` | 仅作显示标识，可随意填写 |
| `--root` | 数据集根目录（包含 `meta/`、`data/`、`videos/` 的那一层） |
| `--episode-index` | 要查看的回合序号 |

裁剪后的数据集同样适用：

```bash
lerobot-dataset-viz --repo-id test \
  --root examples/galaxea_flow/process/output_meta/r1pro_trimmed \
  --episode-index 0
```
