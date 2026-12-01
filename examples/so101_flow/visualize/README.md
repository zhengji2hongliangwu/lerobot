# 数据可视化

使用 LeRobot 官方 `lerobot-dataset-viz`，逐帧查看数据集（视频 + 状态曲线）。

```powershell
pip install "lerobot[dataset_viz]"

lerobot-dataset-viz `
  --repo-id test `
  --root record/datasets/pickup_demo `
  --episode-index 0
```

| 参数 | 含义 |
|---|---|
| `--repo-id` | 仅作显示标识，可随意填写 |
| `--root` | 数据集根目录（包含 `meta/`、`data/`、`videos/` 的那一层） |
| `--episode-index` | 要查看的回合序号 |

处理后的数据集同样适用：

```powershell
lerobot-dataset-viz --repo-id test --root process/output_meta/pickup_demo_trimmed --episode-index 0
```

提示：`--root` 要指向数据集根目录，不是它的父目录或 `data/` 子目录。
