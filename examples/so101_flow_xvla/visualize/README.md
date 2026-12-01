# visualize — 数据可视化

用于逐回合检查采集/处理后的数据集：看视频、看状态曲线、确认动作与画面是否对齐。

## 方式一：lerobot-dataset-viz（推荐）

LeRobot 自带的本地可视化工具，读取 LeRobot v3.0 数据集。

```powershell
pip install -e "lerobot[dataset_viz]"

lerobot-dataset-viz `
    --repo-id test `
    --root ../record/datasets/pickup_demo_v1 `
    --episode-index 0
```

参数说明：

| 参数 | 含义 |
|---|---|
| `--repo-id` | 仅作标识，可随意填写 |
| `--root` | **数据集根目录**（包含 `meta/`、`data/`、`videos/` 的那一层） |
| `--episode-index` | 要查看的 episode 序号 |

处理后的数据集同样适用：

```powershell
lerobot-dataset-viz --repo-id test --root ../process/output_meta/pickup_demo_v1_trimmed --episode-index 0
lerobot-dataset-viz --repo-id test --root ../process/joint_to_ee/output_ee/pickup_demo_v1_ee --episode-index 0
```

## 方式二：Web 可视化器（第三方，不入库）

`visualize/lerobot-dataset-visualizer/` 是第三方 Web 可视化项目，已加入 `.gitignore`，
需要时自行克隆：

```bash
git clone <lerobot-dataset-visualizer-repo-url> lerobot-dataset-visualizer
```

启动方式见该目录下的 `README.md` / `install.md`（前端 Next.js + 后端 Python）。

## 方式三：采集/推理时的实时可视化

`record` 与 `infer` 默认用 rerun 实时显示相机画面与状态：

```powershell
python record.py                  # 默认开启
python record.py --no-display     # 关闭（rerun 异常时的排查手段）
```

## 提示

- 数据集、视频、模型都不入库；可视化只读取本地数据。
- 若只看到空画面，先确认 `--root` 指向的是数据集根目录，而不是父目录或 `data/` 子目录。
