# 质量评估

对 LeRobot v3.0 数据集逐 episode 做状态质量测量与判定，两步：

1. `compute_state_features.py`：读 parquet，计算数值特征并落盘；
2. `filter_state_features.py`：只读特征 JSON，做相对离群判定与评分。

## 命令

```bash
cd examples/galaxea_flow/quality

DATASET=/home/nvidia/jizheng/r1pro-data-convert/output/data

python compute_state_features.py "$DATASET"
python filter_state_features.py  "$DATASET"
```

输出：

```
<dataset>/feature/states_feature.json
<dataset>/feature/states_quality.json
```

`states_quality.json` 中每个 episode 含 `verdict`（good/marginal/bad）、
`score`（0~100）和命中的检查项。

## 已验证

在默认数据集上：

```
good=1 marginal=0 bad=0
适合训练=1
```

## 依赖

`numpy`、`pyarrow`。脚本不依赖 `lerobot`，可在机器人本体直接运行。
