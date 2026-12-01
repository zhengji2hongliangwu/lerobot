# 质量评估（状态示例）

对每个 episode 的关节状态做质量测量与离群判定。本分支只保留**状态指标**这一套示例；
视频质量、静止段等多种清洗方式在 `so101-xvla` 分支。

分两步：先测量特征并落盘，再判定（改阈值只重跑判定，秒级完成）。

## 命令

在仓库根目录执行：

```powershell
python quality/compute_state_features.py record/datasets/pickup_demo
python quality/filter_state_features.py  record/datasets/pickup_demo
```

## 输出

```
<dataset>/feature/states_feature.json    特征测量结果
<dataset>/feature/states_quality.json    评级结果
```

`states_quality.json` 每个 episode 包含：

- `verdict`：`good` / `marginal` / `bad`
- `score`：0~100
- `checks`：命中的指标与稳健 z 分数

## 判定口径

| 指标 | 含义 |
|---|---|
| 关节上下限 | 状态最小值/最大值是否明显偏离同批次其它 episode |
| 关节行程 | `max - min` 是否过小（几乎没动） |
| 速度/加速度峰值 | 指令突跳、抖动、录制裁断 |
| 整段运动量 / 静止比 | 是否长时间不动 |
| 指令跟随误差 | `|action - state|` 是否异常大 |

规则：同一数据集内相对比较，稳健 z 分数 `z >= 3.5` 轻微、`z >= 6.0` 严重；
存在严重项即 `bad`。episode 少于 5 条时不做相对判定。

换阈值只改脚本顶部常量（`Z_MINOR` / `Z_SEVERE` / `MIN_COHORT`），重跑 `filter_state_features.py` 即可。

## 依赖

```powershell
pip install -r requirements.txt
```
