# quality — 数据质量评估

对LeRobot v3.0 数据集做**逐 episode** 的质量测量与离群判定，分两步：

1. **测量**：读 parquet / 解码视频，算出数值特征并落盘；
2. **判定**：只读特征 JSON，用稳健 z 分数打分与分级。

测量重、判定轻，所以改阈值时只需重跑判定，秒级完成。

## 命令

```powershell
cd quality

# 状态质量
python compute_state_features.py  <数据集根目录>
python filter_state_features.py   <数据集根目录>

# 视频质量
python compute_video_features.py  <数据集根目录>
python filter_video_features.py   <数据集根目录>
```

省略 `<数据集根目录>` 时使用默认示例数据集
`<repo>/record/datasets/pickup_demo`；实际使用时建议显式传入。

## 输出

```
<dataset>/feature/states_feature.json    状态特征（测量结果）
<dataset>/feature/states_quality.json    状态评级（判定结果）
<dataset>/feature/videos_feature.json    视频特征
<dataset>/feature/videos_quality.json    视频评级
```

`*_quality.json` 中每个 episode 含：

- `verdict`：`good` / `marginal` / `bad`
- `score`：0~100（`100 - 严重×30 - 轻微×10`）
- `checks`：命中的具体指标与 z 分数

## 判定口径

| 类型 | 指标 |
|---|---|
| 状态 | 关节上下限、行程、速度峰值、加速度峰值、整段运动量、静止比、指令跟随误差 |
| 视频 | 整体亮度、极暗/过曝帧、对比度、清晰度 p10、帧间变化、丢帧 |

规则：同一数据集内相对比较，稳健 z 分数 `z >= 3.5` 轻微、`z >= 6.0` 严重；
存在严重项即 `bad`。episode 数 < 5 时不做相对判定。

换阈值只改脚本顶部常量（`Z_MINOR` / `Z_SEVERE` / `MIN_COHORT`）并重跑 `filter_*`。

## 其他文件

- `samples/pickup_demo_image_quality.json`：一份历史视频质量报告样例（仅参考）。

## 依赖

```powershell
pip install -r ../requirements.txt
```

另外需要已安装 `lerobot`（部分脚本会读取数据集或调用其统计工具）。
