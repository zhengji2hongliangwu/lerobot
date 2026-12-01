# 数据处理（裁剪静止段示例）

本分支只保留一个最常用的处理示例：裁掉每个 episode **开头/结尾的静止等待帧**。

脚本 `crop_static_segments_meta.py` 不重新编码视频，只复用源 mp4 并重写 parquet/meta，
通常几秒完成。

## 命令

在仓库根目录执行：

```powershell
# 先干跑：只分析并输出 trim log，不写数据集
python process/crop_static_segments_meta.py record/datasets/pickup_demo --no-write

# 正式裁剪
python process/crop_static_segments_meta.py record/datasets/pickup_demo
```

## 输出

默认写到 `process/output_meta/`：

```
pickup_demo_trimmed/       裁剪后的数据集（保留有效动作）
pickup_demo_removed/       被裁片段（每段静止帧一个 episode）
pickup_demo_trim_log.json  裁剪日志
```

## 常用参数

| 参数 | 含义 |
|---|---|
| `--trim-start` / `--no-trim-start` | 是否裁开头静止段（默认裁） |
| `--trim-end` / `--no-trim-end` | 是否裁结尾静止段（默认裁） |
| `--trim-internal` | 是否裁中间静止段（默认不裁） |
| `--mode absolute\|relative\|both` | 静止判定方式（默认绝对阈值） |
| `--state-thresh 0.3` | 相邻帧最大关节变化阈值（度） |
| `--image-thresh 2.5` | 画面灰度差阈值（仅 `--no-state-only` 时使用） |
| `-o <目录>` | 自定义输出目录 |
| `--overwrite` | 覆盖已有输出 |

判定为静止：相邻两帧 6 个关节最大逐帧变化 < `--state-thresh`，连续静止 ≥ 6 帧才裁，
每个 episode 至少保留 10 帧。

## 依赖

```powershell
pip install -r requirements.txt
```

另外需要已安装 `lerobot`（读写数据集统计信息）。
