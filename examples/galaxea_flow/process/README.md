# 数据处理（裁剪首尾静止段）

`crop_static_segments_meta.py` 直接复用源数据集 mp4，只重写 parquet 与 meta，
不重新编码视频，速度很快。

## 命令

```bash
cd examples/galaxea_flow/process

DATASET=/home/nvidia/jizheng/r1pro-data-convert/output/data

# 先干跑，只分析
python crop_static_segments_meta.py "$DATASET" --no-write

# 正式生成
python crop_static_segments_meta.py "$DATASET"
```

默认输出到 `process/output_meta/`：

- `<name>_trimmed`：裁剪后的数据集
- `<name>_removed`：被裁掉的静止段
- `<name>_trim_log.json`：裁剪日志

## 依赖

需要 LeRobot 的 dataset 依赖（脚本会调用 `lerobot.datasets` 的统计函数），
请在 Python 3.12 的 LeRobot 环境中运行。
