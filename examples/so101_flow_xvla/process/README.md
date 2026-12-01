# process — 数据处理

包含三部分：

| 子项 | 作用 | 入口 |
|---|---|---|
| 静止段裁剪 | 去掉每个 episode 开头/结尾（可选中间）的无效静止帧 | `crop_static_segments.py` / `crop_static_segments_meta.py` |
| 关节角 → 末端位姿 | URDF 正运动学，把关节列换成末端位姿，供末端动作空间训练 | `joint_to_ee/convert_joint_to_ee.py` |
| URDF ↔ 实机检查 | 骨架可视化、实机量程/姿态探针、点动 | `urdf_check/urdf_viewer.py` / `urdf_probe.py` |

## 一、静止段裁剪

两个脚本功能一致，产物相同：

| 脚本 | 特点 |
|---|---|
| `crop_static_segments_meta.py` | **不重编码视频**，复用源 mp4，只重写 parquet 与 meta，通常几秒完成（推荐） |
| `crop_static_segments.py` | `LeRobotDataset.create` 逐帧重编码，慢但最通用 |

```powershell
cd process

# 校准阈值：只分析并输出 log
python crop_static_segments_meta.py <数据集根目录> --no-write

# 正式裁剪（默认只裁首尾，视频用硬链接）
python crop_static_segments_meta.py <数据集根目录>

# 常用参数
#   位置：--trim-start/--no-trim-start  --trim-end/--no-trim-end  --trim-internal
#   判定：--state-only/--no-state-only  --mode absolute|relative|both
#         --state-thresh 0.3  --image-thresh 2.5  --rel-coef 0.1
#   其他：-o <输出目录>  --video-mode link|copy  --overwrite  --limit N
```

默认输出到 `process/output_meta/`：

```
<name>_trimmed/       裁剪后的数据集
<name>_removed/       被裁掉的片段（每段一个 episode）
<name>_trim_log.json  裁剪日志
```

判定口径：相邻帧最大关节变化 < `--state-thresh`（默认 0.3°，只看状态）视为静止对，
连续静止 ≥ 6 帧才裁，每段至少保留 10 帧。默认阈值已避开舵机停车抖动与编码噪声。

## 二、关节角 → 末端位姿

详见 [joint_to_ee/README.md](joint_to_ee/README.md)。

```powershell
cd process

python joint_to_ee/convert_joint_to_ee.py <数据集根目录> `
    -c joint_to_ee/config/so101_ee.yaml --no-write      # 干跑核对
python joint_to_ee/convert_joint_to_ee.py <数据集根目录> `
    -c joint_to_ee/config/so101_ee.yaml                 # 正式转换
```

输出 `joint_to_ee/output_ee/<name>_ee`，默认每帧 `xyz + rot6d + gripper`（10 维），
视频不重新编码。关节映射、位姿格式、夹爪归一化都在
`joint_to_ee/config/so101_ee.yaml` 中配置。

## 三、URDF ↔ 实机检查

详见 [urdf_check/README.md](urdf_check/README.md)。**末端控制对不上时先跑这里，不要先调 IK。**

```powershell
cd process

python urdf_check/urdf_viewer.py        # 骨架/外观查看器
python urdf_check/urdf_probe.py range `
    -c urdf_check/config/so101_check.yaml --port COM10 --id follower_arm_R07260614 --save range.json
python urdf_check/urdf_probe.py pose `
    -c urdf_check/config/so101_check.yaml --port COM10 --id follower_arm_R07260614 --save pose.json
python urdf_check/urdf_viewer.py --pose pose.json
```

## 四、其他文件

- `state_limit.json`：SO-101 各关节标定范围参考（homing offset / range min / max）。
- `urdf_check/pose.json`、`urdf_check/range.json`：探针输出的姿态与量程样例。

## 依赖

```powershell
pip install -r ../requirements.txt
```

裁剪与转换脚本还需要已安装 `lerobot`（读写数据集统计信息）。
