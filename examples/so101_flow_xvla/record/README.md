# record — SO-101 数据采集

主从臂遥操作采集 LeRobot v3.0 数据集。除 6 维关节列外，可**额外**通过 URDF 正运动学保存
末端位姿列（`observation.ee` / `action.ee`），用于训练末端空间策略；关节列始终保留。

## 前置条件

- conda 环境已装好 LeRobot（见 [record_install.md](record_install.md)）
- leader / follower 已标定：`python calibrate.py`
- 串口、相机序号写在 [config.yaml](config.yaml)

## 命令

```powershell
cd record

python record.py                                  # 新建数据集（repo_id 自动加时间戳）
python record.py --config pickup.yaml             # 用任务专用配置
python record.py --config tape_to_shelf.yaml      # 把胶带放到架子上（关节绝对位置 回合）
python record.py --save-dir datasets/my_ds        # 指定保存目录
python record.py --episodes 5 --task "抓取方块"    # 临时覆盖回合数 / 任务描述
python record.py --resume --save-dir datasets/my_ds  # 续录已有数据集
python record.py --no-display                     # 关闭 rerun 可视化
```

录制中按键：`→` 保存并进入下一回合，`←` 丢弃当前回合重录，`ESC` 结束。

## 采集产物

```
<数据集>/
├─ data/*.parquet      # action(6) / observation.state(6) / observation.ee / action.ee
├─ videos/             # wrist、top 两路视频
└─ meta/               # info.json、episodes、stats
```

| 列 | 维度 | 说明 |
|---|---|---|
| `observation.state` | 6 | 关节角（度）+ 夹爪，电机顺序 |
| `action` | 6 | 关节目标角（度）+ 夹爪 |
| `observation.ee` | 10 | 末端位姿 + 夹爪（默认 `xyz_rot6d`） |
| `action.ee` | 10 | 末端目标位姿 + 夹爪 |

`observation.ee` / `action.ee` 仅当 `ee.enabled: true` 时写入，列宽 = 位姿维数 + 1（夹爪）。

## 末端数据配置

[config.yaml](config.yaml) 末尾的 `ee:` 段：

```yaml
ee:
  enabled: true                 # false = 只存关节列，行为与旧版完全一致
  urdf: ../process/joint_to_ee/SO101_sim/so101_new_calib_with_handeye.urdf
  base_link: base               # [URDF] 链根 link
  end_effector_link: jaw        # [URDF] 末端 link
  pose_format: xyz_rot6d        # 位姿表达，见下表
  joint_unit: deg               # 与 follower.use_degrees 一致
  joints:                       # [LeRobot 列名] -> [URDF 关节名]，只放臂关节
    shoulder_pan.pos: "1"
    shoulder_lift.pos: "2"
    elbow_flex.pos: "3"
    wrist_flex.pos: "4"
    wrist_roll.pos: "5"
  gripper:                      # 夹爪不参与 FK，只做归一化
    dataset: gripper.pos
    mode: norm                  # norm: 0~1；raw: 原始值
    min: 0
    max: 100
```

### 位姿格式（`ee.pose_format`）

| 取值 | 维度 | 内容 |
|---|---|---|
| `xyz` | 3 | 仅位置，无法做姿态控制 |
| `xyz_rot6d` | 9 | 位置 + 旋转矩阵前两列（推荐训练用） |
| `xyz_quat` | 7 | 位置 + 四元数（`quat_order: xyzw` / `wxyz`） |
| `xyz_euler` | 6 | 位置 + rpy（URDF fixed-axis，弧度） |
| `xyz_axisangle` | 6 | 位置 + 轴角（弧度） |
| `xyz_rotmat` | 12 | 位置 + 完整旋转矩阵 |

单位固定：位置为**米**，旋转为**弧度**，夹爪按 `gripper.mode`。加夹爪后列宽 = 上表维数 + 1。

## 性能

采集时每帧做 2 次 FK（观测 + 动作），实测约 **0.045 ms/次**，占 30Hz 帧周期（33.3 ms）的 0.3% 以内。
每回合结束会打印：

```
[末端] FK 平均 0.045 ms/次（N 次），理论上限 22000 Hz
```

若出现“录制循环慢于目标帧率”，瓶颈通常在摄像头或串口，而非 FK。

## 注意

- `--resume` 一个**没有** EE 列的旧数据集时，会自动告警并退回纯关节录制，不会破坏原数据。
- 改 `pose_format` 只影响**新建**数据集；续录必须与已有列宽一致。
- 5 自由度臂姿态不可全达，`xyz_rot6d` 训练时策略会自然学到可达子空间。
