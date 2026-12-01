# joint_to_ee

把 LeRobot v3.0 数据集中的**关节角**序列转换成**末端位姿**序列，并写出一个新的
LeRobot v3.0 数据集，供 X-VLA 等「末端位姿动作空间」的策略训练。

- 关节映射、末端 link、位姿格式、夹爪处理全部由 YAML 配置描述；
- 位姿由 URDF 正运动学（FK）计算，不依赖仿真器；
- 视频不重新编码（硬链接/复制），只重写 parquet 与 meta，通常几秒完成。

配套脚本：[convert_joint_to_ee.py](./convert_joint_to_ee.py)、
[test_ee.py](./test_ee.py)（URDF ↔ 实机匹配测试）
示例配置：[config/so101_ee.yaml](./config/so101_ee.yaml)

依赖：`numpy`、`pyarrow`、`PyYAML`，以及已安装的 `lerobot`（提供数据集统计工具）。

---

## 1. 功能

- **通用关节映射**：`数据集关节列 -> URDF 关节`，每个关节可单独设置
  `unit`（`rad` / `deg`）、`scale`（符号/比例）、`offset`（零位，弧度）。
- **任意数据集 + 任意 URDF**：换机器人只需改 YAML；每条 `chain` 可以指定自己的
  `urdf` / `base_link`，手臂与灵巧手可以用不同 URDF 分别求解。
- **只转换指定维度**：只有 `joints` / `gripper` 点到的列参与 FK，其余列按
  `passthrough` 原样保留（默认追加在输出末尾），不需要为了转换删列/改数据集。
- **单链/多链**：一个 `chain` 对应一条串联链；双臂/手爪写多个 `chain`，输出依次拼接
  （单臂 10 维、双臂 20 维）。
- **每个特征可单独选链**：`inputs.<特征>.chains` 控制该特征用哪些 chain 转换。
- **TCP 偏移**：`tool_xyz` / `tool_rpy` 可把末端 link 平移到实际夹爪中心。
- **夹爪维度**：原值透传（`raw`）或 min-max 归一化到 `[0, 1]`（`norm`）。
- **多种位姿格式**：`xyz_rot6d`（默认，与 X-VLA 的 6D 旋转一致）、`xyz`、
  `xyz_quat`、`xyz_euler`、`xyz_axisangle`、`xyz_rotmat`。
- **原地替换** `action` / `observation.state`（特征名不变）；可选把原始关节另存为
  `observation.state.joint`。
- **元数据同步**：自动更新 `meta/info.json` 的特征形状/名称，重算
  `meta/stats.json` 与 `meta/episodes` 的逐 episode 统计量。
- **干跑校验**：`--no-write` 只转换不落盘，打印每个关节的输入范围并与 URDF
  `limit` 对比，用于先核对单位/符号/零位。

## 2. 输入

### 2.1 源数据集（LeRobot v3.0）

以 `record/datasets/pickup_demo` 为例，脚本实际只会读下面这些内容：

```
pickup_demo/
├── meta/info.json                必需：features（列名/维度/dtype）、fps、total_frames 等
├── meta/episodes/chunk-*/file-*.parquet
│                                 必需：逐 episode 的统计列，会被重写
├── meta/stats.json               可选：缺失时输出只会含被转换特征的统计量（会告警）
├── data/chunk-*/file-*.parquet   必需：真正被转换的数值列
├── videos/**/*.mp4               可选：只做硬链接/复制，不重新编码
└── meta/tasks.parquet            可选：原样复制
```

需要被转换的列（SO-101 单臂）：

| 列 | 形状 | 内容 |
|---|---|---|
| `action` | `[6]` | 关节目标角（度），`names = shoulder_pan.pos … gripper.pos` |
| `observation.state` | `[6]` | 关节实测角（度），名字同上 |

- `timestamp` / `frame_index` / `episode_index` / `index` / `task_index` 以及视频特征原样保留。
- `codebase_version` 必须是 `"v3.0"`，否则只警告、仍按 v3.0 格式处理。
- 这些列名/维度怎么对应到 YAML 的 `joints`，见第 6.1 节。

### 2.2 YAML 配置

描述「数据集列名 → URDF 关节」的映射、末端 link、位姿格式、夹爪处理，以及
**哪些列参与转换、哪些列原样保留**。默认 [config/so101_ee.yaml](./config/so101_ee.yaml)，
完整字段见第 6 节。

三个通用化要点：

| 需求 | 配置方式 |
|---|---|
| 换机器人 / 换数据集 | 只改 `urdf`、`joints`、`end_effector_link`，代码不用动 |
| 手臂 + 灵巧手用不同 URDF | 每条 `chain` 单独写 `urdf` / `base_link` |
| 只用部分维度算位姿 | 只在 `joints` 里点名要用的列；其余列默认原样保留（`passthrough: auto`） |

### 2.3 URDF 文件

只解析 `link` / `joint` 的拓扑、`origin`、`axis`、`limit`、`mimic`，**不需要 mesh 文件**。
可以给多条 chain 各配一个 URDF（同一条路径只解析一次）。

### 2.4 运行环境

- Python 环境：`C:\Users\nobod\miniconda3\envs\lerobot\python.exe`（已装 `lerobot`）
- 依赖：`numpy`、`pyarrow`、`PyYAML`、`lerobot`（用它的统计/写盘工具）
- 工作目录：`process`（下文命令都按这个目录写）

## 3. 输出

### 3.1 目录结构

```
<output_dir>/<name>_ee/                      # 新的 LeRobot v3.0 数据集
├── data/chunk-000/file-000.parquet          # action / observation.state 已换成位姿
├── videos/observation.images.*/...          # 源视频（link 或 copy，不重新编码）
└── meta/
    ├── info.json                            # 特征 shape/names 已更新
    ├── stats.json                           # 全局统计量已重算
    ├── episodes/chunk-*/file-*.parquet      # 逐 episode 统计列已重算
    └── tasks.parquet                        # 原样复制
<output_dir>/<name>_ee_convert_log.json      # 转换日志（干跑也会写）
```

默认 `output_dir = joint_to_ee/output_ee`、`name = <源数据集名>_ee`。

### 3.2 输出的列

每个被转换的特征，输出布局固定为：

```
[chain1 位姿] + [chain2 位姿] + ... + [未被使用的原始列 (按原顺序)]
```

「未被使用」= 没有被任何 `joints` / `gripper` 点到的列。默认 `passthrough: auto`
会把它们**原值追加**在末尾；写 `passthrough: []` 则丢弃；也可以显式列出要保留的列。

单臂 + `xyz_rot6d` + 夹爪（SO-101 默认配置）就是 10 维：

| 下标 | `info.json` 中的名字 | 含义 |
|---|---|---|
| 0 | `arm.x` | 末端位置 x（米，`base_link` 坐标系） |
| 1 | `arm.y` | 末端位置 y（米） |
| 2 | `arm.z` | 末端位置 z（米） |
| 3–8 | `arm.rot6d.0 … arm.rot6d.5` | 旋转矩阵**前两列**按列拼接（X-VLA `ee6d` 口径） |
| 9 | `arm.gripper` | 夹爪，`norm` 模式为 0~1（`raw` 模式为原值） |

如果数据集里还有别的维度（例如第 6 维是灵巧手关节、或某个传感器），只要没写进
`joints`，就会原样跟在这 10 维后面，例如 `arm.*`(10) + `hand.*`(9) + `wrist_torque`(1)。

`keep_joint_state: true` 时还会把原始关节角另存为 `observation.state.joint`
（维度与源特征相同，单位仍是源单位），方便回看，不参与训练。

### 3.3 转换日志

`<name>_ee_convert_log.json` 记录：URDF/配置路径、每条 chain 的 URDF 关节链、
每个关节的映射（列名、unit、scale、offset、URDF limit）、输入值的实际范围、
告警列表、episode 与帧数统计。

## 4. 位姿定义

位姿 = `T_base_ee`，即末端 link 在 `base_link` 坐标系下的变换。
每个 chain 输出 `[x, y, z] + [姿态] + [gripper]`：

| pose_format | 维度（不含夹爪） | 说明 |
|---|---|---|
| `xyz` | 3 | 只输出位置 |
| `xyz_rot6d` | 9 | 旋转矩阵前两列按列拼接，X-VLA `ee6d` 口径（默认） |
| `xyz_quat` | 7 | 四元数，`quat_order=xyzw/wxyz` |
| `xyz_euler` | 6 | roll/pitch/yaw（弧度） |
| `xyz_axisangle` | 6 | 轴角向量（弧度） |
| `xyz_rotmat` | 12 | 3x3 旋转矩阵按行展开 |

SO-101 单臂示例：`3 + 6 + 1 = 10` 维；双臂两个 chain 即 `20` 维。
`xyz_rot6d` 与 `lerobot/policies/xvla/utils.py` 的 `mat_to_rotate6d` 完全一致，
训练时可直接按 `[eef(3), rot6d(6), gripper(1)]` 解释。

### 4.1 `xyz_axisangle` 到底是什么

**一句话**：任何 3D 旋转都等价于「绕某根单位轴 `u` 转过 `θ` 角」。
轴角就是把这根轴和这个角度**塞进一个 3 维向量**——

```
r = θ · u        # 单位：弧度
```

所以这 3 个数同时编码了两件事：

| 你看到的量 | 实际含义 |
|---|---|
| 向量的**方向** | 旋转轴 `u`（单位向量，就是转轴本身） |
| 向量的**长度** `‖r‖` | 旋转角的弧度值 `θ`（0 ~ π） |

注意这里**不是**“三个角度”或“x/y/z 各转多少度”，而是「一根轴 + 一个角」，
这是它和 `xyz_euler`（roll/pitch/yaw 三个角）最本质的区别。

具体例子（`u` 都是单位向量）：

| 物理动作 | `u`（轴） | `θ`（角） | 输出的 3 个数 |
|---|---|---|---|
| 不旋转 | 任意（无意义） | 0 | `(0, 0, 0)` |
| 绕 z 轴 +90° | `(0, 0, 1)` | 1.5708 | `(0, 0, +1.5708)` |
| 绕 z 轴 -90° | `(0, 0, -1)` | 1.5708 | `(0, 0, -1.5708)` |
| 绕 x 轴 -30° | `(-1, 0, 0)` | 0.5236 | `(-0.5236, 0, 0)` |
| 绕 `(1,1,0)/√2` 转 60° | `(0.7071, 0.7071, 0)` | 1.0472 | `(0.7405, 0.7405, 0)` |

代码里怎么算的（[quat_to_axisangle_batch](./convert_joint_to_ee.py)）：

```
θ = 2·arccos(w)                    # 四元数 (x,y,z,w) 的半角 → 全角
r = (x, y, z) / sin(θ/2) · θ       # 把单位轴放大 θ 倍
```

反过来的罗德里格斯公式（`[u]×` 是 `u` 的反对称矩阵）：

```
R = I + sinθ·[u]× + (1-cosθ)·[u]×²
```

和四元数的关系（两边信息完全等价，只是存法不同）：

| | 四元数 `(x,y,z,w)` | 轴角 `r = θu` |
|---|---|---|
| 维数 | 4（有冗余，必须归一化） | 3（无冗余） |
| 角度用谁表示 | 半角 `θ/2`：`w = cos(θ/2)` | 全角 `θ = ‖r‖` |
| 单位 | 单位球面上的点 | 普通 3 维向量 |
| 零旋转 | `(0,0,0,1)` | `(0,0,0)` |
| 奇异点 | 无 | `θ = 0` 时轴无定义（向量退化为 0） |

使用时注意几点：

1. **`θ = 0` 时轴没有意义**，代码直接输出 `(0,0,0)`，不是错误。
2. **`θ = π` 附近会“翻轴”**：绕 `u` 转 180° 和绕 `-u` 转 180° 是同一个姿态，
   数值上可能出现 `r` 突然整体变号；跨帧看会有跳变。
3. **没有万向锁**：不像 `xyz_euler` 在 pitch=±90° 处 roll/yaw 不唯一。
4. **不要直接线性插值**：`(r1+r2)/2` 得到的不是中间的旋转；要转成四元数做 SLERP。
5. 它比 `xyz_rot6d`（9 维）省维度，但对神经网络不友好（上面第 2 条的跳变），
   所以本脚本默认仍用 `xyz_rot6d`；只有在需要“3 维姿态”对接别的接口时才选它。

## 5. 使用方法

### 5.1 先干跑核对（不写数据集）

```powershell
cd process

python joint_to_ee/convert_joint_to_ee.py `
    ..\record\datasets\pickup_demo `
    -c joint_to_ee/config/so101_ee.yaml --no-write
```

看三件事：

1. `chain arm: shoulder_pan -> … -> gripper_frame_joint` 是否和你的机械臂一致；
2. `输出维度=10` 是否符合预期（不带夹爪是 9）；
3. 有没有「换算后范围超出 URDF limit」告警——有的话先按第 7 节核对单位/符号/零位。

干跑只写日志、不写数据集；日志在 `joint_to_ee/output_ee/pickup_demo_ee_convert_log.json`。

### 5.2 正式转换

```powershell
# 默认输出到 joint_to_ee/output_ee/pickup_demo_ee
python joint_to_ee/convert_joint_to_ee.py `
    ..\record\datasets\pickup_demo `
    -c joint_to_ee/config/so101_ee.yaml

# 指定输出目录/名称；跨盘时视频用复制
python joint_to_ee/convert_joint_to_ee.py `
    ..\record\datasets\pickup_demo `
    -c joint_to_ee/config/so101_ee.yaml `
    -o D:\out --name pickup_ee --video-mode copy --overwrite
```

正常结束会打印 `episode=54, frames=24667, 输出维度=10` 与日志路径。

### 5.3 校验输出

```powershell
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo_id='local/pickup_ee',
                    root=r'joint_to_ee\output_ee\pickup_demo_ee')
print(len(ds), ds.fps, tuple(ds[0]['action'].shape))
print(ds.features['action']['names'])
"
```

期望：`24667 30 (10,)`，名字是 `['arm.x', 'arm.y', 'arm.z', 'arm.rot6d.0' … 'arm.gripper']`。
若再挑一帧对比 `action[:3]` 与 `observation.state[:3]`，两者应差在几毫米~1cm
（动作是目标、状态是实测，本身就有跟随误差）。

### 5.4 用转换后的数据训练

见第 8 节。

### 5.5 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `dataset_root` | 脚本内 `DEFAULT_DATASET` | 源数据集根目录（可省略，建议显式给） |
| `-c/--config` | `config/so101_ee.yaml` | YAML 配置文件 |
| `-o/--output-dir` | `joint_to_ee/output_ee` | 输出**父**目录 |
| `--name` | `<源数据集名>_ee` | 输出数据集名称 |
| `--video-mode` | `link` | `link` 硬链接（快，同盘）/ `copy` 复制（跨盘） |
| `--no-write` | 关闭 | 干跑：只打印摘要 + 写日志，不写数据集 |
| `--overwrite` | 关闭 | 输出目录已存在时先删除再写 |

注意：`--overwrite` 会删除整个输出目录，因此脚本会拒绝「输出目录与源数据集
路径重叠」的组合（例如 `-o <数据集父目录> --name <源数据集同名>`）。

## 6. YAML 配置

### 6.1 维度映射：列名 ↔ 下标

LeRobot 不存「维度 id」，而是把每个特征存成**定长向量**，每一维的语义写在
`meta/info.json` 的 `features.<特征>.names` 里：

```json
"features": {
  "action": {
    "dtype": "float32",
    "shape": [6],
    "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
              "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
  },
  "observation.state": { "shape": [6], "names": [ ...同上... ] }
}
```

YAML 里 `joints` 的**键**就是「取哪一维」，脚本按下面的顺序解析
（实现见 `resolve_dataset_index()`）：

1. 键是整数（YAML 写 `0:` 就是整数）→ 直接当 0 起始下标；
2. 键是字符串且等于 `names` 里的某一项 → 取它的下标（**推荐，最直观**）；
3. 键是纯数字字符串（`"0"`、`"+3"`）→ 当成下标；
4. 都不匹配 → 报错，并列出该特征所有可用名字。

`pickup_demo` 的实际对应：

| 下标 | `names` 里的名字 | YAML 键 | 映射到 |
|---|---|---|---|
| 0 | `shoulder_pan.pos` | `shoulder_pan.pos` | URDF 关节 `shoulder_pan` |
| 1 | `shoulder_lift.pos` | `shoulder_lift.pos` | `shoulder_lift` |
| 2 | `elbow_flex.pos` | `elbow_flex.pos` | `elbow_flex` |
| 3 | `wrist_flex.pos` | `wrist_flex.pos` | `wrist_flex` |
| 4 | `wrist_roll.pos` | `wrist_roll.pos` | `wrist_roll` |
| 5 | `gripper.pos` | `gripper.dataset: gripper.pos` | 夹爪维（`norm` 后 0~1） |

两个要点：

- **每个特征各自解析**：`action` 和 `observation.state` 各有一份 `names`，
  顺序不同也能各自配；同名列只会出现在对应特征里。
- **每条 chain 各自解析**：`0–5` 给 `arm`（arm.urdf）、`6–11` 给 `hand`（hand.urdf）
  可以同时存在，互不干扰。

数据集没有 `names`（`names: null`）时，等价写法是直接用下标：

```yaml
chains:
  - name: arm
    joints:
      0: {joint: shoulder_pan}
      1: {joint: shoulder_lift}
      2: {joint: elbow_flex}
      3: {joint: wrist_flex}
      4: {joint: wrist_roll}
    gripper:
      dataset: 5
      mode: raw
```

怎么确认解析对不对：

```powershell
# 会逐条打印 "[PASS] action: 'shoulder_pan.pos' -> shoulder_pan: 列下标 0"
python joint_to_ee/test_ee.py offline -c joint_to_ee/config/so101_ee.yaml `
    --dataset ..\record\datasets\pickup_demo
```

或者看转换日志 `*_convert_log.json` 里的 `config.chains[].joint_mapping`
（每条都带 `dataset_key` / `urdf_joint` / `urdf_limit`）。

### 6.2 配置文件全文

```yaml
# ---- 全局默认值 (每条 chain 可单独覆盖) ----
urdf: ../../../visualize/.../so101_new_calib.urdf  # 相对路径按配置文件所在目录解析
base_link: base_link          # 可选，默认取 URDF 根 link
pose_format: xyz_rot6d
quat_order: xyzw
joint_unit: deg               # 关节默认单位：rad | deg

# ---- 哪些特征要转换 ----
# 简写（= 所有 chain 都参与 + 其余维度原样保留）
inputs: [action, observation.state]

# 详细写法（可逐个特征指定）
# inputs:
#   action:
#     chains: [arm]            # 只让这些 chain 参与；省略 = 全部
#     passthrough: auto        # auto(默认)=未使用的列原样追加 / [] = 丢弃 / [列名或下标]
#   observation.state:
#     chains: [arm, hand]
#     passthrough: auto

keep_joint_state: true        # 可选：保留原始关节
joint_state_feature: observation.state.joint
# joint_state_source: observation.state   # 原始关节角来自哪个特征（默认）

# ---- 一条或多条串联链 ----
chains:
  - name: arm                 # 输出名前缀：arm.x / arm.rot6d.0 / arm.gripper
    # urdf: ../../../path/to/arm.urdf     # 可选：这条链单独用另一个 URDF
    # base_link: base_link                # 可选
    end_effector_link: gripper_frame_link
    tool_xyz: [0, 0, 0]       # TCP 平移（米，末端 link 坐标系）
    tool_rpy: [0, 0, 0]       # TCP 姿态（弧度）
    joints:
      shoulder_pan.pos: {joint: shoulder_pan}
      shoulder_lift.pos: {joint: shoulder_lift, unit: deg, scale: 1.0, offset: 0.0}
      # 简写：shoulder_pan.pos: shoulder_pan
    gripper:                  # 可选；整段删除则不输出夹爪维
      dataset: gripper.pos
      mode: norm              # raw | norm
      min: 0.0
      max: 100.0

  # - name: hand              # 第二条链：可以指向另一个 URDF
  #   urdf: ../../../path/to/hand.urdf
  #   base_link: hand_base
  #   end_effector_link: index_fingertip
  #   joints:
  #     index_0.pos: {joint: index_joint_0}
  #     index_1.pos: {joint: index_joint_1}
```

规则：

- **列 → 关节**：`joints` 的键可以写名字或整数下标，解析规则见 6.1；
  只有出现在 `joints` 里的列才参与 FK，其余列按 `passthrough` 处理。
- **单位换算**：`q = value * unit_scale * scale + offset`；
  `unit_scale`：`rad -> 1.0`、`deg -> pi/180`。方向相反用 `scale: -1`。
- **每条 chain 独立**：`urdf`、`base_link`、`end_effector_link`、`joints`、`gripper`
  都可以不同；同一个 URDF 文件只解析一次。
- **每个特征独立**：`inputs.<特征>.chains` 决定这条链用不用；未被任何 chain/gripper
  用到的列，按 `passthrough` 处理（默认原样保留在末尾）。
- **输出列名**：chain 用 `name` 做前缀，原样保留的列沿用原列名；重名会直接报错。
- 双臂：在 `chains` 下再写一条链，输出维度自动变成两条链之和。

## 7. 单位 / 符号 / 零位校准

不同机器人（甚至同一型号不同标定）的关节零点与方向可能不同，转换前务必先干跑：

1. `--no-write` 会打印每个关节的输入范围，并与 URDF `limit` 对比；
2. 若整体超出，多半是 `joint_unit` 写错（SO-101 数据是 `deg`）；
3. 若某个关节方向相反，把该关节 `scale` 设为 `-1`；
4. 若存在固定零位偏差，用该关节的 `offset`（弧度）修正；
5. 夹爪 `mode: norm` 时，`min/max` 按你的数据量程配置（SO-101 约 `0~100`）；
6. 最终可用可视化/实机对比几个关键帧的末端位置，确认方向与量级合理。

## 8. 用转换后的数据训练 X-VLA

```bash
lerobot-train \
  --dataset.repo_id=<输出数据集> \
  --policy.path=lerobot/xvla-base \
  --policy.action_mode=auto \
  --policy.max_action_dim=20 \
  --policy.dtype=bfloat16 \
  ...
```

- 单臂 10 维动作：`action_mode=auto`（不足 20 维自动 padding，loss 只算真实维度）。
- 双臂 20 维：可用 `action_mode=ee6d` 或 `auto`。
- 若 `observation.state` 也一起转换，proprio 与动作处于同一末端位姿空间。

## 9. URDF 与实机匹配测试（test_ee.py）

> 更简单、推荐优先使用的方案见 [../urdf_check/README.md](../urdf_check/README.md)：
> tkinter 骨架查看器 + 实机关节量程探针，依赖更少，先量量程和连杆长度。
> 本节的 `test_ee.py` 保留作为更复杂的半自动测试。

`convert_joint_to_ee.py` 只保证“按 URDF 计算”，**不保证 URDF 与实机一致**。
CAD 导出的 URDF 可能存在连杆长度、关节 origin/axis、零位、单位/符号差异。
`test_ee.py` 提供一套由易到难的检查，建议按下面顺序做。
以下命令均在 `process` 目录下执行。

### 9.1 测试方案总览

| 步骤 | 模式 | 是否接实机 | 检查内容 | 通过的标志 |
|---|---|---|---|---|
| 1 | `offline` | 否 | URDF 解析、链、limit、数据集映射、FK 实现 | 全部 PASS |
| 2 | `pose` | 是（只读） | 实机关节角 → FK 位姿是否合理 | 读数在 URDF limit 内，位姿量级合理 |
| 3 | `jog` | 是（会动，键盘控制） | 键盘点动：关节角 / 末端 xyz，核对方向/行程/限位 | 方向符合直觉，到限位自动停住 |
| 4 | `joint` | 是（会动） | 逐关节位移方向/幅度 | 方向一致，距离误差 ≤ max(1cm, 30%) |
| 5 | `measure` | 是（会动） | 绝对位置抽检 | 残差 ≤ 2cm（可配置） |

> **本机实测参数**：SO-101 follower 为 `--port COM10 --id follower_arm_R07260614`
> （leader 为 `COM9`）。下面实机命令均按此参数书写，串口号不同请自行替换。
> 实机命令默认带 `--connect-timeout 15`（秒），串口号或校准 id 写错时会在超时后
> 报错退出并列出可用串口，**不会卡死终端**；设为 `0` 表示不限时。

### 9.2 第一步：离线自检

```powershell
# URDF 解析 + 链 + limit + q=0 位姿
python joint_to_ee/test_ee.py offline -c joint_to_ee/config/so101_ee.yaml

# 额外检查数据集关节列名/下标是否都能解析
python joint_to_ee/test_ee.py offline -c joint_to_ee/config/so101_ee.yaml --dataset output_meta\pickup_put_trimmed

# 额外用 placo 对同一 URDF 做 FK 交叉验证（需要 placo）
python joint_to_ee/test_ee.py offline -c joint_to_ee/config/so101_ee.yaml --placo
```

- `q=0 FK` 应给出一个物理上合理的末端位置（SO-101 约 `x≈0.39m, z≈0.23m`）。
- 若 `--placo` 的 max 误差明显大于 `1e-4`，说明本地 FK 解析/实现有问题，
  先不要接实机。
- 若数据集映射 FAIL，先改 YAML 的 `joints` 键（必须是 `features.names` 里的名字）。

### 9.3 第二步：实机姿态读数（只读）

```powershell
# 单次读取
python joint_to_ee/test_ee.py pose -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614

# 连续刷新（只读，不驱动）
python joint_to_ee/test_ee.py pose -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --watch
```

检查点：

- 每个关节读数是否在 URDF `limit` 内（超出会打印警告）；
- 手动缓慢移动机械臂，FK 的 `x/y/z` 变化方向是否与直觉一致；
- `rot6d` 是否连续变化（若某关节一动就跳变，可能是单位/符号问题）。

### 9.4 第三步：键盘手动点动（推荐先做）

脚本**不会自动运动**，完全由你按键控制，按一下动一下，适合手把手核对方向、行程和限位。
共两种模式，运行中按 `c` 随时切换：

- **关节模式**（默认）：一次只转一个关节；
- **末端模式**：控制末端在 `x/y/z` 上前后 / 左右 / 上下移动，用数值逆运动学
  （差分雅可比 + 位置/姿态加权阻尼最小二乘 DLS）反解关节角。

```powershell
# 关节模式（默认）
python joint_to_ee/test_ee.py jog -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614

# 启动即进入末端 xyz 模式（步长 10mm）
python joint_to_ee/test_ee.py jog -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --cartesian --ee-step 0.01
```

公共按键：

| 按键 | 作用 |
|---|---|
| `c` | 在「关节模式」和「末端 xyz 模式」之间切换 |
| `[` / `]` | 步长减半 / 加倍（关节模式 0.1°~`--max-relative-target`；末端模式 1~100mm） |
| `p` / 空格 | 打印当前关节角与 FK 末端位姿 |
| `q` / `Esc` | 退出 |

关节模式按键：

| 按键 | 作用 |
|---|---|
| `↑` / `w` | 当前关节正向动一步（`+step`） |
| `↓` / `s` | 当前关节反向动一步（`-step`） |
| `←` `→` / `Tab` | 切换当前关节 |
| `1`–`9` | 直接选第 N 个关节 |

末端模式按键（沿 `base_link` 坐标轴，SO-101 通常 x 前、y 左、z 上）：

| 按键 | 作用 |
|---|---|
| `↑` / `w` | `+x` 前 |
| `↓` / `s` | `-x` 后 |
| `←` / `a` | `+y` 左 |
| `→` / `d` | `-y` 右 |
| `r` | `+z` 上 |
| `f` | `-z` 下 |

**限位保护（核心）**：每个关节的可用范围 =
`电机标定范围 ∩ URDF limit`，再向内收 `--margin-deg`（默认 1°）安全余量。

- 关节模式：目标角一律先 `clamp` 到该范围，**到限位就动不了**（提示“已到上限/下限”）；
- 末端模式：IK 解出的各关节增量先等比例限幅（`--ee-max-joint-step`，默认 5°/步，
  保证运动方向不改变），再逐关节 `clamp` 到限位；若所有关节都被挡住，就提示
  “关节已到限位，末端无法继续移动”。夹爪只有电机标定范围。

末端模式还有两道保护：

1. **姿态保持**：DLS 同时约束位置和姿态（`--ik-rotation-weight`，默认 0.1），
   避免末端一边平移一边翻转；
2. **发送前方向校验**：用限位裁剪后的指令做 FK，若预测位移沿按键方向不足 50%、
   或横向偏离超过 50%，说明被限位/工作空间卡住，**本步直接放弃不发送**。

每次点动后会打印一行 `指令 / 预测 / 实测`（mm）。若 `实测` 明显小于 `预测`，
看紧随其后的“未到位：xxx 还差 N°”（重力/负载）或“目标被 max_relative_target 裁剪”
提示，而不是 IK 算错。

参数：`--step`（关节模式初始步长，默认 2°）、`--cartesian`（启动即末端模式）、
`--ee-step`（末端模式步长，默认 0.01m）、`--ee-max-joint-step`（末端模式每步每关节
最大转动量，默认 5°）、`--ik-damping`（DLS 阻尼 λ，默认 0.01）、
`--ik-rotation-weight`（IK 姿态保持权重，默认 0.1；调大姿态更稳但位置误差变大）、
`--margin-deg`（安全余量，默认 1°）、`--settle`（点动后先等待的时间，默认 0.3s；
之后还会轮询关节角直到到位，最多再等 4 倍该值）、
`--fps`（按键轮询频率，默认 30）、`--yes`（跳过开始前确认）。

检查点：

- 关节模式按 `↑`/`↓` 时，对应关节的转动方向是否符合直觉（反了则该关节 `scale: -1`）；
- 末端模式按方向键时，状态行 `实测` 是否与按键方向一致、量级接近 `预测`；
- 一路按到限位，机械臂是否自动停住且不再继续（不会顶到硬限位）；
- 按 `p` 观察 FK 末端位姿是否随运动合理变化。

### 9.5 第四步：单关节位移测试（核心）

```powershell
# 先干跑：只打印每个关节的目标和预测位移，不动机械臂
python joint_to_ee/test_ee.py joint -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --dry-run

# 正式测试：每个关节 8°，每次运动后等待 1.5s
python joint_to_ee/test_ee.py joint -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --delta-deg 8
```

流程：

1. 把机械臂摆到工作空间**中间**，周围留出至少 30cm；
2. 脚本临时关闭力矩，让你手动摆好基准位姿，然后重新使能；
3. 对每个手臂关节，脚本单独命令 `+8°`（靠近限位时自动改成 `-8°`）；
4. 脚本用**实际关节读数**做 FK，打印预测的末端位移向量、距离和主方向；
5. 你用直尺/卷尺量末端实际移动距离，并观察方向；
6. 输入实测距离和方向是否一致，脚本自动回到基准位姿，测试下一个关节；
7. 结束后打印汇总与 YAML 修改建议，并写
   `test_ee_joint_report.json`。

判定标准：

- 方向一致；
- 实测距离与 FK 预测距离误差 ≤ `max(1cm, 30%)`；
- 实际关节变化与命令相差 ≤ 2°（否则可能是限位/负载/安全裁剪）。

结果解释：

| 现象 | 最可能原因 | 处理 |
|---|---|---|
| 方向相反 | 该关节符号反了 | 该关节 `scale: -1` |
| 距离差约 57.3 倍 | 单位错（deg/rad） | 检查 `unit` |
| 距离比例不对 | `scale` 不对 | 调整 `scale` |
| 方向对但幅度/方向逐渐偏 | URDF 连杆长度或 origin 不对 | 换正确 URDF，配置无法修正 |
| 方向完全不对、幅度接近 | URDF joint axis/origin 不对 | 换正确 URDF |
| 某个关节几乎不动 | 关节映射错/mimic 配置错 | 检查 YAML 与 URDF |
| `measure` 里各点残差方向一致 | 零位/base/TCP 固定偏移 | 关节 `offset` 或 `tool_xyz` |

> `wrist_roll` 主要改变姿态，末端平移很小；此时距离测量意义有限，
> 重点看方向/姿态变化，或在夹爪上贴一个标记观察旋转。

### 9.6 第五步：绝对位置抽检

```powershell
python joint_to_ee/test_ee.py measure -c joint_to_ee/config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --samples 5
```

流程：

1. 在桌面上标出 `base_link` 原点，并确认 URDF 坐标轴方向
   （SO-101 通常 x 向前、y 向左、z 向上）；
2. 脚本关闭力矩，你手动把末端移到方便测量的位置；
3. 脚本打印 FK 预测的 `x/y/z`；
4. 你按 base 坐标轴用尺子量实际 `x/y/z` 并输入；
5. 重复 5 个位姿，脚本输出平均残差、最大残差和系统性偏移判断。

- 残差 ≤ 2cm：认为 URDF 与实机在测量精度内一致；
- 各点残差方向一致：可能是 base/TCP 固定偏移；
- 残差随伸展距离变大：更可能是连杆长度/origin 误差，需要换 URDF。

### 9.7 安全注意事项

- `jog` / `joint` / `measure` 会真实驱动机械臂；先小角度/小步长试；
- `jog` 到限位会自动停住（不会越界），但仍请留意关节是否顶到周围物体；
- `jog` 末端模式下，一次点动会**同时驱动多个关节**（由 IK 求解），动作幅度比关节模式大，
  请先用小步长（如 `--ee-step 0.005`）在空旷区域试，并确认周围无人/无障碍；
- 某方向被限位/工作空间卡住时，末端模式会**放弃该步不发送**，这是预期保护，不是故障；
- 手边保留急停/断电开关，机械臂周围不要放人或易碎物；
- 手动摆位时力矩会关闭，请托住机械臂，避免自由下落；
- 默认 `--delta-deg 8`、`--max-relative-target 10`，不要一开始就用大角度；
- 任何异常都会在 `finally` 中断开机器人（默认断开时卸力）。

### 9.8 测试的局限

- 尺子测量精度约 1–2cm，只能发现明显的连杆/符号/单位错误；
- `--placo` 只验证 FK 实现是否与可信库一致，**不验证 URDF 与实机一致**；
- URDF 的 mesh 不参与 FK，因此网格外观不一致不影响本测试；
- SO-101 是 5 自由度臂，无法精确跟踪任意 6D 姿态，姿态残差天然大于位置残差；
- 若需要毫米级验证，建议用标定板/ArUco + 相机 PnP 做外部位姿测量
  （需要额外的相机标定，本脚本未包含）。

## 10. 限制

- FK 只支持**串联链**；关节类型支持 `fixed / revolute / continuous / prismatic`
  （含 `mimic`）。
- 只处理 LeRobot **v3.0**。
- 转换不改动视频、episode 切分与任务描述，只重写数值列和统计量。
- 位姿默认相对 URDF `base_link`；若需要世界坐标系，请在 URDF 中增加固定的
  base 到 world 变换，或把 `base_link` 指到对应 link。
