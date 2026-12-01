# urdf_check

一套**最小依赖**的 URDF 检查工具，专门解决两个问题：

1. **URDF 和实物到底对不对得上**（连杆长度、关节方向、零位）；
2. **末端控制为什么老是对不上、超限**（关节真实量程与 URDF/校准范围不一致）。

和之前的自动位移测试相比，这里不自动做大范围动作：

- 先用 **viewer** 看骨架、量关节点距离；
- 再用 **probe range** 手动量每个关节的真实最小/最大角度；
- 然后用 **probe pose** 捕获实机姿态，加载到 viewer 里对比；
- 再用 **probe jog** 每次只动 1~3°，发送前做双重限位检查；
- 最后用 **ee_control** 做末端 xyz / rpy 步进和指定位姿控制（IK），失败会写明原因。

## 依赖

- `urdf_viewer.py`：Python 3 + `tkinter`（标准库）+ `numpy`
- `urdf_probe.py`：`numpy` + `PyYAML` + 已安装的 `lerobot`
- `ee_control.py`：额外需要 `torch` + `pytorch-kinematics`（实机时还需 `lerobot`）
  - 安装：`<python> -m pip install pytorch-kinematics`

不需要 matplotlib / placo / pybullet / trimesh。

## 文件

```
urdf_check/
├── urdf_kin.py       极简 URDF 解析 + 全树 FK + <visual> 几何
├── mesh_io.py        STL / OBJ 读取 + box/cylinder/sphere 生成
├── urdf_viewer.py    3D 查看器（骨架 + 外观 mesh + 点对点距离）
├── urdf_probe.py     实机探针（watch / pose / range / jog）
├── ee_control.py     末端位姿控制（xyz / rpy 步进 + 指定目标，IK）
├── config/so101_check.yaml   SO-101 示例配置
└── README.md
```

---

## 1. urdf_viewer.py：先看 URDF 本身

```powershell
# 默认使用 config/so101_check.yaml，默认显示外观
python urdf_check/urdf_viewer.py

# 只看骨架，不加载 mesh
python urdf_check/urdf_viewer.py --no-visual

# 直接指定 URDF / 末端 link
python urdf_check/urdf_viewer.py --urdf path/to/robot.urdf --ee-link gripper_frame_link

# mesh 在另一个目录（或 STL 单位是 mm）
python urdf_check/urdf_viewer.py --assets-dir path/to/assets --mesh-scale 0.001

# 加载实机捕获的位姿
python urdf_check/urdf_viewer.py --pose pose.json
```

> 默认配置指向 `SO101_sim/so101_new_calib_with_handeye.urdf`（带手眼相机，mesh 是真实
> STL）。这份 URDF 的根 link 叫 `base`、5 个臂关节叫 `"1".."5"`、末端取 `jaw`，
> 和官方 `so101_new_calib.urdf`（`base_link` / `shoulder_pan` / `gripper_frame_link`）
> 不同，照抄会报「URDF 中没有末端 link」。想看相机位姿用 `--ee-link handeye_cam`；
> 换回官方 URDF 时把 yaml 里的 `base_link` / `end_effector_link` / `joints` 一并改过去。

操作：

- 左侧每个可动关节一个滑条；拖动时骨架/外观实时更新。
- 鼠标左键拖动旋转视角，滚轮缩放。
- “点对点距离”：选两个点（`base` / 任意关节 / `ee`），实时显示 mm 和 m。
- “打印关节值”：把当前滑条值打印到终端，并显示 `joints_rad` JSON。
- “打印连杆长度”：按 `base -> ee` 链打印相邻关节点距离，直接和实物尺子测量对比。

### 1.1 外观显示（默认开启）

- 读取 URDF `<visual>` 里的 `mesh` / `box` / `cylinder` / `sphere`，
  应用 `<origin xyz rpy>`、`scale` 和 `<material><color rgba>`。
- mesh 默认按 URDF 同目录的相对路径查找；也可以用 `--assets-dir` 指定资源根目录。
- STL 支持二进制/ASCII，OBJ 支持 `v/f`（会自动三角化）。
- 如果某个 mesh 缺失、格式不支持，或者只是 **Git LFS pointer**，会在终端打印
  `[跳过] ...`，只跳过该 visual；如果一个都没加载成功，则回退为纯骨架显示。
- 三角面按 `--mesh-max-faces`（默认 50000）做**顶点聚类简化**：把空间上很近的顶点
  合并、丢掉退化三角形，不会像“隔几个面抽一个”那样在表面挖出小洞。
- 面数预算按各零件的**表面积**分配，大零件多分、小零件少分，整体三角面大小一致；
  每个零件至少保留 16 面（否则会直接消失），所以预算设得极小时总数可能略超预算。
- 自动生成两份 LOD：拖动滑条/旋转/缩放/改窗口大小时用低模（约 3200 面，跟手），
  停手 180ms 后自动补画全模；连续事件按 16ms 合并，不会越拖越卡。
- 默认视角是从侧面看（yaw=90°、pitch=35°），机械臂长轴横在屏幕上。首次显示时按模型
  投影范围自动缩放并居中（四周约 8% 边距）；还没手动滚轮缩放过时，改窗口大小也会重新
  适配，所以不会出现一大片空白或末端被裁掉。手动缩放后就不再自动适配。
- STL 单位是毫米时加 `--mesh-scale 0.001`。
- 机器较慢或想更流畅时，可把预算降到 `--mesh-max-faces 20000`（外观几乎无差别）。

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--visual / --no-visual` | `--visual` | 是否显示外观 |
| `--assets-dir` | 无 | mesh 资源目录（按文件名/相对路径回退查找） |
| `--mesh-max-faces` | 50000 | 全模三角面总预算（拖动时自动用约 3200 面的低模），越小越流畅 |
| `--mesh-scale` | 1.0 | mesh 全局缩放 |

> `visualize/.../so101/assets/*.stl` 原本只有 Git LFS pointer（约 135 字节），
> 现已替换为上游 `TheRobotStudio/SO-ARM100` 的真实 STL（13 个文件，共约 32 万个三角面）。
> 若以后又变回 pointer：`[跳过] <完整路径>: Git LFS pointer` 表示**文件找到了但内容无效**，
> 需要 `git lfs pull`，或直接把真实 STL 放到该 assets 目录。

> 骨架线段长度 = 相邻关节原点距离，这正好对应“两个关节轴/关节点之间的距离”，
> 是 FK 是否正确的核心；外观用于更直观地对照实物。

**怎么用它核对实物：**

1. 用尺子/卡尺量实物上相邻关节轴的距离（例如肩部到肘部、肘部到腕部）；
2. 在 viewer 里选对应的两个关节，读 mm；
3. 差异 > 5mm 就要怀疑 URDF 连杆长度或 joint origin 不对；
4. 在 viewer 里把关节拖到和实物相似的角度，看末端位置/方向是否一致。

---

## 2. urdf_probe.py：再量实机

所有命令在 `process` 目录执行；`--port` 是串口（如 `COM10`），
`--id` 是校准 id（必须和 `lerobot-calibrate` 时一致）。

### 2.1 watch：只读实时读数

```powershell
python urdf_check/urdf_probe.py watch -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101
```

- 实时打印关节角（deg/rad）和 FK 末端位姿；
- 不发送任何指令，安全；
- 手动缓慢移动机械臂，观察 URDF 的 `x/y/z/rot6d` 是否连续、方向是否合理。

### 2.2 pose：捕获一个位姿给 viewer

```powershell
python urdf_check/urdf_probe.py pose -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --save pose.json

python urdf_check/urdf_viewer.py --pose pose.json
```

- 打印当前关节角、FK 位姿、链上相邻关节点距离；
- `joints_rad` 直接保存给 viewer，viewer 会把滑条设到同一姿态；
- 把实物和 viewer 并排看，最容易发现方向/零位问题。

### 2.3 range：量真实关节量程（核心）

```powershell
python urdf_check/urdf_probe.py range -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --save range.json
```

流程：

1. 脚本一次性关闭**所有电机**的力矩（含夹爪这类没写进 `joints` 的电机），
   机械臂会自由下落，务必先托住；
2. 后台线程约 100 Hz 连续读取，屏幕实时刷新每个关节当前见到的 `min~max`；
3. 你托住机械臂，把每个关节依次慢慢推到物理最小、最大位置——推某个关节时
   可以随时摆开其他关节让路，不会再被锁死的关节挡住；
4. 全部推完后按 Enter（不用一个一个确认），脚本取采样到的极值；
5. 输出实测范围，和 URDF limit、电机校准范围对比，给出修改建议；
6. 退出前把目标位置设为当前实际位置再重新使能，机械臂不会弹回旧目标。

> 只放开单关节时，其余关节仍被力矩锁死，目标关节会被机构挡住、推不到极限；
> 所以这里必须全部放开。行程 < 1° 的关节（没推动）会被标成 `[未移动]` 跳过。

输出三列（都是电机报告的 deg）：

| 列 | 含义 |
|---|---|
| URDF范围 | URDF limit 按 YAML 的 unit/scale/offset 反算到电机角度 |
| 校准范围 | Feetech 校准的 `range_min/range_max` 反算到角度（命令会被裁剪到这里） |
| 实际范围 | 你手动推到的物理最小/最大 |

常见结论：

| 现象 | 原因 | 修改 |
|---|---|---|
| 实际 ≈ [-URDF_hi, -URDF_lo] | 方向反了 | 该关节 `scale: -1` |
| 实际范围整体平移 | 零位偏了 | 调整该关节 `offset`（脚本会算出建议值） |
| 实际行程比 URDF 窄 | URDF limit 太宽 / 机械限位不同 | 以实机范围为准，不要按 URDF 极限发指令 |
| 实际值超出校准范围 | 校准范围没覆盖真实行程 | 重做校准或扩大 `range_min/max` |

> **“超限”很多时候不是 URDF limit 的问题，而是 Feetech 校准范围把命令裁剪了。**
> `range` 模式会把这个范围直接打出来。

### 2.4 jog：单关节小步控制

```powershell
python urdf_check/urdf_probe.py jog -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --joint shoulder_pan.pos --step 2
```

- 每次输入 `+` / `-` 移动 2°，`q` 退出；
- 发送前检查 **电机校准范围 ∩ URDF 范围**，超出直接拒绝；
- 每次移动后打印实际关节角和 FK 末端位姿；
- 这是会主动驱动机械臂的模式之一（另一个是 `ee_control`），步长建议从 1~2° 开始。

---

## 3. ee_control.py：末端位置 / 姿态控制（IK）

用 **pytorch-kinematics** 的 `PseudoInverseIK`（阻尼最小二乘 + 16 组初值批量求解 +
关节限位投影）把末端目标位姿换算成关节角。实测单次求解 15~30 ms，位置/姿态步进
成功率接近 100%（6 维不可达的情况会在 `--iterations` 内跑满并如实报告残差）。

### 3.1 先不接硬件：dry-run 验证

```powershell
python urdf_check/ee_control.py step -c urdf_check/config/so101_check.yaml --dry-run
```

- 不连串口，初始关节角全 0，只验证 URDF 解析、IK、限位和插值逻辑；
- 启动时会打印 IK 后端、被冻结的关节、每个关节的安全范围，并做**两套 FK 自检**
  （`urdf_kin` 与 `pytorch-kinematics`，正常应 < 0.1 mm / 0.1°）。

### 3.2 step：xyz / rpy 步进

```powershell
python urdf_check/ee_control.py step -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101
```

进入交互后（坐标都在 `base` 系，位置 m、角度 deg）：

| 命令 | 说明 |
|---|---|
| `x+ [mm]` / `x- [mm]` | 沿 base x 平移，省略数值用 `--step-mm`（默认 5 mm） |
| `y+ [mm]` / `y- [mm]` | 沿 base y 平移 |
| `z+ [mm]` / `z- [mm]` | 沿 base z 平移 |
| `rx+ [deg]` / `rx- [deg]` | 绕 base x 旋转，省略数值用 `--step-deg`（默认 2°） |
| `ry+ [deg]` / `ry- [deg]` | 绕 base y 旋转 |
| `rz+ [deg]` / `rz- [deg]` | 绕 base z 旋转 |
| `go x y z [r p y]` | 绝对目标：3 个数只控位置，6 个数控全位姿 |
| `p` / `j` / `h` / `q` | 打印位姿 / 关节角 / 帮助 / 退出 |

> **5 自由度：** xyz 步进只约束位置（姿态自由），rpy 步进只约束姿态（位置自由）。
> 所以 `x+` 之后姿态可能有 1° 左右漂移，`rz-` 之后位置可能有 2 cm 左右漂移，
> 输出里会标注 `(位置模式不约束姿态)` / `(姿态模式不约束位置)`，这不是 IK 算错。
> 多个解都达标时，先选不约束维度漂移最小的，再选关节变化最小的（避免翻腕）。

### 3.3 go：一次到指定位置

```powershell
python urdf_check/ee_control.py go -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --xyz 0.05 -0.25 0.25
python urdf_check/ee_control.py go -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --xyz 0.05 -0.25 0.25 --rpy 0 80 0
python urdf_check/ee_control.py go -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 --xyz 0.02 0 0 --rel
```

- `--xyz` 是 `base` 系绝对位置（m），加 `--rel` 变成相对当前位姿的位移；
- `--rpy` 是 `base` 系绝对姿态（deg，`Rz @ Ry @ Rx`），加 `--rel` 表示在当前姿态上叠加；
- 不给 `--rpy` 只控位置；给了就同时控 6 维，残差会如实打印（5 自由度通常做不到 0）；
- IK 失败返回码 **2**，成功返回 0，便于脚本判断；
- 若解出的关节跳变超过 `--max-total-step`，会打印 `[拒绝] 单条命令关节变化过大 ... 未下发运动。`，
  这是保护不是报错：换成更近的目标，或先分段逼近。

### 3.4 mouse：鼠标实时遥操作（保持力矩）

```powershell
python urdf_check/ee_control.py mouse -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101
```

- 左键拖动：base **x-y 平面**平移（右 +x / 左 -x / 上 +y / 下 -y）；
- 右键拖动：上下 = base **z** 升降，左右 = 绕 base z **偏航**；
- 滚轮：倍率 0.2x ~ 3x（速度模式下是速度倍率，距离模式下是量程倍率）；
- **M 键在「速度模式」和「距离/角度模式」之间切换**；
- **松开按钮即停，但力矩保持**：空闲时按 10 Hz 补发上一次目标关节角，抵抗重力下垂；
- **ESC（或关闭窗口）释放力矩并退出**，机械臂会失力下垂，退出前请先托住。

两种控制方式：

| 模式 | 拖动含义 | 适用 |
| --- | --- | --- |
| `velocity`（默认） | 偏移量 = **速度**，按住不放持续运动 | 大范围、连续走位 |
| `increment` | 偏移量 = **末端位移量**，拖多少走多少 | 精确定位，走到指定距离/角度 |

距离模式的换算：按下瞬间记下当时的目标位姿作为锚点，鼠标偏移满 `DRAG_FULL_PX`
（120 px）对应 `--drag-range-mm`（默认 60 mm）平移或 `--drag-range-deg`
（默认 45°）偏航，偏移量线性映射、超出即饱和。控制循环把「目标位姿 − 当前目标」
的位置误差乘比例增益（`POSE_KP = 6 /s`）当作速度交给 IK，因此末端会稳定收敛到
目标位姿：剩 0.5 mm / 0.3° 以内即停住并保持力矩，拖动快慢只影响追上的速度，
不影响最终走多远。

启动时用 `--mouse-mode increment` 可直接进入距离模式，量程可用
`--drag-range-mm` / `--drag-range-deg` 调整。

```powershell
python urdf_check/ee_control.py mouse -c urdf_check/config/so101_check.yaml --port COM10 --id my_so101 `
  --mouse-mode increment --drag-range-mm 40 --drag-range-deg 30
```

控制循环每个周期读当前关节角，用数值雅可比 + 阻尼最小二乘（DLS）把末端速度
直接换算成关节增量，按 `速度 × dt` 累加后下发；单周期关节变化超过
`--mouse-max-joint-step`（默认 8°）时按比例缩小而不是丢弃本周期，只有在关节
真正顶到限位时才保持不动并在日志里限频提示。两种模式共用这条链路，也都受
`--vmax-mm`（默认 30 mm/s）与 `--wmax-deg`（默认 20 deg/s）限速。

增量是**累积在上一次下发目标上**的，不是每周期从实测角重算：SO-101 是 STS3215
舵机，有 0.4° 量级的死区/静摩擦，而 30 Hz 下每周期增量常只有 0.1° 左右，若每次都
从实测角重算，目标永远累积不到死区之上，机械臂会纹丝不动。目标领先实测角最多
5°（`MouseTeleop.MAX_LEAD_DEG`），真被卡住时目标不会无限积分跑飞。

拖动时日志每 0.6 s 打一条 `[诊断]`，含鼠标像素、`v`/`ωz`、`q_now`、`ref`、
`step`、`goal`、`sent`（`max_relative_target` 裁剪后的实际下发值）和 `track`
（实机 − 上一周期目标）。`q_now` 不动而 `track` 一直有值 = 舵机没跟上；
`q_now` 与 `track` 都为 0 = 鼠标输入没进来。

### 3.5 日志里能看到什么

默认写 `urdf_check/ee_control.log`（每个会话有 `===== 时间 新会话 =====` 分隔），
`--log <路径>` 改位置，`--no-log` 关闭。日志与终端内容一致：

成功：

```text
[IK 成功] x+ 5 (约束=位置) 18.4 ms / 16 初值 / 迭代 5 / 位置残差 0.000 mm / 姿态残差 1.03 deg
  目标关节角 (deg): 1=-1.03  2=-0.17  3=+0.18  4=+0.04  5=+0.05
  到位: pos=(+0.0054, -0.3009, +0.2857) m  rpy=(+179.95, -0.05, -178.97) deg
  到位残差: 位置 0.00 mm / 姿态 1.03 deg  (1 子步)  (位置模式不约束姿态)
```

不可达（目标在 5 m 外）：

```text
[IK 无解] go (约束=位置, 阈值 位置 <= 0.50 mm) 81.0 ms / 16 初值 / 迭代 60
  目标: pos=(+5.0000, +5.0000, +5.0000) m  rpy=(+177.91, -0.03, -177.94) deg
  最优: 位置残差 8245.03 mm, 姿态残差 106.81 deg
  最优关节角 (deg): 1=-108.00  2=+27.69  3=-48.79  4=-11.17  5=+65.72
  未下发运动。
```

接近但超过容差（6 维目标，5 自由度达不到）：

```text
[IK 残差超限] go (约束=六维, 阈值 位置 <= 0.50 mm 且 姿态 <= 0.50 deg) 85.1 ms / 16 初值 / 迭代 60
  最优: 位置残差 8.73 mm, 姿态残差 0.12 deg
  未下发运动。
```

- `[IK 无解]`：连近似解都没有（目标太远、方向不对）；
- `[IK 残差超限]`：已经找到很接近的解，但超过 `--pos-tol-mm` / `--rot-tol-deg`，
  可适当放宽容差或改用 `go x y z`（只控位置）；
- 两者都**不会下发运动**，日志里有目标位姿、最优残差、最优关节角，方便复现；
- 另外会出现 `[拒绝] 单条命令关节变化过大 / IK 解超出安全范围`：IK 有解但越过安全边界，
  同样不下发。

### 3.6 安全

- IK 关节限位 = **URDF limit ∩ 电机校准范围 − `--margin-deg`（默认 2°）**，
  并且直接写进 pytorch 链的 `low/high`，求解时按限位裁剪；
- 解出来后再逐关节复核，超出范围或单条命令关节变化超过 `--max-total-step`
  （默认 90°）直接 `[拒绝]`；
- 下发按关节空间线性插值，每步不超过 `--max-joint-step`（默认 5°），
  每步等 `--settle`（默认 0.08 s）；
- 同时设置 `max_relative_target`（默认 10°/周期）作为 lerobot 侧的最后一道兜底；
- 实机第一次运行建议 `--step-mm 2 --step-deg 1 --max-total-step 20`。

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `-c/--config` | `config/so101_check.yaml` | YAML 配置 |
| `--chain` | 第一个 | chain 名称或下标 |
| `--port` / `--id` | 无 | 串口 / 校准 id（`--dry-run` 时不需要） |
| `--dry-run` | 关 | 不连硬件，只验证 IK |
| `--log` / `--no-log` | `ee_control.log` | 日志文件路径 / 关闭日志 |
| `--pos-tol-mm` | 0.5 | 位置收敛阈值 |
| `--rot-tol-deg` | 0.5 | 姿态收敛阈值 |
| `--retries` | 16 | IK 初值个数（越多越稳、越慢） |
| `--iterations` / `--lr` | 60 / 0.5 | IK 最大迭代与步长 |
| `--margin-deg` | 2 | 关节安全范围向内收缩 |
| `--max-joint-step` / `--max-total-step` | 5 / 90 | 插值单步 / 单条命令关节变化上限（deg） |
| `--settle` | 0.08 | 每个子步等待（s） |
| `--max-relative-target` | 10 | lerobot 单周期关节变化上限（deg） |
| `--debug` | 关 | 打印完整 traceback |

---

## 4. 推荐排查顺序

```text
1. viewer 看骨架，量相邻关节距离，和实物对比
        ↓
2. probe range 量每个关节真实最小/最大
        ↓
3. 按建议修改 YAML 的 scale / offset（或修正 URDF）
        ↓
4. probe pose --save pose.json + viewer --pose pose.json
   同一姿态下对比虚拟和实物
        ↓
5. probe jog 小幅验证方向
        ↓
6. ee_control step 末端 xyz/rpy 步进，确认轴向与符号
        ↓
7. ee_control go 做指定位置/姿态控制
```

## 5. “末端对不上 / 超限”的常见原因

| 现象 | 最可能原因 | 检查方法 |
|---|---|---|
| 末端位置整体偏一段 | 关节零位/offset 不对 | `range` 看实际范围是否平移 |
| 某个方向完全反了 | `scale` 符号错 | `range` / `jog` 看方向 |
| 一动就顶到限位 | 校准范围比 URDF 窄，命令被裁剪 | `range` 对比“校准范围”和“实际范围” |
| 末端姿态怎么都对不上 | SO-101 只有 5 自由度，无法跟踪任意 6D 姿态 | `ee_control go` 看残差，位置优先 |
| 连杆长度明显不对 | URDF 与实物版本不一致 | viewer 量关节点距离 |
| 某些关节读数很小/很大 | 单位错（deg vs rad） | `range` 看数量级 |

## 6. 安全

- `range` 会关闭**所有电机**（含夹爪）的力矩：先托住机械臂再运行，不要让它自由下落；
- `jog` / `ee_control` 会真实驱动机械臂：先小步长，手边留急停/断电开关；
- 任何异常都会在 `finally` 中断开机器人（默认断开时卸力）；
- 不要用 URDF limit 直接当实机安全范围，优先用 `range` 量到的实际范围。

## 7. 局限

- viewer 用 Tkinter Canvas 逐三角形软件绘制（画家算法），全模 5 万面约需 0.8s；
  拖动时用低模（约 3200 面，一帧约 70ms），所以跟手，但停手后会短暂卡一下再变清晰；
- 画家算法按每个三角面的中心深度排序，像“黑色电机插进黄色打印件”这种 CAD 里本来就
  互相穿插的位置，交界处会出现少量黑/黄杂点或锯齿。这是重叠几何的排序误差，不是面数
  简化挖出来的洞（用 `--mesh-max-faces 10000000` 完全简化掉也一样存在）；
- `range` 依赖你手动推到物理极限，读数会有人为误差；
- 没有做相机标定/外部测量，绝对位置精度约 1~2cm；
- `ee_control` 的 IK 只保证 URDF 数学上可达，实机仍会受回差、重力和校准误差影响，
  到位残差按关节读数 + URDF 算，不等于真实末端精度；
- 所有工具都不自动修改 URDF/YAML，只给出数据和建议。
