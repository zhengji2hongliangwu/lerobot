# infer — X-VLA 策略推理

加载预训练 / 微调后的 X-VLA 模型，在真实 SO-101 上闭环运行。支持两种动作空间：

- **关节空间**（模型输出 6 维关节目标）→ 直接下发，与旧版行为一致。
- **末端空间**（模型输出末端位姿）→ 每帧 URDF IK 反解成关节角后下发。

动作空间按模型 `output_features["action"]` 自动判定，不需要改代码。

## 目录结构

```
infer/
├── infer.py                      # 实机推理主程序（infer.py --config <yaml>）
├── infer_ee_*.py                 # 按模型预设参数的薄封装（透传给 infer.py / xvla_ee_infer.py）
├── xvla_ee_infer.py              # 离线验证（读数据集，不连硬件）
├── fibo_ik.py                    # fibo_motion 的 IK 封装 FiboIKTracker
├── xvla_chunk_delta_processor.py # chunk_delta 后处理器（infer.py 启动时注册）
├── configs/                      # 所有推理配置（7 个 yaml）
├── scripts/                      # 启动脚本（.ps1 / .sh）
├── bench/                        # IK 精度/速度评测与探针
├── tools/                        # make_real_urdf.py：标定限位 → 实机 URDF
├── docs/                         # 说明文档
├── so101_sim/                    # URDF + mesh（so101_new_calib_with_handeye[_real].urdf）
└── reports/                      # bench 产出（archive/ 是历史归档）
```

## 前置条件

- 推理环境见 [docs/install.md](docs/install.md)
- 模型路径、串口、相机写在 [configs/infer_config.yaml](configs/infer_config.yaml)
- 流程说明见 [docs/inference_logic.md](docs/inference_logic.md)
- 真机可行性、三个 EE6D 模型的上机结论与硬件检查清单见
  [docs/real_robot_infer.md](docs/real_robot_infer.md)

## 命令

```powershell
cd infer

python infer.py                                   # 用默认配置
python infer.py --task "pick up object"           # 覆盖任务指令
python infer.py --episodes 3                      # 覆盖回合数
python infer.py --policy-path ./my_checkpoint     # 用本地微调权重
python infer.py --domain-id 11                    # 覆盖 domain_id
python infer.py --device cpu --no-display         # CPU 推理 / 关可视化

python infer.py --config configs/infer_ee_delta.yaml          #末端夹爪 delta 模型
python infer.py --config configs/infer_ee_chunk_delta.yaml    # chunk_delta 模型
python infer.py --config configs/infer_ee_absolute.yaml       # absolute 模型
python infer.py --config configs/infer_ee_chunk_delta_real.yaml  # 实机 URDF + fibo
```

运行中 `ESC` 结束当前回合并进入复位。

## 离线验证 / 推理脚本（三种训练产物）

本目录的 [xvla_ee_infer.py](xvla_ee_infer.py) 支持三种 EE6D checkpoint，并自动识别动作模式；
另外提供两个专用薄封装，按模型的动作模式对号入座：

| 动作模式 | 推理脚本 | 说明 |
|---|---|---|
| `absolute` | [infer_ee_absolute.py](infer_ee_absolute.py) | 模型直接输出绝对位姿 |
| `delta` | [infer_ee_delta.py](infer_ee_delta.py) | 加载时算 chunk delta，后处理加回 state |
| `chunk_delta` | `xvla_ee_infer.py` | 预计算 delta + 前 9 维归一化 |
| `chunk_delta` + state 归一化 | [infer_ee_norm.py](infer_ee_norm.py) | state / action 都 z-score |

```powershell
cd infer

# absolute checkpoint
python infer_ee_absolute.py --policy-path ..\models\xvla_pickup_put_20\2026-10-26\07-25-24_xvla_pickup_put_ee\best --max-frames 100 --device cuda

# delta checkpoint
python infer_ee_delta.py --policy-path ..\models\xvla_pickup_put_20\2026-10-26\09-55-26_xvla_pickup_put_ee_delta\best --max-frames 100 --device cuda --n-action-steps 10

# chunk_delta checkpoint
python xvla_ee_infer.py --policy-path ..\models\xvla_pickup_put_20\2026-10-27\07-18-20_xvla_pickup_put_ee_chunk_delta\best --max-frames 100 --device cuda --n-action-steps 10

# chunk_delta + state 归一化（xvla_train_ee_norm.py 的产物）
python infer_ee_norm.py --policy-path ..\models\xvla_pickup_put_20\<run>\best --max-frames 100 --device cuda
```

要点：

- 默认观测/验证集是**绝对 EE 验证集**
  `outputs/datasets/pickup_put_eval_trimmed_ee_rot6d`（脚本按自身位置推算绝对路径）。
  四种 checkpoint 都能用它：delta / chunk_delta 的后处理都会先还原成绝对位姿，
  再与绝对 GT 比较。也可以用 `--dataset-root` 指向预计算 chunk 数据集。
- 默认 `--kin-dir` 为仓库根目录（`so101_kin.py` 所在位置），无需额外指定。
- 专用脚本会强制传 `--expected-mode`，拿错模型会直接报错，例如：
  ```
  checkpoint 实际动作模式为 'delta'，但 --expected-mode='absolute'。
  ```
- `--dump-json ./rollout.json` 可导出每步绝对 EE + 夹爪；加
  `--ik-config ./configs/infer_config.yaml` 会额外输出 IK 后的 6 维关节命令。
- 三个脚本共用同一套预处理/后处理实现，`infer_ee_absolute.py` /
  `infer_ee_delta.py` / `infer_ee_norm.py` 只是包装，不复制逻辑。
- `infer_ee_norm.py` 对应 state + action 都归一化的 checkpoint：预处理会把
  `observation.state` 和 action 都 z-score，后处理用**原始 state** 做
  `absolute = Δ + state`。checkpoint 里已带统计量，无需额外配置。

### 真机部署（infer.py）

四种 EE6D checkpoint 都可以用 [infer.py](infer.py) 直接跑，关键是 `ee.state`：

```yaml
policy:
  path: <checkpoint>/pretrained_model
ee:
  enabled: true
  pose_format: xyz_rot6d
  state: ee        # 训练时 observation.state 是 10 维末端位姿
domain:
  domain_id: 0
```

四个模型对应的现成配置（已按各自动作模式设置 `ee.state: ee`、`domain_id` 与
`policy.n_action_steps`）：

| 模型目录 | 配置 | 命令 |
|---|---|---|
| `2026-10-26/07-25-24_xvla_pickup_put_ee` | [infer_ee_absolute.yaml](configs/infer_ee_absolute.yaml) | `python infer.py --config configs/infer_ee_absolute.yaml` |
| `2026-10-26/09-55-26_xvla_pickup_put_ee_delta` | [infer_ee_delta.yaml](configs/infer_ee_delta.yaml) | `python infer.py --config configs/infer_ee_delta.yaml` |
| `2026-10-27/07-18-20_xvla_pickup_put_ee_chunk_delta` | [infer_ee_chunk_delta.yaml](configs/infer_ee_chunk_delta.yaml) | `python infer.py --config configs/infer_ee_chunk_delta.yaml` |
| `xvla_pickup_put_ee_norm`（state+action 归一化） | [infer_ee_norm.yaml](configs/infer_ee_norm.yaml) | `python infer.py --config configs/infer_ee_norm.yaml` |

- **absolute**：模型输出就是绝对位姿，直接 IK。
- **delta**：checkpoint 自带 `AbsoluteActionsProcessorStep`，推理时自动
  `absolute = Δ + state`，无需额外配置。
- **chunk_delta**：同样自动反归一化 + 加回 state；`infer.py` 顶部已注册
  `xvla_chunk_delta_processor`，直接运行即可加载。
- **state + action 归一化（`xvla_train_ee_norm.py`）**：预处理把 state 和 action
  都 z-score；后处理用 checkpoint 缓存的**原始 state** 做 `absolute = Δ + state`。
  配置见 [configs/infer_ee_norm.yaml](configs/infer_ee_norm.yaml)，无需额外设置。
- ee6d 模型侧输出 20 维（单臂 10 + 补零 10），`infer.py` 会在后处理前裁回
  checkpoint 的真实动作维度（10），否则 delta / chunk_delta 的 `+state` 会因维度
  广播不一致报错。
- `infer.py` 采用 **chunk 级执行**：`predict_action_chunk` 得到整段轨迹后
  **一次性**做后处理（delta / chunk_delta 在此加回规划时刻的 state），再逐帧 IK。
  不能用逐帧 `select_action` + 后处理，否则每帧都会加回最新 state，误差随步数累积。
- `policy.n_action_steps: 10` 表示每 10 帧（0.33 s）重规划一次；
  delta / chunk_delta 的预测误差随 horizon 增长，想更稳可调到 5。

## 动作空间自动判定

启动后打印一行摘要：

```
末端运动学 : xyz_rot6d（10 维）, state=joint, 动作若为末端位姿则自动 IK 转关节
```

| 模型 `output_features.action` | 判定 | 处理 |
|---|---|---|
| names 含 `pos.x_m` / `rot6d.` / `quat.` 等 | 末端位姿 | IK 反解，再按 `<motor>.pos` 下发 |
| 维度 = 末端列宽（默认 10）且 ≠ 臂关节数（5） | 末端位姿 | 同上 |
| 6 维无 names（如 `xvla_pickup_put_20`） | 关节空间 | 原样下发 |

末端模式下 `safety.max_action_delta` / `action_clip_*` **不生效**（它们针对关节角），
关节安全由 IK 的 `use_limits` + `limit_margin_deg` 保证。

## 末端配置

[configs/infer_config.yaml](configs/infer_config.yaml) 的 `ee:` 段：

```yaml
ee:
  enabled: true
  urdf: ../so101_sim/so101_new_calib_with_handeye.urdf   # 相对 yaml 所在目录
  base_link: base
  end_effector_link: jaw
  pose_format: xyz_rot6d       # 必须与模型训练时一致
  quat_order: xyzw
  joint_unit: deg              # 与 follower.use_degrees 对应
  state: joint                 # observation.state 喂什么：joint=关节角 / ee=末端位姿
  joints:
    shoulder_pan.pos: "1"
    shoulder_lift.pos: "2"
    elbow_flex.pos: "3"
    wrist_flex.pos: "4"
    wrist_roll.pos: "5"
  gripper:
    dataset: gripper.pos
    mode: norm
    min: 0
    max: 100
  ik:                          # 参数含义见 ../record/config.yaml
    max_iters: 30
    tol_pos: 0.0005
    tol_rot: 0.005
    damping: 0.01
    max_dq_deg: 12.0
    use_limits: true
    limit_margin_deg: 1.0
    deadband_deg: 0.25         # 关节命令死区，抑制静止抖动
    max_step_deg: 8.0          # 单帧关节增量上限
```

末端动作由 `IKTracker` 逐帧转关节（位置优先 IK，以上一帧命令为种子），
静止抖动仍明显时调大 `deadband_deg`，动作发粘则调小。

### IK 后端：numpy / fibo_motion

`ee.ik_backend`（默认 `numpy`）可切到 `fibo`，用 [fibo_ik.py](fibo_ik.py) 里的
`FiboIKTracker`（fibo_motion 的 C++ 6D IK，失败自动回退 numpy）。
它会先在临时目录生成一份**放宽 ±5° 限位**的 URDF 副本再加载——训练数据里
`shoulder_lift` 实际到 -103.3°，而原 URDF 限位只有 ±100°，不放宽的话 6D IK 直接判无解。

验证集 episode 0（265 帧，`python bench/bench_ik.py`）实测：

| 后端 | 单帧耗时 | 位置误差 | 姿态误差 | mean\|Δ²q\| | 最大\|Δq\| |
|---|---|---|---|---|---|
| numpy | 1.87 ms | 2.43 mm | 2.23° | 0.243° | 8.0° |
| fibo 6D | **0.26 ms** | **0.07 mm** | **0.15°** | **0.172°** | 6.2° |

比对脚本：[bench/bench_ik.py](bench/bench_ik.py)。

`ee.state` 决定喂给模型的 `observation.state`：

| 取值 | 维度 | 说明 |
|---|---|---|
| `joint` | 6 | 关节角 + 夹爪（默认，兼容现有模型） |
| `ee` | 10 | 末端位姿 + 夹爪，**要求模型按末端 state 训练** |

> 当前 `models/xvla_pickup_put_20` 是 8 维 state / 6 维 action 的关节模型，
> 保持 `ee.state: joint` 即可正常推理。

## 与训练数据的对应关系

| 训练数据来源 | `observation.state` | `action` | 推理配置 |
|---|---|---|---|
| `record.py`（关节） | 6 | 6 | `ee.state: joint`，动作自动判为关节 |
| `record.py`（含 EE 列）自行取列训练 | 6 | 10 | `ee.state: joint`，动作自动走 IK |
| `joint_to_ee/convert_joint_to_ee.py` 产物 | 10 | 10 | `ee.state: ee`，动作自动走 IK |

## 运行日志

每次完整推理输出一条，每 30 步输出一次汇总：

```
[动作块] 第 0 步触发完整模型推理: 耗时 110.0 ms | 执行 10 步 (模型生成 30 步, 去噪 10 次) | 该 chunk 可按 30 fps 执行约 0.33 s
步数=30, 已运行=1.0s, 实际帧率=30.0 Hz, 完整推理次数=3, 平均推理耗时=110.0 ms, IK平均=0.13 ms, 最大位置残差=0.03 mm
```

- `实际帧率` 应接近 `inference.fps`（30）。低于目标时先查相机与模型推理耗时。
- `最大位置残差` 偏大说明目标位姿超出 5 自由度可达范围，属正常现象；
  持续偏大（> 数 mm）需检查 `pose_format`、`joints` 映射与 URDF 是否与训练一致。

## 配置速查

| 字段 | 含义 |
|---|---|
| `policy.path` | 模型目录（含 `config.json` 与权重） |
| `policy.device` / `dtype` | `cuda`/`cpu`、`bfloat16`/`float32` |
| `domain.domain_id` | X-VLA soft prompt 域；SO-101 可试 `18` |
| `task.instruction` | 语言指令，需与训练任务描述一致 |
| `inference.fps` | 控制频率，必须与训练数据 fps 一致（30） |
| `inference.warmup_s` | 首次推理预热时间 |
| `safety.max_action_delta` | 关节模式单步限幅 |
