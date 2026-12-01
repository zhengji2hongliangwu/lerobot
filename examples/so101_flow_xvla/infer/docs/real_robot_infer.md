# SO-101 真机推理：可行性与部署说明

本文针对 `models/xvla_pickup_put_20` 下 2026-10-26 / 2026-10-27 的三个 EE6D checkpoint，
说明它们能否直接用于 SO-101 真机闭环推理、需要满足哪些条件、以及怎么运行。

- 离线验证脚本见 [../xvla_ee_infer.py](../xvla_ee_infer.py)（只回放数据集，不接硬件）
- 真机推理脚本见 [../infer.py](../infer.py)，配置见 `../configs/` 下的 `infer_ee_*.yaml`

---

## 1. 结论速览

| 模型 | 动作模式 | 真机可行性 | 本地验证集实测（episode 0，100 帧） | 建议 |
|---|---|---|---|---|
| `2026-10-26/07-25-24_xvla_pickup_put_ee` | absolute | **可行，精度最差** | 位置误差 median 21.9 mm / mean 22.6 mm，旋转 15.1° | 仅作基线或调试，不建议作为主力 |
| `2026-10-26/09-55-26_xvla_pickup_put_ee_delta` | delta | **可行，精度最好** | 位置误差 median 11.6 mm / mean 17.4 mm，旋转 9.4° | **推荐主用** |
| `2026-10-27/07-18-20_xvla_pickup_put_ee_chunk_delta` | chunk_delta | **可行，精度居中** | 位置误差 median 16.4 mm / mean 18.3 mm，旋转 14.0° | 备选，执行步数必须 ≤10 |

说明：

- 以上为**单 episode、前 100 帧**的离线对比，只用来说明量级，不等于完整评测。
- 三个模型都不存在“跑不起来”的硬阻塞；真正的门槛是**相机与机械臂标定必须与训练数据一致**（见 §3）。
- absolute 模型的误差不随执行步数累积（每一维都独立），但绝对值就偏大；
  delta / chunk_delta 的误差随“预测未来第 k 步”增长（见 §4 的 per-k 数据），
  所以必须控制一次推理执行多少步。

---

## 2. 为什么判断可行（已逐项核对）

### 2.1 动作空间与数据集 1:1 对齐

训练数据的 action / state 都是 10 维：

```
[arm.pos.x_m, arm.pos.y_m, arm.pos.z_m,
 arm.rot6d.R00, R10, R20, R01, R11, R21,
 arm.gripper_norm]
```

`infer.py` 的 `ee` 段用同一个 URDF（`SO101_sim/so101_new_calib_with_handeye.urdf`，
`base -> jaw`）做 FK / IK 与夹爪归一化，`pose_format: xyz_rot6d`、`joint_unit: deg`、
`gripper: 0~100 -> 0~1`，与数据生成端完全一致。

**实测验证**：取验证集任意帧的实测关节角 `observation.state.joint` 走一遍 `infer.py` 的
FK，得到的 10 维位姿与数据集里的 `observation.state` **逐元素差为 0**（1e-5 量级）。
说明真机的 `observation.state` 可以通过“读关节角 -> FK”无损复现训练时的输入。

### 2.2 图像槽位与模型 rename_map 对齐

checkpoint 的预处理器把：

```
observation.images.top   -> observation.images.image   (第 1 路)
observation.images.wrist -> observation.images.image2  (第 2 路)
```

`infer.py` 的相机名就是 `top` / `wrist`，与 `inference_logic.md` 的记录一致。
`image3` 在训练数据里也不存在（由模型零填充），真机同样缺省，行为一致。

### 2.3 语言指令与训练一致

数据集 `meta/tasks.parquet` 只有一条任务：`pick up object`，
三份 yaml 的 `task.instruction` 均为该文本。

### 2.4 域 ID 一致

三个 checkpoint 的 `policy_preprocessor.json` 里 `xvla_add_domain_id.domain_id = 0`，
yaml 也配置为 `domain_id: 0`（覆盖成别的值会让 soft prompt 错位）。

### 2.5 时序与算力

- 训练 / 数据 fps = 30，yaml `inference.fps: 30`。
- 本机（RTX + torch 2.11 cu128）一次完整动作块推理约 **110 ms**。
- `n_action_steps: 10` 时，每 0.33 s 重规划一次，110 ms 推理完全放得下 30 Hz 控制循环。

### 2.6 模型侧 20 维 → 真实 10 维

ee6d 动作空间在模型内部固定 20 维（单臂 10 + 补零 10）。
`infer.py` 在进后处理前裁回 checkpoint 的 `output_features.action` 维度（10），
否则 delta / chunk_delta 的 `+state` 会因 20 维动作与 10 维 state 广播不一致而报错。

---

## 3. 上线前必须确认的硬件一致性（不满足则不可行）

下面几条无法用代码验证，但直接决定真机效果：

1. **相机安装位置与训练一致**：训练数据是“外置俯视 top + 腕部 wrist”两路，
   视角、朝向、高度与训练采集时一致。换了机位等于分布外输入，模型会明显退化。
2. **相机参数一致**：640x480、30 fps、MJPG（见 `record/pickup.yaml` 与 yaml `cameras`）。
3. **串口 / 相机编号**：`follower.port`（默认 COM10）、`cameras.wrist.index_or_path`（0）、
   `cameras.top.index_or_path`（2），按本机实际改。
4. **机械臂零位与标定一致**：`observation.state` 由关节角 FK 得到，零位偏了会整体平移/旋转；
   若重新标定过 follower，需要重新评估。
5. **工作空间/桌面高度与训练接近**：EE 模型输出的是 base 坐标系下的绝对位姿，
   物体与桌面的相对布局偏离训练分布时成功率会下降。
6. **5 自由度限制**：SO-101 只有 5 个臂关节，末端 6 维位姿不可全达。
   IK 采用“位置优先 + 零空间修姿态”，日志里的“最大位置残差”通常是姿态不可达造成的，
   不是故障；但持续 > 数 mm 需要检查 URDF / joints 映射。

---

## 4. 三个模型分别怎么用

### 4.1 absolute（`infer_ee_absolute.yaml`）

- 模型直接输出绝对末端位姿，后处理只做反归一化（本 checkpoint 为 IDENTITY）。
- 真机执行：每 10 帧重新输出一段 30 步的绝对轨迹，逐帧 IK。
- 实测：误差不随 horizon 增长（per-k 均值 20.8 → 24.4 mm），但整体偏大约 2 cm。
- 结论：**能跑，但精度不足以稳定抓取小物体**；适合先跑通链路、检查相机与坐标系。

### 4.2 delta（`infer_ee_delta.yaml`，推荐）

- checkpoint 自带 `AbsoluteActionsProcessorStep`，推理时 `absolute = Δ + state`。
- 关键：Δ 是**相对“规划时刻”状态**的偏差，整段 chunk 必须一次性加回同一个 state。
- 实测 per-k 位置误差（k = 0..9）：

  ```
  8.6, 10.9, 12.7, 14.7, 16.2, 17.5, 19.9, 21.7, 24.6, 27.2  (mm)
  ```

- 结论：**三者中精度最好**，建议主用；`n_action_steps` 用 5~10，
  越小闭环修正越频繁、平均误差越低（每 10 帧推理一次，耗时 0.33 s 内）。

### 4.3 chunk_delta（`infer_ee_chunk_delta.yaml`）

- 数据集侧预计算了 30 步 Δ 并做前 9 维 z-score；checkpoint 后处理链为
  `chunk_delta_unnorm -> absolute_actions_processor`。
- `infer.py` 顶部已注册 `xvla_chunk_delta_processor`，否则加载会找不到 registry。
- 实测 per-k 位置误差：

  ```
  11.9, 13.5, 14.6, 16.0, 17.6, 18.7, 20.4, 21.9, 23.5, 25.2  (mm)
  ```

- 结论：**可行，但长 horizon 漂移明显**；`n_action_steps` 不要超过 10，
  建议 5；快速运动段（例如 9 步移动 90 mm）末步误差可达 50 mm 量级。

---

## 5. 本次为真机做的代码修复（重要）

`infer.py` 原来的写法是每帧 `policy.select_action()` 后立刻 `postprocessor(action)`。
对 absolute 模型没问题，但对 delta / chunk_delta **语义是错的**：

- 模型输出的第 k 步 Δ 是相对**规划时刻** s₀ 的偏差；
- 逐帧后处理会把它加回**当前帧**的 state s_k，误差随执行步数累积。
  在快速运动段（9 步移动 90 mm）实测：逐帧模式与正确的 chunk 模式相比，
  第 5 步差 49.7 mm、第 9 步差 90.8 mm。

现在改为 **chunk 级执行**：

```python
actions = policy.predict_action_chunk(observation)   # (B, 30, 20)
actions = actions[..., :real_dim]                     # -> 10 维
actions = postprocessor(actions)                      # 整段一起 + s0
chunk = actions[0][:policy.config.n_action_steps]     # 逐帧执行
```

配套改动：

- ee6d 动作 20 → 10 维裁剪放在后处理之前；
- `resolve_policy_dir`：`best` / `last` / `pretrained_model` 三种路径都能加载；
- `xvla_chunk_delta_processor` 注册；
- 支持 yaml 里的 `policy.n_action_steps` 覆盖（重规划间隔）；
- 预热改成 `predict_action_chunk`，预热后与每个回合前 `policy.reset()`；
- 离线脚本 `xvla_ee_infer.py` 同步改为 chunk 级，GT 对比才有意义。

---

## 6. 真机运行步骤

### 6.1 环境

```powershell
conda activate lerobot
cd infer
```

### 6.2 改配置

三份 yaml 里按本机实际修改：

```yaml
follower:
  port: COM10                  # 从动臂串口
cameras:
  wrist:
    index_or_path: 0           # 腕部相机编号
  top:
    index_or_path: 2           # 外部俯视相机编号
inference:
  duration_s: 600              # 首次调试建议改小，如 30
```

### 6.3 先用离线脚本核对（不接硬件）

```powershell
python infer_ee_delta.py --policy-path ..\models\xvla_pickup_put_20\2026-10-26\09-55-26_xvla_pickup_put_ee_delta\best --max-frames 100 --device cuda --n-action-steps 10
```

能正常输出位置/旋转误差，说明权重、数据集、IK 配置都对。

### 6.4 真机运行

```powershell
python infer.py --config configs/infer_ee_delta.yaml
python infer.py --config configs/infer_ee_chunk_delta.yaml
python infer.py --config configs/infer_ee_absolute.yaml
```

运行中：

- `→`：提前结束当前回合
- `ESC`：停止全部推理
- `Ctrl+C`：中断（`finally` 会先断开机械臂释放力矩）

### 6.5 看日志

```
[动作块] 第 0 步触发完整模型推理: 耗时 110.0 ms | 执行 10 步 (模型生成 30 步, 去噪 10 次) | 该 chunk 可按 30 fps 执行约 0.33 s
步数=30, 已运行=1.0s, 实际帧率=30.0 Hz, 完整推理次数=3, 平均推理耗时=110.0 ms, IK平均=0.13 ms, 最大位置残差=0.03 mm
```

- 实际帧率应接近 30；持续低于 27 先查相机与推理耗时。
- 最大位置残差偶发偏大是 5 自由度姿态不可达；持续 > 5 mm 查 URDF / joints。

---

## 7. 安全与风险控制

1. **首次上机把 `inference.duration_s` 改小（如 30 s）**，手边留急停/断电。
2. IK 已有：关节限位（`use_limits` + `limit_margin_deg`）、单帧增量上限
   （`max_step_deg: 8`，30 Hz 下约 240°/s）、死区（`deadband_deg: 0.25`）。
3. `safety.max_action_delta` / `action_clip_*` 只作用于**关节动作**；
   末端模式下不生效，关节安全由 IK 限位负责。
4. 夹爪输出是 `[0,1]` 的 gripper_norm，IK 侧按 `0~100` 还原后下发；
   首次运行确认开合方向与训练一致（夹爪列不能反向）。
5. 若动作明显“慢半拍”，先确认 `inference.fps` 仍是 30（改小会让动作整体变慢）。
6. 若出现抖动：调大 `ik.deadband_deg`；若动作发粘：调小。

---

## 8. 为什么真机跑起来慢（性能定位）

“慢”要先分清是**启动慢**、**掉帧**，还是**机械臂运动被限速**。三者的原因完全不同。

### 8.1 实测耗时拆分（本机 RTX 5080 Laptop，30 步 chunk）

| 阶段 | 耗时 |
|---|---|
| `import infer`（torch/lerobot/transformers） | 21.5 s（每次启动都要） |
| 加载 checkpoint（1.76 GB） | 12.3 s |
| 相机预热 / rerun 启动 | 数秒（一次性） |
| 每帧 `robot.get_observation()` + 组观测 | < 1 ms |
| 每帧 IK | 0.14 ms |
| preprocessor（仅重规划帧） | 2 ms |
| postprocessor（整段 chunk） | < 1 ms |
| **`predict_action_chunk`（去噪 10 步）** | **114 ms** |
| 去噪 5 步 / 3 步 | 70 ms / 52 ms |

所以：**启动约 35 s 是正常的**（导入 21.5 s + 加载 12 s），运行期唯一的大头是模型推理。

### 8.2 掉帧：推理是同步的

每 `n_action_steps` 帧要停下来推理一次，这一帧会阻塞 114 ms。可持续帧率约为：

```
fps ≈ n / (n/30 + 0.114)
```

| n_action_steps | 去噪 10 步 | 去噪 5 步 |
|---|---|---|
| 10（当前配置） | ≈ 22 Hz | ≈ 25 Hz |
| 20 | ≈ 25 Hz | ≈ 28 Hz |
| 30 | ≈ 27 Hz | ≈ 29 Hz |

也就是说当前配置下**不可能稳在 30 Hz**，每 0.33 s 有一次 ~114 ms 的卡顿，
机械臂会把一段 chunk 按低于 30 Hz 的节奏执行，整体动作变慢。

### 8.3 运动慢：执行侧限速是主因

`action_filter` 默认 `max_lin_step_m: 0.004`，即每帧最多移动 4 mm：

- 30 Hz 下上限 0.12 m/s，实际 ~22 Hz 时只有 ~0.09 m/s；
- 训练数据实测单帧位移：median 2.76 mm、p90 9.12 mm、峰值 12.34 mm，
  **41% 的帧超过 4 mm**。

所以快速段会被压到约 1/3 速度；再加上 `ema_alpha: 0.4` 的低通滞后、
3 块重叠融合（越老权重越低）带来的惯性，观感就是“慢慢悠悠”。

### 8.4 怎么确认是哪一种

看运行日志：

- `实际帧率 ≈ 22~25 Hz` → 是推理节拍（§8.2），属预期；
- `实际帧率 ≈ 30 Hz` 但动作仍慢 → 是限速（§8.3）；
- `平均推理耗时` 远大于 114 ms（如 300~800 ms）→ GPU 被占用 / 功耗模式 / 驱动问题，
  用 `nvidia-smi` 看占用，或临时 `dtype: float32` 对比。

### 8.5 调参建议（按见效顺序）

```powershell
# 1) 先确认限速影响：关闭融合与限速，看动作是否立刻变快（抖动会回来）
python infer.py --config configs/infer_ee_chunk_delta.yaml --no-filter

# 2) 折中：放宽末端单帧位移、减弱低通
python infer.py --config configs/infer_ee_chunk_delta.yaml --max-ee-step-mm 10 --ema-alpha 0.2
#    等价于 yaml: action_filter.max_lin_step_m: 0.010 / ema_alpha: 0.2

# 3) 减少推理节拍（代价是长 horizon 精度）：n_action_steps 改 20
# 4) 降低去噪步数（需重新验证精度）：num_denoising_steps: 5，114ms -> 70ms
# 5) 排除可视化开销：--no-display（rerun 每帧推 2 路 640x480 原图）
```

另外当前三份 yaml 的 `policy.path` 指向 `last`（训练中间快照）。若没特别原因，
`best` 的精度通常更好——这影响成功率，不影响速度。

## 9. 常见问题

| 现象 | 排查方向 |
|---|---|
| 加载报 registry 找不到 `chunk_delta_norm` | `infer.py` 顶部是否成功 `import xvla_chunk_delta_processor`（在 infer 目录运行即可） |
| 报 `The size of tensor a (10) must match ... (20)` | 动作未裁剪就进了后处理；确认使用 infer 目录最新 `infer.py` |
| 机械臂不动 / 动作极小 | 检查 `ee.enabled`、`ee.state: ee`、IK 是否启用（启动摘要会打印末端运动学） |
| 动作方向整体相反 | 检查 `ee.joints` 的 URDF 关节名映射与 `joint_unit` |
| 抓取位置整体偏 2 cm 左右 | absolute 模型的正常水平；换 delta 模型 |
| 相机画面与训练差异大 | 相机机位/分辨率/翻转设置必须与训练一致 |
| CUDA 显存不足 | 关掉其他进程，或 `--device cpu`（会慢很多） |
