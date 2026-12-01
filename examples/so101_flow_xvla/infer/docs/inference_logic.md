# SO-101 X-VLA 推理与实机运行逻辑说明

本文说明 `infer/infer.py` 当前的实际运行逻辑：它如何加载 X-VLA 模型、如何把真实 SO-101 机械臂的观测喂给模型、动作是怎么算出来又怎么下发到机械臂的，以及“一次模型推理”到底发生在什么时候、耗时如何统计。

> **更新（EE6D 模型）**：现在 `infer.py` 使用 chunk 级执行——每 `n_action_steps` 帧调用一次
> `predict_action_chunk`，对整段 chunk 一次性做后处理，再逐帧取绝对位姿做 IK。
> 因此下文第 5 节的“动作队列机制”已不再适用；真机部署细节见
> [real_robot_infer.md](real_robot_infer.md)。

---

## 1. 总体流程

```
load_config(configs/infer_config.yaml)
        │
        ├─ load_policy_and_processors()   加载 X-VLA 权重 + 前/后处理器
        ├─ build_follower_config()        构造 SO-101 Follower + 相机配置
        ├─ make_robot_from_config()       创建 robot 对象（尚未连接）
        ├─ init_visualization()           初始化可视化（见 §9，实际默认不生效）
        ├─ robot.connect()                连接串口 + 打开相机
        ├─ init_keyboard_listener()       监听键盘（右方向键/ESC）
        ├─ 预热：跑一次 dummy select_action
        └─ for ep in range(num_episodes):
               run_inference_loop(...)    单个回合的实时控制循环
               time.sleep(reset_time_s)   回合间复位
        finally:
               断开机械臂 → 停键盘 → 关可视化
```

程序不使用 lerobot 的命令行工具，而是直接调用 Python API。

---

## 2. 模型加载（`load_policy_and_processors`）

1. **读配置**：`PreTrainedConfig.from_pretrained(policy_path)` 读取 checkpoint 里的 `config.json`，其中包含模型结构、`chunk_size`、`n_action_steps`、`num_denoising_steps`、图像特征键等。
2. **覆盖运行参数**：把 `device`（cuda/cpu）、`dtype`（bfloat16/float32）、`use_amp` 写进 config。
3. **加载权重**：`XVLAPolicy.from_pretrained(policy_path, config=policy_cfg)`，把模型搬到目标设备并设 `eval()`。
4. **构造处理器管线**：`make_pre_post_processors(...)`
   - `preprocessor`：把原始观测（state、图像、task 文本）转成模型输入（含 resize、tokenizer 等）。
   - `postprocessor`：把模型输出的动作做反归一化等后处理。
   - 这里用 `preprocessor_overrides` 把 tokenizer 指向本地 `tokenizer/` 目录，避免 JSON 里 `tokenizer_name="tokenizer"` 被当成 HuggingFace repo 去下载导致 401。
5. **注入 `domain_id`**：`_patch_domain_id` 遍历 preprocessor 的步骤，把 `XVLAAddDomainIdProcessorStep.domain_id` 改成配置值。`domain_id` 决定使用哪一组 soft prompt（不同机器人/数据集域）。

> 本例配置：`device=cuda`，`dtype=bfloat16`，`domain_id=0`。

---

## 3. 机器人构造（`build_follower_config`）

- 类型 `so101_follower`，串口 `COM10`，`use_degrees=true`（关节角单位是**度**）。
- 相机：`wrist`（index 0）、`top`（index 2），`640x480@30fps`，`MJPG`。
- `disable_torque_on_disconnect=true`：断开时释放力矩。
- 反馈参数 `position_p/i/d = 16/0/32`，`max_relative_target=null`（不限制单步相对目标）。

`make_robot_from_config()` 只创建对象，真正的串口/相机连接在 `robot.connect()`。

---

## 4. 观测构造（`build_observation`）

每一步控制都要现从机器人抓一份观测，转成模型需要的键：

| 输出键 | 来源 | 说明 |
|---|---|---|
| `observation.state` | `[obs[f"{m}.pos"] for m in robot.bus.motors]` | 按**电机注册顺序**拼成 6 维向量（SO-101：shoulder_pan / shoulder_lift / elbow_flex / wrist_flex / wrist_roll / gripper） |
| `observation.images.wrist` | 相机 `wrist` | numpy `(H,W,C)` → torch，再 `HWC→CHW` |
| `observation.images.top` | 相机 `top` | 同上 |
| `task` | 配置里的 `instruction` | 语言指令，VLM 靠它理解任务（例如 `"pickup object"`） |

要点：
- `robot.get_observation()` 返回的是扁平字典（`"xxx.pos"` + 相机名），**没有现成的 `state` 键**，所以需要自己按电机顺序拼向量。
- 图像通道顺序必须是 `C,H,W`，而 OpenCV 相机给的是 `H,W,C`，所以有一步 `permute(2,0,1)`。
- `state`/图像/`task` 随后统一交给 `preprocessor`，由它负责 resize、tokenize 等。

---

## 5. 推理核心：动作队列（chunk）机制

这是理解“一次推理能跑多久”的关键。X-VLA 是 **action-chunk** 策略，不是每帧都跑模型。

模型内部维护一个动作队列（`modeling_xvla.py` 的 `XVLAPolicy`）：

```python
def reset(self):
    self._queues = { ACTION: deque(maxlen=self.config.n_action_steps) }

def select_action(self, batch):
    self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
    if len(self._queues[ACTION]) == 0:          # 队列空 → 真正跑一次完整模型
        actions = self._get_action_chunk(batch)  # 生成一整个 action chunk
        self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])
    return self._queues[ACTION].popleft()        # 每次只吐一个动作
```

由此可得三条结论：

1. **只有队列为空时才“真正推理”**：这一刻会跑一遍 Florence-2 VLM 编码 + transformer 去噪（`num_denoising_steps` 步），一次性算出整段 chunk。
2. **其余步只是“弹队列”**：从已算好的动作里按顺序取一个，几乎不耗时。
3. **队列长度 = `n_action_steps`**：一整个 chunk 被取出 `n_action_steps` 个动作，全部用完后队列再次为空，触发下一次完整推理。

三个相关参数（来自 checkpoint 的 config，默认值如下）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `chunk_size` | 32 | 模型一次生成的完整动作序列长度（训练时就固定） |
| `n_action_steps` | 32 | 实际放进队列、被真实执行的动作数（`<= chunk_size`） |
| `num_denoising_steps` | 10 | 去噪迭代次数，越多越慢、越精细 |

**动作块可执行时长** = `n_action_steps / fps`，这里的 `fps` 必须是**训练数据集 fps**，否则动作快慢会不对。

> **训练 fps = 30**（数据 `pickup_demo` 的 `meta/info.json` 中 `"fps": 30`），`n_action_steps=32` → 一段 chunk 对应 `32/30 ≈ 1.07 s` 的真实动作。
> 因此实机控制循环也应跑在 **30 fps**（`inference.fps: 30`）。若设成 15，则每个动作被拉长约一倍，机械臂会以约半速执行、闭环重规划也随之变慢。

---

## 6. 单回合控制循环（`run_inference_loop`）

按 `duration_s` 持续运行的实时循环，每帧做：

1. **检查退出信号**：`events["exit_early"]`（右方向键，结束当前回合）/ `events["stop_recording"]`（ESC，结束全部）。
2. **获取观测**：`build_observation()`（§4）。
3. **预处理**：`preprocessor(obs)` → 模型输入。
4. **推理动作**：`policy.select_action(observation)`（§5）。代码在调用前后用 `action_queue_len(policy)` 判断本次是否为“队列为空的重填帧”：
   - 是 → 记录本次耗时，输出一条 `[动作块] ...` 日志（§8）。
5. **后处理**：`postprocessor(action)`，反归一化等。
6. **转 numpy**：`action` 形如 `(B, action_dim)` → `reshape(-1)` 成 1 维；若配置了 safety 则调用 `apply_safety()`。
7. **下发机械臂**：按电机顺序把向量还原成 `{"shoulder_pan.pos": v, ...}`，调用 `robot.send_action()`（只识别 `"<motor>.pos"` 键）。
8. **可视化**（若开启）：把观测转成 numpy（`CHW→HWC`）后交给 rerun/foxglove。
9. **帧率控制**：`precise_sleep(max(1/fps - 本帧耗时, 0))`，把循环稳定在目标 `fps`。
10. **周期性统计**：每 30 步输出一次实际帧率与平均推理耗时（§8）。

---

## 7. 帧率控制与“周期性耗时尖峰”

`select_action` 的耗时分布是**周期性尖峰**的：

- 大多数帧：仅 `popleft()`，几毫秒级；
- 每 `n_action_steps` 帧：一次完整模型推理，耗时显著更高。

因此**不能用单帧耗时判断“是否跟不上帧率”**（会在每 `n_action_steps/fps` 秒、即 30 fps 下约 1 秒误报一次低帧率）。代码只在整段窗口（每 30 步）上用平均帧率报警：

```
若 平均实际帧率 < fps * 0.9 → WARNING（可能：模型慢 / 相机帧率不足 / CPU 负载高）
```

---

## 8. 新增的耗时日志

新增了两个辅助函数：

- `action_queue_len(policy)`：读取内部队列剩余长度。`0` = 本帧会触发完整推理；`>0` = 只是弹缓存；`-1` = 读不到（不影响运行）。
- `log_action_chunk(policy, infer_dt, fps, step)`：在每次完整推理时输出一行，含**推理耗时**、**chunk 长度**、**可执行时长**。

每次“完整推理”时会打印（INFO）：

```
[动作块] 第 32 步触发完整模型推理: 耗时 <实测> ms | action chunk 长度 32 步 (模型生成 32 步, 去噪 10 次) | 该 chunk 可按 30 fps 执行约 1.07 s
```

每 30 步会打印一次汇总（INFO）：

```
步数=30, 已运行=1.0s, 实际帧率=30.0 Hz, 完整推理次数=1, 平均推理耗时=<实测> ms
```

说明与注意点：
- 计时的口径是**单次 `select_action` 调用**，即“队列重填帧”的耗时；它包含了图像堆叠/resize、VLM 编码、`num_denoising_steps` 次去噪和前向计算，**不含** `preprocessor` 之外的额外等待，也**不含** `postprocessor`。
- **能否流畅实机运行的判据**：`平均推理耗时 < chunk 可执行时长`（30 fps 下即需 < 1.07 s，具体数值以实机日志为准）。若推理耗时 > chunk 时长，循环就会持续掉帧、机械臂出现停顿。

---

## 9. 需要留意的几点现状

- **可视化实际默认关闭**：`--no-display` 的 `default=True`，导致 `display_data = not args.no_display and ...` 恒为 `False`，所以 `init_visualization()` 基本不会执行。若要开可视化，需要改为 `action="store_true"`（默认 False）或改名 `--display`。
- **`apply_safety` 目前不完整**：`action_clip_min/max` 逻辑写法特殊，`max_action_delta`（单步最大变化量）尚未实现（需要保存上一步动作）。
- **动作队列跨回合不重置**：回合间没有调用 `policy.reset()`，队列里上一回合剩余的动作会被延续使用；回合足够长（`duration_s * fps` 远大于 `n_action_steps`）时影响很小。
- **预热会占用一次队列**：预热跑的一次 `select_action` 会填满队列再弹出一个，所以第一回合开头的一段帧是沿用预热的缓存动作。
- **训练/推理 fps 必须一致**：训练数据集 `pickup_demo` 的 fps 为 **30**，但 `infer_config.yaml` 当前 `inference.fps: 15`。不一致会让机械臂以约半速执行、闭环重规划变慢，建议改为 `30`（相机本身也已是 30 fps）。
- **关于 `config.json` 里的 `observation.state: [8]` 与 3 路图像（不是问题）**：这是 XVLA base 的**固定输入模板**，并非训练数据的真实维度——对照 `lerobot/pusht` 的训练配置（真实 state 仅 2 维、仅 1 路相机）也同样是 `[8]` + `image/image2/image3`。运行时 `_prepare_state` 会把 state 补到 `max_state_dim=20`，`_prepare_images` 只堆叠 batch 中实际存在的图像键、缺失视图补零（`num_image_views=3`）。所以 `infer.py` 提供 2 路相机 + 6 维 state 是**正常且受支持的**；唯一要对齐的是图像**槽位顺序**——checkpoint 的 `rename_map`（`top→image`、`wrist→image2`）已保证与训练一致。

---

## 10. 关键参数速查（来自 `infer_config.yaml`）

| 项 | 值 | 作用 |
|---|---|---|
| `policy.path` | `models/xvla_demo_test_my/1010/last/pretrained_model` | 本地微调权重 |
| `policy.device` / `dtype` | `cuda` / `bfloat16` | 推理设备与精度 |
| `domain.domain_id` | `0` | 使用哪组 soft prompt |
| `task.instruction` | `"pickup object"` | 语言指令 |
| `follower.port` | `COM10` | 从动臂串口 |
| `cameras.wrist / top` | index `0` / `2`，`640x480@30` | 腕视 / 顶视 |
| `inference.fps` | `15`（**建议改为 `30`，与训练 fps 一致**） | 控制频率；chunk 时长 = `n_action_steps/fps` |
| `inference.duration_s` | `60` | 单回合时长 |
| `inference.num_episodes` | `3` | 回合数 |
| `inference.reset_time_s` | `10` | 回合间复位等待 |

> `chunk_size` / `n_action_steps` / `num_denoising_steps` **不在此 YAML 里**，它们来自 checkpoint 的 `config.json`（默认 32 / 32 / 10）。

---

## 11. 退出与清理

`finally` 中按顺序：屏蔽后续 Ctrl+C → **先 `robot.disconnect()`**（释放力矩，防止堵转发热）→ 停键盘监听 → 关可视化 → 非阻塞语音提示。先断机械臂是最重要的一步。
