# X-VLA 训练 / 推理脚本索引

本目录是 X-VLA 在 LeRobot 上的本地训练、评估、离线推理入口集合。
入口脚本全部通过 **monkey-patch** 扩展 `lerobot_train`，不改动 lerobot 业务代码
（唯一例外见文末「源码改动」）。

---

## 1. 文件总览

### 1.1 先看这里：我要做什么 → 用哪个

| 目标 | 命令 | 入口 / 配置 |
|---|---|---|
| 关节 6 维最小跑通 | `bash run_xvla_train.sh` | `xvla_train.py` + `xvla_demo_config.yaml` |
| 关节 6 维 + 独立验证集评估 | `bash run_xvla_train_evalsplit.sh` | `xvla_train_eval_split.py` + `xvla_demo_config_evalsplit.yaml` |
| 关节 6 维 + 保存 best | `bash run_xvla_train_best.sh` | `xvla_train_best.py` + `xvla_demo_config_1117.yaml`（当前默认） |
| tape_to_shelf（50 条）单卡 + best | `bash run_xvla_train_best.sh --config_path ./xvla_tape_to_shelf_config_best.yaml` | 同上 |
| tape_to_shelf（50 条）双卡 + best | `bash run_xvla_tape_to_shelf_ddp.sh` | 同上 + `torchrun` 双卡 |
| tape_to_shelf_2（112 条）双卡 + best | `bash run_xvla_tape_to_shelf_ddp_best_2.sh` | `xvla_tape_to_shelf_config_best _2.yaml` |
| EE 绝对动作 | `bash run_xvla_train_ee.sh` | `xvla_train_best.py` + `xvla_ee_config.yaml` |
| EE 在线 delta | `bash run_xvla_train_ee_delta.sh` | `xvla_train_ee_delta.py` + `xvla_ee_delta_config.yaml` |
| EE 预计算 chunk-delta | `bash run_xvla_train_ee_chunk_delta.sh` | `xvla_train_ee_chunk_delta.py` + `xvla_ee_chunk_delta_config.yaml` |
| EE chunk-delta + state 归一化 | `bash run_xvla_train_ee_norm.sh` | `xvla_train_ee_norm.py` + `xvla_ee_norm_config.yaml` |
| EE chunk-delta + pi05 对齐 | `bash run_xvla_train_ee_pi05.sh` | `xvla_train_ee_pi05.py` + `xvla_ee_pi05_config.yaml` |
| 生成 chunk-delta 数据集 | `python xvla_make_chunk_delta_dataset.py --src <绝对数据集> --dst <输出> --chunk-size 30` | 见 2.3 |
| 只看 delta 统计（不训练） | `python xvla_make_delta_dataset.py --src <绝对数据集> --stats-only` | 见 2.2 |
| 验证 checkpoint 误差 | `python xvla_ee_infer.py --policy-path <checkpoints/best/pretrained_model>` | 见 2.4 |

### 1.2 训练入口（Python）：层层复用，不是并列关系

```
xvla_train.py                          基础：yaml 顶层 domain_id 透传
└─ xvla_train_eval_split.py            + 顶层 eval_dataset、放宽 eval_split 校验
   └─ xvla_train_best.py               + eval_loss 最优时保存 checkpoints/best
      ├─ xvla_train_ee_delta.py        + 在线 delta（加载时算，推理加回 state）
      └─ xvla_train_ee_chunk_delta.py  + 预计算 chunk-delta + 前 9 维归一化
         ├─ xvla_train_ee_norm.py      + state 也归一化（pi0 式）
         └─ xvla_train_ee_pi05.py      + OpenPI 口径（std+1e-6、XYZ=ROT=1）
```

| 文件 | 额外能力 | 只能用哪种数据 / 配置 |
|---|---|---|
| `xvla_train.py` | 基础入口，仅透传 `domain_id` | 任意 |
| `xvla_train_eval_split.py` | 支持顶层 `eval_dataset`（独立验证集） | 任意 |
| `xvla_train_best.py` | 上一项全部 + **best 落盘** | 任意；多卡 DDP 可用，FSDP 分片会跳过 best |
| `xvla_train_ee_delta.py` | 校验绝对数据集、加载时算 chunk delta、推理加回 state | 绝对动作数据集（10 维） |
| `xvla_train_ee_chunk_delta.py` | 读预计算 chunk-delta（300 维 action）、前 9 维归一化 | `*_chunk30_delta` 数据集 |
| `xvla_train_ee_norm.py` | state 也做 z-score（pi0 式） | `*_chunk30_delta` 数据集 |
| `xvla_train_ee_pi05.py` | 与 OpenPI 对齐：state 归一化、`(x-mean)/(std+1e-6)`、XYZ/ROT 权重 1.0 | `*_chunk30_delta` 数据集 |

### 1.3 启动脚本（Shell）

| 脚本 | 调用的入口 | 默认配置 | 说明 |
|---|---|---|---|
| `run_xvla_train.sh` | `xvla_train.py` | `xvla_demo_config.yaml` | 单卡 |
| `run_xvla_train_evalsplit.sh` | `xvla_train_eval_split.py` | `xvla_demo_config_evalsplit.yaml` | 单卡 |
| `run_xvla_train_best.sh` | `xvla_train_best.py` | `xvla_demo_config_1117.yaml` | 单卡；可用 `--config_path` 换任意 yaml |
| `run_xvla_tape_to_shelf_ddp.sh` | `xvla_train_best.py` | `xvla_tape_to_shelf_config_best.yaml` | **双卡 torchrun**，DDP |
| `run_xvla_tape_to_shelf_ddp_best_2.sh` | `xvla_train_best.py` | `xvla_tape_to_shelf_config_best _2.yaml` | **双卡 torchrun**，DDP |
| `run_xvla_train_ee.sh` | `xvla_train_best.py` | `xvla_ee_config.yaml` | EE 绝对动作也复用 best 入口 |
| `run_xvla_train_ee_delta.sh` | `xvla_train_ee_delta.py` | `xvla_ee_delta_config.yaml` | 在线 delta |
| `run_xvla_train_ee_chunk_delta.sh` | `xvla_train_ee_chunk_delta.py` | `xvla_ee_chunk_delta_config.yaml` | 预计算 chunk-delta |
| `run_xvla_train_ee_norm.sh` | `xvla_train_ee_norm.py` | `xvla_ee_norm_config.yaml` | state+action 归一化 |
| `run_xvla_train_ee_pi05.sh` | `xvla_train_ee_pi05.py` | `xvla_ee_pi05_config.yaml` | pi05 对齐 |
| `lerobot_xvla_train.sh` | 直接调 `lerobot-train` | `xvla_test_config.yaml` | 早期原生入口示例 |

所有 shell 都支持 `CONFIG_PATH=./xxx.yaml bash <脚本>` 换配置，`--key=value` 覆盖任意 CLI 参数；
两个 DDP 脚本还支持 `NPROC_PER_NODE`（默认 2）和 `CUDA_VISIBLE_DEVICES`（默认 `1,2`），需先 `conda activate lerobot`。

### 1.4 配置文件（YAML）

**关节 6 维（SO-101 原始动作空间）**

| 文件 | 数据集 | 配套入口 |
|---|---|---|
| `xvla_demo_config.yaml` | `pickup_demo` | `run_xvla_train.sh` |
| `xvla_demo_config_evalsplit.yaml` | `pickup_put_trimmed` + `pickup_put_eval_trimmed` | `run_xvla_train_evalsplit.sh` |
| `xvla_demo_config_best.yaml` | 同 evalsplit（字段一致，只是配 best 入口） | `run_xvla_train_best.sh --config_path ...` |
| `xvla_demo_config_1117.yaml` | `pickup_put_1117_trimmed` + eval `pickup_put_eval_trimmed` | `run_xvla_train_best.sh`（当前默认） |
| `xvla_test_config.yaml` | `pickup_demo_trimmed` | `lerobot_xvla_train.sh`（原生 `lerobot-train`） |
| `xvla_tape_to_shelf_config_best.yaml` | `tape_to_shelf_trimmed`（50 条，5000 步） | 单卡 best 或 DDP 脚本 |
| `xvla_tape_to_shelf_config_best _2.yaml` | `tape_to_shelf_trimmed_2`（112 条，2500 步） | `run_xvla_tape_to_shelf_ddp_best_2.sh` |

> 注意最后两个文件名里有**空格**，命令行引用时必须加引号，例如
> `CONFIG_PATH="./xvla_tape_to_shelf_config_best _2.yaml"`。

**末端位姿 10 维（EE6D）**

| 文件 | 动作语义 | 配套入口 |
|---|---|---|
| `xvla_ee_config.yaml` | 绝对动作 | `run_xvla_train_ee.sh` |
| `xvla_ee_delta_config.yaml` | 在线 delta（加载时算） | `run_xvla_train_ee_delta.sh` |
| `xvla_ee_chunk_delta_config.yaml` | 预计算 chunk-delta（300 维 action） | `run_xvla_train_ee_chunk_delta.sh` |
| `xvla_ee_norm_config.yaml` | chunk-delta + state/action 都归一化 | `run_xvla_train_ee_norm.sh` |
| `xvla_ee_pi05_config.yaml` | chunk-delta + OpenPI 归一化口径 | `run_xvla_train_ee_pi05.sh` |

### 1.5 数据处理

| 文件 | 作用 |
|---|---|
| `xvla_make_chunk_delta_dataset.py` | **生成固定 chunk 长度的预计算 delta 数据集**（重算 10 维/300 维统计量，可直接训练） |
| `xvla_make_delta_dataset.py` | delta 统计（`--stats-only`，推荐）或生成 per-step 残差数据集（仅分析，**不能训练**） |
| `xvla_chunk_delta_processor.py` | chunk-delta 的归一化 / 反归一化 ProcessorStep（随 checkpoint 序列化） |

### 1.6 推理 / 验证

| 文件 | 作用 |
|---|---|
| `xvla_ee_infer.py` | 验证 + 推理：输出位置(mm)/旋转(deg)/夹爪误差；`--dump-json` 导出绝对 EE，`--ik-config` 转关节命令，`--n-action-steps` 控制重规划频率 |
| `outputs/` | 训练产物（`checkpoints/<step>`、`checkpoints/best`、`best_model.json`） |

### 1.7 其他

| 文件 | 说明 |
|---|---|
| `README_pi05_align.md` | pi05/OpenPI 归一化对齐的源码依据与逐项对照表 |
| `__pycache__/` | Python 缓存，可忽略 |

---

## 2. 推荐用法

### 2.1 末端位姿 · 绝对动作（对齐论文 EE6D）

```bash
cd /mnt/data2/jizheng/lerobot/tests/my_test/xvla_training
bash run_xvla_train_ee.sh
# 或
bash run_xvla_train_ee.sh --steps=100 --batch_size=4
```

- 数据：`/mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d`
- 验证：`/mnt/data2/jizheng/datasets/ee_datasets/pickup_put_eval_trimmed_ee_rot6d`
- 模型学的是绝对末端位姿；部署时 `postprocessor` 直接输出绝对动作。
- `xvla_ee_infer.py` 默认用绝对验证集，无需额外指定 `--dataset-root`。

### 2.2 末端位姿 · delta 动作（pi0/pi05 风格）

训练数据仍然用**绝对动作数据集**，delta 在 dataloader 之后、进入模型之前按 chunk 计算：

```
给定当前帧 t 的 state s[t]、绝对动作块 a[t..t+29]：
  Δ[t, k, 0:3] = a_pos[t+k]   - s_pos[t]      k = 0..29
  Δ[t, k, 3:9] = a_rot6d[t+k] - s_rot6d[t]
  Δ[t, k, 9]   = a_grip[t+k]                  (gripper 不 delta)
推理： absolute[t+k] = Δ_pred[k] + s[t]
```

要点：**动作块里所有步都减同一个当前 state `s[t]`**，不是各自的 `s[t+k]`。
因此不能把 delta 离线写进 parquet：per-row 只能得到 `Δ[t]=a[t]-s[t]`，
堆成 chunk 后会变成 `[a[t]-s[t], a[t+1]-s[t+1], ...]`，丢掉未来运动且推理还原错位。

```bash
bash run_xvla_train_ee_delta.sh
```

> 入口 `xvla_train_ee_delta.py` 会：校验数据集是绝对动作、
> 在 normalizer 前插入 `RelativeActionsProcessorStep(enabled=True)`、
> 在 unnormalizer 后插入 `AbsoluteActionsProcessorStep`。
> 这两个步骤随 checkpoint 序列化，推理端自动复用。

只想看 delta 分布（不训练）时：

```bash
python xvla_make_delta_dataset.py --src <绝对数据集> --stats-only
```

它会同时打印两种口径的统计量：per-step 残差（std ~0.012-0.019 m）与
chunk-relative（std ~0.043-0.059 m），后者才是训练目标。

### 2.3 末端位姿 · 预计算 chunk-delta（pi05 风格 + 归一化）

与 2.2 的区别：delta 在**数据生成阶段**按固定 K 预计算并写进 `action`，
统计量也在生成时重算；训练时只做 reshape + 归一化。

**步骤 1：生成数据集**（训练集、验证集各一次）

```bash
python xvla_make_chunk_delta_dataset.py \
  --src /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d \
  --dst /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d_chunk30_delta \
  --chunk-size 30

python xvla_make_chunk_delta_dataset.py \
  --src /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_eval_trimmed_ee_rot6d \
  --dst /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_eval_trimmed_ee_rot6d_chunk30_delta \
  --chunk-size 30
```

生成后的布局：

```
action[300] = flatten([Δ[t,0], ..., Δ[t,29]])
Δ[t,k,d] = a[t+k,d] - s[t,d]     (d = 0..8)
Δ[t,k,9] = a[t+k,9]              (gripper 绝对值)
```

- `meta/chunk_delta.json`：10 维逐通道 `mean/std/min/max/q01...q99`
- `meta/stats.json` 与 `meta/episodes/*/stats/action/*`：300 维统计量
- 末尾不足 K 步的帧重复最后一个 action（与 LeRobot 内置 `delta_timestamps` 的边界行为一致）
- 图像/视频不动（硬链接复用）

**步骤 2：训练**

```bash
bash run_xvla_train_ee_chunk_delta.sh
# 或
python xvla_train_ee_chunk_delta.py --config_path ./xvla_ee_chunk_delta_config.yaml
```

训练时的变换：

```
(B,300) → (B,30,10)
前 9 维: (Δ - mean) / std
gripper: 保持 [0,1]（BCE 要求）
→ 模型内部 pad 到 20 维
推理: 前 9 维 x*std+mean，再 absolute = Δ + s[t]
```

> 动作被归一化后，`ee6d` 原始的 `XYZ×500 / ROT×10` 不再适用，
> 入口会重标定为 `XYZ×1.0 / ROT×0.1 / GRIPPER×0.1`，并且**只在前 10 个有效维度**
> （pos 0-2 / rot 3-8 / gripper 9）上算 loss，跳过模型 pad 出来的 10~19。
> 可用环境变量覆盖：`XVLA_XYZ_SCALE` / `XVLA_ROT_SCALE` / `XVLA_GRIPPER_SCALE`；
> 设 `XVLA_LOSS_VALID_DIMS=0` 可回退成原始 ee6d 的 20 维全量 loss。

**与 2.2 的取舍**

| | 2.2 在线 delta | 2.3 预计算 chunk-delta |
|---|---|---|
| 数据集 | 绝对动作（10 维） | delta chunk（300 维） |
| 换 K | 改配置即可 | 必须重新生成数据集 |
| 归一化 | IDENTITY | 前 9 维 mean/std，gripper 不变 |
| 损失权重 | 原始 ×500 / ×10 / 夹爪×1.0 / 20 维 | 重标定 ×1.0 / ×0.1 / 夹爪×0.1 / 仅 10 维有效 |
| 数据落盘 | 小 | 每个 action 300 维（本数据约 6.5 MB） |

#### 2.3.1 state + action 都归一化（pi0 式）

在 2.3 的基础上，把 `observation.state` 也做 z-score：

```
训练：
  s_norm   = (s - mean_s) / std_s
  Δ_norm   = (Δ - mean_Δ) / std_Δ      # 前 9 维；gripper 保持 [0,1]

推理：
  Δ        = Δ_pred * std_Δ + mean_Δ
  absolute = Δ + s                     # s 用原始 state（预处理时已缓存）
```

```bash
bash run_xvla_train_ee_norm.sh
# 或
python xvla_train_ee_norm.py --config_path ./xvla_ee_norm_config.yaml
```

- 入口：`xvla_train_ee_norm.py`（内部强制 `XVLA_NORMALIZE_STATE=1`）
- 配置：`xvla_ee_norm_config.yaml`
- 对应推理：`my_infer/infer_ee_norm.py`

要点：

- **原始 state 必须在归一化之前缓存**，否则后处理 `absolute = Δ + state` 会用错 state。
- 统计量（state + action）都会写入 checkpoint，推理端自动复用。
- `xvla-base` 预训练时 `STATE=IDENTITY`；本变体改变了 proprio 的输入尺度，属于对预训练分布的偏离，建议与 2.3（STATE 不归一化）对比 eval 后再决定。
- 仍然不归一化 gripper（BCE 要求 `[0,1]`）。

### 2.4 训练产物

```
<output_dir>/checkpoints/<step>/pretrained_model   周期保存（save_freq）
<output_dir>/checkpoints/best/pretrained_model     eval_loss 最优（eval_steps 触发）
<output_dir>/checkpoints/best_model.json           记录 best step / eval_loss
```

部署或验证统一用 best：

```bash
# 验证（有真值，输出误差）
python xvla_ee_infer.py --policy-path <output_dir>/checkpoints/best/pretrained_model

# 纯推理：导出每步绝对 EE + 夹爪
python xvla_ee_infer.py --policy-path <...> --dump-json ./rollout.json

# 推理 + IK：额外得到 6 维关节命令（复用 xvla_lerobot_ex 的 ee 配置）
python xvla_ee_infer.py --policy-path <...> \
  --ik-config /mnt/data2/jizheng/xvla_lerobot_ex/my_infer/infer_config.yaml \
  --dump-json ./rollout.json

# 更频繁重规划（抑制动作块开环漂移，部署推荐 5~10）
python xvla_ee_infer.py --policy-path <...> --n-action-steps 10
```

> `xvla_lerobot_ex/my_infer` 里也放了按训练方式命名的入口：
> `infer_ee_absolute.py`（对应 `run_xvla_train_ee.sh`）、
> `infer_ee_delta.py`（对应 `run_xvla_train_ee_delta.sh`）、
> `xvla_ee_infer.py`（对应 `run_xvla_train_ee_chunk_delta.sh`）。
> 三者共用同一套实现，并会校验 `--expected-mode`，拿错 checkpoint 会直接报错。

`rollout.json` 结构：

```json
{
  "action_mode": "delta",
  "ee_actions":   [[x, y, z, r00, r10, r20, r01, r11, r21, gripper], ...],
  "joint_actions": [[j1, j2, j3, j4, j5, gripper], ...]
}
```

> delta / absolute checkpoint 都支持：delta 模型的后处理器会自动执行
> `absolute = δ + state`，脚本通过后处理里是否存在启用的
> `AbsoluteActionsProcessorStep` 判断动作模式。
>
> 预计算 chunk-delta checkpoint 会显示 `action_mode: "chunk_delta"`，后处理同样是
> “反归一化 + 加回 state”。真机 `my_infer/infer.py` 加载这类 checkpoint 前，
> 需要让 Python 能找到 processor 模块，否则 registry 为空：
>
> ```python
> import sys
> sys.path.insert(0, "/mnt/data2/jizheng/lerobot/tests/my_test/xvla_training")
> import xvla_chunk_delta_processor  # noqa: F401
> ```

真机部署（`xvla_lerobot_ex/my_infer/infer.py`）注意：

```yaml
policy:
  path: <output_dir>/checkpoints/best/pretrained_model
ee:
  enabled: true
  pose_format: xyz_rot6d
  state: ee        # 用末端位姿喂 observation.state（训练时就是 EE state）
domain:
  domain_id: 0     # 与训练一致；delta checkpoint 的后处理器会自动加回 state
```

### 2.5 指标怎么读 / 常见“误差很大”

- **动作空间必须成对**：绝对 checkpoint ↔ 绝对 GT，delta checkpoint ↔ delta GT。
  脚本已自动处理（delta 数据集会把 GT 加回 state）；若自己写评估或用旧版本，
  “绝对值预测 vs delta GT”会得到 ≈ `|pred|` ≈ 0.2 m 的假误差。
- **开环漂移**：默认 `n_action_steps=30` 表示一次规划盲执行 1s，误差会从 chunk 头部
  ~20mm 涨到尾部 ~45mm；部署建议 `--n-action-steps 5~10`（本验证集 30→10 可把
  mean 从 ~40mm 降到 ~23mm）。
- **参考基线**：直接输出当前 `observation.state` 的位置误差约 15mm（本验证集）。
  若模型误差显著大于该值，先检查动作空间/数据集是否配对，再考虑训练是否充分。
- 旋转误差对 `ee6d` 损失权重（×10）不敏感，通常明显大于位置误差（本数据 ~12-23°）。

---

## 3. 数据格式

| 项 | 关节示例 | 末端位姿（本目录 EE 配置） |
|---|---|---|
| action / state | 6 维关节角 | 10 维 `[xyz(3), rot6d(6), gripper(1)]` |
| 模型侧动作维度 | `auto` 推断 | `ee6d` 固定 20 维（单臂 10 + 后 10 补零） |
| gripper | 关节值 | `[0,1]`，0=闭合，1=张开 |
| 动作语义 | 绝对目标 | 绝对（`xvla_ee_config`）/ 相对偏差（`xvla_ee_delta_config`）/ 预计算 chunk 偏差（`xvla_ee_chunk_delta_config`） |
| rot6d 顺序 | — | 两列连续 `R00,R10,R20,R01,R11,R21`（与 `so101_kin` 一致） |

> 预计算 chunk-delta 数据集的 `action` 是 `K×10=300` 维，不是 10 维；
> 训练入口会 reshape 成 `(B,30,10)` 再交给模型，checkpoint 里仍记录
> `output_features.action.shape=[10]`。

X-VLA 预训练用 20 维统一动作空间，单臂占 `[0:10]`、`[10:20]` 补零；训练时
`_prepare_action_targets` 会自动补零，数据集不用改。

> 官方 `quat_to_rotate6d` 的行交错顺序 `R00,R01,R10,R11,R20,R21` 与本数据集的
> 「两列连续」顺序是同一个 6D 旋转的通道排列差异，训练与部署端内部一致；
> 若要求与预训练完全同序，需在 `xvla_lerobot_ex` 的数据转换端改序。

---

## 4. 关键注意事项

1. **ACTION 归一化必须是 IDENTITY**
   `xvla-base` 的 `config.json` 默认 `ACTION=MEAN_STD`，会把 gripper 打出 `[0,1]`，
   破坏 `ee6d` 的 BCE。EE 配置已显式覆盖为
   `'{"VISUAL":"IDENTITY","STATE":"IDENTITY","ACTION":"IDENTITY"}'`
   （yaml 里写成 JSON 字符串，因为入口会把 dict 展开成 draccus 不支持的 `--x.y=z`）。

2. **policy 块里的 list 字段不会生效**
   入口用 `_flatten_to_cli_args` 应用 yaml 覆盖时会跳过 list，
   因此 `optimizer_betas`、`resize_imgs_with_padding` 直接沿用 checkpoint 里的值。

3. **domain_id**：单臂 EE（绝对或 delta）最接近预训练的 Bridge 域，取 `0`；
   会由 `XVLAAddDomainIdProcessorStep` 注入并写进 checkpoint。

4. **离线运行**：启动脚本已 `export HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1`，
   需要下载新权重或数据时注释掉。

5. **torchcodec 警告**：环境里 ffmpeg 与 torchcodec 不匹配时会有很长的加载报错，
   框架会自动回退 `pyav`，不影响训练/推理。

6. **delta 是加载时按 chunk 算的**：`Δ[t,k] = a[t+k] - s[t]`（gripper 除外），
   与 OpenPI 的 relative action chunk 一致；不能用 `xvla_make_delta_dataset.py`
   生成的 per-step 残差数据集训练（训练入口会识别并拒绝）。
   部署时后处理执行 `a[t+k] = Δ_pred[k] + s[t]`。

7. **delta 的统计量**
   - **在线 delta（2.2）**：`ACTION: IDENTITY`。`ee6d` 损失权重（xyz×500/rot×10）
     按物理量纲标定，把 delta z-score 成 ~N(0,1) 会把位置损失放大 2~3 个数量级，
     且破坏 gripper BCE。
   - **预计算 chunk-delta（2.3）**：用 `meta/chunk_delta.json` 的 10 维统计量，
     只归一化前 9 维，gripper 保持 `[0,1]`；同时把损失权重重标定为
     `XYZ×1.0 / ROT×0.1 / GRIPPER×0.1`，并且只统计前 10 个有效维度
     （跳过 10~19 的补零通道，与 joint 空间口径一致）。
     想对比旧口径：`XVLA_GRIPPER_SCALE=1.0 XVLA_LOSS_VALID_DIMS=0`。

---

## 5. 与 X-VLA 论文的对齐点

- 单臂 EE6D：`[xyz, rot6d, gripper]` + 后 10 维零填充（官方单臂 handler 同款）
- `chunk_size=30` / `n_action_steps=30` / `num_denoising_steps=10`（与 `xvla-base` 权重一致）
- 3 路视角、224 输入、ImageNet 归一化、20 维 proprio
- Phase II 微调：不冻结 VLM（VLM 用 1/10 LR，`XVLAAdamW` 预设）、全量训练
- 需要严格复现「只训 soft prompt、冻结主干」：把配置里的
  `freeze_vision_encoder/freeze_language_encoder` 改 `true`、
  `train_policy_transformer` 改 `false`

---

## 6. 源码改动

delta 推理时，XVLA `ee6d` 输出是 20 维（补零），而 `observation.state` 只有 10 维，
`AbsoluteActionsProcessorStep` 直接用 `state[:20]` 会维度不匹配。
唯一一处源码修复（向后兼容，其他策略不受影响）：

`src/lerobot/processor/relative_action_processor.py`

```python
dims = min(mask_t.shape[0], state.shape[-1])
mask_t = mask_t[:dims]
```

其余全部逻辑都在本目录的入口脚本里，通过 monkey-patch 实现。
