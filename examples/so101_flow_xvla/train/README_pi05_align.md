# pi05 / OpenPI 归一化对齐说明

本文件只描述**新增**的 pi05 对齐产物线，不涉及任何已有文件的改动。

## 一句话结论

`π0.5`（OpenPI 里的 `ModelType.PI0`）用的就是 **mean/std z-score**，不是 quantile；
quantile 只在 `PI0_FAST` 上启用。所以「归一化算法」我们本来就是对齐的，
真正没对齐的只有 3 处，本目录的 pi05 入口把其中 2 处改掉了。

## 源码依据（OpenPI）

`src/openpi/transforms.py`：

```python
class Normalize(DataTransformFn):
    def _normalize(self, x, stats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats):
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

class DeltaActions(DataTransformFn):
    def __call__(self, data):
        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
```

`src/openpi/training/config.py`：

```python
use_quantile_norm: bool = False                      # DataConfig 默认 False
use_quantile_norm=model_config.model_type == ModelType.PI0_FAST   # 只有 FAST 才 True
delta_action_mask = _transforms.make_bool_mask(6, -1)             # 最后一维 gripper 不做 delta
```

## 逐项对照

| 项 | pi05 实际做法 | `xvla_train_ee_chunk_delta.py` | `xvla_train_ee_pi05.py` |
|---|---|---|---|
| 归一化类型 | mean/std（quantile 仅 PI0_FAST） | mean/std | mean/std |
| 归一化公式 | `(x - mean) / (std + 1e-6)` | `(x - mean) / clamp(std, 1e-6)` | `(x - mean) / (std + 1e-6)` |
| state 归一化 | 无条件 | 默认 OFF | 强制 ON |
| delta 定义 | `actions - state`（块内共用 `state[t]`） | 同 | 同 |
| gripper 参与 delta | 否（`make_bool_mask(6, -1)`） | 否（`diff_mask[9]=False`） | 否 |
| 统计量时机 | delta 之后重算 | 数据集生成时重算 | 同 |
| 训练顺序 | DeltaActions → Normalize | 预计算 delta → z-score | 同 |
| 推理还原 | Unnormalize → AbsoluteActions | `ChunkDeltaUnnormStep` → `AbsoluteActionsProcessorStep` | 同 |
| 损失权重 | 全维统一 MSE | `XYZ×1.0 / ROT×0.1` | `XYZ×1.0 / ROT×1.0` |
| **gripper 归一化** | z-score + MSE | **不归一化，`[0,1]` + BCE** | **同（未改）** |

最后一行是 X-VLA 的硬约束：`EE6DActionSpace` 对 gripper 用 `BCEWithLogitsLoss`，
target 必须落在 `[0,1]`，做 z-score 后无法计算 BCE。要彻底对齐必须自定义
action space 把 gripper 改成 MSE 回归，代价是丢掉 `xvla-base` 预训练头的分类式
夹爪建模。本产物线选择保留预训练头。

## 文件清单（均为新增，未改旧文件）

| 文件 | 用途 |
|---|---|
| `xvla_train_ee_pi05.py` | 训练入口：导入 chunk-delta 实现后覆盖 3 个开关 |
| `xvla_ee_pi05_config.yaml` | 训练配置（数据集 / 超参与 chunk_delta 版一致，`job_name` 不同） |
| `run_xvla_train_ee_pi05.sh` | 启动脚本 |
| `my_infer/infer_ee_pi05.py` | 离线推理 / 验证 |
| `my_infer/infer_ee_pi05.yaml` | 真机 `infer.py` 配置 |

## 用法

数据准备与 chunk-delta 完全相同（已有数据集可直接复用）：

```bash
python xvla_make_chunk_delta_dataset.py \
  --src /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d \
  --dst /mnt/data2/jizheng/datasets/ee_datasets/pickup_put_trimmed_ee_rot6d_chunk30_delta \
  --chunk-size 30
```

训练：

```bash
bash run_xvla_train_ee_pi05.sh
bash run_xvla_train_ee_pi05.sh --steps=100 --batch_size=1
```

离线验证：

```bash
python /mnt/data2/jizheng/xvla_lerobot_ex/my_infer/infer_ee_pi05.py \
  --policy-path <output>/checkpoints/best/pretrained_model --max-frames 100 --device cuda
```

真机：

```bash
python infer.py --config infer_ee_pi05.yaml
```

## 与旧产物线的兼容性

- checkpoint 的 `policy_preprocessor.json` 里 `chunk_delta_norm` 会记录
  `normalize_state=true` 与 state 的 mean/std，推理端自动复用，无需额外配置。
- `xvla_train_ee_chunk_delta.py` / `run_xvla_train_ee_chunk_delta.sh` 行为未变，
  已有 chunk-delta 产物可照常推理。
- `XVLA_XYZ_SCALE` / `XVLA_ROT_SCALE` 环境变量仍可覆盖本入口的权重（默认 1.0 / 1.0）。
