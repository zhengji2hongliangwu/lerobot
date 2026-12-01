#!/usr/bin/env python
# ============================================================================
# X-VLA 末端位姿 delta-action 训练入口（pi0/pi05 风格，chunk-relative）
# ============================================================================
# delta 语义（与 OpenPI/pi05 的 DeltaActions 完全一致）：
#   给定当前帧 t 的观测 state s[t]，以及绝对动作块 a[t..t+K-1]：
#       Δ[t, k, 0:3] = a_pos[t+k]   - s_pos[t]
#       Δ[t, k, 3:9] = a_rot6d[t+k] - s_rot6d[t]
#       Δ[t, k, 9]   = a_grip[t+k]                  (gripper 保持绝对值)
#   即动作块内所有步都减「同一个当前 state」，而不是各自减 s[t+k]。
#   推理时后处理器执行 a[t+k] = Δ_pred[k] + s[t]。
#
# 为什么不在数据集里离线算好：
#   per-row 改写只能得到 Δ[t] = a[t] - s[t]；dataloader 堆成 chunk 后变成
#   [a[t]-s[t], a[t+1]-s[t+1], ...]，与上面的 [a[t+k]-s[t]] 不等价，
#   会丢掉未来运动信息、且推理还原会错位。因此必须在加载时按 chunk 计算。
#
# 训练数据用「绝对动作」数据集（pickup_put_trimmed_ee_rot6d），入口做三件事：
#   1. 校验数据集不是 per-step residual 数据集（若带 delta_actions.json 标记则报错）；
#   2. 在 preprocessor 的 normalizer 之前插入 RelativeActionsProcessorStep(enabled=True)，
#      chunk-relative 转换发生在这里，正常化仍为 IDENTITY；
#   3. 在 postprocessor 的 unnormalizer 之后插入 AbsoluteActionsProcessorStep，
#      推理/评估时把 Δ 加回缓存的当前 state。
#   这两个步骤会随 checkpoint 序列化，xvla_ee_infer.py / my_infer 自动复用。
#
# 用法：
#   bash run_xvla_train_ee_delta.sh
#   python xvla_train_ee_delta.py --config_path ./xvla_ee_delta_config.yaml
# ============================================================================

from __future__ import annotations

import logging
from pathlib import Path

import lerobot.scripts.lerobot_train as _lt
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.utils.constants import ACTION

# 复用 best-by-eval 入口（内部已 import xvla_train_eval_split 并打完全部 patch）
import xvla_train_best as _best

logger = logging.getLogger("xvla_train_ee_delta")

PER_STEP_RESIDUAL_MARKER = "delta_actions.json"
_EXCLUDE_JOINTS = ["gripper"]

# 数据集 action 维度名（由 make_train_eval_datasets 捕获）
_ACTION_NAMES: list[str] | None = None


def _extract_action_names(dataset) -> list[str] | None:
    features = getattr(getattr(dataset, "meta", None), "features", None) or {}
    feature = features.get(ACTION)
    if not isinstance(feature, dict):
        return None
    names = feature.get("names")
    if isinstance(names, dict) and all(isinstance(group, (list, tuple)) for group in names.values()):
        names = [name for group in names.values() for name in group]
    return list(names) if names else None


def _require_absolute_dataset(dataset, split: str) -> None:
    """确认数据集是绝对动作数据集。

    xvla_make_delta_dataset.py 生成的是 per-row 残差数据集（每帧减自己的 state），
    与 pi05 的 chunk-relative 语义不同，不能用于本入口，否则会二次相减。
    """
    root = Path(getattr(getattr(dataset, "meta", None), "root", ""))
    if not (root / "meta" / PER_STEP_RESIDUAL_MARKER).is_file():
        return
    raise RuntimeError(
        f"{split} 数据集是 per-step residual 数据集（含 meta/{PER_STEP_RESIDUAL_MARKER}），"
        "不能用于 chunk-relative delta 训练（会再次减 state）。\n"
        "请把 xvla_ee_delta_config.yaml 的 dataset.root / eval_dataset.root "
        "指回绝对动作数据集（pickup_put_trimmed_ee_rot6d）。"
    )


# --------------------------------------------------------------------------- #
# 1) 校验数据集 + 捕获 action 维度名
# --------------------------------------------------------------------------- #
_original_make_train_eval_datasets = _lt.make_train_eval_datasets


def _patched_make_train_eval_datasets(cfg):
    dataset, eval_dataset = _original_make_train_eval_datasets(cfg)
    _require_absolute_dataset(dataset, "训练")
    if eval_dataset is not None:
        _require_absolute_dataset(eval_dataset, "验证")

    global _ACTION_NAMES
    if _ACTION_NAMES is None:
        _ACTION_NAMES = _extract_action_names(dataset)
        if _ACTION_NAMES is None:
            raise RuntimeError(
                "无法从数据集 meta 读取 action 维度名，无法安全地排除 gripper 维。"
                "请确认 meta/info.json 的 features.action.names 存在。"
            )
        logger.info(f"[xvla_ee_delta] action names = {_ACTION_NAMES}")
    return dataset, eval_dataset


_lt.make_train_eval_datasets = _patched_make_train_eval_datasets


# --------------------------------------------------------------------------- #
# 2) chunk-relative delta（预处理）+ delta->absolute（后处理）
# --------------------------------------------------------------------------- #
def _install_delta_hooks(preprocessor, postprocessor) -> None:
    relative_step = next(
        (step for step in preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)),
        None,
    )
    if relative_step is None:
        relative_step = RelativeActionsProcessorStep(
            enabled=True,  # 加载时执行 a[t+k] - s[t]，gripper 除外
            exclude_joints=list(_EXCLUDE_JOINTS),
            action_names=list(_ACTION_NAMES or []),
        )
        norm_idx = next(
            (i for i, step in enumerate(preprocessor.steps) if isinstance(step, NormalizerProcessorStep)),
            len(preprocessor.steps),
        )
        preprocessor.steps.insert(norm_idx, relative_step)
    else:
        relative_step.enabled = True
        relative_step.exclude_joints = list(_EXCLUDE_JOINTS)
        relative_step.action_names = list(_ACTION_NAMES or [])

    absolute_step = next(
        (step for step in postprocessor.steps if isinstance(step, AbsoluteActionsProcessorStep)),
        None,
    )
    if absolute_step is None:
        unnorm_idx = next(
            (i for i, step in enumerate(postprocessor.steps) if isinstance(step, UnnormalizerProcessorStep)),
            None,
        )
        insert_at = (unnorm_idx + 1) if unnorm_idx is not None else len(postprocessor.steps)
        postprocessor.steps.insert(
            insert_at,
            AbsoluteActionsProcessorStep(enabled=True, relative_step=relative_step),
        )
    else:
        absolute_step.enabled = True
        absolute_step.relative_step = relative_step

    logger.info(
        "[xvla_ee_delta] chunk-relative delta 已启用："
        f"动作块整体减当前 state（排除 {_EXCLUDE_JOINTS}）；"
        "推理时后处理执行 delta + state 还原绝对位姿"
    )


_original_make_pre_post_processors = _lt.make_pre_post_processors


def _patched_make_pre_post_processors(*args, **kwargs):
    preprocessor, postprocessor = _original_make_pre_post_processors(*args, **kwargs)
    _install_delta_hooks(preprocessor, postprocessor)
    return preprocessor, postprocessor


_lt.make_pre_post_processors = _patched_make_pre_post_processors


if __name__ == "__main__":
    _best._base.main()
