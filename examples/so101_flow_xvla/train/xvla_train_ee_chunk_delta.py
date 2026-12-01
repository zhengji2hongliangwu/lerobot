#!/usr/bin/env python
# ============================================================================
# X-VLA EE6D 预计算 chunk-delta 训练入口（pi05/OpenPI 风格）
# ============================================================================
# 与 xvla_train_ee_delta.py 的区别：
#   · 本入口要求数据集已经由 xvla_make_chunk_delta_dataset.py 生成：
#       action[300] = flatten([Δ[t,0], ..., Δ[t,29]])
#       Δ[t,k] = action[t+k] - state[t]（gripper 维除外）
#   · 统计量已在生成时重算（meta/chunk_delta.json 里是 10 维逐通道统计），
#     训练时用它对前 9 维做 z-score；gripper 保持 [0,1] 走 BCE。
#   · 因为动作被预计算成 chunk，必须关闭 dataloader 的 action 堆叠
#     （否则会得到 (B,30,300)）。
#
# 预处理：ChunkDeltaNormStep
#   1) (B,300) -> (B,30,10)
#   2) 前 9 维 (x-mean)/std；gripper 不变
# 后处理：ChunkDeltaUnnormStep + 官方 AbsoluteActionsProcessorStep
#   1) 前 9 维 x*std+mean
#   2) absolute = Δ + state[t]
#
# 用法：
#   bash run_xvla_train_ee_chunk_delta.sh
#   python xvla_train_ee_chunk_delta.py --config_path ./xvla_ee_chunk_delta_config.yaml
# ============================================================================

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import lerobot.datasets.factory as _factory
import lerobot.scripts.lerobot_train as _lt
from lerobot.policies.xvla.action_hub import EE6DActionSpace
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_STATE

# 复用 best-by-eval 入口（内部已 import xvla_train_eval_split 并打完全部 patch）
import xvla_train_best as _best
import xvla_chunk_delta_processor as _cdp

logger = logging.getLogger("xvla_train_ee_chunk_delta")

MARKER_NAME = "chunk_delta.json"
_EXCLUDE_JOINTS = ["gripper"]

# pi0 式：state 也做 z-score（默认关闭；XVLA_NORMALIZE_STATE=1 开启）
NORMALIZE_STATE = os.environ.get("XVLA_NORMALIZE_STATE", "0") == "1"

# 由 make_train_eval_datasets 填充
_DELTA_META: dict | None = None


# --------------------------------------------------------------------------- #
# 0) loss 权重重标定
# ---------------------------------------------------------------------------
# 原始 ee6d 的 XYZ_SCALE=500 / ROT_SCALE=10 是按「物理量纲」标定的；
# 对 delta 做 z-score 后 MSE 变成 O(1)，原系数会把位置项放大 2~3 个数量级。
# 这里降到 ~1 量级，保持“位置 > 朝向 > 夹爪”的相对关系。
# 可用环境变量覆盖，便于对比实验。
EE6DActionSpace.XYZ_SCALE = float(os.environ.get("XVLA_XYZ_SCALE", "1.0"))
EE6DActionSpace.ROT_SCALE = float(os.environ.get("XVLA_ROT_SCALE", "0.1"))

# 夹爪权重：与 joint 空间对齐（JointActionSpace.GRIPPER_SCALE = 0.1）。
# 原 ee6d 是 1.0，会明显抬高 loss 数值，且把优化重心从位置拉到夹爪。
EE6DActionSpace.GRIPPER_SCALE = float(os.environ.get("XVLA_GRIPPER_SCALE", "0.1"))

# 只在前 10 个有效动作维度上算 loss，跳过模型 pad 出来的 10~19（第二臂补零）。
# 原因：原实现把 pos/rot 的 10~18 维和 gripper 19 也计入，而这些 target 恒为 0，
# 属于无意义项，会让 loss 与 joint（只算 6 维有效关节）不可比。
# XVLA_LOSS_VALID_DIMS=0 可回退成原始 ee6d 的 20 维全量 loss。
_VALID_ACTION_DIM = 10  # 本入口在 _validate_marker 里已强制 action_dim == 10
_LOSS_VALID_DIMS = os.environ.get("XVLA_LOSS_VALID_DIMS", "1") == "1"

_original_ee6d_compute_loss = EE6DActionSpace.compute_loss


def _compute_loss_valid_dims(self, pred, target):
    """EE6D loss，但只统计单臂有效维度（pos 0-2 / rot 3-8 / gripper 9）。"""
    assert pred.shape == target.shape, "pred/target shapes must match"
    valid = min(_VALID_ACTION_DIM, pred.shape[-1])
    p, t = pred[..., :valid], target[..., :valid]

    gripper_idx = tuple(i for i in self.gripper_idx if i < valid)
    g_losses = [self.bce(p[..., i], t[..., i]) for i in gripper_idx]
    gripper_loss = sum(g_losses) / len(g_losses) * self.GRIPPER_SCALE

    pos_idx = tuple(i for i in (0, 1, 2) if i < valid)
    rot_idx = tuple(i for i in range(3, 9) if i < valid)
    pos_loss = self.mse(p[..., pos_idx], t[..., pos_idx]) * self.XYZ_SCALE
    rot_loss = self.mse(p[..., rot_idx], t[..., rot_idx]) * self.ROT_SCALE

    return {"position_loss": pos_loss, "rotate6D_loss": rot_loss, "gripper_loss": gripper_loss}


if _LOSS_VALID_DIMS:
    EE6DActionSpace.compute_loss = _compute_loss_valid_dims

logger.info(
    "[chunk-delta] loss: XYZ=%s ROT=%s GRIPPER=%s | valid_dims=%s (%d 维)",
    EE6DActionSpace.XYZ_SCALE,
    EE6DActionSpace.ROT_SCALE,
    EE6DActionSpace.GRIPPER_SCALE,
    _LOSS_VALID_DIMS,
    _VALID_ACTION_DIM,
)


# --------------------------------------------------------------------------- #
# 1) 关闭 action 的 delta_timestamps（chunk 已经预计算）
# --------------------------------------------------------------------------- #
_original_resolve_delta_timestamps = _factory.resolve_delta_timestamps


def _resolve_without_action(cfg, ds_meta, rename_map=None):
    delta_timestamps = _original_resolve_delta_timestamps(cfg, ds_meta, rename_map)
    if delta_timestamps:
        delta_timestamps.pop(ACTION, None)
    return delta_timestamps


_factory.resolve_delta_timestamps = _resolve_without_action

# eval 数据集在 xvla_train_eval_split.py 里直接引用了这个函数名，
# 需要同步替换其模块命名空间里的绑定，否则 eval 的 action 会被堆成 (1,300)。
try:
    import xvla_train_eval_split as _split

    _split.resolve_delta_timestamps = _resolve_without_action
except Exception:  # pragma: no cover - 仅用于兼容不同的封装版本
    pass


# --------------------------------------------------------------------------- #
# 2) 校验数据集 + 读取 chunk_delta.json
# --------------------------------------------------------------------------- #
def _read_marker(dataset, split: str) -> dict:
    root = Path(getattr(getattr(dataset, "meta", None), "root", ""))
    marker_path = root / "meta" / MARKER_NAME
    if not marker_path.is_file():
        raise RuntimeError(
            f"{split} 数据集缺少 meta/{MARKER_NAME}，不是预计算 chunk-delta 数据集。\n"
            "请先运行：\n"
            "  python xvla_make_chunk_delta_dataset.py --src <绝对数据集> --dst <输出目录> --chunk-size 30"
        )
    return json.loads(marker_path.read_text())


def _validate_marker(marker: dict, cfg, split: str) -> None:
    if marker.get("format") != "ee6d_chunk_delta_v1":
        raise RuntimeError(f"{split} 数据集标记格式不支持: {marker.get('format')}")

    expected_k = int(getattr(cfg.policy, "chunk_size", 0))
    if int(marker.get("chunk_size", -1)) != expected_k:
        raise RuntimeError(
            f"{split} 数据集 chunk_size={marker.get('chunk_size')} 与配置 chunk_size={expected_k} 不一致；"
            "请用相同 --chunk-size 重新生成数据集，或修改配置。"
        )
    if int(marker.get("action_dim", -1)) != 10:
        raise RuntimeError(f"{split} 数据集 action_dim={marker.get('action_dim')}，本入口只支持 10 维 EE6D。")


_original_make_train_eval_datasets = _lt.make_train_eval_datasets


def _patched_make_train_eval_datasets(cfg):
    dataset, eval_dataset = _original_make_train_eval_datasets(cfg)

    global _DELTA_META
    marker = _read_marker(dataset, "训练")
    _validate_marker(marker, cfg, "训练")
    _DELTA_META = marker

    if NORMALIZE_STATE:
        state_stats = (getattr(dataset.meta, "stats", {}) or {}).get(OBS_STATE)
        if not state_stats:
            raise RuntimeError(
                "XVLA_NORMALIZE_STATE=1，但数据集 meta/stats.json 里没有 observation.state 统计量。"
            )
        marker["_state_stats"] = {
            "mean": [float(v) for v in state_stats["mean"]],
            "std": [float(v) for v in state_stats["std"]],
        }
        logger.info(
            "[chunk-delta] state normalization ON: mean=%s std=%s",
            [round(float(v), 4) for v in marker["_state_stats"]["mean"]],
            [round(float(v), 4) for v in marker["_state_stats"]["std"]],
        )

    if eval_dataset is not None:
        eval_marker = _read_marker(eval_dataset, "验证")
        _validate_marker(eval_marker, cfg, "验证")

    logger.info(
        "[chunk-delta] dataset K=%s, action_dim=%s, stats mean=%s std=%s",
        marker["chunk_size"],
        marker["action_dim"],
        [round(float(x), 5) for x in marker["stats"]["mean"]],
        [round(float(x), 6) for x in marker["stats"]["std"]],
    )
    return dataset, eval_dataset


_lt.make_train_eval_datasets = _patched_make_train_eval_datasets


# --------------------------------------------------------------------------- #
# 2b) 修正 output_features.action 维度
# --------------------------------------------------------------------------- #
# 数据集 action 是 300 维（chunk 展开），make_policy 会用数据集 feature 覆盖
# output_features；模型真实输出仍是 10 维（ee6d，内部 pad 到 20）。
# 若不修正，checkpoint 会记录 action shape=300，推理端裁剪/统计会出错。
from lerobot.configs import PolicyFeature  # noqa: E402

_original_make_policy = _lt.make_policy


def _patched_make_policy(*args, **kwargs):
    policy = _original_make_policy(*args, **kwargs)
    feature = policy.config.output_features.get(ACTION)
    if feature is not None:
        policy.config.output_features[ACTION] = PolicyFeature(type=feature.type, shape=(10,))
    return policy


_lt.make_policy = _patched_make_policy


# --------------------------------------------------------------------------- #
# 3) 插入归一化 / 反归一化步骤
# --------------------------------------------------------------------------- #
def _insert_before_normalizer(steps: list, step) -> None:
    idx = next(
        (i for i, s in enumerate(steps) if isinstance(s, NormalizerProcessorStep)),
        len(steps),
    )
    steps.insert(idx, step)


def _insert_after_unnormalizer(steps: list, step) -> None:
    idx = next(
        (i for i, s in enumerate(steps) if isinstance(s, UnnormalizerProcessorStep)),
        None,
    )
    steps.insert((idx + 1) if idx is not None else len(steps), step)


def _install_chunk_hooks(preprocessor, postprocessor) -> None:
    if _DELTA_META is None:
        raise RuntimeError("chunk_delta 元信息未加载，make_train_eval_datasets 未被调用？")

    stats = _DELTA_META["stats"]
    kwargs = {
        "chunk_size": int(_DELTA_META["chunk_size"]),
        "action_dim": int(_DELTA_META["action_dim"]),
        "mean": [float(v) for v in stats["mean"]],
        "std": [float(v) for v in stats["std"]],
        "diff_mask": [bool(v) for v in _DELTA_META["diff_mask"]],
    }
    unnorm_kwargs = {k: v for k, v in kwargs.items() if k != "chunk_size"}

    state_kwargs = {"normalize_state": False, "state_mean": [], "state_std": []}
    if NORMALIZE_STATE:
        state_stats = _DELTA_META.get("_state_stats") or {}
        if not state_stats:
            raise RuntimeError("XVLA_NORMALIZE_STATE=1，但 _state_stats 为空")
        state_kwargs = {
            "normalize_state": True,
            "state_mean": [float(v) for v in state_stats["mean"]],
            "state_std": [float(v) for v in state_stats["std"]],
        }

    norm_step = next((s for s in preprocessor.steps if isinstance(s, _cdp.ChunkDeltaNormStep)), None)
    if norm_step is None:
        norm_step = _cdp.ChunkDeltaNormStep(
            enabled=True,
            exclude_joints=list(_EXCLUDE_JOINTS),
            action_names=list(_DELTA_META["action_names"]),
            **kwargs,
            **state_kwargs,
        )
        _insert_before_normalizer(preprocessor.steps, norm_step)
    else:
        for key, value in kwargs.items():
            setattr(norm_step, key, value)
        norm_step.enabled = True
        norm_step.exclude_joints = list(_EXCLUDE_JOINTS)
        norm_step.action_names = list(_DELTA_META["action_names"])
        # resume 时保留 checkpoint 里已有的选择；显式开启则补上 stats
        norm_step.normalize_state = bool(norm_step.normalize_state or state_kwargs["normalize_state"])
        if norm_step.normalize_state and state_kwargs["state_mean"]:
            norm_step.state_mean = state_kwargs["state_mean"]
            norm_step.state_std = state_kwargs["state_std"]

    unnorm_step = next((s for s in postprocessor.steps if isinstance(s, _cdp.ChunkDeltaUnnormStep)), None)
    if unnorm_step is None:
        unnorm_step = _cdp.ChunkDeltaUnnormStep(enabled=True, **unnorm_kwargs)
        _insert_after_unnormalizer(postprocessor.steps, unnorm_step)
    else:
        for key, value in unnorm_kwargs.items():
            setattr(unnorm_step, key, value)
        unnorm_step.enabled = True

    abs_step = next(
        (s for s in postprocessor.steps if isinstance(s, AbsoluteActionsProcessorStep)), None
    )
    if abs_step is None:
        idx = postprocessor.steps.index(unnorm_step)
        postprocessor.steps.insert(
            idx + 1,
            AbsoluteActionsProcessorStep(enabled=True, relative_step=norm_step),
        )
    else:
        abs_step.enabled = True
        abs_step.relative_step = norm_step

    logger.info(
        "[chunk-delta] 已启用 ChunkDeltaNormStep + ChunkDeltaUnnormStep + AbsoluteActionsProcessorStep；"
        "state normalization=%s",
        "ON" if norm_step.normalize_state else "OFF",
    )


_original_make_pre_post_processors = _lt.make_pre_post_processors


def _patched_make_pre_post_processors(*args, **kwargs):
    preprocessor, postprocessor = _original_make_pre_post_processors(*args, **kwargs)
    _install_chunk_hooks(preprocessor, postprocessor)
    return preprocessor, postprocessor


_lt.make_pre_post_processors = _patched_make_pre_post_processors


if __name__ == "__main__":
    _best._base.main()
