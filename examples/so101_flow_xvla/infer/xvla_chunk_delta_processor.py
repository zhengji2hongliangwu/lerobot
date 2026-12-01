#!/usr/bin/env python
# ============================================================================
# 预计算 chunk-delta 数据集的归一化 / 反归一化 ProcessorStep
# ============================================================================
# 数据布局（由 xvla_make_chunk_delta_dataset.py 生成）：
#   action[300] = flatten([Δ[t,0], ..., Δ[t,29]]), 每步 10 维
#   Δ[t,k,d] = a[t+k,d] - s[t,d]   (d=0..8)
#   Δ[t,k,9] = a[t+k,9]            (gripper 保持绝对值)
#
# 训练时：
#   1) reshape (B,300) -> (B,30,10)
#   2) 前 9 维 z-score（mean/std 来自 chunk_delta.json），gripper 保持原值
#   3) 模型（XVLA ee6d）内部再 pad 到 20 维
# 推理时：
#   1) 反归一化前 9 维
#   2) 官方 AbsoluteActionsProcessorStep 执行 absolute = Δ + s[t]
#
# 注意：gripper 不参与归一化，因为 ee6d 对它用 BCE，target 必须落在 [0,1]。
# ============================================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry
from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep
from lerobot.utils.constants import OBS_STATE


def _stats_tensors(
    mean: list[float], std: list[float], dims: int, like: Tensor
) -> tuple[Tensor, Tensor]:
    m = torch.tensor(mean[:dims], dtype=like.dtype, device=like.device)
    s = torch.tensor(std[:dims], dtype=like.dtype, device=like.device).clamp_min(1e-6)
    return m, s


@ProcessorStepRegistry.register("chunk_delta_norm")
@dataclass
class ChunkDeltaNormStep(RelativeActionsProcessorStep):
    """把预计算的 delta chunk reshape 成 (B, K, D) 并做按维归一化。

    继承 `RelativeActionsProcessorStep` 有两个目的：
      1. 复用 `_last_state` 缓存（官方 `AbsoluteActionsProcessorStep` 会读取它）；
      2. 让 `policies/factory.py` 的 `_reconnect_relative_absolute_steps` 在加载
         checkpoint 时自动把后处理器接上。
    """

    chunk_size: int = 30
    action_dim: int = 10
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    diff_mask: list[bool] = field(default_factory=list)
    # 可选：把 observation.state 也做 z-score（pi0 式）。后处理缓存的是原始 state。
    normalize_state: bool = False
    state_mean: list[float] = field(default_factory=list)
    state_std: list[float] = field(default_factory=list)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE) if observation else None

        # 无论是否有 action，都缓存 state：推理时后处理器要靠它还原绝对位姿。
        # 必须在归一化之前缓存，否则 absolute = Δ + state 会用到归一化后的 state。
        if state is not None:
            self._last_state = state
            if self.normalize_state and self.state_mean and self.state_std:
                dims = min(len(self.state_mean), state.shape[-1])
                mean, std = _stats_tensors(self.state_mean, self.state_std, dims, state)
                normed_state = state.clone()
                normed_state[..., :dims] = (state[..., :dims] - mean) / std
                new_observation = dict(observation)
                new_observation[OBS_STATE] = normed_state
                transition = transition.copy()
                transition[TransitionKey.OBSERVATION] = new_observation

        if not self.enabled:
            return transition

        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition

        new_transition = transition.copy()
        new_transition[TransitionKey.ACTION] = self._normalize(action)
        return new_transition

    def _normalize(self, action: Tensor) -> Tensor:
        expected = self.chunk_size * self.action_dim
        if action.shape[-1] == expected:
            # (B, 300) / (B, 1, 300) -> (B, K, D)；多余的 singleton 时间维一并折叠
            action = action.reshape(-1, self.chunk_size, self.action_dim)

        dims = min(self.action_dim, action.shape[-1])
        if not self.mean or not self.std:
            return action

        mean, std = _stats_tensors(self.mean, self.std, dims, action)
        mask = torch.tensor(self.diff_mask[:dims], dtype=torch.bool, device=action.device)

        out = action.clone()
        normed = (action[..., :dims] - mean) / std
        out[..., :dims] = torch.where(mask, normed, action[..., :dims])
        return out

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "chunk_size": self.chunk_size,
                "action_dim": self.action_dim,
                "mean": self.mean,
                "std": self.std,
                "diff_mask": self.diff_mask,
                "normalize_state": self.normalize_state,
                "state_mean": self.state_mean,
                "state_std": self.state_std,
            }
        )
        return cfg


@ProcessorStepRegistry.register("chunk_delta_unnorm")
@dataclass
class ChunkDeltaUnnormStep(ProcessorStep):
    """把模型输出的归一化 delta 还原成物理量纲（只处理前 9 维）。"""

    enabled: bool = True
    action_dim: int = 10
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    diff_mask: list[bool] = field(default_factory=list)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if not self.enabled:
            return transition

        action = transition.get(TransitionKey.ACTION)
        if action is None or not self.mean or not self.std:
            return transition

        new_transition = transition.copy()
        new_transition[TransitionKey.ACTION] = self._unnormalize(action)
        return new_transition

    def _unnormalize(self, action: Tensor) -> Tensor:
        dims = min(self.action_dim, action.shape[-1])
        mean, std = _stats_tensors(self.mean, self.std, dims, action)
        mask = torch.tensor(self.diff_mask[:dims], dtype=torch.bool, device=action.device)

        out = action.clone()
        restored = action[..., :dims] * std + mean
        out[..., :dims] = torch.where(mask, restored, action[..., :dims])
        return out

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "action_dim": self.action_dim,
            "mean": self.mean,
            "std": self.std,
            "diff_mask": self.diff_mask,
        }

    def transform_features(self, features):
        return features
