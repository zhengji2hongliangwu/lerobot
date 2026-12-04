#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Galaxea R1 Pro 实机推理入口（YAML 驱动）。

读取 ``infer.yaml``、构造机器人与策略配置，然后调用 LeRobot 官方的
``lerobot.scripts.lerobot_rollout.rollout()`` 执行闭环控制。

用法（仓库根目录）::

    python examples/galaxea_flow/infer/infer.py
    python examples/galaxea_flow/infer/infer.py --policy-path /path/to/pretrained_model
    python examples/galaxea_flow/infer/infer.py --task "pick up the cup" --duration 30
    python examples/galaxea_flow/infer/infer.py --device cpu --no-display

注意：
- 推理与训练的 fps、相机键必须一致；
- 首次上机建议把 ``robot.yaml`` 的 ``max_relative_target`` 调到 0.02~0.05。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from lerobot.configs import PreTrainedConfig
from lerobot.robots.galaxea_r1pro import GalaxeaR1ProConfig
from lerobot.rollout import BaseStrategyConfig, RolloutConfig, RolloutStrategyConfig
from lerobot.scripts.lerobot_rollout import rollout
from lerobot.utils.import_utils import register_third_party_plugins

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve(path: str | Path | None, base: Path) -> Path | None:
    if not path:
        return None
    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else (base / resolved).resolve()


def _resolve_policy_path(policy_path: str) -> str:
    """本地路径按仓库根目录解析；Hub repo id 保持原样。"""
    path = Path(policy_path).expanduser()
    repo_candidate = REPO_ROOT / path
    looks_local = (
        path.is_absolute()
        or policy_path.startswith(("examples/", "./", "../"))
        or path.exists()
        or repo_candidate.exists()
    )
    if not looks_local:
        return policy_path
    resolved = path if path.is_absolute() else repo_candidate
    return str(resolved.resolve())


def _build_config(args: argparse.Namespace) -> RolloutConfig:
    cfg = _load_yaml(args.config)
    base = args.config.resolve().parent

    robot_cfg = cfg.get("robot") or {}
    robot = GalaxeaR1ProConfig(
        config_path=str(_resolve(robot_cfg.get("config_path"), base))
        if robot_cfg.get("config_path")
        else None,
        arm=robot_cfg.get("arm"),
        image_streams=robot_cfg.get("image_streams"),
    )

    policy_cfg = cfg.get("policy") or {}
    policy_path = args.policy_path or policy_cfg.get("path")
    if not policy_path:
        raise SystemExit("infer.yaml 中未配置 policy.path，且未传 --policy-path")
    policy_path = _resolve_policy_path(str(policy_path))
    policy = PreTrainedConfig.from_pretrained(policy_path)
    policy.pretrained_path = policy_path

    strategy_name = str(cfg.get("strategy", "base"))
    if strategy_name == "base":
        strategy = BaseStrategyConfig()
    else:
        strategy = RolloutStrategyConfig.get_choice_class(strategy_name)()

    display_cfg = cfg.get("display") or {}
    return RolloutConfig(
        robot=robot,
        policy=policy,
        strategy=strategy,
        task=args.task if args.task is not None else str(cfg.get("task", "")),
        fps=args.fps if args.fps is not None else float(cfg.get("fps", 15)),
        duration=args.duration if args.duration is not None else float(cfg.get("duration", 60)),
        device=args.device if args.device is not None else cfg.get("device"),
        display_data=bool(display_cfg.get("display_data", True)) and not args.no_display,
        display_mode=str(display_cfg.get("display_mode", "rerun")),
        display_ip=display_cfg.get("display_ip"),
        display_port=display_cfg.get("display_port"),
        display_compressed_images=bool(display_cfg.get("display_compressed_images", False)),
        rename_map=dict(cfg.get("rename_map") or {}),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Galaxea R1 Pro 实机推理（LeRobot rollout 封装）")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("infer.yaml"))
    parser.add_argument("--policy-path", type=str, default=None, help="覆盖 policy.path")
    parser.add_argument("--task", type=str, default=None, help="覆盖任务指令")
    parser.add_argument("--fps", type=float, default=None, help="覆盖控制帧率")
    parser.add_argument("--duration", type=float, default=None, help="运行秒数，0=一直运行")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu")
    parser.add_argument("--no-display", action="store_true", help="关闭实时可视化")
    args = parser.parse_args()

    register_third_party_plugins()
    cfg = _build_config(args)
    rollout(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
