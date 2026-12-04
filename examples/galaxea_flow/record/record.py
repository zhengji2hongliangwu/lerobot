#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Galaxea R1 Pro 数据采集入口（YAML 驱动）。

本脚本只负责读取 ``record.yaml``、构造配置对象，然后调用 LeRobot 官方的
``lerobot.scripts.lerobot_record.record()`` 完成采集循环，不复制录制逻辑。

用法（仓库根目录）::

    python examples/galaxea_flow/record/record.py
    python examples/galaxea_flow/record/record.py --root datasets/pick_demo --episodes 3
    python examples/galaxea_flow/record/record.py --resume
    python examples/galaxea_flow/record/record.py --task "pick up the cup" --no-display

录制按键：``→`` 保存本回合，``←`` 丢弃重录，``ESC`` 结束。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.robots.galaxea_r1pro import GalaxeaR1ProConfig
from lerobot.scripts.lerobot_record import RecordConfig, record
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.utils.import_utils import register_third_party_plugins


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve(path: str | Path | None, base: Path) -> Path | None:
    """相对路径按配置文件所在目录解析，绝对路径原样返回。"""
    if not path:
        return None
    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else (base / resolved).resolve()


def _build_teleop(cfg: dict | None) -> TeleoperatorConfig | None:
    if not cfg:
        return None
    params = dict(cfg)
    type_name = params.pop("type", None)
    if not type_name:
        raise ValueError("teleop 配置缺少 type 字段")
    try:
        teleop_cls = TeleoperatorConfig.get_choice_class(type_name)
    except Exception as exc:  # noqa: BLE001 - 未安装/未注册的遥操作器
        raise ValueError(
            f"未找到遥操作器类型 {type_name!r}。请先安装对应插件并确认已注册，"
            f"或在 record.yaml 中填写正确的 teleop.type。"
        ) from exc
    return teleop_cls(**params)


def _build_config(args: argparse.Namespace) -> RecordConfig:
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

    dataset_cfg = dict(cfg.get("dataset") or {})
    if args.root is not None:
        dataset_cfg["root"] = Path(args.root).expanduser()
    else:
        dataset_cfg["root"] = _resolve(dataset_cfg.get("root"), base)
    if args.repo_id is not None:
        dataset_cfg["repo_id"] = args.repo_id
    if args.task is not None:
        dataset_cfg["single_task"] = args.task
    if args.episodes is not None:
        dataset_cfg["num_episodes"] = args.episodes
    dataset = DatasetRecordConfig(**dataset_cfg)

    teleop = _build_teleop(cfg.get("teleop"))
    if teleop is None:
        raise SystemExit(
            "record.yaml 中 teleop 为空：Galaxea R1 Pro 没有内置 LeRobot 遥操作器。\n"
            "请先把遥操作设备注册为 TeleoperatorConfig，并在 record.yaml 的 teleop 段填写 type 与参数；\n"
            "或继续使用 Galaxea 原生采集后转换为 LeRobot v3.0（见 record/README.md）。"
        )

    display_cfg = cfg.get("display") or {}
    return RecordConfig(
        robot=robot,
        teleop=teleop,
        dataset=dataset,
        resume=args.resume,
        display_data=bool(display_cfg.get("display_data", True)) and not args.no_display,
        display_mode=str(display_cfg.get("display_mode", "rerun")),
        display_ip=display_cfg.get("display_ip"),
        display_port=display_cfg.get("display_port"),
        display_compressed_images=bool(display_cfg.get("display_compressed_images", False)),
        play_sounds=bool(display_cfg.get("play_sounds", True)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Galaxea R1 Pro 数据采集（LeRobot record 封装）")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("record.yaml"))
    parser.add_argument("--root", type=str, default=None, help="覆盖数据集根目录")
    parser.add_argument("--repo-id", type=str, default=None, help="覆盖 dataset.repo_id")
    parser.add_argument("--task", type=str, default=None, help="覆盖任务描述")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖录制回合数")
    parser.add_argument("--resume", action="store_true", help="续录已有数据集")
    parser.add_argument("--no-display", action="store_true", help="关闭实时可视化")
    args = parser.parse_args()

    register_third_party_plugins()
    cfg = _build_config(args)
    record(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
