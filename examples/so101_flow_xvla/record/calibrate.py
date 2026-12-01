#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SO-101 标定校准程序

读取 config.yaml，依次对 Leader 主控臂和 Follower 从动臂进行标定。
标定过程中按屏幕提示操作（移动关节到极限位置）。

用法：
    python calibrate.py                      # 标定 leader + follower
    python calibrate.py --device leader      # 仅标定 leader
    python calibrate.py --device follower    # 仅标定 follower
"""

import argparse
import sys
from pathlib import Path

import yaml

# lerobot 导入
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


def load_config(config_path: Path | None = None) -> dict:
    """读取 config.yaml 配置文件"""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_leader_config(cfg: dict) -> SOLeaderTeleopConfig:
    """从配置字典构造 Leader 配置对象"""
    leader = cfg["leader"]
    return SOLeaderTeleopConfig(
        port=leader["port"],
        id=leader.get("id"),
        use_degrees=leader.get("use_degrees", True),
        num_read_retries=leader.get("num_read_retries", 2),
    )


def build_camera_configs(cameras_cfg: dict) -> dict[str, OpenCVCameraConfig]:
    """从配置字典构造摄像头配置字典"""
    cameras = {}
    for name, cam in cameras_cfg.items():
        cameras[name] = OpenCVCameraConfig(
            index_or_path=cam["index_or_path"],
            fps=cam["fps"],
            width=cam["width"],
            height=cam["height"],
            color_mode=cam.get("color_mode", "rgb"),
            rotation=cam.get("rotation", 0),
            warmup_s=cam.get("warmup_s", 1),
            fourcc=cam.get("fourcc"),
        )
    return cameras


def build_follower_config(cfg: dict) -> SOFollowerRobotConfig:
    """从配置字典构造 Follower 配置对象"""
    follower = cfg["follower"]
    cameras = build_camera_configs(cfg.get("cameras", {}))
    return SOFollowerRobotConfig(
        port=follower["port"],
        id=follower.get("id"),
        cameras=cameras,
        disable_torque_on_disconnect=follower.get("disable_torque_on_disconnect", True),
        use_degrees=follower.get("use_degrees", True),
        num_read_retries=follower.get("num_read_retries", 2),
        max_relative_target=follower.get("max_relative_target"),
        position_p_coefficient=follower.get("position_p_coefficient", 16),
        position_i_coefficient=follower.get("position_i_coefficient", 0),
        position_d_coefficient=follower.get("position_d_coefficient", 32),
    )


def calibrate_leader(cfg: dict):
    """标定 Leader 主控臂"""
    print("\n" + "=" * 60)
    print("  开始标定 Leader 主控臂")
    print("=" * 60)
    leader_cfg = build_leader_config(cfg)
    print(f"  类型: {leader_cfg.type}")
    print(f"  端口: {leader_cfg.port}")
    print(f"  ID:   {leader_cfg.id}")
    print("=" * 60 + "\n")

    device = make_teleoperator_from_config(leader_cfg)
    device.connect(calibrate=False)
    try:
        device.calibrate()
    finally:
        device.disconnect()
    print("\n[完成] Leader 主控臂标定完成。")


def calibrate_follower(cfg: dict):
    """标定 Follower 从动臂"""
    print("\n" + "=" * 60)
    print("  开始标定 Follower 从动臂")
    print("=" * 60)
    follower_cfg = build_follower_config(cfg)
    print(f"  类型: {follower_cfg.type}")
    print(f"  端口: {follower_cfg.port}")
    print(f"  ID:   {follower_cfg.id}")
    cam_names = list(follower_cfg.cameras.keys())
    print(f"  摄像头: {cam_names}")
    print("=" * 60 + "\n")

    device = make_robot_from_config(follower_cfg)
    device.connect(calibrate=False)
    try:
        device.calibrate()
    finally:
        device.disconnect()
    print("\n[完成] Follower 从动臂标定完成。")


def main():
    parser = argparse.ArgumentParser(description="SO-101 标定校准程序")
    parser.add_argument(
        "--device",
        choices=["leader", "follower", "all"],
        default="all",
        help="标定哪个设备（默认 all）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径（默认同目录下 config.yaml）",
    )
    args = parser.parse_args()

    register_third_party_plugins()
    init_logging()

    config_path = Path(args.config) if args.config else None
    cfg = load_config(config_path)

    if args.device in ("leader", "all"):
        calibrate_leader(cfg)

    if args.device in ("follower", "all"):
        calibrate_follower(cfg)

    print("\n" + "=" * 60)
    print("  全部标定完成！")
    print("  标定文件已保存到 calibration 目录")
    print("  可运行 record.py 开始数据采集")
    print("=" * 60)


if __name__ == "__main__":
    main()
