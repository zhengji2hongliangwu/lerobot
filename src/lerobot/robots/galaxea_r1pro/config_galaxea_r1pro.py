#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import RobotConfig

if TYPE_CHECKING:
    from .sdk_config import GalaxeaR1ProSDKConfig

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "galaxea_r1pro.yaml"


@dataclass(frozen=True)
class GalaxeaCameraInfo:
    """``Robot.cameras`` 用的相机元数据；图像由 SDK 经 ROS 2 获取。"""

    width: int
    height: int
    fps: int = 30


@RobotConfig.register_subclass("galaxea_r1pro")
@dataclass(kw_only=True)
class GalaxeaR1ProConfig(RobotConfig):
    """Galaxea R1 Pro 配置。

    ROS 2 地址、话题、关节映射和相机分辨率全部由 SDK 的 YAML 定义；
    本机/远程切换只需改 YAML 里的 ``ros.discovery_server``。

    Args:
        config_path: SDK YAML 路径；为空时使用本目录 ``configs/galaxea_r1pro.yaml``。
        arm: 覆盖 YAML 中的控制侧（``right`` / ``left`` / ``both``）。
        image_streams: 覆盖 YAML 中的输出相机列表，例如 ``["wrist_right", "head_left"]``。
    """

    config_path: str | None = None
    arm: str | None = None
    image_streams: list[str] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.to_sdk_config()  # 提前校验 YAML 与覆盖项

    def resolved_config_path(self) -> Path:
        path = Path(self.config_path).expanduser() if self.config_path else DEFAULT_CONFIG_PATH
        if not path.is_file():
            raise FileNotFoundError(f"找不到 Galaxea 配置文件：{path}")
        return path

    def to_sdk_config(self) -> "GalaxeaR1ProSDKConfig":
        from .sdk_config import GalaxeaR1ProSDKConfig

        config = GalaxeaR1ProSDKConfig.from_yaml(self.resolved_config_path())
        overrides: dict = {}
        if self.arm is not None:
            overrides["arm"] = self.arm
        if self.image_streams is not None:
            overrides["cameras"] = tuple(self.image_streams)
        return replace(config, **overrides) if overrides else config
