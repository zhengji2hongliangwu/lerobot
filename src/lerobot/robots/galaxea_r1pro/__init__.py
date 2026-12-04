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

"""Galaxea R1 Pro（ROS 2）。

本目录自包含：SDK 核心在 ``sdk_*.py``，YAML 在 ``configs/``，不依赖外部包。
这里只导出配置，避免 ``import lerobot.robots`` 时强制导入 rclpy；设备类在
:func:`lerobot.robots.make_robot_from_config` 选中该机型时才按需导入。
"""

from .config_galaxea_r1pro import GalaxeaCameraInfo, GalaxeaR1ProConfig

__all__ = ["GalaxeaCameraInfo", "GalaxeaR1ProConfig"]
