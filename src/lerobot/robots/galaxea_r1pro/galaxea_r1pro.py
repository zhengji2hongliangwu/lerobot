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

from ..robot import Robot
from .config_galaxea_r1pro import GalaxeaCameraInfo, GalaxeaR1ProConfig
from .sdk_robot import GalaxeaR1ProSDK


class GalaxeaR1Pro(Robot):
    """把本目录内的 R1 Pro SDK 接入 LeRobot。"""

    config_class = GalaxeaR1ProConfig
    name = "galaxea_r1pro"

    def __init__(self, config: GalaxeaR1ProConfig) -> None:
        super().__init__(config)
        self.config: GalaxeaR1ProConfig = config
        sdk_config = config.to_sdk_config()
        self._sdk = GalaxeaR1ProSDK(sdk_config)
        self.cameras = {}
        for name in sdk_config.cameras:
            width, height = sdk_config.camera_size(name)
            self.cameras[name] = GalaxeaCameraInfo(width=width, height=height)

    @property
    def observation_features(self) -> dict:
        return self._sdk.observation_features

    @property
    def action_features(self) -> dict:
        return self._sdk.action_features

    @property
    def is_connected(self) -> bool:
        return self._sdk.is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        return None

    def connect(self, calibrate: bool = True) -> None:
        self._sdk.connect()

    def configure(self) -> None:
        self._sdk.configure()

    def disconnect(self) -> None:
        self._sdk.disconnect()

    def get_observation(self) -> dict:
        return self._sdk.get_observation()

    def send_action(self, action: dict) -> dict:
        return self._sdk.send_action(action)

    @property
    def sdk(self) -> GalaxeaR1ProSDK:
        return self._sdk
