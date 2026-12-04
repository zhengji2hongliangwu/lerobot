"""SDK 统一异常类型。

所有异常都继承 :class:`RobotSDKError`，便于上层（LeRobot / 录制脚本）
一次性捕获并给出可读提示。
"""

from __future__ import annotations


class RobotSDKError(Exception):
    """SDK 异常基类。"""


class TransportUnavailableError(RobotSDKError):
    """运行时缺少所需传输层（例如未安装 / 未 source ROS 2）。"""


class NotConnectedError(RobotSDKError):
    """在未连接状态下调用了需要连接的方法。"""


class AlreadyConnectedError(RobotSDKError):
    """重复连接。"""


class ConnectTimeoutError(RobotSDKError):
    """等待首帧 / 连接超时。"""


class StaleObservationError(RobotSDKError):
    """观测数据超过允许的陈旧阈值。"""


class ActionValidationError(RobotSDKError):
    """动作字典不合法（缺键、多键、非数值、NaN/Inf 等）。"""


class UnsupportedOperationError(RobotSDKError):
    """当前机器人 / 配置不支持该操作。"""
