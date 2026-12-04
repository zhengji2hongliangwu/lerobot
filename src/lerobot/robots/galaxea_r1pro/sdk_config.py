"""Galaxea R1 Pro 配置、接口常量与 YAML 加载。

一个 YAML 同时描述机器人、ROS 2 连接方式、话题、相机与关节映射；
本机/远程切换只改 ``ros.discovery_server``。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .sdk_transport import RosSettings

ARM_JOINT_COUNT = 7
ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"arm_joint{i}" for i in range(1, ARM_JOINT_COUNT + 1))
TORSO_JOINT_COUNT = 4

JOINT_STATE_MSG = "sensor_msgs/msg/JointState"
COMPRESSED_IMAGE_MSG = "sensor_msgs/msg/CompressedImage"
CAMERA_INFO_MSG = "sensor_msgs/msg/CameraInfo"

MAX_ARM_VELOCITY = (3.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0)
MAX_TORSO_VELOCITY = (1.5, 1.5, 1.5, 1.5)

_VALID_ARMS = ("left", "right", "both")


@dataclass(frozen=True)
class CameraSpec:
    name: str
    topic: str
    shape: tuple[int, int, int] | None
    codec: str
    decodable: bool
    note: str = ""
    camera_info_topic: str | None = None


CAMERAS: dict[str, CameraSpec] = {
    "wrist_left": CameraSpec(
        name="wrist_left",
        topic="/hdas/camera_wrist_left/color/image_raw/compressed",
        shape=(720, 1280, 3),
        codec="jpeg",
        decodable=True,
        note="腕部单目 1280x720@30，JPEG",
        camera_info_topic="/hdas/camera_wrist_left/color/camera_info",
    ),
    "wrist_right": CameraSpec(
        name="wrist_right",
        topic="/hdas/camera_wrist_right/color/image_raw/compressed",
        shape=(720, 1280, 3),
        codec="jpeg",
        decodable=True,
        note="腕部单目 1280x720@30，JPEG",
        camera_info_topic="/hdas/camera_wrist_right/color/camera_info",
    ),
    "head_left": CameraSpec(
        name="head_left",
        topic="/hdas/camera_head/left_raw/image_raw_color/compressed",
        shape=(1536, 1920, 3),
        codec="h264",
        decodable=True,
        note="头部 h264，需 PyAV（pip install av）",
        camera_info_topic="/calib/head_left/camera_info",
    ),
    "head_right": CameraSpec(
        name="head_right",
        topic="/hdas/camera_head/right_raw/image_raw_color/compressed",
        shape=(1536, 1920, 3),
        codec="h264",
        decodable=True,
        note="头部 h264，需 PyAV（pip install av）",
        camera_info_topic="/calib/head_right/camera_info",
    ),
}

DEFAULT_CAMERAS: tuple[str, ...] = ("wrist_right",)


def arm_feedback_topic(side: str) -> str:
    return f"/hdas/feedback_arm_{side}"


def gripper_feedback_topic(side: str) -> str:
    return f"/hdas/feedback_gripper_{side}"


def arm_target_topic(side: str) -> str:
    return f"/motion_target/target_joint_state_arm_{side}"


def gripper_target_topic(side: str) -> str:
    return f"/motion_target/target_position_gripper_{side}"


def torso_feedback_topic() -> str:
    return "/hdas/feedback_torso"


def torso_target_topic() -> str:
    return "/motion_target/target_joint_state_torso"


@dataclass
class GalaxeaR1ProSDKConfig:
    """R1 Pro SDK 配置。

    Args:
        arm: ``right`` / ``left`` / ``both``。
        cameras: 输出到观测的 JPEG 相机名。
        max_relative_target: 单步相对限幅（rad）；``None`` 关闭。
        gripper_max_step: 夹爪单步最大变化（0~100）。
        arm_velocity_limit: 关节目标速度（rad/s），按官方上限裁剪。
        decode_images: 是否解码 JPEG。
        topic_overrides: 接口名 -> 话题。
        ros: 发现服务地址、域、RMW 等。
        arm_joint_names / arm_position_indices: 逻辑关节名与 ``JointState.position`` 下标映射。
        gripper_name / gripper_position_index: 夹爪逻辑名与下标。
        state_keys: 可选，自定义 ``observation.state`` 的键集合与顺序；``None`` 表示
            使用 ``arm`` / ``legs`` / 夹爪推导出的全部键。动作空间不受影响。
    """

    arm: str = "right"
    cameras: tuple[str, ...] = DEFAULT_CAMERAS
    max_relative_target: float | Mapping[str, float] | None = 0.05
    gripper_max_step: float = 5.0
    arm_velocity_limit: float | Sequence[float] = 1.0
    gripper_velocity_limit: float = 50.0
    gripper_min: float = 0.0
    gripper_max: float = 100.0
    stale_timeout_s: float = 1.0
    connect_timeout_s: float = 5.0
    node_name: str = "robot_sdk_galaxea_r1pro"
    decode_images: bool = True
    topic_overrides: dict[str, str] = field(default_factory=dict)
    ros: RosSettings = field(default_factory=RosSettings)
    camera_sizes: dict[str, tuple[int, int]] = field(default_factory=dict)
    undistort_cameras: tuple[str, ...] = ()
    leg_joint_names: tuple[str, ...] = ()
    leg_position_indices: tuple[int, ...] = ()
    leg_velocity_limit: float = 1.0
    arm_joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    gripper_name: str = "gripper"
    arm_position_indices: tuple[int, ...] = tuple(range(ARM_JOINT_COUNT))
    gripper_position_index: int = 0
    state_keys: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.arm not in _VALID_ARMS:
            raise ValueError(f"arm 必须是 {_VALID_ARMS}，收到 {self.arm!r}")
        self.cameras = tuple(self.cameras)
        self.arm_joint_names = tuple(str(name) for name in self.arm_joint_names)
        self.arm_position_indices = tuple(int(index) for index in self.arm_position_indices)
        self.gripper_name = str(self.gripper_name)
        self.gripper_position_index = int(self.gripper_position_index)
        self.camera_sizes = {
            str(name): (int(size[0]), int(size[1])) for name, size in self.camera_sizes.items()
        }
        self.undistort_cameras = tuple(str(name) for name in self.undistort_cameras)
        self.leg_joint_names = tuple(str(name) for name in self.leg_joint_names)
        self.leg_position_indices = tuple(int(index) for index in self.leg_position_indices)
        if self.state_keys is not None:
            if isinstance(self.state_keys, str):
                raise ValueError("state_keys 必须是列表，不能是字符串")
            self.state_keys = tuple(str(key) for key in self.state_keys)
            if not self.state_keys:
                raise ValueError("state_keys 不能为空列表；不限制请设为 null")
            duplicates = sorted({key for key in self.state_keys if self.state_keys.count(key) > 1})
            if duplicates:
                raise ValueError(f"state_keys 不能重复：{duplicates}")

        if not isinstance(self.ros, RosSettings):
            raise TypeError(f"ros 必须是 RosSettings，收到 {type(self.ros).__name__}")

        if self.decode_images:
            unknown = [name for name in self.cameras if name not in CAMERAS]
            if unknown:
                raise ValueError(f"未知相机 {unknown}，可选：{sorted(CAMERAS)}")
            for name, (width, height) in self.camera_sizes.items():
                if name not in CAMERAS:
                    raise ValueError(f"camera_sizes 中未知相机 {name}，可选：{sorted(CAMERAS)}")
                if width <= 0 or height <= 0:
                    raise ValueError(f"相机 {name} 分辨率必须为正数，收到 {width}x{height}")
            unknown = [name for name in self.undistort_cameras if name not in CAMERAS]
            if unknown:
                raise ValueError(f"undistort_cameras 中未知相机 {unknown}，可选：{sorted(CAMERAS)}")

        if self.max_relative_target is not None and not isinstance(self.max_relative_target, Mapping):
            if float(self.max_relative_target) < 0:
                raise ValueError("max_relative_target 不能为负数")
        if isinstance(self.max_relative_target, Mapping):
            for key, value in self.max_relative_target.items():
                if float(value) < 0:
                    raise ValueError(f"max_relative_target[{key}] 不能为负数")

        if self.gripper_max_step <= 0:
            raise ValueError("gripper_max_step 必须为正数")
        if self.gripper_min >= self.gripper_max:
            raise ValueError("gripper_min 必须小于 gripper_max")
        if self.stale_timeout_s <= 0:
            raise ValueError("stale_timeout_s 必须为正数")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s 必须为正数")

        self._validate_joint_mapping()
        self._validate_leg_mapping()
        self._validate_velocity_limit()

    def _validate_joint_mapping(self) -> None:
        if len(self.arm_joint_names) != ARM_JOINT_COUNT:
            raise ValueError(
                f"arm_joint_names 需要 {ARM_JOINT_COUNT} 个名字，收到 {len(self.arm_joint_names)}"
            )
        if len(set(self.arm_joint_names)) != ARM_JOINT_COUNT:
            raise ValueError(f"arm_joint_names 不能重复：{self.arm_joint_names}")
        if any(not name for name in self.arm_joint_names):
            raise ValueError("arm_joint_names 不能包含空字符串")
        if len(self.arm_position_indices) != ARM_JOINT_COUNT:
            raise ValueError(
                f"arm_position_indices 需要 {ARM_JOINT_COUNT} 个下标，收到 {len(self.arm_position_indices)}"
            )
        if sorted(self.arm_position_indices) != list(range(ARM_JOINT_COUNT)):
            raise ValueError(
                f"arm_position_indices 必须是 0..{ARM_JOINT_COUNT - 1} 的排列，"
                f"收到 {self.arm_position_indices}"
            )
        if not self.gripper_name:
            raise ValueError("gripper_name 不能为空")
        if self.gripper_position_index < 0:
            raise ValueError("gripper_position_index 不能为负数")

    def _validate_leg_mapping(self) -> None:
        if bool(self.leg_joint_names) != bool(self.leg_position_indices):
            raise ValueError("leg_joint_names 与 leg_position_indices 必须同时提供或同时为空")
        if not self.leg_joint_names:
            return
        if len(self.leg_joint_names) != TORSO_JOINT_COUNT:
            raise ValueError(f"leg_joint_names 需要 {TORSO_JOINT_COUNT} 个名字，收到 {len(self.leg_joint_names)}")
        if len(set(self.leg_joint_names)) != TORSO_JOINT_COUNT:
            raise ValueError(f"leg_joint_names 不能重复：{self.leg_joint_names}")
        if sorted(self.leg_position_indices) != list(range(TORSO_JOINT_COUNT)):
            raise ValueError(
                f"leg_position_indices 必须是 0..{TORSO_JOINT_COUNT - 1} 的排列，"
                f"收到 {self.leg_position_indices}"
            )
        if self.leg_velocity_limit <= 0:
            raise ValueError("leg_velocity_limit 必须为正数")

    def _validate_velocity_limit(self) -> None:
        limit = self.arm_velocity_limit
        if isinstance(limit, Sequence) and not isinstance(limit, (str, bytes)):
            if len(limit) != ARM_JOINT_COUNT:
                raise ValueError(f"arm_velocity_limit 需要 {ARM_JOINT_COUNT} 个值，收到 {len(limit)}")
            if any(float(item) < 0 for item in limit):
                raise ValueError("arm_velocity_limit 不能包含负数")
        elif float(limit) < 0:
            raise ValueError("arm_velocity_limit 不能为负数")
        if self.gripper_velocity_limit <= 0:
            raise ValueError("gripper_velocity_limit 必须为正数")

    @property
    def sides(self) -> list[str]:
        return ["left", "right"] if self.arm == "both" else [self.arm]

    def topic(self, key: str, default: str) -> str:
        return self.topic_overrides.get(key, default)

    def camera_size(self, name: str) -> tuple[int, int]:
        """返回相机输出分辨率 ``(width, height)``。"""
        if name in self.camera_sizes:
            return self.camera_sizes[name]
        spec = CAMERAS[name]
        if spec.shape is None:
            raise ValueError(f"相机 {name} 没有原生分辨率，请在 YAML 中指定 width/height")
        return spec.shape[1], spec.shape[0]

    def image_shape(self, name: str) -> tuple[int, int, int]:
        """LeRobot 观测特征使用的 ``(height, width, 3)``。"""
        width, height = self.camera_size(name)
        return height, width, 3

    def arm_velocities(self) -> list[float]:
        """逻辑关节顺序的目标速度，按官方上限裁剪。"""
        limit = self.arm_velocity_limit
        if isinstance(limit, Sequence) and not isinstance(limit, (str, bytes)):
            values = [float(item) for item in limit]
            return [min(max(value, 0.0), cap) for value, cap in zip(values, MAX_ARM_VELOCITY)]
        value = float(limit)
        return [min(max(value, 0.0), cap) for cap in MAX_ARM_VELOCITY]

    def leg_velocities(self) -> list[float]:
        return [min(max(float(self.leg_velocity_limit), 0.0), cap) for cap in MAX_TORSO_VELOCITY]

    @property
    def has_legs(self) -> bool:
        return bool(self.leg_joint_names)

    @property
    def active_undistort_cameras(self) -> tuple[str, ...]:
        """实际输出且需要去畸变的相机。"""
        return tuple(name for name in self.undistort_cameras if name in self.cameras)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GalaxeaR1ProSDKConfig":
        loaded = load_robot_config(path)
        if not isinstance(loaded.config, cls):
            raise ValueError(f"{path} 不是 {cls.__name__} 的配置（robot.type={loaded.robot_type}）")
        return loaded.config


@dataclass
class LoadedRobotConfig:
    """YAML 加载结果。"""

    robot_type: str
    config: Any
    source: str = ""


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"YAML 段 {key!r} 必须是字典，收到 {type(value).__name__}")
    return value


def load_robot_config(path: str | Path) -> LoadedRobotConfig:
    """加载 YAML 并构造 ``GalaxeaR1ProSDKConfig``。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是字典：{path}")

    robot = _section(data, "robot")
    robot_type = str(robot.get("type") or data.get("robot_type") or "galaxea_r1pro")
    if robot_type != "galaxea_r1pro":
        raise NotImplementedError(f"暂不支持从 YAML 构造 {robot_type!r}")

    ros_data = dict(_section(data, "ros"))
    if "env" in ros_data:
        ros_data["extra_env"] = ros_data.pop("env")
    ros = RosSettings(**ros_data)

    interface = _section(data, "interface")
    joints = _section(interface, "joints")
    limits = _section(robot, "limits")
    timeouts = _section(robot, "timeouts")
    images = _section(robot, "images")
    state_cfg = _section(robot, "state")
    state_keys = state_cfg.get("keys")

    camera_topics: dict[str, str] = {}
    camera_sizes: dict[str, tuple[int, int]] = {}
    undistort_cameras: list[str] = []
    for name, value in _section(interface, "cameras").items():
        if isinstance(value, str):
            camera_topics[name] = value
        elif isinstance(value, dict):
            topic = value.get("topic") or (CAMERAS[name].topic if name in CAMERAS else None)
            if not topic:
                raise ValueError(f"相机 {name} 缺少 topic")
            camera_topics[name] = str(topic)
            if "width" in value or "height" in value:
                if "width" not in value or "height" not in value:
                    raise ValueError(f"相机 {name} 需要同时提供 width 和 height")
                camera_sizes[name] = (int(value["width"]), int(value["height"]))
            if value.get("undistort"):
                undistort_cameras.append(name)
        else:
            raise TypeError(f"相机 {name} 配置必须是字符串或字典，收到 {type(value).__name__}")

    topic_overrides = {
        str(key): str(value)
        for key, value in {
            **_section(interface, "topics"),
            **camera_topics,
        }.items()
    }

    cameras_value = robot.get("cameras", DEFAULT_CAMERAS)
    cameras = tuple(cameras_value) if cameras_value is not None else DEFAULT_CAMERAS
    indices = joints.get("arm_position_indices")
    if indices is None:
        indices = list(range(ARM_JOINT_COUNT))
    leg_names = list(joints.get("legs") or [])
    leg_indices = list(joints.get("leg_position_indices") or [])
    if leg_names and not leg_indices:
        leg_indices = list(range(len(leg_names)))

    config = GalaxeaR1ProSDKConfig(
        arm=str(robot.get("arm", "right")),
        cameras=cameras,
        max_relative_target=limits.get("max_relative_target", 0.05),
        gripper_max_step=float(limits.get("gripper_max_step", 5.0)),
        arm_velocity_limit=limits.get("arm_velocity_limit", 1.0),
        gripper_velocity_limit=float(limits.get("gripper_velocity_limit", 50.0)),
        gripper_min=float(limits.get("gripper_min", 0.0)),
        gripper_max=float(limits.get("gripper_max", 100.0)),
        stale_timeout_s=float(timeouts.get("stale", 1.0)),
        connect_timeout_s=float(timeouts.get("connect", 5.0)),
        node_name=str(robot.get("node_name", "robot_sdk_galaxea_r1pro")),
        decode_images=bool(images.get("decode", True)),
        topic_overrides=topic_overrides,
        ros=ros,
        camera_sizes=camera_sizes,
        undistort_cameras=tuple(undistort_cameras),
        leg_joint_names=tuple(leg_names),
        leg_position_indices=tuple(leg_indices),
        leg_velocity_limit=float(joints.get("leg_velocity_limit", 1.0)),
        arm_joint_names=tuple(joints.get("arm") or ARM_JOINT_NAMES),
        gripper_name=str(joints.get("gripper", "gripper")),
        arm_position_indices=tuple(indices),
        gripper_position_index=int(joints.get("gripper_position_index", 0)),
        state_keys=tuple(state_keys) if state_keys else None,
    )
    return LoadedRobotConfig(robot_type=robot_type, config=config, source=str(path))
