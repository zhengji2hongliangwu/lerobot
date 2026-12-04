"""Galaxea R1 Pro SDK 实现。

数据流
------
观测::

    /hdas/feedback_arm_{side}      sensor_msgs/JointState   ~200 Hz
    /hdas/feedback_gripper_{side}  sensor_msgs/JointState   ~200 Hz
    /hdas/camera_wrist_*/.../compressed  JPEG               ~30 Hz

动作::

    /motion_target/target_joint_state_arm_{side}     sensor_msgs/JointState
    /motion_target/target_position_gripper_{side}    sensor_msgs/JointState

设计要点
--------
* 只使用官方应用层接口 ``/motion_target/*``；``/motion_control/*`` 由 moca 独占。
* 回调只做拷贝与计数，图像解码在回调线程（MultiThreadedExecutor）中完成，
  不影响 200 Hz 关节反馈。
* 所有缓存读写由 ``RLock`` 保护；``Condition`` 用于等待首帧。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .sdk_config import (
    ARM_JOINT_COUNT,
    CAMERA_INFO_MSG,
    CAMERAS,
    COMPRESSED_IMAGE_MSG,
    JOINT_STATE_MSG,
    MAX_ARM_VELOCITY,
    TORSO_JOINT_COUNT,
    GalaxeaR1ProSDKConfig,
    arm_feedback_topic,
    arm_target_topic,
    gripper_feedback_topic,
    gripper_target_topic,
    torso_feedback_topic,
    torso_target_topic,
)
from .sdk_errors import (
    ActionValidationError,
    ConnectTimeoutError,
    NotConnectedError,
    RobotSDKError,
    StaleObservationError,
    TransportUnavailableError,
)
from .sdk_transport import stamp_to_ns

logger = logging.getLogger(__name__)

RobotAction = dict[str, Any]
RobotObservation = dict[str, Any]


# ---------------------------------------------------------------------- 安全校验
def ensure_finite(name: str, value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 不是数值：{value!r}") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} 不是有限值：{value!r}")
    return number


def ensure_finite_mapping(values: Mapping[str, object]) -> dict[str, float]:
    return {key: ensure_finite(key, value) for key, value in values.items()}


def clip_relative(
    goal: Mapping[str, float],
    present: Mapping[str, float],
    cap: float | Mapping[str, float] | None,
    fallback_cap: Mapping[str, float] | None = None,
) -> dict[str, float]:
    if cap is None:
        return dict(goal)
    if isinstance(cap, Mapping):
        caps = {key: float(cap[key]) for key in goal}
    else:
        caps = {key: float(cap) for key in goal}
        if fallback_cap:
            caps.update({key: float(fallback_cap[key]) for key in goal if key in fallback_cap})

    result: dict[str, float] = {}
    for key, target in goal.items():
        if key not in present:
            raise KeyError(f"缺少当前状态 {key}")
        limit = caps[key]
        if limit < 0:
            raise ValueError(f"{key} 的限幅不能为负数：{limit}")
        diff = float(target) - float(present[key])
        diff = min(max(diff, -limit), limit)
        result[key] = float(present[key]) + diff
    return result


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError(f"非法区间：[{low}, {high}]")
    return min(max(float(value), low), high)


# ---------------------------------------------------------------------- 指标
class RateMeter:
    """滑动窗口频率计。"""

    def __init__(self, window_s: float = 2.0) -> None:
        self._window_ns = int(window_s * 1e9)
        self._times: deque[int] = deque()

    def tick(self, now_ns: int) -> None:
        self._times.append(now_ns)
        self._prune(now_ns)

    def _prune(self, now_ns: int) -> None:
        limit = now_ns - self._window_ns
        while self._times and self._times[0] < limit:
            self._times.popleft()

    def rate(self, now_ns: int) -> float:
        self._prune(now_ns)
        if len(self._times) < 2:
            return 0.0
        span = (self._times[-1] - self._times[0]) / 1e9
        return (len(self._times) - 1) / span if span > 0 else 0.0


def _summarize_seconds(samples_s: Sequence[float]) -> dict[str, float | int]:
    values = np.asarray(list(samples_s), dtype=np.float64) * 1e3
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(values.max()),
    }


class GalaxeaR1ProSDK:
    """Galaxea R1 Pro 的框架无关 SDK。"""

    name = "galaxea_r1pro"

    def __init__(
        self,
        config: GalaxeaR1ProSDKConfig | None = None,
        transport: Any | None = None,
    ) -> None:
        self.config = config or GalaxeaR1ProSDKConfig()
        self._transport = transport
        self._owns_transport = transport is None

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self._state: dict[str, float] = {}
        self._state_recv_mono: dict[str, int] = {}
        self._state_stamp: dict[str, int] = {}
        self._state_error: dict[str, str] = {}
        self._image: dict[str, np.ndarray] = {}
        self._image_recv_mono: dict[str, int] = {}
        self._image_stamp: dict[str, int] = {}
        self._image_error: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self._meters: dict[str, RateMeter] = {}
        self._stream_topics: dict[str, str] = {}
        self._stream_last_mono: dict[str, int] = {}
        self._stream_stamp: dict[str, int] = {}

        self._pubs: dict[str, Any] = {}
        self._subs: list[Any] = []
        self._msg_joint: type | None = None
        self._msg_image: type | None = None
        self._cv2: Any = None
        self._av: Any = None
        self._h264_decoders: dict[str, Any] = {}
        self._pending: dict[str, tuple[bytes, int, int]] = {}
        self._image_seq: dict[str, int] = {}
        self._decode_threads: list[threading.Thread] = []
        self._worker_cond = threading.Condition(self._lock)
        self._stop_workers = threading.Event()
        self._connected = False

        self._obs_times: deque[float] = deque(maxlen=1000)
        self._action_times: deque[float] = deque(maxlen=1000)
        self._decode_times: deque[float] = deque(maxlen=500)

        self._state_keys: tuple[str, ...] = tuple(self._build_state_features())
        self._obs_state_keys: tuple[str, ...] = self._resolve_state_keys(
            self._state_keys, self.config.state_keys
        )
        self._gripper_keys: tuple[str, ...] = tuple(
            f"{side}_{self.config.gripper_name}.pos" for side in self.config.sides
        )
        self._leg_keys: tuple[str, ...] = tuple(
            f"{name}.pos" for name in self.config.leg_joint_names
        )
        self._camera_info: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}
        self._camera_info_mono: dict[str, int] = {}
        self._undistort_maps: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int]]] = {}
        self._obs_features: dict[str, type | tuple] = self._build_observation_features()
        self._act_features: dict[str, type | tuple] = {key: float for key in self._state_keys}

        self._validate_config_against_robot()

    # ------------------------------------------------------------------ 能力描述
    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return dict(self._obs_features)

    @property
    def action_features(self) -> dict[str, type | tuple]:
        return dict(self._act_features)

    def _build_state_features(self) -> list[str]:
        keys: list[str] = []
        for side in self.config.sides:
            keys.extend(f"{side}_{joint}.pos" for joint in self.config.arm_joint_names)
            keys.append(f"{side}_{self.config.gripper_name}.pos")
        keys.extend(f"{name}.pos" for name in self.config.leg_joint_names)
        return keys

    def _build_observation_features(self) -> dict[str, type | tuple]:
        features: dict[str, type | tuple] = {key: float for key in self._obs_state_keys}
        if self.config.decode_images:
            for name in self.config.cameras:
                features[name] = self.config.image_shape(name)
        return features

    @staticmethod
    def _resolve_state_keys(available: Sequence[str], requested: Sequence[str] | None) -> tuple[str, ...]:
        """按配置挑选 ``observation.state`` 的键；``None`` 表示全部键。"""
        if requested is None:
            return tuple(available)
        unknown = [key for key in requested if key not in available]
        if unknown:
            raise ValueError(
                f"state.keys 包含当前机器人不存在的键：{unknown}。"
                f"可用键（由 arm / legs / 夹爪配置决定）：{list(available)}"
            )
        return tuple(requested)

    def _validate_config_against_robot(self) -> None:
        if not self.config.sides:
            raise ValueError("至少需要一侧手臂")
        if not self.config.decode_images and self.config.cameras:
            logger.warning("decode_images=False：cameras 配置被忽略，观测中不包含图像")

    # ------------------------------------------------------------------ 生命周期
    @property
    def is_connected(self) -> bool:
        transport_ok = self._transport is not None and getattr(self._transport, "is_running", True)
        return self._connected and transport_ok

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            return

        if self._transport is None:
            from .sdk_transport import Ros2Transport

            self._transport = Ros2Transport(self.config.node_name, settings=self.config.ros)
        assert self._transport is not None
        self._transport.start()

        try:
            self._msg_joint = self._transport.msg_type(JOINT_STATE_MSG)
            for side in self.config.sides:
                self._subscribe(
                    f"{side}_arm",
                    self.config.topic(f"{side}_arm", arm_feedback_topic(side)),
                    JOINT_STATE_MSG,
                    lambda msg, side=side: self._on_arm(side, msg),
                )
                self._subscribe(
                    f"{side}_gripper",
                    self.config.topic(f"{side}_gripper", gripper_feedback_topic(side)),
                    JOINT_STATE_MSG,
                    lambda msg, side=side: self._on_gripper(side, msg),
                )

            if self.config.has_legs:
                self._subscribe("legs", self.config.topic("torso", torso_feedback_topic()), JOINT_STATE_MSG, self._on_legs)

            if self.config.decode_images:
                self._setup_images()

            for side in self.config.sides:
                self._pubs[f"arm_{side}"] = self._transport.advertise(
                    self.config.topic(f"{side}_arm_target", arm_target_topic(side)),
                    JOINT_STATE_MSG,
                    10,
                )
                self._pubs[f"gripper_{side}"] = self._transport.advertise(
                    self.config.topic(f"{side}_gripper_target", gripper_target_topic(side)),
                    JOINT_STATE_MSG,
                    10,
                )
            if self.config.has_legs:
                self._pubs["legs"] = self._transport.advertise(
                    self.config.topic("torso_target", torso_target_topic()),
                    JOINT_STATE_MSG,
                    10,
                )

            self._wait_first_frames(self.config.connect_timeout_s)
            self._connected = True
            self.configure()
        except Exception:
            self._teardown()
            raise

    def _setup_images(self) -> None:
        assert self._transport is not None
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise TransportUnavailableError(
                "需要 opencv-python 解码 JPEG 图像；或设置 decode_images=False 仅使用本体感受"
            ) from exc
        self._cv2 = cv2
        if any(CAMERAS[name].codec == "h264" for name in self.config.cameras):
            try:
                import av
            except ImportError as exc:
                raise TransportUnavailableError(
                    "头部相机是 h264，需要 PyAV 解码：pip install av（或 pip install 'robot-sdk-lerobot[h264]'）"
                ) from exc
            self._av = av
            for name in self.config.cameras:
                if CAMERAS[name].codec == "h264":
                    self._h264_decoders[name] = av.CodecContext.create("h264", "r")
        self._msg_image = self._transport.msg_type(COMPRESSED_IMAGE_MSG)
        self._stop_workers.clear()

        # 去畸变需要先拿到内参与畸变系数（约 1 Hz 发布），再开始消费图像
        if self.config.active_undistort_cameras:
            for name in self.config.active_undistort_cameras:
                info_topic = CAMERAS[name].camera_info_topic
                if info_topic is None:
                    raise ValueError(f"相机 {name} 没有标定话题，无法去畸变")
                info_topic = self.config.topic(f"{name}_camera_info", info_topic)
                sub = self._transport.subscribe(
                    info_topic, CAMERA_INFO_MSG, lambda msg, name=name: self._on_camera_info(name, msg), "sensor_data"
                )
                self._subs.append(sub)

        for name in self.config.cameras:
            self._image_seq[name] = 0
            thread = threading.Thread(
                target=self._image_worker,
                args=(name,),
                name=f"{self.config.node_name}-img-{name}",
                daemon=True,
            )
            thread.start()
            self._decode_threads.append(thread)
        for name in self.config.cameras:
            topic = self.config.topic(name, CAMERAS[name].topic)
            self._subscribe(name, topic, COMPRESSED_IMAGE_MSG, lambda msg, name=name: self._on_image(name, msg))

    def _subscribe(self, stream: str, topic: str, msg_type: str, callback) -> None:
        assert self._transport is not None
        sub = self._transport.subscribe(topic, msg_type, callback, "sensor_data")
        self._subs.append(sub)
        self._stream_topics[stream] = topic
        self._meters.setdefault(stream, RateMeter(window_s=2.0))

    def _teardown(self) -> None:
        self._connected = False
        self._stop_workers.set()
        with self._worker_cond:
            self._worker_cond.notify_all()
        for thread in self._decode_threads:
            if thread.is_alive():
                thread.join(timeout=2.0)
        self._decode_threads.clear()
        with self._lock:
            self._subs.clear()
            self._pubs.clear()
            self._pending.clear()
            self._camera_info.clear()
            self._camera_info_mono.clear()
            self._undistort_maps.clear()
        if self._owns_transport and self._transport is not None:
            try:
                self._transport.stop()
            finally:
                self._transport = None

    def configure(self) -> None:
        missing = [key for key in self._obs_features if not self._has(key)]
        if missing:
            raise ConnectTimeoutError(f"观测缺失：{missing}")
        if self._transport is None or not self._transport.is_running:
            raise NotConnectedError("传输已停止")

    def disconnect(self) -> None:
        self._teardown()

    def __enter__(self) -> "GalaxeaR1ProSDK":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.disconnect()

    # ------------------------------------------------------------------ 回调
    def _mark(self, stream: str, now_mono: int, stamp: int) -> None:
        self._counters[stream] = self._counters.get(stream, 0) + 1
        self._meters.setdefault(stream, RateMeter(window_s=2.0)).tick(now_mono)
        self._stream_last_mono[stream] = now_mono
        self._stream_stamp[stream] = stamp

    def _on_arm(self, side: str, msg: Any) -> None:
        positions = list(getattr(msg, "position", ()))
        indices = self.config.arm_position_indices
        required = max(indices) + 1
        if len(positions) < required:
            with self._lock:
                self._state_error[f"{side}_arm"] = (
                    f"关节数不足：{len(positions)}，映射需要至少 {required}"
                )
            return
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        stamp = stamp_to_ns(msg)
        with self._cond:
            for logical_index, source_index in enumerate(indices):
                key = f"{side}_{self.config.arm_joint_names[logical_index]}.pos"
                self._state[key] = float(positions[source_index])
                self._state_recv_mono[key] = now_mono
                self._state_stamp[key] = stamp
            self._state_error.pop(f"{side}_arm", None)
            self._mark(f"{side}_arm", now_mono, stamp)
            self._cond.notify_all()

    def _on_gripper(self, side: str, msg: Any) -> None:
        positions = list(getattr(msg, "position", ()))
        index = self.config.gripper_position_index
        if len(positions) <= index:
            with self._lock:
                self._state_error[f"{side}_gripper"] = (
                    f"夹爪反馈缺少下标 {index}（长度 {len(positions)}）"
                )
            return
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        key = f"{side}_{self.config.gripper_name}.pos"
        with self._cond:
            self._state[key] = float(positions[index])
            self._state_recv_mono[key] = now_mono
            self._state_stamp[key] = stamp_to_ns(msg)
            self._state_error.pop(f"{side}_gripper", None)
            self._mark(f"{side}_gripper", now_mono, self._state_stamp[key])
            self._cond.notify_all()

    def _on_legs(self, msg: Any) -> None:
        positions = list(getattr(msg, "position", ()))
        indices = self.config.leg_position_indices
        required = max(indices) + 1
        if len(positions) < required:
            with self._lock:
                self._state_error["legs"] = f"腿部反馈关节数不足：{len(positions)}，映射需要至少 {required}"
            return
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        stamp = stamp_to_ns(msg)
        with self._cond:
            for logical_index, source_index in enumerate(indices):
                key = f"{self.config.leg_joint_names[logical_index]}.pos"
                self._state[key] = float(positions[source_index])
                self._state_recv_mono[key] = now_mono
                self._state_stamp[key] = stamp
            self._state_error.pop("legs", None)
            self._mark("legs", now_mono, stamp)
            self._cond.notify_all()

    def _on_camera_info(self, name: str, msg: Any) -> None:
        try:
            k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
            d = np.asarray(msg.d, dtype=np.float64)
        except Exception as exc:  # pragma: no cover - 消息损坏
            with self._lock:
                self._image_error[name] = f"camera_info 解析失败：{exc}"
            return
        if d.size == 0:
            return
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        with self._lock:
            self._camera_info[name] = (k, d, int(getattr(msg, "width", 0)), int(getattr(msg, "height", 0)))
            self._camera_info_mono[name] = now_mono

    def _on_image(self, name: str, msg: Any) -> None:
        """回调只入队最新一帧，解码放到每路独立线程，避免四路互相饿死。"""
        if self._cv2 is None:
            return
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        stamp = stamp_to_ns(msg)
        with self._worker_cond:
            self._pending[name] = (bytes(msg.data), now_mono, stamp)
            self._image_seq[name] = self._image_seq.get(name, 0) + 1
            self._mark(name, now_mono, stamp)
            self._worker_cond.notify_all()

    def _image_worker(self, name: str) -> None:
        last_seq = 0  # _setup_images 已把序号初始化为 0
        while not self._stop_workers.is_set():
            with self._worker_cond:
                while self._image_seq.get(name, 0) == last_seq and not self._stop_workers.is_set():
                    self._worker_cond.wait(timeout=0.2)
                if self._stop_workers.is_set():
                    return
                last_seq = self._image_seq[name]
                data, now_mono, stamp = self._pending[name]

            started = time.perf_counter()
            try:
                rgb = self._decode_frame(name, data)
                if rgb is None:
                    continue
                width, height = self.config.camera_size(name)
                if (rgb.shape[1], rgb.shape[0]) != (width, height):
                    interpolation = (
                        self._cv2.INTER_AREA if width <= rgb.shape[1] else self._cv2.INTER_LINEAR
                    )
                    rgb = self._cv2.resize(rgb, (width, height), interpolation=interpolation)
                if name in self.config.active_undistort_cameras:
                    rgb = self._undistort(name, rgb)
            except Exception as exc:  # pragma: no cover - 缩放/处理异常
                with self._lock:
                    self._image_error[name] = f"处理异常：{exc}"
                continue
            elapsed = time.perf_counter() - started
            expected = self.config.image_shape(name)
            with self._cond:
                if tuple(rgb.shape) != tuple(expected):
                    self._image_error[name] = f"图像尺寸 {rgb.shape} != 期望 {expected}"
                else:
                    self._image[name] = rgb
                    self._image_recv_mono[name] = now_mono
                    self._image_stamp[name] = stamp
                    self._image_error.pop(name, None)
                    self._decode_times.append(elapsed)
                    self._cond.notify_all()

    def _undistort(self, name: str, rgb: np.ndarray) -> np.ndarray:
        with self._lock:
            calibration = self._camera_info.get(name)
        if calibration is None:
            return rgb
        k, d, width, height = calibration
        width = width or rgb.shape[1]
        height = height or rgb.shape[0]
        size = (rgb.shape[1], rgb.shape[0])
        cached = self._undistort_maps.get(name)
        if cached is None or cached[2] != size:
            if size != (width, height):
                # 先缩放再去畸变：按输出分辨率缩放内参，成本低很多
                k = k.copy()
                k[0, 0] *= size[0] / width
                k[0, 2] *= size[0] / width
                k[1, 1] *= size[1] / height
                k[1, 2] *= size[1] / height
            map1, map2 = self._cv2.initUndistortRectifyMap(
                k, d, None, k, size, self._cv2.CV_16SC2
            )
            cached = (map1, map2, size)
            self._undistort_maps[name] = cached
        return self._cv2.remap(rgb, cached[0], cached[1], self._cv2.INTER_LINEAR)

    def _decode_frame(self, name: str, data: bytes) -> np.ndarray | None:
        codec = CAMERAS[name].codec
        try:
            if codec == "jpeg":
                bgr = self._cv2.imdecode(np.frombuffer(data, dtype=np.uint8), self._cv2.IMREAD_COLOR)
                if bgr is None:
                    with self._lock:
                        self._image_error[name] = "imdecode 返回 None（非 JPEG 或数据损坏）"
                    return None
                return self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
            return self._decode_h264(name, data)
        except Exception as exc:  # pragma: no cover - 解码异常
            with self._lock:
                self._image_error[name] = f"解码异常：{exc}"
            return None

    def _decode_h264(self, name: str, data: bytes) -> np.ndarray | None:
        decoder = self._h264_decoders.get(name)
        if decoder is None:
            return None
        latest = None
        try:
            for packet in decoder.parse(data):
                for frame in decoder.decode(packet):
                    latest = frame.to_ndarray(format="rgb24")
        except Exception as exc:
            with self._lock:
                self._image_error[name] = f"h264 解码：{exc}"
        return latest

    # ------------------------------------------------------------------ 等待
    def _has(self, key: str) -> bool:
        return key in self._state or key in self._image

    def _wait_first_frames(self, timeout_s: float) -> None:
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while True:
                missing = [key for key in self._obs_features if not self._has(key)]
                if self.config.decode_images:
                    for name in self.config.active_undistort_cameras:
                        if name not in self._camera_info:
                            missing.append(f"{name}.camera_info")
                        elif self._image_recv_mono.get(name, 0) < self._camera_info_mono.get(name, 0):
                            missing.append(f"{name}.undistorted")
                if not missing:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    hints = []
                    if self._state_error:
                        hints.append(f"状态错误={self._state_error}")
                    if self._image_error:
                        hints.append(f"图像错误={self._image_error}")
                    raise ConnectTimeoutError(
                        "等待首帧超时，缺少 "
                        f"{missing}。请确认 SDK 已启动、话题存在且 ROS 域/发现服务一致。"
                        + (f"（{'; '.join(hints)}）" if hints else "")
                    )
                self._cond.wait(timeout=min(remaining, 0.1))

    # ------------------------------------------------------------------ 观测
    def get_observation(self) -> RobotObservation:
        if not self.is_connected:
            raise NotConnectedError("未连接：请先调用 connect()")
        started = time.perf_counter()
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        limit_ns = int(self.config.stale_timeout_s * 1e9)
        obs: RobotObservation = {}
        with self._lock:
            for key in self._obs_state_keys:
                if key not in self._state:
                    raise StaleObservationError(f"缺少观测 {key}（尚未收到反馈）")
                age = now_mono - self._state_recv_mono.get(key, 0)
                if age > limit_ns:
                    raise StaleObservationError(
                        f"观测 {key} 已过期 {age / 1e9:.3f}s（阈值 {self.config.stale_timeout_s}s）"
                    )
                obs[key] = self._state[key]
            if self.config.decode_images:
                for name in self.config.cameras:
                    if name not in self._image:
                        raise StaleObservationError(f"缺少图像 {name}")
                    age = now_mono - self._image_recv_mono.get(name, 0)
                    if age > limit_ns:
                        raise StaleObservationError(
                            f"图像 {name} 已过期 {age / 1e9:.3f}s（阈值 {self.config.stale_timeout_s}s）"
                        )
                    obs[name] = np.array(self._image[name], copy=True)
        self._obs_times.append(time.perf_counter() - started)
        return obs

    # ------------------------------------------------------------------ 动作
    def _snapshot_present(self, keys: Sequence[str]) -> dict[str, float]:
        with self._lock:
            present = {}
            missing = []
            for key in keys:
                if key in self._state:
                    present[key] = self._state[key]
                else:
                    missing.append(key)
        if missing:
            raise ActionValidationError(f"缺少当前状态 {missing}，请先等待反馈")
        return present

    def _normalize_action(self, action: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(action, Mapping):
            raise ActionValidationError(f"action 必须是 dict，收到 {type(action).__name__}")
        expected = set(self._state_keys)
        values: dict[str, Any] = {}
        extra: list[str] = []
        for key, value in action.items():
            normalized = key if key.endswith(".pos") else f"{key}.pos"
            if normalized in expected:
                values[normalized] = value
            else:
                extra.append(key)
        missing = sorted(expected - set(values))
        if missing:
            raise ActionValidationError(f"action 缺少键 {missing}")
        if extra:
            raise ActionValidationError(f"action 包含未知键 {sorted(extra)}")
        try:
            return ensure_finite_mapping(values)
        except ValueError as exc:
            raise ActionValidationError(str(exc)) from exc

    def _caps(self) -> float | dict[str, float] | None:
        cap = self.config.max_relative_target
        if cap is None:
            return None
        if isinstance(cap, Mapping):
            caps = {key: float(cap[key]) for key in cap}
            for key in self._gripper_keys:
                caps.setdefault(key, float(self.config.gripper_max_step))
            missing = [key for key in self._state_keys if key not in caps]
            if missing:
                raise ActionValidationError(f"max_relative_target 缺少键 {missing}")
            return caps
        return float(cap)

    def send_action(self, action: RobotAction) -> RobotAction:
        if not self.is_connected:
            raise NotConnectedError("未连接：请先调用 connect()")
        started = time.perf_counter()
        goal = self._normalize_action(action)
        present = self._snapshot_present(self._state_keys)

        cap = self._caps()
        fallback = (
            {key: float(self.config.gripper_max_step) for key in self._gripper_keys}
            if not isinstance(cap, Mapping)
            else None
        )
        applied = clip_relative(goal, present, cap, fallback_cap=fallback)

        for side in self.config.sides:
            arm_values = [
                applied[f"{side}_{joint}.pos"] for joint in self.config.arm_joint_names
            ]
            self._publish_arm(side, arm_values, self.config.arm_velocities())

            gripper_key = f"{side}_{self.config.gripper_name}.pos"
            gripper_value = clamp(applied[gripper_key], self.config.gripper_min, self.config.gripper_max)
            self._publish_gripper(side, gripper_value)
            applied[gripper_key] = gripper_value

        if self.config.has_legs:
            leg_values = [applied[f"{name}.pos"] for name in self.config.leg_joint_names]
            self._publish_legs(leg_values, self.config.leg_velocities())

        self._action_times.append(time.perf_counter() - started)
        return {key: value for key, value in applied.items()}

    def _publish_arm(self, side: str, positions: Sequence[float], velocities: Sequence[float]) -> None:
        if self._msg_joint is None or self._transport is None:
            raise NotConnectedError("消息类型未初始化")
        if len(positions) != ARM_JOINT_COUNT:
            raise ActionValidationError(f"手臂需要 {ARM_JOINT_COUNT} 个关节值，收到 {len(positions)}")
        if len(velocities) != ARM_JOINT_COUNT:
            raise ActionValidationError(f"速度需要 {ARM_JOINT_COUNT} 个值，收到 {len(velocities)}")
        indices = self.config.arm_position_indices
        target = [0.0] * ARM_JOINT_COUNT
        speed = [0.0] * ARM_JOINT_COUNT
        for logical_index, source_index in enumerate(indices):
            target[source_index] = float(positions[logical_index])
            speed[source_index] = float(velocities[logical_index])
        msg = self._msg_joint()
        msg.header.stamp = self._transport.now_time()
        msg.position = target
        msg.velocity = speed
        try:
            self._pubs[f"arm_{side}"].publish(msg)
        except Exception as exc:
            raise RobotSDKError(f"发布手臂目标失败：{exc}") from exc

    def _publish_gripper(self, side: str, position: float) -> None:
        if self._msg_joint is None or self._transport is None:
            raise NotConnectedError("消息类型未初始化")
        msg = self._msg_joint()
        msg.header.stamp = self._transport.now_time()
        msg.position = [float(position)]
        msg.velocity = [float(self.config.gripper_velocity_limit)]
        try:
            self._pubs[f"gripper_{side}"].publish(msg)
        except Exception as exc:
            raise RobotSDKError(f"发布夹爪目标失败：{exc}") from exc

    def _publish_legs(self, positions: Sequence[float], velocities: Sequence[float]) -> None:
        if self._msg_joint is None or self._transport is None:
            raise NotConnectedError("消息类型未初始化")
        if len(positions) != TORSO_JOINT_COUNT or len(velocities) != TORSO_JOINT_COUNT:
            raise ActionValidationError(
                f"腿部需要 {TORSO_JOINT_COUNT} 个位置与速度，收到 {len(positions)}/{len(velocities)}"
            )
        indices = self.config.leg_position_indices
        target = [0.0] * TORSO_JOINT_COUNT
        speed = [0.0] * TORSO_JOINT_COUNT
        for logical_index, source_index in enumerate(indices):
            target[source_index] = float(positions[logical_index])
            speed[source_index] = float(velocities[logical_index])
        msg = self._msg_joint()
        msg.header.stamp = self._transport.now_time()
        msg.position = target
        msg.velocity = speed
        try:
            self._pubs["legs"].publish(msg)
        except Exception as exc:
            raise RobotSDKError(f"发布腿部目标失败：{exc}") from exc

    # ------------------------------------------------------------------ 低层接口
    def send_joint_positions(
        self,
        positions: Sequence[float],
        side: str | None = None,
        velocity: float | Sequence[float] | None = None,
    ) -> list[float]:
        """直接下发手臂关节目标（绕过相对限幅）。

        仅供标定、基准测试等受控场景使用；常规控制请用 ``send_action``。
        """
        if not self.is_connected:
            raise NotConnectedError("未连接：请先调用 connect()")
        target_side = side or (self.config.sides[0] if len(self.config.sides) == 1 else None)
        if target_side is None or target_side not in self.config.sides:
            raise ActionValidationError(f"必须指定 side，可选 {self.config.sides}")

        values = list(positions)
        if len(values) != ARM_JOINT_COUNT:
            raise ActionValidationError(f"需要 {ARM_JOINT_COUNT} 个关节值，收到 {len(values)}")
        try:
            values = [ensure_finite("position", value) for value in values]
        except ValueError as exc:
            raise ActionValidationError(str(exc)) from exc

        if velocity is None:
            velocities = self.config.arm_velocities()
        elif isinstance(velocity, Sequence) and not isinstance(velocity, (str, bytes)):
            if len(velocity) != ARM_JOINT_COUNT:
                raise ActionValidationError(f"velocity 需要 {ARM_JOINT_COUNT} 个值")
            velocities = [
                min(max(float(item), 0.0), MAX_ARM_VELOCITY[index])
                for index, item in enumerate(velocity)
            ]
        else:
            velocities = self.config.arm_velocities()
            limit = float(velocity)
            velocities = [min(limit, cap) for cap in velocities]

        self._publish_arm(target_side, values, velocities)
        return values

    def get_joint_positions(self, side: str | None = None) -> list[float]:
        """快速读取某一侧手臂关节角（不做陈旧度检查）。"""
        target_side = side or (self.config.sides[0] if len(self.config.sides) == 1 else None)
        if target_side is None:
            raise ActionValidationError("多臂配置下必须指定 side")
        keys = [f"{target_side}_{joint}.pos" for joint in self.config.arm_joint_names]
        with self._lock:
            missing = [key for key in keys if key not in self._state]
            if missing:
                raise StaleObservationError(f"缺少状态 {missing}")
            return [self._state[key] for key in keys]

    def hold_position(self) -> RobotAction:
        """把当前关节/夹爪位置作为目标下发（安全保持）。"""
        with self._lock:
            action = {key: self._state[key] for key in self._state_keys if key in self._state}
        missing = [key for key in self._state_keys if key not in action]
        if missing:
            raise ActionValidationError(f"缺少当前状态 {missing}")
        return self.send_action(action)

    # ------------------------------------------------------------------ 健康度
    def get_health(self) -> dict:
        now_mono = self._transport.monotonic_ns() if self._transport else time.monotonic_ns()
        with self._lock:
            streams = {}
            for name, topic in self._stream_topics.items():
                last = self._stream_last_mono.get(name)
                streams[name] = {
                    "topic": topic,
                    "count": self._counters.get(name, 0),
                    "rate_hz": self._meters[name].rate(now_mono) if name in self._meters else 0.0,
                    "last_age_s": (now_mono - last) / 1e9 if last else None,
                    "last_stamp_ns": self._stream_stamp.get(name),
                    "error": self._state_error.get(name) or self._image_error.get(name),
                }
            return {
                "connected": self.is_connected,
                "streams": streams,
                "observation": _summarize_seconds(self._obs_times),
                "action": _summarize_seconds(self._action_times),
                "decode_ms": _summarize_seconds(self._decode_times),
                "features": {
                    "observation": sorted(self._obs_features),
                    "action": sorted(self._act_features),
                },
            }
