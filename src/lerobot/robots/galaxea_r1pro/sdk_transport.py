"""ROS 2 传输实现（基于 rclpy）。

要点
----
* rclpy 采用引用计数初始化/关闭：多个 Robot 实例可共享同一 context。
* 使用 ``MultiThreadedExecutor``：图像解码等耗时回调不会阻塞关节反馈回调。
* QoS：反馈与图像默认 ``sensor_data``（BEST_EFFORT），与 Galaxea 驱动一致。
* 导入本模块不需要 rclpy 存在；仅在 ``start()`` 时检查。
"""

from __future__ import annotations

import atexit
import importlib
import importlib.util
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .sdk_errors import TransportUnavailableError

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_REFCOUNT = 0
_OWNED_CONTEXT = False

_MSG_TYPE_CACHE: dict[str, type] = {}
_SUPPORTED_MSG_CACHE: dict[str, bool] = {}


def ros2_available() -> bool:
    """当前 Python 环境是否能导入 rclpy。"""
    return importlib.util.find_spec("rclpy") is not None


def _require_rclpy():
    if not ros2_available():
        raise TransportUnavailableError(
            "未检测到 rclpy。请在 ROS 2 环境中运行：source /opt/ros/humble/setup.bash "
            "并 source 机器人 SDK 的 setup.bash"
        )
    import rclpy  # noqa: F401  (延迟导入，避免无 ROS 环境导入本模块即失败)

    return rclpy


def ensure_rclpy() -> None:
    """初始化 rclpy（引用计数）。"""
    global _REFCOUNT, _OWNED_CONTEXT
    rclpy = _require_rclpy()
    with _LOCK:
        if not rclpy.ok():
            rclpy.init(args=None)
            _OWNED_CONTEXT = True
        _REFCOUNT += 1


def release_rclpy() -> None:
    """释放 rclpy（引用计数归零且由本模块初始化时才真正 shutdown）。"""
    global _REFCOUNT, _OWNED_CONTEXT
    with _LOCK:
        _REFCOUNT = max(0, _REFCOUNT - 1)
        if _REFCOUNT or not _OWNED_CONTEXT:
            return
        if not ros2_available():
            return
        import rclpy

        if rclpy.ok():
            rclpy.shutdown()
        _OWNED_CONTEXT = False


def _shutdown_at_exit() -> None:
    if _REFCOUNT <= 0 or not ros2_available():
        return
    try:
        import rclpy

        if rclpy.ok():
            rclpy.shutdown()
    except Exception:  # pragma: no cover - 退出阶段尽力而为
        pass


atexit.register(_shutdown_at_exit)


def resolve_msg_type(type_name: str) -> type:
    """解析 ``sensor_msgs/msg/JointState`` 形式的消息类。"""
    cached = _MSG_TYPE_CACHE.get(type_name)
    if cached is not None:
        return cached

    normalized = type_name.strip()
    if "/msg/" in normalized:
        package, _, class_name = normalized.partition("/msg/")
        module_name = f"{package}.msg"
    elif normalized.count(".") >= 2:
        module_name, _, class_name = normalized.rpartition(".")
    else:
        raise ValueError(f"无法解析消息类型：{type_name!r}，应形如 sensor_msgs/msg/JointState")

    module = importlib.import_module(module_name)
    msg_cls = getattr(module, class_name)
    _MSG_TYPE_CACHE[type_name] = msg_cls
    return msg_cls


def msg_type_available(type_name: str) -> bool:
    """消息类型是否已安装（用于报告给出可读提示）。"""
    if type_name in _SUPPORTED_MSG_CACHE:
        return _SUPPORTED_MSG_CACHE[type_name]
    try:
        resolve_msg_type(type_name)
        ok = True
    except Exception:
        ok = False
    _SUPPORTED_MSG_CACHE[type_name] = ok
    return ok


def stamp_to_ns(msg: Any) -> int:
    """读取 ``msg.header.stamp`` 并转成纳秒；缺失返回 0。"""
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return 0
    sec = int(getattr(stamp, "sec", 0))
    nanosec = int(getattr(stamp, "nanosec", 0))
    return sec * 1_000_000_000 + nanosec


@dataclass
class RosSettings:
    """ROS 2 通信设置（通常来自 YAML 的 ``ros`` 段）。

    - ``discovery_server``: Fast DDS 发现服务地址，如 ``127.0.0.1:11811``（本机）或
      ``192.168.2.150:11811``（远程）。
    - ``domain_id``: 传统 ROS 域；使用发现服务时保持 ``None``。
    - ``rmw``: RMW 实现，R1 Pro 使用 ``rmw_fastrtps_cpp``。
    - ``localhost_only``: 是否只允许本机通信；远程必须为 ``False``。
    - ``fastdds_profile``: Fast DDS XML 配置路径；远程客户端通常留空。
    - ``extra_env``: 追加/覆盖任意 ROS 环境变量。
    """

    discovery_server: str | None = None
    domain_id: int | None = None
    rmw: str | None = None
    localhost_only: bool | None = None
    fastdds_profile: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.discovery_server is not None:
            host, separator, port = str(self.discovery_server).rpartition(":")
            if not separator or not host:
                raise ValueError(f"discovery_server 必须是 host:port，收到 {self.discovery_server!r}")
            try:
                port_number = int(port)
            except ValueError as exc:
                raise ValueError(f"discovery_server 端口非法：{port!r}") from exc
            if not 0 < port_number < 65536:
                raise ValueError(f"discovery_server 端口超出范围：{port_number}")
        if self.domain_id is not None:
            domain_id = int(self.domain_id)
            if not 0 <= domain_id <= 232:
                raise ValueError(f"domain_id 必须在 0..232，收到 {domain_id}")
            self.domain_id = domain_id
        if self.extra_env:
            self.extra_env = {str(key): str(value) for key, value in self.extra_env.items()}

    def to_env(self) -> dict[str, str | None]:
        """返回需要设置的环境变量；值为 ``None`` 表示删除该变量。"""
        env: dict[str, str | None] = {}
        if self.rmw:
            env["RMW_IMPLEMENTATION"] = self.rmw
        if self.discovery_server:
            env["ROS_DISCOVERY_SERVER"] = self.discovery_server
            env["USE_DISCOVERY_SERVICE"] = "TRUE"
            env.setdefault("ROS_LOCALHOST_ONLY", "0")
            if self.domain_id is None:
                env["ROS_DOMAIN_ID"] = None
        elif self.domain_id is not None:
            env["ROS_DOMAIN_ID"] = str(self.domain_id)
        if self.localhost_only is not None:
            env["ROS_LOCALHOST_ONLY"] = "1" if self.localhost_only else "0"
        if self.fastdds_profile:
            env["FASTRTPS_DEFAULT_PROFILES_FILE"] = self.fastdds_profile
        env.update(self.extra_env)
        return env


def apply_ros_settings(settings: RosSettings | None) -> None:
    """把 ROS 设置写入进程环境变量，必须在 rclpy 首次初始化前调用。"""
    if settings is None:
        return
    if ros2_available():
        import rclpy

        if rclpy.ok():
            logger.warning(
                "rclpy 已初始化，新的 ROS 设置（discovery_server=%s）可能不会生效；"
                "请在每个进程首次初始化前应用。",
                settings.discovery_server,
            )
    for key, value in settings.to_env().items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    logger.info(
        "ROS settings: discovery_server=%s domain_id=%s rmw=%s localhost_only=%s",
        os.environ.get("ROS_DISCOVERY_SERVER"),
        os.environ.get("ROS_DOMAIN_ID"),
        os.environ.get("RMW_IMPLEMENTATION"),
        os.environ.get("ROS_LOCALHOST_ONLY"),
    )


class Ros2Transport:
    """rclpy 传输实现。"""

    def __init__(
        self,
        node_name: str,
        num_threads: int = 4,
        settings: RosSettings | None = None,
    ) -> None:
        self._node_name = node_name
        self._num_threads = max(1, int(num_threads))
        self._settings = settings
        self._node: Any = None
        self._executor: Any = None
        self._thread: threading.Thread | None = None
        self._started = False
        self._stopped = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ 生命周期
    @property
    def is_running(self) -> bool:
        return self._started and self._node is not None and not self._stopped

    @property
    def node(self) -> Any:
        if self._node is None:
            raise TransportUnavailableError("传输尚未启动，请先调用 start()")
        return self._node

    def start(self) -> None:
        with self._lock:
            if self.is_running:
                return
            apply_ros_settings(self._settings)
            rclpy = _require_rclpy()
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.node import Node

            ensure_rclpy()
            try:
                self._node = Node(self._node_name)
                self._node.get_logger().set_level(40)  # 只保留 ERROR，避免刷屏
                self._executor = MultiThreadedExecutor(num_threads=self._num_threads)
                self._executor.add_node(self._node)
                self._thread = threading.Thread(
                    target=self._executor.spin, name=f"{self._node_name}-spin", daemon=True
                )
                self._thread.start()
                self._started = True
                self._stopped = False
            except Exception:
                self._cleanup_node()
                release_rclpy()
                raise

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._started = False
            self._cleanup_node()

    def _cleanup_node(self) -> None:
        executor, node, thread = self._executor, self._node, self._thread
        self._executor = None
        self._node = None
        self._thread = None
        if executor is not None:
            # 先停止 spin，并等待线程退出，避免回调仍在使用已销毁的句柄。
            try:
                executor.shutdown()
            except Exception:  # pragma: no cover - 关闭阶段尽力而为
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if node is not None:
            try:
                node.destroy_node()
            except Exception:  # pragma: no cover
                pass
        if executor is not None or node is not None:
            release_rclpy()

    def __del__(self) -> None:  # pragma: no cover - 兜底
        try:
            self.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ 通信
    def subscribe(
        self,
        topic: str,
        msg_type: str,
        callback: Callable[[Any], None],
        qos: str = "sensor_data",
    ) -> Any:
        from rclpy.qos import QoSProfile, qos_profile_sensor_data

        profile = qos_profile_sensor_data if qos == "sensor_data" else QoSProfile(depth=10)
        return self.node.create_subscription(resolve_msg_type(msg_type), topic, callback, profile)

    def advertise(self, topic: str, msg_type: str, depth: int = 10) -> Any:
        return self.node.create_publisher(resolve_msg_type(msg_type), topic, int(depth))

    def msg_type(self, type_name: str) -> type:
        return resolve_msg_type(type_name)

    # ------------------------------------------------------------------ 时间
    def now_ns(self) -> int:
        return time.time_ns()

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def now_time(self) -> Any:
        return self.node.get_clock().now().to_msg()
