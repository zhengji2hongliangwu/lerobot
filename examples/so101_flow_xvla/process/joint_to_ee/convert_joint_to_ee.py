"""
LeRobot v3.0 数据集「关节角 -> 末端位姿」转换脚本
==========================================================================

职责
----
读取一个 LeRobot v3.0 数据集 (parquet + mp4 + meta), 按 YAML 配置里声明的
「数据集关节列 -> URDF 关节」映射关系, 用 URDF 做正运动学 (FK), 把
``action`` / ``observation.state`` 这类关节角序列转换成末端位姿序列, 并写出
一个新的 LeRobot v3.0 数据集, 供 X-VLA 等「末端位姿动作空间」的策略训练。

本脚本只重写数值列与元数据, **不重新编码任何视频**:
    视频通过硬链接/复制直接复用, 因此转换通常几秒即可完成。

输出位姿定义
------------
    每个 chain 输出: [位置 xyz] + [姿态] (+ [夹爪 1 维, 可选])
    位姿 = 末端 link 在 URDF base_link 坐标系下的变换 T_base_ee。
    pose_format 可选:
        xyz           3
        xyz_rot6d     9   (旋转矩阵前两列, 与 X-VLA 的 6D 表示一致, 默认)
        xyz_quat      7   (四元数, quat_order=xyzw|wxyz)
        xyz_euler     6   (roll/pitch/yaw, 弧度)
        xyz_axisangle 6   (轴角向量, 弧度*轴)
        xyz_rotmat    12  (3x3 旋转矩阵按行展开)
    单臂 + rot6d + 夹爪 = 10 维; 双臂串联两个 chain = 20 维 (X-VLA ee6d)。

    每个输入特征的输出布局固定为:
        [chain1 位姿] + [chain2 位姿] + ... + [未被使用的原始列 (按原顺序)]

输入
----
    1. LeRobot v3.0 数据集根目录 (meta/info.json, data/*.parquet, videos/)
    2. 一个或多个 URDF 文件 (只解析 link/joint 拓扑、origin、axis、limit、mimic);
       每条 chain 可以指定自己的 URDF, 便于「手臂用一个 URDF、灵巧手用另一个」。
    3. YAML 配置文件 (关节映射 / 末端 link / 位姿格式 / 夹爪 / 哪些列参与转换),
       见 config/so101_ee.yaml

    通用性约定:
        * 只有 YAML 里 ``joints`` / ``gripper`` 明确点到的列才参与 FK,
          其余列默认**原样保留**并追加在输出末尾 (``inputs.<特征>.passthrough: auto``)。
        * 每个特征可以用 ``chains`` 只挑部分 chain 参与 (例如 action 只转手臂,
          observation.state 连灵巧手一起转)。

维度怎么对上 (LeRobot v3.0)
---------------------------
    LeRobot 把 action / observation.state 各存成一个定长向量, 每一维的语义写在
    meta/info.json 里, 例如:

        "features": {
          "action": {"dtype": "float32", "shape": [6],
                     "names": ["shoulder_pan.pos", "shoulder_lift.pos",
                               "elbow_flex.pos", "wrist_flex.pos",
                               "wrist_roll.pos", "gripper.pos"]},
          "observation.state": {"shape": [6], "names": [...同上...]}
        }

    YAML 里 ``joints`` 的键就是「取哪一维」, 由 resolve_dataset_index() 解析:
        1) 先按名字在 features.<特征>.names 里查 -> 得到下标 (推荐, 最直观)
        2) 名字查不到、但写的是数字 -> 直接当 0 起始下标 (数据集没有 names 时用)
        3) 都匹配不上 -> 报错, 并列出该特征可用的名字

    例 (pickup_demo 的 action):
        下标 0 = shoulder_pan.pos  -> [chain.joints] shoulder_pan
        下标 1 = shoulder_lift.pos -> shoulder_lift
        ...
        下标 5 = gripper.pos       -> [chain.gripper] dataset: gripper.pos

    注意:
        * 每个特征各自解析 (action 与 observation.state 的 names/顺序可以不同);
        * 每条 chain 也各自解析, 所以「0~5 用 arm.urdf、6~11 用 hand.urdf」可以共存;
        * 输出维度 = 各 chain 的位姿维度 + 原样保留的列数, 会写回 info.json 的
          features.<特征>.shape / names。

输出
----
    <output_dir>/<name>_ee/
        data/...            重写后的数值列 (action / observation.state 等)
        videos/...          硬链接或复制自源数据集
        meta/info.json      features 的形状与名称已更新
        meta/episodes/...   每个 episode 的统计量已重算
        meta/stats.json     全局统计量已更新
        meta/tasks.parquet  原样复制
    <output_dir>/<name>_ee_convert_log.json   转换日志 (配置、映射、范围、告警)

用法
----
    # 默认配置 config/so101_ee.yaml, 只做转换不写数据集 (打印摘要)
    python convert_joint_to_ee.py <数据集根目录> --no-write

    # 正式转换, 输出到 ./output_ee/<name>_ee
    python convert_joint_to_ee.py <数据集根目录> -c config/so101_ee.yaml

    # 指定输出目录 / 名称, 跨盘时视频用复制
    python convert_joint_to_ee.py <数据集根目录> -c config/so101_ee.yaml \
        -o D:\\out --name pickup_ee --video-mode copy --overwrite

注意
----
    * 本脚本面向 LeRobot v3.0 (codebase_version = "v3.0")。
    * FK 只支持串联链: fixed / revolute / continuous / prismatic (+ mimic)。
    * 关节单位、符号、零位偏移由 YAML 中每个映射的 unit/scale/offset 决定,
      不同机器人标定不一致时务必用 --no-write 先核对范围与告警。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats  # noqa: E402
from lerobot.datasets.io_utils import (  # noqa: E402
    load_stats,
    write_stats,
    write_table_one_row_group_per_episode,
)


# ==========================================================================
# 一、常量
# ==========================================================================
# 默认数据集根目录 (LeRobot v3.0)
DEFAULT_DATASET = str(Path(__file__).resolve().parents[2] / "record" / "datasets" / "pickup_demo")

# 默认 YAML 配置 (相对本脚本)
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "so101_ee.yaml"

# 位姿格式 -> 维度
POSE_FORMATS = {
    "xyz": 3,
    "xyz_rot6d": 9,
    "xyz_quat": 7,
    "xyz_euler": 6,
    "xyz_axisangle": 6,
    "xyz_rotmat": 12,
}

# 关节单位 -> 换算到 URDF 标准单位 (rad / m) 的系数
UNIT_SCALE = {
    "rad": 1.0,
    "deg": math.pi / 180.0,
    "m": 1.0,
    "mm": 0.001,
}

# LeRobot v3.0 每个 episode 统计量的键
STAT_KEYS = ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]

# 允许的 URDF 关节类型
MOVABLE_JOINTS = {"revolute", "continuous", "prismatic"}


# ==========================================================================
# 二、旋转 / 变换工具 (numpy, 批量)
# ==========================================================================
def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF 的 fixed-axis roll/pitch/yaw -> 3x3 旋转矩阵 (R = Rz @ Ry @ Rx)。"""
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """3x3 旋转 + 3 维平移 -> 4x4 齐次变换。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def skew(v: np.ndarray) -> np.ndarray:
    """向量 -> 反对称矩阵 (用于罗德里格斯公式)。"""
    x, y, z = (float(t) for t in v)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rotation_about_axis_batch(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """
    批量绕固定轴旋转: 返回 (N, 4, 4)。
    axis 在 URDF 中通常是 [0, 0, 1], 这里先归一化。
    """
    n = angles.shape[0]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    k = axis / norm
    K = skew(k)
    s = np.sin(angles)[:, None, None]
    c = np.cos(angles)[:, None, None]
    R = np.eye(3, dtype=np.float64)[None, :, :] + s * K[None, :, :] + (1.0 - c) * (K @ K)[None, :, :]
    T = np.zeros((n, 4, 4), dtype=np.float64)
    T[:, :3, :3] = R
    T[:, 3, 3] = 1.0
    return T


def translation_along_axis_batch(axis: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """批量沿固定轴平移 (prismatic): 返回 (N, 4, 4)。"""
    n = distances.shape[0]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    k = axis / norm
    T = np.zeros((n, 4, 4), dtype=np.float64)
    T[:, :3, :3] = np.eye(3)[None, :, :]
    T[:, :3, 3] = distances[:, None] * k[None, :]
    T[:, 3, 3] = 1.0
    return T


def mat_to_quat_batch(R: np.ndarray) -> np.ndarray:
    """
    (N, 3, 3) 旋转矩阵 -> (N, 4) 四元数 (x, y, z, w), 统一 w >= 0。
    使用分支法, 数值稳定。
    """
    n = R.shape[0]
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    trace = m00 + m11 + m22

    q = np.zeros((n, 4), dtype=np.float64)

    # case 0: trace > 0
    c0 = trace > 0.0
    if np.any(c0):
        S = np.sqrt(np.maximum(trace[c0] + 1.0, 1e-12)) * 2.0
        q[c0, 0] = (m21[c0] - m12[c0]) / S
        q[c0, 1] = (m02[c0] - m20[c0]) / S
        q[c0, 2] = (m10[c0] - m01[c0]) / S
        q[c0, 3] = 0.25 * S

    # case 1: m00 最大
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    if np.any(c1):
        S = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2.0
        q[c1, 0] = 0.25 * S
        q[c1, 1] = (m01[c1] + m10[c1]) / S
        q[c1, 2] = (m02[c1] + m20[c1]) / S
        q[c1, 3] = (m21[c1] - m12[c1]) / S

    # case 2: m11 最大
    c2 = (~c0) & (~c1) & (m11 >= m22)
    if np.any(c2):
        S = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2.0
        q[c2, 0] = (m01[c2] + m10[c2]) / S
        q[c2, 1] = 0.25 * S
        q[c2, 2] = (m12[c2] + m21[c2]) / S
        q[c2, 3] = (m02[c2] - m20[c2]) / S

    # case 3: m22 最大
    c3 = (~c0) & (~c1) & (~c2)
    if np.any(c3):
        S = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2.0
        q[c3, 0] = (m02[c3] + m20[c3]) / S
        q[c3, 1] = (m12[c3] + m21[c3]) / S
        q[c3, 2] = 0.25 * S
        q[c3, 3] = (m10[c3] - m01[c3]) / S

    # 归一化并统一符号 (w >= 0)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    q[q[:, 3] < 0.0] *= -1.0
    return q


def matrix_to_rpy_batch(R: np.ndarray) -> np.ndarray:
    """(N, 3, 3) -> (N, 3) roll/pitch/yaw (弧度, URDF 约定)。"""
    sp = np.clip(-R[:, 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sp)
    cp = np.sqrt(np.maximum(1.0 - sp * sp, 0.0))
    normal = cp > 1e-8
    roll = np.where(normal, np.arctan2(R[:, 2, 1], R[:, 2, 2]),
                    np.arctan2(-R[:, 1, 2], R[:, 1, 1]))
    yaw = np.where(normal, np.arctan2(R[:, 1, 0], R[:, 0, 0]), 0.0)
    return np.stack([roll, pitch, yaw], axis=1)


def quat_to_axisangle_batch(q: np.ndarray) -> np.ndarray:
    """(N, 4) 四元数 (x,y,z,w) -> (N, 3) 轴角向量 (弧度)。"""
    w = np.clip(q[:, 3], -1.0, 1.0)
    den = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    angle = 2.0 * np.arccos(w)
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    valid = den > 1e-8
    out[valid] = q[valid, :3] * (angle[valid] / den[valid])[:, None]
    return out


# ==========================================================================
# 三、URDF 解析与正运动学
# ==========================================================================
@dataclass
class UrdfJoint:
    """URDF 中一个关节的 FK 所需信息。"""

    name: str
    type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float | None = None
    upper: float | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def origin_transform(self) -> np.ndarray:
        return make_transform(rpy_to_matrix(self.origin_rpy), self.origin_xyz)


def _parse_vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if text is None:
        return np.array(default, dtype=np.float64)
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"期望 3 个数值, 实际: {text!r}")
    return np.array(parts, dtype=np.float64)


class UrdfModel:
    """极简 URDF 解析器 + 串联链 FK (不加载 mesh, 只关心运动学)。"""

    def __init__(self, urdf_path: Path):
        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF 文件不存在: {urdf_path}")
        root = ET.parse(urdf_path).getroot()
        if root.tag != "robot":
            raise ValueError(f"不是合法的 URDF (根节点应为 <robot>): {urdf_path}")

        self.path = urdf_path
        self.joints: dict[str, UrdfJoint] = {}
        self.parent_joint: dict[str, UrdfJoint] = {}   # child link -> joint
        self.links: set[str] = {link.get("name") for link in root.findall("link")}
        self.links.discard(None)

        for j in root.findall("joint"):
            name = j.get("name")
            if not name:
                continue
            parent_el = j.find("parent")
            child_el = j.find("child")
            if parent_el is None or child_el is None:
                continue
            origin = j.find("origin")
            xyz = _parse_vector(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
            rpy = _parse_vector(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
            axis = _parse_vector(j.find("axis").get("xyz") if j.find("axis") is not None else None,
                                 (1.0, 0.0, 0.0))
            limit = j.find("limit")
            lower = float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else None
            upper = float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else None
            mimic = j.find("mimic")
            joint = UrdfJoint(
                name=name,
                type=(j.get("type") or "fixed").lower(),
                parent=parent_el.get("link") or "",
                child=child_el.get("link") or "",
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis,
                lower=lower,
                upper=upper,
                mimic_joint=mimic.get("joint") if mimic is not None else None,
                mimic_multiplier=float(mimic.get("multiplier", 1.0)) if mimic is not None else 1.0,
                mimic_offset=float(mimic.get("offset", 0.0)) if mimic is not None else 0.0,
            )
            self.joints[name] = joint
            self.parent_joint[joint.child] = joint

    def chain_joints(self, end_effector_link: str,
                     base_link: str | None = None) -> tuple[list[UrdfJoint], str]:
        """
        返回 (从 base_link 到 end_effector_link 的关节列表, URDF 根 link)。
        列表顺序为 base -> ee, 直接用于 FK 连乘。
        """
        if end_effector_link not in self.links:
            known = ", ".join(sorted(self.links)[:20])
            raise ValueError(f"URDF 中找不到末端 link: {end_effector_link!r}; 已知 link 示例: {known}")

        rev: list[UrdfJoint] = []
        link = end_effector_link
        visited: set[str] = set()
        while link in self.parent_joint:
            if link in visited:
                raise ValueError(f"URDF 存在环形关节链, 在 link {link!r} 处")
            visited.add(link)
            joint = self.parent_joint[link]
            rev.append(joint)
            link = joint.parent
        urdf_root = link
        chain = rev[::-1]

        if base_link is not None and base_link != urdf_root:
            link_path = [urdf_root] + [j.child for j in chain]
            if base_link not in link_path:
                raise ValueError(
                    f"base_link {base_link!r} 不在 {urdf_root!r} -> {end_effector_link!r} 的链上")
            chain = chain[link_path.index(base_link):]
        return chain, urdf_root


def fk_batch(chain: list[UrdfJoint], q_by_joint: dict[str, np.ndarray], n: int,
             tool_transform: np.ndarray) -> np.ndarray:
    """
    批量正运动学: 返回 (N, 4, 4), 即 T_base_ee。

    q_by_joint: {关节名: (N,) 关节值 (rad 或 m)}; 未给出的关节按 0 处理。
    """
    T = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    zeros = np.zeros(n, dtype=np.float64)
    for joint in chain:
        T = T @ joint.origin_transform
        if joint.type in ("revolute", "continuous"):
            q = q_by_joint.get(joint.name, zeros)
            T = T @ rotation_about_axis_batch(joint.axis, q)
        elif joint.type == "prismatic":
            d = q_by_joint.get(joint.name, zeros)
            T = T @ translation_along_axis_batch(joint.axis, d)
        elif joint.type != "fixed":
            raise ValueError(f"不支持的 URDF 关节类型: {joint.name}={joint.type}")
    return T @ tool_transform


def pose_from_transforms(T: np.ndarray, pose_format: str, quat_order: str) -> np.ndarray:
    """(N,4,4) -> (N, D) 位姿向量。"""
    pos = T[:, :3, 3]
    R = T[:, :3, :3]

    if pose_format == "xyz":
        return pos
    if pose_format == "xyz_rot6d":
        rot = np.concatenate([R[:, :, 0], R[:, :, 1]], axis=1)
    elif pose_format == "xyz_rotmat":
        rot = R.reshape(-1, 9)
    elif pose_format == "xyz_quat":
        quat = mat_to_quat_batch(R)          # xyzw
        rot = quat[:, [3, 0, 1, 2]] if quat_order == "wxyz" else quat
    elif pose_format == "xyz_euler":
        rot = matrix_to_rpy_batch(R)
    elif pose_format == "xyz_axisangle":
        rot = quat_to_axisangle_batch(mat_to_quat_batch(R))
    else:
        raise ValueError(f"未知 pose_format: {pose_format!r}, 可选 {sorted(POSE_FORMATS)}")
    return np.concatenate([pos, rot], axis=1)


# ==========================================================================
# 四、YAML 配置
# ==========================================================================
@dataclass
class JointMapping:
    """一条「数据集关节列 -> URDF 关节」映射。"""

    dataset_key: str | int
    urdf_joint: str
    unit: str
    scale: float
    offset: float

    def to_rad(self, values: np.ndarray) -> np.ndarray:
        return values.astype(np.float64) * UNIT_SCALE[self.unit] * self.scale + self.offset


@dataclass
class GripperSpec:
    """夹爪维度的来源与归一化方式。"""

    dataset_key: str | int
    mode: str                 # raw | norm
    vmin: float
    vmax: float

    def apply(self, values: np.ndarray) -> np.ndarray:
        values = values.astype(np.float64)
        if self.mode == "raw":
            return values
        span = self.vmax - self.vmin
        if abs(span) < 1e-12:
            raise ValueError("gripper.mode=norm 时 min 与 max 不能相等")
        return np.clip((values - self.vmin) / span, 0.0, 1.0)


@dataclass
class InputSpec:
    """
    一个「被转换的特征」怎么处理。

    name        : 数据集特征名, 如 action / observation.state
    chains      : 参与转换的 chain 名; None = 全部 chain
    passthrough : 未被使用的列怎么办
                  None  = auto, 原样保留(按原顺序)并追加在输出末尾
                  []    = 全部丢弃
                  [...] = 只保留这里列出的列(名字或下标)
    """

    name: str
    chains: list[str] | None = None
    passthrough: list[str | int] | None = None

    def uses(self, chain_name: str) -> bool:
        return self.chains is None or chain_name in self.chains


@dataclass
class ChainSpec:
    """一条串联链: 自己的 URDF / 末端 link / 关节映射 + 可选夹爪。"""

    name: str
    end_effector_link: str
    joints: list[JointMapping]
    gripper: GripperSpec | None
    tool_xyz: np.ndarray
    tool_rpy: np.ndarray
    # 可选覆盖: 不写则用配置顶层的 urdf / base_link
    urdf_path: Path | None = None
    base_link: str | None = None
    # 运行期填充
    urdf_chain: list[UrdfJoint] = field(default_factory=list)

    def tool_transform(self) -> np.ndarray:
        return make_transform(rpy_to_matrix(self.tool_rpy), self.tool_xyz)

    # ------------------------------------------------------------------
    # 输出布局的「自解释列名」: 名字本身就是该维的语义注释, 会写进
    # 输出数据集 meta/info.json 的 features.<特征>.names, 用 LeRobotDataset
    # 读出来就能直接看到每一维是什么 (单位也写在名字里)。
    # ------------------------------------------------------------------
    def output_names(self, pose_format: str, quat_order: str = "xyzw") -> list[str]:
        """
        每个 chain 的输出列名, 顺序与数值列一一对应:
            [位置 xyz(m)] + [姿态] (+ [夹爪])
        位置: 末端 link 在 base_link 坐标系下的 xyz, 单位 m。
        """
        p = f"{self.name}."
        names = [p + "pos.x_m", p + "pos.y_m", p + "pos.z_m"]
        if pose_format == "xyz_rot6d":
            # 6D 旋转 = 旋转矩阵 R 的前两列, 按「列」依次展开:
            #   R[:,0] = (R00, R10, R20), R[:,1] = (R01, R11, R21)
            names += [p + f"rot6d.R{r}{c}" for r, c in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))]
        elif pose_format == "xyz_quat":
            # 四元数按 quat_order 的顺序排列, 名字随之变化 (xyzw / wxyz)
            units = ("x", "y", "z", "w") if quat_order == "xyzw" else ("w", "x", "y", "z")
            names += [p + f"quat.{u}" for u in units]
        elif pose_format == "xyz_euler":
            names += [p + "euler.roll_rad", p + "euler.pitch_rad", p + "euler.yaw_rad"]
        elif pose_format == "xyz_axisangle":
            # 轴角向量 = 单位旋转轴 * 旋转角度, 单位 rad (模长即角度)
            names += [p + "axisangle.kx_rad", p + "axisangle.ky_rad", p + "axisangle.kz_rad"]
        elif pose_format == "xyz_rotmat":
            # 3x3 旋转矩阵按「行」展开 R00 R01 R02 R10 ... R22
            names += [p + f"rotmat.R{r}{c}" for r in range(3) for c in range(3)]
        if self.gripper is not None:
            names.append(p + ("gripper_norm" if self.gripper.mode == "norm" else "gripper_raw"))
        return names

    def output_docs(self, pose_format: str, quat_order: str = "xyzw") -> list[str]:
        """与 output_names 逐维对齐的中文语义说明 (写进转换日志, 并在控制台打印)。"""
        p = self.name
        docs = [f"{p}.pos.x_m: 末端在 base 系下的 x 坐标 (m)",
                f"{p}.pos.y_m: 末端在 base 系下的 y 坐标 (m)",
                f"{p}.pos.z_m: 末端在 base 系下的 z 坐标 (m)"]
        if pose_format == "xyz_rot6d":
            docs += [f"{p}.rot6d.R{r}{c}: 旋转矩阵第 {r} 行第 {c} 列 "
                     f"(6D = R 前两列按列展开: R00,R10,R20,R01,R11,R21)"
                     for r, c in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))]
        elif pose_format == "xyz_quat":
            units = ("x", "y", "z", "w") if quat_order == "xyzw" else ("w", "x", "y", "z")
            docs += [f"{p}.quat.{u}: 单位四元数的 {u} 分量 (顺序 {quat_order})" for u in units]
        elif pose_format == "xyz_euler":
            docs += [f"{p}.euler.roll_rad: 绕 X 轴 roll (rad, R = Rz@Ry@Rx)",
                     f"{p}.euler.pitch_rad: 绕 Y 轴 pitch (rad, 范围 [-pi/2, pi/2])",
                     f"{p}.euler.yaw_rad: 绕 Z 轴 yaw (rad)"]
        elif pose_format == "xyz_axisangle":
            for u in ("x", "y", "z"):
                docs.append(f"{p}.axisangle.k{u}_rad: 轴角向量的 {u} 分量 = 单位轴{u} * 角度 (rad)")
        elif pose_format == "xyz_rotmat":
            docs += [f"{p}.rotmat.R{r}{c}: 3x3 旋转矩阵按行展开, 第 {r} 行第 {c} 列"
                     for r in range(3) for c in range(3)]
        if self.gripper is not None:
            mode = "归一化到 [0,1]" if self.gripper.mode == "norm" else "原始量纲"
            docs.append(f"{p}.gripper_{self.gripper.mode}: 夹爪开合 ({mode}, "
                        f"来自数据集列 {self.gripper.dataset_key!r}, 不参与 FK)")
        return docs

    def output_dim(self, pose_format: str) -> int:
        return POSE_FORMATS[pose_format] + (1 if self.gripper is not None else 0)


@dataclass
class ConvertConfig:
    urdf_path: Path                  # 默认 URDF (chain 可单独覆盖)
    base_link: str | None            # 默认 base_link (chain 可单独覆盖)
    pose_format: str
    quat_order: str
    joint_unit: str
    inputs: list[InputSpec]
    chains: list[ChainSpec]
    keep_joint_state: bool
    joint_state_feature: str
    joint_state_source: str         # 原始关节角来自哪个特征 (默认 observation.state)
    raw: dict

    @property
    def input_names(self) -> list[str]:
        return [spec.name for spec in self.inputs]

    def chain_urdf(self, chain: ChainSpec) -> Path:
        return chain.urdf_path if chain.urdf_path is not None else self.urdf_path

    def chain_base(self, chain: ChainSpec) -> str | None:
        return chain.base_link if chain.base_link is not None else self.base_link


def _resolve_path(config_path: Path, value) -> Path:
    """相对路径按「配置文件所在目录」解析。"""
    path = Path(str(value))
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def _build_input_spec(name: str, spec) -> InputSpec:
    """
    允许两种写法:
        inputs: [action, observation.state]        # 只给名字 = 全部 chain + 保留其余维度
        inputs:
          action:
            chains: [arm]                          # 只让 arm 参与 (省略 = 全部)
            passthrough: auto                      # auto(默认) | [] | [gripper.pos, 3]
    """
    if spec is None:
        return InputSpec(name=name)
    if not isinstance(spec, dict):
        raise ValueError(f"inputs.{name} 必须是字典, 实际: {spec!r}")

    unknown = set(spec) - {"chains", "passthrough"}
    if unknown:
        raise ValueError(f"inputs.{name} 有未知字段: {sorted(unknown)}")

    chains = spec.get("chains")
    if chains is not None:
        if isinstance(chains, str):
            chains = [chains]
        chains = [str(c) for c in chains]
        if not chains:
            raise ValueError(f"inputs.{name}.chains 不能是空列表 (省略表示全部 chain)")

    passthrough = spec.get("passthrough", "auto")
    if isinstance(passthrough, str):
        if passthrough.lower() != "auto":
            raise ValueError(
                f"inputs.{name}.passthrough 只能写 auto 或列名列表, 实际: {passthrough!r}")
        passthrough = None
    else:
        passthrough = list(passthrough or [])

    return InputSpec(name=name, chains=chains, passthrough=passthrough)


def _build_joint_mapping(dataset_key, spec, default_unit: str) -> JointMapping:
    """
    dataset_key = 「取特征里的哪一维」, 两种写法都行:
        * 名字:   shoulder_pan.pos      (在 features.<特征>.names 里查, 推荐)
        * 下标:   0 / "0"               (0 起始; YAML 里写 ``0:`` 会被解析成 int)

    值可以是简写或完整写法:
        shoulder_pan.pos: shoulder_pan                 # 只给 URDF 关节名
        shoulder_pan.pos: {joint: shoulder_pan, unit: deg, scale: 1, offset: 0}
    """
    if isinstance(spec, str):
        spec = {"joint": spec}
    if not isinstance(spec, dict) or "joint" not in spec:
        raise ValueError(f"关节映射 {dataset_key!r} 必须包含 joint 字段: {spec!r}")
    unit = str(spec.get("unit", default_unit)).lower()
    if unit not in UNIT_SCALE:
        raise ValueError(f"关节映射 {dataset_key!r} 的 unit 非法: {unit!r}, 可选 {sorted(UNIT_SCALE)}")
    return JointMapping(
        dataset_key=dataset_key,
        urdf_joint=str(spec["joint"]),
        unit=unit,
        scale=float(spec.get("scale", 1.0)),
        offset=float(spec.get("offset", 0.0)),
    )


def load_config(config_path: Path | str) -> ConvertConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "urdf" not in raw:
        raise ValueError("配置缺少 urdf 字段")
    urdf_path = _resolve_path(config_path, raw["urdf"])

    pose_format = str(raw.get("pose_format", "xyz_rot6d")).lower()
    if pose_format not in POSE_FORMATS:
        raise ValueError(f"pose_format 非法: {pose_format!r}, 可选 {sorted(POSE_FORMATS)}")

    quat_order = str(raw.get("quat_order", "xyzw")).lower()
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError("quat_order 只能是 xyzw 或 wxyz")

    default_unit = str(raw.get("joint_unit", "rad")).lower()
    if default_unit not in UNIT_SCALE:
        raise ValueError(f"joint_unit 非法: {default_unit!r}")

    # ---- inputs: 支持 ["action", ...] 或 {action: {chains:..., passthrough:...}} ----
    inputs_raw = raw.get("inputs", ["action"])
    if isinstance(inputs_raw, str):
        inputs_raw = [inputs_raw]
    input_specs: list[InputSpec] = []
    if isinstance(inputs_raw, dict):
        input_specs = [_build_input_spec(str(k), v) for k, v in inputs_raw.items()]
    elif isinstance(inputs_raw, list):
        for item in inputs_raw:
            if isinstance(item, str):
                input_specs.append(InputSpec(name=item))
            elif isinstance(item, dict) and len(item) == 1:
                key, value = next(iter(item.items()))
                input_specs.append(_build_input_spec(str(key), value))
            else:
                raise ValueError(
                    f"inputs 的元素必须是特征名或单键字典, 实际: {item!r}")
    else:
        raise ValueError(f"inputs 必须是列表或字典, 实际: {type(inputs_raw).__name__}")
    if not input_specs:
        raise ValueError("inputs 不能为空")
    dup_inputs = {s.name for s in input_specs if [x.name for x in input_specs].count(s.name) > 1}
    if dup_inputs:
        raise ValueError(f"inputs 中的特征重复: {sorted(dup_inputs)}")

    chains_raw = raw.get("chains")
    if not chains_raw:
        raise ValueError("配置缺少 chains")
    chains: list[ChainSpec] = []
    for i, ch in enumerate(chains_raw):
        if "end_effector_link" not in ch:
            raise ValueError(f"chains[{i}] 缺少 end_effector_link")
        if not ch.get("joints"):
            raise ValueError(f"chains[{i}] 缺少 joints 映射")

        joints = [_build_joint_mapping(k, v, default_unit) for k, v in ch["joints"].items()]
        urdf_joint_names = [jm.urdf_joint for jm in joints]
        if len(urdf_joint_names) != len(set(urdf_joint_names)):
            raise ValueError(f"chains[{i}] 中同一个 URDF 关节被映射了多次: {urdf_joint_names}")

        gripper = None
        if ch.get("gripper"):
            g = ch["gripper"]
            mode = str(g.get("mode", "raw")).lower()
            if mode not in ("raw", "norm"):
                raise ValueError(f"chains[{i}].gripper.mode 非法: {mode!r}")
            gripper = GripperSpec(
                dataset_key=g.get("dataset", g.get("source")),
                mode=mode,
                vmin=float(g.get("min", 0.0)),
                vmax=float(g.get("max", 1.0)),
            )
            if gripper.dataset_key is None:
                raise ValueError(f"chains[{i}].gripper 缺少 dataset 字段")

        chains.append(
            ChainSpec(
                name=str(ch.get("name", f"chain{i}")),
                end_effector_link=str(ch["end_effector_link"]),
                joints=joints,
                gripper=gripper,
                tool_xyz=_parse_vector(
                    " ".join(str(v) for v in ch.get("tool_xyz", [0.0, 0.0, 0.0])), (0.0, 0.0, 0.0)),
                tool_rpy=_parse_vector(
                    " ".join(str(v) for v in ch.get("tool_rpy", [0.0, 0.0, 0.0])), (0.0, 0.0, 0.0)),
                # 可选: 这条链用另一个 URDF / base_link
                urdf_path=(None if ch.get("urdf") is None
                           else _resolve_path(config_path, ch["urdf"])),
                base_link=(None if ch.get("base_link") is None else str(ch["base_link"])),
            )
        )

    names = [c.name for c in chains]
    if len(names) != len(set(names)):
        raise ValueError(f"chains.name 必须唯一: {names}")

    # inputs.chains 里引用的 chain 必须存在
    known = set(names)
    for spec in input_specs:
        for cname in spec.chains or []:
            if cname not in known:
                raise ValueError(
                    f"inputs.{spec.name}.chains 引用了不存在的 chain {cname!r}; 已有: {names}")

    base_link = raw.get("base_link")
    return ConvertConfig(
        urdf_path=urdf_path,
        base_link=None if base_link is None else str(base_link),
        pose_format=pose_format,
        quat_order=quat_order,
        joint_unit=default_unit,
        inputs=input_specs,
        chains=chains,
        keep_joint_state=bool(raw.get("keep_joint_state", False)),
        joint_state_feature=str(raw.get("joint_state_feature", "observation.state.joint")),
        joint_state_source=str(raw.get("joint_state_source", "observation.state")),
        raw=raw,
    )


# ==========================================================================
# 五、LeRobot v3.0 元信息读取
# ==========================================================================
def load_info(dataset_root: Path) -> dict:
    with open(dataset_root / "meta" / "info.json", "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_dataset_index(names: list[str] | None, key, feature: str, dim: int) -> int:
    """
    把 YAML 里写的一维标识解析成特征内的 0 起始下标。

    解析顺序:
        1) key 是 int (YAML 写 ``0:`` 就是 int) -> 直接当下标;
        2) key 是字符串且恰好等于 features.<特征>.names 里的某一项 -> 用它的下标;
        3) key 是纯数字字符串 ("0" / "+3") -> 当成下标;
        4) 都不行 -> 抛出 ValueError, 并列出该特征可用的名字。

    例 (feature="action", names=["shoulder_pan.pos", ..., "gripper.pos"]):
        resolve_dataset_index(names, "elbow_flex.pos", "action", 6) -> 2
        resolve_dataset_index(None,  3,                 "action", 6) -> 3
        resolve_dataset_index(names, "4",               "action", 6) -> 4
        resolve_dataset_index(names, "wrist",           "action", 6) -> ValueError
    """
    if isinstance(key, (int, np.integer)):
        idx = int(key)
    else:
        key_str = str(key)
        if names is not None and key_str in names:
            idx = names.index(key_str)
        elif key_str.lstrip("+-").isdigit():
            idx = int(key_str)
        else:
            hint = f", 可用名字: {names}" if names else " (该特征没有 names, 请用整数下标)"
            raise ValueError(f"特征 {feature!r} 中找不到关节列 {key_str!r}{hint}")
    if not 0 <= idx < dim:
        raise ValueError(f"特征 {feature!r} 的列下标越界: {idx} (维度 {dim})")
    return idx


def read_feature_values(table: pa.Table, feature: str) -> np.ndarray:
    """读取 parquet 中的向量特征为 (N, D) float64 数组。"""
    if feature not in table.column_names:
        raise KeyError(f"数据文件缺少特征列: {feature}")
    values = np.asarray(table.column(feature).to_pylist(), dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"特征 {feature!r} 不是二维向量序列, 形状 {values.shape}")
    return values


def fixed_list_array(values: np.ndarray, dtype: pa.DataType = pa.float32()) -> pa.FixedSizeListArray:
    """(N, D) numpy -> Arrow fixed_size_list<N>。"""
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError(f"fixed_list_array 期望二维数组, 实际 {values.shape}")
    n, d = values.shape
    flat = pa.array(values.reshape(-1), type=dtype)
    return pa.FixedSizeListArray.from_arrays(flat, list_size=d)


# ==========================================================================
# 六、转换核心
# ==========================================================================
def fill_mimic_joints(chain: ChainSpec, q_map: dict[str, np.ndarray], n: int) -> None:
    """
    为链上未显式映射的 mimic 关节计算关节值 (就地修改 q_map)。
    允许两级 mimic 串联; 若 source 也没给定, 则按 offset 处理。
    """
    zeros = np.zeros(n, dtype=np.float64)
    for _ in range(2):
        for joint in chain.urdf_chain:
            if joint.mimic_joint and joint.name not in q_map:
                src = q_map.get(joint.mimic_joint)
                if src is not None:
                    q_map[joint.name] = joint.mimic_multiplier * src + joint.mimic_offset
                else:
                    q_map[joint.name] = joint.mimic_multiplier * zeros + joint.mimic_offset


class Converter:
    """
    把某个输入特征的一批帧转换成末端位姿。

    输出布局 (每个特征各自计算):
        [该特征参与的各 chain 位姿...] + [未被使用的原始列 (按原顺序)]
    - 每条 chain 可以用自己的 URDF (见 YAML 的 chains[].urdf);
    - 只有 YAML 点到的列参与 FK, 剩余列默认原样保留 (passthrough: auto);
    - 所以不同数据集/不同构型只需要改 YAML, 不用改代码。
    """

    def __init__(self, cfg: ConvertConfig, info: dict):
        self.cfg = cfg
        self.info = info

        if cfg.keep_joint_state and cfg.joint_state_source not in info["features"]:
            raise KeyError(
                f"keep_joint_state=true 但数据集中没有 {cfg.joint_state_source!r}; "
                f"请改 YAML 的 joint_state_source; 可用: {list(info['features'])}")

        # 1) 按 URDF 路径缓存模型 (不同 chain 可以指向不同 URDF)
        self.models: dict[Path, UrdfModel] = {}

        # 2) 解析每条 chain 的 URDF 链 + 校验关节映射
        for chain in cfg.chains:
            model = self.model_for(chain)
            chain.urdf_chain, root_link = model.chain_joints(
                chain.end_effector_link, cfg.chain_base(chain))
            if not chain.urdf_chain:
                raise ValueError(f"chain {chain.name!r} 的链为空 (base 与末端 link 相同?)")
            in_chain = {j.name for j in chain.urdf_chain}
            for jm in chain.joints:
                if jm.urdf_joint not in model.joints:
                    raise ValueError(
                        f"chain {chain.name!r} 所用 URDF ({model.path.name}) 中找不到关节 "
                        f"{jm.urdf_joint!r}; 已知关节: {sorted(model.joints)}")
                if jm.urdf_joint not in in_chain:
                    raise ValueError(
                        f"关节 {jm.urdf_joint!r} 不在 {chain.name!r} 的链 "
                        f"({root_link} -> {chain.end_effector_link}) 上")

        # 3) 每个输入特征: 用哪些 chain、哪些列参与、剩余列怎么保留
        self.feature_chains: dict[str, list[ChainSpec]] = {}
        self.feature_dims: dict[str, int] = {}
        self.indices: dict[str, dict[str, dict[str, int]]] = {}
        self.passthrough_idx: dict[str, list[int]] = {}
        self.passthrough_names: dict[str, list[str]] = {}
        self.output_names: dict[str, list[str]] = {}
        self.output_docs: dict[str, list[str]] = {}
        self.output_dims: dict[str, int] = {}

        for spec in cfg.inputs:
            feature = spec.name
            if feature not in info["features"]:
                raise KeyError(f"数据集中没有特征 {feature!r}; 可用: {list(info['features'])}")
            feat_info = info["features"][feature]
            if feat_info.get("dtype") not in ("float32", "float64"):
                raise ValueError(f"特征 {feature!r} 不是数值向量 (dtype={feat_info.get('dtype')})")
            # 维度 = shape 的乘积; 每维语义在 names 里 (可能为 None)
            dim = int(np.prod(feat_info.get("shape", [0])))
            names = feat_info.get("names")

            # 本特征用哪些 chain (YAML 的 inputs.<特征>.chains)
            chains = [c for c in cfg.chains if spec.uses(c.name)]
            if not chains:
                raise ValueError(f"inputs.{feature}.chains 没有匹配到任何 chain")
            self.feature_chains[feature] = chains
            self.feature_dims[feature] = dim

            # 解析「列名/下标 -> 特征内下标」, 每条 chain 各自一份:
            #   mapping[URDF 关节名] = 该关节在本特征里的下标
            #   mapping["__gripper__"] = 夹爪列的下标
            used: set[int] = set()   # 已被 chain/gripper 占用的列, 不会再原样保留
            mapping_by_chain: dict[str, dict[str, int]] = {}
            for chain in chains:
                mapping: dict[str, int] = {}
                for jm in chain.joints:
                    mapping[jm.urdf_joint] = resolve_dataset_index(
                        names, jm.dataset_key, feature, dim)
                if chain.gripper is not None:
                    mapping["__gripper__"] = resolve_dataset_index(
                        names, chain.gripper.dataset_key, feature, dim)
                mapping_by_chain[chain.name] = mapping
                used.update(mapping.values())
            self.indices[feature] = mapping_by_chain

            # 其余维度: auto = 全部保留 / [] = 丢弃 / 显式列名
            if spec.passthrough is None:
                pass_idx = [i for i in range(dim) if i not in used]
            else:
                pass_idx = [resolve_dataset_index(names, key, feature, dim)
                            for key in spec.passthrough]
                if len(pass_idx) != len(set(pass_idx)):
                    raise ValueError(
                        f"inputs.{feature}.passthrough 里有重复列: {spec.passthrough}")
                overlap = sorted(set(pass_idx) & used)
                if overlap:
                    raise ValueError(
                        f"inputs.{feature}.passthrough 里的列已经参与 FK, 不能再原样保留: "
                        f"{overlap} (参与转换的列: {sorted(used)})")
            self.passthrough_idx[feature] = pass_idx
            self.passthrough_names[feature] = [
                str(names[i]) if names is not None and i < len(names) else f"{feature}.{i}"
                for i in pass_idx
            ]

            out_names: list[str] = []
            out_docs: list[str] = []
            for chain in chains:
                out_names += chain.output_names(cfg.pose_format, cfg.quat_order)
                out_docs += chain.output_docs(cfg.pose_format, cfg.quat_order)
            out_names += self.passthrough_names[feature]
            out_docs += [f"{n}: 未参与 FK 的原始列, 原样保留"
                         for n in self.passthrough_names[feature]]
            dups = sorted({n for n in out_names if out_names.count(n) > 1})
            if dups:
                raise ValueError(
                    f"特征 {feature!r} 的输出列名重复: {dups}; "
                    f"请修改 chains[].name 或调整 passthrough")
            self.output_names[feature] = out_names
            self.output_docs[feature] = out_docs
            self.output_dims[feature] = len(out_names)

        # 4) 告警: 链上未映射的可动关节会按 0 处理
        self.warnings: list[str] = []
        for chain in cfg.chains:
            mapped = {jm.urdf_joint for jm in chain.joints}
            for joint in chain.urdf_chain:
                if joint.type in MOVABLE_JOINTS and joint.name not in mapped and joint.mimic_joint is None:
                    self.warnings.append(
                        f"chain {chain.name!r}: URDF 关节 {joint.name!r} 未映射, 将按 0 处理")

    def model_for(self, chain: ChainSpec) -> UrdfModel:
        """取 chain 对应的 URDF 模型 (同一个文件只解析一次)。"""
        path = self.cfg.chain_urdf(chain)
        model = self.models.get(path)
        if model is None:
            model = self.models[path] = UrdfModel(path)
        return model

    def convert(self, feature: str, values: np.ndarray) -> np.ndarray:
        """(N, D_src) -> (N, D_out) float32。"""
        n = values.shape[0]
        idx = self.indices[feature]
        parts: list[np.ndarray] = []

        for chain in self.feature_chains[feature]:
            m = idx[chain.name]
            q_map: dict[str, np.ndarray] = {}
            for jm in chain.joints:
                q_map[jm.urdf_joint] = jm.to_rad(values[:, m[jm.urdf_joint]])
            fill_mimic_joints(chain, q_map, n)

            T = fk_batch(chain.urdf_chain, q_map, n, chain.tool_transform())
            parts.append(pose_from_transforms(T, self.cfg.pose_format, self.cfg.quat_order))

            if chain.gripper is not None:
                g = chain.gripper.apply(values[:, m["__gripper__"]])
                parts.append(g[:, None])

        # 未参与转换的列原样追加 (保持原始顺序)
        pass_idx = self.passthrough_idx[feature]
        if pass_idx:
            parts.append(values[:, pass_idx])

        return np.concatenate(parts, axis=1).astype(np.float32)

    def describe(self) -> dict:
        """用于日志/控制台输出的配置摘要。"""
        chains = []
        for chain in self.cfg.chains:
            model = self.models[self.cfg.chain_urdf(chain)]
            chains.append({
                "name": chain.name,
                "urdf": str(self.cfg.chain_urdf(chain)),
                "base_link": self.cfg.chain_base(chain),
                "end_effector_link": chain.end_effector_link,
                "urdf_chain": [j.name for j in chain.urdf_chain],
                "joint_mapping": [
                    {
                        "dataset_key": jm.dataset_key,
                        "urdf_joint": jm.urdf_joint,
                        "unit": jm.unit,
                        "scale": jm.scale,
                        "offset": jm.offset,
                        "urdf_limit": (
                            None if model.joints[jm.urdf_joint].lower is None
                            else [model.joints[jm.urdf_joint].lower,
                                  model.joints[jm.urdf_joint].upper]
                        ),
                    }
                    for jm in chain.joints
                ],
                "gripper": None if chain.gripper is None else {
                    "dataset_key": chain.gripper.dataset_key,
                    "mode": chain.gripper.mode,
                    "min": chain.gripper.vmin,
                    "max": chain.gripper.vmax,
                },
                "tool_xyz": chain.tool_xyz.tolist(),
                "tool_rpy": chain.tool_rpy.tolist(),
                "output_dim": chain.output_dim(self.cfg.pose_format),
            })

        inputs = []
        for spec in self.cfg.inputs:
            feature = spec.name
            inputs.append({
                "name": feature,
                "chains": [c.name for c in self.feature_chains[feature]],
                "source_dim": self.feature_dims[feature],
                "passthrough_columns": self.passthrough_names[feature],
                "output_dim": self.output_dims[feature],
                "output_names": self.output_names[feature],
                "output_dimensions": self.output_docs[feature],
            })

        return {
            "urdfs": {c.name: str(self.cfg.chain_urdf(c)) for c in self.cfg.chains},
            "pose_format": self.cfg.pose_format,
            "quat_order": self.cfg.quat_order,
            "inputs": inputs,
            "keep_joint_state": self.cfg.keep_joint_state,
            "joint_state_feature": self.cfg.joint_state_feature,
            "joint_state_source": self.cfg.joint_state_source,
            "chains": chains,
        }



# ==========================================================================
# 七、数据集写出
# ==========================================================================
def rmtree_retry(root: Path, attempts: int = 5, delay: float = 1.0) -> None:
    for i in range(attempts):
        try:
            shutil.rmtree(root)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def link_videos(src_root: Path, dst_root: Path, mode: str, progress) -> int:
    """复用源数据集视频 (保持相对路径): link=硬链接 / copy=复制。"""
    src_videos = src_root / "videos"
    if not src_videos.exists():
        return 0
    n = 0
    for f in sorted(src_videos.rglob("*.mp4")):
        rel = f.relative_to(src_videos)
        dst = dst_root / "videos" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(f, dst)
        else:
            try:
                if dst.exists():
                    dst.unlink()
                os.link(f, dst)
            except OSError:
                progress(f"  [提示] 硬链接失败, 改为复制: {rel}")
                shutil.copy2(f, dst)
        n += 1
    return n


def update_feature_info(info: dict, feature: str, dim: int, names: list[str]) -> None:
    info["features"][feature] = {
        "dtype": "float32",
        "shape": [int(dim)],
        "names": names,
    }


def rewrite_data_files(dataset_root: Path, out_root: Path | None, converter: Converter,
                       cfg: ConvertConfig, progress) -> tuple[dict, dict]:
    """
    逐个 data parquet 读取 -> 转换数值列 -> 写入新数据集。
    out_root=None 时只转换不落盘 (干跑)。

    返回:
        episode_values: {episode_index: {feature: (N_ep, D)}}
        input_ranges:   {feature: (min(D_src), max(D_src))} 用于日志核对单位/符号
    """
    data_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"未找到数据文件: {dataset_root / 'data'}")

    per_episode: dict[int, dict[str, list[np.ndarray]]] = {}
    input_min: dict[str, np.ndarray] = {}
    input_max: dict[str, np.ndarray] = {}
    total_frames = 0

    for data_file in data_files:
        rel = data_file.relative_to(dataset_root)
        table = pq.read_table(data_file)
        ep_col = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
        total_frames += table.num_rows

        # 保留原始关节状态 (在覆盖之前读取)
        original_state = None
        if cfg.keep_joint_state:
            original_state = read_feature_values(table, cfg.joint_state_source)

        converted: dict[str, np.ndarray] = {}
        for spec in cfg.inputs:
            feature = spec.name
            values = read_feature_values(table, feature)
            converted[feature] = converter.convert(feature, values)
            if feature not in input_min:
                input_min[feature] = values.min(axis=0)
                input_max[feature] = values.max(axis=0)
            else:
                input_min[feature] = np.minimum(input_min[feature], values.min(axis=0))
                input_max[feature] = np.maximum(input_max[feature], values.max(axis=0))

            col_idx = table.schema.get_field_index(feature)
            table = table.set_column(col_idx, feature, fixed_list_array(converted[feature]))

        if cfg.keep_joint_state:
            if cfg.joint_state_feature in table.column_names:
                raise ValueError(f"数据集已存在特征 {cfg.joint_state_feature!r}, 请修改 joint_state_feature")
            table = table.append_column(cfg.joint_state_feature, fixed_list_array(original_state))

        # 按 episode 收集转换后的值, 用于重算统计量
        for ep_idx in np.unique(ep_col):
            mask = ep_col == ep_idx
            bucket = per_episode.setdefault(int(ep_idx), {})
            for spec in cfg.inputs:
                bucket.setdefault(spec.name, []).append(converted[spec.name][mask])
            if cfg.keep_joint_state:
                bucket.setdefault(cfg.joint_state_feature, []).append(original_state[mask])

        if out_root is not None:
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            write_table_one_row_group_per_episode(table, dst)
        progress(f"  {rel}: {table.num_rows} 帧")

    episode_values = {
        ep: {feat: np.concatenate(chunks, axis=0) for feat, chunks in feats.items()}
        for ep, feats in per_episode.items()
    }
    input_ranges = {feat: (input_min[feat], input_max[feat]) for feat in input_min}
    progress(f"数据列转换完成: {len(data_files)} 个文件, {total_frames} 帧")
    return episode_values, input_ranges


def compute_episode_stats(episode_values: dict[int, dict[str, np.ndarray]],
                          progress) -> dict[int, dict]:
    """每个 episode、每个被转换特征计算统计量 (与 LeRobot meta 格式一致)。"""
    stats: dict[int, dict] = {}
    for ep_idx in sorted(episode_values):
        stats[ep_idx] = {}
        for feature, values in episode_values[ep_idx].items():
            stats[ep_idx][feature] = get_feature_stats(values, axis=0, keepdims=False)
    progress(f"已计算 {len(stats)} 个 episode 的统计量")
    return stats


def rewrite_episodes_meta(dataset_root: Path, out_root: Path,
                          episode_stats: dict[int, dict], stats_features: list[str],
                          progress) -> None:
    """重写 meta/episodes/*.parquet: 替换 / 新增被转换特征的统计列。"""
    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"未找到 episodes 元数据: {dataset_root / 'meta' / 'episodes'}")

    for ep_file in ep_files:
        rel = ep_file.relative_to(dataset_root)
        table = pq.read_table(ep_file)
        ep_indices = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)

        for feature in stats_features:
            for key in STAT_KEYS:
                col_name = f"stats/{feature}/{key}"
                values = []
                for ep_idx in ep_indices:
                    ep_stat = episode_stats.get(int(ep_idx))
                    if ep_stat is None or feature not in ep_stat:
                        raise ValueError(f"episode {int(ep_idx)} 缺少 {feature!r} 的统计量")
                    values.append(np.asarray(ep_stat[feature][key]).tolist())
                arrow_type = pa.list_(pa.int64()) if key == "count" else pa.list_(pa.float64())
                col = pa.array(values, type=arrow_type)
                idx = table.schema.get_field_index(col_name)
                if idx >= 0:
                    table = table.set_column(idx, col_name, col)
                else:
                    table = table.append_column(col_name, col)

        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst)
        progress(f"  {rel}: {table.num_rows} episodes")


def build_output_info(src_info: dict, cfg: ConvertConfig, converter: Converter) -> dict:
    """更新 info.json 中 features 的形状与名称; 其余字段 (fps/路径模板/总量) 保持不变。"""
    info = copy.deepcopy(src_info)
    for spec in cfg.inputs:
        feature = spec.name
        update_feature_info(info, feature,
                            converter.output_dims[feature],
                            converter.output_names[feature])
    if cfg.keep_joint_state:
        state_info = src_info["features"][cfg.joint_state_source]
        update_feature_info(info, cfg.joint_state_feature,
                            int(np.prod(state_info["shape"])), state_info.get("names"))
    return info


def check_urdf_limits(converter: Converter, cfg: ConvertConfig,
                      input_ranges: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[str]:
    """
    检查每个输入特征的关节值换算成弧度后是否超出 URDF limit。
    这通常说明 unit / scale / offset 配错 (最常见的错误是忘了 deg->rad 或符号反了)。
    """
    warnings: list[str] = []
    for feature, (vmin, vmax) in input_ranges.items():
        idx = converter.indices[feature]
        # 只看该特征实际参与转换的 chain (每条 chain 可以用不同 URDF)
        for chain in converter.feature_chains[feature]:
            m = idx[chain.name]
            model = converter.models[cfg.chain_urdf(chain)]
            for jm in chain.joints:
                joint = model.joints[jm.urdf_joint]
                if joint.lower is None or joint.upper is None:
                    continue
                i = m[jm.urdf_joint]
                lo = jm.to_rad(np.array([vmin[i]]))[0]
                hi = jm.to_rad(np.array([vmax[i]]))[0]
                if lo > hi:
                    lo, hi = hi, lo
                lo_lim, hi_lim = joint.lower, joint.upper
                if lo < lo_lim - 1e-6 or hi > hi_lim + 1e-6:
                    warnings.append(
                        f"[{feature}] {jm.dataset_key!r} -> {jm.urdf_joint!r}: "
                        f"换算后范围 [{lo:.4f}, {hi:.4f}] rad 超出 URDF limit "
                        f"[{lo_lim:.4f}, {hi_lim:.4f}]; 请检查 unit/scale/offset "
                        f"(或该关节确实超出机械限位)"
                    )
    return warnings


def write_conversion_log(log_path: Path, dataset_root: Path, out_root: Path | None,
                         cfg: ConvertConfig, converter: Converter, info: dict,
                         args, summary: dict, warnings: list[str]) -> None:
    log = {
        "source_dataset": str(dataset_root),
        "output_dataset": None if out_root is None else str(out_root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "codebase_version": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "fps": info.get("fps"),
        "config_path": str(args.config_path),
        "config": converter.describe(),
        "arguments": {
            "video_mode": args.video_mode,
            "dry_run": args.no_write,
            "overwrite": args.overwrite,
        },
        "summary": summary,
        "warnings": warnings,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)


# ==========================================================================
# 八、主流程
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="LeRobot v3.0 关节角 -> 末端位姿转换 (URDF FK, 输出供 X-VLA 训练)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="源数据集根目录 (LeRobot v3.0)")
    parser.add_argument("-c", "--config", default=str(DEFAULT_CONFIG),
                        help=f"YAML 配置文件 (默认 {DEFAULT_CONFIG})")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="输出目录 (默认 <脚本目录>/output_ee)")
    parser.add_argument("--name", default=None,
                        help="输出数据集名称 (默认 <源数据集名>_ee)")
    parser.add_argument("--video-mode", choices=["link", "copy"], default="link",
                        help="视频复用方式: link=硬链接 (默认, 最快) / copy=复制 (跨盘)")
    parser.add_argument("--pose-format", choices=sorted(POSE_FORMATS), default=None,
                        help="覆盖 YAML 的 pose_format (xyz|xyz_rot6d|xyz_quat|xyz_euler|"
                             "xyz_axisangle|xyz_rotmat)")
    parser.add_argument("--quat-order", choices=["xyzw", "wxyz"], default=None,
                        help="覆盖 YAML 的 quat_order (仅 pose_format=xyz_quat 时生效)")
    parser.add_argument("--no-write", action="store_true",
                        help="只转换并输出摘要/日志, 不写数据集 (干跑)")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出数据集目录已存在时覆盖")
    args = parser.parse_args()

    args.config_path = Path(args.config).resolve()
    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists():
        print(f"数据集目录不存在: {dataset_root}", file=sys.stderr)
        sys.exit(1)

    out_parent = (Path(args.output_dir).resolve() if args.output_dir
                  else Path(__file__).resolve().parent / "output_ee")
    name = args.name or f"{dataset_root.name}_ee"
    out_root = out_parent / name

    # 安全保护: --overwrite 会先删除整个输出目录, 绝不能让输出与源数据集重叠
    # (例如 -o <数据集父目录> --name <源数据集名>), 否则会删掉源数据。
    if out_root == dataset_root or out_root in dataset_root.parents or dataset_root in out_root.parents:
        print(
            "输出目录与源数据集路径重叠，拒绝执行（--overwrite 会删除输出目录）:\n"
            f"  源数据集: {dataset_root}\n"
            f"  输出目录: {out_root}\n"
            f"  请用 -o 指定其他父目录，或换一个 --name",
            file=sys.stderr,
        )
        sys.exit(1)

    def progress(msg: str):
        print(msg, flush=True)

    t0 = time.time()
    progress(f"源数据集: {dataset_root}")
    progress(f"配置: {args.config_path}")
    cfg = load_config(args.config_path)
    # 命令行覆盖 YAML 的位姿格式 (便于同一个配置批量导出多种表示)
    if args.pose_format:
        cfg.pose_format = args.pose_format
    if args.quat_order:
        cfg.quat_order = args.quat_order
    info = load_info(dataset_root)
    if info.get("codebase_version") != "v3.0":
        progress(f"  [警告] codebase_version={info.get('codebase_version')!r}, 本脚本按 v3.0 格式处理")

    converter = Converter(cfg, info)

    # 每条 chain 打印它用的是哪个 URDF + 哪些关节
    for chain in cfg.chains:
        progress(f"chain {chain.name}: urdf={cfg.chain_urdf(chain)}")
        progress(f"  base={cfg.chain_base(chain) or '(URDF 根 link)'} "
                 f"-> {chain.end_effector_link}")
        progress(f"  {' -> '.join(j.name for j in chain.urdf_chain)}")

    # 每个特征打印「用哪些 chain + 保留几维原始列 + 输出维度」
    progress(f"pose_format={cfg.pose_format}")
    for spec in cfg.inputs:
        feature = spec.name
        keep = len(converter.passthrough_names[feature])
        progress(f"  {feature}: {converter.feature_dims[feature]} 维 -> "
                 f"{converter.output_dims[feature]} 维 "
                 f"(chains={[c.name for c in converter.feature_chains[feature]]}, "
                 f"原样保留 {keep} 维{': ' + ', '.join(converter.passthrough_names[feature]) if keep else ''})")
    for w in converter.warnings:
        progress(f"  [警告] {w}")

    # 逐维含义 (与输出的数值列一一对应, 同时写进转换日志)
    for spec in cfg.inputs:
        progress(f"  {spec.name} 每维含义:")
        for i, doc in enumerate(converter.output_docs[spec.name]):
            progress(f"    [{i:2d}] {doc}")

    if not args.no_write:
        if out_root.exists():
            if args.overwrite:
                progress(f"覆盖已有输出: {out_root}")
                rmtree_retry(out_root)
            else:
                print(f"输出目录已存在 (用 --overwrite 覆盖): {out_root}", file=sys.stderr)
                sys.exit(1)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "meta").mkdir(parents=True, exist_ok=True)
        n_vid = link_videos(dataset_root, out_root, args.video_mode, progress)
        progress(f"复用视频文件 {n_vid} 个 ({args.video_mode})")
        tasks_src = dataset_root / "meta" / "tasks.parquet"
        if tasks_src.exists():
            shutil.copy2(tasks_src, out_root / "meta" / "tasks.parquet")

    progress("读取并转换 data parquet ...")
    episode_values, input_ranges = rewrite_data_files(
        dataset_root, None if args.no_write else out_root, converter, cfg, progress)

    # 关节范围核对 (单位/符号/零位)
    limit_warnings = check_urdf_limits(converter, cfg, input_ranges)
    for w in limit_warnings:
        progress(f"  [警告] {w}")

    episode_stats = compute_episode_stats(episode_values, progress)

    summary = {
        "episodes": len(episode_values),
        "frames": int(sum(v[next(iter(v))].shape[0] for v in episode_values.values())),
        "inputs": [
            {
                "name": spec.name,
                "source_dim": converter.feature_dims[spec.name],
                "output_dim": converter.output_dims[spec.name],
                "output_names": converter.output_names[spec.name],
                "output_dimensions": converter.output_docs[spec.name],
                "passthrough_columns": converter.passthrough_names[spec.name],
            }
            for spec in cfg.inputs
        ],
        "input_value_ranges": {
            feat: {"min": lo.round(4).tolist(), "max": hi.round(4).tolist()}
            for feat, (lo, hi) in input_ranges.items()
        },
    }

    if not args.no_write:
        stats_features = list(cfg.input_names)
        if cfg.keep_joint_state:
            stats_features.append(cfg.joint_state_feature)

        progress("重写 meta/episodes ...")
        rewrite_episodes_meta(dataset_root, out_root, episode_stats, stats_features, progress)

        progress("更新 meta/info.json ...")
        out_info = build_output_info(info, cfg, converter)
        with open(out_root / "meta" / "info.json", "w", encoding="utf-8") as f:
            json.dump(out_info, f, ensure_ascii=False, indent=2)

        progress("更新 meta/stats.json ...")
        global_stats = load_stats(dataset_root) or {}
        if not global_stats:
            progress("  [警告] 源数据集缺少 meta/stats.json: 新 stats.json 只含被转换特征, "
                     "视频/时间戳等统计量将缺失")
        global_stats.update(
            aggregate_stats([episode_stats[ep] for ep in sorted(episode_stats)]))
        write_stats(global_stats, out_root)

        progress(f"输出数据集: {out_root}")

    # 日志: 始终写到输出父目录 (干跑也保留一份)
    log_dir = out_parent
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}_convert_log.json"
    write_conversion_log(log_path, dataset_root, None if args.no_write else out_root,
                         cfg, converter, info, args, summary,
                         converter.warnings + limit_warnings)

    progress("-" * 60)
    progress(f"完成, 用时 {time.time() - t0:.1f}s")
    progress(f"episode={summary['episodes']}, frames={summary['frames']}")
    for item in summary["inputs"]:
        progress(f"  {item['name']}: {item['source_dim']} -> {item['output_dim']} 维")
    progress(f"转换日志: {log_path}")
    if args.no_write:
        progress("干跑模式 (--no-write): 未写数据集。")
    else:
        progress("下一步: 用 X-VLA 训练, 例如 --policy.action_mode=auto --policy.max_action_dim=20")
        progress("  详见 joint_to_ee/README.md 的「2. 输入 / 3. 输出 / 5. 使用方法」")


if __name__ == "__main__":
    main()
