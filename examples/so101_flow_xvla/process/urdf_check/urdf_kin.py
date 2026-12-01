"""
极简 URDF 运动学 (Python 标准库 + numpy)
==========================================================================

只做三件事：
    1. 解析 URDF 的 link/joint 树 (origin / axis / limit / mimic)；
    2. 给定关节值做全树正运动学 (FK)，返回每个 link 的 4x4 位姿；
    3. 给出关节原点、连杆线段、任意两点的距离。

不加载 mesh，不依赖 placo/pybullet/trimesh/matplotlib。
URDF 约定：长度米、角度弧度、fixed-axis rpy (R = Rz @ Ry @ Rx)。

被 urdf_viewer.py 和 urdf_probe.py 共用。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOVABLE_TYPES = {"revolute", "continuous", "prismatic"}


# ==========================================================================
# 一、数学工具
# ==========================================================================
def _vec3(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"期望 3 个数值, 实际: {text!r}")
    return np.array(parts, dtype=np.float64)


def _scale3(text: str | None) -> np.ndarray:
    """mesh scale 允许 1 个或 3 个数值。"""
    if not text:
        return np.ones(3, dtype=np.float64)
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) == 1:
        return np.full(3, parts[0], dtype=np.float64)
    if len(parts) == 3:
        return np.array(parts, dtype=np.float64)
    raise ValueError(f"期望 1 或 3 个 scale 数值, 实际: {text!r}")


def _rgba(text: str) -> tuple[float, float, float, float]:
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) == 3:
        parts.append(1.0)
    if len(parts) != 4:
        raise ValueError(f"期望 rgba 3 或 4 个数值, 实际: {text!r}")
    return tuple(parts)  # type: ignore[return-value]


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> 3x3, 即 Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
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
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def axis_rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """绕任意轴旋转 angle 弧度 (罗德里格斯公式)。"""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis / norm
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """3x3 -> roll/pitch/yaw (弧度)。接近万向锁时 roll/yaw 只作参考。"""
    sp = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = math.asin(float(sp))
    cp = math.sqrt(max(1.0 - float(sp) ** 2, 0.0))
    if cp > 1e-8:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


# ==========================================================================
# 二、URDF 数据
# ==========================================================================
@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float | None = None
    upper: float | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def movable(self) -> bool:
        return self.type in MOVABLE_TYPES

    @property
    def origin_transform(self) -> np.ndarray:
        return make_transform(rpy_to_matrix(self.rpy), self.xyz)


@dataclass
class Visual:
    """URDF <visual> 的几何信息（mesh 或 box/cylinder/sphere）。"""

    link: str
    kind: str                      # mesh | box | cylinder | sphere
    origin_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    origin_rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    filename: str | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    color: tuple[float, float, float, float] | None = None
    size: np.ndarray | None = None     # box
    radius: float | None = None        # cylinder / sphere
    length: float | None = None        # cylinder

    @property
    def origin_transform(self) -> np.ndarray:
        return make_transform(rpy_to_matrix(self.origin_rpy), self.origin_xyz)


class UrdfModel:
    """URDF 树 + FK。支持多根 (少见)，但通常只有一个根 link。"""

    def __init__(self, urdf_path: str | Path):
        self.path = Path(urdf_path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"URDF 不存在: {self.path}")

        root_el = ET.parse(self.path).getroot()
        if root_el.tag != "robot":
            raise ValueError(f"不是 URDF (根节点应为 <robot>): {self.path}")

        # 机器人级材质: <material name="x"><color rgba="..."/></material>
        self.materials: dict[str, tuple[float, float, float, float]] = {}
        for mat in root_el.findall("material"):
            name = mat.get("name")
            color_el = mat.find("color")
            if name and color_el is not None and color_el.get("rgba"):
                self.materials[name] = _rgba(color_el.get("rgba"))

        links: set[str] = set()
        for el in root_el.findall("link"):
            name = el.get("name")
            if name:
                links.add(name)

        self.joints: dict[str, Joint] = {}
        self.parent_joint: dict[str, Joint] = {}
        self.children: dict[str, list[Joint]] = {}

        for el in root_el.findall("joint"):
            name = el.get("name")
            parent_el = el.find("parent")
            child_el = el.find("child")
            if not name or parent_el is None or child_el is None:
                continue
            parent = parent_el.get("link")
            child = child_el.get("link")
            if not parent or not child:
                continue
            links.add(parent)
            links.add(child)

            origin = el.find("origin")
            axis_el = el.find("axis")
            limit = el.find("limit")
            mimic = el.find("mimic")
            joint = Joint(
                name=name,
                type=(el.get("type") or "fixed").lower(),
                parent=parent,
                child=child,
                xyz=_vec3(origin.get("xyz") if origin is not None else None, (0, 0, 0)),
                rpy=_vec3(origin.get("rpy") if origin is not None else None, (0, 0, 0)),
                axis=_vec3(axis_el.get("xyz") if axis_el is not None else None, (1, 0, 0)),
                lower=float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else None,
                upper=float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else None,
                mimic_joint=mimic.get("joint") if mimic is not None else None,
                mimic_multiplier=float(mimic.get("multiplier", 1.0)) if mimic is not None else 1.0,
                mimic_offset=float(mimic.get("offset", 0.0)) if mimic is not None else 0.0,
            )
            self.joints[name] = joint
            self.parent_joint[child] = joint
            self.children.setdefault(parent, []).append(joint)

        self.links = sorted(links)
        self.roots = sorted(l for l in self.links if l not in self.parent_joint)
        if not self.roots:
            raise ValueError(f"URDF 没有根 link (可能存在环形关节): {self.path}")
        self.root = self.roots[0]

        # <visual> 几何 (仅用于 viewer 外观显示；不参与 FK)
        self.visuals: list[Visual] = []
        for link_el in root_el.findall("link"):
            link_name = link_el.get("name")
            if not link_name:
                continue
            for v_el in link_el.findall("visual"):
                origin = v_el.find("origin")
                geom = v_el.find("geometry")
                if geom is None:
                    continue
                xyz = _vec3(origin.get("xyz") if origin is not None else None, (0, 0, 0))
                rpy = _vec3(origin.get("rpy") if origin is not None else None, (0, 0, 0))

                color = None
                mat = v_el.find("material")
                if mat is not None:
                    color_el = mat.find("color")
                    if color_el is not None and color_el.get("rgba"):
                        color = _rgba(color_el.get("rgba"))
                    elif mat.get("name") in self.materials:
                        color = self.materials[mat.get("name")]

                mesh = geom.find("mesh")
                box = geom.find("box")
                cyl = geom.find("cylinder")
                sph = geom.find("sphere")
                if mesh is not None and mesh.get("filename"):
                    self.visuals.append(Visual(
                        link=link_name, kind="mesh", origin_xyz=xyz, origin_rpy=rpy,
                        filename=mesh.get("filename"),
                        scale=_scale3(mesh.get("scale")), color=color))
                elif box is not None:
                    self.visuals.append(Visual(
                        link=link_name, kind="box", origin_xyz=xyz, origin_rpy=rpy,
                        size=_vec3(box.get("size"), (0.05, 0.05, 0.05)), color=color))
                elif cyl is not None:
                    self.visuals.append(Visual(
                        link=link_name, kind="cylinder", origin_xyz=xyz, origin_rpy=rpy,
                        radius=float(cyl.get("radius", 0.02)),
                        length=float(cyl.get("length", 0.05)), color=color))
                elif sph is not None:
                    self.visuals.append(Visual(
                        link=link_name, kind="sphere", origin_xyz=xyz, origin_rpy=rpy,
                        radius=float(sph.get("radius", 0.02)), color=color))

    # ------------------------------------------------------------------
    # FK
    # ------------------------------------------------------------------
    def _resolve_q(self, joint: Joint, q: dict[str, float],
                   cache: dict[str, float], stack: set[str]) -> float:
        """显式 q 优先；否则按 mimic 递归；再否则 0。"""
        if joint.name in q:
            return float(q[joint.name])
        if joint.name in cache:
            return cache[joint.name]
        if joint.name in stack:
            return 0.0
        stack.add(joint.name)
        if joint.mimic_joint and joint.mimic_joint in self.joints:
            src = self._resolve_q(self.joints[joint.mimic_joint], q, cache, stack)
            value = joint.mimic_multiplier * src + joint.mimic_offset
        else:
            value = 0.0
        stack.discard(joint.name)
        cache[joint.name] = value
        return value

    def fk(self, q: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """返回 {link_name: 4x4 T_world_link}。q 的键是 URDF 关节名。"""
        q = q or {}
        transforms: dict[str, np.ndarray] = {}
        cache: dict[str, float] = {}

        def rec(link: str, T_parent: np.ndarray) -> None:
            transforms[link] = T_parent
            for joint in self.children.get(link, []):
                qv = self._resolve_q(joint, q, cache, set())
                T = T_parent @ joint.origin_transform
                if joint.type in ("revolute", "continuous"):
                    T = T @ make_transform(axis_rotation_matrix(joint.axis, qv), np.zeros(3))
                elif joint.type == "prismatic":
                    T = T @ make_transform(np.eye(3), joint.axis * qv)
                # fixed: 只应用 origin
                rec(joint.child, T)

        for root in self.roots:
            rec(root, np.eye(4))
        return transforms

    def joint_origins(self, transforms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """每个关节原点 (旋转中心) 在世界系的位置。"""
        points: dict[str, np.ndarray] = {}
        for joint in self.joints.values():
            T_parent = transforms.get(joint.parent)
            if T_parent is None:
                continue
            p = T_parent @ np.array([joint.xyz[0], joint.xyz[1], joint.xyz[2], 1.0])
            points[joint.name] = p[:3]
        return points

    def segments(self, transforms: dict[str, np.ndarray]) -> list[dict]:
        """
        画骨架用的线段：从父关节原点 (或 base 原点) 到当前关节原点。
        对串联臂来说，这些线段的长度就是相邻关节轴之间的距离 (连杆长度)。
        """
        origins = self.joint_origins(transforms)
        out: list[dict] = []
        for joint in self.joints.values():
            if joint.parent in self.parent_joint:
                start = origins[self.parent_joint[joint.parent].name]
            else:
                start = np.zeros(3, dtype=np.float64)
            out.append({"joint": joint.name, "start": start, "end": origins[joint.name]})
        return out

    # ------------------------------------------------------------------
    # 链
    # ------------------------------------------------------------------
    def chain_joints(self, end_link: str, base_link: str | None = None) -> list[Joint]:
        """返回 base_link -> end_link 的关节列表 (顺序: base 到末端)。"""
        if end_link not in self.links:
            hint = ", ".join(self.links[:20])
            raise ValueError(f"URDF 里没有 link {end_link!r}; 示例: {hint}")

        rev: list[Joint] = []
        link = end_link
        visited: set[str] = set()
        while link in self.parent_joint:
            if link in visited:
                raise ValueError(f"URDF 存在环形链: {link}")
            visited.add(link)
            joint = self.parent_joint[link]
            rev.append(joint)
            link = joint.parent
        chain = rev[::-1]

        if base_link is not None and base_link != link:
            path = [link] + [j.child for j in chain]
            if base_link not in path:
                raise ValueError(f"base_link {base_link!r} 不在 {link!r} -> {end_link!r} 的链上")
            chain = chain[path.index(base_link):]
        return chain

    def link_lengths(self, q: dict[str, float] | None,
                     chain: list[Joint], base_link: str | None = None) -> list[dict]:
        """链上相邻关节原点之间的距离 (米)。"""
        transforms = self.fk(q)
        origins = self.joint_origins(transforms)
        if base_link and base_link in transforms:
            prev_point = transforms[base_link][:3, 3]
            prev_name = base_link
        else:
            prev_point = np.zeros(3, dtype=np.float64)
            prev_name = "base"
        out: list[dict] = []
        for joint in chain:
            point = origins.get(joint.name)
            if point is None:
                continue
            out.append({
                "from": prev_name,
                "to": joint.name,
                "length_m": float(np.linalg.norm(point - prev_point)),
            })
            prev_name = joint.name
            prev_point = point
        return out

    def leaves(self) -> list[str]:
        return sorted(l for l in self.links if l not in self.children)
