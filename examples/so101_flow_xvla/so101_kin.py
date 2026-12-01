"""
SO-101 末端运动学（纯 numpy）：URDF 解析 + FK + DLS IK + 位姿编解码
==========================================================================

给 record / replay / infer 共用，不依赖 lerobot：
    * 从 URDF 截取 base_link -> end_effector_link 的串联链（fixed 关节自动折叠）；
    * FK：输出末端位姿（多种格式）与雅可比，单帧几十微秒；
    * IK：阻尼最小二乘（DLS）+ 关节限位 + 步长限幅 + 热启动（用当前关节角作种子）；
    * 位姿编解码与 joint_to_ee/convert_joint_to_ee.py 完全一致，可直接复用已转换的数据集。

姿态不可全达（SO-101 只有 5 个臂关节）时，IK 采用「位置优先 + 零空间修姿态」的分层策略：
先精确跟踪末端位置，再用剩余自由度尽量贴合姿态，避免两者互相抵消导致位置跟不上。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# 位姿格式 -> 维度（与 joint_to_ee 保持一致）
POSE_FORMATS = {
    "xyz": 3,
    "xyz_rot6d": 9,
    "xyz_quat": 7,
    "xyz_euler": 6,
    "xyz_axisangle": 6,
    "xyz_rotmat": 12,
}

# 关节值 -> URDF 标准单位（rad / m）的换算系数
UNIT_SCALE = {"rad": 1.0, "deg": math.pi / 180.0, "m": 1.0, "mm": 0.001}

MOVABLE_TYPES = {"revolute", "continuous", "prismatic"}


# ==========================================================================
# 一、旋转工具（与 convert_joint_to_ee.py 的定义一致）
# ==========================================================================
def rpy_to_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> 3x3，R = Rz @ Ry @ Rx。"""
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


def axis_angle_to_matrix(v) -> np.ndarray:
    """轴角向量（模长 = 弧度）-> 3x3（罗德里格斯）。"""
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def rotation_axis(axis, angle: float) -> np.ndarray:
    """绕单位轴旋转 angle 弧度（axis 已归一化）。"""
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    sp = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sp)
    cp = math.sqrt(max(1.0 - sp * sp, 0.0))
    if cp > 1e-8:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 -> (x, y, z, w)，统一 w >= 0。"""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        S = math.sqrt(max(trace + 1.0, 1e-12)) * 2.0
        q = [(m21 - m12) / S, (m02 - m20) / S, (m10 - m01) / S, 0.25 * S]
    elif m00 >= m11 and m00 >= m22:
        S = math.sqrt(max(1.0 + m00 - m11 - m22, 1e-12)) * 2.0
        q = [0.25 * S, (m01 + m10) / S, (m02 + m20) / S, (m21 - m12) / S]
    elif m11 >= m22:
        S = math.sqrt(max(1.0 + m11 - m00 - m22, 1e-12)) * 2.0
        q = [(m01 + m10) / S, 0.25 * S, (m12 + m21) / S, (m02 - m20) / S]
    else:
        S = math.sqrt(max(1.0 + m22 - m00 - m11, 1e-12)) * 2.0
        q = [(m02 + m20) / S, (m12 + m21) / S, 0.25 * S, (m10 - m01) / S]
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    if q[3] < 0.0:
        q = -q
    return q


def quat_to_matrix(q, order: str = "xyzw") -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if order == "wxyz":
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_to_axisangle(q) -> np.ndarray:
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    angle = 2.0 * math.acos(w)
    if den < 1e-8:
        return np.zeros(3)
    return np.asarray(q[:3], dtype=np.float64) * (angle / den)


def rot6d_to_matrix(v) -> np.ndarray:
    """6D 旋转（R 的前两列）-> 3x3，Gram-Schmidt 正交化。"""
    a = np.asarray(v[:3], dtype=np.float64)
    b = np.asarray(v[3:6], dtype=np.float64)
    na = np.linalg.norm(a)
    a = a / na if na > 1e-12 else np.array([1.0, 0.0, 0.0])
    b = b - np.dot(a, b) * a
    nb = np.linalg.norm(b)
    b = b / nb if nb > 1e-12 else np.array([0.0, 1.0, 0.0])
    c = np.cross(a, b)
    return np.column_stack([a, b, c])


# ==========================================================================
# 二、URDF 解析
# ==========================================================================
def _vec3(text, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"期望 3 个数值, 实际: {text!r}")
    return np.array(parts, dtype=np.float64)


def _parse_urdf_joints(urdf_path: Path) -> dict:
    root = ET.parse(str(urdf_path)).getroot()
    joints = {}
    for el in root.findall("joint"):
        origin = el.find("origin")
        axis_el = el.find("axis")
        limit_el = el.find("limit")
        lower = upper = None
        if limit_el is not None:
            if limit_el.get("lower") is not None:
                lower = float(limit_el.get("lower"))
            if limit_el.get("upper") is not None:
                upper = float(limit_el.get("upper"))
        joints[el.get("name")] = {
            "name": el.get("name"),
            "type": el.get("type"),
            "parent": el.find("parent").get("link"),
            "child": el.find("child").get("link"),
            "xyz": _vec3(origin.get("xyz") if origin is not None else None),
            "rpy": _vec3(origin.get("rpy") if origin is not None else None),
            "axis": _vec3(axis_el.get("xyz") if axis_el is not None else None, (0.0, 0.0, 1.0)),
            "lower": lower,
            "upper": upper,
        }
    return joints


def _chain_to(joints: dict, base_link: str | None, ee_link: str) -> list[dict]:
    """返回 base_link(或 URDF 根) -> ee_link 的关节链（顺序：根 -> 末端）。"""
    by_child = {j["child"]: j for j in joints.values()}
    chain: list[dict] = []
    link = ee_link
    while link in by_child:
        joint = by_child[link]
        chain.append(joint)
        parent = joint["parent"]
        if base_link is not None and parent == base_link:
            break
        if parent not in by_child:
            if base_link is not None and parent != base_link:
                raise ValueError(f"base_link={base_link!r} 不在到 {ee_link!r} 的链上")
            break
        link = parent
    if not chain:
        raise ValueError(f"URDF 中找不到以 {ee_link!r} 为末端的关节链")
    chain.reverse()
    return chain


# ==========================================================================
# 三、运动学主体
# ==========================================================================
class SO101Kinematics:
    """单臂 FK / IK。

    joint_map: {LeRobot 电机名: URDF 关节名 或 {joint, unit, scale, offset}}
    """

    def __init__(
        self,
        urdf_path: str | Path,
        joint_map: dict,
        *,
        base_link: str | None = "base",
        end_effector_link: str = "jaw",
        pose_format: str = "xyz_rot6d",
        quat_order: str = "xyzw",
        joint_unit: str = "deg",
        tool_xyz=(0.0, 0.0, 0.0),
        tool_rpy=(0.0, 0.0, 0.0),
        gripper: dict | None = None,
        ik_cfg: dict | None = None,
    ):
        self.urdf_path = Path(urdf_path)
        self.pose_format = pose_format
        if pose_format not in POSE_FORMATS:
            raise ValueError(f"未知 pose_format={pose_format!r}，可选 {sorted(POSE_FORMATS)}")
        self.pose_dim = POSE_FORMATS[pose_format]
        self.quat_order = quat_order

        # ---- 电机（LeRobot 列）顺序与映射 ----
        # joints 只写参与 FK 的臂关节；夹爪列由 gripper.dataset 指定，只占向量末维、不进 FK。
        gripper_key = (gripper or {}).get("dataset")
        self.motor_names: list[str] = list(joint_map.keys())
        if gripper_key and gripper_key not in self.motor_names:
            self.motor_names.append(gripper_key)
        self.gripper = gripper or None
        self.gripper_index = self.motor_names.index(gripper_key) if gripper_key else -1

        self.arm_motor_names = [m for m in self.motor_names if m != gripper_key]
        self.arm_idx = np.array([self.motor_names.index(m) for m in self.arm_motor_names], dtype=int)
        n = len(self.arm_motor_names)
        self.n = n  # IK 自由度（只数臂关节）
        urdf_names, muls, offs = [], np.ones(n), np.zeros(n)
        for i, motor in enumerate(self.arm_motor_names):
            spec = joint_map.get(motor)
            if isinstance(spec, str):
                spec = {"joint": spec}
            if not spec or "joint" not in spec:
                raise ValueError(f"关节 {motor!r} 缺少 URDF 关节名")
            urdf_names.append(str(spec["joint"]))
            unit = spec.get("unit", joint_unit)
            if unit not in UNIT_SCALE:
                raise ValueError(f"未知关节单位 {unit!r}（{motor}）")
            muls[i] = UNIT_SCALE[unit] * float(spec.get("scale", 1.0))
            offs[i] = float(spec.get("offset", 0.0))
        self._mul = muls
        self._off = offs
        self.urdf_joint_names = urdf_names

        # ---- 夹爪（只做归一化/反归一化，不参与 FK）----
        self.gripper_mode = "raw"
        self.gripper_min, self.gripper_max = 0.0, 1.0
        if self.gripper:
            self.gripper_mode = self.gripper.get("mode", "norm")
            self.gripper_min = float(self.gripper.get("min", 0.0))
            self.gripper_max = float(self.gripper.get("max", 1.0))
        self.action_dim = self.pose_dim + (1 if self.gripper else 0)

        # ---- URDF 链 ----
        joints = _parse_urdf_joints(self.urdf_path)
        chain = _chain_to(joints, base_link, end_effector_link)
        name_to_idx = {name: i for i, name in enumerate(urdf_names)}
        self.segments = []
        self._lower = np.full(n, -np.inf)
        self._upper = np.full(n, np.inf)
        for j in chain:
            R = rpy_to_matrix(j["rpy"])
            seg = {
                "t": j["xyz"],
                "R": R,
                "type": j["type"],
                "axis": j["axis"] / (np.linalg.norm(j["axis"]) + 1e-12),
                "qi": name_to_idx.get(j["name"], -1),
            }
            self.segments.append(seg)
            if seg["qi"] >= 0 and j["type"] in MOVABLE_TYPES:
                if j["lower"] is not None:
                    self._lower[seg["qi"]] = j["lower"]
                if j["upper"] is not None:
                    self._upper[seg["qi"]] = j["upper"]
        self.tool_R = rpy_to_matrix(tool_rpy)
        self.tool_t = np.asarray(tool_xyz, dtype=np.float64)

        # ---- IK 参数 ----
        ik_cfg = ik_cfg or {}
        self.ik_max_iters = int(ik_cfg.get("max_iters", 30))
        self.ik_tol_pos = float(ik_cfg.get("tol_pos", 5e-4))          # m
        self.ik_tol_rot = float(ik_cfg.get("tol_rot", 5e-3))          # rad
        self.ik_damping = float(ik_cfg.get("damping", 0.01))
        self.ik_max_dq = math.radians(float(ik_cfg.get("max_dq_deg", 12.0)))
        self.ik_use_limits = bool(ik_cfg.get("use_limits", True))
        # 逐帧控制用的抗抖参数（见 IKTracker）
        self.ik_deadband_deg = max(0.0, float(ik_cfg.get("deadband_deg", 0.25)))
        self.ik_max_step_deg = max(0.0, float(ik_cfg.get("max_step_deg", 8.0)))
        margin = math.radians(float(ik_cfg.get("limit_margin_deg", 1.0)))
        self._lim_lo = self._lower + margin
        self._lim_hi = self._upper - margin
        bad = self._lim_lo > self._lim_hi
        if np.any(bad):
            self._lim_lo[bad] = self._lower[bad]
            self._lim_hi[bad] = self._upper[bad]

    # ---------------- 单位换算 ----------------
    def _full_vector(self, q_motor) -> np.ndarray:
        """接受「全电机向量」或「仅臂关节向量」，统一成全电机向量。"""
        q = np.asarray(q_motor, dtype=np.float64).reshape(-1)
        if q.size == len(self.motor_names):
            return q
        full = np.zeros(len(self.motor_names), dtype=np.float64)
        full[self.arm_idx] = q[: self.n]
        return full

    def to_rad(self, q_motor) -> np.ndarray:
        q = self._full_vector(q_motor)[self.arm_idx]
        return q * self._mul + self._off

    def to_motor(self, q_rad) -> np.ndarray:
        return (np.asarray(q_rad, dtype=np.float64) - self._off) / self._mul

    # ---------------- 正运动学 ----------------
    def fk(self, q_motor):
        """返回 (p_ee (3,), R_ee (3,3))；q_motor 为电机原始量纲（如度）。"""
        q = self.to_rad(q_motor)
        p = np.zeros(3)
        R = np.eye(3)
        for seg in self.segments:
            p = p + R @ seg["t"]
            R = R @ seg["R"]
            k = seg["qi"]
            if k >= 0 and seg["type"] in ("revolute", "continuous"):
                R = R @ rotation_axis(seg["axis"], q[k])
            elif k >= 0 and seg["type"] == "prismatic":
                p = p + R @ (seg["axis"] * q[k])
        return p + R @ self.tool_t, R @ self.tool_R

    def fk_jac(self, q_rad):
        """FK + 雅可比（世界系）。返回 p, R, Jp(3xn), Jr(3xn)。"""
        p = np.zeros(3)
        R = np.eye(3)
        pts = np.zeros((self.n, 3))
        axes = np.zeros((self.n, 3))
        for seg in self.segments:
            p = p + R @ seg["t"]
            R = R @ seg["R"]
            k = seg["qi"]
            if k >= 0:
                pts[k] = p
                axes[k] = R @ seg["axis"]
                if seg["type"] in ("revolute", "continuous"):
                    R = R @ rotation_axis(seg["axis"], q_rad[k])
                elif seg["type"] == "prismatic":
                    p = p + R @ (seg["axis"] * q_rad[k])
        p_ee = p + R @ self.tool_t
        R_ee = R @ self.tool_R
        Jp = np.cross(axes, p_ee[None, :] - pts).T  # (3, n)
        Jr = axes.T
        return p_ee, R_ee, Jp, Jr

    # ---------------- 位姿编解码 ----------------
    def encode_pose(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        fmt = self.pose_format
        if fmt == "xyz":
            return p.copy()
        if fmt == "xyz_rot6d":
            rot = np.concatenate([R[:, 0], R[:, 1]])
        elif fmt == "xyz_rotmat":
            rot = R.reshape(9)
        elif fmt == "xyz_quat":
            q = matrix_to_quat(R)
            rot = q[[3, 0, 1, 2]] if self.quat_order == "wxyz" else q
        elif fmt == "xyz_euler":
            rot = matrix_to_rpy(R)
        else:  # xyz_axisangle
            rot = quat_to_axisangle(matrix_to_quat(R))
        return np.concatenate([p, rot])

    def decode_pose(self, vec) -> tuple[np.ndarray, np.ndarray]:
        vec = np.asarray(vec, dtype=np.float64).reshape(-1)
        if vec.size < self.pose_dim:
            raise ValueError(f"位姿维度不足: 需要 {self.pose_dim}, 实际 {vec.size}")
        p = vec[:3].copy()
        v = vec[3 : self.pose_dim]
        fmt = self.pose_format
        if fmt == "xyz":
            R = np.eye(3)
        elif fmt == "xyz_rot6d":
            R = rot6d_to_matrix(v)
        elif fmt == "xyz_rotmat":
            R = v.reshape(3, 3)
        elif fmt == "xyz_quat":
            q = np.array([v[1], v[2], v[3], v[0]]) if self.quat_order == "wxyz" else v
            R = quat_to_matrix(q)
        elif fmt == "xyz_euler":
            R = rpy_to_matrix(v)
        else:
            R = axis_angle_to_matrix(v)
        return p, R

    def apply_gripper(self, value: float) -> float:
        if self.gripper_mode == "raw":
            return float(value)
        span = self.gripper_max - self.gripper_min
        if abs(span) < 1e-12:
            raise ValueError("gripper.mode=norm 时 min 与 max 不能相等")
        return float(np.clip((value - self.gripper_min) / span, 0.0, 1.0))

    def unapply_gripper(self, value: float) -> float:
        if self.gripper_mode == "raw":
            return float(value)
        return float(value) * (self.gripper_max - self.gripper_min) + self.gripper_min

    # ---------------- 对外接口 ----------------
    def pose_from_values(self, values: dict) -> np.ndarray:
        """{电机名.pos: 值} -> 末端向量（姿态 + 可选夹爪）。"""
        q = np.array([float(values[n]) for n in self.motor_names], dtype=np.float64)
        p, R = self.fk(q)
        out = self.encode_pose(p, R)
        if self.gripper:
            out = np.append(out, self.apply_gripper(q[self.gripper_index]))
        return out

    def pose_from_array(self, q_motor) -> np.ndarray:
        q = self._full_vector(q_motor)
        p, R = self.fk(q)
        out = self.encode_pose(p, R)
        if self.gripper:
            out = np.append(out, self.apply_gripper(q[self.gripper_index]))
        return out

    def ik(self, target_pose, seed_motor=None) -> tuple[np.ndarray, dict]:
        """末端向量 -> 电机原始量纲（度）。seed_motor 建议传上一帧命令（热启动）。

        位置优先：先解位置，再用零空间尽量贴合姿态；姿态不可全达时 rot_err 会有残差。
        返回 (q_motor_full, info)，info 含 pos_err(m) / rot_err(rad) / iters / converged。
        """
        p_t, R_t = self.decode_pose(target_pose)
        if seed_motor is None:
            q_seed = np.zeros(len(self.motor_names))
        else:
            q_seed = self._full_vector(seed_motor).copy()
        q_rad = self.to_rad(q_seed)

        lam2_p = self.ik_damping * self.ik_damping * np.eye(3)
        best = None
        pos_err = rot_err = float("inf")
        it = 0
        for it in range(self.ik_max_iters):
            p, R, Jp, Jr = self.fk_jac(q_rad)
            dp = p_t - p
            drot = 0.5 * (
                np.cross(R[:, 0], R_t[:, 0])
                + np.cross(R[:, 1], R_t[:, 1])
                + np.cross(R[:, 2], R_t[:, 2])
            )
            pos_err = float(np.linalg.norm(dp))
            rot_err = float(np.linalg.norm(drot))
            score = pos_err  # 位置优先：候选解只按位置残差挑，姿态不参与排序
            if best is None or score < best[0]:
                best = (score, q_rad.copy())
            if pos_err < self.ik_tol_pos and rot_err < self.ik_tol_rot:
                break
            # 一级：位置优先。5 自由度臂满足不了 6 维位姿，若位置/姿态同权，
            # 两者会在某些方向上互相抵消，位置完全跟不上（如 +x 方向不动）。
            dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + lam2_p, dp)
            # 二级：只在不影响位置收益的零空间里尽量修姿态
            if self.n > 3:
                Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + lam2_p)
                null = np.eye(self.n) - Jp_pinv @ Jp
                Jn = Jr @ null
                dq = dq + null @ (
                    Jn.T @ np.linalg.solve(Jn @ Jn.T + lam2_p, drot - Jr @ dq)
                )
            step = float(np.max(np.abs(dq))) if dq.size else 0.0
            if step < 1e-9:  # 已到可达边界，再迭代也不会动
                break
            if step > self.ik_max_dq:
                dq *= self.ik_max_dq / step
            q_rad = q_rad + dq
            if self.ik_use_limits:
                q_rad = np.clip(q_rad, self._lim_lo, self._lim_hi)

        if best is not None:
            q_rad = best[1]
        converged = pos_err < self.ik_tol_pos and rot_err < self.ik_tol_rot
        if not converged and best is not None:
            p, R, _, _ = self.fk_jac(q_rad)
            pos_err = float(np.linalg.norm(p_t - p))
            rot_err = float(
                np.linalg.norm(
                    0.5
                    * (
                        np.cross(R[:, 0], R_t[:, 0])
                        + np.cross(R[:, 1], R_t[:, 1])
                        + np.cross(R[:, 2], R_t[:, 2])
                    )
                )
            )
        q_out = q_seed.copy()
        q_out[self.arm_idx] = self.to_motor(q_rad)
        if self.gripper:
            vec = np.asarray(target_pose, dtype=np.float64).reshape(-1)
            g = vec[self.pose_dim] if vec.size > self.pose_dim else q_seed[self.gripper_index]
            q_out[self.gripper_index] = self.unapply_gripper(g)
        return q_out, {
            "pos_err": pos_err,
            "rot_err": rot_err,
            "iters": it + 1,
            "converged": converged,
        }

    # ---------------- 特征命名 ----------------
    def feature_names(self, prefix: str = "ee") -> list[str]:
        p = prefix + "."
        names = [p + "pos.x_m", p + "pos.y_m", p + "pos.z_m"]
        fmt = self.pose_format
        if fmt == "xyz_rot6d":
            names += [p + f"rot6d.R{r}{c}" for r, c in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))]
        elif fmt == "xyz_quat":
            units = ["w", "x", "y", "z"] if self.quat_order == "wxyz" else ["x", "y", "z", "w"]
            names += [p + f"quat.{u}" for u in units]
        elif fmt == "xyz_euler":
            names += [p + "euler.roll_rad", p + "euler.pitch_rad", p + "euler.yaw_rad"]
        elif fmt == "xyz_axisangle":
            names += [p + "axisangle.kx_rad", p + "axisangle.ky_rad", p + "axisangle.kz_rad"]
        elif fmt == "xyz_rotmat":
            names += [p + f"rotmat.R{r}{c}" for r in range(3) for c in range(3)]
        if self.gripper:
            names.append(p + ("gripper_norm" if self.gripper_mode == "norm" else "gripper_raw"))
        return names

    def dataset_feature(self) -> dict:
        return {"dtype": "float32", "shape": (self.action_dim,), "names": self.feature_names()}


# ==========================================================================
# 四、从 YAML 配置构造
# ==========================================================================
def build_kinematics_from_cfg(cfg: dict | None, base_dir: str | Path | None = None):
    """按 yaml 的 ee: 段构造 SO101Kinematics；enabled=false 或 cfg 为空返回 None。"""
    if not cfg or not cfg.get("enabled", False):
        return None
    joints = cfg.get("joints")
    if not joints:
        raise ValueError("ee.joints 未配置（需要 {电机名: URDF 关节名}）")
    urdf = Path(cfg.get("urdf", ""))
    if not urdf.is_absolute():
        urdf = (Path(base_dir) if base_dir else Path.cwd()) / urdf
    urdf = urdf.resolve()
    if not urdf.exists():
        raise FileNotFoundError(f"ee.urdf 不存在: {urdf}")
    return SO101Kinematics(
        urdf,
        joints,
        base_link=cfg.get("base_link", "base"),
        end_effector_link=cfg.get("end_effector_link", "jaw"),
        pose_format=cfg.get("pose_format", "xyz_rot6d"),
        quat_order=cfg.get("quat_order", "xyzw"),
        joint_unit=cfg.get("joint_unit", "deg"),
        tool_xyz=cfg.get("tool_xyz", (0.0, 0.0, 0.0)),
        tool_rpy=cfg.get("tool_rpy", (0.0, 0.0, 0.0)),
        gripper=cfg.get("gripper"),
        ik_cfg=cfg.get("ik"),
    )


def looks_like_end_effector(names, dim: int, kin: SO101Kinematics | None = None) -> bool:
    """数据集/策略的动作是否按末端位姿编码。

    判据（任一命中）：
      1) names 里出现 pos.x_m / rot6d / quat. / euler. / rotmat. 等末端命名；
      2) 配置了运动学且维度 = 末端维度，同时与臂关节数不同。
    """
    if names:
        markers = ("pos.x_m", "rot6d.", "quat.", "euler.", "axisangle.", "rotmat.")
        if any(any(m in str(n) for m in markers) for n in names):
            return True
    if kin is not None and dim == kin.action_dim and dim != kin.n:
        return True
    return False


# ==========================================================================
# 五、逐帧末端控制（抗抖）
# ==========================================================================
class IKTracker:
    """逐帧「末端位姿 -> 关节命令」求解器，用于抑制抖动。

    抖动根因是每帧都用**实测关节角**做 IK 种子：舵机读数是抖的，IK 只做 1~3 次迭代，
    解就贴着种子走，等于把实测噪声原样下发，再叠加舵机死区就形成持续微动。
    这里改为：

    - 种子用**上一帧下发的命令**，切断「实测噪声 -> IK -> 命令」的反馈回路；
      目标不变时每帧解得完全相同的关节角，静止时零抖动。
    - `max_step_deg` 限制单帧关节增量，抑制起步和换向时的突跳。
    - `deadband_deg` 内的改动不更新关节命令，避免舵机在死区边缘来回蹭。
    - 夹爪不参与死区，始终跟随目标。

    用法::

        tracker = IKTracker(ee_kin)
        q, info = tracker.step(action_pose, measured_motor)   # measured 仅首帧用作起点
    """

    def __init__(self, kin: SO101Kinematics, deadband_deg=None, max_step_deg=None):
        self.kin = kin
        self.deadband = kin.ik_deadband_deg if deadband_deg is None else max(0.0, float(deadband_deg))
        self.max_step = kin.ik_max_step_deg if max_step_deg is None else max(0.0, float(max_step_deg))
        self.q_cmd: np.ndarray | None = None

    def reset(self):
        """回合切换或手动复位机械臂后调用，丢掉上一帧命令。"""
        self.q_cmd = None

    def step(self, target_pose, measured_motor=None) -> tuple[np.ndarray, dict]:
        kin = self.kin
        idx = kin.arm_idx

        # 首帧以实测角为起点，之后始终接着上一帧命令解，保证解序列连续
        if self.q_cmd is None:
            ref = (
                np.zeros(len(kin.motor_names), dtype=np.float64)
                if measured_motor is None
                else kin._full_vector(measured_motor).copy()
            )
        else:
            ref = self.q_cmd

        q, info = kin.ik(target_pose, seed_motor=ref)
        q = q.copy()

        # 单帧增量限幅
        if self.max_step > 0:
            d = q[idx] - ref[idx]
            big = float(np.max(np.abs(d))) if d.size else 0.0
            if big > self.max_step:
                q[idx] = ref[idx] + d * (self.max_step / big)

        # 死区：变化太小就保持上一条命令
        if self.q_cmd is not None and self.deadband > 0:
            d = q[idx] - self.q_cmd[idx]
            if float(np.max(np.abs(d))) < self.deadband:
                q[idx] = self.q_cmd[idx]

        self.q_cmd = q
        return q, info
