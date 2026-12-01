"""
SO-101 末端位姿控制测试 (IK)
==========================================================================

目的
----
在不做大范围盲动的前提下，验证「末端 xyz / roll-pitch-yaw」的控制链路：

    step   交互式步进：x+/- y+/- z+/- (mm)、rx+/- ry+/- rz+/- (deg)，
           每次只改一个方向，便于确认符号、轴向和实机响应是否与 URDF 一致。
    go     指定目标：绝对位置 (m)，可选绝对姿态 (deg)；也可 --rel 相对当前位姿。

IK 后端
-------
pytorch-kinematics 的 PseudoInverseIK（阻尼最小二乘 + 批量多初值 + 关节限位
投影），单次求解 ~20ms，位置/姿态步进成功率接近 100%。求解失败（不可达或残差
超限）一定会在终端和日志文件里写清楚：目标位姿、最优残差、耗时、初值数、迭代
次数、最优关节角，并且**不下发运动**。

5 自由度说明
------------
SO-101 只有 5 个臂关节（+ 夹爪），一般无法同时满足 6 维位姿。因此：
    - x/y/z 步进只约束位置（姿态自由）；
    - rx/ry/rz 步进只约束姿态（位置自由）；
    - `go x y z` 只约束位置；
    - `go x y z r p y` 约束 6 维，残差会如实打印（通常位置或姿态会有偏差）。
夹爪关节配置里没有映射到 URDF，IK 中冻结为 0 度（jaw 位姿按夹爪闭合前计算）。

安全
----
IK 关节限位 = URDF limit ∩ 电机校准范围 - 2°，并写回 pytorch 链的 low/high，
求解时原生裁剪；下发前再逐关节复核，并按 --max-joint-step 做关节空间插值。
单条命令的关节变化超过 --max-total-step 会被拒绝。

依赖
----
    numpy / PyYAML / torch / pytorch-kinematics / lerobot

用法
----
    # 不接硬件，先验证 IK 数学链路
    python ee_control.py step -c config/so101_check.yaml --dry-run --debug

    # 实机步进
    python ee_control.py step -c config/so101_check.yaml --port COM10 --id my_so101

    # 一次指定位置 (m，base 系)
    python ee_control.py go -c config/so101_check.yaml --port COM10 --id my_so101 --xyz 0.05 -0.25 0.25

    # 位置 + 姿态 (5 自由度下残差会如实打印)
    python ee_control.py go -c config/so101_check.yaml --port COM10 --id my_so101 --xyz 0.05 -0.25 0.25 --rpy 0 80 0

    # 鼠标实时遥操作（保持力矩，ESC 释放力矩退出）
    python ee_control.py mouse -c config/so101_check.yaml --port COM10 --id my_so101

    # 鼠标实时遥操作，按距离/角度控制（拖多少走多少，运行中 M 切换模式）
    python ee_control.py mouse -c config/so101_check.yaml --port COM10 --id my_so101 --mouse-mode increment
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from urdf_kin import (
    MOVABLE_TYPES,
    axis_rotation_matrix,
    make_transform,
    matrix_to_rpy,
    rpy_to_matrix,
)
from urdf_probe import (
    DEFAULT_CONFIG,
    build_model,
    connect_robot,
    load_config,
    motor_range_deg,
    q_from_robot,
    read_joints_deg,
)

DEFAULT_LOG = Path(__file__).resolve().parent / "ee_control.log"

AXES = {"x": 0, "y": 1, "z": 2}
AXIS_VECTORS = {"x": np.array([1.0, 0.0, 0.0]),
                "y": np.array([0.0, 1.0, 0.0]),
                "z": np.array([0.0, 0.0, 1.0])}


# ==========================================================================
# 一、日志
# ==========================================================================
class Logger:
    """同时写终端和日志文件。IK 失败信息必须落盘，方便事后回看。"""

    def __init__(self, path: Path | None):
        self.path = path
        self.fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(path, "a", encoding="utf-8")
            self._write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 新会话 =====")

    def log(self, msg: str = "") -> None:
        print(msg)
        self._write(msg)

    def _write(self, msg: str) -> None:
        if self.fh is not None:
            self.fh.write(msg + "\n")
            self.fh.flush()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


# ==========================================================================
# 二、几何小工具
# ==========================================================================
def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角 (rad)。"""
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def rotation_vector(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 旋转向量 (rad)。只用于微小增量，角度接近 pi 时不适用。"""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]], dtype=np.float64)
    if ang < 1e-8:
        return 0.5 * axis
    return axis * (ang / (2.0 * math.sin(ang)))


def rot_z(a: float) -> np.ndarray:
    """绕 base z 转 a (rad) 的旋转矩阵。"""
    c, s = math.cos(a), math.sin(a)
    R = np.eye(3)
    R[0, 0], R[0, 1] = c, -s
    R[1, 0], R[1, 1] = s, c
    return R


def yaw_of(R: np.ndarray) -> float:
    """旋转矩阵的偏航角 (rad)，只对接近竖直的姿态有意义。"""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def wrap_pi(a: float) -> float:
    """把角度折算到 (-pi, pi]。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fmt_vec(v: np.ndarray, nd: int = 3, scale: float = 1.0) -> str:
    return "(" + ", ".join(f"{x * scale:+.{nd}f}" for x in v) + ")"


def fmt_pose(T: np.ndarray) -> str:
    rpy = np.degrees(matrix_to_rpy(T[:3, :3]))
    return f"pos={fmt_vec(T[:3, 3], 4)} m  rpy={fmt_vec(rpy, 2)} deg"


def print_pose(T: np.ndarray, prefix: str = "  ") -> None:
    print(f"{prefix}位置 (m): x={T[0, 3]:+.4f} y={T[1, 3]:+.4f} z={T[2, 3]:+.4f}")
    rpy = np.degrees(matrix_to_rpy(T[:3, :3]))
    print(f"{prefix}rpy (deg): roll={rpy[0]:+.2f} pitch={rpy[1]:+.2f} yaw={rpy[2]:+.2f}")


# ==========================================================================
# 三、IK 后端 (pytorch-kinematics)
# ==========================================================================
@dataclass
class IKResult:
    ok: bool
    q: np.ndarray
    err_pos: float          # m
    err_rot: float          # rad
    elapsed_ms: float
    iterations: int
    retries: int
    converged: int          # 满足阈值的初值个数
    mode: str


def _sanitized_urdf_bytes(cfg, model) -> tuple[bytes, list[str]]:
    """把链外的活动关节冻结成 fixed，删掉 parser 不认识的标签。

    夹爪关节 "6" 在配置里没有映射，冻结后 jaw 的位姿等价于夹爪角 0。
    """
    root = ET.parse(cfg.urdf).getroot()
    mapped = {m.urdf_joint for m in cfg.mappings}
    frozen: list[str] = []
    for el in root.findall("joint"):
        name = el.get("name") or ""
        if name in mapped:
            continue
        if (el.get("type") or "").lower() not in MOVABLE_TYPES:
            continue
        frozen.append(name)
        # origin 保持原样 = 该关节取 0 位时的变换，等价于按 0 度烘焙
        el.set("type", "fixed")
        for tag in ("axis", "limit", "mimic", "dynamics"):
            for child in el.findall(tag):
                el.remove(child)
    for tag in ("transmission", "mujoco"):
        for child in list(root.findall(tag)):
            root.remove(child)
    for i, mat in enumerate(root.iter("material")):
        if not mat.get("name"):
            mat.set("name", f"auto_{i}")
    return ET.tostring(root, encoding="utf-8"), frozen


class IKChain:
    def __init__(self, cfg, model, low: dict[str, float], high: dict[str, float],
                 logger: Logger):
        try:
            import pytorch_kinematics as pk
            import torch
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"无法导入 pytorch-kinematics/torch: {e}\n"
                "安装: <python> -m pip install pytorch-kinematics") from e

        self.torch = torch
        self.pk = pk
        self.cfg = cfg
        data, self.frozen = _sanitized_urdf_bytes(cfg, model)
        self.chain = pk.build_serial_chain_from_urdf(
            data, cfg.ee_link, cfg.base_link or "")
        self.chain = self.chain.to(dtype=torch.float64)
        names = list(self.chain.get_joint_parameter_names(exclude_fixed=True))
        mapped = {m.urdf_joint for m in cfg.mappings}
        if set(names) != mapped:
            raise RuntimeError(
                f"pytorch 链的可动关节 {names} 与配置映射 {sorted(mapped)} 不一致")
        self.names = names
        self.dof = len(names)
        self.index = {name: i for i, name in enumerate(names)}
        self.low = torch.tensor([low[n] for n in names], dtype=torch.float64)
        self.high = torch.tensor([high[n] for n in names], dtype=torch.float64)
        self.chain.low = self.low.clone()
        self.chain.high = self.high.clone()
        self.logger = logger

    # ---------------------------------------------------------------- FK
    def fk(self, q: np.ndarray) -> np.ndarray:
        q_t = self.torch.as_tensor(np.asarray(q, dtype=np.float64)).reshape(1, self.dof)
        with self.torch.no_grad():
            return self.chain.forward_kinematics(q_t).get_matrix()[0].numpy()

    def fk_batch(self, qs: np.ndarray) -> np.ndarray:
        q_t = self.torch.as_tensor(np.asarray(qs, dtype=np.float64)).reshape(-1, self.dof)
        with self.torch.no_grad():
            return self.chain.forward_kinematics(q_t).get_matrix().numpy()

    def jacobian(self, q: np.ndarray, h: float = 1e-5) -> np.ndarray:
        """数值雅可比 (6 x dof)：前 3 行线速度 m/rad，后 3 行角速度 rad/rad。"""
        q = np.asarray(q, dtype=np.float64)
        qs = np.tile(q, (self.dof + 1, 1))
        for i in range(self.dof):
            qs[i + 1, i] += h
        mats = self.fk_batch(qs)
        T0 = mats[0]
        J = np.zeros((6, self.dof), dtype=np.float64)
        for i in range(self.dof):
            J[:3, i] = (mats[i + 1][:3, 3] - T0[:3, 3]) / h
            J[3:, i] = rotation_vector(mats[i + 1][:3, :3] @ T0[:3, :3].T) / h
        return J

    # ---------------------------------------------------------------- IK
    def solve(self, T_target: np.ndarray, q_seed: np.ndarray, mode: str,
              pos_tol: float, rot_tol: float, retries: int, iterations: int,
              lr: float) -> IKResult:
        """mode: pos 只约束位置 / rot 只约束姿态 / full 六维。"""
        from pytorch_kinematics.ik import PseudoInverseIK
        from pytorch_kinematics.transforms import Transform3d

        torch = self.torch
        lo = self.low.numpy()
        hi = self.high.numpy()

        seeds = np.tile(np.asarray(q_seed, dtype=np.float64), (retries, 1))
        if retries >= 2:
            seeds[1] = 0.5 * (lo + hi)
        if retries > 2:
            rng = np.random.default_rng()
            seeds[2:] = rng.uniform(lo, hi, size=(retries - 2, self.dof))
        seeds = np.clip(seeds, lo, hi)

        # 不约束的维度把 tolerance 放大，收敛判定只看约束维度
        big = 1e9
        if mode == "pos":
            kw = dict(position_weight=1.0, orientation_weight=0.0,
                      pos_tolerance=pos_tol, rot_tolerance=big)
        elif mode == "rot":
            kw = dict(position_weight=0.0, orientation_weight=1.0,
                      pos_tolerance=big, rot_tolerance=rot_tol)
        else:
            kw = dict(position_weight=1.0, orientation_weight=1.0,
                      pos_tolerance=pos_tol, rot_tolerance=rot_tol)

        ik = PseudoInverseIK(
            self.chain,
            retry_configs=torch.as_tensor(seeds),
            joint_limits=torch.stack([self.low, self.high], dim=1),
            max_iterations=iterations,
            lr=lr,
            early_stopping_any_converged=True,
            early_stopping_no_improvement=None,
            clamp_to_limits=True,
            **kw,
        )

        t0 = time.perf_counter()
        T_t = torch.as_tensor(T_target, dtype=torch.float64).unsqueeze(0)
        sol = ik.solve(Transform3d(matrix=T_t))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        iters = int(sol.iterations)

        # 用实际 FK 重算残差，避免 solver 内部 sticky 误差影响判定
        qs = sol.solutions[0].detach().cpu().numpy()
        mats = self.fk_batch(qs)
        err_pos = np.linalg.norm(mats[:, :3, 3] - T_target[:3, 3], axis=1)
        err_rot = np.array([
            rotation_angle(mats[i, :3, :3], T_target[:3, :3]) for i in range(len(qs))])

        if mode == "pos":
            accept = err_pos <= pos_tol
        elif mode == "rot":
            accept = err_rot <= rot_tol
        else:
            accept = (err_pos <= pos_tol) & (err_rot <= rot_tol)

        if accept.any():
            # 多个解都达标时：先保证「不约束的那一维」漂移最小，再选关节变化
            # 最小的，避免只追求关节省力却让末端位置/姿态乱跑，也避免翻腕。
            idx_ok = np.flatnonzero(accept)
            if mode == "pos":
                drift, slack = err_rot[idx_ok], rot_tol
            elif mode == "rot":
                drift, slack = err_pos[idx_ok], pos_tol
            else:
                drift, slack = np.zeros(len(idx_ok)), 0.0
            jumps = np.max(np.abs(qs[idx_ok] - q_seed), axis=1)
            near = np.flatnonzero(drift <= drift.min() + 0.2 * slack + 1e-12)
            best = int(idx_ok[int(near[np.argmin(jumps[near])])])
        else:
            if mode == "pos":
                key = err_pos
            elif mode == "rot":
                key = err_rot
            else:
                key = err_pos / max(pos_tol, 1e-9) + err_rot / max(rot_tol, 1e-9)
            best = int(np.argmin(key))

        return IKResult(
            ok=bool(accept.any()),
            q=qs[best],
            err_pos=float(err_pos[best]),
            err_rot=float(err_rot[best]),
            elapsed_ms=elapsed_ms,
            iterations=iters,
            retries=retries,
            converged=int(accept.sum()),
            mode=mode,
        )


# ==========================================================================
# 四、机械臂封装
# ==========================================================================
@dataclass
class Limits:
    low: dict[str, float]   # urdf rad
    high: dict[str, float]

    def text(self, cfg) -> str:
        cells = []
        for m in cfg.mappings:
            lo = self.low[m.urdf_joint]
            hi = self.high[m.urdf_joint]
            cells.append(f"{m.urdf_joint}:{lo:+.2f}~{hi:+.2f}")
        return "  ".join(cells) + " rad"


def compute_limits(cfg, model, robot, margin_deg: float) -> Limits:
    low: dict[str, float] = {}
    high: dict[str, float] = {}
    for m in cfg.mappings:
        joint = model.joints[m.urdf_joint]
        if joint.lower is None or joint.upper is None:
            raise ValueError(f"URDF 关节 {m.urdf_joint} 没有 limit，无法做安全限制")
        a, b = m.to_robot(joint.lower), m.to_robot(joint.upper)
        lo_deg, hi_deg = min(a, b), max(a, b)

        if robot is not None:
            motor = m.dataset_key.removesuffix(".pos")
            calib = motor_range_deg(robot, motor)
            if calib is not None:
                lo_deg = max(lo_deg, calib[0])
                hi_deg = min(hi_deg, calib[1])
        lo_deg += margin_deg
        hi_deg -= margin_deg
        if lo_deg >= hi_deg:
            raise ValueError(
                f"关节 {m.dataset_key} 的安全范围为空 (margin={margin_deg}): "
                f"[{lo_deg:+.1f}, {hi_deg:+.1f}] deg")
        low[m.urdf_joint] = m.to_urdf(lo_deg)
        high[m.urdf_joint] = m.to_urdf(hi_deg)
    return Limits(low, high)


class Arm:
    def __init__(self, cfg, model, ik: IKChain, robot, logger: Logger,
                 settle: float, max_joint_step_deg: float,
                 max_total_step_deg: float, tolerance_eps_deg: float = 1e-3):
        self.cfg = cfg
        self.model = model
        self.ik = ik
        self.robot = robot
        self.logger = logger
        self.settle = settle
        self.max_joint_step = math.radians(max_joint_step_deg)
        self.max_total_step = math.radians(max_total_step_deg)
        self.eps = math.radians(tolerance_eps_deg)
        self._q = np.zeros(ik.dof)   # dry-run 用

    # ---------------------------------------------------------------- 读数
    def read_q(self) -> np.ndarray:
        if self.robot is None:
            return self._q.copy()
        joints = read_joints_deg(self.robot)
        qd = q_from_robot(joints, self.cfg)
        return np.array([qd[n] for n in self.ik.names], dtype=np.float64)

    def current_fk(self) -> np.ndarray:
        """用 urdf_kin 做 FK（和 pytorch 链互为校验）。"""
        qd = {n: float(v) for n, v in zip(self.ik.names, self.read_q())}
        return self.model.fk(qd)[self.cfg.ee_link]

    def consistency_check(self, q_warn_pos_m: float = 0.005,
                          q_warn_rot_deg: float = 2.0) -> None:
        q = self.read_q()
        T_a = self.model.fk({n: float(v) for n, v in zip(self.ik.names, q)})[self.cfg.ee_link]
        T_b = self.ik.fk(q)
        dp = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
        dr = math.degrees(rotation_angle(T_a[:3, :3], T_b[:3, :3]))
        if dp > q_warn_pos_m or dr > q_warn_rot_deg:
            self.logger.log(
                f"[警告] urdf_kin 与 pytorch-kinematics 的 FK 不一致: "
                f"{dp * 1000:.1f} mm / {dr:.2f} deg")
        else:
            self.logger.log(f"[自检] 两套 FK 一致: {dp * 1000:.3f} mm / {dr:.3f} deg")

    # ---------------------------------------------------------------- 下发
    def _send(self, q_target: np.ndarray,
              joints_now: dict[str, float]) -> dict[str, float]:
        cmd = dict(joints_now)
        for m in self.cfg.mappings:
            cmd[m.dataset_key] = m.to_robot(float(q_target[self.ik.index[m.urdf_joint]]))
        return self.robot.send_action(cmd)

    def move(self, T_target: np.ndarray, mode: str, label: str,
             pos_tol: float, rot_tol: float, retries: int, iterations: int,
             lr: float, q_start: np.ndarray | None = None) -> bool:
        q0 = self.read_q() if q_start is None else q_start.copy()
        res = self.ik.solve(T_target, q0, mode, pos_tol, rot_tol,
                            retries, iterations, lr)
        mode_text = {"pos": "位置", "rot": "姿态", "full": "六维"}[mode]
        tol_text = {
            "pos": f"位置 <= {pos_tol * 1000:.2f} mm",
            "rot": f"姿态 <= {math.degrees(rot_tol):.2f} deg",
            "full": (f"位置 <= {pos_tol * 1000:.2f} mm 且 "
                     f"姿态 <= {math.degrees(rot_tol):.2f} deg"),
        }[mode]

        if not res.ok:
            kind = self._classify(res)
            self.logger.log(
                f"[IK {kind}] {label} (约束={mode_text}, 阈值 {tol_text}) "
                f"{res.elapsed_ms:.1f} ms / {res.retries} 初值 / 迭代 {res.iterations}")
            self.logger.log(f"  目标: {fmt_pose(T_target)}")
            self.logger.log(
                f"  最优: 位置残差 {res.err_pos * 1000:.2f} mm, "
                f"姿态残差 {math.degrees(res.err_rot):.2f} deg")
            self.logger.log(
                "  最优关节角 (deg): " + "  ".join(
                    f"{n}={math.degrees(res.q[self.ik.index[n]]):+.2f}"
                    for n in self.ik.names))
            self.logger.log("  未下发运动。")
            return False

        self.logger.log(
            f"[IK 成功] {label} (约束={mode_text}) "
            f"{res.elapsed_ms:.1f} ms / {res.retries} 初值 / 迭代 {res.iterations} / "
            f"位置残差 {res.err_pos * 1000:.3f} mm / "
            f"姿态残差 {math.degrees(res.err_rot):.2f} deg")

        # ---- 安全复核 ----
        dq = res.q - q0
        k = int(np.argmax(np.abs(dq)))
        jump_deg = math.degrees(abs(dq[k]))
        outside = [n for n in self.ik.names
                   if res.q[self.ik.index[n]] < self.ik.low[self.ik.index[n]].item() - self.eps
                   or res.q[self.ik.index[n]] > self.ik.high[self.ik.index[n]].item() + self.eps]
        if outside:
            self.logger.log(f"[拒绝] IK 解超出安全范围: {outside}，未下发运动。")
            return False
        if jump_deg > math.degrees(self.max_total_step):
            self.logger.log(
                f"[拒绝] 单条命令关节变化过大: {self.ik.names[k]} {jump_deg:.1f} deg "
                f"> {math.degrees(self.max_total_step):.0f} deg，未下发运动。")
            return False

        self.logger.log("  目标关节角 (deg): " + "  ".join(
            f"{n}={math.degrees(res.q[self.ik.index[n]]):+.2f}" for n in self.ik.names))

        # ---- 关节空间插值下发 ----
        steps = max(1, int(math.ceil(abs(dq[k]) / self.max_joint_step)))
        if self.robot is None:
            self._q = res.q.copy()
            self.logger.log(f"  [dry-run] 跳过下发 ({steps} 子步 × "
                            f"{math.degrees(self.max_joint_step):.1f} deg)")
        else:
            joints_now = read_joints_deg(self.robot)
            for i in range(1, steps + 1):
                self._send(q0 + dq * (i / steps), joints_now)
                time.sleep(self.settle)
            time.sleep(self.settle)

        # ---- 到位复核 ----
        T_actual = self.current_fk()
        dp = float(np.linalg.norm(T_actual[:3, 3] - T_target[:3, 3]))
        dr = math.degrees(rotation_angle(T_actual[:3, :3], T_target[:3, :3]))
        self.logger.log(f"  到位: {fmt_pose(T_actual)}")
        note = ""
        if mode == "pos" and dr > 1.0:
            note = "  (位置模式不约束姿态)"
        elif mode == "rot" and dp > 0.005:
            note = "  (姿态模式不约束位置)"
        self.logger.log(
            f"  到位残差: 位置 {dp * 1000:.2f} mm / 姿态 {dr:.2f} deg"
            f"  ({steps} 子步){note}")
        return True

    @staticmethod
    def _classify(res: IKResult) -> str:
        """区分「根本没解」和「接近但残差超过阈值」，便于判断是目标不可达还是容差太严。"""
        if res.mode == "pos":
            return "残差超限" if res.err_pos <= 0.01 else "无解"
        if res.mode == "rot":
            return "残差超限" if res.err_rot <= math.radians(5.0) else "无解"
        return ("残差超限"
                if res.err_pos <= 0.02 and res.err_rot <= math.radians(10.0)
                else "无解")


# ==========================================================================
# 五、鼠标实时遥操作 (保持力矩)
# ==========================================================================
class MouseTeleop:
    """按住鼠标按钮实时拖动末端，松开即停但**继续保持力矩**。

    两种控制方式，运行中按 M 随时切换:

    * 速度模式 (velocity): 拖动偏移量 = 速度，按住不放持续运动。
    * 距离/角度模式 (increment): 按下的瞬间记住起点位姿，拖动偏移量
      = 末端要走的距离/角度，拖多少走多少，拖回原点就退回原点。

    窗口内操作:
        左键拖动     base x-y 平面平移：右 +x / 左 -x / 上 +y / 下 -y
        右键拖动     base z 平移（上/下）+ 绕 base z 偏航（左/右）
        滚轮         倍率（速度或量程）0.2x ~ 3x
        M            切换 速度模式 / 距离模式
        ESC          释放所有电机力矩并退出（机械臂会失力，请先托住）

    控制循环每个周期读当前关节角，用数值雅可比 + 阻尼最小二乘把
    「末端速度」或「末端位姿误差」换算成关节增量，再按
    --mouse-max-joint-step 限幅后下发；接近奇异位形时阻尼会自动减小步长，
    不会整周期丢弃命令。空闲时持续把上一次目标关节角发给电机，抵抗重力下垂。
    """

    DRAG_FULL_PX = 120.0
    MAX_LEAD_DEG = 5.0      # 目标最多领先实测关节角多少度（舵机跟得上就正常推进）
    POSE_KP = 6.0           # 距离模式的比例增益 1/s（越大越快追上目标位姿）
    POSE_DEADBAND_MM = 0.5  # 距离模式到位死区
    POSE_DEADBAND_DEG = 0.3

    def __init__(self, arm: "Arm", robot, logger: Logger, args):
        try:
            import tkinter as tk
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("无法导入 tkinter，无法打开鼠标控制窗口") from e

        self._tk = tk
        self.arm = arm
        self.ik = arm.ik
        self.robot = robot
        self.logger = logger

        self.fps = max(5.0, args.fps)
        self.vmax = args.vmax_mm / 1000.0
        self.wmax = math.radians(args.wmax_deg)
        self.max_joint_step = math.radians(args.mouse_max_joint_step)
        self.max_lead = math.radians(self.MAX_LEAD_DEG)

        self.mode = args.mouse_mode                    # velocity / increment
        self.range_mm = args.drag_range_mm / 1000.0    # 拖满窗口 = 平移多少 m
        self.range_deg = math.radians(args.drag_range_deg)

        self.lock = threading.Lock()
        self.vel = np.zeros(3)          # m/s, base 系
        self.wz = 0.0                   # rad/s, 绕 base z
        self.speed_scale = 1.0
        self.drag: dict[int, tuple[float, float]] = {}
        self.origin: dict[int, tuple[int, int]] = {}
        self._anchor_T: np.ndarray | None = None   # 距离模式：按下时的末端位姿
        self.target_T: np.ndarray | None = None    # 距离模式：拖动产生的目标位姿

        self.running = False
        self._thread: threading.Thread | None = None
        self._hold_q = arm.read_q()
        self._last_T = arm.current_fk()
        self._status = "空闲（力矩保持中）"
        self._last_warn = 0.0
        self._last_hold = 0.0
        self._last_trace = 0.0
        self._last_trace_in = 0.0
        self._last_cmd: np.ndarray | None = None
        self.root = None

    # ---------------------------------------------------------------- 控制循环
    def _loop(self) -> None:
        period = 1.0 / self.fps
        last = time.perf_counter()
        while self.running:
            t0 = time.perf_counter()
            dt = min(t0 - last, 0.2)
            last = t0
            with self.lock:
                v = self.vel.copy()
                wz = self.wz
                target = None if self.target_T is None else self.target_T.copy()
            try:
                joints_now = read_joints_deg(self.robot)
                qd = q_from_robot(joints_now, self.arm.cfg)
                q_now = np.array([qd[n] for n in self.ik.names], dtype=np.float64)
                if self.mode == "increment":
                    if target is None:
                        self._send_hold(joints_now)
                        self._last_T = self.ik.fk(q_now)
                        self._status = "空闲（力矩保持中）"
                        self._trace("空闲  q_now(deg)=" + self._fmt_q(q_now),
                                    interval=3.0)
                    else:
                        self._step_pose(q_now, joints_now, target, dt)
                elif not np.any(v) and abs(wz) < 1e-9:
                    self._send_hold(joints_now)
                    self._last_T = self.ik.fk(q_now)
                    self._status = "空闲（力矩保持中）"
                    self._trace("空闲  q_now(deg)=" + self._fmt_q(q_now),
                                interval=3.0)
                else:
                    self._step(q_now, joints_now, v, wz, dt, label="速度模式")
            except Exception as e:  # noqa: BLE001  串口单次失败不退出
                self._warn(f"控制循环异常: {e}")
            remain = period - (time.perf_counter() - t0)
            if remain > 0:
                time.sleep(remain)

    def _send_hold(self, joints_now: dict[str, float]) -> None:
        """空闲时按 10 Hz 补发上一次目标，持续抵抗重力。"""
        now = time.perf_counter()
        if now - self._last_hold < 0.1:
            return
        self._last_hold = now
        self.arm._send(self._hold_q, joints_now)

    def _step(self, q_now: np.ndarray, joints_now: dict[str, float],
              v: np.ndarray, wz: float, dt: float, label: str = "") -> None:
        """阻尼最小二乘微分 IK：直接由雅可比求关节增量。

        只用当前关节角做线性化，天然留在当前解的同一分支，不会像多初值
        IK 那样跳到翻滚 180° 的另一个解；接近奇异位形时阻尼会限制增量。

        SO-101 只有 5 个自由度，做不到「保持姿态 + 任意平移」，所以只约束
        真正要动的维度：平移约束 xyz，偏航只约束绕 z 的角速度。
        """
        # 以「上一次下发的目标」为积分基准，而不是每周期都从实测角重算：
        # 单周期增量常只有 0.1 deg 量级，低于舵机死区/静摩擦，若从实测角
        # 重算，目标永远累积不起来，机械臂会纹丝不动。
        q_ref = self._hold_q
        if float(np.max(np.abs(q_now - q_ref))) > 2.0 * self.max_lead:
            q_ref = q_now.copy()        # 被手搬动或严重卡住，重新对齐到实测角

        J = self.ik.jacobian(q_ref)
        rows: list[int] = []
        twist: list[float] = []
        if np.any(v):
            rows += [0, 1, 2]
            twist += [float(v[0]), float(v[1]), float(v[2])]
        if abs(wz) >= 1e-9:
            rows.append(5)
            twist.append(float(wz))
        dq = self._dls(J[rows], np.array(twist, dtype=np.float64)) * dt

        jump = float(np.max(np.abs(dq)))
        if jump > self.max_joint_step:
            dq *= self.max_joint_step / jump

        q = np.clip(q_ref + dq,
                    np.minimum(q_ref, self.ik.low.numpy()),
                    np.maximum(q_ref, self.ik.high.numpy()))
        # 目标领先实测角不超过 max_lead：真被卡住时目标不会无限积分跑飞
        q = np.clip(q, q_now - self.max_lead, q_now + self.max_lead)
        applied = q - q_ref
        if float(np.max(np.abs(applied))) < 1e-9:
            self._warn("目标顶到关节限位或实机跟不上（已在最大领先量），本周期保持不动")
            self._send_hold(joints_now)
            return

        sent = self.arm._send(q, joints_now)
        sent_q = np.zeros(self.ik.dof, dtype=np.float64)
        for m in self.arm.cfg.mappings:
            sent_q[self.ik.index[m.urdf_joint]] = m.to_urdf(float(sent[m.dataset_key]))
        track = "—" if self._last_cmd is None else self._fmt_q(q_now - self._last_cmd)
        self._last_cmd = q.copy()
        self._hold_q = q.copy()
        self._last_T = self.ik.fk(q)
        v_mm = v * 1000.0
        head = f"{label}  " if label else "运动中  "
        self._status = (f"{head} v=({v_mm[0]:+.1f}, {v_mm[1]:+.1f}, "
                        f"{v_mm[2]:+.1f}) mm/s  ωz={math.degrees(wz):+.1f} deg/s  "
                        f"Δq={math.degrees(float(np.max(np.abs(applied)))):.2f} deg")
        self._trace(
            f"v=({v_mm[0]:+.1f}, {v_mm[1]:+.1f}, {v_mm[2]:+.1f}) mm/s  "
            f"wz={math.degrees(wz):+.1f} deg/s  dt={dt * 1000:.0f} ms\n"
            f"    q_now ={self._fmt_q(q_now)}\n"
            f"    ref   ={self._fmt_q(q_ref)}  (积分基准)\n"
            f"    step  ={self._fmt_q(applied)}\n"
            f"    goal  ={self._fmt_q(q)}  "
            f"(领先实机 {math.degrees(float(np.max(np.abs(q - q_now)))):.2f} deg)\n"
            f"    sent  ={self._fmt_q(sent_q)}"
            f"  (下发-目标 {math.degrees(float(np.max(np.abs(sent_q - q)))):+.2f} deg)\n"
            f"    track ={track}  (实机 - 上一周期目标)")

    def _step_pose(self, q_now: np.ndarray, joints_now: dict[str, float],
                   T_target: np.ndarray, dt: float) -> None:
        """距离/角度模式：把「当前目标位姿 → 指定目标位姿」的误差当作速度。

        误差 = 目标 - 上一周期目标（积分基准），乘以比例增益后交给 DLS，
        所以拖动距离直接决定末端要走的距离，与拖动的快慢、控制频率无关。
        速度仍受 --vmax-mm / --wmax-deg 限制。
        """
        q_ref = self._hold_q
        if float(np.max(np.abs(q_now - q_ref))) > 2.0 * self.max_lead:
            q_ref = q_now.copy()

        T_ref = self.ik.fk(q_ref)
        ep = T_target[:3, 3] - T_ref[:3, 3]
        eyaw = wrap_pi(yaw_of(T_target[:3, :3]) - yaw_of(T_ref[:3, :3]))
        dist_mm = float(np.linalg.norm(ep)) * 1000.0
        yaw_deg = math.degrees(eyaw)

        if dist_mm < self.POSE_DEADBAND_MM and abs(yaw_deg) < self.POSE_DEADBAND_DEG:
            self._send_hold(joints_now)
            self._last_T = T_ref
            self._status = "已到达目标位姿（力矩保持中）"
            return

        v = ep * self.POSE_KP
        wz = eyaw * self.POSE_KP
        speed = float(np.linalg.norm(v))
        if speed > self.vmax:
            v *= self.vmax / speed
        wz = max(-self.wmax, min(self.wmax, wz))
        self._step(q_now, joints_now, v, wz, dt,
                   label=f"距离模式 剩余 {dist_mm:.1f} mm / {yaw_deg:+.1f} deg")

    def _trace(self, msg: str, interval: float = 0.6) -> None:
        """限频诊断日志：默认 0.6 s 一条，避免刷屏。"""
        now = time.perf_counter()
        if now - self._last_trace < interval:
            return
        self._last_trace = now
        self.logger.log(f"[诊断] {msg}")

    @staticmethod
    def _fmt_q(q: np.ndarray) -> str:
        return "[" + ", ".join(f"{math.degrees(float(x)):+7.2f}"
                               for x in q) + "]"

    @staticmethod
    def _dls(J: np.ndarray, twist: np.ndarray, damping: float = 0.01) -> np.ndarray:
        """阻尼最小二乘: dq = Jᵀ (J Jᵀ + λ²I)⁻¹ twist。"""
        JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        return J.T @ np.linalg.solve(JJt, twist)

    def _warn(self, msg: str) -> None:
        now = time.perf_counter()
        if now - self._last_warn >= 1.0:
            self._last_warn = now
            self.logger.log(f"[鼠标] {msg}")

    # ---------------------------------------------------------------- 鼠标输入
    def _on_press(self, event, button: int) -> None:
        self.origin[button] = (event.x, event.y)
        self.drag[button] = (0.0, 0.0)
        if self.mode == "increment" and self._anchor_T is None:
            # 距离模式：以按下瞬间的「当前目标位姿」为原点，拖动量即位移量
            self._anchor_T = self.ik.fk(self._hold_q)
        self.logger.log(f"[诊断] 鼠标按下 button={button} 坐标=({event.x}, {event.y})")
        self._update_input()

    def _on_motion(self, event, button: int) -> None:
        origin = self.origin.get(button)
        if origin is None:
            return
        self.drag[button] = (float(event.x - origin[0]),
                             float(event.y - origin[1]))
        self._update_input()

    def _on_release(self, button: int) -> None:
        self.origin.pop(button, None)
        self.drag.pop(button, None)
        if not self.drag:
            self._anchor_T = None
        self._update_input()

    def _update_input(self) -> None:
        if self.mode == "increment":
            self._update_target()
        else:
            self._update_velocity()

    def _update_target(self) -> None:
        """距离/角度模式：拖动像素 -> 末端位移 (mm) / 偏航 (deg)。"""
        target = None
        anchor = self._anchor_T
        left = self.drag.get(1)
        right = self.drag.get(3)
        if anchor is not None and (left is not None or right is not None):
            target = anchor.copy()
            d_mm = self.range_mm * self.speed_scale
            d_deg = self.range_deg * self.speed_scale
            if left is not None:
                fx = max(-1.0, min(1.0, left[0] / self.DRAG_FULL_PX))
                fy = max(-1.0, min(1.0, -left[1] / self.DRAG_FULL_PX))
                target[0, 3] += fx * d_mm
                target[1, 3] += fy * d_mm
            if right is not None:
                fz = max(-1.0, min(1.0, -right[1] / self.DRAG_FULL_PX))
                fyaw = max(-1.0, min(1.0, right[0] / self.DRAG_FULL_PX))
                target[2, 3] += fz * d_mm
                target[:3, :3] = rot_z(fyaw * d_deg) @ anchor[:3, :3]
        with self.lock:
            self.target_T = target
            self.vel = np.zeros(3)
            self.wz = 0.0
        if target is not None and anchor is not None:
            now = time.perf_counter()
            if now - self._last_trace_in >= 0.6:
                self._last_trace_in = now
                dp = (target[:3, 3] - anchor[:3, 3]) * 1000.0
                dyaw = math.degrees(wrap_pi(yaw_of(target[:3, :3])
                                            - yaw_of(anchor[:3, :3])))
                self.logger.log(
                    f"[诊断] 鼠标输入 -> 目标位移 ({dp[0]:+.1f}, {dp[1]:+.1f}, "
                    f"{dp[2]:+.1f}) mm  偏航 {dyaw:+.1f} deg")

    def _update_velocity(self) -> None:
        v = np.zeros(3)
        wz = 0.0
        left = self.drag.get(1)
        if left is not None:
            fx = max(-1.0, min(1.0, left[0] / self.DRAG_FULL_PX))
            fy = max(-1.0, min(1.0, -left[1] / self.DRAG_FULL_PX))
            v[0] = fx * self.vmax * self.speed_scale
            v[1] = fy * self.vmax * self.speed_scale
        right = self.drag.get(3)
        if right is not None:
            fx = max(-1.0, min(1.0, right[0] / self.DRAG_FULL_PX))
            fy = max(-1.0, min(1.0, -right[1] / self.DRAG_FULL_PX))
            v[2] = fy * self.vmax * self.speed_scale
            wz = fx * self.wmax * self.speed_scale
        with self.lock:
            self.vel = v
            self.wz = wz
        if self.drag:
            now = time.perf_counter()
            if now - self._last_trace_in >= 0.6:
                self._last_trace_in = now
                px = "  ".join(f"b{b}=({d[0]:+.0f}, {d[1]:+.0f})"
                               for b, d in sorted(self.drag.items()))
                self.logger.log(
                    f"[诊断] 鼠标输入 {px} px -> v=({v[0] * 1000:+.1f}, "
                    f"{v[1] * 1000:+.1f}, {v[2] * 1000:+.1f}) mm/s  "
                    f"wz={math.degrees(wz):+.1f} deg/s")

    def _on_wheel(self, up: bool) -> None:
        factor = 1.25 if up else 1.0 / 1.25
        self.speed_scale = max(0.2, min(3.0, self.speed_scale * factor))
        self._update_input()

    def _toggle_mode(self) -> None:
        """M 键：速度模式 <-> 距离/角度模式。"""
        self.mode = "increment" if self.mode == "velocity" else "velocity"
        self.drag.clear()
        self.origin.clear()
        self._anchor_T = None
        with self.lock:
            self.target_T = None
            self.vel = np.zeros(3)
            self.wz = 0.0
        self.logger.log(f"[鼠标] 切换控制模式 -> {self._mode_text()}")
        if self.root is not None:
            self.hint_var.set(self._hint_text())

    def _mode_text(self) -> str:
        s = self.speed_scale
        if self.mode == "increment":
            return (f"距离模式: 拖满 = {self.range_mm * 1000 * s:.0f} mm / "
                    f"{math.degrees(self.range_deg) * s:.0f} deg")
        return (f"速度模式: 拖满 = {self.vmax * 1000 * s:.0f} mm/s / "
                f"{math.degrees(self.wmax) * s:.0f} deg/s")

    def _hint_text(self) -> str:
        act = "拖动多少走多少" if self.mode == "increment" else "按住持续运动"
        return (f"左键 = X/Y 平移（{act}）   右键 = Z / 偏航    "
                f"滚轮 = 倍率    M = 切换速度/距离模式    ESC = 释放力矩退出")

    # ---------------------------------------------------------------- 窗口
    def _build_ui(self) -> None:
        tk = self._tk
        root = tk.Tk()
        root.title("SO-101 鼠标遥操作")
        root.resizable(False, False)
        self.root = root

        self.canvas = tk.Canvas(root, width=560, height=300,
                                bg="#0f172a", highlightthickness=0)
        self.canvas.pack()

        self.state_var = tk.StringVar(value="")
        self.pose_var = tk.StringVar(value="")
        self.hint_var = tk.StringVar(value=self._hint_text())
        for var, color in ((self.state_var, "#38bdf8"),
                           (self.pose_var, "#94a3b8"),
                           (self.hint_var, "#fbbf24")):
            tk.Label(root, textvariable=var, bg="#0f172a", fg=color,
                     anchor="w", font=("Consolas", 10),
                     padx=10, pady=2).pack(fill="x")
        tk.Label(root, text="按 ESC 会立即关闭力矩，机械臂会失力下垂，请先托住！",
                 bg="#7f1d1d", fg="#fecaca", anchor="w",
                 font=("Microsoft YaHei", 9), padx=10, pady=4).pack(fill="x")

        c = self.canvas
        cx, cy = 280, 150
        c.create_line(cx - 200, cy, cx + 200, cy, fill="#334155")
        c.create_line(cx, cy - 110, cx, cy + 110, fill="#334155")
        c.create_text(cx + 210, cy, text="+X", fill="#64748b", anchor="w")
        c.create_text(cx - 210, cy, text="-X", fill="#64748b", anchor="e")
        c.create_text(cx, cy - 120, text="+Y", fill="#64748b", anchor="s")
        c.create_text(cx, cy + 120, text="-Y", fill="#64748b", anchor="n")
        c.create_rectangle(cx - 120, cy - 120, cx + 120, cy + 120,
                           outline="#1e293b")
        self.dot_left = c.create_oval(0, 0, 0, 0, fill="#38bdf8", outline="")
        self.dot_right = c.create_oval(0, 0, 0, 0, fill="#fb923c", outline="")
        self.center = (cx, cy)

        c.bind("<ButtonPress-1>", lambda e: self._on_press(e, 1))
        c.bind("<B1-Motion>", lambda e: self._on_motion(e, 1))
        c.bind("<ButtonRelease-1>", lambda e: self._on_release(1))
        c.bind("<ButtonPress-3>", lambda e: self._on_press(e, 3))
        c.bind("<B3-Motion>", lambda e: self._on_motion(e, 3))
        c.bind("<ButtonRelease-3>", lambda e: self._on_release(3))
        c.bind("<MouseWheel>",
               lambda e: self._on_wheel(e.delta > 0))
        c.bind("<Button-4>", lambda e: self._on_wheel(True))
        c.bind("<Button-5>", lambda e: self._on_wheel(False))

        root.bind("<Escape>", lambda e: self._shutdown())
        root.bind("<Key-m>", lambda e: self._toggle_mode())
        root.bind("<Key-M>", lambda e: self._toggle_mode())
        root.protocol("WM_DELETE_WINDOW", self._shutdown)
        root.focus_force()
        self._refresh()

    def _refresh(self) -> None:
        if not self.running or self.root is None:
            return
        cx, cy = self.center
        left = self.drag.get(1)
        right = self.drag.get(3)
        for dot, drag in ((self.dot_left, left), (self.dot_right, right)):
            if drag is None:
                self.canvas.coords(dot, 0, 0, 0, 0)
            else:
                x = max(-self.DRAG_FULL_PX, min(self.DRAG_FULL_PX, drag[0]))
                y = max(-self.DRAG_FULL_PX, min(self.DRAG_FULL_PX, drag[1]))
                self.canvas.coords(dot, cx + x - 7, cy + y - 7,
                                   cx + x + 7, cy + y + 7)
        if self.mode == "increment":
            tag = (f"距离 {self.range_mm * 1000 * self.speed_scale:.0f} mm / "
                   f"{math.degrees(self.range_deg) * self.speed_scale:.0f} deg")
        else:
            tag = f"速度 x{self.speed_scale:.2f}"
        self.state_var.set(f"{self._status}    [{tag}]")
        self.pose_var.set("末端 " + fmt_pose(self._last_T))
        self.root.after(100, self._refresh)

    def _shutdown(self) -> None:
        if not self.running:
            return
        self.running = False
        self.logger.log("[鼠标] ESC / 关闭窗口：释放力矩，机械臂将失力下垂")
        if self.root is not None:
            self.root.after(150, self.root.destroy)

    # ---------------------------------------------------------------- 入口
    def run(self) -> None:
        self.logger.log("=" * 68)
        self.logger.log("鼠标实时遥操作（保持力矩）")
        self.logger.log(f"  速度上限 平移 {self.vmax * 1000:.0f} mm/s / "
                        f"偏航 {math.degrees(self.wmax):.0f} deg/s，"
                        f"控制频率 {self.fps:.0f} Hz")
        self.logger.log(f"  当前模式: {self._mode_text()}（运行中按 M 切换）")
        self.logger.log("  左键拖动 = X/Y 平移，右键拖动 = Z 升降 / 偏航，"
                        "滚轮 = 倍率")
        self.logger.log("  松开按钮停止运动但仍保持力矩；ESC 释放力矩并退出")
        self.logger.log(f"  起始关节角 (deg): {self._fmt_q(self._hold_q)}")
        self.logger.log("  安全范围 (deg): " + "  ".join(
            f"{m.urdf_joint}:"
            f"{math.degrees(self.ik.low[self.ik.index[m.urdf_joint]]):+.1f}~"
            f"{math.degrees(self.ik.high[self.ik.index[m.urdf_joint]]):+.1f}"
            for m in self.arm.cfg.mappings))
        self.logger.log("=" * 68)

        self.running = True
        self._build_ui()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        try:
            self.root.mainloop()
        finally:
            self.running = False
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            try:
                self.robot.bus.disable_torque()
                self.logger.log("[鼠标] 力矩已释放。")
            except Exception as e:  # noqa: BLE001
                self.logger.log(f"[鼠标] 释放力矩失败: {e}")


# ==========================================================================
# 六、模式
# ==========================================================================
HELP_TEXT = """\
命令 (base 坐标系，位置 m / 角度 deg):
  x+ [mm]  x- [mm]     沿 base x 平移 (默认 5 mm)
  y+ [mm]  y- [mm]     沿 base y 平移
  z+ [mm]  z- [mm]     沿 base z 平移
  rx+ [deg] rx- [deg]  绕 base x 旋转 (默认 2 deg)
  ry+ [deg] ry- [deg]  绕 base y 旋转
  rz+ [deg] rz- [deg]  绕 base z 旋转
  go x y z [r p y]     绝对目标：3 个数只控位置，6 个数控全位姿
  p                    打印当前末端位姿
  j                    打印当前关节角
  h                    帮助
  q                    退出
位置/姿态互不约束：xyz 步进不管姿态，rpy 步进不管位置（5 自由度）。"""


def _step_target(T0: np.ndarray, cmd: str, value: float) -> tuple[np.ndarray, str]:
    """根据当前位姿和步进命令 (`x+` / `rx-` ...) 生成目标位姿。"""
    sign = 1.0 if cmd.endswith("+") else -1.0
    if cmd[0] in AXES:
        delta = np.zeros(3)
        delta[AXES[cmd[0]]] = sign * value * 0.001   # mm -> m
        T = T0.copy()
        T[:3, 3] = T0[:3, 3] + delta
        return T, "pos"
    # rx/ry/rz
    axis = AXIS_VECTORS[cmd[1]]
    R = axis_rotation_matrix(axis, sign * math.radians(value)) @ T0[:3, :3]
    return make_transform(R, T0[:3, 3]), "rot"


def cmd_step(args) -> int:
    _, _, robot, logger, arm = _prepare(args)
    try:
        logger.log("=" * 68)
        logger.log("末端位姿步进控制")
        logger.log(f"  位置步进 {args.step_mm:g} mm, 姿态步进 {args.step_deg:g} deg")
        logger.log(f"  位置容差 {args.pos_tol_mm:g} mm, 姿态容差 {args.rot_tol_deg:g} deg, "
                   f"重试 {args.retries}, 迭代 {args.iterations}, lr {args.lr:g}")
        if robot is None:
            logger.log("  [dry-run] 不连接硬件，初始关节角全 0，只验证 IK/插值逻辑")
        logger.log(HELP_TEXT)
        logger.log("=" * 68)

        while True:
            q_now = arm.read_q()
            T_now = arm.current_fk()
            print(f"\n当前: {fmt_pose(T_now)}")
            try:
                line = input("ee > ").strip()
            except EOFError:
                break
            if not line:
                continue
            parts = line.replace(",", " ").split()
            cmd = parts[0].lower()

            if cmd in ("q", "quit", "exit"):
                break
            if cmd in ("h", "help", "?"):
                logger.log(HELP_TEXT)
                continue
            if cmd in ("p", "pose"):
                print_pose(T_now)
                continue
            if cmd in ("j", "joints"):
                print("  " + "  ".join(
                    f"{n}={math.degrees(q_now[arm.ik.index[n]]):+.2f}"
                    for n in arm.ik.names))
                continue

            if cmd[-1] in "+-" and cmd[:-1] in ("x", "y", "z", "rx", "ry", "rz"):
                default = args.step_mm if cmd[0] in AXES else args.step_deg
                value = _float_arg(parts, default)
                if value is None:
                    continue
                T_target, mode = _step_target(T_now, cmd, value)
                arm.move(T_target, mode, f"{cmd} {value:g}",
                         args.pos_tol_mm / 1000.0, math.radians(args.rot_tol_deg),
                         args.retries, args.iterations, args.lr, q_start=q_now)
                continue

            if cmd == "go":
                if len(parts) not in (4, 7):
                    print("  用法: go x y z [r p y]  (m / deg)")
                    continue
                try:
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    print("  数值解析失败")
                    continue
                xyz = np.array(vals[:3])
                if len(vals) == 3:
                    T_target = T_now.copy()
                    T_target[:3, 3] = xyz
                    mode = "pos"
                else:
                    T_target = make_transform(rpy_to_matrix(np.radians(vals[3:6])), xyz)
                    mode = "full"
                arm.move(T_target, mode, "go", args.pos_tol_mm / 1000.0,
                         math.radians(args.rot_tol_deg), args.retries,
                         args.iterations, args.lr, q_start=q_now)
                continue

            print("  未知命令，输入 h 查看帮助")
    finally:
        _finish(robot, logger, hold=not args.no_hold)
    return 0


def cmd_go(args) -> int:
    _, _, robot, logger, arm = _prepare(args)
    try:
        xyz = np.array(args.xyz, dtype=np.float64)
        T_now = arm.current_fk()
        q_now = arm.read_q()
        if args.rel:
            T_target = T_now.copy()
            T_target[:3, 3] = T_now[:3, 3] + xyz
        else:
            T_target = T_now.copy()
            T_target[:3, 3] = xyz

        if args.rpy is not None:
            R = rpy_to_matrix(np.radians(args.rpy))
            R_target = (R @ T_now[:3, :3]) if args.rel else R
            T_target = make_transform(R_target, T_target[:3, 3])
            mode = "full"
        else:
            if args.rel:
                T_target = make_transform(T_now[:3, :3], T_target[:3, 3])
            mode = "pos"

        logger.log("=" * 68)
        logger.log(f"当前位置: {fmt_pose(T_now)}")
        ok = arm.move(T_target, mode, "go", args.pos_tol_mm / 1000.0,
                      math.radians(args.rot_tol_deg), args.retries,
                      args.iterations, args.lr, q_start=q_now)
        return 0 if ok else 2
    finally:
        _finish(robot, logger, hold=not args.no_hold)


def cmd_mouse(args) -> int:
    _, _, robot, logger, arm = _prepare(args)
    if robot is None:
        logger.log("[错误] mouse 模式必须连接实机，不支持 --dry-run")
        logger.close()
        return 1
    try:
        MouseTeleop(arm, robot, logger, args).run()
    finally:
        _finish(robot, logger, hold=False)
    return 0


def _float_arg(parts: list[str], default: float) -> float | None:
    if len(parts) == 1:
        return default
    try:
        return float(parts[1])
    except ValueError:
        print("  数值解析失败")
        return None


def _prepare(args):
    cfg = load_config(Path(args.config), args.chain)
    model = build_model(cfg)
    logger = Logger(None if args.no_log else Path(args.log))
    robot = None
    if not args.dry_run:
        if not args.port or not args.id:
            raise SystemExit("需要 --port 和 --id（或加 --dry-run 只验证 IK）")
        robot = connect_robot(args)

    limits = compute_limits(cfg, model, robot, args.margin_deg)
    logger.log(f"[IK] 后端 pytorch-kinematics PseudoInverseIK，"
               f"链 {cfg.base_link} -> {cfg.ee_link}, dof={len(cfg.mappings)}")
    ik = IKChain(cfg, model, limits.low, limits.high, logger)
    if ik.frozen:
        logger.log(f"[IK] 冻结未映射关节 (取 0 位): {ik.frozen}")
    logger.log(f"[IK] 安全范围 (URDF ∩ 校准 - {args.margin_deg:g} deg): "
               f"{limits.text(cfg)}")
    if robot is not None:
        logger.log("[IK] 日志文件: " + str(Path(args.log).resolve()))

    arm = Arm(cfg, model, ik, robot, logger, args.settle,
              args.max_joint_step, args.max_total_step)
    arm.consistency_check()
    return cfg, model, robot, logger, arm


def _finish(robot, logger: Logger, hold: bool = False) -> None:
    """退出收尾。hold=True 时保持力矩，等用户按 Enter 才释放。"""
    if robot is not None and hold:
        logger.log("")
        logger.log("[保持] 电机仍在保持力矩，按 Enter 释放（机械臂会失力下垂，请先托住）...")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
        try:
            robot.bus.disable_torque()
            logger.log("[退出] 力矩已释放。")
        except Exception as e:  # noqa: BLE001
            logger.log(f"[警告] 释放力矩失败: {e}")
    logger.log("结束。")
    if robot is not None:
        robot.disconnect()
    logger.close()


# ==========================================================================
# 六、CLI
# ==========================================================================
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default=str(DEFAULT_CONFIG),
                   help=f"YAML 配置 (默认 {DEFAULT_CONFIG})")
    p.add_argument("--chain", default=None, help="chain 名称或下标 (默认第一个)")
    p.add_argument("--port", default=None, help="串口，例如 COM10")
    p.add_argument("--id", default=None, help="校准 id（与 lerobot-calibrate 一致）")
    p.add_argument("--dry-run", action="store_true",
                   help="不连接硬件，初始关节角全 0，只验证 IK")
    p.add_argument("--log", default=str(DEFAULT_LOG), help="日志文件路径")
    p.add_argument("--no-log", action="store_true", help="不写日志文件")
    p.add_argument("--pos-tol-mm", type=float, default=0.5, help="位置容差 mm，默认 0.5")
    p.add_argument("--rot-tol-deg", type=float, default=0.5, help="姿态容差 deg，默认 0.5")
    p.add_argument("--retries", type=int, default=16, help="IK 初值个数，默认 16")
    p.add_argument("--iterations", type=int, default=60, help="IK 最大迭代，默认 60")
    p.add_argument("--lr", type=float, default=0.5, help="IK 步长，默认 0.5")
    p.add_argument("--margin-deg", type=float, default=2.0,
                   help="关节安全范围向内收缩 deg，默认 2")
    p.add_argument("--max-joint-step", type=float, default=5.0,
                   help="关节空间插值单步 deg，默认 5")
    p.add_argument("--max-total-step", type=float, default=90.0,
                   help="单条命令允许的最大关节变化 deg，默认 90")
    p.add_argument("--settle", type=float, default=0.08, help="每个子步等待秒数，默认 0.08")
    p.add_argument("--max-relative-target", type=float, default=10.0,
                   help="lerobot 单周期关节变化上限 deg，默认 10")
    p.add_argument("--no-hold", action="store_true",
                   help="退出时不等待 Enter，直接释放力矩")
    p.add_argument("--debug", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SO-101 末端位姿控制测试 (IK)")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_step = sub.add_parser("step", help="交互式 xyz / rpy 步进")
    _add_common(p_step)
    p_step.add_argument("--step-mm", type=float, default=5.0, help="位置步长 mm，默认 5")
    p_step.add_argument("--step-deg", type=float, default=2.0, help="姿态步长 deg，默认 2")

    p_go = sub.add_parser("go", help="指定目标位姿")
    _add_common(p_go)
    p_go.add_argument("--xyz", nargs=3, type=float, required=True,
                      metavar=("X", "Y", "Z"), help="目标位置 (m，base 系)")
    p_go.add_argument("--rpy", nargs=3, type=float, default=None,
                      metavar=("R", "P", "Y"), help="目标姿态 (deg，base 系)")
    p_go.add_argument("--rel", action="store_true", help="相对当前位姿")

    p_mouse = sub.add_parser("mouse", help="鼠标实时遥操作（保持力矩，ESC 释放）")
    _add_common(p_mouse)
    p_mouse.set_defaults(retries=4, iterations=25, pos_tol_mm=1.0,
                         rot_tol_deg=0.5)
    p_mouse.add_argument("--fps", type=float, default=30.0,
                         help="控制频率 Hz，默认 30")
    p_mouse.add_argument("--vmax-mm", type=float, default=30.0,
                         help="平移最大速度 mm/s，默认 30")
    p_mouse.add_argument("--wmax-deg", type=float, default=20.0,
                         help="偏航最大角速度 deg/s，默认 20")
    p_mouse.add_argument("--mouse-max-joint-step", type=float, default=8.0,
                         help="单周期关节最大变化 deg，默认 8")
    p_mouse.add_argument("--mouse-mode", choices=("velocity", "increment"),
                         default="velocity",
                         help="默认控制方式: velocity=按速度(按住持续走)，"
                              "increment=按距离/角度(拖多少走多少)；"
                              "运行中按 M 切换。默认 velocity")
    p_mouse.add_argument("--drag-range-mm", type=float, default=60.0,
                         help="increment 模式拖满窗口对应的平移距离 mm，默认 60")
    p_mouse.add_argument("--drag-range-deg", type=float, default=45.0,
                         help="increment 模式拖满窗口对应的偏航角度 deg，默认 45")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.mode == "step":
            return cmd_step(args)
        if args.mode == "go":
            return cmd_go(args)
        if args.mode == "mouse":
            return cmd_mouse(args)
        parser.error(f"未知模式: {args.mode}")
    except KeyboardInterrupt:
        print("\n用户中断。")
        return 130
    except Exception as e:  # noqa: BLE001
        if getattr(args, "debug", False):
            traceback.print_exc()
        print(f"[错误] {e}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
