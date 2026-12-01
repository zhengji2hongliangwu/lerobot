"""基于 fibo_motion 的末端 IK 后端（全参数版）。

相比原版 FiboIKTracker 的增强：
- 完整暴露 fibo_motion.Robot.ik 的全部 IK 选项：backend / solve_type /
  use_analytic / attempts / max_iterations / position_tolerance /
  orientation_tolerance / position_only / fixed_joints。
- 不再硬编码「6D → 位置优先 → hold」三级回退，而是直接用 AUTO 后端
  （fibos_motion 内部会自动走 MS-DLS 热启动 + FiboTRAC-IK 兜底），
  或由调用方显式指定 backend。
- 保留 deadband / max_step / fixed_joints 等上层抗抖参数。

接口约定与 so101_kin.IKTracker 保持一致：
- 目标位姿是 [pos(3), rot6d(6), (gripper_norm)]，与模型输出同构；
- 输入/输出关节量纲是「电机度」，内部与 fibo_motion 交互用弧度。
"""

from __future__ import annotations

import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# so101_kin.py 在上一级目录（lerobot_flow/），直接 import 本模块时也要能找到
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so101_kin import matrix_to_quat  # noqa: E402


def _relaxed_urdf(src: str | Path, pad_deg: float) -> Path:
    """把 URDF 里各关节限位放宽 pad_deg，供 IK 使用。

    训练数据里 shoulder_lift 实际到 -103.3°，而 URDF 写的是 ±100°；
    不放宽的话完整 6D IK 在物理构型上直接判无解。
    """
    src = Path(src)
    root = ET.parse(src).getroot()
    pad = math.radians(float(pad_deg))
    for joint in root.findall("joint"):
        if joint.get("type") in ("fixed", "continuous"):
            continue
        lim = joint.find("limit")
        if lim is None:
            continue
        lo = float(lim.get("lower", "0"))
        hi = float(lim.get("upper", "0"))
        lim.set("lower", f"{lo - pad:.9g}")
        lim.set("upper", f"{hi + pad:.9g}")
    out_dir = Path(tempfile.mkdtemp(prefix="fibo_ik_"))
    out = out_dir / f"{src.stem}_pad{pad_deg:g}deg.urdf"
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


# fibo_motion solve_type 枚举的可读名，用于报告
SOLVE_TYPE_NAMES = {
    0: "Speed",
    1: "Distance",
    2: "Manip1",
    3: "Manip2",
    4: "Manip3",
}

BACKEND_NAMES = {"auto": "AUTO", "trac_ik": "TRAC_IK", "msdls": "MSDLS"}


class FiboIKTracker:
    """fibo_motion.Robot 驱动的逐帧 IK，接口与 IKTracker 相同。

    Parameters
    ----------
    kin:
        so101_kin 运动学对象（build_kinematics_from_cfg 返回值）。
    backend:
        fibo IK 后端："auto"（默认，MS-DLS 热启动 + TRAC-IK 兜底）、
        "trac_ik"（只用 TRAC-IK）、"msdls"（只用多起点阻尼最小二乘）。
    solve_type:
        TRAC-IK 求解模式：0=Speed, 1=Distance, 2=Manip1, 3=Manip2, 4=Manip3。
        只有 backend="trac_ik" 时生效。
    use_analytic:
        用解析解作为候选初值（仅在存在可用解析解模型时生效）。
    attempts:
        MS-DLS 候选初值/随机重启次数，默认 10。
    max_iterations:
        MS-DLS 单次精化最大迭代，0 = SDK 默认 200。
    timeout:
        时间预算（秒），默认 0.05。
    pos_tol / rot_tol:
        成功判定的位置/姿态误差阈值（m / rad）。
    position_only:
        True = 只约束位置（姿态自由），可解空间更大但末端朝向不稳定。
    limit_pad_deg:
        构造 robot 时放宽 URDF 关节限位的度数，0 = 不改。
    fixed_joints:
        锁定关节，默认自动锁定 URDF 里的夹爪关节。
    deadband_deg / max_step_deg:
        上层抗抖：死区 + 单帧增量限幅。
    """

    def __init__(
        self,
        kin,
        *,
        backend: str = "auto",
        solve_type: int = 0,
        use_analytic: bool = False,
        attempts: int = 10,
        max_iterations: int = 0,
        timeout: float = 0.05,
        pos_tol: float = 5e-4,
        rot_tol: float = 5e-3,
        position_only: bool = False,
        limit_pad_deg: float = 5.0,
        fixed_joints: str | None = None,
        deadband_deg: float | None = None,
        max_step_deg: float | None = None,
    ):
        import fibo_motion as fm
        from so101_kin import SO101Kinematics, UNIT_SCALE  # noqa: PLC0415
        import math as _math

        self.fm = fm
        self.kin = kin
        self._SO101Kinematics = SO101Kinematics
        self._UNIT_SCALE = UNIT_SCALE
        self._math = _math
        self._limit_pad_deg = float(limit_pad_deg)
        self._fallback_kin = None  # lazy init，首次 FiboError 时构造

        urdf = (
            _relaxed_urdf(kin.urdf_path, limit_pad_deg)
            if limit_pad_deg > 0
            else Path(kin.urdf_path)
        )
        self.urdf_used = urdf
        self.robot = fm.Robot(str(urdf), base_link="base", tip_link="jaw")

        names = list(self.robot.joint_names())
        self.joint_names = names
        self.arm_fibo_idx = np.array(
            [names.index(n) for n in kin.urdf_joint_names], dtype=int
        )
        extra = [n for n in names if n not in kin.urdf_joint_names]
        self.fixed_joints = ",".join(extra) if fixed_joints is None else fixed_joints

        # IK 参数
        self.backend = backend
        self.solve_type = int(solve_type)
        self.use_analytic = bool(use_analytic)
        self.attempts = int(attempts)
        self.max_iterations = int(max_iterations)
        self.timeout = float(timeout)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.position_only = bool(position_only)

        # 上层抗抖
        self.deadband = kin.ik_deadband_deg if deadband_deg is None else max(0.0, float(deadband_deg))
        self.max_step = kin.ik_max_step_deg if max_step_deg is None else max(0.0, float(max_step_deg))

        self.q_cmd: np.ndarray | None = None
        self.fail_count = 0
        self._name = (
            f"fibo-{BACKEND_NAMES.get(backend, backend)}"
            f"-{SOLVE_TYPE_NAMES.get(solve_type, solve_type)}"
            f"-ua{'+' if use_analytic else '-'}"
            f"-a{attempts}"
            f"-pad{limit_pad_deg}"
            + ("-pos" if position_only else "")
        )

    @property
    def name(self) -> str:
        return self._name

    def reset(self):
        self.q_cmd = None

    def _ensure_fallback_kin(self):
        """首次 FiboError 时 lazy init 一个 SO101Kinematics 回退。

        从 self.kin 反射所有构造参数，用同一份放宽 URDF + margin=0。
        这样 fibo 失败时不用保持旧命令（误差几十 mm），
        而是回退到 numpy IK 尽力解（误差通常 < 2 mm）。
        """
        if self._fallback_kin is not None:
            return self._fallback_kin
        kin = self.kin
        _math = self._math
        joint_map: dict[str, dict] = {}
        # arm_motor_names 里可能含一个 gripper（不在 urdf_joint_names 里），
        # 但 SO101Kinematics 构造时会从 motor_names 推断 gripper，
        # 所以 joints 只给参与 FK 的臂关节 + gripper 即可。
        arm_motor_names = [kin.motor_names[i] for i in kin.arm_idx]
        gripper_key = kin.gripper.get("dataset") if kin.gripper else None
        offsets = kin._off
        muls = kin._mul
        n = len(kin.urdf_joint_names)
        for i, motor in enumerate(arm_motor_names):
            urdf_name = kin.urdf_joint_names[i] if i < n else ""
            scale = muls[i] / self._UNIT_SCALE["deg"] if i < len(muls) else 1.0
            offset = offsets[i] if i < len(offsets) else 0.0
            joint_map[motor] = {"joint": urdf_name, "unit": "deg", "scale": scale, "offset": offset}
        # gripper 映射
        if gripper_key and gripper_key not in joint_map:
            joint_map[gripper_key] = {"joint": gripper_key, "unit": "deg"}

        # 从 tool_t / tool_R 反推 tool_xyz / tool_rpy
        tool_xyz = tuple(kin.tool_t.tolist())
        R = kin.tool_R
        if abs(abs(R[2, 2]) - 1) < 1 - 1e-9:
            cy = _math.copysign(1.0, R[2, 2])
            tool_rpy = (
                0.0,
                0.0,
                _math.degrees(_math.atan2(-cy * R[0, 1], cy * R[0, 0])),
            )
        else:
            tool_rpy = (
                _math.degrees(_math.atan2(R[1, 2], R[0, 2])),
                _math.degrees(_math.atan2(-R[2, 2], _math.sqrt(max(0, 1 - R[2, 2] ** 2)))),
                _math.degrees(_math.atan2(R[2, 1], -R[2, 0])),
            )

        # 同一份放宽 URDF（和 fibo 用的一致）
        urdf_src = (
            _relaxed_urdf(kin.urdf_path, self._limit_pad_deg)
            if self._limit_pad_deg > 0
            else Path(kin.urdf_path)
        )
        ik_cfg = {
            "max_iters": kin.ik_max_iters,
            "tol_pos": kin.ik_tol_pos,
            "tol_rot": kin.ik_tol_rot,
            "damping": kin.ik_damping,
            "max_dq_deg": _math.degrees(kin.ik_max_dq),
            "use_limits": True,
            "limit_margin_deg": 0.0,  # fibo 用的就是同一份放宽 URDF + margin=0
            "deadband_deg": 0.0,
            "max_step_deg": 0.0,
        }
        self._fallback_kin = self._SO101Kinematics(
            urdf_src,
            joint_map,
            base_link="base",
            end_effector_link=kin.arm_motor_names[0] if False else "jaw",
            pose_format=kin.pose_format,
            quat_order=kin.quat_order,
            joint_unit="deg",
            tool_xyz=tool_xyz,
            tool_rpy=tool_rpy,
            gripper=kin.gripper,
            ik_cfg=ik_cfg,
        )
        return self._fallback_kin

    def step(self, target_pose, measured_motor=None, *, force_seed_from_measured: bool = False) -> tuple[np.ndarray, dict]:
        kin = self.kin
        idx = kin.arm_idx

        # 默认策略：首帧用实测角做起点，之后接上一帧命令解，切断「实测噪声 -> IK」回路。
        # force_seed_from_measured=True 时始终用 measured_motor 做 seed（用于静止保持噪声敏感度测试）。
        if force_seed_from_measured and measured_motor is not None:
            ref = kin._full_vector(measured_motor).copy()
        elif self.q_cmd is None:
            ref = (
                np.zeros(len(kin.motor_names), dtype=np.float64)
                if measured_motor is None
                else kin._full_vector(measured_motor).copy()
            )
        else:
            ref = self.q_cmd

        p_t, R_t = kin.decode_pose(target_pose)
        quat = matrix_to_quat(R_t)

        seed = np.zeros(len(self.joint_names), dtype=np.float64)
        seed[self.arm_fibo_idx] = kin.to_rad(ref)

        pose = self.fm.Pose(
            float(p_t[0]), float(p_t[1]), float(p_t[2]),
            float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
        )

        try:
            sol = np.asarray(
                self.robot.ik(
                    pose,
                    seed=seed,
                    timeout=self.timeout,
                    position_tolerance=self.pos_tol,
                    orientation_tolerance=self.rot_tol,
                    max_iterations=self.max_iterations,
                    attempts=self.attempts,
                    backend=self.backend,
                    solve_type=self.solve_type,
                    position_only=self.position_only,
                    use_analytic=self.use_analytic,
                    fixed_joints=self.fixed_joints,
                ),
                dtype=np.float64,
            )
            q = ref.copy()
            q[idx] = kin.to_motor(sol[self.arm_fibo_idx])
        except self.fm.FiboError:
            self.fail_count += 1
            # Fibo_motion 内部（MS-DLS / TRAC-IK）其实已经算出了一个
            # 「最优近似解」（所有 seed 候选里误差最小的那个），
            # 但 SDK 层 solveMsdlsUnlocked 在 !converged 时直接 return false
            # 不把 result.q 拷到 out，Python 绑定层直接 throw——整条链路
            # 把这个最近解丢了。这里用 numpy IK（同一份放宽 URDF、同 seed、同容差）
            # 做回退，可把「保持旧命令」的几十 mm 误差压到几 mm。
            try:
                fb_kin = self._ensure_fallback_kin()
                q_fb, _ = fb_kin.ik(target_pose, seed_motor=ref)
                q = kin._full_vector(q_fb).copy()
            except Exception:  # noqa: BLE001
                q = ref.copy()

        # 单帧增量限幅
        if self.max_step > 0:
            d = q[idx] - ref[idx]
            big = float(np.max(np.abs(d))) if d.size else 0.0
            if big > self.max_step:
                q[idx] = ref[idx] + d * (self.max_step / big)

        # 死区
        if self.q_cmd is not None and self.deadband > 0:
            d = q[idx] - self.q_cmd[idx]
            if float(np.max(np.abs(d))) < self.deadband:
                q[idx] = self.q_cmd[idx]

        self.q_cmd = q

        # 用 numpy FK 复核实际残差
        p, R = kin.fk(q)
        pos_err = float(np.linalg.norm(p - p_t))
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
        return q, {"pos_err": pos_err, "rot_err": rot_err}
