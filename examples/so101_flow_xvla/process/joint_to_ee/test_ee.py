"""
SO-101「URDF ↔ 实机」匹配测试
==========================================================================

目的
----
``convert_joint_to_ee.py`` 只保证「按 URDF 计算」，不保证「URDF 与实机一致」。
本脚本提供一套由易到难的检查，用来判断：

    1. URDF 能不能被正确解析，关节链/末端 link/limit 是否合理；
    2. YAML 里的关节映射、单位、scale、offset 是否与数据集/电机名对得上；
    3. 实机读到的关节角送进 URDF 后，末端位姿是否与肉眼/尺子测量一致；
    4. 每个关节的正方向、行程、零位是否与 URDF 一致。

五种模式
--------
offline   不接硬件。检查 URDF 解析、关节链、limit、q=0 位姿；
          可选 --dataset 检查数据集特征名映射；
          可选 --placo 用 placo(Pinocchio) 对同一 URDF 做 FK 交叉验证。

pose      接实机，读取当前关节角 -> FK -> 打印末端位置/姿态；
          可选 --watch 连续刷新。用于快速看“读数是否合理”。

jog       接实机，键盘手动点动（推荐用于手把手核对方向/行程）：
          脚本不自动运动，完全由你按键控制，按一下动一下；
          每个关节的可用范围 = 「电机标定范围 ∩ URDF limit」再留安全余量，
          目标角一律 clamp 到该范围，**到限位就动不了**，不会越界。
          含两种模式，按 c 随时切换：
            关节模式：↑/w 正转、↓/s 反转、←→/Tab 选关节、1-9 直选；
            末端模式：控制末端在 x/y/z 上前后左右上下移动，用数值 IK
                      （差分雅可比 + 阻尼最小二乘）反解关节角，
                      同样逐关节 clamp 到限位、单步限幅，超限动不了。

joint     接实机，逐个关节做小角度位移测试（核心）：
          机械臂先摆到中间位姿，然后每个关节单独 +delta（默认 8°），
          脚本用实际关节角算 FK，预测末端位移；你用尺子量实际位移、
          观察方向，脚本给出 scale/unit/offset 的修改建议。

measure   接实机，抽检若干位姿：脚本算 FK 位置，你输入尺子量到的
          base_link 坐标，脚本计算残差并判断是否存在固定偏移/比例误差。

安全
----
* jog / joint / measure 会真实驱动机械臂，请先清空工作空间、手边留急停/断电开关；
* jog 完全按键控制，单次只移动一个关节一步（默认 2°，可调），且受上下限约束；
* joint 默认每次只动一个关节、默认 8°，并且受 max_relative_target 限制；
* 开始前会把力矩临时关闭，让你手动摆到中间位姿，然后重新使能；
* 任何异常都会在 finally 中断开机器人（默认断开时卸力）。

依赖
----
    numpy / PyYAML / lerobot
    --placo 额外需要: pip install -e ".[kinematics]"  (placo)

用法
----
    # 1) 离线自检（推荐先跑）
    python test_ee.py offline -c config/so101_ee.yaml
    python test_ee.py offline -c config/so101_ee.yaml --dataset <数据集根目录>
    python test_ee.py offline -c config/so101_ee.yaml --placo

    # 2) 实机姿态读数（只读，不驱动）
    python test_ee.py pose -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614
    python test_ee.py pose -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --watch

    # 3) 键盘手动点动（会动，按一下动一下，受上下限约束）
    #    关节模式（默认）
    python test_ee.py jog -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614
    #    末端 xyz 模式（↑前 ↓后 ←左 →右、r 上 f 下；步长 10mm）
    python test_ee.py jog -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 \
        --cartesian --ee-step 0.01

    # 4) 单关节位移测试（会动，先干跑看目标）
    python test_ee.py joint -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --dry-run
    python test_ee.py joint -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --delta-deg 8

    # 5) 绝对位置抽检
    python test_ee.py measure -c config/so101_ee.yaml --port COM10 --id follower_arm_R07260614 --samples 5

输出
----
    默认在脚本目录写 test_ee_<mode>_report.json，包含配置、URDF、机器人端口、
    每个检查/每次测量的原始数据与结论。
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

# 复用转换脚本里的 URDF 解析 / FK / YAML 解析，保证测试与转换完全同一套实现
from convert_joint_to_ee import (  # noqa: E402
    MOVABLE_JOINTS,
    UNIT_SCALE,
    ChainSpec,
    ConvertConfig,
    UrdfModel,
    fill_mimic_joints,
    fk_batch,
    load_config,
    load_info,
    matrix_to_rpy_batch,
    resolve_dataset_index,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "so101_ee.yaml"

# placo 交叉验证容差 (同一 URDF、同一 q，应该几乎完全一致)
PLACO_POS_TOL = 1e-4   # m
PLACO_ROT_TOL = 1e-4   # rad

# 手动测量的默认容差
MEASURE_TOL = 0.02     # m (2 cm)

# 单关节位移测试: 预测位移太小时，尺子测量不可靠
MIN_USEFUL_DISPLACEMENT = 0.005  # m


# ==========================================================================
# 一、通用小工具
# ==========================================================================
@dataclass
class Check:
    name: str
    status: str            # PASS | FAIL | WARN | SKIP
    detail: str = ""


def print_checks(checks: list[Check]) -> int:
    """打印检查表并返回 FAIL 数量。"""
    for c in checks:
        line = f"[{c.status:<4}] {c.name}"
        if c.detail:
            line += f": {c.detail}"
        print(line)
    n_fail = sum(1 for c in checks if c.status == "FAIL")
    print("-" * 68)
    print("结论: PASS" if n_fail == 0 else f"结论: FAIL ({n_fail} 项)")
    return n_fail


def default_output(mode: str) -> Path:
    return Path(__file__).resolve().parent / f"test_ee_{mode}_report.json"


def write_report(path: Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=_json_default)
    print(f"报告已写入: {path}")


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"无法序列化: {type(obj)}")


def ask_float(prompt: str) -> float | None:
    text = input(prompt).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        print("  输入不是数字，按跳过处理")
        return None


def ask_yes_no(prompt: str) -> bool | None:
    text = input(prompt).strip().lower()
    if not text:
        return None
    if text in ("y", "yes", "1", "是", "一致"):
        return True
    if text in ("n", "no", "0", "否", "不一致"):
        return False
    print("  无法识别，按跳过处理")
    return None


def describe_direction(vec: np.ndarray) -> str:
    """把位移向量描述成主方向，例如 '+x'。"""
    i = int(np.argmax(np.abs(vec)))
    return ("+" if vec[i] >= 0 else "-") + "xyz"[i]


# ==========================================================================
# 二、配置 / URDF / 链
# ==========================================================================
def build_chains(cfg: ConvertConfig, models: dict[Path, UrdfModel]) -> list[ChainSpec]:
    """为每条 chain 取它自己的 URDF，填充 urdf_chain，并做基本映射校验。"""
    for chain in cfg.chains:
        model = models[cfg.chain_urdf(chain)]
        chain.urdf_chain, root = model.chain_joints(
            chain.end_effector_link, cfg.chain_base(chain))
        if not chain.urdf_chain:
            raise ValueError(
                f"chain {chain.name!r} 的链为空: base={cfg.chain_base(chain) or root}, "
                f"ee={chain.end_effector_link}")
        in_chain = {j.name for j in chain.urdf_chain}
        for jm in chain.joints:
            if jm.urdf_joint not in model.joints:
                raise ValueError(
                    f"URDF({model.path.name}) 中找不到关节 {jm.urdf_joint!r}; "
                    f"已知: {sorted(model.joints)}")
            if jm.urdf_joint not in in_chain:
                raise ValueError(
                    f"关节 {jm.urdf_joint!r} 不在 {chain.name!r} 的链 "
                    f"({root} -> {chain.end_effector_link}) 上")
    return cfg.chains


def prepare(args) -> tuple[ConvertConfig, dict[Path, UrdfModel], list[ChainSpec]]:
    """读配置并为每条 chain 准备 URDF 模型 (不同 chain 可以用不同 URDF)。"""
    cfg = load_config(Path(args.config))
    models: dict[Path, UrdfModel] = {}
    for chain in cfg.chains:
        path = cfg.chain_urdf(chain)
        if path not in models:
            models[path] = UrdfModel(path)
    chains = build_chains(cfg, models)
    return cfg, models, chains


def model_of(cfg: ConvertConfig, models: dict[Path, UrdfModel], chain: ChainSpec) -> UrdfModel:
    return models[cfg.chain_urdf(chain)]


def compute_pose(chain: ChainSpec, q_map: dict[str, np.ndarray]) -> np.ndarray:
    """q_map 的值是 (N,) 数组，这里取 N=1，返回 4x4。"""
    T = fk_batch(chain.urdf_chain, q_map, 1, chain.tool_transform())
    return T[0]


def q_from_robot(chain: ChainSpec, joints_deg: dict[str, float]) -> dict[str, np.ndarray]:
    """把实机读到的关节角 (deg) 按 YAML 映射转成 URDF 关节角 (rad)。"""
    q_map: dict[str, np.ndarray] = {}
    for jm in chain.joints:
        key = str(jm.dataset_key)
        if key not in joints_deg:
            raise KeyError(
                f"实机读数里没有 {key!r}。硬件模式要求 YAML 的 joints 键使用电机名"
                f"（如 shoulder_pan.pos），可用: {sorted(joints_deg)}")
        q_map[jm.urdf_joint] = jm.to_rad(np.array([joints_deg[key]], dtype=np.float64))
    fill_mimic_joints(chain, q_map, 1)
    return q_map


def q_limit_warnings(chain: ChainSpec, q_map: dict[str, np.ndarray]) -> list[str]:
    warnings = []
    for joint in chain.urdf_chain:
        if joint.type not in MOVABLE_JOINTS or joint.lower is None or joint.upper is None:
            continue
        q = float(np.asarray(q_map.get(joint.name, [0.0]), dtype=np.float64).reshape(-1)[0])
        if q < joint.lower - 1e-9 or q > joint.upper + 1e-9:
            if joint.type == "prismatic":
                warnings.append(
                    f"{joint.name}: q={q:+.4f} m 超出 URDF limit "
                    f"[{joint.lower:+.4f}, {joint.upper:+.4f}] m")
            else:
                warnings.append(
                    f"{joint.name}: q={math.degrees(q):+.1f}° 超出 URDF limit "
                    f"[{math.degrees(joint.lower):+.1f}°, {math.degrees(joint.upper):+.1f}°]")
    return warnings


def print_pose(chain: ChainSpec, T: np.ndarray) -> None:
    p = T[:3, 3]
    R = T[:3, :3]
    rpy = matrix_to_rpy_batch(T[None, :3, :3])[0]
    # 前两「列」按列拼接 (与 convert_joint_to_ee.py / X-VLA 的 rot6d 同口径)
    rot6d = np.concatenate([R[:, 0], R[:, 1]])
    print(f"  末端位置 (m): x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f}")
    print(f"  末端姿态 (deg): roll={math.degrees(rpy[0]):+.2f}  "
          f"pitch={math.degrees(rpy[1]):+.2f}  yaw={math.degrees(rpy[2]):+.2f}")
    print(f"  rot6d (前两列, 与数据集 action[3:9] 同口径): {np.round(rot6d, 4).tolist()}")
    if abs(math.cos(rpy[1])) < 1e-3:
        print("  [提示] 当前姿态接近万向锁，roll/yaw 不唯一；请以 rot6d/旋转矩阵为准")


# ==========================================================================
# 三、offline: 不接硬件的自检
# ==========================================================================
def check_dataset_mapping(cfg: ConvertConfig, dataset_root: Path) -> list[Check]:
    checks: list[Check] = []
    try:
        info = load_info(dataset_root)
    except Exception as e:
        return [Check("dataset: 读取 meta/info.json", "FAIL", str(e))]

    for spec in cfg.inputs:
        feature = spec.name
        feat = info["features"].get(feature)
        if feat is None:
            checks.append(Check(f"dataset 特征 {feature!r}", "FAIL",
                                f"不存在; 可用: {list(info['features'])}"))
            continue
        names = feat.get("names")
        dim = int(np.prod(feat.get("shape", [0])))
        # 只检查该特征实际参与转换的 chain
        for chain in [c for c in cfg.chains if spec.uses(c.name)]:
            for jm in chain.joints:
                try:
                    idx = resolve_dataset_index(names, jm.dataset_key, feature, dim)
                    checks.append(Check(
                        f"{feature}: {jm.dataset_key!r} -> {jm.urdf_joint}",
                        "PASS", f"列下标 {idx}"))
                except Exception as e:
                    checks.append(Check(
                        f"{feature}: {jm.dataset_key!r} -> {jm.urdf_joint}",
                        "FAIL", str(e)))
            if chain.gripper is not None:
                try:
                    idx = resolve_dataset_index(names, chain.gripper.dataset_key, feature, dim)
                    checks.append(Check(
                        f"{feature}: gripper {chain.gripper.dataset_key!r}",
                        "PASS", f"列下标 {idx}"))
                except Exception as e:
                    checks.append(Check(
                        f"{feature}: gripper {chain.gripper.dataset_key!r}",
                        "FAIL", str(e)))
    return checks


def compare_with_placo(cfg: ConvertConfig, model: UrdfModel, chain: ChainSpec,
                       samples: int = 10, seed: int = 0) -> list[Check]:
    """用 placo 对同一 URDF 做 FK 交叉验证（验证解析/FK 实现，不是验证实机）。"""
    try:
        import placo  # type: ignore[import-not-found]
    except Exception as e:  # noqa: BLE001
        return [Check(f"placo FK 交叉验证 [{chain.name}]", "SKIP",
                      f"placo 不可用: {e}")]

    try:
        robot = placo.RobotWrapper(str(cfg.chain_urdf(chain)))
    except Exception as e:  # noqa: BLE001
        return [Check(f"placo FK 交叉验证 [{chain.name}]", "SKIP",
                      f"placo 加载 URDF 失败: {e}")]

    movable = [j for j in chain.urdf_chain
               if j.type in MOVABLE_JOINTS and j.mimic_joint is None]
    rng = np.random.default_rng(seed)
    configs: list[dict[str, float]] = [{}]  # 第一组 q=0
    for _ in range(samples):
        q: dict[str, float] = {}
        for j in movable:
            if j.lower is not None and j.upper is not None and j.type != "continuous":
                lo, hi = j.lower, j.upper
            else:
                lo, hi = -math.pi, math.pi
            q[j.name] = float(rng.uniform(lo, hi))
        configs.append(q)

    max_pos = 0.0
    max_rot = 0.0
    try:
        for q in configs:
            q_arrays = {k: np.array([v], dtype=np.float64) for k, v in q.items()}
            fill_mimic_joints(chain, q_arrays, 1)
            T_ours = compute_pose(chain, q_arrays)

            for name, val in q.items():
                robot.set_joint(name, val)
            robot.update_kinematics()
            T_world_ee = np.asarray(robot.get_T_world_frame(chain.end_effector_link),
                                    dtype=np.float64)
            if cfg.chain_base(chain) is None:
                T_placo = T_world_ee
            else:
                T_world_base = np.asarray(robot.get_T_world_frame(cfg.chain_base(chain)),
                                          dtype=np.float64)
                T_placo = np.linalg.inv(T_world_base) @ T_world_ee

            pos_err = float(np.linalg.norm(T_ours[:3, 3] - T_placo[:3, 3]))
            R_err = T_ours[:3, :3].T @ T_placo[:3, :3]
            cos_angle = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
            rot_err = float(math.acos(cos_angle))
            max_pos = max(max_pos, pos_err)
            max_rot = max(max_rot, rot_err)
    except Exception as e:  # noqa: BLE001
        return [Check(f"placo FK 交叉验证 [{chain.name}]", "SKIP", f"调用失败: {e}")]

    status = "PASS" if max_pos < PLACO_POS_TOL and max_rot < PLACO_ROT_TOL else "FAIL"
    return [Check(
        f"placo FK 交叉验证 [{chain.name}]",
        status,
        f"max 位置误差={max_pos:.2e} m, max 姿态误差={max_rot:.2e} rad "
        f"({samples + 1} 组随机 q; 仅验证 FK 实现，不验证实机)")]


def cmd_offline(args) -> int:
    cfg, models, chains = prepare(args)
    checks: list[Check] = []

    print(f"pose_format: {cfg.pose_format}, inputs={cfg.input_names}")
    for chain in chains:
        model = model_of(cfg, models, chain)
        print("-" * 68)
        print(f"chain {chain.name}: URDF={cfg.chain_urdf(chain)}")
        print(f"  base={cfg.chain_base(chain) or '(URDF 根 link)'} -> {chain.end_effector_link}")
        print(f"  {' -> '.join(j.name for j in chain.urdf_chain)}")
        checks.append(Check(f"{chain.name} URDF 解析", "PASS",
                            f"{model.path.name}: joints={len(model.joints)}, "
                            f"links={len(model.links)}"))
        print("  关节表:")
        for joint in chain.urdf_chain:
            limit = ""
            if joint.lower is not None and joint.upper is not None:
                if joint.type == "prismatic":
                    limit = f" [{joint.lower:+.4f}, {joint.upper:+.4f}] m"
                else:
                    limit = (f" [{math.degrees(joint.lower):+.1f}, "
                             f"{math.degrees(joint.upper):+.1f}] deg")
            print(f"    {joint.name:<18} {joint.type:<10} "
                  f"axis={np.round(joint.axis, 4).tolist()} "
                  f"origin_xyz={np.round(joint.origin_xyz, 4).tolist()}{limit}")

            if joint.lower is not None and joint.upper is not None:
                ok = joint.lower < joint.upper
                checks.append(Check(
                    f"{chain.name}/{joint.name} limit",
                    "PASS" if ok else "FAIL",
                    f"[{joint.lower:+.4f}, {joint.upper:+.4f}]"))

        # q=0 位姿
        q0 = {j.name: np.zeros(1, dtype=np.float64)
              for j in chain.urdf_chain if j.type in MOVABLE_JOINTS}
        fill_mimic_joints(chain, q0, 1)
        T0 = compute_pose(chain, q0)
        print("  q=0 FK 位姿:")
        print_pose(chain, T0)
        checks.append(Check(f"{chain.name} q=0 FK", "PASS",
                            f"p={np.round(T0[:3, 3], 4).tolist()}"))

        # 映射覆盖检查
        mapped = {jm.urdf_joint for jm in chain.joints}
        for joint in chain.urdf_chain:
            if joint.type in MOVABLE_JOINTS and joint.name not in mapped and joint.mimic_joint is None:
                checks.append(Check(
                    f"{chain.name}/{joint.name} 映射", "WARN",
                    "未在 YAML 中映射，FK 时按 0 处理"))

    if args.dataset:
        print("-" * 68)
        print(f"检查数据集映射: {args.dataset}")
        checks.extend(check_dataset_mapping(cfg, Path(args.dataset).resolve()))

    if args.placo:
        print("-" * 68)
        print("placo FK 交叉验证 ...")
        for chain in chains:
            checks.extend(compare_with_placo(
                cfg, model_of(cfg, models, chain), chain, samples=args.placo_samples))

    print("-" * 68)
    n_fail = print_checks(checks)
    write_report(Path(args.output) if args.output else default_output("offline"), {
        "mode": "offline",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "urdf": str(cfg.urdf_path),
        "chain_urdfs": {c.name: str(cfg.chain_urdf(c)) for c in chains},
        "checks": [c.__dict__ for c in checks],
    })
    return 0 if n_fail == 0 else 1


# ==========================================================================
# 四、实机连接与读数
# ==========================================================================
def add_robot_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", required=True, help="SO-101 串口，例如 COM10 或 /dev/ttyACM0")
    p.add_argument("--id", required=True, help="校准 id（与 lerobot-calibrate 时一致）")
    p.add_argument("--max-relative-target", type=float, default=10.0,
                   help="单个控制周期允许的最大关节变化 (度)，默认 10")
    p.add_argument("--connect-timeout", type=float, default=15.0,
                   help="连接机器人的超时时间 (秒)，超时即报错退出，避免串口选错时卡死；0=不限")


def _available_ports() -> list[str]:
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:  # noqa: BLE001
        return []


def connect_robot(args):
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"无法导入 SO101Follower: {e}") from e

    cfg = SO101FollowerConfig(
        port=args.port,
        id=args.id,
        use_degrees=True,
        max_relative_target=args.max_relative_target,
    )
    robot = SO101Follower(cfg)

    # robot.connect() 自身没有超时保护：串口号/设备 id 写错、或该串口不是 SO-101 时，
    # 会在等待电机握手时一直阻塞，导致终端“卡死”。这里放到子线程里执行并加超时，
    # 超时即报错退出并列出可用串口。
    timeout = float(getattr(args, "connect_timeout", 0.0) or 0.0)
    result: dict[str, object] = {}

    def _do_connect() -> None:
        try:
            robot.connect()
        except BaseException as e:  # noqa: BLE001
            result["error"] = e
        else:
            result["ok"] = True

    worker = threading.Thread(target=_do_connect, name="so101-connect", daemon=True)
    worker.start()
    worker.join(timeout if timeout > 0 else None)

    if worker.is_alive():
        ports = _available_ports()
        raise RuntimeError(
            f"连接超时（>{timeout:g}s）：port={args.port!r}, id={args.id!r}\n"
            f"  可能原因：串口号或校准 id 不对，或该串口不是 SO-101 设备。\n"
            f"  当前可用串口: {', '.join(ports) if ports else '未检测到'}\n"
            f"  提示：SO-101 follower 通常为 --port COM10 --id follower_arm_R07260614"
        )
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    print(f"已连接 SO-101: port={args.port}, id={args.id}")
    return robot


def read_joints_deg(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {k: float(v) for k, v in obs.items()
            if isinstance(k, str) and k.endswith(".pos")}


def motor_names(robot) -> set[str]:
    return set(robot.bus.motors.keys())


def motor_limits_deg(robot, motor: str) -> tuple[float, float] | None:
    """
    从 Feetech 校准信息推算该电机在「度」空间的安全范围。
    失败时返回 None（例如换了其他电机总线），由 URDF limit 兜底。
    """
    try:
        cal = robot.bus.calibration[motor]
        model = robot.bus.motors[motor].model
        max_res = robot.bus.model_resolution_table[model] - 1
        mid = (cal.range_min + cal.range_max) / 2.0
        lo = (cal.range_min - mid) * 360.0 / max_res
        hi = (cal.range_max - mid) * 360.0 / max_res
        return float(min(lo, hi)), float(max(lo, hi))
    except Exception:  # noqa: BLE001
        return None


# ==========================================================================
# 五、pose: 只读实机姿态
# ==========================================================================
def cmd_pose(args) -> int:
    cfg, models, chains = prepare(args)
    robot = connect_robot(args)
    rows: list[dict] = []
    try:
        while True:
            joints = read_joints_deg(robot)
            print("-" * 68)
            print("关节角 (deg): " + "  ".join(
                f"{k.removesuffix('.pos')}={v:+.1f}" for k, v in joints.items()))
            row = {"timestamp": time.time(), "joints_deg": joints, "chains": {}}
            for chain in chains:
                q = q_from_robot(chain, joints)
                T = compute_pose(chain, q)
                print(f"chain {chain.name}:")
                print_pose(chain, T)
                for w in q_limit_warnings(chain, q):
                    print(f"  [警告] {w}")
                row["chains"][chain.name] = {
                    "position_m": T[:3, 3].tolist(),
                    "rpy_rad": matrix_to_rpy_batch(T[None, :3, :3])[0].tolist(),
                }
            rows.append(row)
            if not args.watch:
                break
            if len(rows) > 2000:  # 长时间 watch 时限制报告体积
                rows = rows[-1000:]
            time.sleep(1.0 / max(args.fps, 0.1))
    except KeyboardInterrupt:
        print("\n停止。")
    finally:
        robot.disconnect()

    write_report(Path(args.output) if args.output else default_output("pose"), {
        "mode": "pose",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "urdf": str(cfg.urdf_path),
        "chain_urdfs": {c.name: str(cfg.chain_urdf(c)) for c in chains},
        "robot": {"port": args.port, "id": args.id},
        "samples": rows,
    })
    return 0


# ==========================================================================
# 六、joint: 单关节位移测试（核心）
# ==========================================================================
def cmd_joint(args) -> int:
    cfg, models, chains = prepare(args)
    if len(chains) != 1:
        raise SystemExit("joint 模式一次只支持一条 chain（当前配置有多条）")
    chain = chains[0]
    model = model_of(cfg, models, chain)

    delta_deg = float(args.delta_deg)
    if not 1.0 <= delta_deg <= 15.0:
        raise SystemExit("--delta-deg 建议在 1~15 度之间，避免大幅运动")
    if delta_deg > 10.0:
        print(f"[警告] delta={delta_deg}° 偏大，建议先用 5~8°")

    robot = connect_robot(args)
    results: list[dict] = []
    checks: list[Check] = []
    home: dict[str, float] = {}
    try:
        print("=" * 68)
        print("单关节位移测试")
        print("  1) 请把机械臂摆到工作空间中间，周围留出至少 30cm 空间；")
        print("  2) 手边保留急停/断电开关；")
        print("  3) 每个关节会单独移动 ±delta，并自动回到基准位姿。")
        print("=" * 68)
        if not args.yes:
            input("确认安全后按 Enter 开始（力矩将临时关闭）...")
        with robot.bus.torque_disabled():
            input("请手动把机械臂摆到中间位姿，摆好后按 Enter（力矩将重新使能）...")
        time.sleep(0.5)
        home = read_joints_deg(robot)
        print("基准关节角 (deg): " + "  ".join(
            f"{k.removesuffix('.pos')}={v:+.1f}" for k, v in home.items()))

        for jm in chain.joints:
            joint = model.joints[jm.urdf_joint]
            if joint.type not in MOVABLE_JOINTS:
                continue
            key = str(jm.dataset_key)
            if key not in home:
                checks.append(Check(f"{joint.name} 测试", "SKIP",
                                    f"YAML 键 {key!r} 不是电机名，硬件模式无法映射"))
                continue
            if key.removesuffix(".pos") not in motor_names(robot):
                checks.append(Check(f"{joint.name} 测试", "SKIP",
                                    f"实机没有电机 {key!r}"))
                continue

            # 先回到基准位姿，再读取当前值
            robot.send_action(dict(home))
            time.sleep(args.settle)
            home = read_joints_deg(robot)

            motor = key.removesuffix(".pos")
            hard_limits = motor_limits_deg(robot, motor)
            margin_deg = 3.0

            # 依次尝试 +delta / -delta：同时满足 URDF limit 与电机校准范围
            chosen: tuple[float, float] | None = None
            for sign in (+1.0, -1.0):
                target_deg = home[key] + sign * delta_deg
                q_target = float(jm.to_rad(np.array([target_deg], dtype=np.float64))[0])
                if joint.lower is not None and not (
                        joint.lower - 1e-9 <= q_target <= joint.upper + 1e-9):
                    continue
                if hard_limits is not None:
                    lo, hi = hard_limits
                    if not (lo + margin_deg <= target_deg <= hi - margin_deg):
                        continue
                chosen = (sign, target_deg)
                break
            if chosen is None:
                checks.append(Check(
                    f"{joint.name} 测试", "SKIP",
                    "±delta 都会超出 URDF/电机限位，先手动把该关节移到中间"))
                continue
            _, target_deg = chosen

            cmd = dict(home)
            cmd[key] = target_deg

            q_before = q_from_robot(chain, home)
            q_after_cmd = q_from_robot(chain, cmd)
            T0 = compute_pose(chain, q_before)
            T1_cmd = compute_pose(chain, q_after_cmd)
            dp_cmd = T1_cmd[:3, 3] - T0[:3, 3]
            dist_cmd = float(np.linalg.norm(dp_cmd))

            print("-" * 68)
            print(f"[{joint.name}] 命令 {home[key]:+.1f}° -> {cmd[key]:+.1f}° "
                  f"({cmd[key] - home[key]:+.1f}°)")
            print(f"  预测末端位移: {np.round(dp_cmd, 4).tolist()} m, "
                  f"|Δp|={dist_cmd:.4f} m, 主方向 {describe_direction(dp_cmd)}")
            if dist_cmd < MIN_USEFUL_DISPLACEMENT:
                print("  [提示] 该关节主要改变姿态，末端位移很小，尺子测量意义有限；"
                      "建议重点看方向/姿态变化")

            if args.dry_run:
                results.append({
                    "joint": joint.name, "dry_run": True,
                    "from_deg": home[key], "to_deg": cmd[key],
                    "predicted_dp_m": dp_cmd.tolist(),
                    "predicted_distance_m": dist_cmd,
                })
                continue

            ans = input("  按 Enter 执行，输入 s 跳过: ").strip().lower()
            if ans == "s":
                continue

            robot.send_action(cmd)
            time.sleep(args.settle)
            obs1 = read_joints_deg(robot)
            q1 = q_from_robot(chain, obs1)
            T1_meas = compute_pose(chain, q1)
            dp_meas = T1_meas[:3, 3] - T0[:3, 3]
            dist_meas = float(np.linalg.norm(dp_meas))
            actual_delta = obs1[key] - home[key]

            print(f"  实际关节变化: {actual_delta:+.2f}° "
                  f"(命令 {cmd[key] - home[key]:+.2f}°)")
            if abs(actual_delta - (cmd[key] - home[key])) > 2.0:
                print("  [警告] 实际关节变化与命令相差 >2°，可能被限位/负载/安全裁剪影响")
            print(f"  按实际关节角预测: {np.round(dp_meas, 4).tolist()} m, "
                  f"|Δp|={dist_meas:.4f} m, 主方向 {describe_direction(dp_meas)}")

            measured_dist = ask_float("  实测末端移动距离 (米，回车跳过): ")
            direction_ok = ask_yes_no("  实测移动方向与预测方向一致？(y/n/回车跳过): ")

            suggestion = ""
            status = "PASS"
            distance_error = None
            if measured_dist is not None and dist_meas >= MIN_USEFUL_DISPLACEMENT:
                distance_error = abs(measured_dist - dist_meas)
                tol = max(0.01, 0.3 * dist_meas)
                if distance_error > tol:
                    status = "FAIL"
                    suggestion = ("距离偏差 >30%: 检查该关节 unit/scale，"
                                  "或 URDF 连杆长度/origin 是否与实机一致")
                else:
                    suggestion = "距离在容差内"
            elif measured_dist is not None:
                distance_error = abs(measured_dist - dist_meas)
                suggestion = "预测位移 <5mm，距离不作判定"
            if direction_ok is False:
                status = "FAIL"
                suggestion = (f"方向相反: 优先把 {key} 的 scale 改为 "
                              f"{-jm.scale:g}（当前 {jm.scale:g}）")
            elif direction_ok is True and not suggestion:
                suggestion = "方向一致"

            results.append({
                "joint": joint.name,
                "dataset_key": key,
                "from_deg": home[key],
                "commanded_to_deg": cmd[key],
                "actual_to_deg": obs1[key],
                "actual_delta_deg": actual_delta,
                "predicted_dp_cmd_m": dp_cmd.tolist(),
                "predicted_distance_cmd_m": dist_cmd,
                "predicted_dp_actual_m": dp_meas.tolist(),
                "predicted_distance_actual_m": dist_meas,
                "measured_distance_m": measured_dist,
                "distance_error_m": distance_error,
                "direction_consistent": direction_ok,
                "suggestion": suggestion,
            })
            if direction_ok is not None or measured_dist is not None:
                checks.append(Check(f"{joint.name} 测试", status, suggestion))

            # 回到基准位姿，更新 home
            robot.send_action(dict(home))
            time.sleep(args.settle)
            home = read_joints_deg(robot)
    finally:
        robot.disconnect()

    print("-" * 68)
    print("测试汇总:")
    for r in results:
        if r.get("dry_run"):
            print(f"  [dry-run] {r['joint']}: 预测 |Δp|={r['predicted_distance_m']:.4f} m")
            continue
        print(f"  {r['joint']:<18} 实测={r['measured_distance_m']}  "
              f"预测={r['predicted_distance_actual_m']:.4f} m  "
              f"方向一致={r['direction_consistent']}  {r['suggestion']}")
    n_fail = print_checks(checks) if checks else 0
    write_report(Path(args.output) if args.output else default_output("joint"), {
        "mode": "joint",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "urdf": str(cfg.urdf_path),
        "chain_urdfs": {c.name: str(cfg.chain_urdf(c)) for c in chains},
        "robot": {"port": args.port, "id": args.id},
        "delta_deg": delta_deg,
        "results": results,
        "checks": [c.__dict__ for c in checks],
    })
    return 0 if n_fail == 0 else 1


# ==========================================================================
# 七、jog: 键盘手动点动（不自动运动，严格限位）
# ==========================================================================
class KeyReader:
    """
    跨平台非阻塞按键读取。

    * Windows: 用 msvcrt.kbhit()/getwch()，方向键返回 up/down/left/right；
    * 其他平台: 后台线程读 input() 行，逐字符入队（无方向键）。
    """

    def __init__(self) -> None:
        self._q: queue.Queue[str] = queue.Queue()
        self._use_msvcrt = False
        try:
            import msvcrt  # noqa: F401
            self._use_msvcrt = True
        except ImportError:
            self._use_msvcrt = False
        if not self._use_msvcrt:
            threading.Thread(target=self._pump_lines, daemon=True).start()

    def _pump_lines(self) -> None:
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                return
            for ch in line:
                self._q.put(ch)
            self._q.put("enter")

    def poll(self) -> str | None:
        """有按键则返回归一化键名，否则返回 None。"""
        if self._use_msvcrt:
            import msvcrt
            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):  # 方向键/功能键前缀
                ch2 = msvcrt.getwch()
                return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(ch2, "")
            if ch == "\x1b":
                return "esc"
            if ch in ("\r", "\n"):
                return "enter"
            if ch == "\t":
                return "tab"
            if ch == "\x03":
                raise KeyboardInterrupt
            return ch
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None


def _joint_hw_limits(jm, joint, motor_limits, margin: float):
    """
    计算某关节在「硬件度空间」的可用范围 = URDF limit ∩ 电机标定范围，
    再向内收 margin 度作为安全余量。无法确定时返回 None。

    JointMapping.to_rad(v) = v * UNIT_SCALE[unit] * scale + offset，
    故反解为 v = (q_rad - offset) / (UNIT_SCALE[unit] * scale)。
    """
    denom = UNIT_SCALE.get(jm.unit, 0.0) * jm.scale
    urdf_lo = urdf_hi = None
    if abs(denom) > 1e-12 and joint.lower is not None and joint.upper is not None:
        a = (float(joint.lower) - jm.offset) / denom
        b = (float(joint.upper) - jm.offset) / denom
        urdf_lo, urdf_hi = (a, b) if a <= b else (b, a)

    lo, hi = urdf_lo, urdf_hi
    if motor_limits is not None:
        mlo, mhi = motor_limits
        lo = mlo if lo is None else max(lo, mlo)
        hi = mhi if hi is None else min(hi, mhi)
    if lo is None or hi is None:
        return None
    lo, hi = lo + margin, hi - margin
    return (lo, hi) if lo <= hi else None


def _build_jog_items(robot, model, chain: ChainSpec,
                     joints: dict[str, float], margin: float) -> list[dict]:
    """组装可点动项：链路各活动关节 + 夹爪（若配置）。"""
    items: list[dict] = []
    motors = motor_names(robot)
    for jm in chain.joints:
        key = str(jm.dataset_key)
        if key not in joints:
            continue
        motor = key.removesuffix(".pos")
        if motor not in motors:
            continue
        joint = model.joints[jm.urdf_joint]
        if joint.type not in MOVABLE_JOINTS:
            continue
        limits = _joint_hw_limits(jm, joint, motor_limits_deg(robot, motor), margin)
        items.append({
            "key": key, "name": joint.name, "in_chain": True, "jm": jm,
            "lo": None if limits is None else limits[0],
            "hi": None if limits is None else limits[1],
        })
    if chain.gripper is not None:
        gkey = str(chain.gripper.dataset_key)
        if gkey in joints and gkey.removesuffix(".pos") in motors:
            ml = motor_limits_deg(robot, gkey.removesuffix(".pos"))
            items.append({
                "key": gkey, "name": "gripper", "in_chain": False, "jm": None,
                "lo": None if ml is None else ml[0] + margin,
                "hi": None if ml is None else ml[1] - margin,
            })
    return items


def _fmt_limit(item: dict) -> str:
    if item["lo"] is None or item["hi"] is None:
        return "限位未知"
    return f"限位 {item['lo']:+.1f}~{item['hi']:+.1f}°"


def _print_jog_table(items: list[dict], joints: dict[str, float], sel: int) -> None:
    print("-" * 68)
    print("关节一览（关节模式下 ←→/Tab 切换、1-9 直选）")
    for i, it in enumerate(items):
        mark = ">" if i == sel else " "
        print(f" {mark} [{i + 1}] {it['name']:<18} = {joints[it['key']]:+7.1f}°  "
              f"({_fmt_limit(it)})")
    print("=" * 68)


def _print_jog_help(mode: str, step_deg: float, step_m: float,
                    max_joint_step: float) -> None:
    if mode == "joint":
        print(f"[关节模式] 步长 {step_deg:.1f}°  （[ ] 调小/调大，1-9 直选，←→/Tab 切换）")
        print("  ↑/w 正向  ↓/s 反向  p 打印 FK 位姿  c 切到末端模式  q/Esc 退出")
    else:
        print(f"[末端模式] 步长 {step_m * 1000:.1f} mm  （[ ] 调小/调大）")
        print("  ↑/w +x(前)  ↓/s -x(后)  ←/a +y(左)  →/d -y(右)  r +z(上)  f -z(下)")
        print(f"  c 切回关节模式  p 打印 FK 位姿  q/Esc 退出（每步每关节最大 "
              f"{max_joint_step:g}°，超限整体等比缩小）")
        print("  注意：IK 会尽量保持末端姿态；若该方向受关节限位限制、"
              "解算位移明显偏离按键方向，本步会直接放弃。")


def _item_denom(it: dict) -> float:
    """硬件度 -> 弧度的换算系数: q_rad = v_deg * denom + offset。"""
    jm = it.get("jm")
    if jm is None:
        return 1.0
    return float(UNIT_SCALE.get(jm.unit, 1.0) * jm.scale)


def _ee_position(chain: ChainSpec, joints_deg: dict[str, float]) -> np.ndarray:
    return compute_pose(chain, q_from_robot(chain, joints_deg))[:3, 3].copy()


def _ik_joint_deltas_deg(chain: ChainSpec, joints_deg: dict[str, float],
                         chain_items: list[dict], dp: np.ndarray,
                         lam: float = 0.01, max_step_deg: float = 5.0,
                         rot_weight: float = 0.1,
                         eps: float = 1e-4) -> dict[str, float]:
    """
    数值差分雅可比 + 加权阻尼最小二乘，求使末端位置位移 ≈ dp(米) 的各关节角增量(度)。

    - Jp: 位置雅可比 (m/rad)；
    - Jr: 姿态雅可比 (rad/rad)，用 rot_weight 加权压制，避免纯位置解把动作
      摊到腕部导致末端一边平移一边翻转；
    - 目标函数: min ||Jp·dq - dp||² + w²||Jr·dq||² + λ²||dq||²。

    返回 {dataset_key: dq_deg}；无法求解返回 {}。
    """
    n = len(chain_items)
    if n == 0:
        return {}
    T0 = compute_pose(chain, q_from_robot(chain, joints_deg))
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]
    Jp = np.zeros((3, n), dtype=np.float64)
    Jr = np.zeros((3, n), dtype=np.float64)
    denoms: list[float] = []
    for k, it in enumerate(chain_items):
        denom = _item_denom(it)
        denoms.append(denom)
        if abs(denom) < 1e-12:
            continue
        pert = dict(joints_deg)
        pert[it["key"]] = joints_deg[it["key"]] + eps / denom
        T1 = compute_pose(chain, q_from_robot(chain, pert))
        Jp[:, k] = (T1[:3, 3] - p0) / eps
        dR = T1[:3, :3] @ R0.T
        Jr[:, k] = np.array([
            dR[2, 1] - dR[1, 2],
            dR[0, 2] - dR[2, 0],
            dR[1, 0] - dR[0, 1],
        ]) / (2.0 * eps)

    w = float(rot_weight)
    A = Jp.T @ Jp + (w ** 2) * (Jr.T @ Jr) + (lam ** 2) * np.eye(n)
    try:
        dq = np.linalg.solve(A, Jp.T @ np.asarray(dp, dtype=np.float64))
    except np.linalg.LinAlgError:
        return {}

    out: dict[str, float] = {}
    for k, it in enumerate(chain_items):
        denom = denoms[k]
        if abs(denom) < 1e-12:
            continue
        out[it["key"]] = float(dq[k] / denom)
    # 若某关节超过单步上限，则整体等比例缩小，保持运动方向不变
    peak = max((abs(v) for v in out.values()), default=0.0)
    if peak > max_step_deg > 0:
        s = max_step_deg / peak
        out = {k: v * s for k, v in out.items()}
    return out


def _apply_ee_move(joints_deg: dict[str, float], chain_items: list[dict],
                   dq_deg: dict[str, float]) -> tuple[dict[str, float], bool, bool]:
    """按 dq_deg 生成新指令，逐关节 clamp 到限位。返回 (cmd, clamped_any, moved_any)。"""
    cmd = dict(joints_deg)
    clamped_any = False
    moved_any = False
    for it in chain_items:
        d = float(dq_deg.get(it["key"], 0.0))
        if abs(d) < 1e-9:
            continue
        cur = joints_deg[it["key"]]
        target = cur + d
        if it["lo"] is not None and it["hi"] is not None:
            # 当前角已越界时，把当前值当成该侧的新边界：
            # 既不继续往界外推，也不会把关节反向拉回。
            lo_eff = min(it["lo"], cur)
            hi_eff = max(it["hi"], cur)
            new_val = min(max(target, lo_eff), hi_eff)
            if abs(new_val - target) > 1e-9:
                clamped_any = True
        else:
            new_val = target
        cmd[it["key"]] = new_val
        if abs(new_val - cur) > 1e-6:
            moved_any = True
    return cmd, clamped_any, moved_any



def _wait_until_reached(robot, target_deg: dict[str, float], tol_deg: float = 0.5,
                        timeout: float = 1.5,
                        fps: float = 50.0) -> tuple[dict[str, float], dict[str, float], bool]:
    """
    轮询实测关节角，直到 target_deg 中的关节都收敛到 |误差| <= tol_deg，或超时。

    舵机收到目标后需要时间运动：只 sleep 固定时间就读回位置，会把“还没走完”
    误当成“实际位移不足”。返回 (实测角, target-actual 残差, 是否到位)。
    """
    t_end = time.time() + max(float(timeout), 0.0)
    cur = read_joints_deg(robot)
    while True:
        residual = {k: float(target_deg[k]) - cur.get(k, float(target_deg[k]))
                    for k in target_deg}
        if all(abs(v) <= tol_deg for v in residual.values()):
            return cur, residual, True
        if time.time() >= t_end:
            return cur, residual, False
        time.sleep(1.0 / max(fps, 1.0))
        cur = read_joints_deg(robot)


def _ee_log_line(chain: ChainSpec, joints_deg: dict[str, float],
                 dp: np.ndarray, pred: np.ndarray, moved: np.ndarray) -> str:
    p = _ee_position(chain, joints_deg)
    return (f"[末端] x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f} m | "
            f"指令 {dp[0] * 1000:+.1f}/{dp[1] * 1000:+.1f}/{dp[2] * 1000:+.1f} mm | "
            f"预测 {pred[0] * 1000:+.1f}/{pred[1] * 1000:+.1f}/{pred[2] * 1000:+.1f} | "
            f"实测 {moved[0] * 1000:+.1f}/{moved[1] * 1000:+.1f}/{moved[2] * 1000:+.1f} mm")


def cmd_jog(args) -> int:
    cfg, models, chains = prepare(args)
    if len(chains) != 1:
        raise SystemExit("jog 模式一次只支持一条 chain")
    chain = chains[0]
    model = model_of(cfg, models, chain)

    margin = float(args.margin_deg)
    robot = connect_robot(args)
    try:
        joints = read_joints_deg(robot)
        items = _build_jog_items(robot, model, chain, joints, margin)
        if not items:
            raise SystemExit("没有找到可点动的关节（YAML 键与实机电机名不匹配？）")

        chain_items = [it for it in items if it["in_chain"]]
        unknown = [it["name"] for it in items if it["lo"] is None]
        step_deg = float(args.step)
        step_m = float(args.ee_step)
        max_joint_step = float(args.ee_max_joint_step)
        mode = "ee" if args.cartesian else "joint"

        print("=" * 68)
        print("键盘手动点动")
        print("  脚本不会自动运动，按一下动一下；")
        print("  可用范围 = 电机标定范围 ∩ URDF limit，再留 "
              f"{margin:g}° 安全余量；到限位就动不了。")
        print("  c 键在「关节模式」和「末端 xyz 模式」之间切换。")
        print("=" * 68)
        if unknown:
            print(f"[警告] 以下关节未能确定限位，将不做越界保护，请手动留意: "
                  f"{', '.join(unknown)}")
        _print_jog_table(items, joints, 0)
        _print_jog_help(mode, step_deg, step_m, max_joint_step)

        if not args.yes:
            input("确认安全（周围留空间、手边有急停）后按 Enter 开始...")

        reader = KeyReader()
        sel = 0
        events: list[dict] = []

        while True:
            key = reader.poll()
            if key is None:
                time.sleep(1.0 / max(args.fps, 1.0))
                continue
            if key in ("q", "esc"):
                break

            # ---- 与模式无关的公共按键 ----
            if key == "c":
                mode = "joint" if mode == "ee" else "ee"
                print()
                _print_jog_help(mode, step_deg, step_m, max_joint_step)
                continue
            if key in ("p", " "):
                q = q_from_robot(chain, joints)
                T = compute_pose(chain, q)
                print()
                print("当前关节角 (deg): " + "  ".join(
                    f"{k.removesuffix('.pos')}={v:+.1f}" for k, v in joints.items()))
                print_pose(chain, T)
                for w in q_limit_warnings(chain, q):
                    print(f"  [警告] {w}")
                continue
            if key in ("[", "-"):
                if mode == "joint":
                    step_deg = max(0.1, step_deg / 2.0)
                else:
                    step_m = max(0.001, step_m / 2.0)
                print()
                _print_jog_help(mode, step_deg, step_m, max_joint_step)
                continue
            if key in ("]", "+", "="):
                if mode == "joint":
                    step_deg = min(step_deg * 2.0,
                                   max(float(args.max_relative_target), 1.0))
                else:
                    step_m = min(step_m * 2.0, 0.1)
                print()
                _print_jog_help(mode, step_deg, step_m, max_joint_step)
                continue

            # ================= 末端笛卡尔点动 =================
            if mode == "ee":
                vec = None
                if key in ("up", "w"):
                    vec = (1.0, 0.0, 0.0)    # +x 前
                elif key in ("down", "s"):
                    vec = (-1.0, 0.0, 0.0)   # -x 后
                elif key in ("left", "a"):
                    vec = (0.0, 1.0, 0.0)    # +y 左
                elif key in ("right", "d"):
                    vec = (0.0, -1.0, 0.0)   # -y 右
                elif key == "r":
                    vec = (0.0, 0.0, 1.0)    # +z 上
                elif key == "f":
                    vec = (0.0, 0.0, -1.0)   # -z 下
                if vec is None:
                    continue

                dp = np.array(vec, dtype=np.float64) * step_m
                dq_deg = _ik_joint_deltas_deg(
                    chain, joints, chain_items, dp,
                    lam=float(args.ik_damping), max_step_deg=max_joint_step,
                    rot_weight=float(args.ik_rotation_weight))
                if not dq_deg:
                    print("[IK] 求解失败（雅可比奇异或已到工作空间边界）")
                    continue

                cmd, clamped_any, moved_any = _apply_ee_move(
                    joints, chain_items, dq_deg)
                if not moved_any:
                    print("[IK] 关节已到限位，末端无法继续移动")
                    events.append({"mode": "ee", "dir": vec, "blocked": True,
                                   "timestamp": time.time()})
                    continue

                # 发送前方向校验：用「限位裁剪后的指令」做一次 FK，确认预测位移
                # 确实沿按键方向。关节被限位卡住时解算结果会跑偏甚至反向，
                # 这种情况宁可不发，避免末端乱走。
                req = float(np.linalg.norm(dp))
                p0 = _ee_position(chain, joints)
                pred = _ee_position(chain, cmd) - p0
                dir_hat = dp / max(req, 1e-12)
                proj = float(np.dot(pred, dir_hat))
                lateral = float(np.linalg.norm(pred - proj * dir_hat))
                if proj < 0.5 * req or lateral > 0.5 * req:
                    print(f"[IK] 该方向受关节限位/工作空间限制：预测位移 "
                          f"dx={pred[0] * 1000:+.1f} dy={pred[1] * 1000:+.1f} "
                          f"dz={pred[2] * 1000:+.1f} mm，偏离按键方向过大，已放弃本步")
                    events.append({
                        "mode": "ee", "dir": vec, "step_m": step_m,
                        "dq_deg": {k: round(v, 3) for k, v in dq_deg.items()},
                        "predicted_m": [round(float(x), 5) for x in pred],
                        "refused": True, "timestamp": time.time(),
                    })
                    continue

                prev = joints
                try:
                    sent = robot.send_action(cmd)
                except Exception as e:  # noqa: BLE001
                    print(f"[IK] 发送失败: {e}")
                    continue
                # send_action 会按 max_relative_target 再裁剪一次目标；被裁剪时
                # 实际运动必然小于预测，这里显式提示，避免误判成 IK 不准。
                clipped = [f"{k.removesuffix('.pos')} {float(sent[k]) - cmd[k]:+.1f}°"
                           for k in cmd
                           if k in sent and abs(float(sent[k]) - cmd[k]) > 1e-6]
                if clipped:
                    print(f"[警告] 目标被 max_relative_target 裁剪: {', '.join(clipped)}")
                # 等到关节真正到位再读位置，否则读到的只是“还没走完”的中间值，
                # 会表现为实测位移明显小于预测。
                time.sleep(max(float(args.settle), 0.05))
                joints, residual, reached = _wait_until_reached(
                    robot, cmd, timeout=max(1.5, 4.0 * float(args.settle)))
                moved = _ee_position(chain, joints) - _ee_position(chain, prev)
                events.append({
                    "mode": "ee", "dir": vec, "step_m": step_m,
                    "dq_deg": {k: round(v, 3) for k, v in dq_deg.items()},
                    "predicted_m": [round(float(x), 5) for x in pred],
                    "moved_m": [round(float(x), 5) for x in moved],
                    "clamped": bool(clamped_any), "reached": bool(reached),
                    "timestamp": time.time(),
                })
                print(_ee_log_line(chain, joints, dp, pred, moved)
                      + ("  (部分关节限位裁剪)" if clamped_any else ""))
                if not reached:
                    worst = max(residual, key=lambda k: abs(residual[k]))
                    print(f"        未到位：{worst.removesuffix('.pos')} 还差 "
                          f"{residual[worst]:+.2f}°（重力/负载/限位导致）")
                continue

            # ================= 关节角点动 =================
            direction = 0
            clamped = False
            if key in ("up", "w"):
                direction = 1
            elif key in ("down", "s"):
                direction = -1
            elif key in ("left", "tab"):
                sel = (sel - 1) % len(items)
            elif key == "right":
                sel = (sel + 1) % len(items)
            elif key.isdigit() and key != "0":
                idx = int(key) - 1
                if idx < len(items):
                    sel = idx

            if direction == 0:
                continue

            it = items[sel]
            cur = joints[it["key"]]
            target = cur + direction * step_deg
            if it["lo"] is not None and it["hi"] is not None:
                new_val = min(max(target, it["lo"]), it["hi"])
                clamped = abs(new_val - target) > 1e-9
            else:
                new_val = target

            # 方向校验：限制后的目标若没有沿请求方向真正前进（已到/已超限位），
            # 则不动作。这样即便当前角已略微超出限位，也不会反向拉回。
            blocked = ((direction > 0 and new_val <= cur + 1e-9)
                       or (direction < 0 and new_val >= cur - 1e-9))
            if blocked:
                at = "上限" if direction > 0 else "下限"
                print(f"[{it['name']}] 已到{at}（{_fmt_limit(it)}，当前 {cur:+.1f}°），"
                      f"无法继续")
                events.append({"joint": it["name"], "key": it["key"],
                               "blocked": True, "value_deg": cur, "timestamp": time.time()})
                continue

            cmd = dict(joints)
            cmd[it["key"]] = new_val
            try:
                robot.send_action(cmd)
            except Exception as e:  # noqa: BLE001
                print(f"[{it['name']}] 发送失败: {e}")
                continue
            time.sleep(max(float(args.settle), 0.05))
            joints, residual, reached = _wait_until_reached(
                robot, {it["key"]: new_val},
                timeout=max(1.5, 4.0 * float(args.settle)))
            events.append({"joint": it["name"], "key": it["key"],
                           "from_deg": cur, "to_deg": joints[it["key"]],
                           "clamped": clamped, "reached": bool(reached),
                           "timestamp": time.time()})
            print(f"[{it['name']}] {cur:+.1f}° -> {joints[it['key']]:+.1f}°"
                  f"（目标 {new_val:+.1f}°"
                  f"{'，接近限位已限制' if clamped else ''}"
                  f"{'，未到位' if not reached else ''}）")
    finally:
        print()
        robot.disconnect()

    write_report(Path(args.output) if args.output else default_output("jog"), {
        "mode": "jog",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "urdf": str(cfg.urdf_path),
        "chain_urdfs": {c.name: str(cfg.chain_urdf(c)) for c in chains},
        "robot": {"port": args.port, "id": args.id},
        "margin_deg": margin,
        "start_mode": mode,
        "items": [{"name": it["name"], "key": it["key"], "in_chain": it["in_chain"],
                   "lo_deg": it["lo"], "hi_deg": it["hi"]} for it in items],
        "events": events,
    })
    return 0


# ==========================================================================
# 八、measure: 绝对位置抽检
# ==========================================================================
def cmd_measure(args) -> int:
    cfg, models, chains = prepare(args)
    if len(chains) != 1:
        raise SystemExit("measure 模式一次只支持一条 chain")
    chain = chains[0]
    robot = connect_robot(args)
    samples: list[dict] = []
    try:
        print("=" * 68)
        print("绝对位置抽检")
        print("  以 base_link 原点为原点，按 URDF 坐标轴测量末端位置（米）。")
        print("  SO-101 的 base_link 通常 x 向前、y 向左、z 向上；")
        print("  建议在桌面上标出 base 原点，并用直尺/卷尺测量。")
        print("=" * 68)
        for i in range(args.samples):
            print("-" * 68)
            print(f"位姿 {i + 1}/{args.samples}")
            with robot.bus.torque_disabled():
                input("请手动把末端移到一个方便测量的位置，按 Enter（力矩将重新使能）...")
            time.sleep(0.3)
            joints = read_joints_deg(robot)
            q = q_from_robot(chain, joints)
            T = compute_pose(chain, q)
            p = T[:3, 3]
            print(f"  FK 预测 (m): x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f}")
            for w in q_limit_warnings(chain, q):
                print(f"  [警告] {w}")

            mx = ask_float("  实测 x (m，回车跳过): ")
            my = ask_float("  实测 y (m，回车跳过): ")
            mz = ask_float("  实测 z (m，回车跳过): ")
            if mx is None or my is None or mz is None:
                print("  跳过该位姿")
                continue
            measured = np.array([mx, my, mz], dtype=np.float64)
            residual = measured - p
            samples.append({
                "pose_index": i,
                "joints_deg": joints,
                "fk_position_m": p.tolist(),
                "measured_position_m": measured.tolist(),
                "residual_m": residual.tolist(),
                "residual_norm_m": float(np.linalg.norm(residual)),
            })
            print(f"  残差 (m): {np.round(residual, 4).tolist()}, "
                  f"|r|={np.linalg.norm(residual):.4f}")
    finally:
        robot.disconnect()

    checks: list[Check] = []
    if samples:
        norms = np.array([s["residual_norm_m"] for s in samples])
        residuals = np.array([s["residual_m"] for s in samples])
        mean_r = residuals.mean(axis=0)
        max_norm = float(norms.max())
        checks.append(Check("绝对位置残差", "PASS" if max_norm <= args.tolerance else "FAIL",
                            f"max |r|={max_norm:.4f} m (容差 {args.tolerance} m)"))
        if len(samples) >= 2 and np.linalg.norm(mean_r) > args.tolerance / 2:
            checks.append(Check(
                "系统性偏移", "WARN",
                f"平均残差={np.round(mean_r, 4).tolist()} m；"
                "若各点残差方向一致，可能是 base/TCP 偏移或关节零位偏差"))
        print("-" * 68)
        print(f"平均残差 (m): {np.round(mean_r, 4).tolist()}")
        print(f"最大 |r| (m): {max_norm:.4f}")
        n_fail = print_checks(checks)
    else:
        n_fail = 0
        print("没有有效测量数据。")

    write_report(Path(args.output) if args.output else default_output("measure"), {
        "mode": "measure",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "urdf": str(cfg.urdf_path),
        "chain_urdfs": {c.name: str(cfg.chain_urdf(c)) for c in chains},
        "robot": {"port": args.port, "id": args.id},
        "tolerance_m": args.tolerance,
        "samples": samples,
        "checks": [c.__dict__ for c in checks],
    })
    return 0 if n_fail == 0 else 1


# ==========================================================================
# 九、CLI
# ==========================================================================
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=str(DEFAULT_CONFIG),
                        help=f"YAML 配置 (默认 {DEFAULT_CONFIG})")
    common.add_argument("-o", "--output", default=None,
                        help="报告输出路径 (默认 test_ee_<mode>_report.json)")
    common.add_argument("--debug", action="store_true", help="异常时打印完整 traceback")

    parser = argparse.ArgumentParser(
        description="SO-101 URDF ↔ 实机匹配测试")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_off = sub.add_parser("offline", parents=[common],
                           help="不接硬件：URDF/映射/placo 自检")
    p_off.add_argument("--dataset", default=None,
                       help="可选：检查该 LeRobot v3.0 数据集的关节列映射")
    p_off.add_argument("--placo", action="store_true",
                       help="用 placo 对同一 URDF 做 FK 交叉验证")
    p_off.add_argument("--placo-samples", type=int, default=10,
                       help="placo 交叉验证的随机 q 数量 (默认 10)")

    p_pose = sub.add_parser("pose", parents=[common],
                            help="接实机：读取关节角并打印 FK 位姿")
    add_robot_args(p_pose)
    p_pose.add_argument("--watch", action="store_true", help="连续刷新")
    p_pose.add_argument("--fps", type=float, default=5.0, help="--watch 刷新频率")

    p_jog = sub.add_parser("jog", parents=[common],
                           help="接实机：键盘手动点动（关节/末端 xyz，严格限位）")
    add_robot_args(p_jog)
    p_jog.add_argument("--step", type=float, default=2.0,
                       help="关节模式下每次点动的角度步长 (默认 2°)")
    p_jog.add_argument("--cartesian", action="store_true",
                       help="启动即进入末端 xyz 点动模式（默认关节模式，可随时按 c 切换）")
    p_jog.add_argument("--ee-step", type=float, default=0.01,
                       help="末端模式每次点动的位移步长 (米，默认 0.01 = 10mm)")
    p_jog.add_argument("--ee-max-joint-step", type=float, default=5.0,
                       help="末端模式每步每关节最大转动量 (度，默认 5；超限整体等比缩小)")
    p_jog.add_argument("--ik-damping", type=float, default=0.01,
                       help="IK 阻尼最小二乘的阻尼系数 λ (默认 0.01)")
    p_jog.add_argument("--ik-rotation-weight", type=float, default=0.1,
                       help="IK 姿态保持权重 (默认 0.1；越大越不让末端姿态漂移，"
                            "但位置精度会下降)")
    p_jog.add_argument("--margin-deg", type=float, default=1.0,
                       help="距上下限保留的安全余量 (度，默认 1)")
    p_jog.add_argument("--fps", type=float, default=30.0,
                       help="按键轮询频率 (默认 30)")
    p_jog.add_argument("--settle", type=float, default=0.3,
                       help="点动后先等待的时间 (秒，默认 0.3)；之后会轮询关节角"
                            "直到到位，最多再等 4 倍该值")
    p_jog.add_argument("--yes", action="store_true", help="跳过开始前确认")

    p_joint = sub.add_parser("joint", parents=[common],
                             help="接实机：逐关节小角度位移测试")
    add_robot_args(p_joint)
    p_joint.add_argument("--delta-deg", type=float, default=8.0,
                         help="每个关节的测试角度 (默认 8°)")
    p_joint.add_argument("--settle", type=float, default=1.5,
                         help="每次运动后的等待时间 (秒)")
    p_joint.add_argument("--dry-run", action="store_true",
                         help="只打印目标与预测，不实际运动")
    p_joint.add_argument("--yes", action="store_true", help="跳过开始前确认")

    p_meas = sub.add_parser("measure", parents=[common],
                            help="接实机：绝对位置抽检")
    add_robot_args(p_meas)
    p_meas.add_argument("--samples", type=int, default=5, help="抽检位姿数量")
    p_meas.add_argument("--tolerance", type=float, default=MEASURE_TOL,
                        help=f"残差容差 (米，默认 {MEASURE_TOL})")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.mode == "offline":
            return cmd_offline(args)
        if args.mode == "pose":
            return cmd_pose(args)
        if args.mode == "jog":
            return cmd_jog(args)
        if args.mode == "joint":
            return cmd_joint(args)
        if args.mode == "measure":
            return cmd_measure(args)
        parser.error(f"未知模式: {args.mode}")
    except KeyboardInterrupt:
        print("\n用户中断。")
        return 130
    except Exception as e:  # noqa: BLE001
        if args.debug:
            traceback.print_exc()
        print(f"[错误] {e}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
