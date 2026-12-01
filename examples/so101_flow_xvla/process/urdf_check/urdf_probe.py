"""
SO-101 实机 URDF 探针
==========================================================================

目的
----
在**不自动做大范围运动**的前提下，量清楚三件事：

    1. 每个关节在实机上的真实角度范围 (和 URDF limit / 电机校准范围对比)；
    2. 每个关节的符号和零位是否与 YAML 映射一致；
    3. 当前姿态下，URDF 的末端位姿和相邻关节点距离，便于和实物对比。

模式
----
watch   只读：实时打印关节角 + FK 末端位姿。
pose    只读：捕获当前位姿，打印 FK / 连杆距离，保存 JSON 给 urdf_viewer.py。
range   只读（全部关节力矩关闭）：手动把每个关节推到物理最小/最大，后台连续
        采样记录真实量程，和 URDF limit、电机校准范围对比，给出 scale/offset 建议。
jog     控制：单关节小步 +/-，每次发送前检查实机量程和 URDF limit，
        超出就拒绝。用于验证方向和末端变化是否与 URDF 一致。

为什么不做“自动全臂动作测试”
----------------------------
自动动作一旦方向/零位错了，很容易撞限位。这里先用 range 量真实量程，
再用 jog 每次只动 1~3°，且发送前做双重限位检查。

依赖
----
    numpy / PyYAML / lerobot

用法
----
    # 只读实时看关节角和 FK
    python urdf_probe.py watch -c config/so101_check.yaml --port COM10 --id my_so101

    # 捕获一个位姿，保存给 viewer
    python urdf_probe.py pose -c config/so101_check.yaml --port COM10 --id my_so101 --save pose.json

    # 手动量每个关节的真实最小/最大
    python urdf_probe.py range -c config/so101_check.yaml --port COM10 --id my_so101 --save range.json

    # 单关节小步控制
    python urdf_probe.py jog -c config/so101_check.yaml --port COM10 --id my_so101 \
        --joint shoulder_pan.pos --step 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from urdf_kin import UrdfModel, matrix_to_rpy

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "so101_check.yaml"

UNIT_SCALE = {"rad": 1.0, "deg": math.pi / 180.0, "m": 1.0, "mm": 0.001}


# ==========================================================================
# 一、配置
# ==========================================================================
@dataclass
class Mapping:
    dataset_key: str
    urdf_joint: str
    unit: str
    scale: float
    offset: float

    @property
    def unit_scale(self) -> float:
        return UNIT_SCALE[self.unit]

    def to_urdf(self, value: float) -> float:
        return float(value) * self.unit_scale * self.scale + self.offset

    def to_robot(self, q: float) -> float:
        denom = self.unit_scale * self.scale
        if abs(denom) < 1e-12:
            raise ValueError(f"{self.dataset_key} 的 unit*scale 为 0，无法反算")
        return (float(q) - self.offset) / denom


@dataclass
class CheckConfig:
    config_path: Path
    urdf: Path
    base_link: str | None
    ee_link: str
    mappings: list[Mapping]
    chain_name: str


def _pick_chain(raw: dict, selector: str | None) -> dict:
    chains = raw.get("chains") or []
    if not chains:
        raise ValueError("配置缺少 chains")
    if selector is None:
        return chains[0]
    if selector.isdigit():
        idx = int(selector)
        if not 0 <= idx < len(chains):
            raise ValueError(f"chain 下标越界: {selector}")
        return chains[idx]
    for chain in chains:
        if chain.get("name") == selector:
            return chain
    names = [c.get("name") for c in chains]
    raise ValueError(f"找不到 chain {selector!r}; 可选: {names}")


def load_config(path: Path, selector: str | None = None) -> CheckConfig:
    if not path.exists():
        raise FileNotFoundError(f"配置不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_dir = path.resolve().parent

    chain = _pick_chain(raw, selector)
    urdf_text = chain.get("urdf") or raw.get("urdf")
    if not urdf_text:
        raise ValueError("配置缺少 urdf")
    urdf = Path(str(urdf_text))
    if not urdf.is_absolute():
        urdf = (base_dir / urdf).resolve()

    default_unit = str(raw.get("joint_unit", "rad")).lower()
    joints_raw = chain.get("joints") or {}
    if not joints_raw:
        raise ValueError("chain 缺少 joints 映射")

    mappings: list[Mapping] = []
    for key, spec in joints_raw.items():
        if isinstance(spec, str):
            spec = {"joint": spec}
        if not isinstance(spec, dict) or "joint" not in spec:
            raise ValueError(f"关节映射 {key!r} 非法: {spec!r}")
        unit = str(spec.get("unit", default_unit)).lower()
        if unit not in UNIT_SCALE:
            raise ValueError(f"关节 {key!r} 的 unit 非法: {unit!r}")
        mappings.append(Mapping(
            dataset_key=str(key),
            urdf_joint=str(spec["joint"]),
            unit=unit,
            scale=float(spec.get("scale", 1.0)),
            offset=float(spec.get("offset", 0.0)),
        ))

    return CheckConfig(
        config_path=path.resolve(),
        urdf=urdf,
        base_link=chain.get("base_link", raw.get("base_link")),
        ee_link=str(chain["end_effector_link"]),
        mappings=mappings,
        chain_name=str(chain.get("name", "chain")),
    )


def build_model(cfg: CheckConfig) -> UrdfModel:
    """构造 URDF 模型并校验末端 link / 关节映射，尽早给出清晰错误。"""
    model = UrdfModel(cfg.urdf)
    chain = model.chain_joints(cfg.ee_link, cfg.base_link)
    if not chain:
        raise ValueError(f"chain 为空: base={cfg.base_link}, ee={cfg.ee_link}")
    for m in cfg.mappings:
        if m.urdf_joint not in model.joints:
            raise ValueError(f"URDF 没有关节 {m.urdf_joint!r} (来自 {m.dataset_key})")
        if m.urdf_joint not in {j.name for j in chain}:
            raise ValueError(f"关节 {m.urdf_joint!r} 不在 {cfg.ee_link} 的链上")
    return model


# ==========================================================================
# 二、机器人
# ==========================================================================
def add_robot_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", required=True, help="串口，例如 COM10 或 /dev/ttyACM0")
    p.add_argument("--id", required=True, help="校准 id（与 lerobot-calibrate 一致）")
    p.add_argument("--max-relative-target", type=float, default=5.0,
                   help="单周期最大关节变化 (度)，默认 5")


def connect_robot(args, retries: int = 3):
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
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        robot = SO101Follower(cfg)
        try:
            robot.connect()
            print(f"已连接: port={args.port}, id={args.id}")
            return robot
        except Exception as e:  # noqa: BLE001
            last = e
            # connect() 失败时可能停在「部分电机已使能力矩」的中间状态，
            # 先关端口释放，才能重新 openPort。
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception:  # noqa: BLE001
                pass
            if attempt < retries:
                print(f"[重试 {attempt}/{retries}] 连接失败: {e}")
                print("  3 s 后重试；请检查舵机排线是否插紧、12V 供电是否正常。")
                time.sleep(3.0)
    raise RuntimeError(
        f"连接失败（已重试 {retries} 次）: {last}\n"
        "  若报 'There is no status packet'，是对应 ID 的舵机没有回包：\n"
        "  1. 该关节前后的排线（3P 线）插紧、没有松动/虚接；\n"
        "  2. 12V 电源接在控制板上、电压不低于 11V；\n"
        "  3. 总线里没有重复 ID（同一 ID 会互相打架，谁都回不了包）。"
    )


def read_joints_deg(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {k: float(v) for k, v in obs.items()
            if isinstance(k, str) and k.endswith(".pos")}


def motor_names(robot) -> set[str]:
    return set(robot.bus.motors.keys())


def motor_range_deg(robot, motor: str) -> tuple[float, float] | None:
    """电机校准范围换算到度（命令会被 Feetech 归一化裁剪到这个范围）。"""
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


def q_from_robot(joints_deg: dict[str, float], cfg: CheckConfig) -> dict[str, float]:
    q: dict[str, float] = {}
    for m in cfg.mappings:
        if m.dataset_key not in joints_deg:
            raise KeyError(
                f"实机读数没有 {m.dataset_key!r}; 可用: {sorted(joints_deg)}")
        q[m.urdf_joint] = m.to_urdf(joints_deg[m.dataset_key])
    return q


# ==========================================================================
# 三、格式化
# ==========================================================================
def pose_summary(T: np.ndarray) -> dict:
    p = T[:3, 3]
    rpy = matrix_to_rpy(T[:3, :3])
    R = T[:3, :3]
    rot6d = np.concatenate([R[:, 0], R[:, 1]])
    return {
        "position_m": p.tolist(),
        "rpy_rad": rpy.tolist(),
        "rpy_deg": np.degrees(rpy).tolist(),
        "rot6d": rot6d.tolist(),
    }


def print_pose(T: np.ndarray) -> None:
    s = pose_summary(T)
    p, rpy, rot6d = s["position_m"], s["rpy_deg"], s["rot6d"]
    print(f"  ee 位置 (m): x={p[0]:+.4f} y={p[1]:+.4f} z={p[2]:+.4f}")
    print(f"  ee rpy (deg): roll={rpy[0]:+.2f} pitch={rpy[1]:+.2f} yaw={rpy[2]:+.2f}")
    print(f"  ee rot6d: {np.round(rot6d, 4).tolist()}")


def pose_json(cfg: CheckConfig, joints_deg: dict[str, float],
              q: dict[str, float], T: np.ndarray) -> dict:
    return {
        "config": str(cfg.config_path),
        "urdf": str(cfg.urdf),
        "chain": cfg.chain_name,
        "base_link": cfg.base_link,
        "ee_link": cfg.ee_link,
        "joints_deg": joints_deg,
        "joints_rad": q,
        "mapping": {m.dataset_key: m.urdf_joint for m in cfg.mappings},
        "fk": pose_summary(T),
    }


def save_json(path: str | None, data: dict) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=lambda o: o.tolist())
    print(f"已保存: {p}")


# ==========================================================================
# 四、模式
# ==========================================================================
def cmd_watch(args) -> int:
    cfg = load_config(Path(args.config), args.chain)
    model = build_model(cfg)
    robot = connect_robot(args)
    last = None
    try:
        print("实时读数中，Ctrl+C 停止。")
        while True:
            joints = read_joints_deg(robot)
            q = q_from_robot(joints, cfg)
            transforms = model.fk(q)
            T = transforms.get(cfg.ee_link)
            if T is None:
                raise ValueError(f"URDF 中找不到末端 link: {cfg.ee_link}")

            print("-" * 68)
            print("关节 (deg): " + "  ".join(
                f"{k.removesuffix('.pos')}={v:+.1f}" for k, v in joints.items()))
            print("关节 (rad): " + "  ".join(
                f"{m.urdf_joint}={q[m.urdf_joint]:+.3f}" for m in cfg.mappings))
            print_pose(T)
            last = pose_json(cfg, joints, q, T)

            if not args.once:
                time.sleep(1.0 / max(args.fps, 0.2))
            else:
                break
    except KeyboardInterrupt:
        print("\n停止。")
    finally:
        robot.disconnect()

    if args.save and last:
        save_json(args.save, last)
    return 0


def cmd_pose(args) -> int:
    cfg = load_config(Path(args.config), args.chain)
    model = build_model(cfg)
    robot = connect_robot(args)
    try:
        joints = read_joints_deg(robot)
        q = q_from_robot(joints, cfg)
        transforms = model.fk(q)
        T = transforms.get(cfg.ee_link)
        if T is None:
            raise ValueError(f"URDF 中找不到末端 link: {cfg.ee_link}")

        print("=" * 68)
        print("当前位姿")
        print("关节 (deg): " + "  ".join(
            f"{k.removesuffix('.pos')}={v:+.1f}" for k, v in joints.items()))
        print("关节 (rad): " + "  ".join(
            f"{m.urdf_joint}={q[m.urdf_joint]:+.3f}" for m in cfg.mappings))
        print_pose(T)

        chain = model.chain_joints(cfg.ee_link, cfg.base_link)
        lengths = model.link_lengths(q, chain, cfg.base_link)
        print("  链上相邻关节点距离 (用尺子量实物对应关节轴/点):")
        for item in lengths:
            print(f"    {item['from']:<20} -> {item['to']:<20} "
                  f"{item['length_m']:.4f} m ({item['length_m'] * 1000:.1f} mm)")

        data = pose_json(cfg, joints, q, T)
        data["link_lengths_m"] = lengths
        if args.save:
            save_json(args.save, data)
        else:
            print("-" * 68)
            print(json.dumps(data, ensure_ascii=False, indent=2,
                             default=lambda o: o.tolist()))
    finally:
        robot.disconnect()
    return 0


def _sample_ranges(robot, stats: dict[str, list[float]],
                   stop: threading.Event, period: float = 0.01) -> None:
    """后台连续采样：记录每个关节见过的最小/最大角度 (deg)。

    只有放开所有关节的力矩、边推边采，才能拿到真实极限：单点读数会被重力
    回弹和“其他关节挡住”影响。
    """
    tty = sys.stdout.isatty()
    last_print = 0.0
    while not stop.is_set():
        try:
            joints = read_joints_deg(robot)
        except Exception:  # noqa: BLE001  单次读失败不致命，继续采
            time.sleep(0.05)
            continue
        for key, st in stats.items():
            v = joints.get(key)
            if v is None:
                continue
            if v < st[0]:
                st[0] = v
            if v > st[1]:
                st[1] = v
        now = time.perf_counter()
        if tty and now - last_print > 0.3:
            last_print = now
            cells = []
            for key, (lo, hi) in stats.items():
                name = key.removesuffix(".pos")
                cells.append(f"{name} --" if lo > hi else f"{name} {lo:+.0f}~{hi:+.0f}")
            sys.stdout.write("\r  " + "  ".join(cells) + "\x1b[K")
            sys.stdout.flush()
        time.sleep(period)
    if tty:
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()


def cmd_range(args) -> int:
    cfg = load_config(Path(args.config), args.chain)
    model = build_model(cfg)
    robot = connect_robot(args)
    rows: list[dict] = []

    # 先筛出可测的关节，之后一次性放开它们的力矩：只放开一个关节时，其余
    # 关节仍被力矩锁死，目标关节会被机构挡住，推不到物理极限。
    targets: list[tuple] = []
    for m in cfg.mappings:
        motor = m.dataset_key.removesuffix(".pos")
        if motor not in motor_names(robot):
            print(f"[跳过] {m.dataset_key} 不是电机名")
            continue
        joint = model.joints.get(m.urdf_joint)
        if joint is None:
            print(f"[跳过] URDF 没有关节 {m.urdf_joint}")
            continue
        targets.append((m, motor, joint))

    try:
        if targets:
            # 放手要放全部电机：夹爪等没写进 joints 的电机如果还带着力矩，
            # 一样会让机械臂/夹爪推不动。
            free_motors = sorted(motor_names(robot))
            print("=" * 68)
            print("真实关节量程测量")
            print("  所有电机力矩都会关闭，机械臂会自由下落，请先托住！")
            print("  然后依次把每个关节慢慢推到物理最小/最大位置（可以随时调整")
            print("  其他关节让路），不要硬顶机械限位。屏幕上的 min~max 会实时刷新。")
            print("=" * 68)
            print("  已卸力电机: " + ", ".join(free_motors))
            print("  可测关节: " + ", ".join(m.dataset_key for m, _, _ in targets))

            keys = [m.dataset_key for m, _, _ in targets]
            stats = {k: [math.inf, -math.inf] for k in keys}
            for motor in free_motors:
                stats.setdefault(f"{motor}.pos", [math.inf, -math.inf])
            stop = threading.Event()
            sampler = threading.Thread(
                target=_sample_ranges, args=(robot, stats, stop), daemon=True)
            with robot.bus.torque_disabled(free_motors):
                sampler.start()
                try:
                    input("\n开始推关节，全部推完后按 Enter ...")
                finally:
                    stop.set()
                    sampler.join(timeout=2.0)
                # 让目标位置等于当前实际位置，重新使能时不会弹回旧目标
                prev_rel = robot.config.max_relative_target
                robot.config.max_relative_target = None
                try:
                    robot.send_action(read_joints_deg(robot))
                finally:
                    robot.config.max_relative_target = prev_rel

            short: list[str] = []
            for m, motor, joint in targets:
                amin, amax = stats[m.dataset_key]
                if not math.isfinite(amin) or not math.isfinite(amax):
                    print(f"[跳过] 没有读到 {m.dataset_key}")
                    continue
                if amax - amin < 1.0:
                    short.append(m.dataset_key)
                    continue
                rows.append({
                    "joint": joint.name,
                    "dataset_key": m.dataset_key,
                    "unit": m.unit,
                    "scale": m.scale,
                    "offset": m.offset,
                    "actual_deg": [float(amin), float(amax)],
                    "calib_deg": list(motor_range_deg(robot, motor) or []),
                    "urdf_limit_rad": [joint.lower, joint.upper],
                    "urdf_limit_deg": [
                        None if joint.lower is None else m.to_robot(joint.lower),
                        None if joint.upper is None else m.to_robot(joint.upper),
                    ],
                })
            if short:
                print(f"[未移动] 行程 < 1°: {', '.join(short)}，请重跑并把这些关节推到底")

            mapped = {m.dataset_key for m, _, _ in targets}
            for key, (lo, hi) in stats.items():
                if key in mapped or not math.isfinite(lo) or hi - lo < 1.0:
                    continue
                print(f"[未映射] {key}: 实测 [{lo:+.1f}, {hi:+.1f}] "
                      f"(配置里没映射到 URDF 关节，仅记录)")
    finally:
        robot.disconnect()

    if not rows:
        print("没有采集到数据。")
        return 1

    print("=" * 68)
    print("结果 (实际/校准范围为电机报告单位；URDF范围已按 YAML 换算到同一单位):")
    print(f"{'joint':<18} {'URDF范围':>22} {'校准范围':>22} {'实际范围':>22}  建议")
    for r in rows:
        urdf_range = r["urdf_limit_deg"]
        if None in urdf_range:
            urdf_text = "无 limit"
        else:
            lo, hi = sorted(urdf_range)
            urdf_text = f"[{lo:+.1f}, {hi:+.1f}]"
        calib = r["calib_deg"]
        calib_text = f"[{calib[0]:+.1f}, {calib[1]:+.1f}]" if calib else "-"
        amin, amax = sorted(r["actual_deg"])
        actual_text = f"[{amin:+.1f}, {amax:+.1f}]"

        suggestion = []
        if calib and (amin < calib[0] - 5 or amax > calib[1] + 5):
            suggestion.append("实际值超出校准范围: 命令会被裁剪，先重做校准/扩范围")
        if None not in urdf_range:
            ulo, uhi = sorted(urdf_range)
            if abs(amin + uhi) < 5 and abs(amax + ulo) < 5:
                suggestion.append(f"方向相反 -> scale={-r['scale']:g}")
            else:
                shift = 0.5 * ((amin - ulo) + (amax - uhi))
                if abs(shift) > 3:
                    new_offset = r["offset"] + shift * UNIT_SCALE[r["unit"]] * r["scale"]
                    suggestion.append(f"零位偏移 {shift:+.1f} deg -> offset={new_offset:+.4f}")
                width_actual = amax - amin
                width_urdf = uhi - ulo
                if width_urdf > 1e-6:
                    ratio = width_actual / width_urdf
                    if 50 < ratio < 65:
                        suggestion.append("单位可能错 (约 57.3x): 试 unit: deg")
                    elif 0.015 < ratio < 0.02:
                        suggestion.append("单位可能错 (约 1/57.3): 试 unit: rad")
                if abs(width_actual - width_urdf) > 5:
                    suggestion.append("URDF 行程与实机不一致: 以实机范围为准")
        r["suggestion"] = "; ".join(suggestion) if suggestion else "OK"
        print(f"{r['joint']:<18} {urdf_text:>22} {calib_text:>22} {actual_text:>22}  {r['suggestion']}")

    data = {
        "config": str(cfg.config_path),
        "urdf": str(cfg.urdf),
        "chain": cfg.chain_name,
        "joints": rows,
    }
    if args.save:
        save_json(args.save, data)
    else:
        print("-" * 68)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def cmd_jog(args) -> int:
    cfg = load_config(Path(args.config), args.chain)
    model = build_model(cfg)
    robot = connect_robot(args)
    try:
        mapping = None
        for m in cfg.mappings:
            if args.joint in (m.dataset_key, m.urdf_joint):
                mapping = m
                break
        if mapping is None:
            print("可用关节:")
            for m in cfg.mappings:
                print(f"  {m.dataset_key}  ->  {m.urdf_joint}")
            raise SystemExit(f"找不到 --joint {args.joint!r}")

        motor = mapping.dataset_key.removesuffix(".pos")
        if motor not in motor_names(robot):
            raise SystemExit(f"实机没有电机 {mapping.dataset_key!r}")

        joint = model.joints.get(mapping.urdf_joint)
        if joint is None:
            raise SystemExit(f"URDF 没有关节 {mapping.urdf_joint}")

        # 安全范围: 电机校准范围 ∩ URDF 换算范围
        calib = motor_range_deg(robot, motor)
        urdf_rng = None
        if joint.lower is not None and joint.upper is not None:
            a, b = mapping.to_robot(joint.lower), mapping.to_robot(joint.upper)
            urdf_rng = (min(a, b), max(a, b))
        if calib and urdf_rng:
            safe_lo, safe_hi = max(calib[0], urdf_rng[0]), min(calib[1], urdf_rng[1])
        else:
            safe_lo, safe_hi = (calib or urdf_rng or (-180.0, 180.0))
        if safe_lo >= safe_hi:
            raise SystemExit(
                f"校准范围与 URDF 范围没有交集: calib={calib}, urdf={urdf_rng}; "
                "先用 range 模式核对，或检查 YAML 的 scale/offset")
        margin = 2.0

        print("=" * 68)
        print(f"单关节 jog: {mapping.dataset_key} -> {mapping.urdf_joint}")
        print(f"安全范围: [{safe_lo + margin:+.1f}, {safe_hi - margin:+.1f}] deg, "
              f"步长 {args.step:g} deg")
        print("命令: + 增加 / - 减少 / q 退出")
        print("=" * 68)

        while True:
            joints = read_joints_deg(robot)
            current = joints[mapping.dataset_key]
            q = q_from_robot(joints, cfg)
            T = model.fk(q)[cfg.ee_link]
            print("-" * 68)
            print(f"{mapping.dataset_key} = {current:+.2f} deg")
            print_pose(T)

            cmd = input("+ / - / q > ").strip().lower()
            if cmd in ("q", "quit", "exit"):
                break
            if cmd not in ("+", "-"):
                continue
            target = current + (args.step if cmd == "+" else -args.step)
            if not (safe_lo + margin <= target <= safe_hi - margin):
                print(f"拒绝: 目标 {target:+.2f} deg 超出安全范围 "
                      f"[{safe_lo + margin:+.1f}, {safe_hi - margin:+.1f}]")
                continue

            send = dict(joints)
            send[mapping.dataset_key] = target
            robot.send_action(send)
            time.sleep(args.settle)
            actual = read_joints_deg(robot)[mapping.dataset_key]
            print(f"命令 {target:+.2f}°, 实际 {actual:+.2f}°")
    finally:
        robot.disconnect()
    return 0


# ==========================================================================
# 五、CLI
# ==========================================================================
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=str(DEFAULT_CONFIG),
                        help=f"YAML 配置 (默认 {DEFAULT_CONFIG})")
    common.add_argument("--chain", default=None,
                        help="chain 名称或下标 (默认第一个)")
    common.add_argument("--debug", action="store_true")

    parser = argparse.ArgumentParser(description="SO-101 实机 URDF 探针")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_watch = sub.add_parser("watch", parents=[common], help="只读实时打印关节角/FK")
    add_robot_args(p_watch)
    p_watch.add_argument("--fps", type=float, default=5.0)
    p_watch.add_argument("--once", action="store_true", help="只读一次")
    p_watch.add_argument("--save", default=None, help="退出时保存最后一帧位姿 JSON")

    p_pose = sub.add_parser("pose", parents=[common], help="捕获位姿并保存给 viewer")
    add_robot_args(p_pose)
    p_pose.add_argument("--save", default=None, help="保存 pose JSON 路径")

    p_range = sub.add_parser("range", parents=[common], help="手动测量真实关节量程")
    add_robot_args(p_range)
    p_range.add_argument("--save", default=None, help="保存 range JSON 路径")

    p_jog = sub.add_parser("jog", parents=[common], help="单关节小步控制")
    add_robot_args(p_jog)
    p_jog.add_argument("--joint", required=True,
                       help="数据集列名或 URDF 关节名，例如 shoulder_pan.pos / shoulder_pan")
    p_jog.add_argument("--step", type=float, default=2.0, help="步长 (度)，默认 2")
    p_jog.add_argument("--settle", type=float, default=0.8, help="每步等待秒数")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.mode == "watch":
            return cmd_watch(args)
        if args.mode == "pose":
            return cmd_pose(args)
        if args.mode == "range":
            return cmd_range(args)
        if args.mode == "jog":
            return cmd_jog(args)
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
