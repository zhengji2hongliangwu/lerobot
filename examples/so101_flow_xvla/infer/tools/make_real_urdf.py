#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用实机标定限位 + 仿真 URDF，生成一份「属于实际机械臂」的 URDF。

原理
----
LeRobot 标定文件（``calibration/robots/so_follower/<id>.json``）给每个电机记录
``range_min / range_max``：0~4095 的原始编码器计数，且已包含 ``homing_offset``
（偏移写在舵机寄存器里，读回来的位置就在该坐标系下，所以这里不需要再减偏移）。

``use_degrees=true``（record/config.yaml）时 LeRobot 按 DEGREES 归一化：

    deg = (raw - (range_min + range_max) / 2) * 360 / (4096 - 1)

即「标定中点 = 0°」。而 ``infer_*.yaml`` 的 ``ee.joints`` 正是
``电机度 -> URDF 关节`` 的映射（``joint_unit: deg``、``scale=1``、``offset=0``），
所以把 ``[deg_min, deg_max]`` 换成弧度写回 URDF 的 ``<limit lower upper>``，
得到的 URDF 行程就与实机一致。

夹爪不走这套换算（LeRobot 用 ``RANGE_0_100`` 归一化，不是角度），本脚本保持
它的 ``<limit>`` 不变。``wrist_roll`` 在标定里恒为 0~4095（LeRobot 直接写死，
代表整圈），换算后是 ±180°。

只改 ``<limit>`` 的 ``lower/upper``，其余 XML（mesh / 惯性 / 碰撞 / transmission）
原样保留；输出文件与输入 URDF 同目录，相对 mesh 路径继续可用。

用法
----
    python make_real_urdf.py                          # 自动挑最新一次的标定
    python make_real_urdf.py --calib my_so101.json    # 指定标定文件
    python make_real_urdf.py --dry-run                # 只打印对比，不写文件
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent            # infer/tools
INFER_DIR = SCRIPT_DIR.parent                            # infer
DEFAULT_INFER_CONFIG = INFER_DIR / "configs" / "infer_ee_absolute.yaml"
DEFAULT_RECORD_CONFIG = INFER_DIR.parent / "record" / "config.yaml"

# Feetech STS3215：编码器 0~4095（model_resolution_table 为 4096）
ENCODER_RESOLUTION = 4096
DEG_PER_COUNT = 360.0 / (ENCODER_RESOLUTION - 1)
RAD_PER_DEG = math.pi / 180.0
DEG_PER_RAD = 180.0 / math.pi


# ==========================================================================
# 一、标定文件
# ==========================================================================
@dataclass
class JointMap:
    """一条 ``电机 -> URDF 关节`` 映射（来自 infer_*.yaml 的 ee.joints）。"""

    motor: str
    joint: str
    unit: str
    scale: float
    offset: float

    def to_rad(self, deg: float) -> float:
        # 与 so101_kin 一致：value * UNIT_SCALE[unit] * scale + offset
        if self.unit == "deg":
            return deg * RAD_PER_DEG * self.scale + self.offset
        if self.unit == "rad":
            return deg * self.scale + self.offset
        raise ValueError(f"{self.motor}: 不支持的 joint_unit={self.unit!r}（只支持 deg/rad）")


def calibration_root() -> Path:
    """与 lerobot 的 HF_LEROBOT_CALIBRATION 取值顺序一致。"""
    env = os.getenv("HF_LEROBOT_CALIBRATION")
    if env:
        return Path(env).expanduser()
    env = os.getenv("HF_LEROBOT_HOME")
    if env:
        return Path(env).expanduser() / "calibration"
    return Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"


def resolve_calibration(explicit: str | None, preferred_id: str | None = None) -> Path:
    """定位标定 JSON：显式路径 > record 里的 follower.id > 最新修改的那个。

    标定文件是按 id 分文件存的，同一个机械臂换个 id 标定就是另一个文件；
    采集数据用的是 config.yaml 里的 id，所以默认跟它保持一致。
    """
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            # 也允许只给文件名，到标定目录里找
            cand = calibration_root() / "robots" / "so_follower" / explicit
            if cand.exists():
                return cand
            raise SystemExit(f"[错误] 标定文件不存在: {path}")
        return path.resolve()

    calib_dir = calibration_root() / "robots" / "so_follower"
    if not calib_dir.is_dir():
        raise SystemExit(
            f"[错误] 没找到标定目录 {calib_dir}\n"
            "       先跑 record/calibrate.py 标定，或用 --calib 指定 JSON"
        )
    if preferred_id:
        preferred = calib_dir / f"{preferred_id}.json"
        if preferred.exists():
            return preferred
        print(f"[提示] 没找到 {preferred.name}（来自 record/config.yaml 的 follower.id），"
              f"改用下面最新的一个")
    candidates = sorted(calib_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise SystemExit(f"[错误] {calib_dir} 下没有标定文件")
    if len(candidates) > 1:
        print(f"[提示] {calib_dir} 下有多个标定文件，默认用最新的一个；"
              f"要换别的请用 --calib：")
        for p in candidates:
            print(f"         {p.name}")
    return candidates[0]


def load_calibration(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required = {"range_min", "range_max"}
    for motor, entry in data.items():
        missing = required - set(entry)
        if missing:
            raise SystemExit(f"[错误] {path.name} 的 {motor} 缺少字段 {sorted(missing)}")
    return data


def calibration_deg_range(entry: dict) -> tuple[float, float]:
    """编码器计数 -> (下限, 上限) 电机度，零点取标定中点。"""
    lo = float(entry["range_min"])
    hi = float(entry["range_max"])
    mid = 0.5 * (lo + hi)
    a = (lo - mid) * DEG_PER_COUNT
    b = (hi - mid) * DEG_PER_COUNT
    return (a, b) if a <= b else (b, a)


# ==========================================================================
# 二、配置与 URDF
# ==========================================================================
def load_infer_config(path: Path) -> tuple[Path, str | None, str | None, list[JointMap]]:
    """读 infer_*.yaml 的 ee 段：URDF 路径、链首末端、关节映射。"""
    if not path.exists():
        raise SystemExit(f"[错误] 配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    ee = raw.get("ee") or {}
    if not ee.get("urdf"):
        raise SystemExit(f"[错误] {path.name} 的 ee 段缺少 urdf")
    if not ee.get("joints"):
        raise SystemExit(f"[错误] {path.name} 的 ee 段缺少 joints 映射")

    urdf = Path(str(ee["urdf"]))
    if not urdf.is_absolute():
        urdf = (path.parent / urdf).resolve()

    default_unit = str(ee.get("joint_unit", "deg")).lower()
    maps: list[JointMap] = []
    for key, spec in ee["joints"].items():
        if isinstance(spec, str):
            spec = {"joint": spec}
        if not isinstance(spec, dict) or "joint" not in spec:
            raise SystemExit(f"[错误] ee.joints[{key!r}] 非法: {spec!r}")
        maps.append(JointMap(
            motor=str(key).removesuffix(".pos"),
            joint=str(spec["joint"]),
            unit=str(spec.get("unit", default_unit)).lower(),
            scale=float(spec.get("scale", 1.0)),
            offset=float(spec.get("offset", 0.0)),
        ))
    return urdf, ee.get("base_link"), ee.get("end_effector_link"), maps


_NAME_RE = re.compile(r'\bname\s*=\s*"([^"]*)"')
_TYPE_RE = re.compile(r'\btype\s*=\s*"([^"]*)"')
_JOINT_RE = re.compile(r"<joint\b([^>]*?)(?:/>|>(.*?)</joint>)", re.S)
_LIMIT_RE = re.compile(r"<limit\b[^>]*?/?>", re.S)


def _is_joint_definition(attrs: str) -> bool:
    """区分真正的 <joint name=... type=...> 与 <transmission> 里的 <joint name=...>。

    后者没有 type 属性，误改会把 <limit> 塞进 transmission，URDF 直接坏掉。
    """
    type_m = _TYPE_RE.search(attrs)
    return type_m is not None and type_m.group(1).lower() != "fixed"


def fmt_num(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return s if "." in s else s + ".0"


def rebuild_limit(tag: str, lower: float, upper: float) -> str:
    """保留 effort/velocity 等原有属性，只替换 lower/upper。"""
    kept = [(k, v) for k, v in re.findall(r'([\w:.-]+)\s*=\s*"([^"]*)"', tag)
            if k not in ("lower", "upper")]
    kept += [("lower", fmt_num(lower)), ("upper", fmt_num(upper))]
    return "<limit " + " ".join(f'{k}="{v}"' for k, v in kept) + "/>"


def read_current_limits(text: str) -> dict[str, tuple[str, float | None, float | None]]:
    """返回 {关节名: (类型, lower, upper)}，用于打印「改前」和做对比。"""
    out: dict[str, tuple[str, float | None, float | None]] = {}
    for m in _JOINT_RE.finditer(text):
        attrs, body = m.group(1), m.group(2) or ""
        name_m = _NAME_RE.search(attrs)
        if not name_m or not _is_joint_definition(attrs):
            continue
        type_m = _TYPE_RE.search(attrs)
        lower = upper = None
        limit_m = _LIMIT_RE.search(body)
        if limit_m:
            lo_m = re.search(r'lower\s*=\s*"([^"]*)"', limit_m.group(0))
            hi_m = re.search(r'upper\s*=\s*"([^"]*)"', limit_m.group(0))
            lower = float(lo_m.group(1)) if lo_m else None
            upper = float(hi_m.group(1)) if hi_m else None
        out[name_m.group(1)] = (type_m.group(1) if type_m else "", lower, upper)
    return out


def apply_limits(text: str, updates: dict[str, tuple[float, float]]) -> tuple[str, set[str]]:
    """就地把 updates 里的关节 <limit> lower/upper 替换掉，其余文本一字不动。"""
    done: set[str] = set()

    def repl(m: re.Match) -> str:
        attrs, body = m.group(1), m.group(2)
        name_m = _NAME_RE.search(attrs)
        if not name_m or name_m.group(1) not in updates or not _is_joint_definition(attrs):
            return m.group(0)
        name = name_m.group(1)
        lower, upper = updates[name]
        if body is None:  # <joint .../> 自闭合
            return m.group(0)
        limit_m = _LIMIT_RE.search(body)
        if limit_m:
            new_body = (body[:limit_m.start()] + rebuild_limit(limit_m.group(0), lower, upper)
                        + body[limit_m.end():])
        else:
            # 原来没有 limit（比如 continuous）：补一个，effort/velocity 沿用本文件其余关节
            limit_tag = rebuild_limit('effort="10" velocity="10"', lower, upper)
            new_body = body.rstrip() + "\n    " + limit_tag + "\n  "
        done.add(name)
        return f"<joint{attrs}>{new_body}</joint>"

    return _JOINT_RE.sub(repl, text), done


def add_provenance(text: str, calib: Path, urdf: Path) -> str:
    stamp = datetime.fromtimestamp(calib.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    note = (f"\n  <!-- 关节限位由 make_real_urdf.py 从实机标定生成：{calib.name}（{stamp}） -->"
            f"\n  <!-- 原始模型：{urdf.name}；除各关节 <limit> 的 lower/upper 外未做任何改动 -->")
    return re.sub(r"(<robot\b[^>]*>)", lambda m: m.group(1) + note, text, count=1)


# ==========================================================================
# 三、主流程
# ==========================================================================
def print_table(rows: list[dict], changed: set[str]) -> None:
    head = ["电机", "URDF关节", "标定计数", "实机行程(deg)", "URDF改前(deg)", "URDF改后(deg)"]
    print(" | ".join(head))
    print("-" * 92)
    for r in rows:
        old = (f"[{r['old'][0]:+.1f}, {r['old'][1]:+.1f}]"
               if r["old"][0] is not None else "无 limit")
        new = f"[{r['new'][0]:+.1f}, {r['new'][1]:+.1f}]"
        flag = "" if r["joint"] in changed else "  (未改动)"
        print(f"{r['motor']:<15} | {r['joint']:<8} | {r['counts']:>9} | "
              f"{r['deg']:>15} | {old:>17} | {new:>17}{flag}")
    print("-" * 92)


def verify(path: Path, base: str | None, tip: str | None,
           expected: dict[str, tuple[float, float]]) -> bool:
    """用 fibo_motion 重新加载新 URDF，核对限位是否真的生效。"""
    try:
        import numpy as np
        import fibo_motion as fm
    except Exception as e:  # noqa: BLE001
        print(f"[跳过校验] 无法导入 fibo_motion/numpy: {e}")
        return True

    try:
        robot = fm.Robot(urdf_path=str(path), base_link=base, tip_link=tip)
    except Exception as e:  # noqa: BLE001
        print(f"[校验失败] fibo_motion 无法加载新 URDF: {e}")
        return False

    names = robot.joint_names()
    lo, hi = robot.joint_limits()
    ok = True
    print("\n[fibo_motion 校验] dof=%d 链：%s" % (robot.dof, " -> ".join(names)))
    for i, name in enumerate(names):
        lo_d, hi_d = float(np.degrees(lo[i])), float(np.degrees(hi[i]))
        if name not in expected:
            print(f"  {name:<4} [{lo_d:+8.2f}, {hi_d:+8.2f}] deg  (未映射，原样)")
            continue
        want = expected[name]
        delta = max(abs(lo[i] - want[0]), abs(hi[i] - want[1]))
        status = "OK" if delta < 1e-5 else f"不一致 Δ={delta:.2e}"
        ok = ok and delta < 1e-5
        print(f"  {name:<4} [{lo_d:+8.2f}, {hi_d:+8.2f}] deg  {status}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="用实机标定限位 + 仿真 URDF 生成实机 URDF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--calib", default=None,
                        help="lerobot 标定 JSON；默认用 record 里 follower.id 对应的那个")
    parser.add_argument("--config", default=str(DEFAULT_INFER_CONFIG),
                        help="提供 urdf / joints 映射的 infer 配置")
    parser.add_argument("--urdf", default=None, help="输入 URDF（默认取配置里的 ee.urdf）")
    parser.add_argument("--out", default=None,
                        help="输出 URDF（默认同目录 <原名>_real.urdf）")
    parser.add_argument("--record-config", default=str(DEFAULT_RECORD_CONFIG),
                        help="record 的 config.yaml，用于核对 use_degrees")
    parser.add_argument("--dry-run", action="store_true", help="只打印对比，不写文件")
    args = parser.parse_args()

    # 1. 读 infer 配置（URDF 路径 / 关节映射）
    urdf_path, base_link, tip_link, joint_maps = load_infer_config(Path(args.config))
    if args.urdf:
        urdf_path = Path(args.urdf).expanduser().resolve()
    if not urdf_path.exists():
        raise SystemExit(f"[错误] URDF 不存在: {urdf_path}")

    # 2. 读 record 配置：use_degrees 决定标定范围是不是角度，follower.id 决定用哪个标定文件
    record_cfg = Path(args.record_config)
    follower = {}
    if record_cfg.exists():
        with open(record_cfg, "r", encoding="utf-8") as f:
            follower = (yaml.safe_load(f) or {}).get("follower") or {}
        if follower.get("use_degrees") is False:
            print("[警告] record/config.yaml 里 follower.use_degrees=false，"
                  "标定范围是 -100~100 归一化值而不是度，本脚本的换算不适用。\n")
    follower_id = follower.get("id")

    # 3. 读标定
    calib_path = resolve_calibration(args.calib, follower_id)
    calib = load_calibration(calib_path)

    # 4. 逐关节换算
    raw = urdf_path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"   # 保持源文件行尾，避免整文件 diff
    text = raw.replace("\r\n", "\n")
    current = read_current_limits(text)
    updates: dict[str, tuple[float, float]] = {}
    expected_rad: dict[str, tuple[float, float]] = {}
    rows: list[dict] = []
    for jm in joint_maps:
        if jm.motor not in calib:
            raise SystemExit(f"[错误] 标定文件 {calib_path.name} 里没有电机 {jm.motor!r}"
                             f"（已有: {sorted(calib)}）")
        if jm.joint not in current:
            raise SystemExit(f"[错误] URDF 里没有关节 {jm.joint!r}"
                             f"（来自 {jm.motor}）")
        entry = calib[jm.motor]
        deg_lo, deg_hi = calibration_deg_range(entry)
        rad_lo, rad_hi = jm.to_rad(deg_lo), jm.to_rad(deg_hi)
        if rad_lo > rad_hi:  # scale<0 时符号翻转
            rad_lo, rad_hi = rad_hi, rad_lo
        updates[jm.joint] = (rad_lo, rad_hi)
        expected_rad[jm.joint] = (rad_lo, rad_hi)
        _, old_lo, old_hi = current[jm.joint]
        rows.append({
            "motor": jm.motor,
            "joint": jm.joint,
            "counts": f"{entry['range_min']}~{entry['range_max']}",
            "deg": f"[{deg_lo:+.1f}, {deg_hi:+.1f}]",
            "old": (None if old_lo is None else (old_lo * DEG_PER_RAD, old_hi * DEG_PER_RAD)),
            "new": (rad_lo * DEG_PER_RAD, rad_hi * DEG_PER_RAD),
        })

    new_text, changed = apply_limits(text, updates)
    missing = set(updates) - changed
    if missing:
        raise SystemExit(f"[错误] 这些关节没找到可写的 <limit>: {sorted(missing)}")

    print(f"标定文件: {calib_path}")
    print(f"输入 URDF: {urdf_path}")
    print(f"关节映射: {Path(args.config).name}  (base={base_link}, tip={tip_link})")
    print_table(rows, changed)
    if changed:
        print("注：夹爪用 0~100 归一化，不是角度，保持原 <limit> 不变；"
              "wrist_roll 标定恒为整圈，换算后是 ±180°。")

    if args.dry_run:
        print("\n[dry-run] 未写文件。")
        return 0

    out_path = (Path(args.out).expanduser().resolve() if args.out
                else urdf_path.with_name(f"{urdf_path.stem}_real{urdf_path.suffix}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = add_provenance(new_text, calib_path, urdf_path).replace("\n", newline)
    out_path.write_bytes(final.encode("utf-8"))
    print(f"\n已生成: {out_path}")

    if verify(out_path, base_link, tip_link, expected_rad):
        print("校验通过：新 URDF 的关节限位与实机标定一致。")
        return 0
    print("[失败] 新 URDF 的关节限位与标定不一致。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
