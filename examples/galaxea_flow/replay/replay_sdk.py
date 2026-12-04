#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Galaxea R1 Pro 数据集动作回放（机器人本体回退脚本）

标准回放请优先使用 LeRobot 自带的 ``lerobot-replay``（需要 Python 3.12 +
LeRobot 0.7）。本脚本仅用于机器人本体 Python 3.10 环境（ROS 2 Humble 的
rclpy），此时无法运行 LeRobot 0.7；它直接读 parquet 并调用 Galaxea SDK，
额外提供预移动与跟踪误差统计。

用法：
    python replay_sdk.py --dry-run                 # 只检查数据与键，不连接机器人
    python replay_sdk.py --yes                     # 回放配置中的 episodes
    python replay_sdk.py --episodes 0 --max-frames 50 --yes
    python replay_sdk.py --root /path/to/dataset --episodes 0

停止：
    Ctrl-C
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml


# ============================================================
# 配置与模块加载
# ============================================================
def load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_sdk():
    """优先使用仓库内的自包含实现；机器人本体环境回退到 robot_sdk_lerobot。"""
    try:
        from lerobot.robots.galaxea_r1pro.sdk_config import GalaxeaR1ProSDKConfig
        from lerobot.robots.galaxea_r1pro.sdk_robot import GalaxeaR1ProSDK

        return GalaxeaR1ProSDK, GalaxeaR1ProSDKConfig, "lerobot.robots.galaxea_r1pro"
    except Exception as lerobot_exc:  # noqa: BLE001 - 缺少 torch/rclpy 时回退
        try:
            from robot_sdk_lerobot import GalaxeaR1ProSDK, GalaxeaR1ProSDKConfig
        except Exception as sdk_exc:  # noqa: BLE001
            raise RuntimeError(
                "无法导入 Galaxea SDK：请安装 lerobot 或 robot_sdk_lerobot。\n"
                f"lerobot 错误: {lerobot_exc}\nrobot_sdk_lerobot 错误: {sdk_exc}"
            ) from sdk_exc
        return GalaxeaR1ProSDK, GalaxeaR1ProSDKConfig, "robot_sdk_lerobot"


# ============================================================
# 数据集读取（只读 action，不依赖 lerobot.datasets）
# ============================================================
def load_episode(root: Path, episode: int) -> tuple[list[str], float, np.ndarray]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"不是 LeRobot 数据集根目录（缺少 meta/info.json）: {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    names = list(info["features"]["action"]["names"])
    fps = float(info.get("fps", 15))

    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"数据集中没有 parquet: {root / 'data'}")

    frames: list[int] = []
    actions: list[np.ndarray] = []
    for path in files:
        table = pq.read_table(path, columns=["action", "episode_index", "frame_index"])
        data = table.to_pydict()
        for action, ep, frame in zip(data["action"], data["episode_index"], data["frame_index"]):
            if int(ep) == episode:
                frames.append(int(frame))
                actions.append(np.asarray(action, dtype=np.float64))

    if not actions:
        raise ValueError(f"数据集 {root} 中没有 episode {episode}")

    order = np.argsort(frames)
    ordered = np.stack([actions[i] for i in order])
    return names, fps, ordered


# ============================================================
# 机器人状态与回放
# ============================================================
def float_state(robot) -> dict[str, float]:
    return {key: value for key, value in robot.get_observation().items() if isinstance(value, float)}


def make_action(names: list[str], values: np.ndarray, action_map: dict[str, str]) -> dict[str, float]:
    return {action_map.get(name, name): float(value) for name, value in zip(names, values)}


def sleep_until(start: float, period: float) -> None:
    remaining = period - (time.perf_counter() - start)
    if remaining > 0:
        time.sleep(remaining)


def preposition(robot, target: dict[str, float], cfg: dict) -> float:
    """按小步增量缓慢移动到首帧姿态，夹爪单独限步。"""
    hz = float(cfg.get("preposition_hz", 10))
    step = float(cfg.get("preposition_step", 0.03))
    gripper_step = float(cfg.get("preposition_gripper_step", 5.0))
    timeout = float(cfg.get("preposition_timeout_s", 15))
    tol = float(cfg.get("preposition_tol", 0.08))
    gripper_tol = float(cfg.get("preposition_gripper_tol", 3.0))
    period = 1.0 / hz if hz > 0 else 0.1

    print(f"[预移动] 目标首帧姿态，{hz:.0f} Hz，步长 {step} ...")
    start = time.perf_counter()
    state = float_state(robot)
    error = float("inf")
    gripper_error = float("inf")
    while time.perf_counter() - start < timeout:
        tick = time.perf_counter()
        command = {}
        for key, goal in target.items():
            current = state.get(key, goal)
            limit = gripper_step if "gripper" in key else step
            command[key] = current + min(max(goal - current, -limit), limit)
        robot.send_action(command)
        state = float_state(robot)

        arm_errors = [abs(target[k] - state[k]) for k in target if "gripper" not in k]
        gripper_errors = [abs(target[k] - state[k]) for k in target if "gripper" in k]
        error = max(arm_errors, default=0.0)
        gripper_error = max(gripper_errors, default=0.0)
        if error <= tol and gripper_error <= gripper_tol:
            break
        sleep_until(tick, period)
    elapsed = time.perf_counter() - start
    print(f"[预移动] 用时 {elapsed:.1f}s，关节误差 {error:.4f}，夹爪误差 {gripper_error:.3f}")
    return error


def replay_frames(robot, names, actions, action_map, fps, start_index, max_frames) -> dict[str, float]:
    period = 1.0 / fps
    end = len(actions) if max_frames <= 0 else min(len(actions), start_index + max_frames)
    errors: dict[str, list[float]] = {name: [] for name in names}
    started = time.perf_counter()

    for index in range(start_index, end):
        tick = time.perf_counter()
        action = make_action(names, actions[index], action_map)
        robot.send_action(action)
        state = float_state(robot)
        for name in names:
            key = action_map.get(name, name)
            if key in state:
                errors[name].append(abs(action[key] - state[key]))
        if (index - start_index + 1) % 50 == 0 or index == end - 1:
            print(f"  [{index + 1}/{end}] 已回放")
        sleep_until(tick, period)

    elapsed = time.perf_counter() - started
    print(f"[完成] 回放 {end - start_index} 帧，用时 {elapsed:.1f}s（{fps:g} fps）")

    summary = {}
    for name, values in errors.items():
        if values:
            summary[name] = float(np.max(values))
    return summary


# ============================================================
# 主函数
# ============================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Galaxea R1 Pro 数据集动作回放")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("replay_config.yaml"))
    parser.add_argument("--root", type=Path, default=None, help="覆盖数据集根目录")
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--episodes", type=int, nargs="+", default=None)
    parser.add_argument("--fps", type=float, default=None, help="覆盖回放帧率")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="最多回放帧数，0=全部")
    parser.add_argument("--dry-run", action="store_true", help="只检查数据集与键，不连接机器人")
    parser.add_argument("--yes", action="store_true", help="跳过运动前确认")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    dataset_cfg = cfg.get("dataset") or {}
    robot_cfg = cfg.get("robot") or {}
    replay_cfg = cfg.get("replay") or {}

    root = args.root or Path(dataset_cfg["root"]).expanduser()
    repo_id = args.repo_id or dataset_cfg.get("repo_id", "")
    episodes = args.episodes if args.episodes is not None else list(dataset_cfg.get("episodes") or [0])
    action_map = {str(k): str(v) for k, v in (robot_cfg.get("action_map") or {}).items()}

    robot_yaml = Path(robot_cfg.get("config", "robot_replay.yaml"))
    if not robot_yaml.is_absolute():
        robot_yaml = args.config.resolve().parent / robot_yaml

    GalaxeaR1ProSDK, GalaxeaR1ProSDKConfig, backend = load_sdk()
    sdk_config = GalaxeaR1ProSDKConfig.from_yaml(robot_yaml)
    robot = GalaxeaR1ProSDK(sdk_config)

    print("=" * 64)
    print("  Galaxea R1 Pro 数据回放")
    print("=" * 64)
    print(f"  数据集   : {root}")
    print(f"  repo_id  : {repo_id}")
    print(f"  episodes : {episodes}")
    print(f"  机器人   : {backend}, arm={sdk_config.arm}, legs={sdk_config.has_legs}")
    print(f"  限幅     : max_relative_target={sdk_config.max_relative_target}")
    print("=" * 64)

    for episode in episodes:
        names, dataset_fps, actions = load_episode(root, episode)
        fps = float(args.fps or replay_cfg.get("fps") or dataset_fps)
        print(f"\n[episode {episode}] {len(actions)} 帧 @ {fps:g} fps, {len(names)} 维 action")

        missing = [name for name in names if action_map.get(name, name) not in robot.action_features]
        if missing:
            raise KeyError(
                f"数据集动作列在机器人 action_features 中不存在: {missing}\n"
                f"可用键: {sorted(robot.action_features)}\n"
                "请在 replay_config.yaml 的 robot.action_map 中配置映射。"
            )

        if args.dry_run:
            print(f"  首帧 action: {dict(zip(names, np.round(actions[0], 4), strict=True))}")
            print("  [dry-run] 数据与键检查通过，未连接机器人。")
            continue

        if not args.yes:
            answer = input("即将控制真实机器人回放，确认继续？输入 yes: ").strip().lower()
            if answer != "yes":
                print("已取消。")
                return 1

        robot.connect()
        try:
            first = make_action(names, actions[0], action_map)
            state = float_state(robot)
            deltas = sorted(
                ((abs(first[key] - state[key]), key) for key in first if key in state),
                reverse=True,
            )
            print("  首帧相对当前姿态最大差异：")
            for delta, key in deltas[:5]:
                print(f"    {key:24s} {delta:8.3f}")

            if replay_cfg.get("preposition", True):
                preposition(robot, first, replay_cfg)

            summary = replay_frames(
                robot, names, actions, action_map, fps, args.start_frame, args.max_frames
            )

            print("\n  跟踪误差（|cmd - measured| 峰值）：")
            for name, value in sorted(summary.items(), key=lambda item: item[1], reverse=True)[:8]:
                print(f"    {name:24s} {value:8.4f}")

            last = make_action(names, actions[-1], action_map)
            hold_s = float(replay_cfg.get("hold_s", 2.0))
            if hold_s > 0:
                print(f"[保持] 末帧姿态 {hold_s:.1f}s")
                end = time.perf_counter() + hold_s
                while time.perf_counter() < end:
                    robot.send_action(last)
                    time.sleep(0.05)
        except KeyboardInterrupt:
            print("\n[中断] 停止回放")
        finally:
            try:
                if robot.is_connected:
                    robot.hold_position()
                    robot.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[警告] 断开失败: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
