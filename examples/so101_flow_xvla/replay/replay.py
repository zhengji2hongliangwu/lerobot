#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
SO-101 数据集动作回放程序

读取 replay_config.yaml，加载指定目录数据集的指定 episodes，
把录制的动作逐帧回放到真实机械臂上（用于验证数据质量/复现动作）。

用法：
    python replay.py                                   # 使用配置文件全部默认
    python replay.py --episodes 0 3 5                  # 回放第 0/3/5 回合
    python replay.py --root ../record/datasets/pickup_demo1  # 指定数据集目录
    python replay.py --episodes 2 --root D:\data\xxx   # 组合使用

回放中按键：
    ESC / Ctrl-C : 停止回放并断开机械臂
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# ---- 共享运动学模块（lerobot_flow/so101_kin.py）----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_kin import build_kinematics_from_cfg, looks_like_end_effector, IKTracker  # noqa: E402

# ---- lerobot 核心导入 ----
from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_robot_action_processor
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say


# ============================================================
#  配置读取与对象构造
# ============================================================

def load_config(config_path: Path | None = None) -> dict:
    """读取 replay_config.yaml"""
    if config_path is None:
        config_path = Path(__file__).parent / "replay_config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_follower_config(cfg: dict) -> SOFollowerRobotConfig:
    """构造 Follower 配置对象（回放不需要摄像头，不配置）"""
    follower = cfg["follower"]
    return SOFollowerRobotConfig(
        port=follower["port"],
        id=follower.get("id"),
        cameras={},  # 回放不需要摄像头
        disable_torque_on_disconnect=follower.get("disable_torque_on_disconnect", True),
        use_degrees=follower.get("use_degrees", True),
        num_read_retries=follower.get("num_read_retries", 2),
        max_relative_target=follower.get("max_relative_target"),
    )


# ============================================================
#  单回合回放
# ============================================================

def replay_episode(
    robot,
    dataset_root: str,
    repo_id: str,
    episode: int,
    fps: int | None,
    play_sounds: bool,
    ee_kin=None,
):
    """回放指定 episode 的动作序列到机械臂

    流程：
    1. 加载数据集（仅取该 episode）
    2. 逐帧取出录制的 action
    3. 发送给机械臂并按 fps 控速

    动作列若为末端位姿（如观察到的 observation.ee/action.ee 或 joint_to_ee 转换结果），
    会自动用 URDF IK 反解成关节角再下发；关节空间动作则原样回放。
    """
    # 加载该 episode 的数据
    dataset = LeRobotDataset(repo_id, root=dataset_root, episodes=[episode])
    actions = dataset.select_columns(ACTION)

    # 帧率：优先用配置，否则用数据集录制的 fps
    replay_fps = fps if fps is not None else dataset.fps
    action_names = dataset.features[ACTION]["names"]
    action_dim = int(dataset.features[ACTION]["shape"][0])

    use_ee = looks_like_end_effector(action_names, action_dim, ee_kin)
    if use_ee and ee_kin is None:
        raise RuntimeError(
            "数据集动作是末端位姿，但未启用 ee 配置：请在 replay_config.yaml 中设置 "
            "ee.enabled=true、ee.urdf 以及 ee.joints 映射"
        )

    robot_action_processor = make_default_robot_action_processor()

    logging.info(f"回放 episode {episode}: {dataset.num_frames} 帧 @ {replay_fps} fps"
                 f"{'（末端->关节 IK）' if use_ee else '（关节空间）'}")
    log_say(f"回放第 {episode} 回合", play_sounds)
    print(f"\n[回放中] episode={episode}, {dataset.num_frames} 帧, {replay_fps} fps, "
          f"动作空间={'末端位姿(需 IK)' if use_ee else '关节'} ...")

    ik_count, ik_total_s, ik_max_pos_err = 0, 0.0, 0.0
    # 逐帧 IK 跟踪器：以上一帧命令作种子 + 限速 + 死区，避免静止抖动
    tracker = IKTracker(ee_kin) if use_ee else None
    start_episode_t = time.perf_counter()
    for idx in range(dataset.num_frames):
        frame_start = time.perf_counter()

        # 取出该帧的动作数组 → 组装成 {关节名: 值}
        action_array = np.asarray(actions[idx][ACTION], dtype=np.float64)
        robot_obs = robot.get_observation()
        if use_ee:
            measured = np.array([float(robot_obs[n]) for n in ee_kin.motor_names], dtype=np.float64)
            t_ik = time.perf_counter()
            q, info = tracker.step(action_array, measured)
            ik_total_s += time.perf_counter() - t_ik
            ik_count += 1
            ik_max_pos_err = max(ik_max_pos_err, info["pos_err"])
            action = {name: float(q[i]) for i, name in enumerate(ee_kin.motor_names)}
        else:
            action = {name: action_array[i] for i, name in enumerate(action_names)}

        # 机器人动作处理器（限幅/单位转换等安全处理）
        processed_action = robot_action_processor((action, robot_obs))

        robot.send_action(processed_action)

        # 帧率控制
        dt_s = time.perf_counter() - frame_start
        precise_sleep(max(1 / replay_fps - dt_s, 0.0))

    elapsed = time.perf_counter() - start_episode_t
    print(f"[完成] episode {episode} 回放结束，耗时 {elapsed:.1f}s")
    if ik_count:
        print(f"  [IK] 平均 {ik_total_s / ik_count * 1e3:.3f} ms/帧, "
              f"最大位置残差 {ik_max_pos_err * 1e3:.2f} mm")


# ============================================================
#  主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SO-101 数据集动作回放")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径（默认同目录 replay_config.yaml）")
    parser.add_argument("--root", type=str, default=None, help="覆盖数据集目录")
    parser.add_argument("--repo-id", type=str, default=None, help="覆盖数据集 repo_id")
    parser.add_argument("--episodes", type=int, nargs="+", default=None, help="覆盖回放的 episode 列表，如 --episodes 0 3 5")
    args = parser.parse_args()

    # ---- 初始化 ----
    register_third_party_plugins()
    init_logging()

    cfg = load_config(Path(args.config) if args.config else None)

    # 覆盖参数
    dataset_root = args.root or cfg["dataset"]["root"]
    repo_id = args.repo_id or cfg["dataset"]["repo_id"]
    episodes = args.episodes if args.episodes is not None else cfg["dataset"]["episodes"]

    replay_cfg = cfg["replay"]
    fps = replay_cfg.get("fps")
    interval_s = replay_cfg.get("episode_interval_s", 3)
    play_sounds = replay_cfg.get("play_sounds", True)

    # ---- URDF 末端运动学（ee.enabled=true 且动作为末端位姿时才会用到）----
    config_path = Path(args.config) if args.config else Path(__file__).parent / "replay_config.yaml"
    ee_kin = build_kinematics_from_cfg(cfg.get("ee") or {}, base_dir=config_path.parent)

    # ---- 打印配置摘要 ----
    follower = cfg["follower"]
    print("\n" + "=" * 60)
    print("  SO-101 数据集动作回放配置")
    print("=" * 60)
    print(f"  数据集目录 : {dataset_root}")
    print(f"  repo_id    : {repo_id}")
    print(f"  回放回合   : {episodes}")
    print(f"  帧率       : {fps if fps else '跟随数据集'}")
    print(f"  Follower   : {follower['type']} @ {follower['port']} (id={follower.get('id')})")
    print(f"  末端运动学 : {'已启用 ' + ee_kin.pose_format if ee_kin else '未启用（仅关节空间）'}")
    print("=" * 60)
    print("  ESC / Ctrl-C : 停止回放")
    print("=" * 60 + "\n")

    # ---- 连接机械臂 ----
    follower_cfg = build_follower_config(cfg)
    robot = make_robot_from_config(follower_cfg)
    robot.connect()

    try:
        log_say("开始回放", play_sounds)

        for i, ep in enumerate(episodes):
            replay_episode(
                robot=robot,
                dataset_root=dataset_root,
                repo_id=repo_id,
                episode=ep,
                fps=fps,
                play_sounds=play_sounds,
                ee_kin=ee_kin,
            )

            # 回合间停顿（复位场景）
            if i < len(episodes) - 1:
                print(f"[停顿] {interval_s}s 后回放下一回合...")
                log_say("复位场景", play_sounds)
                time.sleep(interval_s)

        print(f"\n[完成] 共回放 {len(episodes)} 个回合")

    except KeyboardInterrupt:
        print("\n[中断] 用户手动停止回放。")
    finally:
        try:
            if robot.is_connected:
                robot.disconnect()
        except Exception as e:
            print(f"[警告] 断开机械臂失败: {e}")
        try:
            log_say("回放结束", play_sounds)
        except Exception:
            pass


if __name__ == "__main__":
    main()
