#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
SO-101 数据采集程序（直接调用 Python API，不依赖 CLI）

读取 config.yaml，直接实例化配置对象并调用 lerobot 底层 API 录制数据。
支持自定义数据保存位置，可选择续录旧数据集或新建数据集。

用法：
    python record.py                                    # 新建数据集，保存到 config 中 root 位置
    python record.py --save-dir D:\data\my_dataset       # 自定义保存目录
    python record.py --resume                           # 续录已有数据集
    python record.py --resume --save-dir D:\data\my_ds  # 续录指定目录的数据集
    python record.py --episodes 5                       # 临时覆盖回合数
    python record.py --task "抓取方块"                    # 临时覆盖任务描述

录制中按键：
    →  右方向键 : 保存当前回合并开始下一回合
    ←  左方向键 : 丢弃当前回合，重新录制
    ESC        : 结束录制（已保存的回合保留）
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
from so101_kin import build_kinematics_from_cfg  # noqa: E402

# ---- lerobot 核心导入 ----
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
    safe_stop_image_writer,
)
from lerobot.processor import make_default_processors
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)


# ============================================================
#  配置读取与对象构造
# ============================================================

def load_config(config_path: Path | None = None) -> dict:
    """读取 config.yaml 配置文件"""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_leader_config(cfg: dict) -> SOLeaderTeleopConfig:
    """从配置字典构造 Leader 配置对象"""
    leader = cfg["leader"]
    return SOLeaderTeleopConfig(
        port=leader["port"],
        id=leader.get("id"),
        use_degrees=leader.get("use_degrees", True),
        num_read_retries=leader.get("num_read_retries", 2),
    )


def build_camera_configs(cameras_cfg: dict) -> dict[str, OpenCVCameraConfig]:
    """从配置字典构造摄像头配置字典"""
    cameras = {}
    for name, cam in cameras_cfg.items():
        cameras[name] = OpenCVCameraConfig(
            index_or_path=cam["index_or_path"],
            fps=cam["fps"],
            width=cam["width"],
            height=cam["height"],
            color_mode=cam.get("color_mode", "rgb"),
            rotation=cam.get("rotation", 0),
            warmup_s=cam.get("warmup_s", 1),
            fourcc=cam.get("fourcc"),
        )
    return cameras


def build_follower_config(cfg: dict) -> SOFollowerRobotConfig:
    """从配置字典构造 Follower 配置对象"""
    follower = cfg["follower"]
    cameras = build_camera_configs(cfg.get("cameras", {}))
    return SOFollowerRobotConfig(
        port=follower["port"],
        id=follower.get("id"),
        cameras=cameras,
        disable_torque_on_disconnect=follower.get("disable_torque_on_disconnect", True),
        use_degrees=follower.get("use_degrees", True),
        num_read_retries=follower.get("num_read_retries", 2),
        max_relative_target=follower.get("max_relative_target"),
        position_p_coefficient=follower.get("position_p_coefficient", 16),
        position_i_coefficient=follower.get("position_i_coefficient", 0),
        position_d_coefficient=follower.get("position_d_coefficient", 32),
    )


# ============================================================
#  录制核心循环（参考 lerobot_record.py 的 record_loop）
# ============================================================

@safe_stop_image_writer
def record_loop(
    robot,
    teleop,
    events: dict,
    fps: int,
    dataset: LeRobotDataset | None,
    control_time_s: float,
    single_task: str,
    teleop_action_processor,
    robot_action_processor,
    robot_observation_processor,
    display_data: bool = False,
    display_mode: str = "rerun",
    display_compressed_images: bool = False,
    ee_kin=None,
    base_features: dict | None = None,
    ee_stats: dict | None = None,
):
    """单回合录制循环

    ee_kin / base_features 非空时，额外写入 `observation.ee` / `action.ee`
    （由 URDF FK 算出的末端位姿），关节列照旧保存，不影响旧数据与旧模型。
    """
    control_interval = 1.0 / fps
    start_episode_t = time.perf_counter()
    timestamp = 0.0
    ee_obs_key = f"{OBS_STR}.ee"
    ee_act_key = f"{ACTION}.ee"

    while timestamp < control_time_s:
        start_loop_t = time.perf_counter()

        # 提前退出
        if events["exit_early"]:
            events["exit_early"] = False
            break

        # ---- 1. 获取机器人观测 ----
        obs = robot.get_observation()
        obs_processed = robot_observation_processor(obs)

        observation_frame = None
        if dataset is not None:
            # base_features 已剔除 EE 向量列，避免 build_dataset_frame 去 values 里找不存在的键
            observation_frame = build_dataset_frame(
                base_features if base_features is not None else dataset.features,
                obs_processed,
                prefix=OBS_STR,
            )
            if ee_kin is not None:
                t_fk = time.perf_counter()
                observation_frame[ee_obs_key] = ee_kin.pose_from_values(obs_processed).astype(np.float32)
                _accumulate(ee_stats, time.perf_counter() - t_fk)

        # ---- 2. 获取 Leader 动作 ----
        act = teleop.get_action()
        act_processed_teleop = teleop_action_processor((act, obs))
        action_values = act_processed_teleop
        robot_action_to_send = robot_action_processor((act_processed_teleop, obs))

        # ---- 3. 发送动作给从动臂 ----
        robot.send_action(robot_action_to_send)

        # ---- 4. 写入数据集 ----
        if dataset is not None:
            action_frame = build_dataset_frame(
                base_features if base_features is not None else dataset.features,
                action_values,
                prefix=ACTION,
            )
            if ee_kin is not None:
                t_fk = time.perf_counter()
                action_frame[ee_act_key] = ee_kin.pose_from_values(action_values).astype(np.float32)
                _accumulate(ee_stats, time.perf_counter() - t_fk)
            frame = {**observation_frame, **action_frame, "task": single_task}
            dataset.add_frame(frame)

        # ---- 5. 可视化 ----
        if display_data:
            log_visualization_data(
                display_mode,
                observation=obs_processed,
                action=action_values,
                compress_images=display_compressed_images,
            )

        # ---- 6. 帧率控制 ----
        dt_s = time.perf_counter() - start_loop_t
        sleep_time_s = control_interval - dt_s
        if sleep_time_s < 0:
            logging.warning(
                f"录制循环慢于目标帧率 ({1 / dt_s:.1f} Hz > {fps} Hz)。"
                f"可能丢帧。常见原因: 1) 摄像头帧率不足 2) CPU 负载过高"
            )
        precise_sleep(max(sleep_time_s, 0.0))

        timestamp = time.perf_counter() - start_episode_t


# ============================================================
#  末端特征辅助
# ============================================================

EE_KEYS = (f"{OBS_STR}.ee", f"{ACTION}.ee")


def _accumulate(stats: dict | None, elapsed: float) -> None:
    if stats is not None:
        stats["n"] = stats.get("n", 0) + 1
        stats["t"] = stats.get("t", 0.0) + elapsed


def add_ee_features(dataset_features: dict, ee_kin) -> dict:
    """在数据集特征里追加 observation.ee / action.ee（float32 向量列）。"""
    for key in EE_KEYS:
        dataset_features[key] = {
            "dtype": "float32",
            "shape": (ee_kin.action_dim,),
            "names": ee_kin.feature_names(key),
        }
    return dataset_features


# ============================================================
#  数据集创建（新建 / 续录）
# ============================================================

def create_dataset(
    cfg: dict,
    robot,
    dataset_features,
    root: str | None,
    resume: bool,
) -> LeRobotDataset:
    """创建新数据集或续录已有数据集"""
    dataset_cfg = cfg["dataset"]

    if resume:
        logging.info(f"续录已有数据集: repo_id={dataset_cfg['repo_id']}, root={root}")
        dataset = LeRobotDataset.resume(
            repo_id=dataset_cfg["repo_id"],
            root=root,
            streaming_encoding=dataset_cfg.get("streaming_encoding", True),
            encoder_threads=dataset_cfg.get("encoder_threads"),
        )
    else:
        # 新建数据集：拼接带时间戳的 repo_id
        repo_id = dataset_cfg["repo_id"]
        # stamp_repo_id 会自动追加日期时间后缀
        from lerobot.configs.dataset import DatasetRecordConfig
        tmp_cfg = DatasetRecordConfig(repo_id=repo_id)
        tmp_cfg.stamp_repo_id()
        stamped_repo_id = tmp_cfg.repo_id
        logging.info(f"新建数据集: repo_id={stamped_repo_id}, root={root}")

        num_cameras = len(robot.cameras) if hasattr(robot, "cameras") else 0
        dataset = LeRobotDataset.create(
            repo_id=stamped_repo_id,
            fps=dataset_cfg["fps"],
            root=root,
            robot_type=robot.name,
            features=dataset_features,
            use_videos=dataset_cfg.get("video", True),
            image_writer_processes=dataset_cfg.get("num_image_writer_processes", 0),
            image_writer_threads=dataset_cfg.get("num_image_writer_threads_per_camera", 4) * max(num_cameras, 1),
            streaming_encoding=dataset_cfg.get("streaming_encoding", True),
            encoder_threads=dataset_cfg.get("encoder_threads"),
        )

    return dataset


# ============================================================
#  主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SO-101 数据采集程序（直接 API 调用）")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径（默认同目录 config.yaml）")
    parser.add_argument("--save-dir", type=str, default=None, help="数据集保存目录（覆盖 config 中的 root）")
    parser.add_argument("--resume", action="store_true", help="续录已有数据集（追加回合）")
    parser.add_argument("--episodes", type=int, default=None, help="临时覆盖回合数")
    parser.add_argument("--task", type=str, default=None, help="临时覆盖任务描述")
    parser.add_argument("--no-display", action="store_true", help="关闭可视化显示")
    args = parser.parse_args()

    # ---- 初始化 ----
    register_third_party_plugins()
    init_logging()

    config_path = Path(args.config) if args.config else None
    cfg = load_config(config_path)

    dataset_cfg = cfg["dataset"]
    display_cfg = cfg.get("display", {})

    # 覆盖参数
    num_episodes = args.episodes if args.episodes is not None else dataset_cfg.get("num_episodes", 10)
    single_task = args.task if args.task is not None else dataset_cfg.get("single_task", "")
    display_data = not args.no_display and display_cfg.get("display_data", True)
    root = args.save_dir if args.save_dir else dataset_cfg.get("root")

    # ---- URDF 末端运动学（config 中 ee.enabled=true 才启用）----
    ee_cfg = cfg.get("ee") or {}
    cfg_dir = config_path.parent if config_path else Path(__file__).parent
    ee_kin = build_kinematics_from_cfg(ee_cfg, base_dir=cfg_dir)

    # ---- 打印配置摘要 ----
    print_config_summary(cfg, num_episodes, single_task, root, args.resume)
    if ee_kin is not None:
        print(f"  末端数据 : observation.ee / action.ee  {ee_kin.pose_format} "
              f"({ee_kin.action_dim} 维) <- URDF {Path(ee_kin.urdf_path).name}\n")

    # ---- 构造配置对象 ----
    leader_cfg = build_leader_config(cfg)
    follower_cfg = build_follower_config(cfg)

    # ---- 创建机器人和遥操作器 ----
    robot = make_robot_from_config(follower_cfg)
    teleop = make_teleoperator_from_config(leader_cfg)

    # ---- 创建处理器管线 ----
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    # ---- 构造数据集特征字典 ----
    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=dataset_cfg.get("video", True),
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=dataset_cfg.get("video", True),
        ),
    )

    # ---- 初始化可视化 ----
    if display_data:
        display_mode = display_cfg.get("display_mode", "rerun")
        init_visualization(
            display_mode,
            session_name="recording",
            ip=display_cfg.get("display_ip"),
            port=display_cfg.get("display_port"),
        )
    display_compressed = display_cfg.get("display_compressed_images", False)

    # ---- 末端特征（关节列照旧保留，额外多存 observation.ee / action.ee）----
    if ee_kin is not None:
        add_ee_features(dataset_features, ee_kin)

    # ---- 创建数据集（新建或续录）----
    dataset = create_dataset(
        cfg=cfg,
        robot=robot,
        dataset_features=dataset_features,
        root=root,
        resume=args.resume,
    )

    # 续录旧数据集时若没有 EE 列，自动退回纯关节录制
    if ee_kin is not None and any(k not in dataset.features for k in EE_KEYS):
        logging.warning("该数据集缺少 observation.ee/action.ee 特征（旧数据集），本次不写末端数据")
        ee_kin = None

    # build_dataset_frame 用的特征（剔除 EE 向量列）
    base_features = {k: v for k, v in dataset.features.items() if k not in EE_KEYS}
    ee_stats = {"n": 0, "t": 0.0} if ee_kin is not None else None

    # ---- 连接设备（先连 teleop，再连 robot）----
    teleop.connect()
    robot.connect()

    listener, events = init_keyboard_listener()

    # ---- 录制循环 ----
    try:
        with VideoEncodingManager(dataset):
            recorded = 0
            play_sounds = display_cfg.get("play_sounds", True)

            while recorded < num_episodes and not events["stop_recording"]:
                log_say(f"录制第 {dataset.num_episodes} 回合", play_sounds)
                print(f"\n[录制中] 第 {recorded + 1}/{num_episodes} 回合...")

                # 录制一个回合
                record_loop(
                    robot=robot,
                    teleop=teleop,
                    events=events,
                    fps=dataset_cfg["fps"],
                    dataset=dataset,
                    control_time_s=dataset_cfg["episode_time_s"],
                    single_task=single_task,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    display_data=display_data,
                    display_mode=display_cfg.get("display_mode", "rerun"),
                    display_compressed_images=display_compressed,
                    ee_kin=ee_kin,
                    base_features=base_features,
                    ee_stats=ee_stats,
                )

                # 回合间复位（最后一回合或需重录时跳过）
                if not events["stop_recording"] and (
                    recorded < num_episodes - 1 or events["rerecord_episode"]
                ):
                    log_say("复位环境", play_sounds)
                    record_loop(
                        robot=robot,
                        teleop=teleop,
                        events=events,
                        fps=dataset_cfg["fps"],
                        dataset=None,  # 复位阶段不记录数据
                        control_time_s=dataset_cfg["reset_time_s"],
                        single_task=single_task,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        display_data=display_data,
                        display_mode=display_cfg.get("display_mode", "rerun"),
                        display_compressed_images=display_compressed,
                    )

                # 处理重录请求
                if events["rerecord_episode"]:
                    log_say("重新录制该回合", play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                # 保存当前回合
                dataset.save_episode()
                recorded += 1
                print(f"[已保存] 第 {recorded} 回合完成 (共 {dataset.num_episodes} 回合)")
                if ee_stats and ee_stats["n"]:
                    avg_ms = ee_stats["t"] / ee_stats["n"] * 1e3
                    print(f"  [末端] FK 平均 {avg_ms:.3f} ms/次（{ee_stats['n']} 次），"
                          f"理论上限 {1 / (avg_ms * 1e-3):.0f} Hz")
                    ee_stats["n"], ee_stats["t"] = 0, 0.0

    except KeyboardInterrupt:
        print("\n[中断] 用户手动中断。")
    finally:
        # ---- 清理（每步独立 try，避免某步失败影响后续清理）----
        try:
            log_say("停止录制", display_cfg.get("play_sounds", True), blocking=True)
        except Exception:
            pass

        if dataset:
            try:
                dataset.finalize()
                print(f"\n[完成] 数据集已保存: {dataset.repo_id}")
                if root:
                    print(f"  保存位置: {root}")
                else:
                    print(f"  保存位置: 默认 ($HF_LEROBOT_HOME)")
            except Exception as e:
                print(f"\n[警告] 数据集保存异常: {e}")

        try:
            if robot.is_connected:
                robot.disconnect()
        except Exception as e:
            print(f"[警告] 断开 robot 失败: {e}")
        try:
            if teleop and teleop.is_connected:
                teleop.disconnect()
        except Exception as e:
            print(f"[警告] 断开 teleop 失败: {e}")

        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass

        if display_data:
            try:
                shutdown_visualization(display_cfg.get("display_mode", "rerun"))
            except Exception:
                pass

        try:
            log_say("退出", display_cfg.get("play_sounds", True))
        except Exception:
            pass


# ============================================================
#  辅助函数
# ============================================================

def print_config_summary(cfg: dict, num_episodes: int, single_task: str, root: str | None, resume: bool):
    """打印配置摘要"""
    leader = cfg["leader"]
    follower = cfg["follower"]
    cameras = cfg.get("cameras", {})
    dataset = cfg["dataset"]

    print("\n" + "=" * 60)
    print("  SO-101 数据采集配置摘要")
    print("=" * 60)
    print(f"  Leader   : {leader['type']} @ {leader['port']}  (id={leader.get('id')})")
    print(f"  Follower : {follower['type']} @ {follower['port']}  (id={follower.get('id')})")
    print(f"  摄像头   :")
    for name, cam in cameras.items():
        print(f"    - {name}: index={cam['index_or_path']}, "
              f"{cam['width']}x{cam['height']}@{cam['fps']}fps")
    mode = "续录已有数据集" if resume else "新建数据集"
    print(f"  模式     : {mode}")
    print(f"  数据集   : {dataset['repo_id']}")
    print(f"  保存位置 : {root or '默认 ($HF_LEROBOT_HOME)'}")
    print(f"  任务     : {single_task}")
    print(f"  回合数   : {num_episodes}")
    print(f"  帧率     : {dataset['fps']} fps")
    print(f"  回合时长 : {dataset['episode_time_s']}s")
    print("=" * 60)
    print("  录制中：")
    print("    → 右方向键: 保存并继续下一回合")
    print("    ← 左方向键: 丢弃当前回合重录")
    print("    ESC      : 结束录制")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
