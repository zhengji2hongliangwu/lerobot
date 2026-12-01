#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
SO-101 X-VLA 推理程序

读取 infer_config.yaml，加载预训练 X-VLA 模型，在真实 SO-101 机械臂上运行推理。
不使用 CLI，直接调用 lerobot Python API。

用法：
    python infer.py                                    # 使用默认配置
    python infer.py --task "抓取方块放到右边"             # 临时覆盖任务指令
    python infer.py --episodes 5                       # 临时覆盖回合数
    python infer.py --policy-path ./my_checkpoint      # 用本地微调权重
    python infer.py --domain-id 11                     # 临时覆盖 domain_id
    python infer.py --no-display                       # 关闭可视化
    python infer.py --device cpu                       # 用 CPU 推理
"""

import argparse
import logging
import math
import signal
import sys, os
import time
from pathlib import Path

# Intel Fortran/MKL 运行库会注册自己的控制台 Ctrl+C 处理器，
# 导致退出时打印 "forrtl: error (200): program aborting due to control-C event"。
# 该变量必须在 numpy/MKL 被导入加载之前设置才生效，故放在这里。
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

import numpy as np
import torch
import yaml

# ---- 共享运动学模块（lerobot_flow/so101_kin.py）----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_kin import build_kinematics_from_cfg, looks_like_end_effector, IKTracker  # noqa: E402

# ---- 预计算 chunk-delta checkpoint 的 processor steps（加载时按 registry 恢复）----
# 非 chunk_delta 模型不需要该模块，导入失败不影响其他模型。
try:
    import xvla_chunk_delta_processor  # noqa: F401
except ImportError:  # pragma: no cover
    pass

# ---- lerobot 核心导入 ----
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com/"
# ============================================================
#  配置读取与对象构造
# ============================================================

def load_config(config_path: Path | None = None) -> dict:
    """读取 infer_config.yaml"""
    if config_path is None:
        config_path = Path(__file__).parent / "configs" / "infer_config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_camera_configs(cameras_cfg: dict) -> dict[str, OpenCVCameraConfig]:
    """从配置字典构造摄像头配置"""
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
    """构造 Follower 配置对象"""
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
#  模型加载
# ============================================================

def resolve_policy_dir(path: str | Path) -> Path:
    """兼容 checkpoint 根目录（含 pretrained_model/）、best/last 目录与 pretrained_model 目录本身。"""
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"checkpoint 目录不存在: {path}")
    if (p / "config.json").is_file():
        return p
    if (p / "pretrained_model" / "config.json").is_file():
        return p / "pretrained_model"
    raise FileNotFoundError(
        f"目录存在但找不到 config.json（需要 <path>/config.json 或 <path>/pretrained_model/config.json）: {path}"
    )


def load_policy_and_processors(
    policy_path: str,
    device: str,
    dtype: str,
    use_amp: bool,
    domain_id: int,
):
    """加载预训练 X-VLA 模型和处理器管线

    返回:
        policy: 加载好的 XVLAPolicy 实例
        preprocessor: 输入预处理器
        postprocessor: 输出后处理器
    """
    pdir = resolve_policy_dir(policy_path)
    logging.info(f"加载预训练模型: {pdir}")

    # 1. 加载 policy 配置（包含 input/output features）
    policy_cfg = PreTrainedConfig.from_pretrained(pretrained_name_or_path=str(pdir))

    # 设备和精度
    policy_cfg.device = device
    policy_cfg.dtype = dtype
    policy_cfg.use_amp = use_amp

    # 2. 加载预训练模型（权重 + 配置）
    policy = XVLAPolicy.from_pretrained(str(pdir), config=policy_cfg)
    policy.to(get_safe_torch_device(device))
    policy.eval()

    # 3. 加载预处理器/后处理器（从预训练目录的 JSON 文件）
    # 框架不解析 preprocessor JSON 中的 artifacts 字段，tokenizer_name="tokenizer"
    # 会被当作 HF repo ID 去下载，导致 401 错误。这里用 override 指向本地 tokenizer 目录。
    tokenizer_path = str(pdir / "tokenizer")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg,
        pretrained_path=str(pdir),
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": tokenizer_path}
        },
    )

    # 4. 注入 domain_id 到 processor
    # XVLAAddDomainIdProcessorStep 默认 domain_id=0，需要改成配置的值
    _patch_domain_id(preprocessor, domain_id)

    logging.info(f"模型加载完成，domain_id={domain_id}")
    return policy, preprocessor, postprocessor


def _patch_domain_id(preprocessor, domain_id: int):
    """修改处理器管线中的 XVLAAddDomainIdProcessorStep 的 domain_id"""
    from lerobot.policies.xvla.processor_xvla import XVLAAddDomainIdProcessorStep

    patched = False
    for step in preprocessor.steps:
        if isinstance(step, XVLAAddDomainIdProcessorStep):
            step.domain_id = domain_id
            patched = True
            logging.info(f"已设置 domain_id={domain_id}")
            break

    if not patched:
        logging.warning(
            f"未找到 XVLAAddDomainIdProcessorStep，domain_id={domain_id} 未生效。"
            "模型将使用默认 domain_id=0。"
        )


# ============================================================
#  观测构造
# ============================================================

def build_observation(
    robot,
    task_instruction: str,
    obs: dict | None = None,
    ee_kin=None,
    ee_state: str = "joint",
) -> dict:
    """从机器人获取观测，构造成 policy 需要的格式

    robot.get_observation() 返回:
      - 摄像头键 (如 "wrist", "top"): 图像 tensor [C, H, W] 或 [H, W, C]
      - "state" 键: 关节状态 tensor

    构造为 LeRobot 格式:
      - "observation.images.wrist", "observation.images.top"
      - "observation.state"
      - "task": 语言指令

    ee_kin + ee_state="ee" 时，observation.state 改为末端位姿向量（需模型按末端 state 训练）。
    obs 可传入已读取的观测，避免重复读串口。
    """
    if obs is None:
        obs = robot.get_observation()

    if ee_kin is not None and ee_state == "ee":
        state = torch.tensor(ee_kin.pose_from_values(obs), dtype=torch.float32)
    else:
        # 关节状态: get_observation() 返回 {"shoulder_pan.pos": float, ..., "gripper.pos": float}
        # 无 "state" 键，需按电机顺序拼成 observation.state 向量（SO-101 为 6 维）
        motor_names = list(robot.bus.motors.keys())
        state = torch.tensor(
            [float(obs[f"{m}.pos"]) for m in motor_names], dtype=torch.float32
        )

    observation = {OBS_STATE: state}

    # 摄像头图像: 键名与 config.cameras 一致（wrist / top）
    for cam_name in robot.cameras.keys():
        value = obs[cam_name]
        # 摄像头返回 (H, W, C)，X-VLA 预处理器期望 (C, H, W)
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if value.ndim == 3 and value.shape[-1] <= 4:
            value = value.permute(2, 0, 1)  # HWC → CHW
        observation[f"{OBS_IMAGES}.{cam_name}"] = value

    # 添加任务描述（语言指令，VLM 靠这个理解任务）
    observation["task"] = task_instruction

    return observation


def _obs_for_display(obs: dict) -> dict:
    """把观测转成可视化用的 numpy 格式（图像 CHW -> HWC）。

    rerun 只识别 float / numpy，不识别 torch 张量，因此需先转换。
    """
    out = {}
    for key, value in obs.items():
        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
            out[key] = arr
        else:
            out[key] = value
    return out


# ============================================================
#  推理循环
# ============================================================

def policy_action_is_ee(policy, ee_kin) -> bool:
    """按 policy.config.output_features 判断动作是否为末端位姿（维度 + 名称双重判据）。"""
    ft = getattr(policy.config, "output_features", None) or {}
    ft = ft.get(ACTION)
    if not ft:
        return False
    dim = int(np.prod(getattr(ft, "shape", (0,))))
    names = getattr(ft, "names", None) or []
    return looks_like_end_effector(names, dim, ee_kin)


def policy_real_action_dim(policy) -> int | None:
    """checkpoint 的真实动作维度（数据集侧），如 ee6d 为 10；读不到返回 None。"""
    ft = getattr(policy.config, "output_features", None) or {}
    ft = ft.get(ACTION)
    if not ft:
        return None
    return int(np.prod(getattr(ft, "shape", (0,))))


# ============================================================
#  动作块融合 + 执行侧限速
# ============================================================
# 抖动的直接来源是「重规划瞬间目标突跳」：模型每次输出的 30 步里，第一步相对
# 当前位姿有约 12 mm 偏差（训练真值只有 3~4 mm），每 n_action_steps 帧重锚定一次
# 就会把机械臂推出去一截，再由 IK 追回来，形成 0.33 s 周期的抽动。
#
# 这里用 temporal ensembling（ACT 同款）消掉它：一次推理得到 K 步，每 n_action_steps
# 帧重规划一次，因此同一时刻最多有 K / n_action_steps 个预测重叠，按 exp(-decay*k)
# 加权平均（越老、越靠后的预测权重越低）。
#
# 再用两级执行侧限速兜底：
#   1) 末端位置单帧最大位移（笛卡尔限速，比关节限速更直观）
#   2) 一阶低通（EMA），进一步抹平残余的高频分量
# 夹爪维不参与限速/低通，避免影响开合时机。

def blend_action_chunks(
    chunks: list[tuple[int, np.ndarray]],
    step: int,
    decay: float,
) -> np.ndarray | None:
    """对当前帧做重叠融合；无可用预测时返回 None。"""
    acc = None
    weight_sum = 0.0
    for start, arr in chunks:
        idx = step - start
        if 0 <= idx < len(arr):
            w = math.exp(-decay * idx)
            acc = arr[idx] * w if acc is None else acc + arr[idx] * w
            weight_sum += w
    if acc is None or weight_sum <= 0.0:
        return None
    return acc / weight_sum


def limit_action_rate(
    target: np.ndarray,
    prev: np.ndarray | None,
    max_lin_step: float,
    ema_alpha: float,
    pose_dim: int,
) -> np.ndarray:
    """执行侧限速：末端位置单帧最大位移 + 位姿维一阶低通。"""
    out = np.array(target, dtype=np.float64, copy=True)
    if prev is None:
        return out

    # 1) 笛卡尔位置限速（只作用于 xyz）
    if max_lin_step and max_lin_step > 0:
        delta = out[:3] - prev[:3]
        norm = float(np.linalg.norm(delta))
        if norm > max_lin_step:
            out[:3] = prev[:3] + delta * (max_lin_step / norm)

    # 2) 一阶低通（只作用于位姿维，夹爪保持原值）
    if ema_alpha and ema_alpha > 0:
        dims = min(pose_dim, out.shape[-1])
        out[:dims] = (1.0 - ema_alpha) * out[:dims] + ema_alpha * prev[:dims]

    return out


def run_inference_loop(
    robot,
    policy,
    preprocessor,
    postprocessor,
    events: dict,
    fps: int,
    duration_s: float,
    task_instruction: str,
    display_data: bool = False,
    display_mode: str = "rerun",
    safety_cfg: dict | None = None,
    ee_kin=None,
    ee_state: str = "joint",
    filter_cfg: dict | None = None,
    ik_backend: str = "numpy",
):
    """单回合推理循环

    流程：
    1. 从机器人获取观测
    2. 每 n_action_steps 帧做一次完整推理：preprocessor -> predict_action_chunk
    3. 对整段 chunk（K 步，不截断）做后处理（delta / chunk_delta 在此加回规划时刻的 state）
    4. 重叠融合出当前帧的目标位姿，再做执行侧限速
    5. 目标位姿 -> IK -> 发送关节命令，帧率控制
    """
    control_interval = 1.0 / fps
    start_t = time.perf_counter()
    step_count = 0
    # 统计完整模型推理（队列重填）次数与总耗时，用于周期性汇报平均推理耗时
    infer_count = 0
    infer_total_s = 0.0
    # 动作是末端位姿时，每帧需做一次 IK 转关节角
    use_ee = ee_kin is not None and policy_action_is_ee(policy, ee_kin)
    # 模型侧动作维度（ee6d 为 20：单臂 10 + 补零 10），后处理前需裁回真实维度
    real_dim = policy_real_action_dim(policy)
    ik_count = 0
    ik_total_s = 0.0
    ik_max_pos_err = 0.0
    # 逐帧 IK 跟踪器：以上一帧命令作种子 + 限速 + 死区，避免静止抖动。
    # backend=fibo 时用 fibo_motion（C++ 6D IK，放宽 URDF 限位），失败自动回退 numpy。
    tracker = None
    if use_ee:
        if str(ik_backend).lower() == "fibo":
            try:
                from fibo_ik import FiboIKTracker  # noqa: PLC0415

                # 从 ee 配置读取 fibo 专属 IK 参数（未指定则用经过验证的默认值）
                fibo_cfg = (ee_cfg or {}).get("fibo_ik") or {}
                tracker = FiboIKTracker(
                    ee_kin,
                    backend=fibo_cfg.get("backend", "auto"),
                    attempts=int(fibo_cfg.get("attempts", 3)),
                    solve_type=int(fibo_cfg.get("solve_type", 0)),
                    use_analytic=bool(fibo_cfg.get("use_analytic", False)),
                    position_only=bool(fibo_cfg.get("position_only", False)),
                    timeout=float(fibo_cfg.get("timeout", 0.05)),
                    limit_pad_deg=float(fibo_cfg.get("limit_pad_deg", 5.0)),
                    deadband_deg=float(fibo_cfg.get("deadband_deg", 0.25)),
                    max_step_deg=float(fibo_cfg.get("max_step_deg", 8.0)),
                )
                print(f"  末端 IK    : fibo_motion backend={tracker.backend} attempts={tracker.attempts}"
                      f" pad={tracker.urdf_used.name}")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] fibo_motion IK 不可用（{exc}），回退 numpy IK")
                tracker = IKTracker(ee_kin)
        else:
            tracker = IKTracker(ee_kin)

    # ---- 动作块缓存 / 融合 / 限速 ----
    filter_cfg = filter_cfg or {}
    filter_enable = bool(filter_cfg.get("enable", True))
    blend_decay = float(filter_cfg.get("blend_decay", 0.1))       # exp(-decay*k)
    ema_alpha = float(filter_cfg.get("ema_alpha", 0.4))          # 0=不低通
    max_lin_step = float(filter_cfg.get("max_lin_step_m", 0.004))  # 单帧最大位移(m)
    # 笛卡尔限速只对末端位姿动作有意义；关节空间动作的 [:3] 是角度，不能套用
    lin_limit = max_lin_step if use_ee else 0.0
    pose_dim = int(getattr(ee_kin, "pose_dim", real_dim or 0)) if use_ee else (real_dim or 0)
    # 每个元素是 (规划步, K 步绝对位姿)；重叠窗口由 chunk_size 决定
    chunks: list[tuple[int, np.ndarray]] = []
    last_replan_step = -(10**9)
    prev_target: np.ndarray | None = None
    blend_count = 0
    blend_sum = 0

    while time.perf_counter() - start_t < duration_s:
        loop_start = time.perf_counter()

        # 提前退出
        if events.get("exit_early", False):
            events["exit_early"] = False
            break
        if events.get("stop_recording", False):
            break

        step = step_count
        n_exec = max(1, int(policy.config.n_action_steps))

        # ---- 1. 获取观测 ----
        obs_dict = robot.get_observation()
        obs_raw = build_observation(
            robot, task_instruction, obs=obs_dict, ee_kin=ee_kin, ee_state=ee_state
        )

        # ---- 2/3. 需要时做一次完整推理，得到整段绝对位姿轨迹 ----
        # 关键：delta / chunk_delta 的输出是「相对规划时刻 state」的偏差，必须对整段
        # chunk 一次性加回同一个 state。若改用 select_action 逐帧后处理，每帧都会把
        # 最新 state 加回去，误差随执行步数累积（快速运动段第 9 步实测差约 90 mm）。
        if not chunks or step - last_replan_step >= n_exec:
            observation = preprocessor(obs_raw)
            infer_start = time.perf_counter()
            with torch.inference_mode():
                actions = policy.predict_action_chunk(observation)
            infer_dt = time.perf_counter() - infer_start

            # ee6d 模型输出 20 维（单臂 10 + 补零 10），先裁回真实维度再做后处理
            if real_dim is not None and actions.shape[-1] > real_dim:
                actions = actions[..., :real_dim]
            actions = postprocessor(actions)

            # 保留完整 K 步（不截断到 n_exec），供后续帧做重叠融合
            arr = actions[0].detach().to("cpu").to(torch.float32).numpy()
            chunks.append((step, arr))
            # 丢掉已经滑出窗口的旧块，避免无限增长
            chunks = [(s, a) for s, a in chunks if step - s < len(a)]
            last_replan_step = step
            infer_count += 1
            infer_total_s += infer_dt
            log_action_chunk(policy, infer_dt, fps, step, len(arr), n_exec)

        # ---- 4. 融合 + 限速，得到当前帧动作 ----
        if filter_enable:
            blended = blend_action_chunks(chunks, step, blend_decay)
            if blended is None:
                # 兜底：n_action_steps > chunk_size 等异常配置下保持上一帧目标
                blended = prev_target if prev_target is not None else chunks[-1][1][-1]
            blend_count += sum(1 for s, a in chunks if 0 <= step - s < len(a))
            blend_sum += 1
        else:
            start, arr = chunks[-1]
            blended = arr[min(step - start, len(arr) - 1)]

        action_np = limit_action_rate(
            blended,
            prev_target if filter_enable else None,
            lin_limit if filter_enable else 0.0,
            ema_alpha if filter_enable else 0.0,
            pose_dim,
        )
        prev_target = action_np
        if safety_cfg and not use_ee:
            # 安全限幅针对关节角度；末端位姿动作由 IK 的关节限位负责
            action_np = apply_safety(action_np, safety_cfg, step)

        # ---- 6. 发送动作给机械臂 ----
        # so_follower.send_action 只识别 "<motor>.pos" 键，需按电机顺序构造
        if use_ee:
            # 接着上一帧命令解，目标不变时输出完全一致，静止不抖
            measured = np.array([float(obs_dict[n]) for n in ee_kin.motor_names], dtype=np.float64)
            t_ik = time.perf_counter()
            q, ik_info = tracker.step(action_np, measured)
            ik_total_s += time.perf_counter() - t_ik
            ik_count += 1
            ik_max_pos_err = max(ik_max_pos_err, ik_info["pos_err"])
            # IK 只解臂关节，tracker 返回的 q 里夹爪列仍是上一帧的值（首帧为实测值），
            # 模型输出的夹爪必须单独写回：动作里是 0~1 的 gripper_norm，下发前 ×100
            if ee_kin.gripper_index >= 0 and action_np.shape[-1] > pose_dim:
                q = np.array(q, dtype=np.float64, copy=True)
                q[ee_kin.gripper_index] = ee_kin.unapply_gripper(float(action_np[pose_dim]))
            action_to_send = {name: float(q[i]) for i, name in enumerate(ee_kin.motor_names)}
        else:
            motor_names = list(robot.bus.motors.keys())
            action_to_send = {
                f"{name}.pos": float(action_np[i]) for i, name in enumerate(motor_names)
            }
        robot.send_action(action_to_send)

        # ---- 7. 可视化 ----
        if display_data:
            log_visualization_data(
                display_mode,
                observation=_obs_for_display(obs_raw),
                action=action_to_send,
            )

        # ---- 8. 帧率控制 ----
        dt_s = time.perf_counter() - loop_start
        precise_sleep(max(control_interval - dt_s, 0.0))

        step_count += 1
        # 用滚动平均判定是否真的跟不上目标帧率。
        # 注意：X-VLA 每 n_action_steps 步才完整重规划一次，单帧耗时会有周期尖峰，
        # 若用单帧 dt 判定会每 2 秒左右误报一次 3~5 Hz，故这里只按窗口平均报警。
        if step_count % 30 == 0:
            elapsed = time.perf_counter() - start_t
            actual_fps = step_count / elapsed
            avg_infer_ms = (infer_total_s / infer_count * 1000) if infer_count else 0.0
            ik_msg = (
                f", IK平均={ik_total_s / ik_count * 1000:.3f} ms, "
                f"最大位置残差={ik_max_pos_err * 1000:.2f} mm"
            ) if ik_count else ""
            avg_blend = (blend_count / blend_sum) if blend_sum else 0.0
            logging.info(
                f"步数={step_count}, 已运行={elapsed:.1f}s, 实际帧率={actual_fps:.1f} Hz, "
                f"完整推理次数={infer_count}, 平均推理耗时={avg_infer_ms:.1f} ms, "
                f"融合块数={avg_blend:.2f}{ik_msg}"
            )
            if actual_fps < fps * 0.9:
                logging.warning(
                    f"推理循环持续慢于目标帧率 ({actual_fps:.1f} Hz < {fps} Hz)。"
                    f"可能原因: 1) 模型推理慢 2) 摄像头帧率不足 3) CPU 负载过高"
                )
            # 推理耗时 vs 动作块执行时长：前者占比越高，掉帧越明显、动作整体越慢
            n_exec = int(getattr(policy.config, "n_action_steps", 0) or 0)
            chunk_ms = n_exec / fps * 1000.0 if fps > 0 else 0.0
            if infer_count and chunk_ms and avg_infer_ms > chunk_ms * 0.8:
                logging.warning(
                    f"单次推理 {avg_infer_ms:.0f} ms 已接近/超过动作块执行时长 {chunk_ms:.0f} ms"
                    f"（{n_exec} 步 @ {fps} fps），循环必然掉帧、机械臂会按低于 30 Hz 的节奏执行。"
                    f"可提高 policy.n_action_steps、降低 policy.num_denoising_steps，"
                    f"或先用 --no-display 排查可视化开销。"
                )


def log_action_chunk(
    policy,
    infer_dt: float,
    fps: int,
    step: int,
    chunk_len: int | None = None,
    n_exec: int | None = None,
) -> None:
    """记录一次完整模型推理的耗时、预测长度、重规划间隔与可执行时长。"""
    cfg = policy.config
    pred_len = int(chunk_len if chunk_len is not None else getattr(cfg, "chunk_size", 0))
    n_exec = int(n_exec if n_exec is not None else getattr(cfg, "n_action_steps", 0))
    chunk_size = int(getattr(cfg, "chunk_size", 0))
    num_denoising_steps = int(getattr(cfg, "num_denoising_steps", 0))
    chunk_duration_s = (n_exec / fps) if fps > 0 else float("inf")

    logging.info(
        f"[动作块] 第 {step} 步触发完整模型推理: 耗时 {infer_dt * 1000:.1f} ms | "
        f"预测 {pred_len} 步, 每 {n_exec} 帧重规划 "
        f"(模型生成 {chunk_size} 步, 去噪 {num_denoising_steps} 次) | "
        f"该 chunk 可按 {fps} fps 执行约 {chunk_duration_s:.2f} s"
    )


def apply_safety(action_np: np.ndarray, safety_cfg: dict, step: int) -> np.ndarray:
    """应用安全限制"""
    delta = safety_cfg.get("max_action_delta")
    clip_min = safety_cfg.get("action_clip_min")
    clip_max = safety_cfg.get("action_clip_max")

    # 动作裁剪
    if clip_min is not None:
        action_np = np.clip(action_np, clip_min, action_np)
    if clip_max is not None:
        action_np = np.clip(action_np, action_np, clip_max)

    # 单步最大变化量（需要有上一步动作记录，简化版先跳过）
    # 完整实现需要保存上一步动作并限制 delta

    return action_np


# ============================================================
#  主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SO-101 X-VLA 推理程序")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--policy-path", type=str, default=None, help="覆盖预训练模型路径")
    parser.add_argument("--domain-id", type=int, default=None, help="覆盖 domain_id")
    parser.add_argument("--task", type=str, default=None, help="覆盖任务指令")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖回合数")
    parser.add_argument("--device", type=str, default=None, help="覆盖设备 (cuda/cpu)")
    parser.add_argument("--no-display", default=False, action="store_true", help="关闭可视化")
    # 动作块融合 / 执行侧限速
    parser.add_argument("--no-filter", default=False, action="store_true",
                        help="关闭重叠融合与限速（回到旧行为，用于对比抖动）")
    parser.add_argument("--blend-decay", type=float, default=None,
                        help="融合权重 decay，w=exp(-decay*k)，默认 0.1；越大越偏向最新预测")
    parser.add_argument("--ema-alpha", type=float, default=None,
                        help="一阶低通系数，0=不平滑，默认 0.4；越大越平滑")
    parser.add_argument("--max-ee-step-mm", type=float, default=None,
                        help="末端位置单帧最大位移(mm)，默认 4.0；设 0 关闭")
    args = parser.parse_args()

    # ---- 初始化 ----
    register_third_party_plugins()
    init_logging()

    config_path = Path(args.config) if args.config else None
    cfg = load_config(config_path)

    # 覆盖参数
    policy_path = args.policy_path or cfg["policy"]["path"]
    device = args.device or cfg["policy"]["device"]
    dtype = cfg["policy"]["dtype"]
    use_amp = cfg["policy"]["use_amp"]
    domain_id = args.domain_id if args.domain_id is not None else cfg["domain"]["domain_id"]
    task_instruction = args.task if args.task is not None else cfg["task"]["instruction"]
    num_episodes = args.episodes if args.episodes is not None else cfg["inference"]["num_episodes"]
    display_data = not args.no_display and cfg.get("display", {}).get("display_data", True)
    safety_cfg = cfg.get("safety", {})
    infer_cfg = cfg["inference"]
    display_cfg = cfg.get("display", {})

    # ---- 动作块融合 / 执行侧限速（yaml 可选段 action_filter，CLI 可覆盖）----
    filter_cfg = dict(cfg.get("action_filter") or {})
    if args.no_filter:
        filter_cfg["enable"] = False
    if args.blend_decay is not None:
        filter_cfg["blend_decay"] = args.blend_decay
    if args.ema_alpha is not None:
        filter_cfg["ema_alpha"] = args.ema_alpha
    if args.max_ee_step_mm is not None:
        filter_cfg["max_lin_step_m"] = args.max_ee_step_mm / 1000.0

    # ---- URDF 末端运动学（ee.enabled=true 才启用；动作是关节空间时自动不参与）----
    cfg_path = config_path if config_path else Path(__file__).parent / "configs" / "infer_config.yaml"
    ee_cfg = cfg.get("ee") or {}
    ee_kin = build_kinematics_from_cfg(ee_cfg, base_dir=cfg_path.parent)
    ee_state = ee_cfg.get("state", "joint")

    # ---- 打印配置摘要 ----
    print_config_summary(
        policy_path, device, dtype, domain_id, task_instruction,
        num_episodes, infer_cfg, cfg["follower"], cfg.get("cameras", {}),
    )
    if ee_kin is not None:
        print(f"  末端运动学 : {ee_kin.pose_format}（{ee_kin.action_dim} 维）, "
              f"state={ee_state}, 动作若为末端位姿则自动 IK 转关节\n")

    # ---- 加载模型和处理器 ----
    policy, preprocessor, postprocessor = load_policy_and_processors(
        policy_path=policy_path,
        device=device,
        dtype=dtype,
        use_amp=use_amp,
        domain_id=domain_id,
    )

    # ---- 可选：覆盖动作块执行步数（越小重规划越频繁，开环误差越小、推理越频繁）----
    n_action_steps = (cfg.get("policy") or {}).get("n_action_steps")
    if n_action_steps:
        policy.config.n_action_steps = int(n_action_steps)
        policy.reset()
        logging.info(f"覆盖 n_action_steps={int(n_action_steps)}（每 {int(n_action_steps)} 帧重新生成动作块）")

    # ---- 可选：覆盖去噪步数（唯一的推理耗时硬开关；越少越快、精度略降）----
    denoise_steps = (cfg.get("policy") or {}).get("num_denoising_steps")
    if denoise_steps:
        policy.config.num_denoising_steps = int(denoise_steps)
        logging.info(f"覆盖 num_denoising_steps={int(denoise_steps)}（去噪步数越少推理越快）")

    # ---- 动作块融合 / 限速摘要 ----
    if filter_cfg.get("enable", True):
        logging.info(
            "[动作融合] ON: 预测 %s 步 / 每 %s 帧重规划 -> 最多 %.1f 块重叠 | "
            "decay=%s, ema_alpha=%s, 单帧最大位移=%s mm",
            getattr(policy.config, "chunk_size", "?"),
            policy.config.n_action_steps,
            int(getattr(policy.config, "chunk_size", 0)) / max(1, int(policy.config.n_action_steps)),
            filter_cfg.get("blend_decay", 0.1),
            filter_cfg.get("ema_alpha", 0.4),
            round(float(filter_cfg.get("max_lin_step_m", 0.004)) * 1000, 2),
        )
    else:
        logging.warning("[动作融合] OFF（--no-filter）：重规划瞬间的目标突跳会原样下发")

    # ---- 构造机器人配置并连接 ----
    follower_cfg = build_follower_config(cfg)
    robot = make_robot_from_config(follower_cfg)

    # ---- 初始化可视化 ----
    if display_data:
        display_mode = display_cfg.get("display_mode", "rerun")
        init_visualization(
            display_mode,
            session_name="xvla_inference",
            ip=display_cfg.get("display_ip"),
            port=display_cfg.get("display_port"),
        )

    # ---- 连接设备 ----
    robot.connect()
    listener, events = init_keyboard_listener()

    # ---- 模型预热（首次推理较慢，先跑一次 dummy 推理）----
    warmup_s = infer_cfg.get("warmup_s", 2)
    logging.info(f"模型预热 {warmup_s}s...")
    dummy_obs = build_observation(robot, task_instruction, ee_kin=ee_kin, ee_state=ee_state)
    dummy_obs = preprocessor(dummy_obs)
    with torch.inference_mode():
        # 走与正式循环相同的 chunk 推理路径，完成 CUDA kernel / 显存预热
        _ = policy.predict_action_chunk(dummy_obs)
    policy.reset()
    logging.info("预热完成")

    log_say("开始推理", display_cfg.get("play_sounds", True))

    # ---- 推理循环 ----
    try:
        for ep in range(num_episodes):
            if events.get("stop_recording", False):
                break

            log_say(f"第 {ep + 1} 回合", display_cfg.get("play_sounds", True))
            print(f"\n[推理中] 第 {ep + 1}/{num_episodes} 回合...")
            # 回合间清空动作队列，避免上一回合剩余动作串到本回合
            policy.reset()

            # 推理一个回合
            run_inference_loop(
                robot=robot,
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                events=events,
                fps=infer_cfg["fps"],
                duration_s=infer_cfg["duration_s"],
                task_instruction=task_instruction,
                display_data=display_data,
                display_mode=display_cfg.get("display_mode", "rerun"),
                safety_cfg=safety_cfg,
                ee_kin=ee_kin,
                ee_state=ee_state,
                filter_cfg=filter_cfg,
                ik_backend=str(ee_cfg.get("ik_backend", "numpy")),
            )

            # 回合间复位
            if ep < num_episodes - 1 and not events.get("stop_recording", False):
                log_say("复位环境", display_cfg.get("play_sounds", True))
                print("[复位] 等待环境重置...")
                time.sleep(infer_cfg.get("reset_time_s", 10))

        print(f"\n[完成] 共完成 {ep + 1} 回合推理")

    except KeyboardInterrupt:
        print("\n[中断] 用户手动中断。")
    finally:
        # 进入清理流程后屏蔽后续 Ctrl+C，避免清理被再次打断导致半途退出
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:
            pass

        # ---- 先断开机械臂（最重要：确保力矩释放，防止堵转发热）----
        try:
            if robot.is_connected:
                robot.disconnect()
        except BaseException as e:
            print(f"[警告] 断开 robot 失败: {e}")

        if listener is not None:
            try:
                listener.stop()
            except BaseException:
                pass

        if display_data:
            try:
                shutdown_visualization(display_cfg.get("display_mode", "rerun"))
            except BaseException:
                pass

        # 清理阶段不再做阻塞式朗读，否则 TTS 子进程可能卡住进程退出
        try:
            log_say("退出", display_cfg.get("play_sounds", True), blocking=False)
        except BaseException:
            pass


# ============================================================
#  辅助函数
# ============================================================

def print_config_summary(
    policy_path, device, dtype, domain_id, task_instruction,
    num_episodes, infer_cfg, follower_cfg, cameras_cfg,
):
    """打印配置摘要"""
    print("\n" + "=" * 60)
    print("  SO-101 X-VLA 推理配置摘要")
    print("=" * 60)
    print(f"  模型路径 : {policy_path}")
    print(f"  设备     : {device} ({dtype})")
    print(f"  domain_id: {domain_id}")
    print(f"  任务指令 : {task_instruction}")
    print(f"  Follower : {follower_cfg['type']} @ {follower_cfg['port']}")
    print(f"  摄像头   :")
    for name, cam in cameras_cfg.items():
        print(f"    - {name}: index={cam['index_or_path']}, "
              f"{cam['width']}x{cam['height']}@{cam['fps']}fps")
    print(f"  回合数   : {num_episodes}")
    print(f"  帧率     : {infer_cfg['fps']} fps")
    print(f"  回合时长 : {infer_cfg['duration_s']}s")
    print("=" * 60)
    print("  推理中：")
    print("    → 右方向键: 提前结束当前回合")
    print("    ESC      : 停止推理")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
