#!/usr/bin/env python
# ============================================================================
# X-VLA 末端位姿（EE6D）推理 / 验证脚本
# ============================================================================
# 两种用法：
#   1) 验证（有真值）：在验证集上逐帧跑 select_action，输出位置(mm)/旋转(deg)/夹爪误差；
#   2) 推理（无真值也可）：把每步预测的"绝对末端位姿 + 夹爪"导出成 JSON，
#      可选再用 so101_kin 做 IK，得到可下发给 SO-101 的关节命令。
#
# 用法：
#   # 验证
#   python xvla_ee_infer.py --policy-path <out>/checkpoints/best/pretrained_model
#
#   # 推理 + 导出绝对位姿（用验证集 episode 当观测源，不需要真值参与）
#   python xvla_ee_infer.py --policy-path <...> --dump-json ./rollout.json
#
#   # 推理 + IK 转关节命令（复用 xvla_lerobot_ex/my_infer 的 ee 配置）
#   python xvla_ee_infer.py --policy-path <...> \
#       --ik-config /mnt/data2/jizheng/xvla_lerobot_ex/my_infer/infer_config.yaml \
#       --dump-json ./rollout.json
#
# 说明：
#   · 支持三种 checkpoint：
#       absolute      —— xvla_train_ee.sh 训练（直接输出绝对位姿）
#       delta         —— xvla_train_ee_delta.sh 训练（加载时算 delta，后处理加回 state）
#       chunk_delta   —— xvla_train_ee_chunk_delta.sh 训练（预计算 delta + 归一化）
#     脚本会自动识别；也可以用 --expected-mode 强制校验，避免拿错模型/配对错 GT。
#   · 动作维度取 checkpoint 的 output_features["action"]（本数据 10 维）；
#     ee6d 模型侧输出 20 维（单臂 10 + 补零 10），这里裁掉补零部分。
#   · 数据集 rot6d 顺序为 [R00,R10,R20,R01,R11,R21]（两列），与 so101_kin 一致。
# ============================================================================

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.xvla.processor_xvla import XVLAAddDomainIdProcessorStep
from lerobot.processor import AbsoluteActionsProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging

# 注册预计算 chunk-delta 的 processor steps（checkpoint 里按 registry_name 恢复）
try:
    import xvla_chunk_delta_processor as _chunk_delta
except ImportError:  # 仅使用绝对 / 加载时 delta 的 checkpoint 时可以为空
    _chunk_delta = None

DEFAULT_DATASET_ROOT = "/mnt/data2/jizheng/datasets/ee_datasets/pickup_put_eval_trimmed_ee_rot6d"
DEFAULT_DATASET_REPO_ID = "local/pickup_put_eval_ee_rot6d"
DEFAULT_KIN_DIR = "/mnt/data2/jizheng/xvla_lerobot_ex"


def is_delta_dataset(dataset) -> bool:
    """数据集是否为 xvla_make_delta_dataset.py 生成的 delta 数据集。"""
    return (Path(dataset.meta.root) / "meta" / "delta_actions.json").is_file()


def is_chunk_delta_dataset(dataset) -> bool:
    """数据集是否为 xvla_make_chunk_delta_dataset.py 生成的 chunk-delta 数据集。"""
    return (Path(dataset.meta.root) / "meta" / "chunk_delta.json").is_file()


# ---------------------------------------------------------------------------
# 6D 旋转工具（与数据生成端 so101_kin 的列优先顺序一致）
# ---------------------------------------------------------------------------
def rot6d_to_matrix(v: np.ndarray) -> np.ndarray:
    """[R00,R10,R20,R01,R11,R21] -> 3x3 旋转矩阵（Gram-Schmidt 正交化）。"""
    a1 = np.asarray(v[:3], dtype=np.float64)
    a2 = np.asarray(v[3:6], dtype=np.float64)
    b1 = a1 / max(np.linalg.norm(a1), 1e-12)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / max(np.linalg.norm(b2), 1e-12)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def rotation_error_deg(pred6: np.ndarray, gt6: np.ndarray) -> float:
    """两个 6D 旋转之间的夹角（度）。"""
    rp, rg = rot6d_to_matrix(pred6), rot6d_to_matrix(gt6)
    cos = (np.trace(rp.T @ rg) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# 模型 / 处理器加载
# ---------------------------------------------------------------------------
def resolve_policy_dir(path: str) -> Path:
    """兼容 checkpoint 根目录（含 pretrained_model/）与 pretrained_model 目录本身。"""
    p = Path(path)
    if (p / "pretrained_model" / "config.json").is_file():
        return p / "pretrained_model"
    if (p / "config.json").is_file():
        return p
    raise FileNotFoundError(f"找不到 X-VLA checkpoint（需要 config.json）: {path}")


def patch_domain_id(preprocessor, domain_id: int | None) -> None:
    if domain_id is None:
        return
    for step in preprocessor.steps:
        if isinstance(step, XVLAAddDomainIdProcessorStep):
            step.domain_id = int(domain_id)
            logging.info(f"已覆盖 domain_id={domain_id}")
            return
    logging.warning("未找到 XVLAAddDomainIdProcessorStep，domain_id 覆盖未生效")


def load_policy_and_processors(policy_path: str, device: str, dtype: str, domain_id: int | None):
    pdir = resolve_policy_dir(policy_path)
    cfg = PreTrainedConfig.from_pretrained(str(pdir))

    # 设备可用性兜底：checkpoint 里可能记录的是 cuda，但当前机器只有 CPU
    try:
        resolved = get_safe_torch_device(device)
    except ValueError:
        resolved = torch.device("cpu")
        logging.warning(f"请求的设备 {device!r} 不可用，回退到 cpu（会较慢）")
    cfg.device = str(resolved)
    cfg.dtype = dtype

    policy = XVLAPolicy.from_pretrained(str(pdir), config=cfg)
    policy.to(resolved)
    policy.eval()

    # checkpoint 里的 tokenizer_name="tokenizer" 是相对 artifact，框架不会解析，
    # 这里显式指向本地 tokenizer 目录（若存在）；同时强制 device_processor 用当前设备。
    overrides: dict[str, dict] = {"device_processor": {"device": str(resolved)}}
    tok_dir = pdir / "tokenizer"
    if tok_dir.is_dir():
        overrides["tokenizer_processor"] = {"tokenizer_name": str(tok_dir)}

    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(pdir),
        preprocessor_overrides=overrides,
    )
    patch_domain_id(preprocessor, domain_id)

    # delta checkpoint 的标志：后处理器里启用了 AbsoluteActionsProcessorStep
    is_delta = any(
        isinstance(step, AbsoluteActionsProcessorStep) and step.enabled for step in postprocessor.steps
    )
    # 预计算 chunk-delta checkpoint：预处理里有 ChunkDeltaNormStep
    is_chunk_delta = _chunk_delta is not None and any(
        isinstance(step, _chunk_delta.ChunkDeltaNormStep) for step in preprocessor.steps
    )
    if is_chunk_delta:
        mode_msg = "chunk_delta（数据集预计算 Δ，后处理反归一化并加回当前 state）"
    elif is_delta:
        mode_msg = "delta（模型预测偏差，后处理器自动加回当前 state）"
    else:
        mode_msg = "absolute（直接输出绝对位姿）"
    logging.info(f"[xvla_ee_infer] 动作模式: {mode_msg}")
    logging.info(f"模型加载完成: {pdir} (domain_id={'沿用 checkpoint' if domain_id is None else domain_id})")
    return policy, preprocessor, postprocessor, is_delta, is_chunk_delta


# ---------------------------------------------------------------------------
# 可选：IK（复用 xvla_lerobot_ex/so101_kin.py）
# ---------------------------------------------------------------------------
def build_ik_tracker(ik_config: str, kin_dir: str):
    import yaml

    sys.path.insert(0, str(Path(kin_dir).resolve()))
    from so101_kin import IKTracker, build_kinematics_from_cfg  # noqa: PLC0415

    cfg_path = Path(ik_config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    kin = build_kinematics_from_cfg(cfg.get("ee") or {}, base_dir=cfg_path.parent)
    if kin is None:
        raise ValueError(f"{ik_config} 里的 ee.enabled 不是 true，无法做 IK")
    logging.info(f"IK 已启用: {ik_config}（pose_format={kin.pose_format}）")
    return IKTracker(kin)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="X-VLA EE6D 推理/验证")
    parser.add_argument("--policy-path", required=True, help="训练输出目录或 .../pretrained_model")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="观测来源数据集（默认 delta 验证集）")
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--episode", type=int, default=0, help="观测用 episode 索引")
    parser.add_argument("--max-frames", type=int, default=300, help="最多运行帧数")
    parser.add_argument("--device", default="cuda", help="cuda / cuda:1 / cpu")
    parser.add_argument("--dtype", default="bfloat16", help="bfloat16 / float32")
    parser.add_argument("--domain-id", type=int, default=None, help="覆盖 checkpoint 里的 domain_id")
    parser.add_argument("--print-first", type=int, default=5, help="打印前 N 帧")
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="覆盖执行步数（越小重规划越频繁，可抑制动作块开环漂移）",
    )
    parser.add_argument(
        "--expected-mode",
        choices=["auto", "absolute", "delta", "chunk_delta"],
        default="auto",
        help="校验 checkpoint 动作模式；与自动识别结果不一致时直接报错（默认 auto）",
    )
    # 推理输出
    parser.add_argument("--dump-json", default=None, help="把每步绝对 EE / 夹爪（可选关节）导出到该 JSON")
    parser.add_argument("--ik-config", default=None, help="含 ee: 段的 yaml（如 my_infer/infer_config.yaml），启用 IK")
    parser.add_argument("--kin-dir", default=DEFAULT_KIN_DIR, help="so101_kin.py 所在目录")
    args = parser.parse_args()

    register_third_party_plugins()
    init_logging()

    policy, preprocessor, postprocessor, is_delta, is_chunk_delta = load_policy_and_processors(
        args.policy_path, args.device, args.dtype, args.domain_id
    )
    detected_mode = "chunk_delta" if is_chunk_delta else ("delta" if is_delta else "absolute")
    state_normalized = bool(
        is_chunk_delta and any(getattr(step, "normalize_state", False) for step in preprocessor.steps)
    )
    if state_normalized:
        logging.info(
            "[xvla_ee_infer] state normalization: ON"
            "（模型输入 state 已 z-score；后处理用原始 state 还原绝对位姿）"
        )
    if args.expected_mode != "auto" and args.expected_mode != detected_mode:
        raise SystemExit(
            f"checkpoint 实际动作模式为 {detected_mode!r}，"
            f"但 --expected-mode={args.expected_mode!r}。\n"
            "请确认使用的是对应的训练脚本产物：\n"
            "  run_xvla_train_ee.sh            -> absolute\n"
            "  run_xvla_train_ee_delta.sh      -> delta\n"
            "  run_xvla_train_ee_chunk_delta.sh-> chunk_delta"
        )
    if args.n_action_steps:
        policy.config.n_action_steps = int(args.n_action_steps)
        policy.reset()
        logging.info(
            f"覆盖 n_action_steps={args.n_action_steps}（每 {args.n_action_steps} 帧重规划一次，可抑制开环漂移）"
        )

    # 真实动作维度（数据集侧，10 维）；模型侧 ee6d 输出 20 维
    action_ft = (policy.config.output_features or {}).get(ACTION)
    real_dim = int(np.prod(action_ft.shape)) if action_ft is not None else 10

    dataset = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        root=args.dataset_root,
        episodes=[args.episode],
    )
    n = min(len(dataset), args.max_frames)
    logging.info(
        f"观测 episode={args.episode}: {len(dataset)} 帧，运行前 {n} 帧；"
        f"动作维度: 数据集 {real_dim} / 模型 {policy.model.dim_action}"
    )

    ik_tracker = build_ik_tracker(args.ik_config, args.kin_dir) if args.ik_config else None
    has_gt = ACTION in dataset.meta.features
    delta_ds = is_delta_dataset(dataset) or is_chunk_delta_dataset(dataset)
    if has_gt and delta_ds:
        logging.info("验证集为 delta 数据集：GT 会先加回 observation.state 再与绝对动作比较")

    policy.reset()
    pos_errs, rot_errs, grip_errs, grip_accs = [], [], [], []
    infer_calls = 0
    ee_actions: list[list[float]] = []
    joint_actions: list[list[float]] = []
    ik_errors = []

    for i in range(n):
        item = dataset[i]
        obs = {OBS_STATE: item[OBS_STATE], "task": item["task"]}
        for key in dataset.meta.camera_keys:
            obs[key] = item[key]

        batch = preprocessor(obs)
        queue_before = len(policy._queues[ACTION])
        with torch.inference_mode():
            action = policy.select_action(batch)
        if queue_before == 0:
            infer_calls += 1
        action = postprocessor(action)

        # ee6d 后处理返回 20 维（单臂 10 + 补零 10），裁到真实维度
        pred = action.detach().to("cpu").to(torch.float32).reshape(-1).numpy()[:real_dim]
        ee_actions.append([float(x) for x in pred])

        # 可选：IK -> 关节命令（用数据集里的实测关节做首帧种子）
        if ik_tracker is not None:
            measured = item.get("observation.state.joint")
            measured = measured.numpy() if isinstance(measured, torch.Tensor) else None
            q, info = ik_tracker.step(pred, measured)
            joint_actions.append([float(x) for x in q])
            ik_errors.append(float(info["pos_err"]))

        if has_gt:
            gt = item[ACTION].detach().to("cpu").to(torch.float32).reshape(-1).numpy()[:real_dim]
            if delta_ds:
                # 数据集里存的是 delta，先还原成绝对位姿再比较（gripper 维本就绝对）
                state = item[OBS_STATE].detach().to("cpu").to(torch.float32).reshape(-1).numpy()
                gt = gt.copy()
                gt[: real_dim - 1] += state[: real_dim - 1]
            pos_errs.append(float(np.linalg.norm(pred[:3] - gt[:3]) * 1000.0))  # mm
            rot_errs.append(rotation_error_deg(pred[3:9], gt[3:9]))  # deg
            grip_errs.append(abs(float(pred[9] - gt[9])))
            grip_accs.append(float((pred[9] > 0.5) == (gt[9] > 0.5)))
            if i < args.print_first:
                logging.info(
                    f"[{i:04d}] pos_err={pos_errs[-1]:7.2f}mm rot_err={rot_errs[-1]:6.2f}deg "
                    f"grip pred={pred[9]:.3f} gt={gt[9]:.3f}"
                )
        elif i < args.print_first:
            logging.info(f"[{i:04d}] ee={[round(float(x), 4) for x in pred[:3]]} gripper={pred[9]:.3f}")

    # ---- 推断结果导出 ----
    if args.dump_json:
        payload = {
            "policy_path": str(resolve_policy_dir(args.policy_path)),
            "action_mode": "chunk_delta" if is_chunk_delta else ("delta" if is_delta else "absolute"),
            "state_normalized": state_normalized,
            "episode": args.episode,
            "num_frames": n,
            "action_dim": real_dim,
            "ee_actions": ee_actions,
            "joint_actions": joint_actions,
            "notes": {
                "ee_layout": ["x_m", "y_m", "z_m", "rot6d.R00", "rot6d.R10", "rot6d.R20",
                              "rot6d.R01", "rot6d.R11", "rot6d.R21", "gripper_norm"],
                "joint_values": "motor units (deg for SO-101); empty unless --ik-config is set",
            },
        }
        Path(args.dump_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_json).write_text(json.dumps(payload, indent=2))
        logging.info(f"推理结果已导出: {args.dump_json}（{n} 帧）")

    # ---- 汇总 ----
    ee_arr = np.asarray(ee_actions)
    logging.info("=" * 70)
    logging.info(f"运行帧数           : {n}")
    logging.info(f"完整模型推理次数   : {infer_calls}（每 {policy.config.n_action_steps} 帧重规划一次）")
    logging.info(f"预测位置范围 (m)   : {np.round(ee_arr[:, :3].min(axis=0), 4)} ~ {np.round(ee_arr[:, :3].max(axis=0), 4)}")
    logging.info(f"预测夹爪范围       : {ee_arr[:, 9].min():.3f} ~ {ee_arr[:, 9].max():.3f}")

    if pos_errs:
        def stat(values: list[float]) -> str:
            arr = np.asarray(values, dtype=np.float64)
            return f"mean={arr.mean():.4f} median={np.median(arr):.4f} p90={np.percentile(arr, 90):.4f}"

        logging.info(f"位置误差 (mm)      : {stat(pos_errs)}")
        logging.info(f"旋转误差 (deg)     : {stat(rot_errs)}")
        logging.info(f"夹爪绝对误差       : {stat(grip_errs)}")
        logging.info(f"夹爪开合二值准确率 : {np.mean(grip_accs) * 100:.2f}%")
    if ik_errors:
        logging.info(f"IK 位置残差 (mm)   : mean={np.mean(ik_errors) * 1000:.3f} max={np.max(ik_errors) * 1000:.3f}")
    logging.info("=" * 70)


if __name__ == "__main__":
    main()
