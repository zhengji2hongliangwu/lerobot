"""探针：fibo 失败帧上，numpy 尽力解 vs 保持旧命令。

直接用 FiboIKTracker.step() 跑一遍 bench 同款配置，
把失败帧上实际返回的 q（保持旧命令）和 numpy 同限位尽力解对比。
回答的问题是：如果 FiboIKTracker 失败时回退 numpy 而不是保持旧命令，
那 10 帧的最大误差从 96mm 压到多少 mm？

用法：
    cd c:\\fibo\\so101\\lerobot_flow\\infer
    & "C:\\Users\\nobod\\miniconda3\\envs\\lerobot\\python.exe" probe_fallback.py 2>$null
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent          # infer/bench
REPO_ROOT = HERE.parent.parent                  # lerobot_flow（so101_kin.py / outputs）
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE.parent))            # infer（fibo_ik.py）

from so101_kin import build_kinematics_from_cfg, SO101Kinematics  # noqa: E402
from fibo_ik import FiboIKTracker, _relaxed_urdf  # noqa: E402

DEFAULT_DATASET_ROOT = REPO_ROOT / "outputs" / "datasets" / "pickup_put_eval_trimmed_ee_rot6d"
DEFAULT_DATASET_REPO_ID = "local/pickup_put_eval_ee_rot6d"


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def residuals(kin, q_motor, target_pose):
    p_t, R_t = kin.decode_pose(target_pose)
    p, R = kin.fk(q_motor)
    pos = float(np.linalg.norm(p - p_t))
    rot = float(
        np.linalg.norm(
            0.5
            * (np.cross(R[:, 0], R_t[:, 0]) + np.cross(R[:, 1], R_t[:, 1]) + np.cross(R[:, 2], R_t[:, 2]))
        )
    )
    return pos, rot


def main():
    cfg_path = (HERE.parent / "configs" / "infer_ee_absolute.yaml").resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ee_cfg = cfg.get("ee") or {}
    kin = build_kinematics_from_cfg(ee_cfg, base_dir=cfg_path.parent)
    assert kin is not None

    # 同一份放宽 URDF + margin=0（和 fibo 一致）
    padded = _relaxed_urdf(kin.urdf_path, 5.0)
    ik_cfg = dict(ee_cfg.get("ik") or {})
    ik_cfg["limit_margin_deg"] = 0.0
    ik_cfg["use_limits"] = True
    ik_cfg["tol_pos"] = 5e-4
    ik_cfg["tol_rot"] = 5e-3
    kin_np = SO101Kinematics(
        padded,
        ee_cfg["joints"],
        base_link=ee_cfg.get("base_link", "base"),
        end_effector_link=ee_cfg.get("end_effector_link", "jaw"),
        pose_format=ee_cfg.get("pose_format", "xyz_rot6d"),
        quat_order=ee_cfg.get("quat_order", "xyzw"),
        joint_unit=ee_cfg.get("joint_unit", "deg"),
        tool_xyz=ee_cfg.get("tool_xyz", (0.0, 0.0, 0.0)),
        tool_rpy=ee_cfg.get("tool_rpy", (0.0, 0.0, 0.0)),
        gripper=ee_cfg.get("gripper"),
        ik_cfg=ik_cfg,
    )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import ACTION, OBS_STATE

    dataset = LeRobotDataset(repo_id=DEFAULT_DATASET_REPO_ID, root=DEFAULT_DATASET_ROOT, episodes=[0])
    key = ACTION if ACTION in dataset.meta.features else OBS_STATE
    targets = [to_np(dataset[i][key]) for i in range(len(dataset))]
    print(f"数据集: {len(targets)} 帧")

    clamp = dict(deadband_deg=0.0, max_step_deg=0.0)
    fibo = FiboIKTracker(kin, backend="auto", attempts=3, limit_pad_deg=5.0, timeout=0.05, **clamp)

    # 正常跑一遍 bench 同款配置
    fibo.reset()
    records = []
    for i, t in enumerate(targets):
        q_fb, info_fb = fibo.step(t, None)  # None → 走 q_cmd 热启动（首帧是零向量）
        pos_fb, rot_fb = residuals(kin, q_fb, t)
        fail = (info_fb["pos_err"] > 5e-3)  # 宽松判定：如果误差太大就是失败
        records.append((i, t, q_fb.copy(), pos_fb, rot_fb, fibo.fail_count, fail))

    # 找失败帧
    fail_idxs = []
    for i, tgt, q_fb, pos_fb, rot_fb, fc, fail in records:
        # 更精确：真正的 FiboError 帧会有 pos > 50mm（保持旧命令）
        if pos_fb > 0.050:
            fail_idxs.append((i, tgt, q_fb, pos_fb, rot_fb))

    print(f"\nFiboError 帧（pos > 50mm）: {len(fail_idxs)} 个（fail_count={fibo.fail_count}）")

    print(f"{'idx':>4}{'pos_hold_mm':>12}{'rot_hold_deg':>14}{'pos_np_mm':>12}{'rot_np_deg':>14}"
          f"{'倍率pos':>10}")
    print("-" * 65)
    pos_hold = []
    pos_np = []
    for idx, tgt, q_fb, pos_fb, rot_fb in fail_idxs:
        # numpy 同限位尽力解（seed 用零向量，和 fibo 首帧一致；之后用 q_cmd 热启动）
        seed_np = np.zeros(len(kin_np.motor_names), dtype=np.float64)
        q_np, info_np = kin_np.ik(tgt, seed_motor=seed_np)
        q_np_full = np.asarray(kin_np._full_vector(q_np), dtype=np.float64)
        pos_np_i, rot_np_i = residuals(kin_np, q_np_full, tgt)
        pos_hold.append(pos_fb)
        pos_np.append(pos_np_i)
        ratio = pos_fb / max(pos_np_i, 1e-9)
        print(f"{idx:>4}{pos_fb*1e3:>12.2f}{np.degrees(rot_fb):>14.1f}{pos_np_i*1e3:>12.3f}{np.degrees(rot_np_i):>14.3f}{ratio:>10.1f}x")

    pos_hold = np.array(pos_hold) if pos_hold else np.array([0.0])
    pos_np = np.array(pos_np) if pos_np else np.array([0.0])
    print(f"\n--- 汇总 ---")
    print(f"fibo 保持旧命令: mean={pos_hold.mean()*1e3:.2f}mm  max={pos_hold.max()*1e3:.2f}mm")
    print(f"numpy 尽力解   : mean={pos_np.mean()*1e3:.3f}mm  max={pos_np.max()*1e3:.3f}mm")
    print(f"倍率           : mean={(pos_hold / np.maximum(pos_np, 1e-9)).mean():.1f}x")
    print(f"\n结论: FiboError 帧上保持旧命令的误差平均是 numpy 尽力解的 "
          f"{(pos_hold / np.maximum(pos_np, 1e-9)).mean():.1f} 倍，最大 {(pos_hold.max()/max(pos_np.max(),1e-9)):.0f} 倍。")
    print(f"修复建议: FiboIKTracker.step 中 FiboError 时改为回退 numpy IK（同一份放宽 URDF、同一 seed）。")


if __name__ == "__main__":
    main()
