"""对比 numpy IK（so101_kin）与 fibo_motion IK 的速度 / 精度 / 平滑度。

数据源用验证集里的绝对末端位姿（与模型输出同构的 10 维向量），
逐帧喂给两个后端，统计：
  - 单帧耗时（mean / p95 / max）
  - 位置残差（mm）、姿态残差（deg）
  - 关节平滑度：mean|Δq|、mean|Δ²q|、max|Δq|、方向反转次数

用法::

    cd C:\\fibo\\so101\\lerobot_flow\\infer
    python bench/bench_ik.py --config infer_ee_absolute.yaml
    python bench/bench_ik.py --frames 265 --timeout 0.02
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent          # infer/bench
REPO_ROOT = HERE.parent.parent                  # lerobot_flow（so101_kin.py / outputs）
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE.parent))            # infer（fibo_ik.py）

from so101_kin import IKTracker, build_kinematics_from_cfg  # noqa: E402

DEFAULT_DATASET_ROOT = REPO_ROOT / "outputs" / "datasets" / "pickup_put_eval_trimmed_ee_rot6d"
DEFAULT_DATASET_REPO_ID = "local/pickup_put_eval_ee_rot6d"


def to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def load_targets(dataset, frames: int):
    from lerobot.utils.constants import ACTION, OBS_STATE

    key = ACTION
    if len(dataset.meta.features) and ACTION not in dataset.meta.features:
        key = OBS_STATE
    targets, seeds = [], []
    n = min(len(dataset), frames)
    for i in range(n):
        item = dataset[i]
        targets.append(to_np(item[key]))
        seeds.append(to_np(item["observation.state.joint"]) if "observation.state.joint" in item else None)
    return targets, seeds


def run_tracker(tracker, targets, seeds, warmup: int = 5):
    arm_idx = tracker.kin.arm_idx
    qs, times, pos_errs, rot_errs = [], [], [], []
    # 预热（不计时）
    for i in range(min(warmup, len(targets))):
        tracker.step(targets[i], seeds[i])
    tracker.reset()
    if hasattr(tracker, "fail_count"):
        tracker.fail_count = 0

    for i, tgt in enumerate(targets):
        t0 = time.perf_counter()
        q, info = tracker.step(tgt, seeds[i] if i == 0 else None)
        times.append((time.perf_counter() - t0) * 1e3)
        qs.append(q[arm_idx].copy())
        pos_errs.append(info["pos_err"] * 1e3)
        rot_errs.append(np.degrees(info["rot_err"]))

    qs = np.asarray(qs)
    dq = np.diff(qs, axis=0)
    ddq = np.diff(dq, axis=0)
    flips = int(np.sum(np.abs(np.diff(np.sign(dq), axis=0)) > 0))
    return {
        "q": qs,
        "ms_mean": float(np.mean(times)),
        "ms_p95": float(np.percentile(times, 95)),
        "ms_max": float(np.max(times)),
        "pos_mean": float(np.mean(pos_errs)),
        "pos_p95": float(np.percentile(pos_errs, 95)),
        "pos_max": float(np.max(pos_errs)),
        "rot_mean": float(np.mean(rot_errs)),
        "dq_mean": float(np.mean(np.abs(dq))),
        "dq_p95": float(np.percentile(np.abs(dq), 95)),
        "dq_max": float(np.max(np.abs(dq))),
        "ddq_mean": float(np.mean(np.abs(ddq))),
        "flips": flips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="numpy IK vs fibo_motion IK 对比")
    parser.add_argument("--config", default="infer_ee_absolute.yaml")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, default=265)
    parser.add_argument("--timeout", type=float, default=0.02, help="fibo_motion IK 超时（秒）")
    parser.add_argument("--include-6d", action="store_true", help="额外跑 5 自由度近似（position_only）")
    parser.add_argument("--no-clamp", action="store_true", help="关闭单帧增量限幅/死区，只看 IK 本身的精度")
    parser.add_argument("--pad", type=float, default=None,
                        help="fibo 限位放宽度数；默认取配置 ee.fibo_ik.limit_pad_deg，没有则 5")
    args = parser.parse_args()

    cfg_path = (HERE.parent / "configs" / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    kin = build_kinematics_from_cfg(cfg.get("ee") or {}, base_dir=cfg_path.parent)
    if kin is None:
        raise SystemExit("配置里的 ee.enabled 不是 true")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        root=args.dataset_root,
        episodes=[args.episode],
    )
    targets, seeds = load_targets(dataset, args.frames)
    print(f"数据: {args.dataset_root}  episode={args.episode}  {len(targets)} 帧")
    print(f"目标维度: {targets[0].shape[0]}  URDF: {kin.urdf_path.name}\n")

    from fibo_ik import FiboIKTracker

    clamp = {"deadband_deg": 0.0, "max_step_deg": 0.0} if args.no_clamp else {}
    # 限位放宽：默认跟配置保持一致（实机 URDF 的 fibo_ik.limit_pad_deg 通常是 0），
    # 命令行 --pad 可覆盖；老配置没有 fibo_ik 段时回落到 5°
    fibo_cfg = (cfg.get("ee") or {}).get("fibo_ik") or {}
    pad = float(args.pad) if args.pad is not None else float(fibo_cfg.get("limit_pad_deg", 5.0))
    runs = {"numpy": IKTracker(kin, **clamp)}
    runs["fibo-6d"] = FiboIKTracker(kin, timeout=args.timeout, limit_pad_deg=pad, **clamp)
    print(f"fibo 限位放宽: {pad:g}°\n")
    if args.include_6d:
        runs["fibo-5dof"] = FiboIKTracker(kin, timeout=args.timeout, limit_pad_deg=pad,
                                          position_only=True, **clamp)

    results = {name: run_tracker(tr, targets, seeds) for name, tr in runs.items()}

    base_ms = results["numpy"]["ms_mean"]
    header = f"{'后端':<10}{'耗时ms':>9}{'p95':>8}{'最大':>8}{'位置mm':>9}{'p95':>8}{'姿态°':>8}" \
             f"{'|Δq|°':>9}{'p95Δq':>8}{'maxΔq':>8}{'|Δ²q|°':>9}{'反转':>7}{'加速':>7}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(
            f"{name:<10}{r['ms_mean']:>9.3f}{r['ms_p95']:>8.3f}{r['ms_max']:>8.3f}"
            f"{r['pos_mean']:>9.3f}{r['pos_p95']:>8.3f}{r['rot_mean']:>8.2f}"
            f"{r['dq_mean']:>9.3f}{r['dq_p95']:>8.3f}{r['dq_max']:>8.3f}"
            f"{r['ddq_mean']:>9.3f}{r['flips']:>7d}{base_ms / r['ms_mean']:>7.2f}x"
        )

    for name, tr in runs.items():
        if hasattr(tr, "fail_count"):
            print(f"\n{name}: 6D 无解退化为位置优先 {getattr(tr, 'fallback_count', 0)} 次，"
                  f"完全无解 {tr.fail_count}/{len(targets)} 次")

    # 各后端关节轨迹与 numpy 的差异（同一目标流下）
    q_np = results["numpy"]["q"]
    for name in results:
        if name == "numpy":
            continue
        d = np.abs(results[name]["q"] - q_np)
        print(f"\n{name} 与 numpy 关节轨迹差异: mean={d.mean():.3f}°  p95={np.percentile(d, 95):.3f}°  max={d.max():.3f}°")


if __name__ == "__main__":
    main()
