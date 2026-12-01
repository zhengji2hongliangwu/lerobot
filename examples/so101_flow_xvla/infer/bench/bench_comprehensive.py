"""全面对比 numpy IK vs fibo_motion 多种 IK 配置。

测试维度：
- 速度：单帧耗时 mean / p95 / max
- 精度：位置残差 mean / p95 / max (mm)、姿态残差 mean (deg)
- 平滑度：|Δq| / |Δ²q| / 方向反转次数（越少越平滑，抖动越小）
- 抖动专项：**静止保持测试** —— 把目标固定不动跑 100 帧，统计关节输出的
  方差 / 峰峰值（理想后端输出恒定关节角，方差=0）
- 轨迹偏差：fibo 与 numpy 在同一目标流下的关节角偏差

用法：
    cd C:\\fibo\\so101\\lerobot_flow\\infer
    python bench/bench_comprehensive.py --frames 265 --timeout 0.05 --deadband 0.0 --max-step 0.0
    # 跑完自动生成 report_ik.md / report_ik.html
"""

from __future__ import annotations

import argparse
import json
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
from fibo_ik import FiboIKTracker  # noqa: E402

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
    """正常轨迹测试：逐帧解 IK，记录速度/精度/平滑度。"""
    arm_idx = tracker.kin.arm_idx
    qs, times, pos_errs, rot_errs = [], [], [], []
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
        "fail_count": getattr(tracker, "fail_count", 0),
    }


def run_stationary_test(tracker, target, kin, n_frames: int = 100, noise_deg: float = 0.3):
    """静止保持测试：同一目标 + seed 注入电机测量噪声（±noise_deg），看输出方差。

    真实机器人每帧读到的电机角有 ±0.2~0.5° 的测量噪声；
    好的后端对这种小扰动不敏感——seed 变一点点，解几乎不变。
    差的后端（比如纯 TRAC-IK 在某些姿态下有多个解）会跳到另一个分支，关节角突变数度。
    """
    arm_idx = kin.arm_idx
    rng = np.random.default_rng(42)
    tracker.step(target, None)
    tracker.reset()
    qs = []
    for _ in range(n_frames):
        # 模拟真实测量噪声：上一帧命令 + 高斯扰动
        noisy_measured = tracker.q_cmd.copy() if tracker.q_cmd is not None else np.zeros(len(kin.motor_names))
        noisy_measured[arm_idx] += rng.normal(0, noise_deg, size=arm_idx.size)
        q, _ = tracker.step(target, noisy_measured, force_seed_from_measured=True)
        qs.append(q[arm_idx].copy())
    qs = np.asarray(qs)
    return {
        "jitter_std": float(np.mean(np.std(qs, axis=0))),
        "jitter_peak": float(np.mean(np.ptp(qs, axis=0))),
        "jitter_max_joint": float(np.max(np.ptp(qs, axis=0))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="numpy vs fibo_motion 全面 IK 对比")
    parser.add_argument("--config", default="infer_ee_absolute.yaml")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, default=265)
    parser.add_argument("--timeout", type=float, default=0.05)
    parser.add_argument("--deadband", type=float, default=0.0, help="IKTracker deadband_deg")
    parser.add_argument("--max-step", type=float, default=0.0, help="IKTracker max_step_deg")
    parser.add_argument("--no-pad", action="store_true", help="不放宽 URDF 限位")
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

    clamp = {"deadband_deg": args.deadband, "max_step_deg": args.max_step}
    pad = 0.0 if args.no_pad else 5.0

    # ---- 构建测试矩阵 ----
    runs: dict[str, object] = {}

    # 基线：numpy IK
    runs["numpy"] = IKTracker(kin, **clamp)

    # fibo 配置矩阵
    fibo_configs: list[dict] = []

    # AUTO 后端（内部 MS-DLS 热启动 + TRAC-IK 兜底）——最推荐的日常模式
    fibo_configs += [
        dict(backend="auto", use_analytic=False, attempts=10,  timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="auto", use_analytic=True,  attempts=10,  timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="auto", use_analytic=False, attempts=3,   timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="auto", use_analytic=False, attempts=20,  timeout=args.timeout, limit_pad_deg=pad, **clamp),
    ]

    # TRAC-IK 后端（纯数值，不同 solve_type）
    fibo_configs += [
        dict(backend="trac_ik", solve_type=0, timeout=args.timeout, limit_pad_deg=pad, **clamp),  # Speed
        dict(backend="trac_ik", solve_type=1, timeout=args.timeout, limit_pad_deg=pad, **clamp),  # Distance
        dict(backend="trac_ik", solve_type=2, timeout=args.timeout, limit_pad_deg=pad, **clamp),  # Manip1
    ]

    # MS-DLS 后端（伺服/随动最快）
    fibo_configs += [
        dict(backend="msdls", attempts=3,  timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="msdls", attempts=10, timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="msdls", attempts=30, timeout=args.timeout, limit_pad_deg=pad, **clamp),
        dict(backend="msdls", attempts=10, timeout=args.timeout, limit_pad_deg=pad, position_only=True, **clamp),
    ]

    for fc in fibo_configs:
        try:
            tr = FiboIKTracker(kin, **fc)
            runs[tr.name] = tr
        except Exception as e:
            print(f"[skip] fibo config {fc}: {e}")

    # ---- 正常轨迹测试 ----
    results: dict[str, dict] = {}
    for name, tr in runs.items():
        print(f"  测试 {name} ...", end=" ", flush=True)
        try:
            results[name] = run_tracker(tr, targets, seeds)
            print("OK")
        except Exception as e:
            print(f"FAIL: {e}")

    # ---- 静止保持测试（用目标流中的第一个目标）----
    stationary_results: dict[str, dict] = {}
    stat_target = targets[0]
    for name, tr in runs.items():
        print(f"  静止测试 {name} ...", end=" ", flush=True)
        try:
            stationary_results[name] = run_stationary_test(tr, stat_target, kin, n_frames=100, noise_deg=0.3)
            print("OK")
        except Exception as e:
            print(f"FAIL: {e}")

    # ---- 输出 ----
    _print_table(results, stationary_results)

    # ---- 保存 JSON + 生成 Markdown 报告 ----
    out_dir = HERE.parent / "reports"
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    json_path = out_dir / f"bench_ik_{ts}.json"
    # q arrays 太大，不存
    serializable = {}
    for name, r in results.items():
        serializable[name] = {k: v for k, v in r.items() if k != "q"}
        serializable[name]["stationary"] = stationary_results.get(name, {})
    json_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nJSON → {json_path}")

    # 生成 Markdown 报告
    md_path = out_dir / f"report_ik_{ts}.md"
    md = _make_markdown_report(results, stationary_results, args, kin)
    md_path.write_text(md, encoding="utf-8")
    print(f"MD   → {md_path}")

    # 生成简易 HTML 报告
    html_path = out_dir / f"report_ik_{ts}.html"
    html = _make_html_report(results, stationary_results, args, kin)
    html_path.write_text(html, encoding="utf-8")
    print(f"HTML → {html_path}")


def _print_table(results, stat):
    base_ms = results["numpy"]["ms_mean"]
    print(f"\n{'='*140}")
    print(f"{'后端':<28}{'耗时ms':>8}{'p95':>7}{'位置mm':>8}{'p95':>7}{'姿态°':>7}"
          f"{'|Δq|°':>8}{'p95Δq':>7}{'|Δ²q|°':>9}{'反转':>6}{'方差°':>8}{'峰峰°':>8}{'fail':>6}{'加速':>7}")
    print("-" * 140)
    for name, r in results.items():
        s = stat.get(name, {})
        print(
            f"{name:<28}{r['ms_mean']:>8.3f}{r['ms_p95']:>7.3f}"
            f"{r['pos_mean']:>8.3f}{r['pos_p95']:>7.3f}{r['rot_mean']:>7.2f}"
            f"{r['dq_mean']:>8.3f}{r['dq_p95']:>7.3f}{r['ddq_mean']:>9.3f}"
            f"{r['flips']:>6d}"
            f"{s.get('jitter_std', 0):>8.4f}{s.get('jitter_peak', 0):>8.4f}"
            f"{r['fail_count']:>6d}{base_ms / r['ms_mean']:>7.2f}x"
        )
    print(f"{'='*140}")


def _make_markdown_report(results, stationary, args, kin) -> str:
    base_ms = results["numpy"]["ms_mean"]
    total = args.frames
    # 过滤掉失败率 >50% 的配置（fail_count/total > 0.5），它们的数值全是假象
    valid = {n: r for n, r in results.items() if n == "numpy" or r["fail_count"] / total <= 0.5}
    invalid = {n: r for n, r in results.items() if n != "numpy" and r["fail_count"] / total > 0.5}

    lines = [
        f"# IK 后端对比报告",
        f"",
        f"- 数据集: `{args.dataset_repo_id}` episode={args.episode} ({args.frames} 帧)",
        f"- URDF: `{kin.urdf_path.name}`",
        f"- 关节: {list(kin.motor_names)} ({kin.arm_idx.size} 臂关节)",
        f"- timeout={args.timeout}s  deadband={args.deadband}°  max_step={args.max_step}°  limit_pad={0.0 if args.no_pad else 5.0}°",
        f"- 静止测试: 100 帧同目标 + seed 注入 ±0.3° 高斯噪声",
        f"- 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
    ]
    if invalid:
        lines += [
            f"> ⚠️ **排除配置**：以下 {len(invalid)} 个配置在 >50% 的帧上无解，",
            f"> 输出恒为上一帧命令，因此速度/平滑度/方差数字全是假象，已从排名中剔除：",
        ]
        for n, r in invalid.items():
            lines.append(f"> - `{n}` — fail={r['fail_count']}/{total}")
        lines.append(f"")

    lines += [f"## 一、有效配置汇总表", f"",
        f"| 后端 | 耗时ms | p95 | 位置mm | 位置p95 | 姿态° | \\|Δq\\|° | \\|Δ²q\\|° | 反转 | 静止方差° | 静止峰峰° | fail | 加速 |",
        f"|------|-------:|----:|-------:|-------:|------:|--------:|----------:|-----:|----------:|----------:|-----:|-----:|",
    ]
    for name, r in results.items():
        s = stationary.get(name, {})
        lines.append(
            f"| `{name}` | {r['ms_mean']:.3f} | {r['ms_p95']:.3f} | {r['pos_mean']:.3f} | {r['pos_p95']:.3f} | {r['rot_mean']:.2f} "
            f"| {r['dq_mean']:.3f} | {r['ddq_mean']:.3f} | {r['flips']} "
            f"| {s.get('jitter_std', 0):.4f} | {s.get('jitter_peak', 0):.4f} "
            f"| {r['fail_count']} | {base_ms / r['ms_mean']:.1f}x |"
        )

    # 分析
    lines += [
        f"",
        f"## 二、分析",
        f"",
        f"### 2.1 速度排名（mean ms）",
        f"",
    ]
    speed_sorted = sorted(valid.items(), key=lambda kv: kv[1]["ms_mean"])
    for i, (name, r) in enumerate(speed_sorted, 1):
        lines.append(f"{i}. **`{name}`** — {r['ms_mean']:.3f} ms ({base_ms / r['ms_mean']:.1f}x 于 numpy)")

    lines += [f"", f"### 2.2 精度排名（位置误差 mm）", f""]
    acc_sorted = sorted(valid.items(), key=lambda kv: kv[1]["pos_mean"])
    for i, (name, r) in enumerate(acc_sorted, 1):
        lines.append(f"{i}. **`{name}`** — pos={r['pos_mean']:.3f} mm  rot={r['rot_mean']:.2f}°")

    lines += [f"", f"### 2.3 平滑度排名（|Δ²q|，越小越平滑）", f""]
    smooth_sorted = sorted(valid.items(), key=lambda kv: kv[1]["ddq_mean"])
    for i, (name, r) in enumerate(smooth_sorted, 1):
        lines.append(f"{i}. **`{name}`** — |Δ²q|={r['ddq_mean']:.4f}°  反转={r['flips']}")

    lines += [f"", f"### 2.4 抖动抑制排名（静止保持方差，越小越稳）", f""]
    jitter_sorted = sorted(
        [(n, r, stationary.get(n, {})) for n, r in valid.items()],
        key=lambda x: x[2].get("jitter_std", 1e9),
    )
    for i, (name, r, s) in enumerate(jitter_sorted, 1):
        lines.append(f"{i}. **`{name}`** — 方差={s.get('jitter_std', 'N/A')}°  峰峰={s.get('jitter_peak', 'N/A')}°")

    # 结论
    best_speed = speed_sorted[0]
    best_acc = acc_sorted[0]
    best_smooth = smooth_sorted[0]
    best_jitter = jitter_sorted[0]
    lines += [
        f"",
        f"## 三、结论与建议",
        f"",
        f"| 维度 | 最优配置 | 数值 |",
        f"|------|---------|------|",
        f"| 速度最快 | `{best_speed[0]}` | {best_speed[1]['ms_mean']:.3f} ms ({base_ms / best_speed[1]['ms_mean']:.1f}x) |",
        f"| 精度最高 | `{best_acc[0]}` | pos={best_acc[1]['pos_mean']:.3f} mm |",
        f"| 运动最平滑 | `{best_smooth[0]}` | \\|Δ²q\\|={best_smooth[1]['ddq_mean']:.4f}° |",
        f"| 静止不抖 | `{best_jitter[0]}` | 方差={best_jitter[2].get('jitter_std', '?')}° |",
        f"",
        f"### 实践建议",
        f"",
        f"- **日常推理（默认推荐）**：`backend='auto'` + `limit_pad_deg=5`。AUTO 后端内部会先跑 MS-DLS 热启动（微秒级），",
        f"  失败自动回退 TRAC-IK。实测比纯 TRAC-IK 更快且成功率不下降。",
        f"- **对末端朝向不敏感的任务**：可加 `position_only=True`，姿态自由后解空间更大，几乎不会无解，",
        f"  速度再快一截，但夹爪朝向会漂。",
        f"- **追求极致平滑**：保持 seed=上一帧命令 + 合理的 deadband / max_step 即可，后端差异在",
        f"  「静止保持」场景下主要取决于 IK 内部迭代随机性。",
        f"- **use_analytic** 对 SO101（6 自由度）基本无用——SO101 不是五轴构型，解析解模型不触发。",
    ]
    return "\n".join(lines)


def _make_html_report(results, stationary, args, kin) -> str:
    base_ms = results["numpy"]["ms_mean"]

    def _row(name, r, s):
        return (
            f"<tr><td><code>{name}</code></td>"
            f"<td>{r['ms_mean']:.3f}</td><td>{r['ms_p95']:.3f}</td>"
            f"<td>{r['pos_mean']:.3f}</td><td>{r['pos_p95']:.3f}</td><td>{r['rot_mean']:.2f}</td>"
            f"<td>{r['dq_mean']:.3f}</td><td>{r['ddq_mean']:.4f}</td><td>{r['flips']}</td>"
            f"<td>{s.get('jitter_std', '—')}</td><td>{s.get('jitter_peak', '—')}</td>"
            f"<td>{r['fail_count']}</td>"
            f"<td class='speed'>{base_ms / r['ms_mean']:.1f}x</td></tr>"
        )

    rows = "".join(_row(n, r, stationary.get(n, {})) for n, r in results.items())
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>IK 后端对比报告</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
       max-width: 1200px; margin: 40px auto; padding: 0 20px; color: #222; }}
h1 {{ border-bottom: 3px solid #333; padding-bottom: 10px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #f4f4f4; position: sticky; top: 0; }}
tr:hover {{ background: #f9f9f9; }}
td.speed {{ font-weight: bold; color: #0b7; }}
.meta {{ color: #666; font-size: 14px; line-height: 1.8; background: #f8f8f8;
         padding: 15px 20px; border-radius: 6px; margin: 15px 0; }}
.note {{ background: #eef; border-left: 4px solid #35d; padding: 12px 18px; margin: 20px 0; }}
</style>
</head>
<body>
<h1>IK 后端对比报告</h1>
<div class="meta">
  <b>数据集</b>: {args.dataset_repo_id} episode={args.episode} ({args.frames} 帧)<br>
  <b>URDF</b>: {kin.urdf_path.name} | <b>timeout</b>={args.timeout}s |
  <b>deadband</b>={args.deadband}° | <b>max_step</b>={args.max_step}°<br>
  <b>生成时间</b>: {time.strftime('%Y-%m-%d %H:%M:%S')}
</div>
<table>
<thead><tr>
  <th>后端</th><th>耗时ms</th><th>p95</th><th>位置mm</th><th>位置p95</th><th>姿态°</th>
  <th>|Δq|°</th><th>|Δ²q|°</th><th>反转</th><th>静止方差°</th><th>静止峰峰°</th>
  <th>fail</th><th>加速</th>
</tr></thead>
<tbody>{rows}</tbody>
</table>
<div class="note">
  <p><b>列说明：</b> |Δq|=单帧关节变化量均值，|Δ²q|=关节加速度均值（越小越平滑），
  反转=关节方向反转次数（抖动指标），静止方差=100 帧同目标下关节角输出标准差（越小越不抖）。</p>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    main()
