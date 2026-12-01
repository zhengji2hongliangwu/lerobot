"""
LeRobot v3.0 数据集「机器人状态质量筛选」脚本 (第二步: 筛选, 通用版)
==========================================================================

职责
----
本脚本读取第一步 ``compute_state_features.py`` 生成的状态特征 JSON, 判定每个
episode 的状态数据是否存在 "越界 / 速度突跳 / 加速度过大 / 几乎静止不动 /
跟随误差大" 等问题, 汇总出每个 episode 的综合评级与 "是否适合端到端模型训练",
并写出状态质量报告 JSON。

因为本脚本只读特征文件、不重新读 parquet, 运行几乎是瞬时的 —— 想换一套判定阈值
时, 只需重跑本脚本即可。

通用性设计 (重点)
-----------------
旧版把 "状态越界 / 速度峰值过大 / 加速度过大 / 静止 / 跟随误差大" 的判定写成了
一套固定绝对阈值 (如速度峰值 300、加速度峰值 4000), 这些数值是针对 SO-101 某
个任务的量纲 + 动作幅度标定的, 换机器人 (关节数、单位、量程不同)、换任务
(动作快慢不同) 后就不准了。

通用版改为 **在同一数据集内部做相对比较**: 把 "多少算问题" 交给数据自己的分布决定。

    1. 对每个指标, 收集所有 episode 的取值, 计算中位数 median 与
       稳健标准差 sigma = 1.4826 * MAD (MAD = 中位绝对偏差);
    2. 计算稳健 z 分数 z = 偏离量 / sigma (方向见下), 衡量该 episode 离群多远;
    3. z >= Z_MINOR 记 "轻微", z >= Z_SEVERE 记 "严重"。

因为所有 episode 属于同一台机器人、同一任务族、同一单位与量纲, 相对比较天然不受
机器人/任务/单位影响 —— 换任何数据集都能自适应, 无需重新标定阈值。

只有 "特征文件读取失败" 这类硬错误保留绝对判定 (失败即异常)。

判定指标 (逐关节 + 整段, 见 ``build_checks``)
----------------------------------------------
    [关节] 状态下限偏低    : 偏低   state.min[j]      (该关节比别的 episode 压得更低)
    [关节] 状态上限偏高    : 偏高   state.max[j]      (该关节比别的 episode 推得更高)
    [关节] 整段行程过小    : 偏低   state.range[j]    (该关节几乎没动)
    [关节] 速度峰值过大    : 偏高   state.vel_max_abs[j] (指令突跳 / 录制裁断)
    [关节] 加速度峰值过大  : 偏高   state.acc_max_abs[j] (抖动 / 尖峰)
    整段几乎静止不动       : 偏高   motion.static_ratio
    整段运动量过小         : 偏低   motion.mean_norm
    指令跟随误差大         : 偏高   tracking.mean_overall (疑似扰动 / 标定问题 / 丢步)

方向含义: "偏高" = 越大越差, "偏低" = 越小越差。

分级 (见 ``episode_verdict_and_score``)
---------------------------------------
    bad      : 存在至少一个 "严重" 问题 => 不适合训练
    marginal : 只有 "轻微" 问题       => 可训练但建议复核
    good     : 无任何问题
    quality_score = 100 - 严重数*30 - 轻微数*10 (下限 0)

输入 / 输出 (默认)
------------------
    输入: <数据集根目录>/feature/states_feature.json
    输出: <数据集根目录>/feature/states_quality.json

用法
----
    python filter_state_features.py                      # 使用默认数据集
    python filter_state_features.py <数据集根目录>
    python filter_state_features.py --features <特征json> -o <质量json>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


# ==========================================================================
# 一、可调参数 (与机器人/任务无关)
# ==========================================================================
# 稳健 z 分数阈值: 只要某 episode 的指标偏离数据总体 "中位数" 达到几个稳健
# 标准差, 就记为问题。默认值不依赖任何机器人/关节数/单位, 换数据集无需修改。
Z_MINOR = 3.5             # z >= 3.5 => 轻微
Z_SEVERE = 6.0            # z >= 6.0 => 严重

# 样本太少时中位数/MAD 不可靠, episode 数低于该值时不做相对离群判定。
MIN_COHORT = 5

# 三个方向的取值
DIR_HIGH = "high"   # 越大越差
DIR_LOW = "low"     # 越小越差
DIR_TWO = "two"     # 双向: 偏离中位数越远越差

# 默认数据集根目录 (用于推导默认特征/输出路径)
DEFAULT_DATASET = str(Path(__file__).resolve().parent.parent / "record" / "datasets" / "pickup_demo")


# ==========================================================================
# 二、通用稳健统计工具
# ==========================================================================
def _median(values: list[float]) -> float:
    """中位数 (纯 Python 实现, 避免额外依赖)。"""
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    return xs[m] if n % 2 == 1 else 0.5 * (xs[m - 1] + xs[m])


def robust_center_scale(values: list[float]) -> tuple[float, float]:
    """
    返回 (中位数, 稳健标准差)。
    稳健标准差 sigma = 1.4826 * MAD; MAD 为 0 (多数取值相同) 时退化为普通标准差。
    """
    med = _median(values)
    mad = _median([abs(v - med) for v in values])
    sigma = 1.4826 * mad
    if sigma <= 0.0:
        sigma = statistics.pstdev(values) if len(values) > 1 else 0.0
    return med, sigma


def z_of(value: float, med: float, sigma: float, direction: str) -> float:
    """按方向把 "离群程度" 折算成非负的稳健 z 分数。"""
    if direction == DIR_HIGH:
        d = value - med
    elif direction == DIR_LOW:
        d = med - value
    else:  # DIR_TWO
        d = abs(value - med)
    return d / sigma


def evaluate_checks(checks: list[tuple[str, str, dict]]) -> tuple[dict, dict]:
    """
    在 "同一数据集内部" 对各指标做相对离群判定。

    参数:
        checks: [(标签, 方向, {episode_index: 取值}), ...]

    返回:
        issues_by_ep : {episode_index: [问题描述, ...]}
        stats_by_label: {标签: {"median":.., "sigma":.., "n":..}}  便于复现
    """
    issues_by_ep: dict[int, list[str]] = defaultdict(list)
    stats_by_label: dict[str, dict] = {}

    for label, direction, values_by_ep in checks:
        clean = {k: float(v) for k, v in values_by_ep.items() if v is not None}
        if len(clean) < MIN_COHORT:
            continue  # 样本太少, 不做相对判定
        med, sigma = robust_center_scale(list(clean.values()))
        if sigma <= 0.0:
            continue  # 所有取值几乎相同, 无法区分离群
        stats_by_label[label] = {"median": round(med, 4), "sigma": round(sigma, 4),
                                 "n": len(clean)}
        for ep_idx, v in clean.items():
            z = z_of(v, med, sigma, direction)
            if z >= Z_SEVERE:
                issues_by_ep[ep_idx].append(f"严重:{label}(z={z:.1f})")
            elif z >= Z_MINOR:
                issues_by_ep[ep_idx].append(f"轻微:{label}(z={z:.1f})")
    return issues_by_ep, stats_by_label


# ==========================================================================
# 三、构造判定指标 (逐关节 + 整段)
# ==========================================================================
def build_checks(episodes: list[dict], names: list[str]) -> list[tuple]:
    """
    生成一组 (标签, 方向, {episode_index: 取值}) 检查项。
    只统计 "状态特征存在 (无读取错误)" 的 episode。

    为避免问题列表过于冗长, 速度/加速度只在 "该指标最大的那个关节" 上报告一次
    (见 build_checks 末尾的两项), 而状态下限/上限/行程则逐关节报告 —— 因为它们
    更能定位到具体的异常关节。
    """
    valid = [ep for ep in episodes if "state" in ep]

    def per_joint(key: str) -> list[dict[int, float]]:
        """返回 [关节0: {ep: 值}, 关节1: {ep: 值}, ...]。"""
        cols: list[dict[int, float]] = []
        for ep in valid:
            col = ep["state"][key]
            for j, v in enumerate(col):
                while len(cols) <= j:
                    cols.append({})
                if v is not None:
                    cols[j][ep["episode_index"]] = float(v)
        return cols

    checks: list[tuple] = []

    # ---- 逐关节: 状态下限 / 上限 / 行程 ----
    cols_min = per_joint("min")
    cols_max = per_joint("max")
    cols_range = per_joint("range")
    for j in range(len(cols_min)):
        nm = names[j] if j < len(names) else f"j{j}"
        checks.append((f"[{nm}] 状态下限异常偏低", DIR_LOW, cols_min[j]))
        checks.append((f"[{nm}] 状态上限异常偏高", DIR_HIGH, cols_max[j]))
        checks.append((f"[{nm}] 整段行程过小(几乎未动)", DIR_LOW, cols_range[j]))

    # ---- 逐关节: 速度峰值 / 加速度峰值 (取各 episode 的最大关节) ----
    # 说明: 峰值类指标通常只在个别关节上异常, 逐关节逐一报告会让问题列表膨胀;
    #       这里对每个 episode 取其所有关节里的最大值来代表 "该 episode 的峰值"。
    vel_peak = {ep["episode_index"]: max(ep["state"]["vel_max_abs"])
                for ep in valid if ep["state"].get("vel_max_abs")}
    acc_peak = {ep["episode_index"]: max(ep["state"]["acc_max_abs"])
                for ep in valid if ep["state"].get("acc_max_abs")}
    checks.append(("关节速度峰值过大", DIR_HIGH, vel_peak))
    checks.append(("关节加速度峰值过大", DIR_HIGH, acc_peak))

    # ---- 整段: 静止帧占比 / 运动量 / 跟随误差 ----
    checks.append(("整段几乎静止不动", DIR_HIGH,
                   {ep["episode_index"]: ep["motion"]["static_ratio"]
                    for ep in valid if ep.get("motion")}))
    checks.append(("整段运动量过小", DIR_LOW,
                   {ep["episode_index"]: ep["motion"]["mean_norm"]
                    for ep in valid if ep.get("motion")}))
    checks.append(("指令跟随误差大", DIR_HIGH,
                   {ep["episode_index"]: ep["tracking"]["mean_overall"]
                    for ep in valid
                    if ep.get("tracking") and ep["tracking"].get("mean_overall") is not None}))
    return checks


# ==========================================================================
# 四、汇总整个 episode
# ==========================================================================
def episode_verdict_and_score(issues: list[str]) -> tuple[str, bool, int]:
    """
    返回 (verdict, suitable, score):
        verdict  : "good" / "marginal" / "bad"
        suitable : 是否适合端到端模型训练 (bad 才不适合)
        score    : 0~100 的质量分, 严重问题扣 30, 轻微问题扣 10
    """
    severe = sum(1 for s in issues if s.startswith("严重"))
    minor = sum(1 for s in issues if s.startswith("轻微"))

    if severe > 0:
        verdict = "bad"
    elif minor > 0:
        verdict = "marginal"
    else:
        verdict = "good"

    return verdict, verdict != "bad", max(0, 100 - severe * 30 - minor * 10)


# ==========================================================================
# 五、主流程
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="LeRobot v3.0 机器人状态质量筛选 (第二步, 通用版)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="LeRobot v3.0 数据集根目录 (用于推导默认输入/输出路径)")
    parser.add_argument("--features", default=None,
                        help="特征 JSON 路径 (默认 <数据集根目录>/feature/states_feature.json)")
    parser.add_argument("-o", "--output", default=None,
                        help="输出质量 JSON 路径 (默认 <数据集根目录>/feature/states_quality.json)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()

    # 输入: 默认读取数据集目录下的 feature/states_feature.json
    features_path = Path(args.features) if args.features else (
        dataset_root / "feature" / "states_feature.json"
    )
    if not features_path.exists():
        print(f"未找到特征文件: {features_path}\n"
              f"请先运行: python compute_state_features.py {dataset_root}", file=sys.stderr)
        sys.exit(1)

    # 输出: 默认写回同一 feature 目录
    output_path = Path(args.output) if args.output else (
        features_path.parent / "states_quality.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(msg: str):
        print(msg, flush=True)

    progress(f"读取特征: {features_path}")
    with open(features_path, "r", encoding="utf-8") as f:
        feat = json.load(f)

    names = feat.get("state_names") or []
    episodes = feat["episodes"]

    # ---- 相对离群判定 (数据自适应, 无需机器人相关阈值) ----
    checks = build_checks(episodes, names)
    issues_by_ep, stats_by_label = evaluate_checks(checks)

    # ---- 逐 episode 汇总 ----
    episode_reports = []
    summary = {"good": 0, "marginal": 0, "bad": 0, "suitable": 0, "unsuitable": 0}
    issue_kind_count: dict[str, int] = {}

    for ep in episodes:
        ep_idx = ep["episode_index"]

        if "state" not in ep:
            # 特征计算阶段已记录的读取错误 (如数据文件缺失) —— 硬错误, 绝对判定
            issues = [f"严重:特征缺失({ep.get('error', '未知')})"]
            verdict, suitable, score = "bad", False, 0
        else:
            issues = list(issues_by_ep.get(ep_idx, []))
            verdict, suitable, score = episode_verdict_and_score(issues)

        for s in issues:
            kind = s.split(":", 1)[-1].split("(")[0].strip()
            issue_kind_count[kind] = issue_kind_count.get(kind, 0) + 1

        summary[verdict] += 1
        summary["suitable" if suitable else "unsuitable"] += 1

        episode_reports.append({
            "episode_index": ep_idx,
            "task": ep.get("task"),
            "length_frames": ep.get("length_frames"),
            "duration_s": ep.get("duration_s"),
            "verdict": verdict,
            "suitable_for_training": suitable,
            "quality_score": score,
            "issues": issues,
        })

    # ---- 输出质量报告 ----
    report = {
        "dataset_path": feat.get("dataset_path"),
        "codebase_version": feat.get("codebase_version"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_features": str(features_path),
        "fps": feat.get("fps"),
        "state_names": names,
        "total_episodes": len(episode_reports),
        # 说明本次判定用的是 "数据集内相对离群" 而非固定绝对阈值
        "method": "cohort_relative_robust_z",
        "summary": {
            "verdict_counts": {k: summary[k] for k in ("good", "marginal", "bad")},
            "suitable_episodes": summary["suitable"],
            "unsuitable_episodes": summary["unsuitable"],
            "issue_kind_counts": issue_kind_count,
        },
        "thresholds": {"z_minor": Z_MINOR, "z_severe": Z_SEVERE, "min_cohort": MIN_COHORT},
        # 各指标在本数据集上的中位数/稳健标准差, 便于理解与复现
        "cohort_stats": stats_by_label,
        "episodes": episode_reports,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    progress("-" * 60)
    progress(f"good={summary['good']} marginal={summary['marginal']} bad={summary['bad']}")
    progress(f"适合训练={summary['suitable']} 不适合={summary['unsuitable']}")
    if issue_kind_count:
        progress("问题类型统计: " + ", ".join(f"{k}×{v}" for k, v in
                                          sorted(issue_kind_count.items(), key=lambda kv: -kv[1])))
    progress(f"状态质量报告已写入: {output_path}")


if __name__ == "__main__":
    main()
