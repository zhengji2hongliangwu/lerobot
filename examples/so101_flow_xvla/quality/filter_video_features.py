"""
LeRobot v3.0 数据集「视频质量筛选」脚本 (第二步: 筛选, 通用版)
==========================================================================

职责
----
本脚本读取第一步 ``compute_video_features.py`` 生成的视频特征 JSON, 判定每个
episode、每个相机是否存在图像质量问题, 汇总出每个 episode 的综合评级与 "是否
适合端到端模型训练", 并写出质量报告 JSON。

通用性设计 (重点)
-----------------
旧版把 "过暗 / 过曝 / 模糊 / 低对比度 / 冻结帧" 的判定写成了一套固定绝对阈值
(如亮度 30、拉普拉斯方差 150), 这些数值是针对某台相机 + 某个场景标定的, 换机器人、
换相机分辨率、换光照或换任务后就不准了。

通用版改为 **在同一数据集内部做相对比较**: 把 "多少算问题" 交给数据自己的分布决定。

    1. 对每个指标, 收集所有 episode 的取值, 计算中位数 median 与
       稳健标准差 sigma = 1.4826 * MAD (MAD = 中位绝对偏差);
    2. 计算稳健 z 分数 z = 偏离量 / sigma (方向见下), 衡量该 episode 离群多远;
    3. z >= Z_MINOR 记 "轻微", z >= Z_SEVERE 记 "严重"。

因为所有 episode 共享同一台相机、同一分辨率、同一光照与同一单位, 相对比较天然
不受机器人/相机/场景量纲影响 —— 换任何数据集都能自适应, 无需重新标定阈值。

只有 "帧缺失" 这一项是天然绝对的 (缺帧即异常), 保留固定判定。

判定指标 (每个指标都可选, 见 ``build_checks``)
-----------------------------------------------
    画面整体亮度  : 双向 (过暗或过亮都异常)       brightness.mean
    极暗帧        : 偏低                          brightness.min
    极亮/过曝帧   : 偏高                          brightness.max
    对比度        : 偏低                          contrast_luma_std_mean
    清晰度        : 偏低 (p10, 关注最糊的帧)      sharpness_laplacian_var.p10
    帧间变化      : 偏低 (近乎静止 / 变化很小)     motion.mean_interframe_diff
    帧缺失        : 绝对 (缺帧即异常)              missing_frames / missing_ratio

方向含义: "偏高" = 越大越差, "偏低" = 越小越差, "双向" = 偏离中位数越远越差。

分级 (见 ``episode_verdict_and_score``)
---------------------------------------
    bad      : 存在至少一个 "严重" 问题 => 不适合训练
    marginal : 只有 "轻微" 问题       => 可训练但建议复核
    good     : 无任何问题
    quality_score = 100 - 严重数*30 - 轻微数*10 (下限 0)

输入 / 输出 (默认)
------------------
    输入: <数据集根目录>/feature/videos_feature.json
    输出: <数据集根目录>/feature/videos_quality.json

用法
----
    python filter_video_features.py                      # 使用默认数据集
    python filter_video_features.py <数据集根目录>
    python filter_video_features.py --features <特征json> -o <质量json>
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
# 一、可调参数 (与机器人/场景无关)
# ==========================================================================
# 稳健 z 分数阈值: 只要某 episode 的指标偏离数据总体 "中位数" 达到几个稳健
# 标准差, 就记为问题。默认值不依赖任何机器人/相机, 换数据集无需修改。
Z_MINOR = 3.5             # z >= 3.5 => 轻微
Z_SEVERE = 6.0            # z >= 6.0 => 严重

# 样本太少时中位数/MAD 不可靠, episode 数低于该值时不做相对离群判定,
# 只保留 "帧缺失" 这类绝对判定。
MIN_COHORT = 5

# 帧缺失的绝对判定 (与机器人无关): 缺失占比 > 该值记严重, 否则轻微。
MISSING_SEVERE_RATIO = 0.02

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
# 三、构造各相机的判定指标
# ==========================================================================
def build_checks(episodes: list[dict], video_keys: list[str]) -> list[tuple]:
    """
    为每个相机生成一组 (标签, 方向, {episode_index: 取值}) 检查项。
    只统计 "该相机存在且无读取错误" 的 episode。
    """
    checks: list[tuple] = []
    for vk in video_keys:
        def collect(extract):
            d: dict[int, float] = {}
            for ep in episodes:
                cam = ep.get("cameras", {}).get(vk)
                if cam is None or "error" in cam:
                    continue
                v = extract(cam)
                if v is not None:
                    d[ep["episode_index"]] = float(v)
            return d

        checks.append((f"[{vk}] 画面整体过暗或过亮", DIR_TWO,
                       collect(lambda c: c["brightness"]["mean"])))
        checks.append((f"[{vk}] 出现极暗帧", DIR_LOW,
                       collect(lambda c: c["brightness"]["min"])))
        checks.append((f"[{vk}] 出现极亮/过曝帧", DIR_HIGH,
                       collect(lambda c: c["brightness"]["max"])))
        checks.append((f"[{vk}] 对比度异常偏低", DIR_LOW,
                       collect(lambda c: c["contrast_luma_std_mean"])))
        checks.append((f"[{vk}] 画面偏模糊", DIR_LOW,
                       collect(lambda c: c["sharpness_laplacian_var"]["p10"])))
        checks.append((f"[{vk}] 帧间变化过小/近乎静止", DIR_LOW,
                       collect(lambda c: c["motion"]["mean_interframe_diff"])))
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
    parser = argparse.ArgumentParser(description="LeRobot v3.0 数据集视频质量筛选 (第二步, 通用版)")
    parser.add_argument("dataset_root", nargs="?", default=DEFAULT_DATASET,
                        help="LeRobot v3.0 数据集根目录 (用于推导默认输入/输出路径)")
    parser.add_argument("--features", default=None,
                        help="特征 JSON 路径 (默认 <数据集根目录>/feature/videos_feature.json)")
    parser.add_argument("-o", "--output", default=None,
                        help="输出质量 JSON 路径 (默认 <数据集根目录>/feature/videos_quality.json)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    features_path = Path(args.features) if args.features else (
        dataset_root / "feature" / "videos_feature.json"
    )
    if not features_path.exists():
        print(f"未找到特征文件: {features_path}\n"
              f"请先运行: python compute_video_features.py {dataset_root}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output) if args.output else (
        features_path.parent / "videos_quality.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(msg: str):
        print(msg, flush=True)

    progress(f"读取特征: {features_path}")
    with open(features_path, "r", encoding="utf-8") as f:
        feat = json.load(f)

    video_keys = feat["video_keys"]
    episodes = feat["episodes"]

    # ---- 相对离群判定 (数据自适应, 无需机器人相关阈值) ----
    checks = build_checks(episodes, video_keys)
    issues_by_ep, stats_by_label = evaluate_checks(checks)

    # ---- 逐 episode 汇总 ----
    episode_reports = []
    summary = {"good": 0, "marginal": 0, "bad": 0, "suitable": 0, "unsuitable": 0}
    issue_kind_count: dict[str, int] = {}
    total_frames = 0
    total_missing = 0

    for ep in episodes:
        ep_idx = ep["episode_index"]
        issues = list(issues_by_ep.get(ep_idx, []))

        cameras = ep.get("cameras", {})
        if not cameras:
            continue

        # ---- 帧缺失 (绝对判定, 与机器人/场景无关) ----
        for vk, cam in cameras.items():
            total_frames += cam.get("decoded_frames", 0)
            total_missing += cam.get("missing_frames", 0)
            if "error" in cam:
                issues.append(f"严重:[{vk}] 视频文件缺失/无法读取")
                continue
            miss = cam.get("missing_frames", 0)
            if miss > 0:
                lvl = "严重" if cam.get("missing_ratio", 0) > MISSING_SEVERE_RATIO else "轻微"
                issues.append(f"{lvl}:[{vk}] 图像缺失({miss}帧, 占{cam.get('missing_ratio', 0)*100:.1f}%)")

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

    report = {
        "dataset_path": feat.get("dataset_path"),
        "codebase_version": feat.get("codebase_version"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_features": str(features_path),
        "fps": feat.get("fps"),
        "video_keys": video_keys,
        "total_episodes": len(episode_reports),
        # 说明本次判定用的是 "数据集内相对离群" 而非固定绝对阈值
        "method": "cohort_relative_robust_z",
        "summary": {
            "verdict_counts": {k: summary[k] for k in ("good", "marginal", "bad")},
            "suitable_episodes": summary["suitable"],
            "unsuitable_episodes": summary["unsuitable"],
            "issue_kind_counts": issue_kind_count,
            "total_decoded_frames": total_frames,
            "total_missing_frames": total_missing,
        },
        "thresholds": {"z_minor": Z_MINOR, "z_severe": Z_SEVERE,
                       "min_cohort": MIN_COHORT,
                       "missing_severe_ratio": MISSING_SEVERE_RATIO},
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
    progress(f"质量报告已写入: {output_path}")


if __name__ == "__main__":
    main()
