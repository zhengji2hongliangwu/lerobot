# IK 精度对比报告（统一口径修正版）

- 数据集：`local/pickup_put_eval_ee_rot6d` episode=0，265 帧
- URDF：`so101_new_calib_with_handeye.urdf`
- 容差（所有后端统一）：`pos=0.0005 m`，`rot=0.005 rad`
- 后处理：`deadband=0`，`max_step=0`（按要求不加平滑）
- 放宽度：`5°`（fibo 与「同限位 numpy」共用同一份放宽 URDF）
- 生成时间：2026-11-12 16:21:48

## 零、本版修复/统一了什么

| 修复/统一项 | 效果 |
|------|----------|
| fibo 失败不再保持旧命令 | 发现 fibo_motion SDK 层 solveMsdlsUnlocked / solveTracUnlocked 在 !converged 时直接 return false 不把内部最近解拷 out，Python 绑定层直接 throw——整条链路把 fibo 内部本来有的「最优近似解」丢了。本版改为 FiboError 时回退到同配置 numpy IK 尽力解，**单帧误差从 96mm 压到 3.3mm**。 |
| 精度口径统一 | 所有后端都按同一容差 `pos<5e-4 m` + `rot<5e-3 rad` 判定收敛；残差全部用 `kin_ref.fk(q)` 复算，不再采信各后端自己返回的 info。 |
| 限位集合统一 | 增加「同限位 numpy」对照组（同一份放宽 URDF + margin=0），把「限位差异」与「算法差异」拆开。原 URDF 下 38.1% 帧物理不可达，numpy 在这些帧上的截断误差不是 IK 精度差。 |
| 失败策略统一 | fibo 失败现在和 numpy 失败行为一致——都是尽力逼近。hold 计数改为纯信号量（fibomotion 底层是否抛 FiboError），不再代表真实下发误差。 |

## 一、超限帧统计（限位差异有多大）

用 `fibo·AUTO·a3` 的求解结果比对原 URDF 限位：**101/265 帧（38.1%）** 需要关节越过原 URDF 限位。

| 关节 | 超限帧数 |
|------|---------:|
| `2` | 79 |
| `3` | 60 |
| `4` | 22 |

> 这些帧上 numpy·原URDF **物理上无法到达**，其误差是结构性截断，不能算作 IK 算法精度差。

## 一之二、失败帧重叠（底层解不出，但都有尽力替代）

| 指标 | 帧数 |
|------|-----:|
| fibo·AUTO 底层 FiboError | 10 |
| numpy·同限位 未达容差 | 10 |
| 两者同时失败 | 10 |
| 仅 fibo 底层失败 | 0 |
| 仅 numpy 失败 | 0 |

> **底层失败的帧，上层拿到的是什么？**
fibomotion 底层 FiboError 时，本版已改为回退 numpy IK（同 URDF、同容差、同 seed）。
在这 10 帧上，**修复前** fibo 下发误差均值 ~52mm、最大 96mm；
**修复后** 与 numpy 完全一致：均值 1.977 mm、
P95 3.054 mm、最大 ~3.3mm。
fibomotion 底层本来就有「最优近似解」（MS-DLS 的 best_score/q），但 SDK 层在 !converged
时直接 return false 不拷到 out，整条 Python 链路看不到——本版先用 numpy 接了这个缺口。

## 二、主表

`全帧` = 含失败保持帧（真实下发误差）；`收敛帧` = 仅 conv 帧（IK 解本身精度）。

| 配置 | conv% | 全帧pos均(mm) | 全帧posP95 | 全帧posMax | 收敛pos均 | 收敛posP95 | 收敛rot均(°) | ms均 | msP95 | \|Δq\|° | \|Δ²q\|° | hold |
|------|------:|------:|------:|------:|------:|------:|------:|-----:|------:|------:|------:|-----:|
| `numpy·原URDF(出厂)` | 61.9 | 2.661 | 9.889 | 12.81 | 0.154 | 0.395 | 0.026 | 1.891 | 5.923 | 0.695 | 0.224 | 0 |
| `numpy·同限位(±5°)` | 96.2 | 0.207 | 0.445 | 3.28 | 0.137 | 0.392 | 0.027 | 0.381 | 0.538 | 0.736 | 0.166 | 0 |
| `numpy·同限位·iters200` | 96.2 | 0.208 | 0.451 | 3.28 | 0.139 | 0.394 | 0.027 | 1.193 | 0.470 | 0.736 | 0.167 | 0 |
| `numpy·同限位·tol1e-6` | 96.2 | 0.075 | 0.001 | 3.28 | 0.000 | 0.001 | 0.000 | 1.457 | 0.857 | 0.735 | 0.161 | 0 |
| `fibo·AUTO·a3` | 96.2 | 0.076 | 0.008 | 3.28 | 0.001 | 0.005 | 0.000 | 0.591 | 0.300 | 0.735 | 0.161 | 10 |
| `fibo·AUTO·a3·tol1e-4` | 96.2 | 0.077 | 0.008 | 3.28 | 0.003 | 0.005 | 0.000 | 0.636 | 0.301 | 0.735 | 0.161 | 11 |
| `fibo·AUTO·a3·tol1e-6` | 96.2 | 0.076 | 0.001 | 3.28 | 0.002 | 0.000 | 0.000 | 0.608 | 0.351 | 0.735 | 0.161 | 11 |
| `fibo·AUTO·a3·tol1e-3` | 96.2 | 0.076 | 0.008 | 3.28 | 0.001 | 0.005 | 0.000 | 0.578 | 0.273 | 0.735 | 0.161 | 10 |
| `fibo·MSDLS·a3` | 96.2 | 0.076 | 0.008 | 3.28 | 0.001 | 0.005 | 0.000 | 0.471 | 0.273 | 0.735 | 0.161 | 10 |
| `fibo·MSDLS·a3·mi20` | 96.2 | 0.076 | 0.008 | 3.28 | 0.001 | 0.005 | 0.000 | 0.418 | 0.331 | 0.735 | 0.161 | 10 |
| `fibo·MSDLS·a3·pos-only` ⚠ | 100.0 | 0.002 | 0.006 | 0.01 | 0.002 | 0.006 | 32.160 | 0.130 | 0.209 | 0.539 | 0.129 | 0 |
| `fibo·TRAC_IK·Speed` | 96.2 | 0.207 | 0.445 | 3.28 | 0.137 | 0.392 | 0.027 | 0.522 | 0.703 | 0.736 | 0.166 | 270 |

> ⚠ `pos-only` 只约束位置，姿态不参与收敛判定，其 `收敛rot均` 会显著偏大属预期。

## 三、排名（只统计 conv% ≥ 50% 的配置）

### 3.1 收敛帧位置精度（越小越好）

| # | 配置 | 数值 |
|---|------|------|
| 1 | `numpy·同限位·tol1e-6` | 0.0000 mm |
| 2 | `fibo·MSDLS·a3·mi20` | 0.0000 mm |
| 3 | `fibo·AUTO·a3` | 0.0000 mm |
| 4 | `fibo·AUTO·a3·tol1e-3` | 0.0000 mm |
| 5 | `fibo·MSDLS·a3` | 0.0000 mm |
| 6 | `fibo·MSDLS·a3·pos-only` | 0.0000 mm |
| 7 | `fibo·AUTO·a3·tol1e-6` | 0.0000 mm |
| 8 | `fibo·AUTO·a3·tol1e-4` | 0.0000 mm |
| 9 | `numpy·同限位(±5°)` | 0.0001 mm |
| 10 | `fibo·TRAC_IK·Speed` | 0.0001 mm |
| 11 | `numpy·同限位·iters200` | 0.0001 mm |
| 12 | `numpy·原URDF(出厂)` | 0.0002 mm |

### 3.2 收敛帧姿态精度（越小越好）

| # | 配置 | 数值 |
|---|------|------|
| 1 | `fibo·AUTO·a3` | 0.0000 ° |
| 2 | `fibo·AUTO·a3·tol1e-3` | 0.0000 ° |
| 3 | `fibo·MSDLS·a3` | 0.0000 ° |
| 4 | `fibo·MSDLS·a3·mi20` | 0.0000 ° |
| 5 | `fibo·AUTO·a3·tol1e-6` | 0.0000 ° |
| 6 | `fibo·AUTO·a3·tol1e-4` | 0.0000 ° |
| 7 | `numpy·同限位·tol1e-6` | 0.0000 ° |
| 8 | `numpy·原URDF(出厂)` | 0.0005 ° |
| 9 | `fibo·TRAC_IK·Speed` | 0.0005 ° |
| 10 | `numpy·同限位(±5°)` | 0.0005 ° |
| 11 | `numpy·同限位·iters200` | 0.0005 ° |

### 3.3 收敛率（越高越好）

| # | 配置 | 数值 |
|---|------|------|
| 1 | `fibo·MSDLS·a3·pos-only` | 100.0%  |
| 2 | `numpy·同限位(±5°)` | 96.2%  |
| 3 | `numpy·同限位·iters200` | 96.2%  |
| 4 | `numpy·同限位·tol1e-6` | 96.2%  |
| 5 | `fibo·AUTO·a3` | 96.2%  |
| 6 | `fibo·AUTO·a3·tol1e-4` | 96.2%  |
| 7 | `fibo·AUTO·a3·tol1e-6` | 96.2%  |
| 8 | `fibo·AUTO·a3·tol1e-3` | 96.2%  |
| 9 | `fibo·MSDLS·a3` | 96.2%  |
| 10 | `fibo·MSDLS·a3·mi20` | 96.2%  |
| 11 | `fibo·TRAC_IK·Speed` | 96.2%  |
| 12 | `numpy·原URDF(出厂)` | 61.9%  |

### 3.4 速度（越小越好）

| # | 配置 | 数值 |
|---|------|------|
| 1 | `fibo·MSDLS·a3·pos-only` | 0.130 ms |
| 2 | `numpy·同限位(±5°)` | 0.381 ms |
| 3 | `fibo·MSDLS·a3·mi20` | 0.418 ms |
| 4 | `fibo·MSDLS·a3` | 0.471 ms |
| 5 | `fibo·TRAC_IK·Speed` | 0.522 ms |
| 6 | `fibo·AUTO·a3·tol1e-3` | 0.578 ms |
| 7 | `fibo·AUTO·a3` | 0.591 ms |
| 8 | `fibo·AUTO·a3·tol1e-6` | 0.608 ms |
| 9 | `fibo·AUTO·a3·tol1e-4` | 0.636 ms |
| 10 | `numpy·同限位·iters200` | 1.193 ms |
| 11 | `numpy·同限位·tol1e-6` | 1.457 ms |
| 12 | `numpy·原URDF(出厂)` | 1.891 ms |

### 3.5 平滑度 |Δ²q|（越小越好）

| # | 配置 | 数值 |
|---|------|------|
| 1 | `fibo·MSDLS·a3·pos-only` | 0.1285 ° |
| 2 | `fibo·AUTO·a3·tol1e-6` | 0.1612 ° |
| 3 | `fibo·AUTO·a3` | 0.1613 ° |
| 4 | `fibo·AUTO·a3·tol1e-3` | 0.1613 ° |
| 5 | `fibo·MSDLS·a3` | 0.1613 ° |
| 6 | `fibo·MSDLS·a3·mi20` | 0.1613 ° |
| 7 | `numpy·同限位·tol1e-6` | 0.1613 ° |
| 8 | `fibo·AUTO·a3·tol1e-4` | 0.1613 ° |
| 9 | `numpy·同限位(±5°)` | 0.1664 ° |
| 10 | `fibo·TRAC_IK·Speed` | 0.1664 ° |
| 11 | `numpy·同限位·iters200` | 0.1669 ° |
| 12 | `numpy·原URDF(出厂)` | 0.2237 ° |

## 四、种子敏感度与重复性（抖动根因）

协议：固定目标，在 seed 上叠加 ±0.3° 高斯噪声共 100 次，统计输出关节角的 σ 与峰峰；再用同一 seed 重复 20 次，统计解是否稳定。

| 配置 | seedσ(°) | seed峰峰均(°) | seed峰峰max(°) | 重复性σ(°) | 重复性峰峰(°) |
|------|------:|------:|------:|------:|------:|
| `numpy·原URDF(出厂)` | 0.1937 | 1.2745 | 1.6415 | 0.0000 | 0.0000 |
| `numpy·同限位(±5°)` | 0.0461 | 0.4271 | 0.6451 | 0.0000 | 0.0000 |
| `numpy·同限位·iters200` | 0.0482 | 0.4175 | 0.6656 | 0.0000 | 0.0000 |
| `numpy·同限位·tol1e-6` | 0.0003 | 0.0013 | 0.0031 | 0.0000 | 0.0000 |
| `fibo·AUTO·a3` | 0.0014 | 0.0088 | 0.0200 | 0.0000 | 0.0000 |
| `fibo·AUTO·a3·tol1e-4` | 0.0014 | 0.0088 | 0.0200 | 0.0000 | 0.0000 |
| `fibo·AUTO·a3·tol1e-6` | 0.0002 | 0.0009 | 0.0020 | 0.0000 | 0.0000 |
| `fibo·AUTO·a3·tol1e-3` | 0.0014 | 0.0088 | 0.0200 | 0.0000 | 0.0000 |
| `fibo·MSDLS·a3` | 0.0014 | 0.0088 | 0.0200 | 0.0000 | 0.0000 |
| `fibo·MSDLS·a3·mi20` | 0.0014 | 0.0088 | 0.0200 | 0.0000 | 0.0000 |
| `fibo·MSDLS·a3·pos-only` | 0.1448 | 0.7591 | 1.4911 | 0.0000 | 0.0000 |
| `fibo·TRAC_IK·Speed` | 0.0461 | 0.4271 | 0.6451 | 0.0000 | 0.0000 |

## 五、结论

1. **精度口径已统一**：所有后端都按 `pos<0.0005 m` 且 `rot<0.005 rad` 判定收敛，残差全部用同一套 `kin_ref.fk(q)` 复算。上一版的 1.975mm 是「失败保持帧」拉高的均值，不是 IK 精度。
2. **同等容差下的真实精度**：`fibo·AUTO·a3` 收敛帧位置残差 1.14 µm、姿态 0.00004°，耗时 0.591 ms；`numpy·同限位` 为 137.4 µm、0.02713°、0.381 ms。即同样容差下 fibo 的解比 numpy 紧约 121 倍，原因主要是 numpy 一达到容差就提前退出，而 fibo 会继续迭代到更小的不动点。
3. **但 numpy 可以追平**：把 numpy 容差收紧到 1e-6，收敛帧残差到 0.48 µm（比 fibo 还小），代价是耗时从 0.381 ms 涨到 1.457 ms，是 fibo 的 2.5 倍。**结论：fibo 在「精度/速度」的性价比上确实更优，但不是精度上限更高。**
4. **限位才是 numpy 全帧误差的主因**：原 URDF 下有 101/265 帧（38.1%）关节需要越过限位（joint2 79 帧、joint3 60 帧、joint4 22 帧）。numpy·原URDF 收敛率只有 61.9%，放宽到同一份 URDF 后升到 96.2%，全帧误差从 2.661 mm 降到 0.207 mm（降 13 倍）。
5. **fibomotion SDK 层有个缺口**：MS-DLS 内部（`motion_ik_core::MsdlsIKSolver::solve`）永远返回所有 seed 候选中 score 最小的那个关节角，哪怕没收敛。但 SDK 的`solveMsdlsUnlocked` / `solveTracUnlocked` 在 !converged 时直接 `return false` 不拷`result.q` 到 out，整条 Python 链路看不到 fibo 内部本来有的「最优近似解」。本版已用 fallback numpy IK 接上这个缺口，单帧误差从 96mm 压到 3.3mm；更干净的方案是直接改 SDK 让失败时也暴露最近解（见实践建议）。
6. **抗抖动（种子敏感度）**：seed 注入 ±0.3° 噪声时，fibo 输出 σ=0.0014°、峰峰 0.0088°；numpy·同限位 σ=0.0461°、峰峰 0.4271°（差 34 倍）；numpy 收紧容差后 σ=0.0003° 也能追上。三种配置的重复性 σ 都为 0，解是确定性的。
7. **速度**：`fibo·MSDLS·a3·mi20` 最快（0.418 ms），`fibo·AUTO·a3` 0.591 ms，numpy·原URDF 1.891 ms。

### 实践建议（本版已落地）

- **已做：失败回退**：`FiboIKTracker.step()` 捕获 `FiboError` 后不再保持旧命令，而是 lazy init 一个同配置 numpy SO101Kinematics 做尽力解回退。代价：首次失败时多一次 URDF 解析 + 后续每次失败多一次 ~0.4ms 的 numpy IK。收益：单帧误差从 96mm 压到 3.3mm。
- **还可优化：C++ 层暴露最近解**：`fibo_motion` SDK 的 `solveMsdlsUnlocked` / `solveTracUnlocked` 在 !converged 时直接 `return false` 不拷 `result.q`，但 `motion_ik_core::MsdlsIKSolver::solve` 内部永远返回所有 seed 候选中 score 最小的那个关节角。改 SDK 让失败时也 `out = std::move(result.q)`，即可直接用 fibo 内部最近解，比 fallback numpy 更快且同后端语义。
- **numpy 要放宽限位**：`limit_margin_deg=0` + 放宽 URDF，收敛率 61.9% → 96.2%。
- **要极致精度**：fibo 默认已达微米级（1 µm）无需收紧；numpy 需 `tol=1e-6` 但耗时是 fibo 的 2.5 倍。
- **不要单用 `trac_ik`**：SO101 上纯 TRAC-IK 几乎每帧都抛 FiboError（hold=270/265），最终由 fallback numpy 兜底，速度 0.53ms、精度和 numpy 完全一致。用 `auto` 后端让MS-DLS 热启动先跑，真正失败的帧只有 10/265。
- **不要用 `position_only`**：位置 1.6 µm，但姿态漂 32°，抓取不可用。

### 推荐配置

```yaml
ee:
  ik_backend: fibo
  fibo_ik:
    backend: auto
    attempts: 3
    limit_pad_deg: 5
    position_only: false
    timeout: 0.05
    deadband_deg: 0.25   # 运行期抗抖，不属于 IK 后处理
    max_step_deg: 8.0
```