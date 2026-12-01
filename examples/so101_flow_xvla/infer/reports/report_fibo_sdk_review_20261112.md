# fibo_motion SDK 封装缺陷与改进建议报告

> 背景：在 `infer` 流程中以 fibo_motion 替换 numpy IK 的过程中，发现 fibo IK 的实际表现与其"应有水平"有明显差距。本报告从真实使用场景出发，逐项梳理 SDK 封装层的问题与缺陷，并给出可落地的改进建议。

- 审查对象：`c:\fibo\so101\fibo_motion`
- SDK 版本：0.2.0
- 审查日期：2026-11-12
- 测试机器人：SO-101（5 臂关节 + 1 夹爪，URDF 共 6 个 revolute joint）
- 数据集：`local/pickup_put_eval_ee_rot6d` episode=0，265 帧

## 零、结论先行

**算法内核没问题，问题集中在封装层。**

MS-DLS 在易解位姿上只需 **4–6 µs**，TRAC-IK 也在 **0.19 ms** 量级，Python 绑定层的单次固定开销可以忽略。真正拖后腿的是封装层的四个 P0：

1. **失败即丢解** — 内核算出的最近解被 SDK 层丢弃，调用方只能拿到 `FiboError`；
2. **解析解在 6 轴 URDF 上根本没启用** — `analytic=none`，`use_analytic=True` 静默失效；
3. **求解结果零可观测性** — `ik()` 只返回关节角，没有收敛标志、残差、迭代数、实际后端；
4. **难帧烧满预算** — 30–60 Hz 伺服回路出现 **20.8 ms 尖峰**，但调用方无法判断。

如果只改三处：失败回写最近解 + 新增 `ik_info` 出参 + 建链级锁关节让解析解可用，就能把 fibo IK 的真实优势释放出来。

---

## 一、实测数据

### 1.1 各接口单次耗时（易解位姿）

| 接口 | 耗时 | 备注 |
|---|---:|---|
| `Robot()` 构造 | **15.2 ms** | 每次重新解析 URDF，无缓存 |
| `fk(q)` | 0.001 ms | |
| `fk_all(q)` | 0.002 ms | 两次进 C（先查 size 再填） |
| `jacobian(q)` | 0.001 ms | |
| `joint_limits()` | 0.001 ms | |
| `ik(msdls, attempts=1)` | 0.004 ms | 一步收敛 |
| `ik(msdls, attempts=3)` | 0.006 ms | |
| `ik(msdls, attempts=10)` | 0.006 ms | attempts 无影响（第一步就收敛） |
| `ik(auto, attempts=3)` | 0.005 ms | |
| `ik(trac_ik)` | **0.187 ms** | 即使一步能收敛，TRAC 固定开销仍大 |
| `ik_multi(8, auto, attempts=3)` | 0.192 ms | |

### 1.2 真实轨迹 265 帧耗时分布

| 配置 | 均值 | P95 | 最大 |
|---|---:|---:|---:|
| `fibo·AUTO·a3` | 0.618 ms | 0.239 ms | **20.79 ms** |

> P95 与均值倒挂，说明均值被少数难帧（解不出的帧）拉高。20.8 ms 的尖峰对 30–60 Hz 的伺服回路意味着一到两次掉帧。

### 1.3 解析解状态

```
dof=6  analytic=none  base=base  tip=jaw
```

`robot.analytic_model` 返回 `"none"` —— 在 SO-101 这条 6 轴链上，解析解**完全没有启用**。

### 1.4 不可达位姿行为

对一个明显不可达的位姿，三个后端的表现完全一致：

| 后端 | 返回 |
|---|---|
| `msdls` | `FiboError(code=-3, detail=8)` |
| `auto` | `FiboError(code=-3, detail=8)` |
| `trac_ik` | `FiboError(code=-3, detail=8)` |

`detail=8` 对应 `FIBO_DETAIL_IK_NO_SOLUTION`。内核其实算出了误差最小的近似解，但**整条链路都把它丢了**，调用方只能 catch 异常。

### 1.5 Python 侧可见性

| 检查项 | 结果 |
|---|---|
| 模块是否导出 `FIBO_*` 常量 | **否**（错误码只能写魔数 `-3`、`8`） |
| `set_state_validity_callback` 是否绑定 | **否**（自定义碰撞回调在 Python 里用不了） |
| `joint_names` 是属性还是方法 | **方法**（但 `dof` 是属性，风格不一致） |

---

## 二、P0：直接导致"fibo 本应更好却没好"

### P0-1 失败即丢解（最严重）

**现象**：求解不收敛或解越界时，SDK 直接返回失败，内核算出的最近解被丢弃。

**证据链**：

1. `motion_ik_core::MsdlsIKSolver::solve` 内部用 `has_best / best_score` 维护所有 seed 候选中误差最小的关节角，**即使全部不收敛也返回最优近似**；
2. [fibo_motion_common.cpp:530-541](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L530-L541) 的 `solveMsdlsUnlocked` 在 `!result.converged` 时直接 `return false`，**不把 `result.q` 拷到 out**；
3. [fibo_motion_common.cpp:486-502](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L486-L502) 的 TRAC 分支同样如此；
4. [fibo_motion_ik.cpp:224-231](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_ik.cpp#L224-L231) 的 `fibo_solve_ik` 不 memcpy out；
5. [bindings.cpp:527-531](file:///c:/fibo/so101/fibo_motion/python/src/bindings.cpp#L527-L531) 直接 `throw FiboError`。

**实际代价**：在 SO-101 数据上有 10/265 帧（3.8%）触发此路径。修复前，这 10 帧的下发误差均值 **52 mm**、最大 **96 mm**；修复后（改为 numpy IK 回退尽力解），均值降到 **1.98 mm**、最大 **3.3 mm**。

**同一个坑还有第二个入口**：`withinLimits` 检查也会丢解。数据里 101/265 帧（38.1%）需要关节越过原 URDF 限位，SDK 没有"越界时 clamp 后返回"的选项，只能靠改 URDF 绕过。

**建议**：
- 失败时也写 `out_q`，并新增 `FIBO_ERR_IK_NOT_CONVERGED`（与"完全无解" `FIBO_ERR_IK_NO_SOLUTION` 区分）；
- 提供 `fibo_solve_ik_ex` 额外输出 `converged / pos_err / rot_err / iterations`；
- `withinLimits` 失败时同样返回 clamp 后的解，附带 `info.limit_clamped=True`。

### P0-2 解析解在 6 轴 URDF 上根本没启用

**现象**：`robot.analytic_model == "none"`，`use_analytic=True` 静默无效。

**证据链**：

1. [fibo_motion_robot.cpp:329-347](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_robot.cpp#L329-L347) 用 `chain.analyticJoints()` 初始化解析解；
2. [chain_model.cpp:789-819](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/chain_model.cpp#L789-L819) 的 `analyticJoints()` 把**所有 active joint** 都返回——SO-101 是 5 臂关节 + 1 夹爪 = 6 个，5 轴解析模型几何自检必然失败；
3. [fibo_motion_common.cpp:507](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L507) 写 `use_analytic = params.use_analytic && r.analytic && r.analytic->ok()`，于是 `use_analytic=True` **静默变成 false**，不报错、不告警。

**这是"按道理应该更好"的最大缺口**：SDK 最有价值的解析解路径，在带夹爪的 6 轴 URDF 上等于不存在。而 `fixed_joints="6"` 只屏蔽 MS-DLS 的雅可比列，不改变 `analyticJoints()` 的结果，**锁夹爪也救不回来**。

**建议**：
- `Robot(..., fixed_joints=["gripper"])` 在**建链阶段**就把关节转成 fixed，让 `analyticJoints()` 拿到干净的 5 轴链；
- `use_analytic=True` 但解析模型不可用时，必须 `warn` 或抛错，而不是静默。

### P0-3 求解结果零可观测性

**现象**：`ik()` 只返回 `ndarray` 关节角，拿不到任何求解过程信息。

**证据**：[bindings.cpp:494-532](file:///c:/fibo/so101/fibo_motion/python/src/bindings.cpp#L494-L532) 的 `ik()` 签名返回 `py::array_t<double>`，失败只能靠 catch 异常区分，且拿不到"勉强收敛"的程度。

**实际代价**：调参时只能靠"改了再跑 265 帧看均值"，所以才会出现 `tol=1e-6` 反而比 `tol=5e-4` 略差这种反直觉现象，却无法定位是 early-stop 还是预算耗尽。也无法知道某一帧到底是 MS-DLS 收敛还是 TRAC 兜底。

**建议**：`ik(..., return_info=False)` 返回 `(q, IkInfo)`，`IkInfo` 包含 `converged / pos_err / rot_err / iterations / backend_used / used_analytic / limit_clamped`。

### P0-4 难帧烧满预算，控制回路掉帧

**现象**：真实数据上 `P95=0.239 ms` 但 `max=20.79 ms`，均值被少数解不出的帧拉高。

**原因**：AUTO 后端的求解顺序是 MS-DLS 快跑 → TRAC 跑满 → MS-DLS 完整预算，解不出的帧会把三段预算都烧完。

**关键发现**：`timeout=1e-9` 仍然求解成功，说明 `timeout` 只是阶段间检查，**不是硬截止**。

**建议**：`timeout` 改为硬预算，到点返回当前最优解（配合 P0-1 的失败回写），并在 `info` 中标记 `timeout_hit=True`。

---

## 三、P1：使用层面的坑

### P1-1 限位不能放宽

**现象**：`Robot` 构造没有 `limit_pad` / `limit_scale` 参数，必须自己改 URDF。

**证据**：[fibo_motion.h:305-330](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/include/fibo_motion/fibo_motion.h#L305-L330) 的 `fibo_robot_options_t` 与 `fibo_ik_options_t` 均无限位放宽字段。

**实际代价**：SO-101 的 `shoulder_lift` 实际运动范围到 -103.3°，但 URDF 限位为 ±100°。我被迫在 [fibo_ik.py:29-52](file:///c:/fibo/so101/lerobot_flow/infer/fibo_ik.py#L29-L52) 写了 `_relaxed_urdf`，解析 XML、revolute joint limit 加减 pad、写入临时文件。代价是首次多一次 URDF 解析、临时文件管理。

**建议**：`Robot(limit_pad_deg=5.0)` 或 `set_joint_limit_override(lo, hi)`。

### P1-2 错误码只能写魔数

**现象**：`FiboError.code` 和 `FiboError.detail` 都是 int，但模块**没有导出任何 `FIBO_*` 常量**。

**证据**：`[x for x in dir(fm) if x.startswith("FIBO")]` 返回空列表；`bindings.cpp` 没有 `py::enum_` 导出错误码。

**实际代价**：调用方只能写 `if e.code == -3 and e.detail == 8:`，可读性极差，也容易在 SDK 升级时静默失效。

**建议**：`py::enum_<fibo_status_t>` 和 `py::enum_<fibo_error_detail_t>` 导出为 `fm.Status.OK / fm.Detail.IK_NO_SOLUTION`。

### P1-3 API 风格不一致

**现象**：`dof` 是属性，`joint_names()` 是方法；`base_link / tip_link / analytic_model / last_error` 也是属性。

**证据**：[bindings.cpp:1228-1249](file:///c:/fibo/so101/fibo_motion/python/src/bindings.cpp#L1228-L1249)。

**建议**：统一成属性，或统一成方法。倾向于属性（只读）。

### P1-4 参数静默失效

**现象**：以下参数在不满足前置条件时静默无效，不报错也不告警：

| 参数 | 失效条件 |
|---|---|
| `solve_type` | 只在 `trac_ik` 生效，`auto` / `msdls` 下无效 |
| `position_only` | 只在 MS-DLS 生效，纯 TRAC 下无效 |
| `use_analytic` | 解析模型不可用时无效（如 6 轴链） |

**证据**：[fibo_motion_common.cpp:507](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L507) 的 `use_analytic` 判断；`parse_backend` 只校验 backend 字符串，不校验参数与 backend 的匹配关系。

**建议**：
- `Robot` 构造后提供 `capabilities()`，或对无效组合发 `RuntimeWarning`；
- `ik()` 内部对 `solve_type != 0 && backend != trac_ik` 直接 warn。

### P1-5 `fixed_joints` 是逗号字符串

**现象**：必须传 `"waist_roll,waist_pitch"` 这样的逗号分隔字符串，不能传 list。

**证据**：[fibo_motion.h:322-329](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/include/fibo_motion/fibo_motion.h#L322-L329)。

**建议**：Python 绑定层接受 `list[str]`，内部 join 成字符串传给 C ABI。

### P1-6 C API 有能力、Python 没绑定

**现象**：`set_state_validity_callback` 在 C ABI 存在，但 Python 未绑定。

**证据**：`hasattr(robot, "set_state_validity_callback") == False`。

**影响**：Python 侧无法使用自定义碰撞检查回调，`avoid_collisions` 只能用内置碰撞检测。

**建议**：补 pybind11 绑定，用 `py::function` 包装回调（注意 GIL 处理）。

### P1-7 `max_iterations=0 / attempts=0` 表示"用默认"

**现象**：默认值 `max_iterations=0`、`attempts=0` 代表"用内置默认"，但 Python 侧查不到默认值是多少。

**证据**：C 层默认 `max_iterations=200`、`attempts=10`，但 Python 绑定默认值是 0，语义隐晦。

**建议**：提供 `default_ik_options()` 返回实际默认值，或在 docstring 里写明 0 的含义。

### P1-8 seed 语义不清晰

**现象**：`seed=None` → neutral（零位），而不是"上一帧解"或"当前测量位置"。

**实际代价**：伺服场景下，调用方必须自己维护 `q_prev` 并逐帧传入；`FiboIKTracker.step()` 里就有这段样板代码。

**建议**：提供 `Robot.solve_ik_tracking(pose, q_prev)` 或在文档中明确 seed 语义。另外，seed 超出限位时当前是直接判失败，建议改为 clamp 后 warn。

---

## 四、P2：性能与工程性

### P2-1 两阶段调用

**现象**：`fk_all`、`scurve`、`plan_*` 都是"先查 size 再填"，同一函数进 C 两次。

**证据**：[bindings.cpp:436-458](file:///c:/fibo/so101/fibo_motion/python/src/bindings.cpp#L436-L458) 的 `fk_all` 先 `fibo_fk_all(handle, q, nullptr, nullptr, &count)` 再 `fibo_fk_all(...)` 填充。

**影响**：`fk_all` 只有 2 µs，属于代码味道；但对 `scurve` 和规划接口是实打实的重复计算。

**建议**：C 层提供带 `out_count` 的单次调用，或在 Python 层用 `std::vector` 一次到位。

### P2-2 无批量 IK

**现象**：`ik_multi` 是"同一 pose 多解"，不是"多 pose 批量"。

**影响**：265 帧只能 Python 循环，无法摊薄调用开销，也没法在 C 侧做跨帧 seed 传递（tracking 模式）。

**建议**：新增 `ik_batch(poses, seeds, ...)` 返回 `(qs, infos)`。

### P2-3 URDF 解析无缓存

**现象**：`Robot()` 单次构造 15.2 ms，同一份 URDF 反复构造很浪费。

**实际代价**：`fibo_ik.py` 的 `_ensure_fallback_kin()` 里 numpy kin 和 fibo Robot 各解析一次 URDF，首次失败帧会有 ~30 ms 卡顿。

**建议**：按 URDF 内容指纹 + base/tip 做 LRU 缓存（可通过 `Robot.cache=True` 开启）。

> **⚠ 不能只用路径做 key**：`key = (path, base, tip)` 在 URDF 被修改后会命中旧缓存，读到 stale 数据。正确做法是 key 里包含内容指纹：
>
> | 方案 | key 组成 | 校验成本 | 漏判风险 |
> |---|---|---|---|
> | 路径 key | `(path, base, tip)` | 0 | **改了文件就读旧的** |
> | mtime + size | `(path, base, tip, mtime_ns, file_size)` | 一次 `stat()`（~1µs） | 秒级内原地覆盖且 size 不变时漏判 |
> | content hash | `(path, base, tip, sha256)` | 读全文件 + 哈希 | 几乎为 0 |
>
> 工程折中：用 `mtime_ns + size` 做 key。URDF 通常手工编辑，两次保存间隔远大于 1 秒，mtime 变化能捕获；`stat()` 比重新解析（15 ms）便宜 4 个数量级，校验开销可忽略。
>
> **`urdf_xml` 字符串输入**：没有文件系统 mtime 可用，但字符串本身就是完整内容，直接对内容求 `sha256` 做 key，**漏判风险为 0**。普通 URDF（几 KB～几十 KB）`sha256` 只需几十微秒，比解析（15 ms）快 200 倍，无需额外优化。
>
> 兜底：提供 `Robot(..., force_reload=True)` 跳过缓存，以及 `Robot.clear_cache()` 静态方法，应对秒级覆盖等极端场景。

**统一缓存 key 实现**：两种输入走同一个接口，文件用 `mtime_ns + size`，字符串用 `sha256`：

```python
import hashlib
import os

@staticmethod
def _cache_key(urdf_path=None, urdf_xml=None, base_link=None, tip_link=None):
    if urdf_xml is not None:
        # 字符串输入：内容本身就是指纹，hash 精确无漏判
        fingerprint = hashlib.sha256(urdf_xml.encode("utf-8")).hexdigest()
    else:
        # 文件输入：mtime_ns + size，一次 stat() ~1µs
        st = os.stat(urdf_path)
        fingerprint = (st.st_mtime_ns, st.st_size)
    return (fingerprint, base_link, tip_link)
```

| 输入方式 | 指纹 | 校验成本 | 漏判风险 |
|---|---|---|---|
| `urdf_path` | `(mtime_ns, size)` | 1 次 `stat()` ~1µs | 秒级覆盖且 size 不变（极罕见） |
| `urdf_xml` | `sha256(内容)` | 几十 µs | **0** |

### P2-4 文档与示例太薄

**现象**：[__init__.py](file:///c:/fibo/so101/fibo_motion/python/fibo_motion/__init__.py) 的示例只演示默认 `fk/ik`，对 `backend / solve_type / attempts / use_analytic` 的选型和"哪些组合会静默失效"完全没提。

**建议**：补一份 `examples/ik_options.py`，覆盖：
- 各 backend 的适用场景与速度对比；
- `attempts` 与 `timeout` 的权衡；
- 哪些参数只对特定 backend 生效；
- 失败时的处理范式（最近解 / 回退 / 重试）。

---

## 五、值得肯定的部分

| 设计 | 说明 |
|---|---|
| GIL 正确释放 | `ik` / `fk` / 规划 / S 曲线等耗时调用都包了 `py::gil_scoped_release`，可与其他 Python 线程并行 |
| 句柄线程安全 | `fibo_robot_t` 内部带 `recursive_mutex`，多线程调用安全 |
| 错误信息完整 | `FiboError` 同时携带 `status` + `detail` + `last_error` 文本 |
| TRAC solver 缓存 | `ensureTracUnlocked` 按 `(timeout, solve_type)` 缓存复用，避免反复构造 |
| 单 `.so` 交付 | `FIBO_SINGLE_SO=ON`，部署简单 |

---

## 六、我们自己的适配层为此付出的代价

为了绕过上述缺陷，`fibo_ik.py` 里多了不少本不该存在的样板代码：

| 绕过项 | 代码位置 | 代价 |
|---|---|---|
| 失败回退 numpy IK | [fibo_ik.py:304-317](file:///c:/fibo/so101/lerobot_flow/infer/fibo_ik.py#L304-L317) | 首次失败多 15 ms URDF 解析 + 每次失败多 ~0.4 ms numpy IK |
| 临时放宽 URDF | [fibo_ik.py:29-52](file:///c:/fibo/so101/lerobot_flow/infer/fibo_ik.py#L29-L52) | 临时文件管理、首次解析开销 |
| 自己维护 seed | [fibo_ik.py:260-272](file:///c:/fibo/so101/lerobot_flow/infer/fibo_ik.py#L260-L272) | 样板代码 |
| 用 numpy FK 复核残差 | [fibo_ik.py:334-346](file:///c:/fibo/so101/lerobot_flow/infer/fibo_ik.py#L334-L346) | 因为 `ik()` 不返回残差 |

---

## 七、改进优先级建议

### 第一阶段（必做，~60 行 C++ + 20 行绑定）

1. **失败回写最近解**：`solveMsdlsUnlocked` / `solveTracUnlocked` 在 `!converged` 时也 `out = std::move(q)`，返回新的 `FIBO_ERR_IK_NOT_CONVERGED`；
2. **新增 `fibo_ik_info_t`**：包含 `converged / pos_err / rot_err / iterations / backend_used / used_analytic / limit_clamped`，`ik(return_info=True)` 输出；
3. **`timeout` 改硬预算**：到点返回当前最优解。

> 预期收益：消掉 10/265 帧的整帧放弃（96 mm → 0.x mm），消掉 20.8 ms 尖峰，调参从盲测变成可观测。

### 第二阶段（推荐，改动面较大）

4. **建链级锁关节**：`Robot(fixed_joints=[...])` 在 `ChainModel` 构造阶段把关节转 fixed，让解析解在 6 轴 URDF 上可用；
5. **`Robot(limit_pad_deg=...)`**：内置限位放宽；
6. **导出错误码枚举**：`py::enum_` 导出 `Status` / `Detail`。

> 预期收益：真正打开解析解路径（这是 fibo 相对 numpy 最大的差异化优势），去掉 `_relaxed_urdf` 样板。

### 第三阶段（锦上添花）

7. `ik_batch` 批量接口；
8. URDF 解析缓存；
9. 补 `set_state_validity_callback` 绑定；
10. 补 `examples/ik_options.py`。

---

## 八、改进详细方案（代码级）

以下方案基于 `fibo_motion` 当前源码（版本 0.2.0）的实际结构给出，每一步都标注了修改文件、函数名和关键代码片段。改动遵循**向后兼容**原则：新增状态码和新函数，不删除旧接口、不改变旧函数签名。

### 8.1 P0-1：失败回写最近解

**目标**：求解不收敛或越界时，仍把内核算出的最优近似解写到 `out_q`，调用方可决定用还是不用。

**改动文件**：
1. `src/fibo_motion_sdk/include/fibo_motion/fibo_motion.h` — 新增状态码
2. `src/fibo_motion_sdk/src/fibo_motion_common.cpp` — `solveMsdlsUnlocked` / `solveTracUnlocked` / `solveIKLocked`
3. `src/fibo_motion_sdk/src/fibo_motion_ik.cpp` — `fibo_solve_ik`
4. `python/src/bindings.cpp` — `ik()`

**步骤 1：新增状态码 `FIBO_ERR_IK_NOT_CONVERGED`**

在 `fibo_motion.h` 的 `fibo_status_t` 末尾追加（不插入中间，避免破坏已有枚举值）：

```c
FIBO_ERR_INTERNAL = -11,        /**< 内部错误 */
FIBO_ERR_IK_NOT_CONVERGED = -12 /**< IK 未达容差，但 out_q 含最近解 */
```

同时在 `fibo_error_detail_t` 追加 `FIBO_DETAIL_IK_NOT_CONVERGED = 22`（与现有 `IK_NO_SOLUTION=8` 区分，8 保留给"完全无解"）。

**步骤 2：`solveMsdlsUnlocked` 始终写 out**

当前 [fibo_motion_common.cpp:530-541](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L530-L541)：

```cpp
if (!result.converged) { return false; }          // 丢解
std::vector<double> q = result.q;
normalizeContinuous(r, q);
if (!withinLimits(r, q)) { return false; }         // 丢解
out = std::move(q);
return true;
```

改为：

```cpp
std::vector<double> q = result.q;
normalizeContinuous(r, q);
out = std::move(q);                                // 先写最近解
if (!result.converged) { return false; }
if (!withinLimits(r, out)) { return false; }       // 越界也保留 out
return true;
```

> 注意：`withinLimits` 失败时 out 仍是未 clamp 的值。如需 clamp 后返回，可在此处调用 `clampToLimits(r, out)`（需新增工具函数，按 `chain.bounds()` 逐关节夹取）。第一阶段先返回未 clamp 的最近解，让调用方看到真实情况。

**步骤 3：`solveTracUnlocked` 同样始终写 out**

当前 [fibo_motion_common.cpp:486-502](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L486-L502)：

```cpp
if (rc < 0) { return false; }
std::vector<double> q(...);
normalizeContinuous(r, q);
if (!withinLimits(r, q) || !ikSatisfied(...)) { return false; }  // 丢解
out = std::move(q);
return true;
```

改为：`out = std::move(q)` 提前到检查之前，检查失败时 `return false` 但 out 已保留。

**步骤 4：`solveIKLocked` 区分"无解"与"有近解"**

当前 [fibo_motion_common.cpp:567-607](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L567-L607) 所有失败都 `return fail(r, FIBO_ERR_IK_NO_SOLUTION, ...)`。

改为：三个后端都失败后，如果 `out` 非空（说明至少有一个后端算出了近解），返回新状态码：

```cpp
// 三个后端都失败
if (!out.empty()) {
  return fail(r, FIBO_ERR_IK_NOT_CONVERGED, "IK 未达容差，out_q 含最近解");
}
return fail(r, FIBO_ERR_IK_NO_SOLUTION, "IK 未找到满足容差的解");
```

**步骤 5：`fibo_solve_ik` 在 NOT_CONVERGED 时也写 out_q**

当前 [fibo_motion_ik.cpp:224-231](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_ik.cpp#L224-L231) 只在 `status == FIBO_OK` 时 memcpy。

改为：

```cpp
std::vector<double> q;
const fibo_status_t status = solveIKLocked(r, T, seed_v, params, q);
if (status == FIBO_OK || status == FIBO_ERR_IK_NOT_CONVERGED) {
  if (!q.empty()) {
    std::memcpy(out_q, q.data(), q.size() * sizeof(double));
  }
}
return status;
```

**步骤 6：Python `ik()` 对 NOT_CONVERGED 不抛异常**

当前 [bindings.cpp:527-531](file:///c:/fibo/so101/fibo_motion/python/src/bindings.cpp#L527-L531) 对所有 `st != FIBO_OK` 都 throw。

改为：

```cpp
if (st != FIBO_OK && st != FIBO_ERR_IK_NOT_CONVERGED) {
  throw_error(handle_, st, "ik");
}
return arr1(out);   // NOT_CONVERGED 时也返回最近解
```

**向后兼容性**：
- 旧 C 调用方检查 `status != FIBO_OK` 仍能感知失败，但现在 `out_q` 里有可用近似解；
- 旧 Python 调用方不再因 NOT_CONVERGED 抛异常，行为从"整帧放弃"变为"返回最近解"——这正是我们想要的修复。需要严格区分成功/失败的调用方应升级到 `ik(return_info=True)`（见 8.2）。

**测试**：用 SO-101 数据跑 265 帧，预期：
- 10/265 帧不再抛 `FiboError`，返回的 `q` 经 numpy FK 复算，位置误差从 96 mm 降到 ~3 mm；
- `fibo_solve_ik` 返回 `FIBO_ERR_IK_NOT_CONVERGED` 的帧数 = 10。

---

### 8.2 P0-3：新增 `fibo_ik_info_t` 出参（可观测性）

**目标**：调用方能拿到 `converged / pos_err / rot_err / iterations / backend_used / used_analytic / limit_clamped`。

**改动文件**：
1. `fibo_motion.h` — 新增结构体 + 新函数
2. `fibo_motion_common.cpp` — 收集 info
3. `fibo_motion_ik.cpp` — 透传 info
4. `bindings.cpp` — `ik(return_info=True)`

**步骤 1：定义 `fibo_ik_info_t`**

```c
typedef struct fibo_ik_info {
  int converged;          /**< 1 = 满足容差；0 = 未达容差（out_q 为最近解） */
  int backend_used;       /**< 实际使用的后端：FIBO_IK_BACKEND_MSDLS / TRAC_IK */
  int used_analytic;      /**< 1 = 解析解命中；0 = 数值解 */
  int limit_clamped;      /**< 1 = 解被夹到限位内；0 = 未夹取 */
  int iterations;         /**< 迭代次数（MS-DLS refine 迭代数） */
  double position_error;  /**< 位置残差 (m) */
  double orientation_error; /**< 姿态残差 (rad) */
  double solve_time_ms;   /**< 本次求解耗时 */
} fibo_ik_info_t;
```

**步骤 2：新增 `fibo_solve_ik_ex`（不修改旧函数签名）**

```c
FIBO_API fibo_status_t fibo_solve_ik_ex(
    const fibo_robot_t* robot, const fibo_pose_t* target, const double* seed,
    const fibo_ik_options_t* options, double* out_q, fibo_ik_info_t* out_info);
```

`out_info` 可为 NULL（向后兼容场景）。

**步骤 3：在 `solveIKLocked` 中收集 info**

给 `solveIKLocked` 增加一个可选出参 `fibo_ik_info_t* info`。在每个后端尝试后记录：

```cpp
// MS-DLS 分支
const auto t0 = std::chrono::steady_clock::now();
bool ok = solveMsdlsUnlocked(r, target_tip, seed, params, out);
const auto t1 = std::chrono::steady_clock::now();
if (info) {
  info->backend_used = FIBO_IK_BACKEND_MSDLS;
  info->used_analytic = params.use_analytic && r.analytic && r.analytic->ok() ? 1 : 0;
  info->solve_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  // pos_err / rot_err 在 ikSatisfied 里已有计算，可复用上一次结果
}
if (ok) {
  if (info) info->converged = 1;
  return FIBO_OK;
}
```

`pos_err` / `rot_err` 可以在 `solveMsdlsUnlocked` 返回前用 `ikSatisfied(r, q, target, params, &pos_err, &rot_err)` 计算一次并存入一个内部结构体，再由 `solveIKLocked` 拷贝到 info。

**步骤 4：Python `ik(return_info=False)`**

```cpp
py::object ik(py::object pose_obj, ... , bool return_info) {
  ...
  fibo_ik_info_t info;
  std::memset(&info, 0, sizeof(info));
  fibo_status_t st;
  {
    py::gil_scoped_release release;
    st = fibo_solve_ik_ex(handle_, &target, seed.data(), &opt, out.data(), &info);
  }
  py::array_t<double> q = arr1(out);
  if (!return_info) {
    if (st != FIBO_OK && st != FIBO_ERR_IK_NOT_CONVERGED) throw_error(...);
    return py::object(q);
  }
  py::dict d;
  d["converged"] = (info.converged != 0);
  d["backend"] = backend_name(info.backend_used);
  d["used_analytic"] = (info.used_analytic != 0);
  d["position_error"] = info.position_error;
  d["orientation_error"] = info.orientation_error;
  d["iterations"] = info.iterations;
  d["solve_time_ms"] = info.solve_time_ms;
  return py::make_tuple(q, d);
}
```

**调用效果**：

```python
q, info = robot.ik(pose, seed=q0, return_info=True)
if not info["converged"]:
    print(f"未收敛，最近解残差 {info['position_error']*1000:.2f} mm，"
          f"后端 {info['backend']}，耗时 {info['solve_time_ms']:.2f} ms")
```

---

### 8.3 P0-4：`timeout` 改硬预算

**目标**：AUTO 后端的总耗时不超过 `timeout`，到点立即返回当前最优解，不再三段预算叠加。

**当前问题**：[fibo_motion_common.cpp:567-591](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/fibo_motion_common.cpp#L567-L591) 的 AUTO 顺序是 MS-DLS 快跑(5ms) → TRAC(全 timeout) → MS-DLS(全 timeout)，最坏情况 `5ms + timeout + timeout`。

**改动**：在 `solveIKLocked` 入口记录 `deadline = now + timeout`，每个子调用传入剩余预算：

```cpp
const auto deadline = std::chrono::steady_clock::now()
                    + std::chrono::duration<double>(params.timeout);

// MS-DLS 快跑
IkParams quick = params;
quick.timeout = std::min(params.timeout, 0.005);
if (solveMsdlsUnlocked(r, target_tip, seed, quick, out)) return FIBO_OK;

// 剩余预算给 TRAC
const double rem = std::chrono::duration<double>(deadline - now()).count();
if (!has_fixed && rem > 0) {
  IkParams trac_p = params;
  trac_p.timeout = rem;
  if (solveTracUnlocked(r, target_tip, seed, trac_p, out)) return FIBO_OK;
}

// 最后 MS-DLS 用剩余预算
const double rem2 = std::chrono::duration<double>(deadline - now()).count();
if (rem2 > 0) {
  IkParams ms_p = params;
  ms_p.timeout = rem2;
  if (solveMsdlsUnlocked(r, target_tip, seed, ms_p, out)) return FIBO_OK;
}
```

配合 8.1 的"失败回写最近解"，到点后 `out` 里已有最佳近似，直接返回 `FIBO_ERR_IK_NOT_CONVERGED`。

**MS-DLS 侧**：`MsdlsIKSolver::solve` 已有 `timeout` 参数，确认它在迭代循环里检查 `elapsed > timeout` 就 break（保留当前 best）。如果没有，需要在 `motion_ik_core/src/msdls_ik_solver.cpp` 的循环里加检查。

**预期效果**：265 帧最大耗时从 20.8 ms 降到 ≤ `timeout`（默认 50 ms，或用户设的更小值如 5 ms），P95 基本不变。

---

### 8.4 P0-2：建链级锁关节，让解析解在 6 轴 URDF 上可用

**目标**：`Robot(fixed_joints=["gripper"])` 在 `ChainModel::build` 阶段就把夹爪关节标记为 fixed，使 `analyticJoints()` 返回干净的 5 轴链，解析解得以启用。

**改动文件**：
1. `fibo_motion.h` — `fibo_robot_options_t` 加 `fixed_joints`
2. `chain_model.hpp` / `chain_model.cpp` — `ChainModel::build` 接受 `fixed_joints`
3. `fibo_motion_robot.cpp` — 透传
4. `bindings.cpp` — `Robot(fixed_joints=...)`

**步骤 1：`fibo_robot_options_t` 加字段**

```c
typedef struct fibo_robot_options {
  const char* base_link;
  const char* tip_link;
  int verbose;
  const char* analytic_model;
  const char* fixed_joints;  /**< 新建：逗号分隔的关节名，建链时视为 fixed */
} fibo_robot_options_t;
```

**步骤 2：`ChainModel::build` 接受 fixed 列表**

当前 `ChainSegment` 有 `bool active` 字段（[chain_model.hpp:49](file:///c:/fibo/so101/fibo_motion/src/fibo_motion_sdk/src/chain_model.hpp#L49)）。在 `build` 遍历 URDF 关节时，如果关节名在 `fixed_joints` 列表中，强制 `active = false`，并把该关节的变换 bake 进 `T_fixed`：

```cpp
bool ChainModel::build(const urdf::ModelInterface& model, const std::string& base,
                       const std::string& tip, const std::vector<std::string>& fixed_names) {
  ...
  for (auto& joint : joints_from_base_to_tip) {
    ChainSegment seg;
    seg.name = joint->name;
    ...
    const bool user_fixed = std::find(fixed_names.begin(), fixed_names.end(), joint->name) != fixed_names.end();
    seg.active = (joint->type == urdf::Joint::REVOLUTE || joint->type == urdf::Joint::CONTINUOUS
                  || joint->type == urdf::Joint::PRISMATIC) && !user_fixed;
    if (!seg.active) {
      // 把该关节的零位变换并入上一段的 T_fixed
      prev.T_fixed = prev.T_fixed * seg.T_local;
      continue;  // 不加入 segments_
    }
    segments_.push_back(seg);
  }
}
```

> 关键点：把用户锁定的关节从 `segments_` 中移除并把它的零位变换 bake 进前一段，这样 `dof()` 返回 5，`analyticJoints()` 返回 5 个关节，解析模型的几何自检能通过。

**步骤 3：`fibo_robot_create_from_file` 解析 `fixed_joints` 字符串**

在 `fibo_motion_robot.cpp` 的创建函数里，把 `options.fixed_joints` 按逗号 split 成 `std::vector<std::string>`，传给 `ChainModel::build`。

**步骤 4：Python 绑定**

```cpp
Robot(py::object urdf_path, ..., py::object fixed_joints) {
  ...
  std::string fixed_str;
  if (!fixed_joints.is_none()) {
    if (py::isinstance<py::list>(fixed_joints)) {
      auto lst = fixed_joints.cast<py::list>();
      for (auto it : lst) {
        if (!fixed_str.empty()) fixed_str += ",";
        fixed_str += it.cast<std::string>();
      }
    } else {
      fixed_str = fixed_joints.cast<std::string>();
    }
  }
  opt.fixed_joints = fixed_str.empty() ? nullptr : fixed_str.c_str();
}
```

**验证**：

```python
r = fm.Robot(urdf, fixed_joints=["6"])   # 6 = 夹爪关节名
print(r.analytic_model)   # 期望: "fibo_robot_0_1" 而非 "none"
print(r.dof)              # 期望: 5
```

若解析模型几何自检仍失败（SO-101 的 5 轴构型可能不是 X-X-X-Y-Z），则需确认 `analytic_model` 提示参数或在 `chain_model.cpp` 里补充对 SO-101 构型的识别。这一步需要看 `AnalyticIKSolver::init` 的判别逻辑，可能需要新增一个 5 轴构型的解析解模板。

**风险**：改动 `ChainModel::build` 会影响所有依赖 `segments_` 的地方（FK、Jacobian、碰撞检测）。必须跑全套 ctest（9 项）和 Python 测试（14 组）确认无回归。

---

### 8.5 P1-1：内置限位放宽 `Robot(limit_pad_deg=...)`

**目标**：不再需要用户自己改 URDF 就能放宽限位。

**改动文件**：`fibo_motion.h`、`chain_model.cpp`、`bindings.cpp`

**方案**：`ChainModel::build` 接受 `double limit_pad`（弧度），在读取 URDF 的 `<limit lower=.. upper=..>` 后：

```cpp
seg.lower = joint->limit->lower - limit_pad;
seg.upper = joint->limit->upper + limit_pad;
```

`fibo_robot_options_t` 加 `double limit_pad;`（0 = 不放宽）。Python `Robot(limit_pad_deg=5.0)` 内部转弧度传入。

**优点**：与 8.4 的 `fixed_joints` 一样在 `ChainModel::build` 阶段处理，一次构造搞定，不需要临时文件。

---

### 8.6 P1-2：导出错误码枚举

**目标**：Python 侧可以写 `except fm.FiboError as e: if e.status == fm.Status.IK_NOT_CONVERGED`。

**改动文件**：`bindings.cpp`

在 `PYBIND11_MODULE` 里加：

```cpp
py::enum_<fibo_status_t>(m, "Status")
    .value("OK", FIBO_OK)
    .value("IK_NO_SOLUTION", FIBO_ERR_IK_NO_SOLUTION)
    .value("IK_NOT_CONVERGED", FIBO_ERR_IK_NOT_CONVERGED)
    .value("TIMEOUT", FIBO_ERR_TIMEOUT)
    ...
    .export_values();

py::enum_<fibo_error_detail_t>(m, "Detail")
    .value("IK_NO_SOLUTION", FIBO_DETAIL_IK_NO_SOLUTION)
    .value("IK_NOT_CONVERGED", FIBO_DETAIL_IK_NOT_CONVERGED)
    .value("JOINT_LIMIT", FIBO_DETAIL_JOINT_LIMIT)
    ...
    .export_values();
```

同时把 `FiboError` 的 `code` / `detail` 属性暴露为 `fm.Status` / `fm.Detail` 类型（而非裸 int），方便比较和打印。

---

### 8.7 P1-4：参数静默失效 → 显式告警

**目标**：`solve_type` 在非 TRAC 后端、`position_only` 在非 MS-DLS、`use_analytic` 无解析模型时，发出 `RuntimeWarning`。

**改动文件**：`bindings.cpp` 的 `ik()`

```cpp
const int backend = parse_backend(backend_str);
if (solve_type != 0 && backend != FIBO_IK_BACKEND_TRAC_IK
                   && backend != FIBO_IK_BACKEND_AUTO) {
  PyErr_WarnEx(PyExc_RuntimeWarning,
      "solve_type 只在 trac_ik 后端生效，当前 backend 下将被忽略", 1);
}
if (position_only && backend == FIBO_IK_BACKEND_TRAC_IK) {
  PyErr_WarnEx(PyExc_RuntimeWarning,
      "position_only 只在 MS-DLS 后端生效", 1);
}
if (use_analytic) {
  // Robot 构造时记录 analytic 是否可用
  if (!analytic_ok_) {
    PyErr_WarnEx(PyExc_RuntimeWarning,
        "当前机器人构型无解析解模型，use_analytic 将被忽略", 1);
  }
}
```

---

### 8.8 P1-5：`fixed_joints` 接受 list[str]

**目标**：Python 侧传 `["joint1", "joint2"]` 而非 `"joint1,joint2"`。

**改动文件**：`bindings.cpp` 的 `ik()` 和 `Robot()` 构造

```cpp
std::string fixed_str;
if (!fixed_joints.is_none()) {
  if (py::isinstance<py::list>(fixed_joints)) {
    for (auto it : fixed_joints.cast<py::list>()) {
      if (!fixed_str.empty()) fixed_str += ",";
      fixed_str += it.cast<std::string>();
    }
  } else if (py::isinstance<py::str>(fixed_joints)) {
    fixed_str = fixed_joints.cast<std::string>();
  }
}
opt.fixed_joints = fixed_str.empty() ? nullptr : fixed_str.c_str();
```

---

### 8.9 P2-1：消除两阶段调用

**目标**：`fk_all` / `scurve` / `plan_*` 只进 C 一次。

**方案**：C 层函数支持 `out_count` 出参，调用方先传 `out=nullptr, &count` 拿大小，再分配空间传 `out=buf`。这已经是当前模式。问题在于 Python 层调了两次。优化方式：在 C 层把"查大小 + 填充"合并成一个内部函数，Python 层只调一次：

```cpp
// 伪代码：C 层新增
FIBO_API fibo_status_t fibo_fk_all_v(const fibo_robot_t* robot, const double* q,
                                     double* out_pos,   // 可传 nullptr
                                     double* out_rot,   // 可传 nullptr
                                     int* out_count);    // 实际关节数
```

Python 层：

```cpp
std::vector<double> pos(n * 3), rot(n * 9);   // 直接按 dof 分配（fk_all 关节数 == dof）
fibo_fk_all_v(handle_, q.data(), pos.data(), rot.data(), &count);
return py::make_tuple(arr2(pos, count, 3), arr2(rot, count, 9));
```

> `fk_all` 的关节数等于 `dof`，可以直接分配，不需要先查 size。`scurve` 的点数不确定，仍需两阶段，但可以在 C 层一次性完成（内部先算点数再填，不暴露给 Python）。

---

### 8.10 P2-2：批量 IK `ik_batch`

**目标**：一次调用处理 N 个位姿，摊薄 Python→C 开销，支持跨帧 seed 传递。

**新增 C 函数**：

```c
FIBO_API fibo_status_t fibo_solve_ik_batch(
    const fibo_robot_t* robot,
    const fibo_pose_t* targets,     // N 个位姿
    const double* seeds,            // N 个 seed（可为 nullptr）
    int n,
    const fibo_ik_options_t* options,
    double* out_q,                  // N * dof
    fibo_ik_info_t* out_info,       // N 个 info（可为 nullptr）
    int tracking_seed);             /**< 1 = 前一帧解作为后一帧 seed */
```

**Python 绑定**：

```python
qs, infos = robot.ik_batch(poses, seeds=None, tracking_seed=True)
# qs.shape == (N, dof)
```

**收益**：265 帧从 265 次 Python 调用降到 1 次，GIL 只释放/重获取 1 次。配合 `tracking_seed=True`，C 内部自动用前一帧解做后一帧 seed，天然适合伺服场景。

---

### 8.11 改动汇总与回归测试

| 阶段 | 改动文件 | 新增/修改 | 风险 | 回归测试 |
|---|---|---|---|---|
| 8.1 | `fibo_motion.h` `fibo_motion_common.cpp` `fibo_motion_ik.cpp` `bindings.cpp` | +1 状态码 +1 detail 码，改 3 函数 | 低（新增状态码，旧接口行为不变） | ctest IK 用例 + SO-101 265 帧 bench |
| 8.2 | `fibo_motion.h` `fibo_motion_common.cpp` `fibo_motion_ik.cpp` `bindings.cpp` | +1 结构体 +1 函数 | 低（纯新增，旧函数不动） | Python `ik(return_info=True)` 单元测试 |
| 8.3 | `fibo_motion_common.cpp` `msdls_ik_solver.cpp` | 改求解循环加 deadline | 中（影响所有后端的耗时行为） | 断言 `max(ms) <= timeout * 1.2` |
| 8.4 | `fibo_motion.h` `chain_model.hpp/.cpp` `fibo_motion_robot.cpp` `bindings.cpp` | `ChainModel::build` 加 fixed 参数 | **高**（影响 FK/Jacobian/碰撞） | 全套 ctest + Python 14 组 + e2e bench 100% |
| 8.5 | `fibo_motion.h` `chain_model.cpp` `bindings.cpp` | 加 limit_pad | 低 | 限位放宽后 FK 一致性测试 |
| 8.6 | `bindings.cpp` | `py::enum_` | 极低 | 打印测试 |
| 8.7 | `bindings.cpp` | `PyErr_WarnEx` | 极低 | 捕获 warning 测试 |
| 8.8 | `bindings.cpp` | list 解析 | 极低 | list / str 两种入参测试 |
| 8.9 | `bindings.cpp` + 各 C 函数 | 合并调用 | 低 | 输出与旧版逐元素比对 |
| 8.10 | 新增 `fibo_solve_ik_batch` + binding | 新函数 | 中 | batch 与逐帧结果逐元素比对 |

**建议顺序**：8.1 → 8.2 → 8.3（第一阶段，风险可控，立竿见影）→ 8.6 → 8.7 → 8.8（纯绑定层，零风险）→ 8.5 → 8.9（小改）→ 8.10（新增）→ 8.4（最高风险，单独一轮，充分测试）。

---

## 九、附录：探针脚本

本报告数据由两个探针脚本产出（均在 `%TEMP%` 下，未入库）：

- `fibo_sdk_probe.py`：各接口耗时、错误码、可见性检查；
- `fibo_gripper_probe.py`：验证夹爪关节是否被当作 IK 自由度（结论：最大 0.75°，影响可忽略）。
