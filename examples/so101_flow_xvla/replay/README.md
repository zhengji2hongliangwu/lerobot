# replay — 数据集动作回放

把录制的 `action` 逐帧下发给 follower，用于验证数据质量或复现动作。只连 follower，
不需要 leader 与相机。

## 命令

```powershell
cd replay

python replay.py                                              # 用 replay_config.yaml 默认值
python replay.py --episodes 0 3 5                             # 回放指定回合
python replay.py --root ../record/datasets/pickup_demo1     # 指定数据集目录
python replay.py --repo-id local/pickup_demo --episodes 2      # 指定 repo_id
python replay.py --config replay_config.yaml                  # 指定配置文件
```

`ESC` / `Ctrl-C` 停止回放并断开机械臂。

## 关节动作 vs 末端动作（自动识别）

回放前读取数据集的 `action` 特征，按 names / 维度自动判断动作空间，**无需改代码**：

| 判定条件 | 动作空间 | 处理 |
|---|---|---|
| names 含 `pos.x_m` / `rot6d.` / `quat.` / `euler.` / `axisangle.` / `rotmat.` | 末端位姿 | 每帧 URDF IK 反解成关节角再下发 |
| 无上述 names，但维度 = 末端列宽且 ≠ 臂关节数 | 末端位姿 | 同上 |
| 其他（如 6 维 `<motor>.pos`） | 关节空间 | 原样回放，与旧版完全一致 |

启动时会打印：

```
末端运动学 : 已启用 xyz_rot6d     ← 或「未启用（仅关节空间）」
[回放中] episode=0, 300 帧, 30 fps, 动作空间=末端位姿(需 IK) ...
```

## 末端动作回放要求

[replay_config.yaml](replay_config.yaml) 的 `ee:` 段必须与**录制时的配置一致**：

```yaml
ee:
  enabled: true
  urdf: ../process/joint_to_ee/SO101_sim/so101_new_calib_with_handeye.urdf
  base_link: base
  end_effector_link: jaw
  pose_format: xyz_rot6d     # 必须与数据集动作列一致
  joint_unit: deg            # 与 follower.use_degrees 对应
  joints:
    shoulder_pan.pos: "1"
    shoulder_lift.pos: "2"
    elbow_flex.pos: "3"
    wrist_flex.pos: "4"
    wrist_roll.pos: "5"
  gripper:
    dataset: gripper.pos
    mode: norm
    min: 0
    max: 100
  ik:                        # 参数含义见 ../record/config.yaml
    max_iters: 30
    tol_pos: 0.0005
    tol_rot: 0.005
    damping: 0.01
    max_dq_deg: 12.0
    use_limits: true
    limit_margin_deg: 1.0
    deadband_deg: 0.25       # 关节命令死区，抑制静止抖动
    max_step_deg: 8.0        # 单帧关节增量上限
```

- 数据集是末端动作但 `ee.enabled: false` → 直接报错，提示补配置。
- IK 由 `IKTracker` 逐帧跟踪：首帧用实测角做种子，之后以上一帧命令做种子，
  避免把舵机读数噪声回灌成命令；IK 内部「位置优先 + 零空间修姿态」。
- 静止抖动仍明显时调大 `deadband_deg`（0.3~0.4）；动作发粘则调小到 0.1。
- 结束后打印 `[IK] 平均 x ms/帧, 最大位置残差 y mm`；残差明显偏大时优先检查
  `pose_format`、`joints` 映射和 URDF 是否与录制时一致。

## 速度

IK 单帧实测约 **0.75 ms（冷启动）/ 0.13 ms（热启动）**，远低于 30Hz 的 33.3 ms 帧周期，
回放节拍由 `replay.fps` 决定，不受 IK 影响。

## 配置速查

| 字段 | 含义 |
|---|---|
| `dataset.root` | 数据集目录 |
| `dataset.repo_id` | 数据集标识（仅作加载标识） |
| `dataset.episodes` | 要回放的回合列表 |
| `replay.fps` | 回放帧率，`null` = 用数据集 fps；建议与录制一致 |
| `replay.episode_interval_s` | 回合间停顿秒数，便于复位场景 |
| `follower.port` / `follower.id` | 从动臂串口与设备标识 |
| `follower.max_relative_target` | 单步位移限幅，`null` = 不限 |
