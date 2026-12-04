# Galaxea R1 Pro 最小流程（examples）

本目录是 Galaxea R1 Pro 的数据闭环示例，位于 lerobot 仓库的 `examples/` 下：

```
数据转换 → 回放 → 质量评估 → 数据裁剪 → 可视化 → 训练 → 实机推理
```

数据格式为 LeRobot v3.0（`meta/` + `data/` + `videos/`）。本示例的默认数据集：

```
/home/nvidia/jizheng/r1pro-data-convert/output/data
```

## 目录

```
examples/galaxea_flow/
├─ docker/     镜像构建与运行脚本（ROS 2 Jazzy + LeRobot）
├─ scripts/    uv Python 3.12 环境脚本
├─ robot.yaml  录制/推理共用的机器人接口（相机开启 + torso_joint1..4）
├─ record/     采集入口（record.py + record.yaml；原始数据转换见 README）
├─ replay/     数据集动作回放（含独立机器人 YAML）
├─ quality/    状态质量测量与筛选
├─ process/    静止段裁剪（只重写 meta，不重编码视频）
├─ visualize/  数据集可视化
├─ train/      训练入口（train.py + train_act.yaml，ACT / π₀.₅）
└─ infer/      实机推理入口（infer.py + infer.yaml）
```

## 环境

三种方式任选。国内网络默认使用清华镜像，可用 `PIP_INDEX` / `UV_DEFAULT_INDEX` /
`APT_MIRROR` 覆盖。

### 方式 A：Docker（推荐，标准回放/训练）

基于 ROS 2 Jazzy（Ubuntu 24.04，Python 3.12），同时有 `rclpy` 和 LeRobot：

```bash
bash examples/galaxea_flow/docker/build.sh
bash examples/galaxea_flow/docker/run.sh
```

容器启动后直接执行：

```bash
lerobot-replay \
  --robot.type=galaxea_r1pro \
  --robot.id=r1pro \
  --robot.config_path=examples/galaxea_flow/replay/robot_replay.yaml \
  --dataset.repo_id=local/r1pro_data \
  --dataset.root=/home/nvidia/jizheng/r1pro-data-convert/output/data \
  --dataset.episode=0
```

- `run.sh` 已使用 `--network host`、`--ipc host`，并把数据集以只读方式挂载
- Docker Hub 拉取慢时可指定国内基础镜像：
  `BASE_IMAGE=docker.m.daocloud.io/ros:jazzy-ros-base bash examples/galaxea_flow/docker/build.sh`
- 该镜像面向 x86_64 工作站；Jetson 上没有可用的 cp312 ROS 2 Jazzy，机器人本体请用方式 C

### 方式 B：uv 独立 Python 3.12 环境

```bash
bash examples/galaxea_flow/scripts/setup_uv.sh
source examples/galaxea_flow/scripts/env.sh
```

- 默认创建 `~/venvs/galaxea_flow`，可用 `VENV=...` 覆盖
- 自动安装 LeRobot 的 `core_scripts`、`training` 和示例依赖
- 在 ROS 2 Jazzy 工作站上，`env.sh` 会自动 source `/opt/ros/jazzy/setup.bash`
- Jetson/aarch64 上 `torchcodec` 可能没有可用轮子：回放建议用方式 C；训练可参考
  仓库的 `docker/Dockerfile.jetson`（不含 ROS 2）

### 方式 C：机器人本体 Python 3.10（回退回放）

机器人本体的 ROS 2 Humble 使用 Python 3.10，与 LeRobot 0.7 不兼容。本体上直接用
Galaxea SDK 的回退脚本：

```bash
source ~/venvs/robot_sdk/bin/activate
source /home/nvidia/jizheng/robot_sdk_lerobot/scripts/env.sh
cd /home/nvidia/jizheng/lerobot
python examples/galaxea_flow/replay/replay_sdk.py --episodes 0 --yes
```

- **回放**：标准方式用 `lerobot-replay`；本体 3.10 用 `replay_sdk.py`
- **训练/可视化**：在工作站（方式 A 或 B）运行

## 远程工作站连接机器人

机器人地址（`hostname -I`）：`wlan0 10.25.20.96`（与远程机器 `10.25.20.150`
同网段）、`eth0 192.168.2.150`、`ap0 192.168.80.1`；发现服务监听
`0.0.0.0:11811`。

远程机器只改 [robot.yaml](robot.yaml)：

```yaml
ros:
  discovery_server: 10.25.20.96:11811
  domain_id: null
  rmw: rmw_fastrtps_cpp
  localhost_only: false          # 远程必须 false
  fastdds_profile: null          # 远程必须 null
```

回放用的 [replay/robot_replay.yaml](replay/robot_replay.yaml) 同样只改
`discovery_server`；本机运行时保持 `127.0.0.1:11811`。

远程机器需要 Python 3.12 + ROS 2 Jazzy（或本目录 Docker）。`infer.py`/`record.py`
会按 YAML 自动设置 DDS 环境，下面的 export 只用于 `ros2` 命令行验证：

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISCOVERY_SERVER=10.25.20.96:11811
unset ROS_DOMAIN_ID
ros2 topic list | grep feedback_arm_right
ros2 topic hz /hdas/feedback_arm_right
```

控制前先 `galaxea --sdk stop vr_teleoperation`；首次远程控制把
`max_relative_target` 调到 `0.02`~`0.05`，清空周围 1.5 m。`wlan0` 是 DHCP，
IP 可能变化，先用 `hostname -I` 确认。有防火墙时至少放行 UDP 11811；DDS 数据
端口是动态的，建议两台机器同网段直连。

## 快速开始

标准回放（Python 3.12 + LeRobot 环境）：

```bash
lerobot-replay \
  --robot.type=galaxea_r1pro \
  --robot.id=r1pro \
  --robot.config_path=examples/galaxea_flow/replay/robot_replay.yaml \
  --dataset.repo_id=local/r1pro_data \
  --dataset.root=/home/nvidia/jizheng/r1pro-data-convert/output/data \
  --dataset.episode=0
```

机器人本体 Python 3.10 的回退方式：

```bash
cd examples/galaxea_flow/replay

# 1. 只检查数据与键，不动机器人
python replay_sdk.py --dry-run

# 2. 回放 episode 0
python replay_sdk.py --episodes 0 --yes

# 3. 只回放前 50 帧
python replay_sdk.py --episodes 0 --max-frames 50 --yes
```

本机/远程切换只改 [replay/robot_replay.yaml](replay/robot_replay.yaml) 里的
`ros.discovery_server`：

```yaml
ros:
  discovery_server: 127.0.0.1:11811     # 本机
  # discovery_server: 192.168.2.150:11811   # 远程有线
  # discovery_server: 192.168.80.1:11811    # 机器人 AP
```

## 采集 / 训练 / 推理入口

三个目录都自带入口脚本与 YAML，脚本只负责构造配置并调用 LeRobot 官方 API：

```bash
python examples/galaxea_flow/record/record.py   # 采集（需已注册 teleop）
python examples/galaxea_flow/train/train.py     # ACT 微调
python examples/galaxea_flow/infer/infer.py     # 实机推理
```

- 机器人接口统一在 [robot.yaml](robot.yaml)（相机开启、`torso_joint1..4`）
- 采集说明与 teleop 限制见 [record/README.md](record/README.md)
- 训练参数见 [train/README.md](train/README.md)
- 推理参数见 [infer/README.md](infer/README.md)

## 已验证

- 数据集：1 个 episode，386 帧，15 fps，20 维 action（双臂 + 双夹爪 + 躯干 4 关节）
- 完整回放（`replay_sdk.py` 回退）：386 帧 / 26.0 s，15 fps，正常结束并保持末帧
- 质量脚本：`compute_state_features.py` → `good=1`，可生成 `states_quality.json`

## 数据约定

- `observation.state` / `action` 均为 20 维，列名：
  `left_arm_joint1..7`、`left_gripper`、`right_arm_joint1..7`、`right_gripper`、
  `torso_joint1..4`（均以 `.pos` 结尾）
- 图像：`observation.images.wrist_left` / `wrist_right` / `head_left` / `head_right`
- 可选：在 [robot.yaml](robot.yaml) 的 `robot.state.keys` 中自定义
  `observation.state` 的键集合与顺序（不配置 = 当前 `arm` / `legs` 决定的全部键）；
  该配置只影响 state，动作空间保持不变。
- 回放 YAML 把腿部逻辑名配成 `torso_joint*`，与数据列一一对应
