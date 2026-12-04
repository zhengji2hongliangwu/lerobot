# 回放

## 标准方式：`lerobot-replay`

LeRobot 自带回放命令，会读取数据集的 `action` 列并逐帧下发到机器人。需要
Python 3.12 的 LeRobot 环境（`pip install -e ".[core_scripts]"`）：

- 没有现成环境时，直接用示例的 Docker 镜像：
  `bash examples/galaxea_flow/docker/build.sh && bash examples/galaxea_flow/docker/run.sh`
- 或者用 uv：`bash examples/galaxea_flow/scripts/setup_uv.sh`

```bash
lerobot-replay \
  --robot.type=galaxea_r1pro \
  --robot.id=r1pro \
  --robot.config_path=examples/galaxea_flow/replay/robot_replay.yaml \
  --dataset.repo_id=local/r1pro_data \
  --dataset.root=/home/nvidia/jizheng/r1pro-data-convert/output/data \
  --dataset.episode=0
```

说明：

- `robot_replay.yaml` 已经配置为 `arm: both`、腿部命名 `torso_joint1..4`，
  与数据集的 20 维 action 完全一致
- `images.decode: false`、`cameras: []`：回放不需要相机
- 本机/远程只改 YAML 里的 `ros.discovery_server`
- 只回放一个 episode；多回合请分别执行

## 机器人本体 3.10：`replay_sdk.py`（回退）

机器人本体是 ROS 2 Humble + Python 3.10，与 LeRobot 0.7 的 Python 3.12 不兼容，
无法直接运行 `lerobot-replay`。本目录提供一个回退脚本，直接读 parquet 并调用
Galaxea SDK（`robot_sdk_lerobot` 或仓库内的 `galaxea_r1pro`）：

```bash
python replay_sdk.py --dry-run                    # 只检查数据与键
python replay_sdk.py --episodes 0 --yes           # 完整回放
python replay_sdk.py --episodes 0 --max-frames 50 --yes
```

它比标准命令多了：

- 预移动：先小步移动到首帧姿态，避免大跳变
- 回放后打印各关节的 `|cmd - measured|` 峰值
- 结束后保持末帧姿态

配置见 [replay_config.yaml](replay_config.yaml) 与 [robot_replay.yaml](robot_replay.yaml)。

## 回放配置

| 字段 | 含义 |
|---|---|
| `dataset.root` | 数据集根目录（`meta/ data/ videos/`） |
| `dataset.episodes` | 回退脚本回放的回合列表 |
| `robot.config` | 回退脚本使用的机器人 YAML |
| `robot.action_map` | 数据集列名 → 机器人动作键；一致时留空 |
| `replay.fps` | 回退脚本帧率，`null` = 数据集 fps |
| `replay.preposition` | 是否预移动 |
| `replay.preposition_step` | 预移动单步关节增量（rad） |
| `replay.hold_s` | 结束后保持末帧的秒数 |

## 已验证

机器人本体上用 `replay_sdk.py` 完整回放默认数据集：

```
episode 0：386 帧，15 fps，26.0 s
预移动 0.7 s，回放 386/386 帧正常结束
```

夹爪误差峰值约 80，是因为数据里夹爪在一帧内开/合到 0~80，实际夹爪需要几帧完成；
手臂关节峰值误差 ≤0.55 rad，主要来自 15 fps 下的控制器跟随滞后。
