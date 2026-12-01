# 记录 / 数采

使用 LeRobot 官方 CLI，不需要自定义脚本。默认在仓库根目录执行。

## 前置：标定

```powershell
lerobot-calibrate --robot.type=so101_follower  --robot.port=COM10  --robot.id=follower_arm_R07260614
lerobot-calibrate --teleop.type=so101_leader   --teleop.port=COM9  --teleop.id=leader_arm_R12260614
```

标定文件保存在 `~/.cache/huggingface/lerobot/calibration/`（或 `HF_LEROBOT_HOME` 指定目录），
按 `id` 区分。后续命令中的 `--robot.id` / `--teleop.id` 必须与标定时一致。

## 采集一个数据集

```powershell
lerobot-record `
  --robot.type=so101_follower `
  --robot.port=COM10 `
  --robot.id=follower_arm_R07260614 `
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }" `
  --teleop.type=so101_leader `
  --teleop.port=COM9 `
  --teleop.id=leader_arm_R12260614 `
  --dataset.repo_id=local/so101_pickup `
  --dataset.root=record/datasets/pickup_demo `
  --dataset.num_episodes=5 `
  --dataset.single_task="pick up the object" `
  --dataset.fps=30 `
  --dataset.streaming_encoding=true `
  --dataset.push_to_hub=false `
  --display_data=true
```

采集过程中用键盘控制回合：

- `→` 保存当前回合并进入下一回合
- `←` 丢弃当前回合重录
- `ESC` 结束

产物：

```
record/datasets/pickup_demo/
├─ data/*.parquet
├─ videos/observation.images.wrist/*.mp4
├─ videos/observation.images.top/*.mp4
└─ meta/info.json / episodes / stats.json
```

`meta/stats.json` 需包含 `q01/q99`（π₀.₅ 的 quantile 归一化依赖），0.6.1 的官方 record 会自动生成。

## 常用调整

| 需求 | 参数 |
|---|---|
| 改回合数 | `--dataset.num_episodes=10` |
| 改单回合时长 | `--dataset.episode_time_s=30` |
| 改复位时长 | `--dataset.reset_time_s=10` |
| 换相机序号 | `--robot.cameras` 里的 `index_or_path` |
| 关闭实时可视化 | 去掉 `--display_data=true` |
