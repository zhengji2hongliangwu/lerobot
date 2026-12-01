# 回放

把数据集里的某一回合动作直接重放到 follower 上，用于检查采集质量。默认在仓库根目录执行。

```powershell
lerobot-replay `
  --robot.type=so101_follower `
  --robot.port=COM10 `
  --robot.id=follower_arm_R07260614 `
  --dataset.repo_id=local/so101_pickup `
  --dataset.root=record/datasets/pickup_demo `
  --dataset.episode=0
```

说明：

- 只连接 follower，不需要 leader 和相机。
- `--dataset.episode` 是回合序号，从 0 开始。
- `--robot.id` 必须与标定时一致，否则读不到标定文件。
