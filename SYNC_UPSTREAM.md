# 与 LeRobot 上游同步

## 分支结构（已压缩历史）

| 分支 | 作用 |
|---|---|
| `fmaster` | 单提交快照：SO-101 工作代码（最小 WandB / SwanLab + `examples/so101_flow/`） |
| `ffeature/so101_flow_xvla` | 单提交快照：`fmaster` + `examples/so101_flow_xvla/` |
| `ftmp/lerobot-v0.7.0` | 官方 lerobot **v0.7.0** 源码的只读单提交快照（depth 1），仅作参考，不含 SO-101 示例 |

- 两个分支的历史都已压缩为一个 snapshot commit，仓库体积大幅减小。
- 不再保留 `ftmp/lerobot-upstream` 分支：它的完整上游历史是体积的主要来源。
- 压缩前的完整历史已备份到：
  `C:\fibo\so101\lerobot_history_backup.bundle`

## 查看上游最新代码

`upstream` remote 仍然保留，需要时按需拉取（不要再常驻完整历史）：

```bash
git fetch upstream main
git diff fmaster FETCH_HEAD --stat          # 看上游与当前代码差异
git diff fmaster FETCH_HEAD -- <path>       # 看具体文件
```

需要采用某个上游改动时，手动 apply / cherry-pick 对应 diff。

> 历史已不共享，不能直接 `git merge upstream/main`；如需恢复完整历史，可从备份 bundle 克隆：
> `git clone C:\fibo\so101\lerobot_history_backup.bundle lerobot-full`

## 更新 v0.7.0 参考快照

`ftmp/lerobot-v0.7.0` 是官方 `v0.7.0` 的单提交源码快照（depth 1），不参与业务开发。
需要重建或更新时：

```bash
git fetch --depth=1 upstream refs/tags/v0.7.0:refs/tags/tmp-v0.7.0
git checkout --orphan ftmp/lerobot-v0.7.0 tmp-v0.7.0
git add -A
git commit -m "snapshot: lerobot v0.7.0 (upstream source, depth 1)"
git tag -d tmp-v0.7.0
git push --force origin ftmp/lerobot-v0.7.0
```

## 日志后端（本项目最小实现）

默认 WandB；SwanLab 已包含在 `training` extra 中：

```bash
pip install -e ".[training]"     # wandb / swanlab / accelerate
```

训练时加 `--wandb.backend=swanlab`（或 YAML `wandb.backend: swanlab`）。

核心改动只有两处：

- `src/lerobot/configs/default.py`：`WandBConfig.backend: str = "wandb"`
- `src/lerobot/common/wandb_utils.py`：按 `backend` 初始化 WandB / SwanLab

## 注意

- 压缩历史后，与上游的同步方式是“按需 fetch + 手动 diff/patch”，不再依赖长期保留的上游分支。
- Gitee 免费仓库不支持 LFS；如果推送到 Gitee，需跳过 LFS 上传，`tests/artifacts` 会保留为指针。
