# 与 LeRobot 上游同步

## 分支结构

| 分支 | 作用 |
|---|---|
| `fmaster` | 工作分支：上游 `89236ea0` + 最小日志改动（WandB / SwanLab backend）+ `examples/so101_flow/` |
| `ffeature/so101_flow_xvla` | `fmaster` + `examples/so101_flow_xvla/`（完整 X-VLA 流程） |
| `ftmp/lerobot-upstream` | 官方 [huggingface/lerobot](https://github.com/huggingface/lerobot) `main` 的只读镜像，精确跟踪最新版本 |

- `fmaster` / `ffeature/so101_flow_xvla`：日常开发与实验使用。
- `ftmp/lerobot-upstream`：只用来查看/取用上游最新代码，不在上面写业务代码。

## 为什么 fmaster 不直接跟着最新上游

上游在 `89236ea0` 之后把实验跟踪从 **WandB 换成了 Trackio**：

- 删除 `src/lerobot/common/wandb_utils.py`
- 新增 `src/lerobot/common/trackio_utils.py`、`TrackioConfig`
- 训练入口与配置结构也有较大调整

而 `fmaster` 需要保留 WandB / SwanLab 的最小实现。因此不把 `upstream/main` 整体合进 `fmaster`，
最新上游单独放在 `ftmp/lerobot-upstream`，避免日志功能被上游改动覆盖。

## 更新上游镜像

`ftmp/lerobot-upstream` 已配置为：**pull 来自 `upstream/main`，push 到 `origin`**。

```bash
git fetch upstream
git checkout ftmp/lerobot-upstream
git pull                 # 从 upstream/main 快进
git push                 # 更新 origin/ftmp/lerobot-upstream
```

首次在其他机器上使用：

```bash
git remote add upstream https://github.com/huggingface/lerobot.git
git fetch upstream
```

## 从上游取改动到 fmaster

```bash
git fetch upstream
git log --oneline fmaster..ftmp/lerobot-upstream     # 查看上游新增提交

# 只取需要的改动（推荐）
git checkout fmaster
git cherry-pick <sha>

# 或对与日志无关的模块做局部 merge，再解决冲突
git push origin fmaster
```

同步到完整分支：

```bash
git checkout ffeature/so101_flow_xvla
git merge fmaster
git push origin ffeature/so101_flow_xvla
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

## 如果要完全跟进最新上游

需要把日志后端迁移到上游的 Trackio（或在新版训练入口上重新接入 WandB / SwanLab）。
这属于较大的核心改动，建议单独开分支处理，验证后再合并，不要直接改 `fmaster`。
