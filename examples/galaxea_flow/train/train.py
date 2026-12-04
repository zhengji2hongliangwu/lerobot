#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Galaxea R1 Pro 训练入口（YAML 驱动）。

读取 ``train_act.yaml`` 后切换到仓库根目录，并把配置交给 LeRobot 官方的
``lerobot.scripts.lerobot_train``，不在本脚本复制训练逻辑。

用法（仓库根目录）::

    python examples/galaxea_flow/train/train.py
    python examples/galaxea_flow/train/train.py --steps=5000 --batch_size=4
    python examples/galaxea_flow/train/train.py --config examples/galaxea_flow/train/train_act.yaml

X-VLA 等需要注入额外预处理步骤的模型，请参考 ``so101_flow_xvla`` 分支的
``train/xvla_train.py`` 写法，在本目录另加入口。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from lerobot.scripts import lerobot_train

REPO_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Galaxea R1 Pro 训练（LeRobot train 封装）")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train_act.yaml"))
    args, remaining = parser.parse_known_args()

    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        parser.error(f"配置文件不存在: {config_path}")

    # 让 yaml 里的相对路径（output_dir 等）始终相对仓库根目录解析
    os.chdir(REPO_ROOT)

    # 复用官方 CLI 的参数解析与插件注册，剩余参数原样透传（优先级高于 yaml）
    sys.argv = ["lerobot-train", "--config_path", str(config_path), *remaining]
    lerobot_train.main()


if __name__ == "__main__":
    main()
