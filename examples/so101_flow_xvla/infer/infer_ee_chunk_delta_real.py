#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SO-101 实机推理入口：EE6D chunk-delta 模型 + 实机 URDF + fibo_motion IK。

等价于::

    python infer.py --config configs/infer_ee_chunk_delta_real.yaml <其它参数>

配置见 infer_ee_chunk_delta_real.yaml：URDF 是 make_real_urdf.py 用本机标定
生成的 so101_sim/so101_new_calib_with_handeye_real.urdf，IK 走 fibo_motion。

用法::

    python infer_ee_chunk_delta_real.py                    # 照 yaml 跑
    python infer_ee_chunk_delta_real.py --episodes 1 --no-display
    python infer_ee_chunk_delta_real.py --policy-path <别的 checkpoint>

额外参数会原样透传给 infer.py；若自己再传 --config，以你传的为准。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import infer  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "infer_ee_chunk_delta_real.yaml"

if __name__ == "__main__":
    # 放在最前面，argparse 后者覆盖前者，所以用户自己传的 --config 仍然优先
    sys.argv = [sys.argv[0], "--config", str(DEFAULT_CONFIG), *sys.argv[1:]]
    infer.main()
