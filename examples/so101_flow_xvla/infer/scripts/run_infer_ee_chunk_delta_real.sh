#!/usr/bin/env bash
# SO-101 实机推理入口（打包成 shell 入口，等价于 python infer_ee_chunk_delta_real.py）
#
#   ./scripts/run_infer_ee_chunk_delta_real.sh
#   ./scripts/run_infer_ee_chunk_delta_real.sh --episodes 1 --no-display
#
# 指定解释器（默认有 conda lerobot 环境就用它，否则用 PATH 里的 python）：
#   PYTHON=/path/to/python ./scripts/run_infer_ee_chunk_delta_real.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$HOME/miniconda3/envs/lerobot/python.exe" ]]; then
    PYTHON="$HOME/miniconda3/envs/lerobot/python.exe"
  elif [[ -x "$HOME/miniconda3/envs/lerobot/bin/python" ]]; then
    PYTHON="$HOME/miniconda3/envs/lerobot/bin/python"
  else
    PYTHON="python"
  fi
fi

# 先确认 lerobot / fibo_motion 都在，避免连上电机后才发现缺包
"$PYTHON" - <<'PY'
import importlib
for m in ("lerobot", "fibo_motion", "yaml"):
    try:
        mod = importlib.import_module(m)
    except Exception as e:
        raise SystemExit(f"[错误] 缺少 {m}: {e}")
    print(f"  {m:<12} {getattr(mod, '__version__', 'ok')}")
PY

echo "配置: configs/infer_ee_chunk_delta_real.yaml"
echo "URDF: so101_sim/so101_new_calib_with_handeye_real.urdf"
exec "$PYTHON" infer_ee_chunk_delta_real.py "$@"
