#!/usr/bin/env bash
# 激活 galaxea_flow 的 uv 环境（可选 source ROS 2 Jazzy）
#
#   source examples/galaxea_flow/scripts/env.sh

VENV="${VENV:-$HOME/venvs/galaxea_flow}"
if [ ! -f "${VENV}/bin/activate" ]; then
  echo "未找到 ${VENV}，请先运行 examples/galaxea_flow/scripts/setup_uv.sh" >&2
  return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

if [ -f /opt/ros/jazzy/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
fi
