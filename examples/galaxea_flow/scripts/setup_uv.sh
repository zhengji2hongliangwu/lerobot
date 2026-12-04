#!/usr/bin/env bash
# 用 uv 创建独立 Python 3.12 环境（默认 ~/venvs/galaxea_flow）
#
# 用法：
#   bash examples/galaxea_flow/scripts/setup_uv.sh
#   VENV=~/venvs/r1pro PY_VERSION=3.12 bash examples/galaxea_flow/scripts/setup_uv.sh
#
# 国内镜像默认使用清华 PyPI；可用 UV_DEFAULT_INDEX 覆盖。
set -euo pipefail

export PATH="$HOME/.local/bin:${PATH}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV="${VENV:-$HOME/venvs/galaxea_flow}"
PY_VERSION="${PY_VERSION:-3.12}"
INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export UV_DEFAULT_INDEX="${INDEX}"

cd "${REPO_ROOT}"

if command -v "python${PY_VERSION}" >/dev/null 2>&1; then
  PYTHON="$(command -v "python${PY_VERSION}")"
else
  PYTHON="${PY_VERSION}"   # 交给 uv 自动查找/下载 Python
fi

echo "venv   : ${VENV}"
echo "python : ${PYTHON}"
echo "index  : ${INDEX}"

# --system-site-packages：在 ROS 2 Jazzy 工作站上让 rclpy 可见
uv venv --python "${PYTHON}" --system-site-packages "${VENV}"

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

uv pip install --index-url "${INDEX}" -e ".[core_scripts,training]"
uv pip install --index-url "${INDEX}" -r examples/galaxea_flow/requirements.txt

echo
echo "完成。使用前："
echo "  source ${VENV}/bin/activate"
echo "  source /opt/ros/jazzy/setup.bash   # 仅标准 replay / 真机控制需要"
