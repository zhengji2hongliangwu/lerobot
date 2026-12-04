#!/usr/bin/env bash
# 运行 Galaxea 容器
#   ./run.sh          # 进入 bash
#   ./run.sh bash -lc 'lerobot-replay --help'
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
IMAGE="${IMAGE:-galaxea-flow:latest}"
DATA_ROOT="${DATA_ROOT:-/home/nvidia/jizheng/r1pro-data-convert/output/data}"

docker run --rm -it \
  --network host \
  --ipc host \
  -v "${REPO_ROOT}":/workspace/lerobot \
  -v "${DATA_ROOT}":"${DATA_ROOT}":ro \
  "${IMAGE}" "$@"
