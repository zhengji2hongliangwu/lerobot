#!/usr/bin/env bash
# 构建 Galaxea 运行镜像（在 lerobot 仓库根目录执行）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

IMAGE="${IMAGE:-galaxea-flow:latest}"
BASE_IMAGE="${BASE_IMAGE:-ros:jazzy-ros-base}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
APT_MIRROR="${APT_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/ubuntu}"
ROS_APT_MIRROR="${ROS_APT_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu}"

echo "base : ${BASE_IMAGE}"
echo "image: ${IMAGE}"
echo "pip  : ${PIP_INDEX}"

docker build \
  -f examples/galaxea_flow/docker/Dockerfile \
  --build-arg BASE_IMAGE="${BASE_IMAGE}" \
  --build-arg PIP_INDEX="${PIP_INDEX}" \
  --build-arg APT_MIRROR="${APT_MIRROR}" \
  --build-arg ROS_APT_MIRROR="${ROS_APT_MIRROR}" \
  -t "${IMAGE}" \
  .
