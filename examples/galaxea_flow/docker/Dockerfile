# Galaxea R1 Pro + LeRobot 运行环境
#
# 基于 ROS 2 Jazzy（Ubuntu 24.04，Python 3.12），同时具备 rclpy 与 LeRobot 0.7。
# 建议在 x86_64 工作站构建；Jetson 请参考仓库 docker/Dockerfile.jetson（不含 ROS 2）。
#
# 构建（在 lerobot 仓库根目录）：
#   docker build -f examples/galaxea_flow/docker/Dockerfile -t galaxea-flow .
#
# 国内镜像：
#   docker build \
#     --build-arg BASE_IMAGE=docker.m.daocloud.io/ros:jazzy-ros-base \
#     -f examples/galaxea_flow/docker/Dockerfile -t galaxea-flow .

ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG ROS_APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu
ARG DEBIAN_FRONTEND=noninteractive

# Ubuntu 24.04 使用 deb822 源文件
RUN if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
        sed -i "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; \
                s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" \
            /etc/apt/sources.list.d/ubuntu.sources; \
    elif [ -f /etc/apt/sources.list ]; then \
        sed -i "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; \
                s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi \
    && if [ -f /etc/apt/sources.list.d/ros2.sources ]; then \
        sed -i "s|http://packages.ros.org/ros2/ubuntu|${ROS_APT_MIRROR}|g" \
            /etc/apt/sources.list.d/ros2.sources; \
    elif [ -f /etc/apt/sources.list.d/ros2-latest.list ]; then \
        sed -i "s|http://packages.ros.org/ros2/ubuntu|${ROS_APT_MIRROR}|g" \
            /etc/apt/sources.list.d/ros2-latest.list; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        curl git ffmpeg libgl1 libglib2.0-0 \
        "ros-${ROS_DISTRO}-rmw-fastrtps-cpp" \
    && rm -rf /var/lib/apt/lists/*

# uv + 国内 PyPI 镜像
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"
ENV UV_DEFAULT_INDEX="${PIP_INDEX}"

WORKDIR /workspace/lerobot
COPY . /workspace/lerobot

# 独立 venv，--system-site-packages 让 rclpy 可见
RUN uv venv --python /usr/bin/python3 --system-site-packages /opt/venv \
    && . /opt/venv/bin/activate \
    && uv pip install --index-url "${PIP_INDEX}" -e ".[core_scripts,training]" \
    && uv pip install --index-url "${PIP_INDEX}" -r examples/galaxea_flow/requirements.txt

ENV PATH="/opt/venv/bin:${PATH}"
ENV HF_ENDPOINT=https://hf-mirror.com
ENV PYTHONUNBUFFERED=1

CMD ["bash"]
