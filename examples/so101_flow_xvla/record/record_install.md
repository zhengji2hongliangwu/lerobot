
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install ffmpeg=7.1.1 -c conda-forge

cd lerobot-0.6.1

pip install -e ".[core_scripts]"
pip install -e ".[feetech]"
pip install -e ".[dataset]"
pip install -e ".[viz]"

lerobot-find-port # 查找串口 windows COM 开头 ；linux 是个地址例如/dev/ttyUSB0
lerobot-find-cameras # 查找相机；windows 是个数字 ；linux 是个地址例如/dev/video0

lerobot-calibrate --teleop.type=so101_leader --teleop.port="COM10" --teleop.id=my_awesome_leader_arm


lerobot-record # 记录
