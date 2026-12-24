# Home Service Robot Simulation Workspace (`home_robot_ws`)

基于 ROS 2 Humble + Gazebo Classic 11 + YOLOv8 + DeepSeek 大模型的家庭服务机器人仿真工作空间（Monorepo）。

---

## 1. 功能包职责一览（`src/`）

| 包名 | 一句话职责 |
| :--- | :--- |
| `home_world` | 提供 5 功能区家庭公寓 Gazebo 场景、水果/写实人物 3D 模型及动态人物巡逻控制器 |
| `robot_description` | 定义差速底盘、LiDAR/IMU/RGB-D 传感器、4-DOF 机械臂与夹爪 URDF/Xacro 及 `ros2_control` 配置 |
| `robot_navigation` | 提供静态户型地图、`slam_toolbox` 建图、自动巡航建图脚本、Nav2 参数及激光代价地图时间戳中继 |
| `robot_perception` | 提供 RGB-D + YOLOv8（ONNX/PT/HSV 备用）水果与人物 3D 定位节点、持物校验及多视角采图打标器 |
| `robot_manipulation` | 提供 4-DOF 解析逆运动学、机械臂抓取/放置控制节点、静态地图安全网格及短距动态人物跟随节点 |
| `robot_llm_planner` | 提供 DeepSeek 中文任务规划客户端、语义记忆地图、交互终端及端到端任务总控编排器 |
| `robot_bringup` | 提供纯仿真启动（`sim_only.launch.py`）、全系统一键启动（`full_system.launch.py`）及 FastDDS 配置 |

---

## 2. 真实环境基线（`ros-vm` 实测）

| 组件 | 基线版本 |
| :--- | :--- |
| 操作系统 | `Ubuntu 22.04.5 LTS` |
| ROS 2 发行版 | `humble` |
| Gazebo Classic | `11.10.2` |
| `ros-humble-gazebo-ros-pkgs` | `3.9.0-1jammy.20261110.113910` |
| `ros-humble-gazebo-ros2-control` | `0.4.10-1jammy.20261110.115950` |
| `ros-humble-navigation2` | `1.1.20-1jammy.20261123.222744` |
| `ros-humble-slam-toolbox` | `2.6.10-1jammy.20261123.222934` |
| Python 核心库（APT 安装） | `cv2 4.8.1`、`numpy 1.26.4`、`PyYAML 5.4.1`、`setuptools 59.6.0` |

---

## 3. 外置权重与大型资源说明

仓库已内置部署推理权重 `src/robot_perception/weights/best.onnx`（11.70 MB），拉取代码后即可直接运行 `opencv_onnx` 视觉推理；训练数据集与中间 `.pt` 权重仍通过 `.gitignore` 忽略，按需外置：

| 目标存放路径 | 文件类型 | 参考体积 | 用途 | 获取方式 / 下载链接 |
| :--- | :--- | :--- | :--- | :--- |
| `src/robot_perception/weights/best.onnx` | ONNX 推理权重 | `11.70 MB` | `perception_node` 默认 OpenCV DNN 推理权重 | **已内置于仓库（克隆即用）** |
| `host_training/home_robot_dataset/` | YOLO 图像与标注集 | `[待确认]` | 宿主机 GPU 重新训练 YOLOv8 用多视角数据集 | `[待填入]` |
| `host_training/runs/.../weights/best.pt` | PyTorch 训练权重 | `5.96 MB` | 宿主机训练产出权重（可选用于 `ultralytics_pt` 后端） | `[待填入]` |
| `host_training/yolo26n.pt` | Ultralytics 校验权重 | `5.29 MB` | Ultralytics 训练 AMP 自动下载校验文件 | `[待填入]` |

---

## 4. 首次接入命令（Ubuntu 22.04 + ROS 2 Humble）

```bash
# 1. 克隆仓库并进入工作空间根目录
git clone <你的私有仓库地址> home_robot_ws
cd home_robot_ws

# 2. 安装 ROS 2 系统依赖（或直接运行 ./setup_vm_env.sh）
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y

# 3. （可选）按需安装非 APT Python 依赖（先确认所用 Python 环境）
# pip install -r requirements.txt

# 4. 编译并加载环境
colcon build --symlink-install
source install/setup.bash

# 5. 配置 DeepSeek API Key（严禁提交到仓库）
cp .env.example .env
export DEEPSEEK_API_KEY="你的密钥"
```

更多仿真启动、SLAM 建图与定量评测命令详见 [VM_OPERATION_GUIDE.md](VM_OPERATION_GUIDE.md)，包间接口见 [docs/interfaces.md](docs/interfaces.md)，团队当前状态见 [docs/status.md](docs/status.md)。

---

## 5. 团队协作约定

- **分支保护**：`main` 分支仅允许通过 Pull Request（PR）合入，禁止直接 `git push origin main`。
- **分支命名**：
  - 新功能：`feat/<包名>-<简述>`（例如 `feat/robot_manipulation-adaptive-place`）
  - 缺陷修复：`fix/<包名>-<简述>`（例如 `fix/robot_navigation-amcl-tf-freeze`）
- **进度同步**：模块改动与测试结果同步更新至根目录 [progress.md](progress.md)（详细协作记录）与 [docs/status.md](docs/status.md)（团队共看看板）。
- **密钥红线**：严禁将 `.env`、`api.txt`、`.deepseek_api_key` 或真实密钥明文提交至 Git。
