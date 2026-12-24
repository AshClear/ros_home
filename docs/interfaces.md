# 模块间接口说明（`docs/interfaces.md`）

> 严格提取自 `src/` 现有源码、launch、URDF 与 YAML 配置；未在代码中显式写明处标 `[待确认]`。

---

## 1. 主要 Topic 接口

| Topic 名称 | 消息类型 | 发布方（包 / 节点） | 订阅方（包 / 节点） | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `/scan` | `sensor_msgs/msg/LaserScan` | `robot_description` (`lidar_plugin`, 15 Hz) | `robot_navigation` (`amcl`, `scan_costmap_relay`)、`robot_manipulation` (`human_follower_node`)、`robot_llm_planner` (`task_orchestrator`) | 360° 激光扫描（`range_min=0.25 m`） |
| `/scan_costmap` | `sensor_msgs/msg/LaserScan` | `robot_navigation` (`scan_costmap_relay`) | `robot_navigation` (`local_costmap`, `global_costmap`) | 经 `odom/map` TF 可用性门控后的代价地图激光源（`RELIABLE`） |
| `/odom` | `nav_msgs/msg/Odometry` | `robot_description` (`diff_drive`, 50 Hz) | `robot_navigation` (`bt_navigator`, `velocity_smoother`) | 差速底盘里程计 |
| `/imu` | `sensor_msgs/msg/Imu` | `robot_description` (`imu_plugin`, 100 Hz) | `[待确认]`（当前业务节点未直接订阅） | 机载 IMU 数据 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | `robot_navigation` (Nav2 `velocity_smoother` / `controller_server`)、`robot_manipulation` (`human_follower_node`)、`robot_llm_planner` (`task_orchestrator`) | `robot_description` (`diff_drive`) | 差速底盘速度指令（分时互斥控制） |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | `robot_description` (`camera_controller`, 4 Hz, 1280×720) | `robot_perception` (`perception_node`, `dataset_collector`) | RGB 彩色图像 |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | `robot_description` (`camera_controller`, 4 Hz) | `robot_perception` (`perception_node`, `dataset_collector`) | 深度图像 |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | `robot_description` (`camera_controller`) | `robot_perception` (`perception_node`, `dataset_collector`) | 相机内参与 `frame_id` |
| `/map` | `nav_msgs/msg/OccupancyGrid` | `robot_navigation` (`map_server` / `slam_toolbox`) | `robot_navigation` (`amcl`, `local_costmap`, `global_costmap`)、`robot_manipulation` (`human_follower_node`)、`robot_llm_planner` (`task_orchestrator`) | 静态栅格地图（`TRANSIENT_LOCAL`） |
| `/perception/detections` | `std_msgs/msg/String` (JSON) | `robot_perception` (`perception_node`) | `robot_manipulation` (`human_follower_node`)、`robot_llm_planner` (`task_orchestrator`) | 检出水果/人物类别、置信度、深度及 `pos_base`/`pos_map` |
| `/perception/grasp_verified` | `std_msgs/msg/Bool` | `robot_perception` (`perception_node`) | `robot_manipulation` (`manipulation_node`) | 视觉持物校验标志 |
| `/perception/debug_image` | `sensor_msgs/msg/Image` | `robot_perception` (`perception_node`) | RViz / 调试工具（无订阅时跳过发布） | 带检测框可视化图像 |
| `/arm_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | `robot_manipulation` (`manipulation_node`) | `robot_description` (`gazebo_ros2_control` / `arm_controller`) | 4-DOF 机械臂关节轨迹 |
| `/gripper_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | `robot_manipulation` (`manipulation_node`) | `robot_description` (`gazebo_ros2_control` / `gripper_controller`) | 平行二指夹爪轨迹 |
| `/joint_states` | `sensor_msgs/msg/JointState` | `robot_description` (`joint_state_broadcaster`) | `robot_state_publisher` | 机械臂与夹爪关节状态 |
| `/manipulation/cmd` | `std_msgs/msg/String` (JSON) | `robot_llm_planner` (`task_orchestrator`) | `robot_manipulation` (`manipulation_node`) | 机械臂动作命令（`grasp`/`place`/`stow`/`simulate_drop`，含 `req_id`） |
| `/manipulation/result` | `std_msgs/msg/String` (JSON) | `robot_manipulation` (`manipulation_node`) | `robot_llm_planner` (`task_orchestrator`) | 机械臂执行结果（按 `req_id` 匹配） |
| `/manipulation/released` | `std_msgs/msg/String` (`req_id`) | `robot_manipulation` (`manipulation_node`) | `robot_llm_planner` (`task_orchestrator`) | 放置松爪瞬时信号，触发受控直退 |
| `/follower/cmd` | `std_msgs/msg/String` (JSON) | `robot_llm_planner` (`task_orchestrator`) | `robot_manipulation` (`human_follower_node`) | 短距跟随指令（`follow`/`stop`，含 `req_id`） |
| `/follower/result` | `std_msgs/msg/String` (JSON) | `robot_manipulation` (`human_follower_node`) | `robot_llm_planner` (`task_orchestrator`) | 跟随锁定/退回结果（按 `req_id` 匹配） |
| `/follower/state` | `std_msgs/msg/String` | `robot_manipulation` (`human_follower_node`) | `[待确认]`（当前仅声明发布器） | 跟随状态预留话题 |
| `/user/command` | `std_msgs/msg/String` | `robot_llm_planner` (`user_interface`) | `robot_llm_planner` (`task_orchestrator`) | 用户中文自然语言指令 |
| `/robot/speech` | `std_msgs/msg/String` | `robot_llm_planner` (`task_orchestrator`) | `robot_llm_planner` (`user_interface`) | 机器人回复/澄清语音播报文本 |
| `/orchestrator/state` | `std_msgs/msg/String` (JSON) | `robot_llm_planner` (`task_orchestrator`) | `eval_tools` (`eval_grasp_and_e2e.py`) | 总控任务阶段与 KPI 遥测 |
| `/<person_A..E>/cmd_vel` | `geometry_msgs/msg/Twist` | `home_world` (`human_trajectory_controller`) | `home_world` (Gazebo `planar_move` 插件) | 5 名动态人物巡逻速度控制 |
| `/<person_A..E>/odom` | `nav_msgs/msg/Odometry` | `home_world` (Gazebo `planar_move` 插件) | `home_world` (`human_trajectory_controller`) | 5 名动态人物实时位姿反馈 |

---

## 2. Service 与 Action 接口

| 接口名称 | 类别 | 接口类型 | 服务端 | 调用方 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `navigate_to_pose` | Action | `nav2_msgs/action/NavigateToPose` | `robot_navigation` (`bt_navigator`) | `robot_llm_planner` (`task_orchestrator`)、`eval_tools` (`eval_navigation_kpi.py`) | 全局/局部自主导航与停靠 |
| `/global_costmap/clear_entirely_global_costmap` | Service | `nav2_msgs/srv/ClearEntireCostmap` | `robot_navigation` (`planner_server`) | `robot_llm_planner` (`task_orchestrator`) | 脱困/重试/清场时清空全局代价地图 |
| `/local_costmap/clear_entirely_local_costmap` | Service | `nav2_msgs/srv/ClearEntireCostmap` | `robot_navigation` (`controller_server`) | `robot_llm_planner` (`task_orchestrator`) | 脱困/重试/清场时清空局部代价地图 |
| `/gazebo/get_entity_state` | Service | `gazebo_msgs/srv/GetEntityState` | `home_world` (`gazebo_ros_state` 插件) | `robot_manipulation` (`manipulation_node`)、`robot_perception` (`dataset_collector`)、`eval_tools` | 抓取贴近校验、数据集真值与 KPI 评测 |
| `/gazebo/set_entity_state` | Service | `gazebo_msgs/srv/SetEntityState` | `home_world` (`gazebo_ros_state` 插件) | `robot_manipulation` (`manipulation_node`)、`robot_perception` (`dataset_collector`) | 持物稳定跟随夹爪、落地释放及采图传送 |

---

## 3. 关键 TF 帧树

| 父帧 (`parent`) | 子帧 (`child`) | 发布方 | 用途 |
| :--- | :--- | :--- | :--- |
| `map` | `odom` | `robot_navigation` (`amcl` / `slam_toolbox`) | 全局定位校正变换 |
| `odom` | `base_footprint` | `robot_description` (`diff_drive`, 50 Hz) | 底盘里程计实时位姿 |
| `base_footprint` | `base_link` | `robot_state_publisher` (URDF 固定变换 `z=0.12 m`) | 机器人车体中心坐标系 |
| `base_link` | `laser_link` | `robot_state_publisher` (`xyz=0.13 0 0.13`) | 360° LiDAR 坐标系 |
| `base_link` | `imu_link` | `robot_state_publisher` (`xyz=0 0 0.06`) | IMU 传感器坐标系 |
| `base_link` | `camera_link` → `camera_color_optical_frame` | `robot_state_publisher` (俯仰 `+0.20 rad` + REP-103 光学系) | RGB-D 深度反投影与 3D 坐标变换 |
| `base_link` | `arm_turret_link` → … → `arm_wrist_link` → `gripper_tip_link` | `robot_state_publisher` + `joint_state_broadcaster` | 4-DOF 机械臂正/逆运动学与末端 TCP 定位 |
