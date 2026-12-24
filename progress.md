# 团队协作进展与交接记录（`progress.md`）

> **协作说明**：本文件纳入 Git 版本控制，用于团队成员之间同步重要改动、实验结果、遗留问题与交接上下文。每次完成阶段性联调或 PR 合入前，请在文末按日期追加精简记录（严禁写入任何 API Key 明文）；面向全组的精简看板见 [docs/status.md](docs/status.md)。

---

## 一、项目概览与当前架构基线

- **课题**：《项目实践 3-智能系统设计项目训练》任务 1——基于大模型的家庭服务机器人仿真
- **真实环境基线（`ros-vm`）**：Ubuntu `22.04.5 LTS` · ROS 2 `humble` · Gazebo Classic `11.10.2` · `ros-humble-gazebo-ros-pkgs 3.9.0` · `ros-humble-gazebo-ros2-control 0.4.10` · `ros-humble-navigation2 1.1.20` · `ros-humble-slam-toolbox 2.6.10`
- **7 个功能包**：`home_world`、`robot_description`、`robot_navigation`、`robot_perception`、`robot_manipulation`、`robot_llm_planner`、`robot_bringup`

---

## 二、已达标模块汇总（截至 `2026-12-24`）

1. **仿真场景与写实动态人物（`home_world`）**：5 功能区公寓（通道净宽 ≥ 1.5 m）、5 种防滚水果、5 名 Gazebo Fuel `OpenRobotics` 官方独立写实 3D 人物模型（蓝/红/黄/绿/紫衣着区分，`libgazebo_ros_planar_move.so` 平滑巡逻）。
2. **机器人模型与控制器（`robot_description`）**：0.44 m 差速底盘 + 100 Hz IMU + 15 Hz 360° LiDAR + 1280×720 4 Hz RGB-D + 4-DOF 机械臂与平行夹爪（`gazebo_ros2_control` 全生命周期肘朝上构型）。
3. **SLAM 实时建图（`robot_navigation`）**：`slam_toolbox` + 48 航点 `auto_explore_slam.py` 自动巡航建图，实测覆盖率 **`96.33%`**（KPI ≥ 95.0%，PASS）。
4. **视觉感知（`robot_perception` + `host_training`）**：1,021 张多视角自动采图打标 + RTX 3060 训练 YOLOv8n 60 epochs，验证集 **`mAP50 = 99.19%`**（水果 `98.88%`、人物 `99.50%`）、`mAP50-95 = 90.66%`；VM 纯 CPU OpenCV DNN（`best.onnx` + Letterbox 预处理）实测均速 **`78–82 ms`**（KPI ≤ 1000 ms，PASS）。
5. **大模型任务规划（`robot_llm_planner`）**：DeepSeek `deepseek-flash`（默认 `thinking_level=low`）支持模糊外貌消歧、缺省多轮澄清与语义记忆查询；30 条单轮中文指令 + 2 组多轮澄清基准 **100% 通过**（均延迟 `~1.1–1.3 s`，PASS）。
6. **动态导航 KPI（`robot_navigation`）**：`2026-12-24` 无改动全量复测 **12/12（100.0%）**，平均位置误差 **`0.0595 m`**（≤ 0.10 m），平均航向误差 **`5.74°`**（≤ 10.0°），系统日志 **0 ERROR**（PASS）。
7. **抓取、短距跟随与端到端闭环（`robot_manipulation` + `robot_llm_planner`）**：
   - `manipulation_node` 已升级 `MultiThreadedExecutor` + `busy` 互斥锁；`human_follower_node` 采用 `[0.28, 0.42] m` 锁定带 + 共享 `StaticMapGrid` fail-closed 护栏 + 激光圆弧校验；`task_orchestrator` 采用 Nav2 接力 + `≤ 1.05 m` 同步取消交接 + `req_id` 严格匹配。
   - 单测 2（香蕉→人物A）已通过 `COMPLETED`（`78.56 s`，`returned_kitchen=true`）；全量 E2E 中苹果→D（`73.55 s`，抓取 `0.013 m`，表面净距 `0.322 m`）与橘子→B（`99.18 s`，抓取 `0.013 m`，表面净距 `0.198 m`）均已稳定 `COMPLETED` 且返厨成功。

---

## 三、`2026-12-24` 最新无改动全量基线测试与遗留问题

### 1. 基线测试结果（归档于 `ros-vm:~/eval_outputs/fulltest_20261224/`）
- **3-Trial E2E**：**2/3 `COMPLETED`**（苹果→D、橘子→B 均成功返厨；Trial 3 香蕉→A 在餐桌停靠 `(9.65, 4.05) → (9.70, 4.10)` 触发 DWB 死锁 `SAFE_STOP`），全程 `Transform data too old = 0`、`Extrapolation = 0`、`Message Filter dropping = 0`。
- **动态导航（2 轮）**：**12/12（100.0%）**，`0.0595 m / 5.74°`，`0 ERROR`。
- **静态导航（2 轮）**：前次（`static-Udsji3`）为 **10/12（83.3%）**；本次复测为 **1/12**，在 Trial 2 宽阔客厅 `(8.73, 5.34)` 零碰撞状态下现场复现 `amcl` 静默停更 `map→odom`（`54.114 s` 后冻结，引发 `74` 次 `Transform data too old` 与 `5,541` 次 `Extrapolation Error`）。
- **SLAM 覆盖率 / 大模型基准**：`96.33%`（PASS）/ `30/30 + 2/2`（PASS）。

### 2. 待团队攻克的核心问题清单
1. **P0 — `amcl` 偶发无日志静默停更 `map→odom`**：零碰撞状态下 `amcl` 保持 `active [3]` 且占用 15% CPU，却永久停更 `map→odom`（已在 3 次不同运行中复现），需优先抓取现场线程堆栈/订阅状态并根治。
2. **P0 — 餐桌停靠 `(9.65, 4.05) → (9.70, 4.10)` DWB `0.07 m` 死锁**：同时击穿静导 Trial 1 与 E2E Trial 3；叠加 `task_orchestrator` 重试调用 `_step_to_open_space` 未传 `force_move=True` 导致原地卡死。
3. **P1 — 静导 `dining_north` 在 `(9.81, 5.09)` 处的 `0.10 m` 几何狭缝**：静态 `person_B` 与扩展餐桌北沿间仅剩 2 格走廊，DWB 卡顿 10–22 s。
4. **P1 — `manipulation_node` 启动收臂丢包 & 固定左侧放物撞人风险**：启动 `35 ms` 一次性发送被 DDS 握手丢弃（需改用 `/joint_states` 闭环确认重发）；硬编码左侧 `+1.20 rad` 放物在人物偏左时易触发碰撞弹飞。
5. **P2 — 感知 `2.5 Hz` / 相机 `4 Hz` 拍频丢帧 + Nav2 接近期缺前向激光制动与 TF 鲜度门控**。

---

## 四、团队更新日志（按时间倒序追加）

### 2026-12-24（建仓前准备）
- 完成工作空间只读体检与 Monorepo 协作骨架搭建（`.gitignore`、`requirements.txt`、`.env.example`、`README.md`、`docs/interfaces.md`、`docs/status.md`、`progress.md`）。
- 明确 `src/` 业务代码零改动基线，等待团队确认后同步至 `ros-vm` 并初始化私有仓库。
