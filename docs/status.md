# 团队项目状态看板（`docs/status.md`）

> 面向全组共看的精简基线看板；详细联调过程与历史记录见根目录 [progress.md](../progress.md)。

---

## 1. 当前已验证可跑的流程

- **仿真场景与机器人控制**：7 个 ROS 2 包全量编译通过；5 功能区公寓 + 5 种水果 + 5 名写实动态人物（`person_A~E`）平稳运行；LiDAR 15 Hz、IMU 100 Hz、RGB-D 1280×720、`ros2_control` 机械臂与夹爪控制器均正常激活。
- **SLAM 建图与覆盖率**：`slam_toolbox` + `auto_explore_slam.py` 全屋建图可复现，实测覆盖率 **96.33%**（KPI ≥ 95%，PASS）。
- **视觉感知（YOLOv8n ONNX）**：宿主机训练 `mAP50 = 99.19%`（水果 `98.88%`、人物 `99.50%`）；VM 纯 CPU `opencv_onnx` 推理均值 **`~78–82 ms`**（KPI ≤ 1000 ms，PASS）。
- **大模型中文规划（DeepSeek `deepseek-flash:low`）**：30 条单轮指令（含模糊消歧、区域提示、语义记忆查询）与 2 组多轮澄清基准 **100% 通过**，平均延迟 `~1.1–1.3 s`。
- **动态导航 KPI**：2 轮 12 目标全量实测 **12/12（100.0%）**，平均位置误差 **`0.0595 m`**（≤ 0.10 m）、平均航向误差 **`5.74°`**（≤ 10.0°），系统日志 **0 ERROR**。
- **端到端递送闭环（单次/双连测）**：苹果→D（`73.55 s`）、橘子→B（`99.18 s`）、香蕉→A 单测（`78.56 s`）均已跑通抓取→语义寻人→短距跟随→安全放置→返厨 `COMPLETED`，抓取对准误差 **`0.013–0.049 m`**。

---

## 2. 已知问题（按优先级）

1. **[P0] `amcl` 偶发无日志静默停更 `map→odom`**：在无碰撞开阔区行驶时曾偶发 `amcl` 保持 `active [3]` 却停止更新 `map→odom`，引发 `Transform data too old` 与 `Extrapolation Error`（导致最新静导全量复测掉至 `1/12`）。
2. **[P0] 餐桌停靠 `(9.65, 4.05) → (9.70, 4.10)` DWB 零速死锁**：AMCL 停靠点距目标 `0.0707 m`（略超 `xy_goal_tolerance=0.07`）且 `min_vel_x=0.0` 时，DWB 原地微抖卡死，同时影响了静态导航 Trial 1 与最新 E2E Trial 3；且总控重试调用 `_step_to_open_space` 未加 `force_move=True` 导致原地复现。
3. **[P1] 静态导航 `dining_north (11.40, 5.55)` 北侧 `0.10 m` 狭缝卡滞**：静态 `person_B` 停在 `(10.00, 5.75)` 时与扩展餐桌北沿净宽仅 `0.58 m`（扣机器人直径 `0.48 m` 仅剩 2 格），易触发 `Failed to make progress` 超时。
4. **[P1] 空载启动收臂失灵 & 固定左侧放物风险**：`manipulation_node` 启动时单次发布 `EMPTY_TRAVEL_POSE` 易被 DDS 握手丢弃（实测 `arm_joint_1` 保持 `0 rad`）；放物固定朝左前方 `+1.20 rad`，当人物偏左时存在碰撞弹飞风险。
5. **[P2] 感知 `2.5 Hz` 与 4 Hz 相机拍频丢帧 + Nav2 接近期视觉空窗无前向激光制动**：偶发拉长视觉间隔至 `1.5–2.5 s`，需补前向近距激光制动与 TF 鲜度门控。

---

## 3. 待办 / 分工认领

| 优先级 | 任务项 | 涉及包 | 认领人 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| P0 | 定位并根治 `amcl` 偶发静默停更 `map→odom` 问题 | `robot_navigation` / `robot_bringup` | `[待认领]` | 待开始 |
| P0 | 修复餐桌停靠 `0.07 m` DWB 零速死锁与重试脱困 | `robot_navigation` / `robot_llm_planner` | `[待认领]` | 待开始 |
| P1 | 修复 `manipulation_node` 基于 `/joint_states` 的闭环收臂与自适应放物方向 | `robot_manipulation` | `[待认领]` | 待开始 |
| P1 | 优化静态导航 `dining_north` 过缝策略并冲刺静导 `≥ 11/12`（目标 `12/12`） | `robot_navigation` | `[待认领]` | 待开始 |
| P2 | 消除感知 `2.5 Hz / 4 Hz` 拍频丢帧，补全 Nav2 接近期激光制动与 TF 鲜度门控 | `robot_perception` / `robot_llm_planner` | `[待认领]` | 待开始 |
| 验收 | 完成新版 E2E `3/3 COMPLETED` 与静导 `12/12` 定量归档 | `eval_tools` | `[待认领]` | 待开始 |
| 交付 | 录制演示视频、汇总实验数据并完成实践报告与代码打包 | 全体 | `[待认领]` | 待开始 |
