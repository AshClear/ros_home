#!/usr/bin/env python3
"""
End-to-End Home Service Robot Task Orchestrator (ROS 2 Humble).
Clean control ownership architecture:
  1. Mid/long-range person approach (>1.05m or obstructed ray) is owned strictly by Nav2
     with dynamic 2.0s standoff goal refresh (0.75m obstacle-free approach point via StaticMapGrid).
  2. Short-range final lock (<=1.05m & /map ray clearance >=0.26m) is handed to human_follower_node
     ONLY after synchronous Nav2 cancellation (waiting for both cancel_fut and res_fut.done()).
  3. Strict req_id matching on /manipulation/result and /follower/result prevents stale RPC crosstalk.
  4. All direct /cmd_vel utilities (_fine_align_pose, post-grasp backup, _scan_360, _step_to_open_space)
     enforce /map + LiDAR fail-closed guards; abnormal exits return safely to kitchen for Trial isolation.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple
import yaml

from robot_manipulation.static_map_grid import StaticMapGrid
from robot_manipulation.human_follower_node import person_scan_center

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from rclpy.qos import (
        qos_profile_sensor_data,
        QoSProfile,
        ReliabilityPolicy,
        DurabilityPolicy,
    )
    from ament_index_python.packages import get_package_share_directory
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseStamped, Twist
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid
    from nav2_msgs.action import NavigateToPose
    from nav2_msgs.srv import ClearEntireCostmap
    from action_msgs.msg import GoalStatus
    import tf2_ros
    from robot_llm_planner.deepseek_client import DeepSeekPlanner
    from robot_llm_planner.semantic_memory import SemanticMemoryMap, REGION_CN
except ImportError:
    rclpy = None
    Node = object


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def norm_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class RequestTracker:
    """Thread-safe strict req_id RPC matcher that drops stale/out-of-order async responses."""

    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._expected_id: Optional[str] = None
        self._result: Optional[Dict[str, Any]] = None

    def begin(self, req_id: str) -> None:
        with self._lock:
            self._expected_id = str(req_id)
            self._result = None
            self._event.clear()

    def on_response(self, payload: Dict[str, Any]) -> bool:
        resp_id = str(payload.get('req_id', ''))
        with self._lock:
            if self._expected_id is None or resp_id != self._expected_id:
                return False
            self._result = payload
            self._expected_id = None
            self._event.set()
            return True

    def ready(self, timeout_sec: float) -> bool:
        """Poll without discarding the outstanding id."""
        return self._event.wait(timeout_sec)

    def wait(self, timeout_sec: float) -> Optional[Dict[str, Any]]:
        hit = self._event.wait(timeout=timeout_sec)
        with self._lock:
            self._expected_id = None
            if not hit:
                return None
            return self._result


class TaskOrchestrator(Node):
    SHORT_FOLLOW_MAX_DIST = 1.05
    SHORT_FOLLOW_MIN_CLR = 0.26

    def __init__(self):
        if rclpy is None:
            raise RuntimeError('rclpy is required to instantiate TaskOrchestrator.')
        super().__init__('task_orchestrator')

        self.declare_parameter('deepseek_api_key', '')
        self.declare_parameter('deepseek_model', 'deepseek-flash')
        self.declare_parameter('deepseek_thinking_level', 'low')
        self.declare_parameter('nav_stuck_timeout_sec', 8.0)  # Strictly < 10s KPI

        api_key = str(self.get_parameter('deepseek_api_key').value).strip() or os.environ.get('DEEPSEEK_API_KEY', '')
        model = str(self.get_parameter('deepseek_model').value)
        thinking_level = str(self.get_parameter('deepseek_thinking_level').value)
        self.nav_stuck_timeout = float(self.get_parameter('nav_stuck_timeout_sec').value)

        pkg_nav = get_package_share_directory('robot_navigation')
        wp_path = os.path.join(pkg_nav, 'config', 'room_waypoints.yaml')
        with open(wp_path, 'r', encoding='utf-8') as f:
            self.waypoints = yaml.safe_load(f)['waypoints']

        self.planner = DeepSeekPlanner(api_key=api_key, model=model, thinking_level=thinking_level)
        self.memory = SemanticMemoryMap()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.clear_global_costmap_cli = self.create_client(
            ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap'
        )
        self.clear_local_costmap_cli = self.create_client(
            ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap'
        )

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.speech_pub = self.create_publisher(String, '/robot/speech', 10)
        self.state_pub = self.create_publisher(String, '/orchestrator/state', 10)
        self.manip_pub = self.create_publisher(String, '/manipulation/cmd', 10)
        self.follow_pub = self.create_publisher(String, '/follower/cmd', 10)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.static_map = StaticMapGrid()
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, map_qos)

        self.create_subscription(String, '/user/command', self._user_cmd_cb, 10)
        self.create_subscription(String, '/perception/detections', self._det_cb, 10)
        self.create_subscription(String, '/manipulation/result', self._manip_res_cb, 10)
        self.release_tracker = RequestTracker()
        self.create_subscription(
            String, '/manipulation/released',
            lambda m: self.release_tracker.on_response({'req_id': m.data}), 10,
        )
        self.create_subscription(String, '/follower/result', self._follow_res_cb, 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)

        self.det_lock = threading.Lock()
        self.latest_detections = []
        self.latest_det_time = 0.0

        self.sector_centers = [-math.pi + (i + 0.5) * (math.pi / 4.0) for i in range(8)]
        self.sector_clearances = [0.0] * 8
        self.min_rear_lidar = 9.9
        self.min_front_lidar = 9.9
        self.last_scan = (0.0, None)

        self.nav_lock = threading.Lock()
        self.active_nav_goal = None  # Optional[(goal_handle, res_fut)]

        self.manip_tracker = RequestTracker()
        self.follow_tracker = RequestTracker()
        self._last_spotted_person_map = None

        self.task_busy = False
        self.req_seq = 0
        self.get_logger().info(
            'TaskOrchestrator ready (Nav2 dynamic relay + <=1.05m follower handoff + sync cancel + req_id checks).'
        )

    # -------------------- Callbacks & Helpers --------------------
    def _map_cb(self, msg: OccupancyGrid):
        self.static_map.update(msg)
        self.get_logger().info(
            f'Cached static /map grid ({self.static_map.width}x{self.static_map.height} @ {self.static_map.resolution:.3f}m).'
        )

    def _speak(self, text: str):
        self.get_logger().info(f'[SPEECH] {text}')
        msg = String()
        msg.data = text
        self.speech_pub.publish(msg)

    def _emit_state(self, phase: str, detail: str, extra=None):
        payload = {'time': round(time.time(), 2), 'phase': phase, 'detail': detail}
        if extra:
            payload.update(extra)
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.state_pub.publish(msg)

    def _get_robot_map_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time(), timeout=Duration(seconds=0.1))
            t = tf.transform.translation
            yaw = yaw_from_quat(tf.transform.rotation)
            return (t.x, t.y, yaw)
        except Exception:
            return None

    def _det_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        dets = data.get('detections', [])
        scan_time, scan = self.last_scan
        if time.time() - scan_time <= 0.25:
            for det in dets:
                if det.get('category') == 'person':
                    det['scan_center'] = person_scan_center(scan, det.get('pos_base'))
        with self.det_lock:
            self.latest_detections = dets
            self.latest_det_time = time.time()

        # Passively update Innovation 2 Semantic Memory Map only from plausible in-map sightings
        for d in dets:
            if d.get('category') == 'person' and d.get('pos_map') is not None:
                pm = d['pos_map']
                dist_m = d.get('distance_m')
                if dist_m is not None and float(dist_m) > 5.0:
                    continue
                if self.static_map.ready and self.static_map.clearance_at(float(pm[0]), float(pm[1])) < 0.05:
                    continue
                self.memory.record_sighting(d['class_name'], (float(pm[0]), float(pm[1])))

    def _scan_cb(self, msg: LaserScan):
        self.last_scan = (time.time(), msg)
        min_rear = 9.9
        min_front = 9.9
        sector_mins = [9.9] * 8
        sector_counts = [0] * 8
        ang = msg.angle_min
        for r in msg.ranges:
            if msg.range_min < r < msg.range_max:
                if (ang >= 2.25 or ang <= -2.25) and r < min_rear:
                    min_rear = r
                if -0.55 <= ang <= 0.55 and r < min_front:
                    min_front = r
                a = norm_angle(ang)
                for idx, sc in enumerate(self.sector_centers):
                    if abs(norm_angle(a - sc)) <= 0.55:
                        sector_counts[idx] += 1
                        if r < sector_mins[idx]:
                            sector_mins[idx] = r
            ang += msg.angle_increment
        self.min_rear_lidar = min_rear
        self.min_front_lidar = min_front
        self.sector_clearances = [
            min(3.0, sector_mins[idx]) if sector_counts[idx] > 0 else 0.0
            for idx in range(8)
        ]

    def _manip_res_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        if not self.manip_tracker.on_response(data):
            self.get_logger().warn(f'Ignoring stale/mismatched /manipulation/result req_id={data.get("req_id")}')

    def _follow_res_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        if not self.follow_tracker.on_response(data):
            self.get_logger().warn(f'Ignoring stale/mismatched /follower/result req_id={data.get("req_id")}')

    def _find_detection(self, target_name: str, max_age_sec: float = 1.0):
        with self.det_lock:
            if (time.time() - self.latest_det_time) > max_age_sec:
                return None
            matches = [d for d in self.latest_detections if d.get('class_name') == target_name]
        if not matches:
            return None
        return max(matches, key=lambda x: x.get('confidence', 0.0))

    def _person_map_pos_from_det(
        self,
        det: dict,
        cur_pose: Optional[Tuple[float, float, float]],
    ) -> Optional[Tuple[float, float]]:
        # An aligned laser arc provides a physical center even if the camera
        # depth patch sees the wall behind the person's silhouette.
        center = det.get('scan_center')
        pm = det.get('pos_map')
        if center is None and pm is not None and len(pm) >= 2:
            return (float(pm[0]), float(pm[1]))
        pb = center or det.get('pos_base')
        if pb is not None and len(pb) >= 2 and cur_pose is not None:
            rx, ry, ryaw = cur_pose
            tx = rx + float(pb[0]) * math.cos(ryaw) - float(pb[1]) * math.sin(ryaw)
            ty = ry + float(pb[0]) * math.sin(ryaw) + float(pb[1]) * math.cos(ryaw)
            return (tx, ty)
        return None

    def _is_ready_for_short_follow(
        self,
        det: Optional[dict],
        cur_pose: Optional[Tuple[float, float, float]],
    ) -> bool:
        """True iff person is <=1.05m away and robot->person /map corridor has >=0.26m clearance."""
        if det is None or cur_pose is None or not self.static_map.ready:
            return False
        pb = det.get('scan_center') or det.get('pos_base')
        if pb is None or len(pb) < 2:
            return False
        dist_cam = max(0.0, math.hypot(float(pb[0]), float(pb[1])) - 0.12)
        if dist_cam > self.SHORT_FOLLOW_MAX_DIST or abs(float(pb[1])) > 0.65:
            return False
        rx, ry, _ = cur_pose
        if self.static_map.clearance_at(rx, ry) < self.SHORT_FOLLOW_MIN_CLR:
            return False
        p_map = self._person_map_pos_from_det(det, cur_pose)
        if p_map is None or self.static_map.clearance_at(*p_map) < 0.15:
            return False
        return self.static_map.segment_is_clear(
            rx, ry, p_map[0], p_map[1],
            min_clearance_m=self.SHORT_FOLLOW_MIN_CLR,
            step_m=0.05,
            end_margin_m=0.22,
        )

    # -------------------- Nav2 Sync Cancel & Costmap Hygiene --------------------
    def _clear_nav2_costmaps(self, timeout_sec: float = 2.0):
        futures = []
        for name, cli in (
            ('global', self.clear_global_costmap_cli),
            ('local', self.clear_local_costmap_cli),
        ):
            if cli.service_is_ready():
                futures.append((name, cli.call_async(ClearEntireCostmap.Request())))
        t0 = time.time()
        while futures and (time.time() - t0) < timeout_sec:
            if all(fut.done() for _, fut in futures):
                break
            time.sleep(0.04)
        cleared = [name for name, fut in futures if fut.done()]
        if cleared:
            self.get_logger().info(f'Cleared Nav2 costmaps: {", ".join(cleared)}.')
            time.sleep(0.15)

    def _cancel_nav_goal_sync(self, goal_handle, res_fut=None, timeout_sec: float = 2.5):
        """Synchronously cancel a Nav2 goal and wait for BOTH cancel_fut and res_fut.done()."""
        if goal_handle is None:
            return
        try:
            if res_fut is None:
                res_fut = goal_handle.get_result_async()
            cancel_fut = goal_handle.cancel_goal_async()
            t0 = time.time()
            while not cancel_fut.done() and (time.time() - t0) < 1.0:
                time.sleep(0.03)
            t1 = time.time()
            while res_fut is not None and not res_fut.done() and (time.time() - t1) < timeout_sec:
                time.sleep(0.03)
        except Exception as e:
            self.get_logger().warn(f'Exception during sync Nav2 cancel: {e}')
        self.cmd_vel_pub.publish(Twist())
        time.sleep(0.08)

    def _cancel_active_nav_goal(self):
        with self.nav_lock:
            active = self.active_nav_goal
            self.active_nav_goal = None
        if active is not None:
            gh, res_fut = active
            self._cancel_nav_goal_sync(gh, res_fut)

    def _stop_follower(self):
        stop = String()
        stop.data = json.dumps({'action': 'stop'})
        self.follow_pub.publish(stop)

    def _cleanup_trial(self, stow_arm: bool = True, clear_costmaps: bool = True):
        """Unified trial-exit hygiene: stop motion, stop follower, sync-cancel Nav2, stow arm & clear costmaps."""
        self.cmd_vel_pub.publish(Twist())
        self._stop_follower()
        self._cancel_active_nav_goal()
        if stow_arm:
            res = self._call_manipulation({'action': 'stow'}, timeout_sec=8.0)
            self.get_logger().info(f'Trial cleanup stow: success={res.get("success")} msg={res.get("message")}')
        if clear_costmaps:
            self._clear_nav2_costmaps(timeout_sec=2.0)
        self.cmd_vel_pub.publish(Twist())

    def _return_kitchen_safe(self, timeout_sec: float = 26.0) -> bool:
        """Best-effort return to kitchen_home after abnormal termination so next Trial starts clean."""
        cur = self._get_robot_map_pose()
        if cur is not None and self.static_map.ready and self.static_map.clearance_at(cur[0], cur[1]) < 0.32:
            self._step_to_open_space(0.40, target_clearance=0.34)
        self._clear_nav2_costmaps(timeout_sec=2.0)
        kh = self.waypoints['kitchen_home']
        ok = self._navigate_to(kh['x'], kh['y'], kh['yaw'], precise_dock=False, timeout_sec=timeout_sec)
        if not ok:
            self.get_logger().warn('Best-effort safe return to kitchen did not succeed; continuing to SAFE_STOP.')
        return bool(ok)

    # -------------------- Compact /map-Guarded Direct Motion Helpers --------------------
    def _wait_for_release(self, timeout_sec: float) -> bool:
        """Keep the base stopped unless a person closes in while the arm lowers."""
        deadline = time.monotonic() + timeout_sec
        backing = False
        try:
            while time.monotonic() < deadline and not self.release_tracker.ready(0.05):
                if not backing and self.min_front_lidar >= 0.30:
                    continue
                cur = self._get_robot_map_pose()
                backing = (
                    self.min_front_lidar < 0.34 and self.min_rear_lidar > 0.56
                    and time.time() - self.last_scan[0] <= 0.25 and cur is not None
                    and self.static_map.lookahead_is_clear(
                        cur[0], cur[1], cur[2] + math.pi, lookahead_m=0.32, min_clearance_m=0.30,
                    )
                )
                cmd = Twist()
                if backing:
                    cmd.linear.x = -0.24
                self.cmd_vel_pub.publish(cmd)
        finally:
            self.cmd_vel_pub.publish(Twist())
        return self.release_tracker.wait(0.0) is not None

    def _withdraw_after_release(self) -> float:
        """Back straight out as the gripper lifts. Never rotate with the arm down."""
        start = self._get_robot_map_pose()
        moved = 0.0
        if start is None or not self.static_map.ready:
            self.cmd_vel_pub.publish(Twist())
            return moved
        cmd = Twist()
        cmd.linear.x = -0.30
        deadline = time.monotonic() + 3.8
        try:
            while time.monotonic() < deadline:
                cur = self._get_robot_map_pose()
                if cur is None or time.time() - self.last_scan[0] > 0.25 or self.min_rear_lidar <= 0.56:
                    break
                moved = math.dist(cur[:2], start[:2])
                if moved >= 0.95 or (moved >= 0.45 and self.min_front_lidar >= 0.72):
                    break
                if not self.static_map.lookahead_is_clear(
                    cur[0], cur[1], cur[2] + math.pi, lookahead_m=0.32, min_clearance_m=0.30,
                ):
                    break
                self.cmd_vel_pub.publish(cmd)
                time.sleep(0.05)
        finally:
            self.cmd_vel_pub.publish(Twist())
        self.get_logger().info(f'Post-release withdrawal: {moved:.2f}m, rear scan={self.min_rear_lidar:.2f}m.')
        return moved

    def _step_to_open_space(
        self,
        target_dist: float = 0.42,
        target_clearance: float = 0.34,
        force_move: bool = False,
    ):
        """
        Simple /map + LiDAR escape helper: backs out or steps into clearest open space until
        static clearance >= target_clearance (default 0.34m) and away from nearby dynamic obstacles,
        then hands control back to Nav2.
        """
        cur0 = self._get_robot_map_pose()
        if cur0 is None or not self.static_map.ready:
            self.cmd_vel_pub.publish(Twist())
            return

        rx0, ry0, ryaw0 = cur0
        cur_clr = self.static_map.clearance_at(rx0, ry0)
        min_all_lidar = min(self.sector_clearances) if self.sector_clearances else 0.0
        if not force_move and cur_clr >= target_clearance and min_all_lidar > 0.55:
            return

        # Option 1: Direct straight backup if rear LiDAR & /map are clearly open
        rear_clear_map = self.static_map.lookahead_is_clear(
            rx0, ry0, ryaw0 + math.pi, lookahead_m=0.32,
            min_clearance_m=max(0.24, min(cur_clr, target_clearance)), step_m=0.05
        )
        if self.min_rear_lidar > 0.48 and rear_clear_map:
            back_cmd = Twist()
            back_cmd.linear.x = -0.18
            t_end = time.time() + min(2.8, (target_dist + 0.15) / 0.18)
            while time.time() < t_end and self.min_rear_lidar > 0.42:
                cur = self._get_robot_map_pose()
                if cur is None:
                    break
                moved = math.hypot(cur[0] - rx0, cur[1] - ry0)
                c_now = self.static_map.clearance_at(cur[0], cur[1])
                if moved >= target_dist and c_now >= target_clearance:
                    break
                if not self.static_map.lookahead_is_clear(
                    cur[0], cur[1], cur[2] + math.pi, lookahead_m=0.24, min_clearance_m=0.22, step_m=0.05
                ):
                    break
                self.cmd_vel_pub.publish(back_cmd)
                time.sleep(0.05)
            self.cmd_vel_pub.publish(Twist())
            time.sleep(0.12)
            cur_after = self._get_robot_map_pose()
            if cur_after is not None and self.static_map.clearance_at(cur_after[0], cur_after[1]) >= target_clearance:
                return

        # Option 2: Pick single clearest open heading (>=0.45m LiDAR & higher /map clearance) and step out
        best_rel = None
        best_score = -1e9
        probe = max(0.42, target_dist)
        for idx, rel_ang in enumerate(self.sector_centers):
            lidar_clr = self.sector_clearances[idx]
            if lidar_clr < 0.42:
                continue
            world_ang = norm_angle(ryaw0 + rel_ang)
            ex = rx0 + probe * math.cos(world_ang)
            ey = ry0 + probe * math.sin(world_ang)
            end_clr = self.static_map.clearance_at(ex, ey)
            path_min = self.static_map.segment_min_clearance(rx0, ry0, ex, ey, step_m=0.05, start_offset_m=0.10)
            if end_clr < max(min(cur_clr, target_clearance), 0.24) or path_min < min(cur_clr, 0.20):
                continue
            score = 2.0 * min(1.0, end_clr) + 0.5 * min(1.5, lidar_clr)
            if score > best_score:
                best_score = score
                best_rel = rel_ang

        if best_rel is None:
            return

        cur1 = self._get_robot_map_pose() or cur0
        target_yaw = norm_angle(cur1[2] + best_rel)
        rot_cmd = Twist()
        t_rot = time.time() + 4.0
        while time.time() < t_rot:
            cur = self._get_robot_map_pose()
            if cur is None:
                break
            err = norm_angle(target_yaw - cur[2])
            if abs(err) <= 0.14:
                break
            rot_cmd.angular.z = max(-0.65, min(0.65, 1.6 * err))
            self.cmd_vel_pub.publish(rot_cmd)
            time.sleep(0.05)
        self.cmd_vel_pub.publish(Twist())
        time.sleep(0.10)

        start_fwd = self._get_robot_map_pose() or cur1
        fwd_cmd = Twist()
        fwd_cmd.linear.x = 0.18
        t_fwd = time.time() + min(2.8, (target_dist + 0.18) / 0.18)
        while time.time() < t_fwd and self.min_front_lidar > 0.36:
            cur = self._get_robot_map_pose()
            if cur is None:
                break
            moved = math.hypot(cur[0] - start_fwd[0], cur[1] - start_fwd[1])
            c_now = self.static_map.clearance_at(cur[0], cur[1])
            if moved >= target_dist and c_now >= target_clearance:
                break
            if not self.static_map.lookahead_is_clear(
                cur[0], cur[1], cur[2], lookahead_m=0.26, min_clearance_m=0.24, step_m=0.05
            ):
                break
            self.cmd_vel_pub.publish(fwd_cmd)
            time.sleep(0.05)
        self.cmd_vel_pub.publish(Twist())
        time.sleep(0.12)

    def _fine_align_pose(self, tx: float, ty: float, tyaw: float):
        """Terminal closed-loop diff-drive alignment guarded by /map and /scan (fail-closed)."""
        t_end = time.time() + 4.5
        while time.time() < t_end:
            pose = self._get_robot_map_pose()
            if pose is None or not self.static_map.ready:
                break
            x, y, yaw = pose
            dx, dy = tx - x, ty - y
            yaw_err = norm_angle(tyaw - yaw)
            fwd_err = dx * math.cos(tyaw) + dy * math.sin(tyaw)

            if abs(yaw_err) <= 0.05 and abs(fwd_err) <= 0.045:
                break

            cmd = Twist()
            if abs(yaw_err) > 0.06:
                if self.static_map.clearance_at(x, y) < 0.22:
                    break
                cmd.angular.z = max(-0.65, min(0.65, 1.8 * yaw_err))
            elif abs(fwd_err) > 0.045:
                v_lin = max(-0.12, min(0.14, 0.8 * fwd_err))
                if v_lin > 0.0:
                    if self.min_front_lidar < 0.30 or not self.static_map.lookahead_is_clear(
                        x, y, yaw, lookahead_m=0.22, min_clearance_m=0.24, step_m=0.04
                    ):
                        break
                else:
                    if self.min_rear_lidar < 0.45 or not self.static_map.lookahead_is_clear(
                        x, y, yaw + math.pi, lookahead_m=0.22, min_clearance_m=0.24, step_m=0.04
                    ):
                        break
                cmd.linear.x = v_lin
                cmd.angular.z = max(-0.35, min(0.35, 1.4 * yaw_err))
            else:
                break
            self.cmd_vel_pub.publish(cmd)
            time.sleep(0.06)
        self.cmd_vel_pub.publish(Twist())

    def _post_grasp_backup(self, duration_sec: float = 2.2):
        """Back straight away ~0.46m from dining table with both LiDAR and /map rear guards."""
        back_cmd = Twist()
        back_cmd.linear.x = -0.22
        t_back = time.time() + duration_sec
        while time.time() < t_back and self.min_rear_lidar > 0.56:
            cur = self._get_robot_map_pose()
            if cur is None or not self.static_map.ready:
                break
            if not self.static_map.lookahead_is_clear(
                cur[0], cur[1], cur[2] + math.pi, lookahead_m=0.28, min_clearance_m=0.25, step_m=0.05
            ):
                break
            self.cmd_vel_pub.publish(back_cmd)
            time.sleep(0.05)
        self.cmd_vel_pub.publish(Twist())
        time.sleep(0.20)

    def _scan_360_for_person(self, target_person: str, scan_duration_sec: float = 9.5):
        """Rotates in place searching for target_person via RGB-D YOLO, guarded by /map arm-sweep clearance."""
        cur = self._get_robot_map_pose()
        if cur is None or not self.static_map.ready:
            return self._find_detection(target_person, max_age_sec=0.8)
        if self.static_map.clearance_at(cur[0], cur[1]) < 0.26:
            self._step_to_open_space(0.35, target_clearance=0.32)
            cur = self._get_robot_map_pose()
            if cur is None or self.static_map.clearance_at(cur[0], cur[1]) < 0.24:
                return self._find_detection(target_person, max_age_sec=0.8)

        t0 = time.time()
        cmd = Twist()
        cmd.angular.z = 0.65
        while (time.time() - t0) < scan_duration_sec:
            det = self._find_detection(target_person, max_age_sec=0.6)
            if det is not None and det.get('pos_base') is not None:
                self.cmd_vel_pub.publish(Twist())
                return det
            self.cmd_vel_pub.publish(cmd)
            time.sleep(0.08)
        self.cmd_vel_pub.publish(Twist())
        return None

    # -------------------- Navigation + Dynamic Nav2 Approach Relay --------------------
    def _send_nav_goal(self, x: float, y: float, yaw: float):
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Nav2 navigate_to_pose action server not available!')
            return None, None

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        # Use Time(0) so bt_navigator always transforms at latest TF (avoids >10s past extrapolation errors)
        goal.pose.header.stamp = rclpy.time.Time().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        qx, qy, qz, qw = quat_from_yaw(yaw)
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw

        send_fut = self.nav_client.send_goal_async(goal)
        t0 = time.time()
        while not send_fut.done() and (time.time() - t0) < 5.0:
            time.sleep(0.04)
        if not send_fut.done():
            return None, None
        goal_handle = send_fut.result()
        if not goal_handle or not goal_handle.accepted:
            return None, None
        res_fut = goal_handle.get_result_async()
        with self.nav_lock:
            self.active_nav_goal = (goal_handle, res_fut)
        return goal_handle, res_fut

    def _clear_active_nav_ref(self, goal_handle):
        with self.nav_lock:
            if self.active_nav_goal is not None and self.active_nav_goal[0] is goal_handle:
                self.active_nav_goal = None

    def _navigate_to(
        self,
        x: float,
        y: float,
        yaw: float,
        precise_dock: bool = False,
        timeout_sec: float = 45.0,
        stop_on_person: str = '',
    ):
        """
        Navigate via Nav2.
        Returns:
          - True (reached), False (failed/stuck/timeout)
          - 'FOUND_CLOSE' (person spotted <=1.05m with clear >=0.26m /map ray -> ready for follower)
          - 'FOUND_FAR' (person spotted >1.05m or obstructed -> hand to Nav2 dynamic approach relay)
        """
        goal_handle, res_fut = self._send_nav_goal(x, y, yaw)
        if goal_handle is None:
            return False

        t0 = time.time()
        last_progress_time = t0
        last_pose = self._get_robot_map_pose()
        close_hits = 0
        far_hits = 0
        last_hit_ts = 0.0
        last_far_map = None

        try:
            while not res_fut.done():
                now = time.time()

                if stop_on_person:
                    det = self._find_detection(stop_on_person, max_age_sec=0.8)
                    cur_p = self._get_robot_map_pose()
                    if det is not None and det.get('pos_base') is not None and cur_p is not None:
                        dist_m = det.get('distance_m')
                        p_map = self._person_map_pos_from_det(det, cur_p)
                        if self._is_ready_for_short_follow(det, cur_p):
                            if self.latest_det_time > last_hit_ts:
                                close_hits += 1
                                far_hits = 0
                                last_far_map = None
                                last_hit_ts = self.latest_det_time
                            if close_hits >= 2 or det.get('scan_center') is not None:
                                self._last_spotted_person_map = p_map
                                self.get_logger().info(
                                    f'Spotted {stop_on_person} close & clear ({dist_m:.2f}m <= 1.05m); sync-cancelling Nav2 for short follow.'
                                )
                                self._cancel_nav_goal_sync(goal_handle, res_fut)
                                return 'FOUND_CLOSE'
                        elif (
                            p_map is not None
                            and dist_m is not None
                            and float(dist_m) <= 3.6
                            and (not self.static_map.ready or self.static_map.clearance_at(p_map[0], p_map[1]) >= 0.15)
                        ):
                            close_hits = 0
                            if self.latest_det_time > last_hit_ts:
                                # Require 2 spatially consistent frames (<=0.55m apart) to reject background-wall depth spikes
                                if last_far_map is not None and math.hypot(p_map[0] - last_far_map[0], p_map[1] - last_far_map[1]) <= 0.55:
                                    far_hits += 1
                                else:
                                    far_hits = 1
                                last_far_map = p_map
                                last_hit_ts = self.latest_det_time
                            if far_hits >= 2:
                                self._last_spotted_person_map = p_map
                                self.get_logger().info(
                                    f'Spotted {stop_on_person} at {dist_m:.2f}m (mid/far or obstructed); switching to Nav2 approach relay.'
                                )
                                self._cancel_nav_goal_sync(goal_handle, res_fut)
                                return 'FOUND_FAR'
                    else:
                        close_hits = 0
                        far_hits = 0
                        last_far_map = None

                if (now - t0) > timeout_sec:
                    self.get_logger().warn('Navigation overall timeout; sync-cancelling Nav2 goal.')
                    self._cancel_nav_goal_sync(goal_handle, res_fut)
                    return False

                cur_pose = self._get_robot_map_pose()
                if cur_pose and last_pose:
                    moved = math.hypot(cur_pose[0] - last_pose[0], cur_pose[1] - last_pose[1])
                    turned = abs(norm_angle(cur_pose[2] - last_pose[2]))
                    if moved > 0.08 or turned > 0.15:
                        last_progress_time = now
                        last_pose = cur_pose
                    elif (now - last_progress_time) > self.nav_stuck_timeout:
                        self.get_logger().warn(
                            f'Navigation blocked/stuck for {self.nav_stuck_timeout:.1f}s (<10s limit); sync-cancelling.'
                        )
                        self._cancel_nav_goal_sync(goal_handle, res_fut)
                        return False
                time.sleep(0.10)

            status = res_fut.result().status
            ok = status == GoalStatus.STATUS_SUCCEEDED
            if ok and precise_dock:
                self._fine_align_pose(x, y, yaw)
            return ok
        finally:
            self._clear_active_nav_ref(goal_handle)

    def _pick_safe_reroute_waypoint(self, person_map_pos):
        """Fallback verified waypoint nearest to person_map_pos if direct standoff point is unavailable."""
        candidates = []
        for reg_data in self.waypoints.get('regions', {}).values():
            for vp in reg_data.get('viewpoints', []):
                candidates.append((float(vp['x']), float(vp['y']), float(vp['yaw'])))
        kh = self.waypoints.get('kitchen_home')
        if kh:
            candidates.append((float(kh['x']), float(kh['y']), float(kh['yaw'])))
        if not candidates or person_map_pos is None:
            return None
        px, py = float(person_map_pos[0]), float(person_map_pos[1])
        cur_p = self._get_robot_map_pose()
        pool = [c for c in candidates if cur_p is None or math.hypot(c[0] - cur_p[0], c[1] - cur_p[1]) > 0.35] or candidates
        if self.static_map.ready:
            nearby = [c for c in pool if math.hypot(c[0] - px, c[1] - py) <= 3.5]
            if not nearby:
                return None
            near_pool = nearby
            safe = [
                c for c in near_pool
                if self.static_map.segment_is_clear(c[0], c[1], px, py, min_clearance_m=0.25, step_m=0.05, end_margin_m=0.45)
            ]
            if safe:
                return min(safe, key=lambda c: math.hypot(c[0] - px, c[1] - py))
            return min(near_pool, key=lambda c: math.hypot(c[0] - px, c[1] - py))
        return min(pool, key=lambda c: math.hypot(c[0] - px, c[1] - py))

    def _nav2_approach_person(
        self,
        person: str,
        initial_person_map_pos: Optional[Tuple[float, float]],
        max_duration_sec: float = 28.0,
    ) -> str:
        """
        Mid/long-range person approach owned exclusively by Nav2:
        - Computes obstacle-free 0.75m standoff goal via StaticMapGrid.find_approach_point()
        - Refreshes Nav2 goal every 2.0s if the moving person shifts by >0.35m
        - Hands off to human_follower_node ONLY when dist <= 1.05m AND /map ray clearance >= 0.26m
          after synchronous Nav2 cancellation (res_fut.done()).
        Returns: 'READY_FOLLOW' | 'LOST' | 'FAILED'
        """
        t_start = time.time()
        target_p = initial_person_map_pos

        while (time.time() - t_start) < max_duration_sec:
            cur_p = self._get_robot_map_pose()
            det = self._find_detection(person, max_age_sec=0.8)
            if det is not None and cur_p is not None:
                if self._is_ready_for_short_follow(det, cur_p):
                    self._last_spotted_person_map = self._person_map_pos_from_det(det, cur_p)
                    return 'READY_FOLLOW'
                p_fresh = self._person_map_pos_from_det(det, cur_p)
                if (p_fresh is not None and self.static_map.clearance_at(*p_fresh) >= 0.15
                        and (target_p is None or math.dist(p_fresh, target_p) <= 0.50)):
                    target_p = p_fresh

            if target_p is None or cur_p is None:
                return 'LOST'

            goal_pose = self.static_map.find_approach_point(
                target_p[0], target_p[1], cur_p[0], cur_p[1],
                standoff_m=0.75, min_clearance_m=0.34, ray_clearance_m=self.SHORT_FOLLOW_MIN_CLR,
            )
            if goal_pose is None:
                goal_pose = self._pick_safe_reroute_waypoint(target_p)
            if goal_pose is None:
                return 'FAILED'

            gx, gy, gyaw = goal_pose
            self.get_logger().info(
                f'Nav2 approach relay -> ({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f}) toward {person} at ({target_p[0]:.2f}, {target_p[1]:.2f})'
            )
            goal_handle, res_fut = self._send_nav_goal(gx, gy, gyaw)
            if goal_handle is None:
                return 'FAILED'

            goal_sent_ts = time.time()
            last_refresh_ts = goal_sent_ts
            last_progress_ts = goal_sent_ts
            last_pose = cur_p
            close_hits = 0
            last_hit_ts = 0.0
            pending_p = None
            pending_p_ts = 0.0
            confirmed_p = target_p
            confirmed_p_ts = goal_sent_ts
            refreshed = False

            try:
                while not res_fut.done():
                    now = time.time()
                    if (now - t_start) >= max_duration_sec:
                        self._cancel_nav_goal_sync(goal_handle, res_fut)
                        break

                    cur = self._get_robot_map_pose()
                    det = self._find_detection(person, max_age_sec=0.8)
                    if det is not None and cur is not None:
                        p_fresh = self._person_map_pos_from_det(det, cur)
                        dist_m = det.get('distance_m')
                        if self._is_ready_for_short_follow(det, cur):
                            if self.latest_det_time > last_hit_ts:
                                close_hits += 1
                                last_hit_ts = self.latest_det_time
                            # A visual ID and independent matching scan arc in a
                            # single frame avoid another 0.5 s of Nav2 closing speed.
                            if close_hits >= 2 or det.get('scan_center') is not None:
                                self._last_spotted_person_map = p_fresh
                                self.get_logger().info(
                                    f'Nav2 approach reached <=1.05m clear corridor to {person}; '
                                    f'scan_center={det.get("scan_center")}, sync-cancelling for short follow.'
                                )
                                self._cancel_nav_goal_sync(goal_handle, res_fut)
                                return 'READY_FOLLOW'
                        else:
                            close_hits = 0
                            # Reject single-frame RGB-D background-wall depth spikes:
                            # require valid in-map clearance (>=0.15m), 2 consecutive consistent frames (<=0.50m apart),
                            # and physically plausible motion
                            if (
                                p_fresh is not None
                                and (dist_m is None or float(dist_m) <= 3.6)
                                and (not self.static_map.ready or self.static_map.clearance_at(p_fresh[0], p_fresh[1]) >= 0.15)
                                and self.latest_det_time > pending_p_ts
                            ):
                                if pending_p is not None and math.hypot(p_fresh[0] - pending_p[0], p_fresh[1] - pending_p[1]) <= 0.50:
                                    dt_conf = max(0.5, now - confirmed_p_ts)
                                    max_shift = max(1.0, 0.55 * dt_conf)
                                    if confirmed_p is None or math.hypot(p_fresh[0] - confirmed_p[0], p_fresh[1] - confirmed_p[1]) <= max_shift:
                                        confirmed_p = (0.5 * (p_fresh[0] + pending_p[0]), 0.5 * (p_fresh[1] + pending_p[1]))
                                        confirmed_p_ts = now
                                        target_p = confirmed_p
                                        self._last_spotted_person_map = confirmed_p
                                pending_p = p_fresh
                                pending_p_ts = self.latest_det_time

                            # Dynamic 2.0s goal refresh only from outlier-filtered confirmed_p
                            if (now - last_refresh_ts) >= 2.0 and confirmed_p is not None:
                                last_refresh_ts = now
                                new_goal = self.static_map.find_approach_point(
                                    confirmed_p[0], confirmed_p[1], cur[0], cur[1],
                                    standoff_m=0.75, min_clearance_m=0.34, ray_clearance_m=self.SHORT_FOLLOW_MIN_CLR,
                                )
                                if new_goal is not None and math.hypot(new_goal[0] - gx, new_goal[1] - gy) > 0.35:
                                    self.get_logger().info(
                                        f'Refreshing Nav2 approach goal (person shifted -> ({confirmed_p[0]:.2f}, {confirmed_p[1]:.2f}))'
                                    )
                                    self._cancel_nav_goal_sync(goal_handle, res_fut)
                                    refreshed = True
                                    break
                    else:
                        close_hits = 0

                    if cur and last_pose:
                        moved = math.hypot(cur[0] - last_pose[0], cur[1] - last_pose[1])
                        turned = abs(norm_angle(cur[2] - last_pose[2]))
                        if moved > 0.08 or turned > 0.15:
                            last_progress_ts = now
                            last_pose = cur
                        elif (now - last_progress_ts) > self.nav_stuck_timeout:
                            self.get_logger().warn('Nav2 approach relay stuck; sync-cancelling.')
                            self._cancel_nav_goal_sync(goal_handle, res_fut)
                            return 'FAILED'
                    time.sleep(0.10)
            finally:
                self._clear_active_nav_ref(goal_handle)

            if refreshed:
                continue

            # Nav2 finished at standoff pose: verify person visibility & readiness
            cur_end = self._get_robot_map_pose()
            det_end = self._find_detection(person, max_age_sec=1.0)
            if det_end is None:
                det_end = self._scan_360_for_person(person, scan_duration_sec=6.0)
                cur_end = self._get_robot_map_pose()
            if det_end is None or cur_end is None:
                return 'LOST'
            if self._is_ready_for_short_follow(det_end, cur_end):
                self._last_spotted_person_map = self._person_map_pos_from_det(det_end, cur_end)
                return 'READY_FOLLOW'
            p_end = self._person_map_pos_from_det(det_end, cur_end)
            if p_end is None or self.static_map.clearance_at(*p_end) < 0.15:
                return 'LOST'
            target_p = p_end

        # Final check on timeout
        cur_fin = self._get_robot_map_pose()
        det_fin = self._find_detection(person, max_age_sec=0.9)
        if self._is_ready_for_short_follow(det_fin, cur_fin):
            self._last_spotted_person_map = self._person_map_pos_from_det(det_fin, cur_fin)
            return 'READY_FOLLOW'
        return 'FAILED'

    # -------------------- Strict req_id RPC Calls --------------------
    def _call_manipulation(self, payload: dict, timeout_sec: float = 16.0) -> dict:
        self.req_seq += 1
        req_id = str(self.req_seq)
        payload = dict(payload)
        payload['req_id'] = req_id
        self.manip_tracker.begin(req_id)
        placing = payload.get('action') == 'place'
        if placing:
            self.release_tracker.begin(req_id)
        deadline = time.monotonic() + timeout_sec
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.manip_pub.publish(msg)
        withdrawn = 0.0
        if placing and self._wait_for_release(min(3.5, timeout_sec)):
            withdrawn = self._withdraw_after_release()
        res = self.manip_tracker.wait(max(0.0, deadline - time.monotonic()))
        if res is None:
            return {'success': False, 'message': 'Manipulation timeout'}
        if placing:
            res['withdrawn_m'] = withdrawn
        return res

    def _call_follower(self, target_person: str, timeout_sec: float = 22.0) -> dict:
        self.req_seq += 1
        req_id = str(self.req_seq)
        self.follow_tracker.begin(req_id)
        msg = String()
        msg.data = json.dumps({
            'req_id': req_id,
            'action': 'follow',
            'target_person': target_person,
            'person_map_pos': self._last_spotted_person_map,
            'target_max_dist': 0.42,
            'timeout_sec': max(6.0, timeout_sec - 2.0),
        })
        self.follow_pub.publish(msg)
        res = self.follow_tracker.wait(timeout_sec)
        if res is None:
            self._stop_follower()
            return {'success': False, 'reason': 'Follower timeout'}
        return res

    # -------------------- Main Instruction Handler --------------------
    def _user_cmd_cb(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        if self.task_busy:
            self._speak('当前正在执行递送任务，请等待当前任务完成后再下达新指令。')
            return
        threading.Thread(target=self._handle_instruction, args=(text,), daemon=True).start()

    def _abort_with_safe_stop(
        self,
        detail: str,
        speech: str,
        fruit: str,
        person: str,
        t_start: float,
        try_return_kitchen: bool = True,
    ):
        self._cleanup_trial(stow_arm=True, clear_costmaps=True)
        returned = self._return_kitchen_safe() if try_return_kitchen else False
        self._cleanup_trial(stow_arm=False, clear_costmaps=True)
        self._emit_state(
            'SAFE_STOP',
            detail,
            {
                'fruit': fruit,
                'person': person,
                'total_elapsed_sec': round(time.time() - t_start, 2),
                'returned_kitchen': returned,
            },
        )
        self._speak(speech)

    def _handle_instruction(self, text: str):
        self.task_busy = True
        t_start = time.time()
        cleaned_up = False
        is_delivery = False
        self._last_spotted_person_map = None
        try:
            self._emit_state('PLANNING', f'DeepSeek planning: {text}')
            plan_res = self.planner.plan_instruction(text)
            self.get_logger().info(f'LLM Plan Result ({plan_res.get("planner_source")}): {json.dumps(plan_res, ensure_ascii=False)}')

            # Innovation 1: Multi-turn clarification if instruction is incomplete/ambiguous
            if plan_res.get('status') == 'need_clarification':
                self._emit_state('CLARIFICATION', plan_res.get('clarification_question', ''))
                self._speak(plan_res.get('clarification_question', '请补充水果和目标人物。'))
                cleaned_up = True
                return

            intent = plan_res.get('intent')
            if intent == 'query_memory':
                summary = self.memory.summarize_person(plan_res.get('target_person'))
                self._emit_state('MEMORY_QUERY', summary)
                self._speak(summary)
                cleaned_up = True
                return

            if intent == 'return_kitchen':
                self._speak(plan_res.get('reply_speech', '正在返回厨房。'))
                kh = self.waypoints['kitchen_home']
                ok = self._navigate_to(kh['x'], kh['y'], kh['yaw'], precise_dock=True)
                self._speak('已回到厨房待命。' if ok else '返回厨房受阻，已安全停止。')
                cleaned_up = True
                return

            if intent != 'deliver_fruit':
                self._speak(plan_res.get('reply_speech', '暂不支持该指令，请下达水果递送或记忆查询指令。'))
                cleaned_up = True
                return

            is_delivery = True
            fruit = plan_res['fruit']
            person = plan_res['target_person']
            hint_region = plan_res.get('hint_region')
            self._speak(plan_res.get('reply_speech', f'收到！准备将{fruit}送给{person}。'))

            # ===== STEP 1: Navigate Kitchen -> Dining Table Dock =====
            dock = self.waypoints['dining_table_dock']
            self._emit_state('NAV_TO_TABLE', f'Navigating to dining table for {fruit}')
            nav_ok = self._navigate_to(dock['x'], dock['y'], dock['yaw'], precise_dock=True)
            if not nav_ok:
                self._speak('前往餐桌路径受阻，10秒内重试一次导航。')
                self._step_to_open_space(0.40, target_clearance=0.34)
                self._clear_nav2_costmaps()
                nav_ok = self._navigate_to(dock['x'], dock['y'], dock['yaw'], precise_dock=True)
                if not nav_ok:
                    self._abort_with_safe_stop(
                        'Navigation to dining table failed after retry.',
                        '前往餐桌持续受阻，已执行安全停止。',
                        fruit, person, t_start,
                    )
                    cleaned_up = True
                    return

            # ===== STEP 2: Detect Fruit & 4-DOF Arm Grasp (with <10s Retry Recovery) =====
            self._emit_state('DETECT_AND_GRASP', f'Detecting and grasping {fruit}')
            grasped = False
            for attempt in range(1, 3):
                t_det = time.time()
                fruit_det = None
                while (time.time() - t_det) < 5.0:
                    fruit_det = self._find_detection(fruit, max_age_sec=0.8)
                    if fruit_det is not None and fruit_det.get('pos_base') is not None:
                        break
                    time.sleep(0.15)

                if fruit_det is None:
                    self._speak(f'第{attempt}次未识别到{fruit}，微调视野后重试。')
                    self._fine_align_pose(dock['x'], dock['y'], dock['yaw'])
                    continue

                pb = fruit_det['pos_base']
                res = self._call_manipulation({'action': 'grasp', 'fruit': fruit, 'pos_base': pb})
                if res.get('success'):
                    self.get_logger().info(
                        f'Grasp succeeded: {res.get("message")} (visual_grasp_ok={res.get("visual_grasp_ok")})'
                    )
                    grasped = True
                    break
                self._speak(f'第{attempt}次抓取{fruit}未成功（{res.get("message")}），10秒内重新对准重试。')
                self._fine_align_pose(dock['x'], dock['y'], dock['yaw'])

            if not grasped:
                self._abort_with_safe_stop(
                    f'Grasp failed for {fruit} after retries.',
                    f'多次尝试抓取{fruit}均失败，已收臂并安全停止。',
                    fruit, person, t_start,
                )
                cleaned_up = True
                return

            self._speak(f'已稳固抓取{fruit}，先平稳退出餐桌区域，再根据语义记忆优先搜索{person}。')
            self._post_grasp_backup(duration_sec=2.2)

            # ===== STEP 3: Innovation 2 Semantic Memory Priority Search + Nav2 Approach Relay =====
            search_regions = self.memory.get_priority_search_order(person, hint_region=hint_region)
            order_cn = ' -> '.join(REGION_CN.get(r, r) for r in search_regions)
            self._emit_state('SEARCH_PERSON', f'Priority search for {person}: {order_cn}', {'order': search_regions})
            self.get_logger().info(f'Priority search order for {person}: {order_cn}')

            found_mode = None  # 'CLOSE' | 'FAR'
            for reg in search_regions:
                vps = self.waypoints['regions'][reg]['viewpoints']
                reg_cn = REGION_CN.get(reg, reg)
                for vp in vps:
                    self._emit_state('SEARCH_REGION', f'Checking {reg_cn} for {person}')
                    nav_res = self._navigate_to(
                        vp['x'], vp['y'], vp['yaw'],
                        precise_dock=False, timeout_sec=28.0, stop_on_person=person,
                    )
                    if nav_res == 'FOUND_CLOSE':
                        found_mode = 'CLOSE'
                        self._speak(f'已在{reg_cn}近距发现{person}！开始短距动态跟随并在0.5米内递送。')
                        break
                    if nav_res == 'FOUND_FAR':
                        found_mode = 'FAR'
                        self._speak(f'已在{reg_cn}发现{person}！先由导航安全接近至1米内再交接跟随。')
                        break
                    if not nav_res:
                        self._speak(f'前往{reg_cn}受阻，快速切换至下一搜索点。')
                        continue

                    det = self._scan_360_for_person(person, scan_duration_sec=9.5)
                    if det is not None:
                        cur_p = self._get_robot_map_pose()
                        self._last_spotted_person_map = self._person_map_pos_from_det(det, cur_p)
                        if self._is_ready_for_short_follow(det, cur_p):
                            found_mode = 'CLOSE'
                            self._speak(f'已在{reg_cn}近距发现{person}！开始短距动态跟随并在0.5米内递送。')
                        else:
                            found_mode = 'FAR'
                            self._speak(f'已在{reg_cn}发现{person}！先由导航安全接近至1米内再交接跟随。')
                        break
                if found_mode is not None:
                    break
                self._speak(f'{reg_cn}未发现{person}，立即换区搜索。')

            if found_mode is None:
                self._speak(f'所有区域均未找到{person}，10秒内启动安全返航回厨房。')
                self._cleanup_trial(stow_arm=True, clear_costmaps=True)
                returned = self._return_kitchen_safe()
                self._cleanup_trial(stow_arm=False, clear_costmaps=True)
                cleaned_up = True
                self._emit_state(
                    'ANOMALY_NOT_FOUND',
                    f'{person} not found in all 5 regions; returned safely.',
                    {
                        'fruit': fruit,
                        'person': person,
                        'total_elapsed_sec': round(time.time() - t_start, 2),
                        'returned_kitchen': returned,
                    },
                )
                return

            # ===== STEP 4: Nav2 Mid-Range Relay + Short-Range (<1.05m) Dynamic Follow & Placement =====
            self._emit_state('FOLLOW_AND_PLACE', f'Approaching and following {person} into safe lock band')
            if found_mode == 'FAR':
                approach_res = self._nav2_approach_person(person, self._last_spotted_person_map, max_duration_sec=28.0)
                if approach_res != 'READY_FOLLOW':
                    # One quick scan fallback if person moved slightly behind FOV
                    det_retry = self._scan_360_for_person(person, scan_duration_sec=8.0)
                    if det_retry is None:
                        self._abort_with_safe_stop(
                            f'Nav2 approach to {person} ended with {approach_res}.',
                            f'未能通过导航安全接近{person}，已安全停止并返航。',
                            fruit, person, t_start,
                        )
                        cleaned_up = True
                        return
                    cur_p = self._get_robot_map_pose()
                    if not self._is_ready_for_short_follow(det_retry, cur_p):
                        p_map = self._person_map_pos_from_det(det_retry, cur_p)
                        approach_res = self._nav2_approach_person(person, p_map, max_duration_sec=20.0)
                        if approach_res != 'READY_FOLLOW':
                            self._abort_with_safe_stop(
                                f'Nav2 approach retry to {person} ended with {approach_res}.',
                                f'未能通过导航安全接近{person}，已安全停止并返航。',
                                fruit, person, t_start,
                            )
                            cleaned_up = True
                            return

            follow_res = self._call_follower(person, timeout_sec=22.0)
            if not follow_res.get('success'):
                # Single clean Nav2 relay recovery (no early-lock ping-pong!)
                self.get_logger().warn(
                    f'Short-range follow did not lock ({follow_res.get("reason")}); attempting single Nav2 relay recovery.'
                )
                cur_p = self._get_robot_map_pose()
                if cur_p is not None and self.static_map.ready and self.static_map.clearance_at(cur_p[0], cur_p[1]) < 0.32:
                    self._step_to_open_space(0.40, target_clearance=0.34)
                self._clear_nav2_costmaps()

                p_hint = follow_res.get('person_map_pos') or self._last_spotted_person_map
                if p_hint is None:
                    det_re = self._scan_360_for_person(person, scan_duration_sec=8.0)
                    if det_re is not None:
                        p_hint = self._person_map_pos_from_det(det_re, self._get_robot_map_pose())
                if p_hint is not None:
                    approach_res = self._nav2_approach_person(person, (float(p_hint[0]), float(p_hint[1])), max_duration_sec=22.0)
                    if approach_res == 'READY_FOLLOW':
                        follow_res = self._call_follower(person, timeout_sec=20.0)

            if not follow_res.get('success'):
                self._abort_with_safe_stop(
                    f'Unable to stabilize within safe lock band of {person}: {follow_res.get("reason")}',
                    f'未能稳定接近{person}至安全递送距离，已安全停止避免碰撞。',
                    fruit, person, t_start,
                )
                cleaned_up = True
                return

            final_dist = follow_res.get('final_distance_m', 0.38)
            place_res = self._call_manipulation({'action': 'place'})
            if not place_res.get('success'):
                self._abort_with_safe_stop(
                    f'Placement failed for {fruit}: {place_res.get("message")}',
                    '放置物品异常，已收臂安全停止。',
                    fruit, person, t_start,
                )
                cleaned_up = True
                return

            self._speak(f'已在距离{person} {final_dist:.2f} 米处稳妥放下{fruit}，现在返回厨房。')

            # Step cleanly out of person/fruit/wall proximity to open space, then clear Nav2 costmaps
            if place_res.get('withdrawn_m', 0.0) < 0.35:
                self._step_to_open_space(0.45, target_clearance=0.34, force_move=True)
            self._clear_nav2_costmaps()

            # ===== STEP 5: Return to Kitchen =====
            self._emit_state('RETURN_KITCHEN', 'Returning to kitchen home base')
            kh = self.waypoints['kitchen_home']
            ret_ok = self._navigate_to(kh['x'], kh['y'], kh['yaw'], precise_dock=True)
            if not ret_ok:
                self._step_to_open_space(0.48, target_clearance=0.36, force_move=True)
                self._clear_nav2_costmaps()
                ret_ok = self._navigate_to(kh['x'], kh['y'], kh['yaw'], precise_dock=True)

            self._cleanup_trial(stow_arm=True, clear_costmaps=True)
            cleaned_up = True

            total_sec = time.time() - t_start
            self._emit_state(
                'COMPLETED' if ret_ok else 'COMPLETED_RETURN_WARN',
                f'End-to-end delivery finished in {total_sec:.1f}s (KPI <= 180s).',
                {
                    'fruit': fruit,
                    'person': person,
                    'final_place_dist_m': final_dist,
                    'total_elapsed_sec': round(total_sec, 2),
                    'returned_kitchen': ret_ok,
                },
            )
            self._speak(f'任务全部完成！已返回厨房待命，本次端到端总耗时 {total_sec:.1f} 秒。')
        finally:
            if not cleaned_up:
                self._cleanup_trial(stow_arm=is_delivery, clear_costmaps=is_delivery)
            else:
                self.cmd_vel_pub.publish(Twist())
            self.task_busy = False


def main(args=None):
    if rclpy is None:
        raise RuntimeError('rclpy is required to run task_orchestrator.')
    rclpy.init(args=args)
    node = TaskOrchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_vel_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
