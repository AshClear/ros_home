#!/usr/bin/env python3
"""
Short-Range Dynamic Human Follower Node (<1.05m final approach + Innovation 3 Tiered Safety Field).
- Tracks moving target person in real-time using /perception/detections (RGB-D)
- Uses shared StaticMapGrid (/map TRANSIENT_LOCAL) with fail-closed safety guards
- Wide collision-free lock band [0.28, 0.42]m (center dist ~0.49..0.63m, surface clearance ~0.05..0.19m << 0.50m)
- High-speed pursuit curve (>0.22 m/s) with moving-target feedforward so retreating humans (person_A @ 0.22m/s)
  are caught cleanly without oscillation or collision
- Never reports fake success inside EMERGENCY_BUFFER (<0.28m) and fully clears caches on stop
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, Optional, Tuple

from robot_manipulation.static_map_grid import StaticMapGrid

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.duration import Duration
    from rclpy.qos import (
        qos_profile_sensor_data,
        QoSProfile,
        ReliabilityPolicy,
        DurabilityPolicy,
    )
    from std_msgs.msg import String
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid
    import tf2_ros
except ImportError:
    rclpy = None
    Node = object


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def person_scan_center(scan, pos_base):
    """Associate a visual bearing with a complete 0.22 m radius arc, never a nearest ray.

    The laser is 0.13 m ahead of base_footprint, almost coincident with the camera.
    The result guides approach and vetoes depth spikes. It cannot confirm delivery.
    """
    if scan is None or pos_base is None or len(pos_base) < 2:
        return None
    bearing = math.atan2(pos_base[1], pos_base[0] - 0.12)
    radius = 0.22
    hits = []
    cluster = []
    for i, r in enumerate(scan.ranges):
        angle = scan.angle_min + i * scan.angle_increment
        valid = abs(angle) < 1.4 and scan.range_min < r < min(3.6, scan.range_max)
        if cluster and (not valid or abs(r - cluster[-1][1]) > 0.13):
            if len(cluster) >= 7:
                a = (cluster[0][0] + cluster[-1][0]) / 2
                # The middle rays see the near face. Verify angular width AND curvature
                # to reject walls, tabletops and partial returns at the laser minimum.
                middle = len(cluster) // 2
                d = sum(v for _, v in cluster[middle-1:middle+2]) / 3 + radius
                width = 2 * d * math.sin((cluster[-1][0] - cluster[0][0]) / 2)
                if abs(a - bearing) <= 0.30 and 0.34 <= width <= 0.48:
                    residual = sum(
                        abs(math.hypot(d - v * math.cos(t - a), v * math.sin(t - a)) - radius)
                        for t, v in cluster
                    ) / len(cluster)
                    if residual < 0.020:
                        hits.append((0.13 + d * math.cos(a), d * math.sin(a)))
            cluster = []
        if valid:
            cluster.append((angle, r))
    return hits[0] if len(hits) == 1 else None


class FollowerSafetyController:
    """
    Pure-Python short-range human follower & safety state machine.
    Separated from ROS plumbing so the exact production control law can be unit-tested offline.
    """

    def __init__(self, static_map: StaticMapGrid):
        self.static_map = static_map
        self.active = False
        self.req_id = ''
        self.target_person = ''

        # Wide collision-free lock band [0.28, 0.42]m (14cm width)
        self.emergency_dist = 0.28
        self.target_max_dist = 0.42
        self.start_time = 0.0
        self.timeout_sec = 22.0

        self.last_det_time = 0.0
        self.person_pos_base: Optional[Tuple[float, float, float]] = None
        self.person_dist: Optional[float] = None
        self.in_zone_since: Optional[float] = None
        self.in_zone_frames = 0
        self.in_zone_last_det_ts = 0.0
        self.emergency_since: Optional[float] = None
        self.obstacle_avoid_since: Optional[float] = None
        self.depth_conflict_since: Optional[float] = None
        self.pose_missing_since: Optional[float] = None
        self.last_cmd_lin = 0.0

        # Moving-target radial away-velocity estimator (for chasing 0.22m/s retreating humans)
        self._prev_det_dist: Optional[float] = None
        self._prev_det_ts = 0.0
        self._lin_cmd_accum = 0.0
        self._lin_cmd_ticks = 0
        self.est_person_away_v = 0.0

        self.min_front_lidar = 9.9
        self.front_lidar_bearing = 0.0
        self.min_front_left_lidar = 9.9
        self.min_left_lidar = 9.9
        self.min_right_lidar = 9.9
        self.min_rear_lidar = 9.9
        self.last_seen_y = 0.0
        self.person_map_pos = None
        self.scan = None
        self.scan_time = 0.0
        self.search_yaw = None
        self.yield_until = 0.0
        self.recent_detections: Dict[str, Tuple[float, Tuple[float, float, float]]] = {}

    def _reset_lock_state(self) -> None:
        self.in_zone_since = None
        self.in_zone_frames = 0
        self.in_zone_last_det_ts = 0.0

    def _reset_motion_estimators(self) -> None:
        self._reset_lock_state()
        self.yield_until = 0.0
        self.depth_conflict_since = None
        self.emergency_since = None
        self.obstacle_avoid_since = None
        self.pose_missing_since = None
        self.last_cmd_lin = 0.0
        self._prev_det_dist = None
        self._prev_det_ts = 0.0
        self._lin_cmd_accum = 0.0
        self._lin_cmd_ticks = 0
        self.est_person_away_v = 0.0

    def stop(self) -> None:
        """Halt follower and thoroughly clear cached detections & state to prevent cross-trial leakage."""
        self.active = False
        self.req_id = ''
        self.target_person = ''
        self.person_pos_base = None
        self.person_dist = None
        self.last_det_time = 0.0
        self.last_seen_y = 0.0
        self.person_map_pos = None
        self.search_yaw = None
        self.recent_detections.clear()
        self._reset_motion_estimators()

    def start_follow(
        self,
        req_id: str,
        target_person: str,
        now: float,
        target_max_dist: float = 0.42,
        timeout_sec: float = 22.0,
        person_map_pos=None,
    ) -> None:
        self.req_id = str(req_id)
        self.target_person = str(target_person)
        # Enforce [emergency_dist + 0.10, 0.46]m lock band
        self.target_max_dist = max(self.emergency_dist + 0.10, min(0.46, float(target_max_dist)))
        self.timeout_sec = float(timeout_sec)
        self.start_time = float(now)
        self.person_map_pos = person_map_pos
        self.search_yaw = None
        self.last_seen_y = 0.0
        self._reset_motion_estimators()

        cached = self.recent_detections.get(self.target_person)
        if cached is not None and (now - cached[0]) <= 0.65:
            pb = cached[1]
            self.person_pos_base = pb
            self.person_dist = max(0.0, math.hypot(pb[0], pb[1]) - 0.12)
            self.last_seen_y = pb[1]
            self.last_det_time = cached[0]
            self._prev_det_dist = self.person_dist
            self._prev_det_ts = cached[0]
        else:
            self.person_pos_base = None
            self.person_dist = None
            self.last_det_time = 0.0
        self.active = True

    def on_detections(self, detections: list, now: float) -> None:
        best_by_cls: Dict[str, Tuple[float, Tuple[float, float, float]]] = {}
        for d in detections:
            cls_name = d.get('class_name')
            pb = d.get('pos_base')
            if cls_name and pb is not None and len(pb) >= 3:
                conf = float(d.get('confidence', 0.0))
                if not all(math.isfinite(v) for v in pb[:3]) or pb[0] <= 0:
                    continue
                # Prefer the physically continuous box, not a higher-confidence
                # second box on the far wall behind the same person.
                prev = self.recent_detections.get(cls_name)
                if prev and 0 <= now - prev[0] < 1.3:
                    delta = math.hypot(*pb[:2]) - math.hypot(*prev[1][:2])
                    if delta > 0.32 + 0.50 * (now - prev[0]):
                        continue
                if cls_name not in best_by_cls or conf > best_by_cls[cls_name][0]:
                    best_by_cls[cls_name] = (conf, (float(pb[0]), float(pb[1]), float(pb[2])))

        for cls_name, (_, pb) in best_by_cls.items():
            self.recent_detections[cls_name] = (now, pb)

        if not self.active or self.target_person not in best_by_cls:
            return

        pb = best_by_cls[self.target_person][1]
        dist = max(0.0, math.hypot(pb[0], pb[1]) - 0.12)
        bearing = math.atan2(pb[1], pb[0])

        # Estimate person radial away-velocity using robot commanded speed since last detection
        if self._prev_det_dist is not None and self._prev_det_ts > 0.0:
            dt = now - self._prev_det_ts
            if 0.10 <= dt <= 0.90:
                avg_v_r = (
                    (self._lin_cmd_accum / self._lin_cmd_ticks)
                    if self._lin_cmd_ticks > 0
                    else self.last_cmd_lin
                )
                d_dist_dt = (dist - self._prev_det_dist) / dt
                raw_away = d_dist_dt + avg_v_r * max(0.0, math.cos(bearing))
                raw_away = max(-0.30, min(0.28, raw_away))
                self.est_person_away_v = 0.45 * raw_away + 0.55 * self.est_person_away_v
            elif dt > 0.90:
                self.est_person_away_v *= 0.5

        self._prev_det_dist = dist
        self._prev_det_ts = now
        self._lin_cmd_accum = 0.0
        self._lin_cmd_ticks = 0

        self.person_pos_base = pb
        self.person_dist = dist
        self.last_seen_y = pb[1]
        self.last_det_time = now
        self.search_yaw = None

    def update_lidar(
        self,
        min_front: float,
        front_bearing: float,
        min_front_left: float,
        min_left: float,
        min_right: float,
        min_rear: float,
    ) -> None:
        self.min_front_lidar = min_front
        self.front_lidar_bearing = front_bearing
        self.min_front_left_lidar = min_front_left
        self.min_left_lidar = min_left
        self.min_right_lidar = min_right
        self.min_rear_lidar = min_rear

    def step(
        self,
        now: float,
        cur_pose: Optional[Tuple[float, float, float]],
    ) -> Dict[str, Any]:
        """
        Compute one control tick. Returns dict:
          {
            'cmd_lin': float,
            'cmd_ang': float,
            'zone': str,
            'dist_m': Optional[float],
            'bearing_rad': float,
            'finish': Optional[Tuple[bool, str, Optional[dict]]],
          }
        """
        if not self.active:
            return {'cmd_lin': 0.0, 'cmd_ang': 0.0, 'zone': 'IDLE', 'dist_m': None, 'bearing_rad': 0.0, 'finish': None}

        if (now - self.start_time) > self.timeout_sec:
            return self._make_finish(False, 'Follow timeout exceeded before stabilizing inside lock band.')

        det_age = (now - self.last_det_time) if self.last_det_time > 0.0 else 999.0
        lost_sec = now - max(self.start_time, self.last_det_time)
        if lost_sec >= 4.5:
            return self._make_finish(
                False, 'Target lost for 4.5s; returning control to Nav2.',
                extra={'person_map_pos': self.person_map_pos},
            )

        # The laser cannot measure below 0.25 m. Yield before an oncoming
        # pedestrian crosses that blind zone, including during a camera dropout.
        if (now - self.scan_time <= 0.25 and self.min_front_lidar < 0.30
                and (det_age > 0.65 or self.person_dist is None or self.person_dist > 0.55)):
            self.yield_until = now + 0.32
        if now < self.yield_until:
            self._reset_lock_state()
            if cur_pose is None or not self.static_map.ready:
                self._record_cmd(0.0)
                return self._check_pose_timeout(now, 'WAIT_TF_YIELD', None, 0.0)
            back_safe = (
                now - self.scan_time <= 0.25 and self.min_rear_lidar > 0.56
                and self.static_map.lookahead_is_clear(
                    cur_pose[0], cur_pose[1], cur_pose[2] + math.pi, lookahead_m=0.32, min_clearance_m=0.28
                )
            )
            speed = -0.25 if back_safe else 0.0
            self._record_cmd(speed)
            return {'cmd_lin': speed, 'cmd_ang': 0.0, 'zone': 'YIELD', 'dist_m': None,
                    'bearing_rad': 0.0, 'finish': None}

        # Bridge a short gap between camera frames only if the same bearing
        # still contains a complete, unambiguous arc. Never use it for a lock.
        center = None
        if self.person_pos_base is not None and det_age <= 1.15 and now - self.scan_time <= 0.25:
            center = person_scan_center(self.scan, self.person_pos_base)
        if self.person_pos_base is None or (det_age > 0.85 and center is None):
            self._reset_lock_state()
            self.depth_conflict_since = None
            self.emergency_since = None
            self.obstacle_avoid_since = None
            if self.person_pos_base is None and self.person_map_pos is None and lost_sec < 0.5:
                self._record_cmd(0.0)
                return {'cmd_lin': 0.0, 'cmd_ang': 0.0, 'zone': 'WAIT_DET', 'dist_m': None, 'bearing_rad': 0.0, 'finish': None}

            # Arm-sweep safety guard before in-place search rotation (fail-closed if pose/map missing or too tight)
            if cur_pose is None or not self.static_map.ready:
                self._record_cmd(0.0)
                return self._check_pose_timeout(now, 'WAIT_TF_LOST', None, 0.0)
            self.pose_missing_since = None
            if self.static_map.clearance_at(cur_pose[0], cur_pose[1]) < 0.24:
                return self._make_finish(
                    False,
                    'STATIC_MAP_GUARD: too close to static obstacle for safe in-place scan rotation.',
                    extra={'static_map_guard': True, 'person_map_pos': None},
                )
            # Recenter on the last reliable map bearing, then sweep both sides
            # of that bearing. A stale lateral sign must not trigger a full turn.
            rx, ry, yaw = cur_pose
            if self.search_yaw is None:
                p = self.person_map_pos
                self.search_yaw = math.atan2(p[1] - ry, p[0] - rx) if p is not None else yaw
            direction = 1.0 if self.last_seen_y >= 0 else -1.0
            offset = 0.0 if lost_sec < 1.3 else (0.66 if lost_sec < 2.55 else -0.76)
            err = self.search_yaw + direction * offset - yaw
            ang = max(-0.85, min(0.85, 2.3 * math.atan2(math.sin(err), math.cos(err))))
            self._record_cmd(0.0)
            return {'cmd_lin': 0.0, 'cmd_ang': ang, 'zone': 'REACQUIRE', 'dist_m': None, 'bearing_rad': err, 'finish': None}

        px, py, _ = self.person_pos_base
        dist = max(0.0, math.hypot(px, py) - 0.12)
        bearing = math.atan2(py, px)
        self.person_dist = dist
        if center is not None:
            bearing = math.atan2(center[1], center[0])
            self.last_seen_y = center[1]

        # Decay radial velocity estimate if detection is aging
        if det_age > 0.70:
            self.est_person_away_v *= 0.92

        person_map_pos = self.person_map_pos
        if cur_pose is not None:
            rx, ry, ryaw = cur_pose
            cx, cy = center or (px, py)
            tx = rx + cx * math.cos(ryaw) - cy * math.sin(ryaw)
            ty = ry + cx * math.sin(ryaw) + cy * math.cos(ryaw)
            if (center is not None or (det_age < 0.10 and dist <= 1.2)) and self.static_map.clearance_at(tx, ty) >= 0.15:
                person_map_pos = self.person_map_pos = [round(tx, 3), round(ty, 3)]

        # When RGB-D sees through the box, stop and aim for a fresh frame.
        # The laser measurement never substitutes for the visual lock distance.
        depth_conflict = dist > 1.35 or (
            center is not None and abs(math.hypot(*center) - math.hypot(px, py)) > 0.34
        )
        if not depth_conflict:
            self.depth_conflict_since = None

        # Detect non-target / intervening obstacles via LiDAR
        intervening_obstacle = (
            dist > self.target_max_dist
            and self.min_front_lidar < 0.40
            and self.min_front_lidar < (dist - 0.15)
        )
        non_target_obstacle = (
            intervening_obstacle
            or (self.min_front_lidar < 0.36 and abs(self.front_lidar_bearing - bearing) > 0.42)
            or (dist > self.target_max_dist and self.min_front_left_lidar < 0.32 and bearing < 0.30)
        )
        if center is not None and non_target_obstacle:
            # Do not steer away from the very arc associated with the visual ID.
            # A nearer return or a separate side obstacle still vetoes motion.
            ray = self.front_lidar_bearing
            hit = (0.13 + self.min_front_lidar * math.cos(ray), self.min_front_lidar * math.sin(ray))
            if abs(math.dist(hit, center) - 0.22) < 0.04 and self.min_front_left_lidar >= 0.32:
                non_target_obstacle = False

        # Tiered Human-Aware Safety Field (Innovation 3)
        safety_zone = 'TRACKING'
        cmd_lin = 0.0
        cmd_ang = 0.0
        slow_upper = self.target_max_dist + 0.13  # 0.55m when target_max_dist=0.42m
        # Lead compensation when chasing a retreating person: enter 5cm deeper into [0.28, 0.42]m
        # before braking to zero so the person does not walk out of 0.42m during the 0.18s lock hold.
        lock_entry_dist = (
            max(self.emergency_dist + 0.06, self.target_max_dist - 0.05)
            if (self.est_person_away_v > 0.08 and self.in_zone_since is None)
            else self.target_max_dist
        )

        if depth_conflict:
            safety_zone = 'VERIFY_DEPTH'
            self._reset_lock_state()
            if self.depth_conflict_since is None:
                self.depth_conflict_since = now
            elif now - self.depth_conflict_since >= 2.0:
                return self._make_finish(False, 'Inconsistent target depth for 2s; hand back to Nav2.',
                                         extra={'person_map_pos': person_map_pos})
            cmd_ang = max(-0.7, min(0.7, 2.0 * bearing))
        elif dist < self.emergency_dist:
            # Too close (<0.28m): brake & back gently into [0.28, 0.42]m lock band.
            # NEVER report fake success while dist < emergency_dist!
            safety_zone = 'EMERGENCY_BUFFER'
            self._reset_lock_state()
            self.obstacle_avoid_since = None
            if self.emergency_since is None:
                self.emergency_since = now

            rear_map_ok = False
            if cur_pose is not None and self.static_map.ready:
                rear_map_ok = self.static_map.lookahead_is_clear(
                    cur_pose[0], cur_pose[1], cur_pose[2] + math.pi,
                    lookahead_m=0.28, min_clearance_m=0.25, step_m=0.05,
                )
            rear_clear = (self.min_rear_lidar > 0.48) and rear_map_ok

            if rear_clear and (now - self.emergency_since) < 2.2:
                # A clipped, split close-up can put the box on the wrong side
                # of the person. Preserve the checked reverse corridor.
                cmd_lin = -0.24
            else:
                cmd_lin = 0.0
                # If still colliding/too-close after rear is blocked or backup timed out, abort safely!
                if (now - self.emergency_since) >= 1.2:
                    return self._make_finish(
                        False,
                        f'EMERGENCY_TOO_CLOSE: dist={dist:.3f}m < {self.emergency_dist:.2f}m and rear blocked; refusing unsafe placement.',
                        extra={'emergency_too_close': True, 'person_map_pos': person_map_pos},
                    )
        elif non_target_obstacle:
            safety_zone = 'OBSTACLE_AVOID'
            self._reset_lock_state()
            self.emergency_since = None
            if self.obstacle_avoid_since is None:
                self.obstacle_avoid_since = now
            elif (now - self.obstacle_avoid_since) >= 2.2:
                return self._make_finish(
                    False,
                    'OBSTACLE_BLOCKED: non-target obstacle persists >2.2s; hand back to Nav2.',
                    extra={'obstacle_blocked': True, 'person_map_pos': person_map_pos},
                )
            cmd_lin = -0.06 if (self.min_front_lidar < 0.28 and self.min_rear_lidar > 0.50) else 0.0
            if abs(bearing) > 0.15:
                cmd_ang = max(-0.65, min(0.65, 1.6 * bearing))
            else:
                cmd_ang = 0.40 if self.min_left_lidar >= self.min_right_lidar else -0.40
        elif abs(bearing) > 0.28 or (det_age > 0.65 and center is None and dist > lock_entry_dist):
            # Face the person before driving, especially after a turning Nav2 cancellation.
            safety_zone = 'ALIGN_HEADING'
            self._reset_lock_state()
            self.emergency_since = None
            self.obstacle_avoid_since = None
            cmd_ang = max(-0.80, min(0.80, 2.2 * bearing))
        elif dist <= lock_entry_dist:
            # Safely inside [0.28, 0.42]m lock band
            safety_zone = 'DELIVERY_LOCK'
            self.emergency_since = None
            self.obstacle_avoid_since = None
            cmd_lin = 0.0
            cmd_ang = max(-0.45, min(0.45, 1.4 * bearing)) if abs(bearing) > 0.14 else 0.0
            if cur_pose is None or not self.static_map.ready:
                self._reset_lock_state()
                self._record_cmd(0.0)
                return self._check_pose_timeout(now, 'FAIL_CLOSED_NO_MAP_TF', dist, bearing)
            if abs(bearing) <= 0.28 and det_age <= 0.65:
                if self.in_zone_since is None:
                    self.in_zone_since = now
                    self.in_zone_frames = 1
                    self.in_zone_last_det_ts = self.last_det_time
                else:
                    if self.last_det_time > self.in_zone_last_det_ts:
                        self.in_zone_frames += 1
                        self.in_zone_last_det_ts = self.last_det_time
                held_sec = now - self.in_zone_since
                nearly_stopped = abs(self.last_cmd_lin) <= 0.08
                if held_sec >= 0.18 or (self.in_zone_frames >= 2 and nearly_stopped and held_sec >= 0.12):
                    return self._make_finish(
                        True,
                        f'Followed and locked safely in [{self.emergency_dist:.2f}, {self.target_max_dist:.2f}]m at {dist:.3f}m.',
                    )
            else:
                self._reset_lock_state()
        elif dist <= slow_upper:
            # Short deceleration band (0.42..0.55m): 0.24 -> 0.12 m/s (last 8cm down to 0.10 m/s for static),
            # plus moving-away feedforward so 0.22 m/s retreating person_A is caught reliably without stalling.
            safety_zone = 'SLOW_APPROACH'
            self._reset_lock_state()
            self.emergency_since = None
            self.obstacle_avoid_since = None
            rem = max(0.0, dist - self.target_max_dist)
            frac = min(1.0, rem / 0.13)
            v_base = 0.12 + (0.24 - 0.12) * frac
            if rem <= 0.08:
                v_base = min(v_base, 0.10 + 0.02 * (rem / 0.08))
            if self.est_person_away_v > 0.06:
                v_lin = min(0.32, max(v_base, self.est_person_away_v + 0.09))
            else:
                v_lin = v_base
            cmd_lin = v_lin * max(0.0, math.cos(bearing))
            cmd_ang = max(-0.75, min(0.75, 1.6 * bearing))
        else:
            # Active pursuit zone (>0.55m): brisk 0.32 m/s (> 0.22 m/s person_A speed)
            safety_zone = 'ACTIVE_FOLLOW'
            self._reset_lock_state()
            self.emergency_since = None
            self.obstacle_avoid_since = None
            v_lin = 0.32
            cmd_lin = v_lin * max(0.0, math.cos(bearing))
            cmd_ang = max(-0.85, min(0.85, 1.8 * bearing))

        # Brake on live scan even if the previous RGB-D sample is still being held.
        if cmd_lin > 0 and center is not None:
            closing_limit = 3.0 * (math.hypot(*center) - 0.57) + self.est_person_away_v
            cmd_lin = min(cmd_lin, max(0.0, closing_limit))
            if det_age > 0.65:
                cmd_lin = min(cmd_lin, max(0.0, 2.0 * (math.hypot(*center) - 0.66)))

        # ===== FAIL-CLOSED Static /map Guard before publishing ANY non-zero motion =====
        if abs(cmd_lin) > 1e-4 or abs(cmd_ang) > 1e-4:
            if cur_pose is None or not self.static_map.ready:
                self._record_cmd(0.0)
                return self._check_pose_timeout(now, 'FAIL_CLOSED_NO_MAP_TF', dist, bearing)
            self.pose_missing_since = None
            rx, ry, ryaw = cur_pose

            # Guard in-place/steering rotation if robot is tightly wedged against a static obstacle
            if abs(cmd_ang) > 1e-4 and self.static_map.clearance_at(rx, ry) < 0.24:
                return self._make_finish(
                    False,
                    'STATIC_MAP_GUARD: current clearance <0.24m unsafe for arm-sweep rotation; hand back to Nav2.',
                    extra={'static_map_guard': True, 'person_map_pos': person_map_pos},
                )

            if cmd_lin > 1e-4:
                fwd_clear = self.static_map.lookahead_is_clear(
                    rx, ry, ryaw, lookahead_m=0.35, min_clearance_m=0.25, step_m=0.05
                )
                steer_clear = True
                if abs(bearing) > 0.12:
                    steer_ang = ryaw + max(-0.35, min(0.35, bearing))
                    steer_clear = self.static_map.lookahead_is_clear(
                        rx, ry, steer_ang, lookahead_m=0.35, min_clearance_m=0.25, step_m=0.05
                    )
                if not fwd_clear or not steer_clear:
                    self._record_cmd(0.0)
                    # Only succeed if strictly inside valid lock band [emergency_dist, target_max_dist]
                    if (
                        self.emergency_dist <= dist <= self.target_max_dist
                        and det_age <= 0.65
                        and abs(bearing) <= 0.28
                    ):
                        return self._make_finish(
                            True,
                            f'Static /map guard halted forward motion inside lock band at {dist:.3f}m.',
                        )
                    return self._make_finish(
                        False,
                        'STATIC_MAP_GUARD: forward 0.35m lookahead enters inflated static /map obstacle; hand back to Nav2.',
                        extra={
                            'static_map_guard': True,
                            'person_map_pos': person_map_pos,
                        },
                    )
            elif cmd_lin < -1e-4:
                rear_clear_map = self.static_map.lookahead_is_clear(
                    rx, ry, ryaw + math.pi, lookahead_m=0.30, min_clearance_m=0.25, step_m=0.05
                )
                if not rear_clear_map:
                    cmd_lin = 0.0
        else:
            if cur_pose is not None and self.static_map.ready:
                self.pose_missing_since = None

        self._record_cmd(cmd_lin)
        return {
            'cmd_lin': cmd_lin,
            'cmd_ang': cmd_ang,
            'zone': safety_zone,
            'dist_m': dist,
            'bearing_rad': bearing,
            'finish': None,
        }

    def _record_cmd(self, cmd_lin: float) -> None:
        self.last_cmd_lin = cmd_lin
        self._lin_cmd_accum += cmd_lin
        self._lin_cmd_ticks += 1

    def _check_pose_timeout(
        self,
        now: float,
        zone: str,
        dist: Optional[float],
        bearing: float,
    ) -> Dict[str, Any]:
        if self.pose_missing_since is None:
            self.pose_missing_since = now
        elif (now - self.pose_missing_since) >= 2.5:
            return self._make_finish(
                False,
                'FAIL_CLOSED: map->base_footprint TF or static /map unavailable for >2.5s.',
                extra={'static_map_guard': True},
            )
        return {
            'cmd_lin': 0.0,
            'cmd_ang': 0.0,
            'zone': zone,
            'dist_m': dist,
            'bearing_rad': bearing,
            'finish': None,
        }

    def _make_finish(self, success: bool, reason: str, extra: Optional[dict] = None) -> Dict[str, Any]:
        self.active = False
        self.last_cmd_lin = 0.0
        return {
            'cmd_lin': 0.0,
            'cmd_ang': 0.0,
            'zone': 'FINISHED',
            'dist_m': self.person_dist,
            'bearing_rad': 0.0,
            'finish': (success, reason, extra),
        }


class HumanFollowerNode(Node):
    def __init__(self):
        if rclpy is None:
            raise RuntimeError('rclpy is required to instantiate HumanFollowerNode.')
        super().__init__('human_follower_node')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.result_pub = self.create_publisher(String, '/follower/result', 10)
        self.state_pub = self.create_publisher(String, '/follower/state', 10)

        self.create_subscription(String, '/follower/cmd', self._cmd_cb, 10)
        self.create_subscription(String, '/perception/detections', self._det_cb, 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.static_map = StaticMapGrid()
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, map_qos)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.controller = FollowerSafetyController(self.static_map)
        self.timer = self.create_timer(0.06, self._control_loop)
        self.get_logger().info(
            'HumanFollowerNode ready (short-range [0.28, 0.42]m lock band + fail-closed /map guard).'
        )

    def _map_cb(self, msg: OccupancyGrid):
        self.static_map.update(msg)
        self.get_logger().info(
            f'Cached static /map grid ({self.static_map.width}x{self.static_map.height} @ {self.static_map.resolution:.3f}m).'
        )

    def _cmd_cb(self, msg: String):
        try:
            cmd = json.loads(msg.data)
        except Exception:
            return
        act = cmd.get('action', '')
        if act == 'stop':
            self.controller.stop()
            self.cmd_vel_pub.publish(Twist())
            return
        if act == 'follow':
            self.controller.start_follow(
                req_id=str(cmd.get('req_id', '0')),
                target_person=str(cmd.get('target_person', '')),
                now=time.time(),
                target_max_dist=float(cmd.get('target_max_dist', 0.42)),
                timeout_sec=float(cmd.get('timeout_sec', 22.0)),
                person_map_pos=cmd.get('person_map_pos'),
            )
            self.get_logger().info(
                f'Started following {self.controller.target_person} '
                f'to lock band [{self.controller.emergency_dist:.2f}, {self.controller.target_max_dist:.2f}]m '
                f'(req_id={self.controller.req_id})'
            )

    def _det_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        self.controller.on_detections(data.get('detections', []), time.time())

    def _scan_cb(self, msg: LaserScan):
        self.controller.scan = msg
        self.controller.scan_time = time.time()
        min_front = 9.9
        min_front_ang = 0.0
        min_front_left = 9.9
        min_left = 9.9
        min_right = 9.9
        min_rear = 9.9
        ang = msg.angle_min
        for r in msg.ranges:
            if msg.range_min < r < msg.range_max:
                if -0.55 <= ang <= 0.55 and r < min_front:
                    min_front = r
                    min_front_ang = ang
                if 0.40 <= ang <= 1.05 and r < min_front_left:
                    min_front_left = r
                if 0.35 <= ang <= 1.30 and r < min_left:
                    min_left = r
                if -1.30 <= ang <= -0.35 and r < min_right:
                    min_right = r
                if (ang >= 2.25 or ang <= -2.25) and r < min_rear:
                    min_rear = r
            ang += msg.angle_increment
        self.controller.update_lidar(
            min_front=min_front,
            front_bearing=min_front_ang,
            min_front_left=min_front_left,
            min_left=min_left,
            min_right=min_right,
            min_rear=min_rear,
        )

    def _get_robot_map_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time(), timeout=Duration(seconds=0.05))
            t = tf.transform.translation
            return (t.x, t.y, _yaw_from_quat(tf.transform.rotation))
        except Exception:
            return None

    def _publish_finish(self, success: bool, reason: str, extra: Optional[dict] = None):
        self.cmd_vel_pub.publish(Twist())
        res = {
            'req_id': self.controller.req_id,
            'target_person': self.controller.target_person,
            'success': bool(success),
            'final_distance_m': round(self.controller.person_dist, 3) if self.controller.person_dist is not None else None,
            'reason': reason,
        }
        if extra:
            res.update(extra)
        out = String()
        out.data = json.dumps(res, ensure_ascii=False)
        self.result_pub.publish(out)
        self.get_logger().info(
            f'Follow finished (req_id={res["req_id"]}): success={success}, dist={res["final_distance_m"]}, reason={reason}'
        )

    def _control_loop(self):
        if not self.controller.active:
            return
        now = time.time()
        cur_pose = self._get_robot_map_pose()
        out = self.controller.step(now, cur_pose)

        if out['finish'] is not None:
            success, reason, extra = out['finish']
            self._publish_finish(success, reason, extra)
            return

        cmd = Twist()
        cmd.linear.x = float(out['cmd_lin'])
        cmd.angular.z = float(out['cmd_ang'])
        self.cmd_vel_pub.publish(cmd)

        if getattr(self, '_last_zone', None) != out['zone']:
            self._last_zone = out['zone']
            self.get_logger().info(
                f'Follow zone={out["zone"]} dist={out["dist_m"]} bearing={out["bearing_rad"]:.2f} '
                f'front={self.controller.min_front_lidar:.2f} rear={self.controller.min_rear_lidar:.2f}'
            )
        if out['dist_m'] is not None:
            st = String()
            st.data = json.dumps({
                'zone': out['zone'],
                'target': self.controller.target_person,
                'dist_m': round(out['dist_m'], 3),
                'bearing_rad': round(out['bearing_rad'], 3),
            })
            self.state_pub.publish(st)


def main(args=None):
    if rclpy is None:
        raise RuntimeError('rclpy is required to run human_follower_node.')
    rclpy.init(args=args)
    node = HumanFollowerNode()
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
