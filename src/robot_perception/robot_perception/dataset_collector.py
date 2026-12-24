#!/usr/bin/env python3
"""
Automated Multi-View Gazebo Dataset Collector for YOLOv8 Training.
- Captures multi-angle, multi-distance views of all 5 fruits on the dining table
- Captures full 360-deg (8-yaw) multi-distance views of all 5 realistic humans (person_A..person_E)
  both in their home rooms and in open cross-room backgrounds to avoid background overfitting
- Synchronizes with fresh RGB & Depth frames after every teleport (robust to low VM RTF)
- Uses Gazebo ground-truth 3D poses + RGB-D depth visibility & silhouette refinement to eliminate
  wall-occluded false labels and produce tight YOLO bounding boxes for all visible entities
"""

import json
import math
import os
import random
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from gazebo_msgs.srv import GetEntityState, SetEntityState
from gazebo_msgs.msg import EntityState

# (class_id, (dim_x, dim_y, dim_z), z_center_offset)
CLASS_SPECS = {
    'fruit_apple':  (0, (0.095, 0.095, 0.105), 0.005),
    'fruit_orange': (1, (0.095, 0.095, 0.098), 0.000),
    'fruit_banana': (2, (0.075, 0.165, 0.060), 0.000),
    'fruit_pear':   (3, (0.090, 0.090, 0.125), 0.010),
    'fruit_grape':  (4, (0.098, 0.098, 0.110), 0.010),
    'person_A':     (5, (0.50, 0.50, 1.80), 0.900),
    'person_B':     (6, (0.50, 0.50, 1.66), 0.830),
    'person_C':     (7, (0.48, 0.48, 1.56), 0.780),
    'person_D':     (8, (0.54, 0.54, 1.75), 0.875),
    'person_E':     (9, (0.50, 0.50, 1.70), 0.850),
}

CLASS_NAMES = [
    'apple', 'orange', 'banana', 'pear', 'grape',
    'person_A', 'person_B', 'person_C', 'person_D', 'person_E',
]

FRUIT_ENTITIES = ['fruit_apple', 'fruit_orange', 'fruit_banana', 'fruit_pear', 'fruit_grape']
PERSON_ENTITIES = ['person_A', 'person_B', 'person_C', 'person_D', 'person_E']

# Collision-free, line-of-sight-verified (person_xy, [robot_xy, ...]) per room
HOME_ROOM_SETUPS = {
    'person_A': [
        ((5.40, 4.80), [(5.40, 2.40), (5.40, 3.20), (6.70, 5.20), (7.50, 5.30)]),
        ((5.40, 2.60), [(5.40, 4.40), (5.60, 5.20)]),
    ],
    'person_B': [
        ((10.60, 5.65), [(9.30, 5.65), (8.50, 5.65), (12.20, 5.65), (13.10, 5.65)]),
        ((12.20, 5.65), [(10.40, 5.65), (9.60, 5.40)]),
    ],
    'person_C': [
        ((3.05, 1.50), [(3.05, 2.85), (3.05, 3.55), (3.05, 4.25)]),
        ((3.05, 3.60), [(3.05, 2.25), (3.05, 1.50), (4.80, 4.30)]),
    ],
    'person_D': [
        ((13.45, 2.30), [(13.10, 3.65), (12.75, 4.20), (11.80, 2.95)]),
        ((13.45, 3.20), [(12.60, 2.20), (11.70, 3.05), (10.90, 2.70)]),
    ],
    'person_E': [
        ((6.50, 1.15), [(7.85, 1.15), (8.70, 1.15), (6.50, 2.45), (7.20, 2.60)]),
        ((9.80, 1.15), [(8.35, 1.15), (7.50, 1.15), (9.80, 2.55)]),
    ],
}

# Open hallway/living-dining spots for cross-background diversity
CROSS_BG_SETUP = (
    (7.60, 5.55),
    [(6.00, 5.55), (9.35, 5.55), (7.60, 4.25), (6.20, 4.65)],
)


def quat_from_yaw(yaw: float):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def rpy_from_quat(qx: float, qy: float, qz: float, qw: float):
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class DatasetCollector(Node):
    def __init__(self):
        super().__init__('dataset_collector')
        self.declare_parameter('output_dir', os.path.expanduser('~/home_robot_dataset'))
        self.declare_parameter('val_every', 5)
        self.declare_parameter('save_debug_max', 45)
        self.out_dir = str(self.get_parameter('output_dir').value)
        self.val_every = max(2, int(self.get_parameter('val_every').value))
        self.save_debug_max = int(self.get_parameter('save_debug_max').value)

        for split in ('train', 'val'):
            os.makedirs(os.path.join(self.out_dir, 'images', split), exist_ok=True)
            os.makedirs(os.path.join(self.out_dir, 'labels', split), exist_ok=True)
        self.debug_dir = os.path.join(self.out_dir, 'debug_samples')
        os.makedirs(self.debug_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.latest_rgb = None
        self.latest_depth = None
        self.rgb_seq = 0
        self.depth_seq = 0
        self.fx = self.fy = self.cx = self.cy = None
        self.img_w = 1280
        self.img_h = 720

        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, 5)
        self.create_subscription(Image, '/camera/depth/image_raw', self._depth_cb, 5)
        self.create_subscription(CameraInfo, '/camera/camera_info', self._info_cb, 5)

        self.get_cli = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.set_cli = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.class_counts = {name: 0 for name in CLASS_NAMES}
        self.debug_saved_per_group = {}
        self.rng = random.Random(42)
        self.get_logger().info(f'DatasetCollector initialized. Output -> {self.out_dir}')

    def _rgb_cb(self, msg: Image):
        self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.rgb_seq += 1

    def _depth_cb(self, msg: Image):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if d.dtype == np.uint16:
                self.latest_depth = d.astype(np.float32) / 1000.0
            else:
                self.latest_depth = d.astype(np.float32)
            self.depth_seq += 1
        except Exception:
            pass

    def _info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.img_w = msg.width
        self.img_h = msg.height

    def _wait_ready(self):
        self.get_logger().info('Waiting for Gazebo services and RGB-D camera topics...')
        while rclpy.ok() and not self.get_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().info('Waiting for /gazebo/get_entity_state...')
        while rclpy.ok() and not self.set_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().info('Waiting for /gazebo/set_entity_state...')
        while rclpy.ok() and (
            self.latest_rgb is None or self.latest_depth is None or self.fx is None
        ):
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(
            f'Camera ready: {self.img_w}x{self.img_h}, fx={self.fx:.1f}, fy={self.fy:.1f}'
        )

    def _get_pose(self, entity_name: str):
        req = GetEntityState.Request()
        req.name = entity_name
        fut = self.get_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        res = fut.result()
        if res is None or not res.success:
            return None
        p = res.state.pose.position
        q = res.state.pose.orientation
        roll, pitch, yaw = rpy_from_quat(q.x, q.y, q.z, q.w)
        return (p.x, p.y, p.z, roll, pitch, yaw)

    def _wait_fresh_frames(self, min_delta: int = 2, timeout_sec: float = 6.0):
        target_rgb = self.rgb_seq + min_delta
        target_depth = self.depth_seq + min_delta
        t_end = time.time() + timeout_sec
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.rgb_seq >= target_rgb and self.depth_seq >= target_depth:
                return True
        return False

    def _set_entity_pose(self, name: str, x: float, y: float, z: float, yaw: float, wait_frames: int = 0):
        req = SetEntityState.Request()
        st = EntityState()
        st.name = name
        st.pose.position.x = float(x)
        st.pose.position.y = float(y)
        st.pose.position.z = float(z)
        qx, qy, qz, qw = quat_from_yaw(yaw)
        st.pose.orientation.x = qx
        st.pose.orientation.y = qy
        st.pose.orientation.z = qz
        st.pose.orientation.w = qw
        # Explicitly zero twist to prevent residual sliding
        st.twist.linear.x = 0.0
        st.twist.linear.y = 0.0
        st.twist.linear.z = 0.0
        st.twist.angular.x = 0.0
        st.twist.angular.y = 0.0
        st.twist.angular.z = 0.0
        req.state = st
        fut = self.set_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        if wait_frames > 0:
            self._wait_fresh_frames(min_delta=wait_frames)

    def _teleport_robot(self, x: float, y: float, yaw: float) -> bool:
        self._set_entity_pose('home_service_robot', x, y, 0.02, yaw, wait_frames=2)
        rpose = self._get_pose('home_service_robot')
        if rpose is None:
            return False
        rx, ry, rz, rroll, rpitch, _ = rpose
        # Reject if robot collided with obstacle/wall and got pushed or tilted
        if math.hypot(rx - x, ry - y) > 0.28 or abs(rroll) > 0.14 or abs(rpitch) > 0.14 or rz > 0.15:
            return False
        return True

    def _project_and_verify_bbox(self, robot_pose, ent_pose, dims, z_offset, is_person: bool):
        """
        Projects 3D entity AABB corners into camera pixel space using known camera extrinsic,
        verifies unoccluded visibility via RGB-D depth map, and tightens person silhouette boxes.
        """
        rx, ry, rz, _, _, ryaw = robot_pose
        # Camera mount in base_footprint: xyz=(0.12, 0.0, 0.96), pitch=+0.20 rad
        cam_wx = rx + 0.12 * math.cos(ryaw)
        cam_wy = ry + 0.12 * math.sin(ryaw)
        cam_wz = max(0.0, rz) + 0.96
        pitch = 0.20

        cy, sy = math.cos(-ryaw), math.sin(-ryaw)
        cp, sp = math.cos(-pitch), math.sin(-pitch)

        ex, ey, ez, _, _, _ = ent_pose
        dx, dy, dz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
        cz = ez + z_offset

        us, vs, xcs = [], [], []
        for sx in (-dx, dx):
            for sy_o in (-dy, dy):
                for sz in (-dz, dz):
                    wx, wy, wz = ex + sx, ey + sy_o, cz + sz
                    vx, vy, vz = wx - cam_wx, wy - cam_wy, wz - cam_wz
                    # Rotate by -yaw around Z
                    x1 = cy * vx - sy * vy
                    y1 = sy * vx + cy * vy
                    z1 = vz
                    # Rotate by -pitch around Y
                    xc = cp * x1 + sp * z1
                    yc = y1
                    zc = -sp * x1 + cp * z1
                    if xc <= 0.18:
                        return None
                    u = self.fx * (-yc / xc) + self.cx
                    v = self.fy * (-zc / xc) + self.cy
                    us.append(u)
                    vs.append(v)
                    xcs.append(xc)

        raw_x1, raw_x2 = min(us), max(us)
        raw_y1, raw_y2 = min(vs), max(vs)
        raw_area = max(1.0, (raw_x2 - raw_x1) * (raw_y2 - raw_y1))

        x1 = max(0.0, raw_x1)
        x2 = min(float(self.img_w - 1), raw_x2)
        y1 = max(0.0, raw_y1)
        y2 = min(float(self.img_h - 1), raw_y2)

        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            return None
        if (bw * bh) / raw_area < 0.35:
            return None
        if is_person and (bw < 26 or bh < 48):
            return None
        if (not is_person) and (bw < 12 or bh < 12):
            return None

        min_xc, max_xc = min(xcs), max(xcs)
        if max_xc > 4.8:
            return None

        # Depth-based occlusion verification + silhouette tightening
        if self.latest_depth is not None:
            ix1, iy1 = int(round(x1)), int(round(y1))
            ix2, iy2 = int(round(x2)), int(round(y2))
            if is_person:
                # Check upper-middle core (head & torso) for occlusion
                cx1 = ix1 + int(0.22 * (ix2 - ix1))
                cx2 = ix2 - int(0.22 * (ix2 - ix1))
                cy1 = iy1 + int(0.12 * (iy2 - iy1))
                cy2 = iy1 + int(0.72 * (iy2 - iy1))
                core = self.latest_depth[cy1:max(cy1 + 1, cy2), cx1:max(cx1 + 1, cx2)]
                valid = core[np.isfinite(core) & (core > 0.16) & (core < 9.5)]
                if valid.size < 20:
                    return None
                lo_d, hi_d = min_xc - 0.32, max_xc + 0.32
                in_range = (valid >= lo_d) & (valid <= hi_d)
                if float(np.mean(in_range)) < 0.18:
                    return None
                if float(np.percentile(valid, 30)) < (min_xc - 0.45):
                    # Wall or furniture is directly in front of the person
                    return None

                # Tighten left/right/top edges using foreground depth pixels in upper 88% (above floor)
                upper_y2 = iy1 + int(0.88 * (iy2 - iy1))
                patch = self.latest_depth[iy1:max(iy1 + 1, upper_y2), ix1:max(ix1 + 1, ix2)]
                fg = np.isfinite(patch) & (patch >= min_xc - 0.28) & (patch <= max_xc + 0.22)
                ys_fg, xs_fg = np.nonzero(fg)
                if xs_fg.size >= 80:
                    nx1 = float(ix1 + int(np.percentile(xs_fg, 1)))
                    nx2 = float(ix1 + int(np.percentile(xs_fg, 99)))
                    ny1 = float(iy1 + int(np.percentile(ys_fg, 1)))
                    # Guard against partial occlusion shrinking box abnormally
                    if (nx2 - nx1) >= 0.35 * bw and (y2 - ny1) >= 0.60 * bh:
                        x1 = max(0.0, nx1 - 3.0)
                        x2 = min(float(self.img_w - 1), nx2 + 3.0)
                        y1 = max(0.0, ny1 - 3.0)
            else:
                # Fruit occlusion check (inner 70% patch)
                cx1 = ix1 + int(0.15 * (ix2 - ix1))
                cx2 = ix2 - int(0.15 * (ix2 - ix1))
                cy1 = iy1 + int(0.15 * (iy2 - iy1))
                cy2 = iy2 - int(0.15 * (iy2 - iy1))
                core = self.latest_depth[cy1:max(cy1 + 1, cy2), cx1:max(cx1 + 1, cx2)]
                valid = core[np.isfinite(core) & (core > 0.16) & (core < 9.5)]
                if valid.size < 8:
                    return None
                in_range = (valid >= (min_xc - 0.16)) & (valid <= (max_xc + 0.18))
                if float(np.mean(in_range)) < 0.15:
                    return None

        bw = x2 - x1
        bh = y2 - y1
        if is_person and (bw < 24 or bh < 48):
            return None
        if (not is_person) and (bw < 12 or bh < 12):
            return None

        xc_n = ((x1 + x2) * 0.5) / self.img_w
        yc_n = ((y1 + y2) * 0.5) / self.img_h
        wn = bw / self.img_w
        hn = bh / self.img_h
        return (xc_n, yc_n, wn, hn, int(x1), int(y1), int(x2), int(y2))

    def _capture_sample(self, sample_idx: int, required_entities, debug_group: str):
        rpose = self._get_pose('home_service_robot')
        if rpose is None or self.latest_rgb is None or self.latest_depth is None:
            return False

        labels = []
        drawn_boxes = []
        found_required = False

        # Label ALL visible entities in the frame so there are no missing-label false negatives
        for ent_name, (cls_id, dims, z_off) in CLASS_SPECS.items():
            epose = self._get_pose(ent_name)
            if epose is None:
                continue
            dist = math.hypot(epose[0] - rpose[0], epose[1] - rpose[1])
            max_dist = 2.6 if ent_name.startswith('fruit_') else 4.6
            if dist > max_dist:
                continue
            is_person = ent_name.startswith('person_')
            res = self._project_and_verify_bbox(rpose, epose, dims, z_off, is_person)
            if res is not None:
                xc_n, yc_n, wn, hn, x1, y1, x2, y2 = res
                labels.append(f'{cls_id} {xc_n:.6f} {yc_n:.6f} {wn:.6f} {hn:.6f}')
                drawn_boxes.append((cls_id, x1, y1, x2, y2))
                if ent_name in required_entities:
                    found_required = True

        if not labels or not found_required:
            return False

        split = 'val' if (sample_idx % self.val_every == 0) else 'train'
        stem = f'sample_{sample_idx:05d}'
        img_bgr = self.latest_rgb.copy()
        cv2.imwrite(
            os.path.join(self.out_dir, 'images', split, f'{stem}.jpg'),
            img_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
        with open(os.path.join(self.out_dir, 'labels', split, f'{stem}.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(labels) + '\n')

        for cls_id, _, _, _, _ in drawn_boxes:
            self.class_counts[CLASS_NAMES[cls_id]] += 1

        # Save a balanced subset of visual debug samples to verify bbox alignment
        per_group_limit = max(3, self.save_debug_max // 6)
        cur_dbg = self.debug_saved_per_group.get(debug_group, 0)
        if cur_dbg < per_group_limit and (sample_idx % 11 == 0 or cur_dbg < 2):
            vis = img_bgr.copy()
            for cls_id, x1, y1, x2, y2 in drawn_boxes:
                color = (0, 220, 0) if cls_id < 5 else (0, 165, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    vis, CLASS_NAMES[cls_id], (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                )
            cv2.imwrite(
                os.path.join(self.debug_dir, f'{debug_group}_{stem}.jpg'),
                vis,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            self.debug_saved_per_group[debug_group] = cur_dbg + 1

        return True

    def _log_progress(self, saved: int, attempted: int, t_start: float, stage: str):
        elapsed = time.time() - t_start
        rate = saved / max(1.0, elapsed)
        self.get_logger().info(
            f'[{stage}] saved={saved} (attempted={attempted}) | '
            f'elapsed={elapsed:.0f}s ({rate:.2f} img/s) | counts={self.class_counts}'
        )

    def run_collection(self):
        self._wait_ready()
        t_start = time.time()
        saved = 0
        attempted = 0

        # Record original poses of all 5 humans so we can cleanly restore them afterwards
        orig_person_poses = {}
        for pname in PERSON_ENTITIES:
            p = self._get_pose(pname)
            if p is not None:
                orig_person_poses[pname] = p

        # ------------------------------------------------------------------
        # Stage 1: Multi-view, multi-distance fruit capture around dining table
        # ------------------------------------------------------------------
        self.get_logger().info('=== Stage 1: Collecting multi-view fruit samples ===')
        # 1a. West side of dining table (clear of both sofa x<=8.81 and table x>=10.25)
        for x in (9.15, 9.45, 9.70, 9.92):
            for y in np.linspace(3.35, 4.85, 9):
                for yaw_off in (-0.22, -0.10, 0.0, 0.10, 0.22):
                    yaw = math.atan2(4.10 - y, 10.40 - x) + yaw_off
                    attempted += 1
                    if self._teleport_robot(x, float(y), yaw):
                        if self._capture_sample(saved, FRUIT_ENTITIES, 'fruits'):
                            saved += 1
                            if saved % 30 == 0:
                                self._log_progress(saved, attempted, t_start, 'Stage1-Fruits')

        # 1b. Diagonal NW / SW approach views toward dining table
        for x in (9.35, 9.75, 10.10):
            for y in (2.55, 2.95, 5.20, 5.55):
                for yaw_off in (-0.14, 0.0, 0.14):
                    yaw = math.atan2(4.10 - y, 10.40 - x) + yaw_off
                    attempted += 1
                    if self._teleport_robot(x, y, yaw):
                        if self._capture_sample(saved, FRUIT_ENTITIES, 'fruits'):
                            saved += 1

        # 1c. Close-up grasping viewpoints directly facing each individual fruit
        for fy in (3.78, 3.94, 4.10, 4.26, 4.42):
            for yaw_off in (-0.10, 0.0, 0.10):
                yaw = math.atan2(fy - fy, 10.40 - 9.85) + yaw_off
                attempted += 1
                if self._teleport_robot(9.85, fy, yaw):
                    if self._capture_sample(saved, FRUIT_ENTITIES, 'fruits'):
                        saved += 1

        self._log_progress(saved, attempted, t_start, 'Stage1-Done')

        # ------------------------------------------------------------------
        # Stage 2: Full 360-deg multi-view capture of all 5 realistic humans
        # ------------------------------------------------------------------
        self.get_logger().info('=== Stage 2: Collecting 360-deg multi-view human samples ===')
        person_yaws = [math.radians(deg) for deg in range(0, 360, 45)]

        for pname in PERSON_ENTITIES:
            if pname not in orig_person_poses:
                self.get_logger().warn(f'Skipping {pname}: not found in Gazebo.')
                continue

            # 2a. Home-room setups (real room background, guaranteed clear line-of-sight)
            for (px, py), cam_spots in HOME_ROOM_SETUPS[pname]:
                for pyaw in person_yaws:
                    self._set_entity_pose(pname, px, py, 0.0, pyaw, wait_frames=0)
                    for idx_c, (rx, ry) in enumerate(cam_spots):
                        jitters = (-0.11, 0.11) if (idx_c % 2 == 0) else (0.0, self.rng.uniform(-0.14, 0.14))
                        for yj in jitters:
                            ryaw = math.atan2(py - ry, px - rx) + yj
                            attempted += 1
                            if self._teleport_robot(rx, ry, ryaw):
                                if self._capture_sample(saved, [pname], pname):
                                    saved += 1
                                    if saved % 40 == 0:
                                        self._log_progress(saved, attempted, t_start, f'Stage2-{pname}')

            # 2b. Cross-background hallway/living-dining setups (prevent room background overfitting)
            (cpx, cpy), cross_spots = CROSS_BG_SETUP
            for pyaw in person_yaws:
                self._set_entity_pose(pname, cpx, cpy, 0.0, pyaw, wait_frames=0)
                for rx, ry in cross_spots:
                    for yj in (-0.10, 0.10):
                        ryaw = math.atan2(cpy - ry, cpx - rx) + yj
                        attempted += 1
                        if self._teleport_robot(rx, ry, ryaw):
                            if self._capture_sample(saved, [pname], pname):
                                saved += 1
                                if saved % 40 == 0:
                                    self._log_progress(saved, attempted, t_start, f'Stage2-{pname}-CrossBG')

            # Restore person back to original room pose before moving to next person
            ox, oy, oz, _, _, oyaw = orig_person_poses[pname]
            self._set_entity_pose(pname, ox, oy, 0.0, oyaw, wait_frames=0)
            self._log_progress(saved, attempted, t_start, f'Finished-{pname}')

        # Write dataset.yaml for Ultralytics YOLOv8
        names_yaml = '\n'.join(f'  {i}: {n}' for i, n in enumerate(CLASS_NAMES))
        yaml_txt = f"""path: .
train: images/train
val: images/val
nc: {len(CLASS_NAMES)}
names:
{names_yaml}
"""
        with open(os.path.join(self.out_dir, 'dataset.yaml'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(yaml_txt)

        # Save summary metadata
        train_n = len(os.listdir(os.path.join(self.out_dir, 'images', 'train')))
        val_n = len(os.listdir(os.path.join(self.out_dir, 'images', 'val')))
        summary = {
            'total_images': saved,
            'train_images': train_n,
            'val_images': val_n,
            'attempted_views': attempted,
            'elapsed_sec': round(time.time() - t_start, 1),
            'class_instance_counts': self.class_counts,
            'output_dir': self.out_dir,
        }
        with open(os.path.join(self.out_dir, 'collection_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        # Return robot to Kitchen start pose
        self._teleport_robot(12.90, 4.05, math.pi)
        self.get_logger().info(
            f'DONE! Collected {saved} labeled multi-view images (train={train_n}, val={val_n}) '
            f'in {summary["elapsed_sec"]}s -> {self.out_dir}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = DatasetCollector()
    try:
        node.run_collection()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
