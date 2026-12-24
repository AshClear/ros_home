#!/usr/bin/env python3
"""
Lightweight thread-safe 2D static occupancy grid with Euclidean free-space distance field.
Shared by human_follower_node and task_orchestrator (zero ROS runtime dependency).
"""

from collections import deque
import math
import threading
from typing import Optional, Sequence, Tuple
import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


def _norm_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class StaticMapGrid:
    """Thread-safe 2D static occupancy grid with Euclidean free-space distance field (meters)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.ready = False
        self.width = 0
        self.height = 0
        self.resolution = 0.05
        self.origin_x = 0.0
        self.origin_y = 0.0
        self._dist_m: Optional[np.ndarray] = None

    def update_raw(
        self,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        data: Sequence[int],
    ) -> None:
        w = int(width)
        h = int(height)
        res = float(resolution)
        if w <= 0 or h <= 0 or res <= 0.0 or len(data) < w * h:
            return
        raw = np.asarray(data, dtype=np.int16).reshape((h, w))
        # Free cells are in [0, 50); occupied (>=50) and unknown (<0) are treated as obstacles.
        free = (raw >= 0) & (raw < 50)
        if cv2 is not None:
            dist_m = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * res
        else:
            dist_cells = np.full((h, w), -1, dtype=np.int32)
            q = deque()
            obs_ys, obs_xs = np.where(~free)
            dist_cells[obs_ys, obs_xs] = 0
            for y, x in zip(obs_ys.tolist(), obs_xs.tolist()):
                q.append((y, x))
            while q:
                cy, cx = q.popleft()
                nd = dist_cells[cy, cx] + 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and dist_cells[ny, nx] < 0:
                        dist_cells[ny, nx] = nd
                        q.append((ny, nx))
            dist_m = np.maximum(dist_cells, 0).astype(np.float32) * res

        with self._lock:
            self.width = w
            self.height = h
            self.resolution = res
            self.origin_x = float(origin_x)
            self.origin_y = float(origin_y)
            self._dist_m = dist_m
            self.ready = True

    def update(self, msg) -> None:
        """Update from a nav_msgs/msg/OccupancyGrid message."""
        self.update_raw(
            width=msg.info.width,
            height=msg.info.height,
            resolution=msg.info.resolution,
            origin_x=msg.info.origin.position.x,
            origin_y=msg.info.origin.position.y,
            data=msg.data,
        )

    def clearance_at(self, x: float, y: float) -> float:
        """Returns Euclidean distance to nearest obstacle in meters (0.0 if unready or out of bounds)."""
        with self._lock:
            if not self.ready or self._dist_m is None:
                return 0.0
            gx = int(math.floor((x - self.origin_x) / self.resolution))
            gy = int(math.floor((y - self.origin_y) / self.resolution))
            if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                return 0.0
            return float(self._dist_m[gy, gx])

    def segment_min_clearance(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        step_m: float = 0.05,
        start_offset_m: float = 0.0,
        end_margin_m: float = 0.0,
    ) -> float:
        """Minimum obstacle clearance along line segment (x1,y1)->(x2,y2), fail-closed (0.0) if unready/OOB."""
        with self._lock:
            if not self.ready or self._dist_m is None:
                return 0.0
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy)
            if length <= 1e-6:
                gx = int(math.floor((x1 - self.origin_x) / self.resolution))
                gy = int(math.floor((y1 - self.origin_y) / self.resolution))
                if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                    return 0.0
                return float(self._dist_m[gy, gx])

            effective_len = max(0.0, length - max(0.0, end_margin_m))
            t_min = min(1.0, max(0.0, start_offset_m / length))
            t_max = min(1.0, max(t_min, effective_len / length))
            steps = max(1, int(math.ceil((t_max - t_min) * length / max(0.02, step_m))))
            min_clr = 99.0
            for i in range(steps + 1):
                t = t_min + (t_max - t_min) * (i / steps)
                sx = x1 + t * dx
                sy = y1 + t * dy
                gx = int(math.floor((sx - self.origin_x) / self.resolution))
                gy = int(math.floor((sy - self.origin_y) / self.resolution))
                if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                    return 0.0
                c = float(self._dist_m[gy, gx])
                if c < min_clr:
                    min_clr = c
            return 0.0 if min_clr > 90.0 else min_clr

    def segment_is_clear(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        min_clearance_m: float = 0.26,
        step_m: float = 0.05,
        start_offset_m: float = 0.0,
        end_margin_m: float = 0.0,
    ) -> bool:
        return self.segment_min_clearance(
            x1, y1, x2, y2,
            step_m=step_m,
            start_offset_m=start_offset_m,
            end_margin_m=end_margin_m,
        ) >= min_clearance_m

    def lookahead_is_clear(
        self,
        rx: float,
        ry: float,
        heading: float,
        lookahead_m: float = 0.35,
        min_clearance_m: float = 0.25,
        step_m: float = 0.05,
    ) -> bool:
        ex = rx + lookahead_m * math.cos(heading)
        ey = ry + lookahead_m * math.sin(heading)
        return self.segment_is_clear(
            rx, ry, ex, ey,
            min_clearance_m=min_clearance_m,
            step_m=step_m,
            start_offset_m=step_m,
        )

    def find_approach_point(
        self,
        px: float,
        py: float,
        rx: float,
        ry: float,
        standoff_m: float = 0.75,
        min_clearance_m: float = 0.34,
        ray_clearance_m: float = 0.26,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Compute a collision-free Nav2 goal (gx, gy, yaw) at ~standoff_m from person (px, py),
        preferring the side facing the robot (rx, ry), with a verified clear short-range corridor
        toward the person so the follower can finish cleanly without hitting static obstacles.
        """
        if not self.ready:
            return None
        base_ang = math.atan2(ry - py, rx - px)
        angle_offsets_deg = (0, 20, -20, 40, -40, 60, -60, 85, -85, 110, -110, 140, -140, 180)
        radii = (standoff_m, standoff_m + 0.15, max(0.60, standoff_m - 0.12), standoff_m + 0.30)

        for r in radii:
            best = None
            best_score = -1e9
            for deg in angle_offsets_deg:
                ang = _norm_angle(base_ang + math.radians(deg))
                gx = px + r * math.cos(ang)
                gy = py + r * math.sin(ang)
                clr = self.clearance_at(gx, gy)
                if clr < min_clearance_m:
                    continue
                # Ensure final short-range corridor from approach point to person is obstacle-free
                if not self.segment_is_clear(
                    gx, gy, px, py,
                    min_clearance_m=ray_clearance_m,
                    step_m=0.05,
                    end_margin_m=0.40,
                ):
                    continue
                yaw = math.atan2(py - gy, px - gx)
                # Prefer smaller angular detour from robot direction and generous static clearance
                score = min(0.8, clr) - 0.004 * abs(deg) - 0.08 * math.hypot(gx - rx, gy - ry)
                if score > best_score:
                    best_score = score
                    best = (gx, gy, yaw)
            if best is not None:
                return best
        return None
