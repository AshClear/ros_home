#!/usr/bin/env python3
"""Drives the robot through a complete tour of all 5 apartment zones to build a >=95% coverage SLAM map."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def yaw_from_q(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def norm_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class AutoExploreSlam(Node):
    """Simple open-space waypoint follower using odom to sweep all rooms during SLAM mapping."""

    def __init__(self):
        super().__init__('auto_explore_slam')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)

        # World-frame offset: robot spawns at kitchen (12.90, 4.05, yaw=pi)
        # Convert world waypoints into initial-pose odom coordinates automatically on first odom!
        self.world_tour = [
            (12.90, 3.25),  # kitchen center (clear of person_D at 13.35, 2.15)
            (11.65, 2.70),  # exit kitchen doorway (south of east dining chairs)
            (9.55, 2.60),   # dining south-west
            (9.50, 5.18),   # dining north-west
            (11.80, 5.40),  # dining north-east (clear of person_B & table)
            (13.25, 5.50),  # entrance foyer interior
            (11.80, 5.40),  # exit foyer
            (9.50, 5.18),   # dining north-west
            (9.55, 2.55),   # dining south
            (10.20, 1.25),  # balcony east (clear of washer)
            (6.60, 1.25),   # balcony west (clear of person_E at 5.80, 1.15 & pot)
            (6.35, 2.35),   # enter living room
            (7.55, 2.40),   # south-east of coffee table (clears sofa shadow)
            (6.35, 2.40),   # back to living room passage
            (5.55, 3.60),   # living room center (clear of person_A, TV & coffee table)
            (5.55, 5.55),   # living north corridor
            (6.20, 6.10),   # top hallway doorway
            (6.20, 7.60),   # bath/storage hallway
            (5.05, 7.60),   # bathroom entrance
            (5.05, 8.55),   # bathroom interior (clear of tub)
            (6.20, 7.60),   # exit bathroom
            (7.35, 7.60),   # study south
            (7.35, 9.65),   # study north corner (clear of desk)
            (7.35, 7.60),   # exit study
            (6.20, 7.60),   # top hallway
            (6.20, 5.95),   # back to corridor
            (4.70, 6.10),   # north bedroom doorway approach
            (3.25, 6.20),   # north bedroom entrance
            (2.70, 8.20),   # north bedroom interior
            (2.65, 9.85),   # north bedroom north-east (clear of plant at 3.45, 9.85)
            (1.30, 9.85),   # north bedroom north-west (clears behind bed)
            (2.65, 9.85),   # back east
            (3.25, 6.20),   # exit north bedroom
            (4.75, 5.00),   # central hall
            (4.75, 4.45),   # south bedroom doorway approach
            (3.15, 4.45),   # south bedroom entrance
            (3.55, 2.35),   # south bedroom east (clear of person_C at 2.95, 1.35)
            (3.55, 0.75),   # south bedroom south-east corner
            (2.65, 0.65),   # south bedroom south (clears shadow behind person_C & ottoman)
            (3.55, 0.75),   # back east
            (3.55, 2.35),   # back north
            (3.15, 4.45),   # exit south bedroom
            (5.20, 5.20),   # living north
            (9.50, 5.10),   # dining north-west
            (9.55, 2.60),   # dining south-west
            (11.65, 2.70),  # kitchen doorway
            (13.75, 3.25),  # kitchen east (clears shadow behind person_D)
            (12.90, 4.05),  # back to kitchen start
        ]
        self.spawn_x = 12.90
        self.spawn_y = 4.05
        self.spawn_yaw = math.pi
        self.odom_is_world = None
        self.pose = None
        self.idx = 0
        self.done = False
        self.timer = self.create_timer(0.08, self._step)
        self.get_logger().info('AutoExploreSlam started: sweeping all 5 rooms for complete SLAM map.')

    def _odom_cb(self, msg):
        ox = msg.pose.pose.position.x
        oy = msg.pose.pose.position.y
        oyaw = yaw_from_q(msg.pose.pose.orientation)
        if self.odom_is_world is None:
            # Gazebo diff_drive publishes /odom in world frame by default; detect automatically
            self.odom_is_world = math.hypot(ox - self.spawn_x, oy - self.spawn_y) < 1.5
            self.get_logger().info(
                f'Odom frame mode detected: {"world" if self.odom_is_world else "spawn-relative"} '
                f'(initial odom={ox:.2f}, {oy:.2f}, yaw={oyaw:.2f})'
            )
        if self.odom_is_world:
            self.pose = (ox, oy, oyaw)
        else:
            wx = self.spawn_x + ox * math.cos(self.spawn_yaw) - oy * math.sin(self.spawn_yaw)
            wy = self.spawn_y + ox * math.sin(self.spawn_yaw) + oy * math.cos(self.spawn_yaw)
            wyaw = norm_angle(self.spawn_yaw + oyaw)
            self.pose = (wx, wy, wyaw)

    def _step(self):
        if self.pose is None:
            return
        cmd = Twist()
        if self.idx >= len(self.world_tour):
            self.pub.publish(cmd)
            self.get_logger().info('SLAM exploration tour complete! Save map using map_saver_cli.')
            self.done = True
            self.timer.cancel()
            return

        x, y, yaw = self.pose
        tx, ty = self.world_tour[self.idx]
        dist = math.hypot(tx - x, ty - y)
        if dist < 0.25:
            self.get_logger().info(f'Reached SLAM waypoint {self.idx + 1}/{len(self.world_tour)} ({tx:.2f}, {ty:.2f})')
            self.idx += 1
            return

        desired = math.atan2(ty - y, tx - x)
        err = norm_angle(desired - yaw)
        if abs(err) > 0.32:
            cmd.angular.z = max(-0.65, min(0.65, 1.3 * err))
        else:
            cmd.linear.x = min(0.35, 0.65 * dist + 0.10)
            cmd.angular.z = max(-0.55, min(0.55, 1.1 * err))
        self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = AutoExploreSlam()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
