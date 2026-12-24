#!/usr/bin/env python3
"""Controls 5 dynamic humanoid agents (person_A..E) along preset trajectories in Gazebo Classic."""

import math
import yaml
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class HumanTrajectoryController(Node):
    def __init__(self):
        super().__init__('human_trajectory_controller')
        self.declare_parameter('enabled', True)
        self.declare_parameter('config_file', '')
        self.declare_parameter('control_rate', 15.0)

        self.enabled = self.get_parameter('enabled').value
        config_file = self.get_parameter('config_file').value
        rate = float(self.get_parameter('control_rate').value)

        with open(config_file, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        self.humans = {}
        self.pubs = {}
        self.poses = {}
        self.pause_until = {}

        for name, spec in cfg.get('humans', {}).items():
            self.humans[name] = {
                'waypoints': spec['waypoints'],
                'speed': float(spec.get('speed', 0.25)),
                'pause_sec': float(spec.get('pause_sec', 2.0)),
                'idx': 0,
            }
            self.pubs[name] = self.create_publisher(Twist, f'/{name}/cmd_vel', 10)
            self.create_subscription(
                Odometry,
                f'/{name}/odom',
                lambda msg, n=name: self._odom_cb(n, msg),
                10,
            )
            self.pause_until[name] = 0.0

        self.timer = self.create_timer(1.0 / rate, self._control_loop)
        self.get_logger().info(
            f'HumanTrajectoryController started for {list(self.humans.keys())} (enabled={self.enabled})'
        )

    def _odom_cb(self, name, msg):
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.poses[name] = (p.x, p.y, yaw)

    def _control_loop(self):
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        for name, spec in self.humans.items():
            cmd = Twist()
            if not self.enabled or name not in self.poses:
                self.pubs[name].publish(cmd)
                continue

            if now_sec < self.pause_until[name]:
                self.pubs[name].publish(cmd)
                continue

            x, y, yaw = self.poses[name]
            tx, ty = spec['waypoints'][spec['idx']]
            dx = tx - x
            dy = ty - y
            dist = math.hypot(dx, dy)

            if dist < 0.12:
                spec['idx'] = (spec['idx'] + 1) % len(spec['waypoints'])
                self.pause_until[name] = now_sec + spec['pause_sec']
                self.pubs[name].publish(cmd)
                continue

            desired_yaw = math.atan2(dy, dx)
            yaw_err = normalize_angle(desired_yaw - yaw)

            if abs(yaw_err) > 0.35:
                cmd.angular.z = max(-1.0, min(1.0, 1.8 * yaw_err))
            else:
                speed = min(spec['speed'], 0.8 * dist + 0.08)
                cmd.linear.x = speed * math.cos(yaw_err)
                cmd.linear.y = 0.0
                cmd.angular.z = max(-0.8, min(0.8, 1.5 * yaw_err))

            self.pubs[name].publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = HumanTrajectoryController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop = Twist()
        for pub in node.pubs.values():
            pub.publish(stop)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
