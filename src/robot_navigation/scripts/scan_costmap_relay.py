#!/usr/bin/env python3
"""
Relay stamped Gazebo scans after both costmap transforms are available.

Time zero works for a direct latest-TF lookup, but a message filter checking
stamp + tolerance can interpret it as a time near the start of the simulation.
Keep the acquisition stamp and wait outside the costmap executor. AMCL still
receives the original /scan directly.
"""

import copy
from collections import deque
import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ScanCostmapRelay(Node):
    def __init__(self):
        super().__init__('scan_costmap_relay')
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=5,
        )
        self.pub = self.create_publisher(LaserScan, '/scan_costmap', pub_qos)
        self.tf_buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pending = deque(maxlen=6)
        self.margin = Duration(seconds=0.08)
        self.sub = self.create_subscription(LaserScan, '/scan', self._cb, qos_profile_sensor_data)
        self.timer = self.create_timer(0.02, self._flush)
        self.get_logger().info('ScanCostmapRelay active: stamped scans gated by odom and map TF.')

    def _cb(self, msg: LaserScan):
        stamp = Time.from_msg(msg.header.stamp)
        if not stamp.nanoseconds or not msg.header.frame_id:
            return
        if self.pending and stamp < self.pending[-1][0]:
            self.pending.clear()
        self.pending.append((stamp, msg))

    def _flush(self):
        now = self.get_clock().now()
        while self.pending:
            stamp, msg = self.pending[0]
            if (now - stamp).nanoseconds > 350_000_000:
                self.pending.popleft()
                continue
            # Zero-timeout queries only. Leave the scan queued while TF catches up.
            if not all(self.tf_buffer.can_transform(frame, msg.header.frame_id, when)
                       for frame in ('odom', 'map') for when in (stamp, stamp + self.margin)):
                return
            self.pending.popleft()
            out = copy.copy(msg)
            # Gazebo samples the full ray fan in one physics step.
            out.time_increment = 0.0
            out.scan_time = 0.0
            self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ScanCostmapRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
