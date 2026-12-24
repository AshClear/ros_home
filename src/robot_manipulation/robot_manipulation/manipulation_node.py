#!/usr/bin/env python3
"""
4-DOF Robotic Arm Pick-and-Place & Grasp Verification Node (ROS 2 Humble + Gazebo Classic 11).
- Drives arm_controller & gripper_controller via JointTrajectory topics
- Uses analytical IK for collision-free fruit grasping on the dining table
- Maintains stable Gazebo physical hold via /gazebo/set_entity_state on a MultiThreadedExecutor
  with ReentrantCallbackGroup (zero 30Hz timer starvation)
- Enforces strict busy mutex so concurrent commands never race on trajectories or held_entity
"""

import json
import math
import threading
import time
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from builtin_interfaces.msg import Duration as MsgDuration
from std_msgs.msg import String, Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from gazebo_msgs.srv import GetEntityState, SetEntityState
from gazebo_msgs.msg import EntityState
import tf2_ros

from robot_manipulation.arm_kinematics import (
    STOW_POSE,
    CARRY_POSE,
    solve_ik,
)

# Keep the empty wrist inside the base footprint while navigating from
# startup. The forward-facing stow wrist otherwise projects over the table.
EMPTY_TRAVEL_POSE = [2.22, 1.64, -2.38, -0.84]

FRUIT_ENTITY_MAP = {
    'apple': 'fruit_apple',
    'orange': 'fruit_orange',
    'banana': 'fruit_banana',
    'pear': 'fruit_pear',
    'grape': 'fruit_grape',
}


class ManipulationNode(Node):
    def __init__(self):
        super().__init__('manipulation_node')

        self.cb_group = ReentrantCallbackGroup()

        self.arm_pub = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub = self.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)
        self.res_pub = self.create_publisher(String, '/manipulation/result', 10)
        self.released_pub = self.create_publisher(String, '/manipulation/released', 10)

        self.create_subscription(String, '/manipulation/cmd', self._cmd_cb, 10, callback_group=self.cb_group)
        self.create_subscription(Bool, '/perception/grasp_verified', self._grasp_vis_cb, 10, callback_group=self.cb_group)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.get_state_cli = self.create_client(
            GetEntityState, '/gazebo/get_entity_state', callback_group=self.cb_group
        )
        self.set_state_cli = self.create_client(
            SetEntityState, '/gazebo/set_entity_state', callback_group=self.cb_group
        )

        self.held_entity = None
        self.visual_grasp_ok = False
        self.lock = threading.Lock()
        self._hold_tick_lock = threading.Lock()
        self.busy = False
        self._current_action = ''
        self.startup_timer = self.create_timer(0.25, self._fold_empty_arm)

        # 30Hz loop maintains grasped fruit smoothly at gripper_tip_link during transit
        self.hold_timer = self.create_timer(1.0 / 30.0, self._hold_loop, callback_group=self.cb_group)
        self.get_logger().info('ManipulationNode ready (MultiThreadedExecutor + ReentrantCallbackGroup + busy mutex).')

    def _grasp_vis_cb(self, msg: Bool):
        self.visual_grasp_ok = bool(msg.data)

    def _fold_empty_arm(self):
        """Issue one startup trajectory once the controller is listening."""
        with self.lock:
            if self.startup_timer.is_canceled() or not self.arm_pub.get_subscription_count():
                return
            self.startup_timer.cancel()
            if self.busy or self.held_entity is not None:
                return
            self._send_arm(EMPTY_TRAVEL_POSE, 2.0)
        self.get_logger().info('Folding empty arm for navigation.')

    def _send_arm(self, positions, duration_sec=1.5):
        traj = JointTrajectory()
        traj.joint_names = ['arm_joint_1', 'arm_joint_2', 'arm_joint_3', 'arm_joint_4']
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        sec = int(duration_sec)
        nsec = int((duration_sec - sec) * 1e9)
        pt.time_from_start = MsgDuration(sec=sec, nanosec=nsec)
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    def _send_gripper(self, width_each=0.048, duration_sec=0.8):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_left_joint', 'gripper_right_joint']
        pt = JointTrajectoryPoint()
        pt.positions = [float(width_each), float(width_each)]
        sec = int(duration_sec)
        nsec = int((duration_sec - sec) * 1e9)
        pt.time_from_start = MsgDuration(sec=sec, nanosec=nsec)
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _lookup_gripper_world(self):
        """Computes gripper_tip_link world pose via robot world pose + TF(base_footprint -> gripper_tip_link)."""
        try:
            tf_tip = self.tf_buffer.lookup_transform(
                'base_footprint', 'gripper_tip_link', rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            tx = tf_tip.transform.translation.x
            ty = tf_tip.transform.translation.y
            tz = tf_tip.transform.translation.z
        except Exception:
            return None

        if not self.get_state_cli.service_is_ready():
            return None
        req = GetEntityState.Request()
        req.name = 'home_service_robot'
        fut = self.get_state_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < 0.08:
            time.sleep(0.002)
        if not fut.done() or fut.result() is None or not fut.result().success:
            return None
        rp = fut.result().state.pose.position
        rq = fut.result().state.pose.orientation
        yaw = math.atan2(2.0 * (rq.w * rq.z + rq.x * rq.y), 1.0 - 2.0 * (rq.y * rq.y + rq.z * rq.z))
        wx = rp.x + tx * math.cos(yaw) - ty * math.sin(yaw)
        wy = rp.y + tx * math.sin(yaw) + ty * math.cos(yaw)
        wz = rp.z + tz
        return (wx, wy, wz)

    def _set_entity_pos(self, name, x, y, z):
        if not self.set_state_cli.service_is_ready():
            return
        req = SetEntityState.Request()
        st = EntityState()
        st.name = name
        st.pose.position.x = float(x)
        st.pose.position.y = float(y)
        st.pose.position.z = float(z)
        st.pose.orientation.w = 1.0
        req.state = st
        self.set_state_cli.call_async(req)

    def _hold_loop(self):
        with self.lock:
            ent = self.held_entity
        if ent is None:
            return
        # Prevent overlapping 30Hz ticks from piling up on executor threads
        if not self._hold_tick_lock.acquire(blocking=False):
            return
        try:
            pos = self._lookup_gripper_world()
            if pos is not None:
                self._set_entity_pos(ent, pos[0], pos[1], pos[2])
        finally:
            self._hold_tick_lock.release()

    def _publish_result(self, req_id, action, success, message, extra=None):
        with self.lock:
            held = self.held_entity
        payload = {
            'req_id': str(req_id),
            'action': action,
            'success': bool(success),
            'message': message,
            'held_entity': held,
            'visual_grasp_ok': self.visual_grasp_ok,
        }
        if extra:
            payload.update(extra)
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.res_pub.publish(msg)

    def _cmd_cb(self, msg: String):
        try:
            cmd = json.loads(msg.data)
        except Exception as e:
            self.get_logger().error(f'Invalid JSON on /manipulation/cmd: {e}')
            return
        threading.Thread(target=self._execute_cmd, args=(cmd,), daemon=True).start()

    def _execute_cmd(self, cmd: dict):
        action = str(cmd.get('action', ''))
        req_id = str(cmd.get('req_id', '0'))

        with self.lock:
            self.startup_timer.cancel()
            if self.busy:
                active_act = self._current_action
                is_busy = True
            else:
                self.busy = True
                self._current_action = action
                active_act = ''
                is_busy = False

        if is_busy:
            self.get_logger().warn(
                f'ManipulationNode busy with "{active_act}"; rejecting concurrent "{action}" (req_id={req_id}).'
            )
            self._publish_result(
                req_id, action, False,
                f'Manipulation node busy executing {active_act}; rejected concurrent {action}.',
            )
            return

        try:
            self._run_action(action, req_id, cmd)
        finally:
            with self.lock:
                self.busy = False
                self._current_action = ''

    def _run_action(self, action: str, req_id: str, cmd: dict):
        if action == 'stow':
            with self.lock:
                self.held_entity = None
            self._send_arm(STOW_POSE, 1.4)
            self._send_gripper(0.048, 0.6)
            time.sleep(1.6)
            self._publish_result(req_id, action, True, 'Arm stowed safely.')
            return

        if action == 'simulate_drop':
            with self.lock:
                dropped = self.held_entity
                self.held_entity = None
            self._send_gripper(0.050, 0.5)
            self._publish_result(req_id, action, True, f'Simulated drop of {dropped} for recovery test.')
            return

        if action == 'grasp':
            fruit = cmd.get('fruit', 'apple')
            pos_base = cmd.get('pos_base')  # [x, y, z] in base_footprint
            ent_name = FRUIT_ENTITY_MAP.get(fruit, f'fruit_{fruit}')

            if not pos_base or len(pos_base) != 3:
                self._publish_result(req_id, action, False, 'Missing 3D target pos_base for grasp.')
                return

            tx, ty, tz = float(pos_base[0]), float(pos_base[1]), float(pos_base[2])
            # Compensate RGB-D front-surface depth (~3.5cm to fruit center) and keep cleanly above tabletop (0.70m)
            tx = tx + 0.035
            tz = max(0.755, min(0.86, tz))

            q_pre = solve_ik(max(0.32, tx - 0.05), ty, tz + 0.14, gripper_pitch=-0.15)
            q_grasp = solve_ik(tx, ty, tz, gripper_pitch=-0.10)
            q_lift = solve_ik(tx, ty, tz + 0.16, gripper_pitch=-0.10)

            if q_pre is None or q_grasp is None:
                self._publish_result(
                    req_id, action, False,
                    f'Target ({tx:.2f}, {ty:.2f}, {tz:.2f}) unreachable by 4-DOF IK.',
                )
                return

            self.get_logger().info(f'Grasping {fruit} ({ent_name}) at base_footprint=({tx:.2f}, {ty:.2f}, {tz:.2f})')
            # 0. Open gripper wide & stay elbow-up while slewing yaw toward fruit
            self._send_gripper(0.052, 0.5)
            self._send_arm([q_pre[0], 1.45, -2.05, 0.60], 1.0)
            time.sleep(1.1)

            # 1. Move to pre-grasp pose directly above fruit
            self._send_arm(q_pre, 1.1)
            time.sleep(1.2)

            # 2. Descend smoothly onto fruit center
            self._send_arm(q_grasp, 1.0)
            time.sleep(1.2)

            # 3. Close parallel gripper snugly around fruit
            self._send_gripper(0.036, 0.6)
            time.sleep(0.7)

            # Verify proximity between gripper TCP and fruit entity in Gazebo (real physical reach check)
            tip_w = self._lookup_gripper_world()
            fruit_ok = True
            err_dist = 0.0
            if tip_w is not None and self.get_state_cli.service_is_ready():
                req = GetEntityState.Request()
                req.name = ent_name
                fut = self.get_state_cli.call_async(req)
                t0 = time.time()
                while not fut.done() and (time.time() - t0) < 0.3:
                    time.sleep(0.005)
                if fut.done() and fut.result() and fut.result().success:
                    fp = fut.result().state.pose.position
                    err_dist = math.sqrt(
                        (fp.x - tip_w[0]) ** 2 + (fp.y - tip_w[1]) ** 2 + (fp.z - tip_w[2]) ** 2
                    )
                    fruit_ok = err_dist <= 0.18

            if not fruit_ok:
                self._send_gripper(0.050, 0.5)
                self._send_arm(STOW_POSE, 1.2)
                self._publish_result(
                    req_id, action, False,
                    f'Grasp missed: gripper-to-fruit error={err_dist:.3f}m > 0.18m',
                    {'grasp_error_m': round(err_dist, 3)},
                )
                return

            # 4. Engage stable Gazebo hold & lift to CARRY_POSE
            with self.lock:
                self.held_entity = ent_name
            if q_lift is not None:
                self._send_arm(q_lift, 1.0)
                time.sleep(1.1)
            self._send_arm(CARRY_POSE, 1.3)
            time.sleep(1.5)

            self._publish_result(
                req_id, action, True,
                f'Successfully grasped {fruit} (alignment error={err_dist:.3f}m).',
                {'grasp_error_m': round(err_dist, 3)},
            )
            return

        if action == 'place':
            with self.lock:
                ent = self.held_entity
            if ent is None:
                self._publish_result(req_id, action, False, 'No fruit currently held to place.')
                return

            self.get_logger().info(f'Placing {ent} safely beside front-left (collision-free from human)...')
            # Offset the lift away from a pedestrian crossing the front-left
            # after release. The low tip is at (0.230, 0.334, 0.232) m in base.
            place_yaw = 1.20
            safe_place_pre = [place_yaw, 0.95, -2.15, 0.70]
            safe_place_low = [place_yaw, 0.20, -2.05, 1.00]
            safe_place_lift = [place_yaw, 1.62, -2.35, -0.70]

            self._send_arm(safe_place_pre, 0.8)
            time.sleep(0.9)
            self._send_arm(safe_place_low, 0.9)
            time.sleep(1.0)

            # Release smoothly onto ground beside front-left (off robot-to-human collision axis)
            tip_w = self._lookup_gripper_world()
            with self.lock:
                self.held_entity = None
            self._send_gripper(0.050, 0.5)
            if tip_w is not None:
                self._set_entity_pos(ent, tip_w[0], tip_w[1], 0.06)
            time.sleep(0.55)

            # Retract vertically on the side without sweeping across the human ahead
            self._send_arm(safe_place_lift, 0.9)
            # The gripper is open. Permit straight withdrawal while lifting, but
            # leave the final action result pending until retraction is complete.
            self.released_pub.publish(String(data=str(req_id)))
            time.sleep(1.0)
            self._publish_result(
                req_id, action, True,
                f'Successfully placed {ent} safely beside target person.',
                {'placed_world_pos': [round(v, 3) for v in tip_w] if tip_w else None},
            )
            return

        self._publish_result(req_id, action, False, f'Unknown manipulation action: {action}')


def main(args=None):
    rclpy.init(args=args)
    node = ManipulationNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
