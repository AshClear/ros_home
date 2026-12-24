"""Exact analytical Forward & Inverse Kinematics for the 4-DOF arm in home_service_robot.urdf.xacro."""

import math
from typing import List, Optional, Tuple

# Matches URDF geometry exactly (in base_footprint frame)
SHOULDER_X = 0.10
SHOULDER_Y = 0.00
SHOULDER_Z = 0.600
L1 = 0.36
L2 = 0.34
L3 = 0.15

JOINT_LIMITS = [
    (-2.60, 2.60),  # arm_joint_1 (base yaw)
    (-1.40, 1.65),  # arm_joint_2 (shoulder pitch)
    (-2.40, 2.40),  # arm_joint_3 (elbow pitch)
    (-2.10, 2.10),  # arm_joint_4 (wrist pitch)
]

# Verified collision-free ELBOW-UP (q3 < 0) joint presets — zero elbow-flip across entire lifecycle!
STOW_POSE = [0.0, 1.62, -2.35, -0.70]    # Compact elbow-up behind camera (x=0.34m, z=0.58m, zero FOV/LiDAR block)
CARRY_POSE = [0.68, 1.62, -2.32, 1.60]    # Side-tucked high elbow-up carry pose (x=0.361, y=0.211, z=0.858m; clears 0.70m tabletop & center camera FOV)
PLACE_PRE_POSE = [0.0, 0.35, -1.35, 0.40]
PLACE_POSE = [0.0, -0.25, -0.95, 0.45]   # Elbow-up low placement near target human (z~0.14m)


def forward_kinematics(q: List[float]) -> Tuple[float, float, float]:
    """Returns gripper_tip_link (x, y, z) in base_footprint frame."""
    q1, q2, q3, q4 = q
    r = L1 * math.cos(q2) + L2 * math.cos(q2 + q3) + L3 * math.cos(q2 + q3 + q4)
    z = SHOULDER_Z + L1 * math.sin(q2) + L2 * math.sin(q2 + q3) + L3 * math.sin(q2 + q3 + q4)
    x = SHOULDER_X + r * math.cos(q1)
    y = SHOULDER_Y + r * math.sin(q1)
    return (x, y, z)


def _in_limits(q: List[float]) -> bool:
    return all(lo <= val <= hi for val, (lo, hi) in zip(q, JOINT_LIMITS))


def solve_ik(
    tx: float,
    ty: float,
    tz: float,
    gripper_pitch: float = 0.0,
) -> Optional[List[float]]:
    """
    Analytical 4-DOF IK for target gripper_tip_link (tx, ty, tz) in base_footprint.
    Tries elbow-up first (ideal for reaching over dining table without touching table edge),
    then elbow-down if needed, and relaxes gripper_pitch slightly if near boundary.
    """
    dx = tx - SHOULDER_X
    dy = ty - SHOULDER_Y
    r_tip = math.hypot(dx, dy)
    if r_tip < 0.05:
        return None
    q1 = math.atan2(dy, dx)

    pitch_candidates = [gripper_pitch, -0.25, -0.45, 0.15, -0.70]
    for phi in pitch_candidates:
        r_w = r_tip - L3 * math.cos(phi)
        z_w = (tz - SHOULDER_Z) - L3 * math.sin(phi)
        d2 = r_w * r_w + z_w * z_w
        cos_q3 = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        if cos_q3 < -1.0 or cos_q3 > 1.0:
            continue

        # Try elbow-up (q3 < 0) first to keep arm safely above tabletop, then elbow-down (q3 > 0)
        for sign in (-1.0, 1.0):
            sin_q3 = sign * math.sqrt(max(0.0, 1.0 - cos_q3 * cos_q3))
            q3 = math.atan2(sin_q3, cos_q3)
            alpha = math.atan2(z_w, r_w)
            beta = math.atan2(L2 * sin_q3, L1 + L2 * cos_q3)
            q2 = alpha - beta
            q4 = phi - q2 - q3
            sol = [q1, q2, q3, q4]
            if _in_limits(sol):
                return sol
    return None
