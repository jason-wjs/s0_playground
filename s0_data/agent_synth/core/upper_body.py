"""Resolve implicit hand motion without modifying explicit palm targets."""

import numpy as np

from .geometry import min_jerk, quat_from_yaw, quat_mul_wxyz, rot_z_2d
from .palm import load_palm_envelope, palm_poses

# Measured torso->shoulder_pitch offsets in torso local frame (left side; right mirrors Y).
_LEFT_SHOULDER_IN_TORSO: dict[str, tuple[float, float, float]] = {
    "unitree_g1": (0.0040, 0.1002, 0.2478),
    "unitree_g1_plus": (0.0040, 0.1071, 0.2614),
    "agibot_a3": (0.0303, 0.1482, 0.2838),
    "unitree_h2": (0.0031, 0.1100, 0.3601),
}


def shoulder_offset_in_torso(prof, side: str) -> np.ndarray:
    if prof.name in _LEFT_SHOULDER_IN_TORSO:
        off = np.array(_LEFT_SHOULDER_IN_TORSO[prof.name], dtype=np.float64)
    else:
        off = np.array([0.0, 0.08 * prof.height_m, 0.19 * prof.height_m], dtype=np.float64)
    if side == "right":
        off[1] = -off[1]
    return off


def wrist_reach_limit(prof):
    return prof.arm_reach_m * 1.18 + 0.05


def resolve_arm_intent(mode, recover, hand, wrist_rel, nominal_rel, arm_reach, dx, dy=0.0):
    if hand and hand.waypoints:
        return "reach"
    if (hand and hand.home) or (not hand and (recover or mode == "recover")):
        return "recover"
    if recover or mode == "recover":
        return "contact"
    if mode != "auto":
        return "contact" if mode == "hold" else mode
    if hand and hand.grip:
        return "carry" if hand.grip != "open" else "contact"
    near = np.linalg.norm(wrist_rel - nominal_rel) <= min(0.20, 0.45 * arm_reach)
    forward_walk = dx is not None and dx > 0.08 and dx >= abs(float(dy))
    if (
        forward_walk
        and near
        and wrist_rel[0] < 0.65 * arm_reach
        and wrist_rel[2] < 0.32 * arm_reach
    ):
        return "free"
    return "contact"


def reach_bounds_z(wrist_xy, shoulder, reach):
    """Vertical interval at fixed hand XY inside the shoulder reach sphere."""
    radius_sq = reach**2 - np.sum((wrist_xy - shoulder[..., :2]) ** 2, axis=-1)
    dz = np.sqrt(np.maximum(0.0, radius_sq))
    return shoulder[..., 2] - dz, shoulder[..., 2] + dz


def palm_body_gaps(prof, side, pelvis_pos, yaw, wrist_pos, wrist_quat):
    """Signed front and outboard gaps from the palm OBB to a heading-aligned hip/torso box.

    Project the full rotated box onto the heading axes. The box includes hip
    excursion during single support and some reserve for soft SQP tracking.
    Either separating axis suffices, so forward reaches can cross the midline.
    """
    local_pos = rot_z_2d(-yaw, wrist_pos - pelvis_pos)
    local_quat = quat_mul_wxyz(quat_from_yaw(-yaw), wrist_quat)
    center, rotation = palm_poses(prof.name, side, local_pos, local_quat)
    half = load_palm_envelope(prof.name).palm_envelope_half_extents_m
    # Smooth conservative upper bound on |R| (eliminates C0 kinks when wrist rotation crosses 0/90 deg).
    support = np.sqrt(rotation[..., :2, :] ** 2 + 1e-4) @ half
    sign = 1.0 if side == "left" else -1.0
    front = center[..., 0] - support[..., 0] - 0.12 * prof.height_m
    lateral = sign * center[..., 1] - support[..., 1] - (0.12 * prof.height_m + 0.032)
    return front, lateral


def _c2_pos(u: np.ndarray, pad: float) -> np.ndarray:
    """C2 smooth conservative upper bound on max(0, u): identically 0 for u <= -pad, exact u for u >= pad."""
    t = np.clip((u + pad) / (2.0 * pad), 0.0, 1.0)
    # Integral of min_jerk(t) scaled by 2*pad: value=0, d1=0, d2=0 at t=0; value=pad, d1=1, d2=0 at t=1.
    # Actually integral of 10t^3 - 15t^4 + 6t^5 is 2.5t^4 - 3t^5 + t^6 (at t=1 -> 0.5 -> * 2*pad = pad!).
    smooth_zone = (2.0 * pad) * (2.5 * t**4 - 3.0 * t**5 + t**6)
    return np.where(u <= -pad, 0.0, np.where(u >= pad, u, smooth_zone))


def clear_free_wrist(prof, side, pelvis_pos, yaw, wrist_pos, wrist_quat, weight=1.0):
    """Move a free wrist out around the hip with C2 smooth, compactly supported conservative clearance."""
    front, lateral = palm_body_gaps(prof, side, pelvis_pos, yaw, wrist_pos, wrist_quat)
    pad = 0.030 * prof.height_m
    pen_f = _c2_pos(-front, pad)
    pen_l = _c2_pos(-lateral, pad)
    # Harmonic smooth min: identically 0 whenever either front >= pad or lateral >= pad; >= min(pen_f, pen_l) everywhere.
    denom = pen_f + pen_l
    shift = np.where(denom > 1e-12, (2.0 * pen_f * pen_l) / np.maximum(denom, 1e-12), 0.0) * weight
    # C2 directional blend: equals 1.0 on the shallower-penetration axis so clearance is strictly guaranteed everywhere.
    diff = (front - lateral) / (0.12 * prof.height_m)
    dx = shift * min_jerk(1.0 + diff)
    dy = shift * min_jerk(1.0 - diff) * (1.0 if side == "left" else -1.0)
    wrist_pos[:, :2] += rot_z_2d(yaw, np.column_stack((dx, dy)))
