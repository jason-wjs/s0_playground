"""Resolve implicit hand motion without modifying explicit palm targets."""

import numpy as np

# Measured torso->shoulder_pitch offsets in torso local frame (left side; right mirrors Y).
_LEFT_SHOULDER_IN_TORSO: dict[str, tuple[float, float, float]] = {
    "unitree_g1": (0.0040, 0.1002, 0.2478),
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
