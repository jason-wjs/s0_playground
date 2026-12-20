"""Online deterministic sparse5 command compiler for interactive loco-manipulation.

Pure Python + NumPy/SciPy (ZERO ``roto``, ``mink``, ``mujoco``, ``torch``, or ``yaml`` imports
at module load), so BOTH Python 3.12 (``s0_playground/.venv``) and Python 3.11
(``locomanilab/.venv``) can import this module cleanly.

Coordinate Conventions:
    1. Observation frame ``O`` (HITCH SE(2) robot-centric ground frame):
       - Origin on the ground (``z = 0``) directly below the robot's current pelvis XY.
       - ``+X`` aligned with current pelvis yaw, ``+Z`` up, ``+Y`` left.
    2. Virtual palm / wrist frame (matching ``s0_assets/*/hands.yaml``):
       - Local ``+X`` points distally along the fingers.
       - Local ``-Y`` (left hand) / ``+Y`` (right hand) is the outward palm normal
         (the direction the palm surface faces).
       - Local ``+Z = X x Y`` points toward the thumb side in neutral inward-facing stance.
       - Consequently, for both left and right hands, the ``"inward"`` preset is the
         identity rotation ``[1, 0, 0, 0]``, and left/right symmetry is exact XZ-plane
         reflection ``[w, -x, y, -z]``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from s0_data.agent_synth.dsl import (
    SPARSE5_ORDER,
    MorphologyProfile,
    NominalPose,
    RobotState,
    _angle_diff,
    _default_torso_rel_pelvis,
    _default_wrist_rel_pelvis,
    _nominal_foot_xy_from_pelvis,
    canonical_robot_name,
    get_default_nominal_pose,
    get_robot_profile,
    min_jerk,
    quat_conj_wxyz,
    quat_continuity_wxyz,
    quat_from_euler_xyz,
    quat_from_yaw,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_rotate_vec,
    rot_z_2d,
)

from .core.locomotion import Locomotion, _support_guard, quintic_hermite, synthesize_locomotion
from .core.upper_body import (
    clear_free_wrist,
    reach_bounds_z,
    resolve_arm_intent,
    wrist_reach_limit,
)
from .core.upper_body import (
    shoulder_offset_in_torso as _shoulder_offset_in_torso,
)

Side = Literal["left", "right"]
HandFrame = Literal["O", "pelvis"]
GripMode = Literal["open", "closed", "power", "pinch", "lateral"]
GripTiming = str  # start, end or an explicitly enabled waypoint_N release
PalmPreset = Literal["inward", "down", "up", "forward"]

VALID_SIDES: frozenset[str] = frozenset({"left", "right"})
VALID_HAND_FRAMES: frozenset[str] = frozenset({"O", "pelvis"})
VALID_GRIP_MODES: frozenset[str] = frozenset({"open", "closed", "power", "pinch", "lateral"})
VALID_GRIP_TIMINGS: frozenset[str] = frozenset({"start", "end"})
_RELEASE_AT = {f"waypoint_{i + 1}": i for i in range(12)}
VALID_PALM_PRESETS: frozenset[str] = frozenset({"inward", "down", "up", "forward"})

_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "duration_s",
        "base_move",
        "pelvis_z",
        "torso_rpy_deg",
        "hands",
        "ankles",
        "wait_s",
        "auto_slow",
        "arm_mode",
        "recover",
    }
)

_IDENT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_ZERO_VEC3 = np.zeros(3, dtype=np.float64)


# ---------------------------------------------------------------------------
# Actionable Rejection Error
# ---------------------------------------------------------------------------


class CommandRejectedError(ValueError):
    """Structured, actionable command validation / guardrail error."""

    def __init__(self, reason: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.reason: str = str(reason)
        self.message: str = str(message)
        self.details: dict[str, Any] = dict(details or {})
        super().__init__(f"[{self.reason}] {self.message}")


def resolve_measured_waypoints(
    command: dict, points_O: dict, *, observation_id: str | None = None,
    measure: Callable[[list[float]], list[float]] | None = None,
) -> tuple[dict, dict]:
    """Resolve hand and gaze targets from a single public RGB-D exposure.

    Direct pixels use the same unprojection as robot_perceive. Replay supplies
    the recorded samples without a camera. Numeric commands pass through intact.
    """
    if not isinstance(command, dict):
        return command, {}
    resolved, used = command, {}

    def target(ref, frame="O"):
        if frame != "O" or set(ref) not in (
            {"measurement_id", "offset_O"}, {"norm_xy", "offset_O"},
        ):
            raise CommandRejectedError("INVALID_SCHEMA", "Use one measurement_id or norm_xy and offset_O in O.")
        offset = ref["offset_O"]
        if not (isinstance(offset, list) and len(offset) == 3
                and all(type(x) in (int, float) and math.isfinite(x) for x in offset)):
            raise CommandRejectedError("INVALID_SCHEMA", "offset_O must contain three finite metres.")
        if "norm_xy" in ref:
            xy = ref["norm_xy"]
            if not (isinstance(xy, list) and len(xy) == 2
                    and all(type(x) in (int, float) and 0 <= x <= 1000 for x in xy)):
                raise CommandRejectedError("INVALID_SCHEMA", "Expected norm_xy in [0,1000].")
            if not observation_id:
                raise CommandRejectedError("STALE_MEASUREMENT", "Select a point in the latest observation.")
            key = f"{observation_id}/xy:{float(xy[0])},{float(xy[1])}"
            if measure is not None and key not in used:
                used[key] = measure(xy)
        else:
            key = ref["measurement_id"]
        if not isinstance(key, str) or (key not in points_O and key not in used):
            raise CommandRejectedError("STALE_MEASUREMENT", "Measure the point again in the latest view.")
        point = _ensure_finite_vec(used.get(key, points_O.get(key)), 3, "pos_O")
        used[key] = point.tolist()
        return (point + offset).tolist()

    gaze = command.get("gaze")
    if isinstance(gaze, dict) and isinstance(gaze.get("target_O"), dict):
        resolved = deepcopy(command)
        resolved["gaze"]["target_O"] = target(gaze["target_O"])

    hands = command.get("hands")
    if isinstance(hands, dict):
        for side, hand in hands.items():
            waypoints = hand.get("waypoints") if isinstance(hand, dict) else None
            if not isinstance(waypoints, list):
                continue  # Invalid numeric commands are diagnosed by the DSL parser.
            for i, wp in enumerate(waypoints):
                ref = wp.get("pos") if isinstance(wp, dict) else None
                if not isinstance(ref, dict):
                    continue
                if resolved is command:
                    resolved = deepcopy(command)
                resolved["hands"][side]["waypoints"][i]["pos"] = target(ref, hand.get("frame", "O"))
    return resolved, used


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Quaternion & SO(3) Helpers (wxyz convention)
# ---------------------------------------------------------------------------


def _ensure_finite_vec(arr: Any, expected_len: int, name: str) -> np.ndarray:
    try:
        out = np.asarray(arr, dtype=np.float64)
    except Exception as exc:
        raise CommandRejectedError("INVALID_SCHEMA", f"{name} must be numeric sequence of length {expected_len}") from exc
    if out.shape != (expected_len,):
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"{name} must have shape ({expected_len},), got {out.shape}",
            {"field": name, "shape": list(out.shape)},
        )
    if not np.isfinite(out).all():
        raise CommandRejectedError(
            "NON_FINITE",
            f"{name} contains NaN or Inf values",
            {"field": name},
        )
    return out


def _ensure_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise CommandRejectedError("INVALID_SCHEMA", f"{name} must be a finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise CommandRejectedError("NON_FINITE", f"{name} must be finite, got {val!r}", {"field": name})
    return f


def yaw_from_quat_wxyz(q_wxyz: np.ndarray) -> float:
    """Extract heading yaw around +Z from a unit wxyz quaternion."""
    q = quat_normalize_wxyz(np.asarray(q_wxyz, dtype=np.float64).reshape(4))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_from_quat_batch(q_wxyz: np.ndarray) -> np.ndarray:
    """Vectorized heading yaw extraction for ``(..., 4)`` wxyz quaternions."""
    q = quat_normalize_wxyz(np.asarray(q_wxyz, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_mat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to ``(3, 3)`` rotation matrix."""
    q = quat_normalize_wxyz(np.asarray(q_wxyz, dtype=np.float64).reshape(4))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert right-handed ``(3, 3)`` rotation matrix to canonical unit wxyz quaternion (Shepperd)."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-18)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-18)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-18)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = quat_normalize_wxyz(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Geodesic angular distance in radians between wxyz quaternion(s)."""
    a = quat_normalize_wxyz(np.asarray(q0, dtype=np.float64))
    b = quat_normalize_wxyz(np.asarray(q1, dtype=np.float64))
    dots = np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dots)


def quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Vectorized shortest-arc SLERP between two unit wxyz quaternions over ``tau (N,)``."""
    a = quat_normalize_wxyz(np.asarray(q0, dtype=np.float64).reshape(4))
    b = quat_normalize_wxyz(np.asarray(q1, dtype=np.float64).reshape(4))
    t = np.clip(np.asarray(tau, dtype=np.float64).reshape(-1), 0.0, 1.0)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.999995:
        out = (1.0 - t)[:, None] * a[None, :] + t[:, None] * b[None, :]
        return quat_normalize_wxyz(out)
    theta = math.acos(dot)
    inv_sin = 1.0 / math.sin(theta)
    w0 = np.sin((1.0 - t) * theta) * inv_sin
    w1 = np.sin(t * theta) * inv_sin
    return quat_normalize_wxyz(w0[:, None] * a[None, :] + w1[:, None] * b[None, :])


def quat_slerp_batch_wxyz(q0: np.ndarray, q1: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Pairwise shortest-arc SLERP for arrays ``q0 (..., 4)``, ``q1 (..., 4)``, ``tau (...)``."""
    a = quat_normalize_wxyz(np.asarray(q0, dtype=np.float64))
    b = quat_normalize_wxyz(np.asarray(q1, dtype=np.float64))
    t = np.clip(np.asarray(tau, dtype=np.float64), 0.0, 1.0)[..., None]
    dots = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dots < 0.0, -b, b)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    theta = np.arccos(dots)
    sin_theta = np.sin(theta)
    near = dots > 0.999995
    safe_sin = np.where(near, 1.0, sin_theta)
    w0 = np.where(near, 1.0 - t, np.sin((1.0 - t) * theta) / safe_sin)
    w1 = np.where(near, t, np.sin(t * theta) / safe_sin)
    return quat_normalize_wxyz(w0 * a + w1 * b)


def _align_quat_sign_row(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip sign of quaternion(s) ``q`` where dot product with ``ref`` is negative."""
    dots = np.sum(q * ref, axis=-1, keepdims=True)
    return np.where(dots < 0.0, -q, q)


# ---------------------------------------------------------------------------
# 1. Observation Frame O (SE(2) from Pelvis)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObsFrameO:
    """HITCH observation frame ``O``: ground origin ``(pelvis_x, pelvis_y, 0)``, pelvis yaw around +Z."""

    origin_w: np.ndarray  # (3,) float64 with z == 0.0
    yaw_w: float
    quat_wxyz: np.ndarray = field(init=False)  # q_O_in_W
    _quat_inv_wxyz: np.ndarray = field(init=False, repr=False)  # q_W_in_O

    def __post_init__(self) -> None:
        orig = np.asarray(self.origin_w, dtype=np.float64).reshape(3).copy()
        orig[2] = 0.0
        yaw = float(self.yaw_w)
        if not (np.isfinite(orig).all() and math.isfinite(yaw)):
            raise ValueError(f"ObsFrameO requires finite origin_w and yaw_w, got {orig}, {yaw}")
        q = quat_normalize_wxyz(quat_from_yaw(yaw))
        q_inv = quat_conj_wxyz(q)
        object.__setattr__(self, "origin_w", orig)
        object.__setattr__(self, "yaw_w", yaw)
        object.__setattr__(self, "quat_wxyz", q)
        object.__setattr__(self, "_quat_inv_wxyz", q_inv)

    def world_to_O_point(self, p_w: np.ndarray) -> np.ndarray:
        """Transform point(s) ``(..., 3)`` from world ``W`` to observation frame ``O``."""
        arr = np.asarray(p_w, dtype=np.float64)
        return rot_z_2d(-self.yaw_w, arr - self.origin_w)

    def O_to_world_point(self, p_O: np.ndarray) -> np.ndarray:
        """Transform point(s) ``(..., 3)`` from observation frame ``O`` to world ``W``."""
        arr = np.asarray(p_O, dtype=np.float64)
        return rot_z_2d(self.yaw_w, arr) + self.origin_w

    def world_to_O_vec(self, v_w: np.ndarray) -> np.ndarray:
        """Rotate direction vector(s) ``(..., 3)`` or ``(..., 2)`` from ``W`` into ``O``."""
        return rot_z_2d(-self.yaw_w, np.asarray(v_w, dtype=np.float64))

    def O_to_world_vec(self, v_O: np.ndarray) -> np.ndarray:
        """Rotate direction vector(s) ``(..., 3)`` or ``(..., 2)`` from ``O`` into ``W``."""
        return rot_z_2d(self.yaw_w, np.asarray(v_O, dtype=np.float64))

    def world_to_O_quat(self, q_w: np.ndarray) -> np.ndarray:
        """Transform unit wxyz quaternion(s) ``(..., 4)`` from ``W`` to ``O``."""
        arr = quat_normalize_wxyz(np.asarray(q_w, dtype=np.float64))
        q_inv = np.broadcast_to(self._quat_inv_wxyz, arr.shape)
        return quat_normalize_wxyz(quat_mul_wxyz(q_inv, arr))

    def O_to_world_quat(self, q_O: np.ndarray) -> np.ndarray:
        """Transform unit wxyz quaternion(s) ``(..., 4)`` from ``O`` to ``W``."""
        arr = quat_normalize_wxyz(np.asarray(q_O, dtype=np.float64))
        q_f = np.broadcast_to(self.quat_wxyz, arr.shape)
        return quat_normalize_wxyz(quat_mul_wxyz(q_f, arr))

    def world_to_O_pose(
        self, pos_w: np.ndarray, quat_w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform pose(s) ``(pos, quat_wxyz)`` from ``W`` to ``O``."""
        return self.world_to_O_point(pos_w), self.world_to_O_quat(quat_w)

    def O_to_world_pose(
        self, pos_O: np.ndarray, quat_O: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform pose(s) ``(pos, quat_wxyz)`` from ``O`` to ``W``."""
        return self.O_to_world_point(pos_O), self.O_to_world_quat(quat_O)


def se2_from_pelvis(pelvis_pos_w: np.ndarray, pelvis_quat_wxyz: np.ndarray) -> ObsFrameO:
    """Build observation frame ``O`` from current world pelvis position and wxyz quaternion."""
    pos = np.asarray(pelvis_pos_w, dtype=np.float64).reshape(3)
    quat = np.asarray(pelvis_quat_wxyz, dtype=np.float64).reshape(4)
    if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise ValueError("pelvis_pos_w and pelvis_quat_wxyz must be finite")
    origin_w = np.array([pos[0], pos[1], 0.0], dtype=np.float64)
    yaw_w = yaw_from_quat_wxyz(quat)
    return ObsFrameO(origin_w=origin_w, yaw_w=yaw_w)


# ---------------------------------------------------------------------------
# 2. Virtual Palm <-> Wrist Kinematics & Palm Orientation Resolution
# ---------------------------------------------------------------------------


def wrist_to_palm_pose(
    wrist_pos: np.ndarray,
    wrist_quat: np.ndarray,
    palm_pos_in_wrist: np.ndarray = _ZERO_VEC3,
    palm_quat_in_wrist: np.ndarray = _IDENT_QUAT,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics from ``wrist_yaw_link`` pose(s) to virtual palm / TCP pose(s).

    Exact equivalent of ``s0_assets.hands.compute_virtual_palm_pose`` without importing MuJoCo.
    Supports both single ``(3,)/(4,)`` and batched ``(..., 3)/(..., 4)`` arrays.
    """
    pos = np.asarray(wrist_pos, dtype=np.float64)
    quat = quat_normalize_wxyz(np.asarray(wrist_quat, dtype=np.float64))
    p_loc = np.broadcast_to(np.asarray(palm_pos_in_wrist, dtype=np.float64).reshape(3), pos.shape)
    q_loc = np.broadcast_to(
        quat_normalize_wxyz(np.asarray(palm_quat_in_wrist, dtype=np.float64).reshape(4)),
        quat.shape,
    )
    palm_pos = pos + quat_rotate_vec(quat, p_loc)
    palm_quat = quat_normalize_wxyz(quat_mul_wxyz(quat, q_loc))
    return palm_pos, palm_quat


def palm_to_wrist_pose(
    palm_pos: np.ndarray,
    palm_quat: np.ndarray,
    palm_pos_in_wrist: np.ndarray = _ZERO_VEC3,
    palm_quat_in_wrist: np.ndarray = _IDENT_QUAT,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse of ``wrist_to_palm_pose``: convert desired palm pose(s) to ``wrist_yaw_link`` pose(s).

    Given ``q_palm = q_wrist * q_loc`` and ``p_palm = p_wrist + R(q_wrist) @ p_loc``:
        ``q_wrist = q_palm * conj(q_loc)``
        ``p_wrist = p_palm - R(q_wrist) @ p_loc``
    """
    pos = np.asarray(palm_pos, dtype=np.float64)
    quat = quat_normalize_wxyz(np.asarray(palm_quat, dtype=np.float64))
    p_loc = np.broadcast_to(np.asarray(palm_pos_in_wrist, dtype=np.float64).reshape(3), pos.shape)
    q_loc_inv = np.broadcast_to(
        quat_conj_wxyz(np.asarray(palm_quat_in_wrist, dtype=np.float64).reshape(4)),
        quat.shape,
    )
    wrist_quat = quat_normalize_wxyz(quat_mul_wxyz(quat, q_loc_inv))
    wrist_pos = pos - quat_rotate_vec(wrist_quat, p_loc)
    return wrist_pos, wrist_quat


def _palm_quat_from_normal_fingers(
    normal: np.ndarray, fingers: np.ndarray, side: Side
) -> np.ndarray:
    """Build a right-handed unit wxyz quaternion from ``(normal, fingers)`` for left or right hand.

    Convention (consistent with ``s0_assets/*/hands.yaml``):
      - ``+X`` = fingers (distal along hand)
      - ``-Y`` (left) / ``+Y`` (right) = outward palm normal
      - ``+Z = X x Y`` (thumb-up side in neutral inward-facing stance)
    """
    n_vec = _ensure_finite_vec(normal, 3, "orientation.normal")
    f_vec = _ensure_finite_vec(fingers, 3, "orientation.fingers")
    n_norm = float(np.linalg.norm(n_vec))
    f_norm = float(np.linalg.norm(f_vec))
    if n_norm < 1e-6 or f_norm < 1e-6:
        raise CommandRejectedError(
            "INVALID_ORIENTATION",
            "orientation normal and fingers vectors must be non-zero",
            {"normal_norm": n_norm, "fingers_norm": f_norm},
        )
    n_hat = n_vec / n_norm
    f_hat = f_vec / f_norm
    # Gram-Schmidt orthogonalize fingers against normal
    f_orth = f_hat - float(np.dot(f_hat, n_hat)) * n_hat
    f_orth_norm = float(np.linalg.norm(f_orth))
    if f_orth_norm < 1e-4:
        raise CommandRejectedError(
            "INVALID_ORIENTATION",
            "orientation normal and fingers vectors must not be collinear",
            {"dot": float(np.dot(f_hat, n_hat))},
        )
    x_ax = f_orth / f_orth_norm
    y_ax = -n_hat if side == "left" else n_hat
    z_ax = np.cross(x_ax, y_ax)
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-12)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return mat_to_quat_wxyz(R)


def palm_axes_from_quat(
    quat_wxyz: np.ndarray, side: Side
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover ``(normal, fingers, thumb)`` unit vectors from a palm wxyz quaternion."""
    if side not in VALID_SIDES:
        raise ValueError(f"Invalid side {side!r}; expected 'left' or 'right'")
    R = quat_to_mat_wxyz(quat_wxyz)
    fingers = R[:, 0].copy()
    normal = (-R[:, 1] if side == "left" else R[:, 1]).copy()
    thumb = R[:, 2].copy()
    return normal, fingers, thumb


def resolve_palm_orientation(
    spec: Any,
    side: Side,
    default_quat: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve an orientation preset, ``{normal, fingers}``, or ``quat_wxyz`` into a unit wxyz quaternion."""
    if side not in VALID_SIDES:
        raise CommandRejectedError("INVALID_SCHEMA", f"Invalid hand side {side!r}")
    if spec is None:
        return quat_normalize_wxyz(_IDENT_QUAT if default_quat is None else np.asarray(default_quat, dtype=np.float64))

    if isinstance(spec, str):
        preset = spec.strip().lower()
        if preset == "inward":
            n = np.array([0.0, -1.0, 0.0] if side == "left" else [0.0, 1.0, 0.0], dtype=np.float64)
            f = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return _palm_quat_from_normal_fingers(n, f, side)
        if preset == "down":
            return _palm_quat_from_normal_fingers(
                np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), side
            )
        if preset == "up":
            return _palm_quat_from_normal_fingers(
                np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), side
            )
        if preset == "forward":
            return _palm_quat_from_normal_fingers(
                np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), side
            )
        raise CommandRejectedError(
            "INVALID_ORIENTATION",
            f"Unknown palm orientation preset {spec!r}; expected one of {sorted(VALID_PALM_PRESETS)}",
            {"preset": spec},
        )

    if isinstance(spec, dict):
        if "palm" in spec:
            return resolve_palm_orientation(spec["palm"], side, default_quat=default_quat)
        if "quat_wxyz" in spec:
            q = _ensure_finite_vec(spec["quat_wxyz"], 4, "orientation.quat_wxyz")
            if float(np.linalg.norm(q)) < 1e-6:
                raise CommandRejectedError("INVALID_ORIENTATION", "quat_wxyz must have non-zero norm")
            return quat_normalize_wxyz(q)
        if "normal" in spec and "fingers" in spec:
            return _palm_quat_from_normal_fingers(spec["normal"], spec["fingers"], side)
        raise CommandRejectedError(
            "INVALID_ORIENTATION",
            f"Orientation dict must contain 'palm', 'quat_wxyz', or both 'normal' and 'fingers'; got {sorted(spec.keys())}",
        )

    if isinstance(spec, (list, tuple, np.ndarray)):
        q = _ensure_finite_vec(spec, 4, "orientation")
        if float(np.linalg.norm(q)) < 1e-6:
            raise CommandRejectedError("INVALID_ORIENTATION", "quaternion must have non-zero norm")
        return quat_normalize_wxyz(q)

    raise CommandRejectedError(
        "INVALID_ORIENTATION",
        f"Unsupported orientation spec type {type(spec).__name__}",
    )


# ---------------------------------------------------------------------------
# 3. Live State Snapshot (OnlineStartState)
# ---------------------------------------------------------------------------


def _extract_hand_offsets(
    hand_spec: Any,
    palm_pos_in_wrist_l: np.ndarray | Sequence[float] | None,
    palm_quat_in_wrist_l: np.ndarray | Sequence[float] | None,
    palm_pos_in_wrist_r: np.ndarray | Sequence[float] | None,
    palm_quat_in_wrist_r: np.ndarray | Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract left/right palm-in-wrist transforms from explicit arrays or a duck-typed HandSpec."""
    pl = _ZERO_VEC3.copy()
    ql = _IDENT_QUAT.copy()
    pr = _ZERO_VEC3.copy()
    qr = _IDENT_QUAT.copy()

    if hand_spec is not None:
        if hasattr(hand_spec, "palm_offset_for_side") and hasattr(hand_spec, "palm_quat_for_side"):
            pl = np.asarray(hand_spec.palm_offset_for_side("left"), dtype=np.float64).reshape(3)
            ql = quat_normalize_wxyz(np.asarray(hand_spec.palm_quat_for_side("left"), dtype=np.float64).reshape(4))
            pr = np.asarray(hand_spec.palm_offset_for_side("right"), dtype=np.float64).reshape(3)
            qr = quat_normalize_wxyz(np.asarray(hand_spec.palm_quat_for_side("right"), dtype=np.float64).reshape(4))
        elif isinstance(hand_spec, dict):
            off = np.asarray(hand_spec.get("palm_offset_m", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
            q_raw = np.asarray(hand_spec.get("palm_quat_wxyz", (1.0, 0.0, 0.0, 0.0)), dtype=np.float64).reshape(4)
            mirror_y = bool(hand_spec.get("mirror_right_y", True))
            pl = off.copy()
            ql = quat_normalize_wxyz(q_raw)
            pr = off.copy()
            if mirror_y:
                pr[1] = -pr[1]
                qr = quat_normalize_wxyz(np.array([q_raw[0], -q_raw[1], q_raw[2], -q_raw[3]], dtype=np.float64))
            else:
                qr = ql.copy()
        else:
            raise TypeError(f"Unsupported hand_spec type {type(hand_spec).__name__}")

    if palm_pos_in_wrist_l is not None:
        pl = np.asarray(palm_pos_in_wrist_l, dtype=np.float64).reshape(3).copy()
    if palm_quat_in_wrist_l is not None:
        ql = quat_normalize_wxyz(np.asarray(palm_quat_in_wrist_l, dtype=np.float64).reshape(4))
    if palm_pos_in_wrist_r is not None:
        pr = np.asarray(palm_pos_in_wrist_r, dtype=np.float64).reshape(3).copy()
    if palm_quat_in_wrist_r is not None:
        qr = quat_normalize_wxyz(np.asarray(palm_quat_in_wrist_r, dtype=np.float64).reshape(4))

    return pl, ql, pr, qr


@dataclass
class OnlineStartState:
    """Exact measured live robot sparse5 snapshot in observation frame ``O`` and world frame ``W``."""

    robot: str
    obs_frame: ObsFrameO
    sparse5_pos_O: np.ndarray  # (6, 3) float64
    sparse5_quat_O: np.ndarray  # (6, 4) float64 wxyz
    sparse5_pos_W: np.ndarray | None = None  # (6, 3) float64
    sparse5_quat_W: np.ndarray | None = None  # (6, 4) float64 wxyz
    palm_pos_in_wrist_l: np.ndarray = field(default_factory=lambda: _ZERO_VEC3.copy())
    palm_quat_in_wrist_l: np.ndarray = field(default_factory=lambda: _IDENT_QUAT.copy())
    palm_pos_in_wrist_r: np.ndarray = field(default_factory=lambda: _ZERO_VEC3.copy())
    palm_quat_in_wrist_r: np.ndarray = field(default_factory=lambda: _IDENT_QUAT.copy())
    profile: MorphologyProfile | None = None
    nominal_pose: NominalPose | None = None
    # Commanded open hands at the start, independent of contact or object state.
    open_hands: tuple[Side, ...] = ()

    def __post_init__(self) -> None:
        self.robot = canonical_robot_name(self.robot) if self.profile is None else str(self.robot)
        if self.profile is None:
            self.profile = get_robot_profile(self.robot)
        if self.nominal_pose is None:
            self.nominal_pose = get_default_nominal_pose(self.robot)

        self.sparse5_pos_O = np.asarray(self.sparse5_pos_O, dtype=np.float64)
        self.sparse5_quat_O = quat_normalize_wxyz(np.asarray(self.sparse5_quat_O, dtype=np.float64))
        if self.sparse5_pos_O.shape != (6, 3) or self.sparse5_quat_O.shape != (6, 4):
            raise ValueError(
                f"Expected sparse5_pos_O (6,3) and sparse5_quat_O (6,4), got "
                f"{self.sparse5_pos_O.shape} and {self.sparse5_quat_O.shape}"
            )
        if not (np.isfinite(self.sparse5_pos_O).all() and np.isfinite(self.sparse5_quat_O).all()):
            raise ValueError("OnlineStartState contains non-finite sparse5 poses")

        if self.sparse5_pos_W is None or self.sparse5_quat_W is None:
            pw, qw = self.obs_frame.O_to_world_pose(self.sparse5_pos_O, self.sparse5_quat_O)
            self.sparse5_pos_W = pw
            self.sparse5_quat_W = qw
        else:
            self.sparse5_pos_W = np.asarray(self.sparse5_pos_W, dtype=np.float64)
            self.sparse5_quat_W = quat_normalize_wxyz(np.asarray(self.sparse5_quat_W, dtype=np.float64))
            if self.sparse5_pos_W.shape != (6, 3) or self.sparse5_quat_W.shape != (6, 4):
                raise ValueError("sparse5_pos_W must be (6,3) and sparse5_quat_W must be (6,4)")

        self.palm_pos_in_wrist_l = np.asarray(self.palm_pos_in_wrist_l, dtype=np.float64).reshape(3)
        self.palm_quat_in_wrist_l = quat_normalize_wxyz(np.asarray(self.palm_quat_in_wrist_l, dtype=np.float64).reshape(4))
        self.palm_pos_in_wrist_r = np.asarray(self.palm_pos_in_wrist_r, dtype=np.float64).reshape(3)
        self.palm_quat_in_wrist_r = quat_normalize_wxyz(np.asarray(self.palm_quat_in_wrist_r, dtype=np.float64).reshape(4))

    @classmethod
    def from_world(
        cls,
        robot: str,
        sparse5_pos_W: np.ndarray,
        sparse5_quat_W: np.ndarray,
        *,
        hand_spec: Any = None,
        palm_pos_in_wrist_l: np.ndarray | Sequence[float] | None = None,
        palm_quat_in_wrist_l: np.ndarray | Sequence[float] | None = None,
        palm_pos_in_wrist_r: np.ndarray | Sequence[float] | None = None,
        palm_quat_in_wrist_r: np.ndarray | Sequence[float] | None = None,
        profile: MorphologyProfile | None = None,
        nominal_pose: NominalPose | None = None,
    ) -> OnlineStartState:
        """Construct ``OnlineStartState`` directly from live world-frame 6 sparse5 poses."""
        pos_w = np.asarray(sparse5_pos_W, dtype=np.float64)
        quat_w = quat_normalize_wxyz(np.asarray(sparse5_quat_W, dtype=np.float64))
        if pos_w.shape != (6, 3) or quat_w.shape != (6, 4):
            raise ValueError(f"Expected (6,3) and (6,4), got {pos_w.shape} and {quat_w.shape}")
        obs = se2_from_pelvis(pos_w[0], quat_w[0])
        pos_O, quat_O = obs.world_to_O_pose(pos_w, quat_w)
        pl, ql, pr, qr = _extract_hand_offsets(
            hand_spec, palm_pos_in_wrist_l, palm_quat_in_wrist_l, palm_pos_in_wrist_r, palm_quat_in_wrist_r
        )
        return cls(
            robot=robot,
            obs_frame=obs,
            sparse5_pos_O=pos_O,
            sparse5_quat_O=quat_O,
            sparse5_pos_W=pos_w,
            sparse5_quat_W=quat_w,
            palm_pos_in_wrist_l=pl,
            palm_quat_in_wrist_l=ql,
            palm_pos_in_wrist_r=pr,
            palm_quat_in_wrist_r=qr,
            profile=profile,
            nominal_pose=nominal_pose,
        )

    @classmethod
    def from_nominal(
        cls,
        robot: str,
        *,
        pelvis_xy_w: Sequence[float] = (0.0, 0.0),
        yaw_w: float = 0.0,
        hand_spec: Any = None,
        palm_pos_in_wrist_l: np.ndarray | Sequence[float] | None = None,
        palm_quat_in_wrist_l: np.ndarray | Sequence[float] | None = None,
        palm_pos_in_wrist_r: np.ndarray | Sequence[float] | None = None,
        palm_quat_in_wrist_r: np.ndarray | Sequence[float] | None = None,
        profile: MorphologyProfile | None = None,
        nominal_pose: NominalPose | None = None,
    ) -> OnlineStartState:
        """Construct ``OnlineStartState`` at a robot's nominal grounded standing pose in world ``W``."""
        cname = canonical_robot_name(robot) if profile is None else str(robot)
        nom = nominal_pose if nominal_pose is not None else get_default_nominal_pose(cname)
        obs = ObsFrameO(origin_w=np.array([pelvis_xy_w[0], pelvis_xy_w[1], 0.0], dtype=np.float64), yaw_w=float(yaw_w))
        pos_w, quat_w = obs.O_to_world_pose(nom.pos, nom.quat)
        return cls.from_world(
            cname,
            pos_w,
            quat_w,
            hand_spec=hand_spec,
            palm_pos_in_wrist_l=palm_pos_in_wrist_l,
            palm_quat_in_wrist_l=palm_quat_in_wrist_l,
            palm_pos_in_wrist_r=palm_pos_in_wrist_r,
            palm_quat_in_wrist_r=palm_quat_in_wrist_r,
            profile=profile,
            nominal_pose=nom,
        )

    def palm_offset_for_side(self, side: Side) -> tuple[np.ndarray, np.ndarray]:
        if side == "left":
            return self.palm_pos_in_wrist_l, self.palm_quat_in_wrist_l
        if side == "right":
            return self.palm_pos_in_wrist_r, self.palm_quat_in_wrist_r
        raise ValueError(f"Invalid side {side!r}")

    def palm_pose_O(self, side: Side) -> tuple[np.ndarray, np.ndarray]:
        idx = 2 if side == "left" else 3
        p_loc, q_loc = self.palm_offset_for_side(side)
        return wrist_to_palm_pose(self.sparse5_pos_O[idx], self.sparse5_quat_O[idx], p_loc, q_loc)

    def palm_pose_W(self, side: Side) -> tuple[np.ndarray, np.ndarray]:
        idx = 2 if side == "left" else 3
        p_loc, q_loc = self.palm_offset_for_side(side)
        assert self.sparse5_pos_W is not None and self.sparse5_quat_W is not None
        return wrist_to_palm_pose(self.sparse5_pos_W[idx], self.sparse5_quat_W[idx], p_loc, q_loc)


# ---------------------------------------------------------------------------
# 4. Unified Parallel Whole-Body Request Schema & Strict Parser
# ---------------------------------------------------------------------------


@dataclass
class FootstepSpec:
    """Explicit footstep target in observation frame ``O``."""

    side: Side
    xy: np.ndarray  # (2,) in O
    yaw_deg: float = 0.0


@dataclass
class BaseMoveSpec:
    """Locomotion target in observation frame ``O`` (auto-planned or explicit footsteps)."""

    target_xy: np.ndarray | None = None  # (2,) in O
    turn_deg: float = 0.0
    footsteps: list[FootstepSpec] | None = None


@dataclass
class PalmWaypoint:
    """Target palm TCP waypoint in its hand's declared frame (``'O'`` or ``'pelvis'``)."""

    pos: np.ndarray  # (3,)
    t_frac: float | None = None
    duration_s: float | None = None
    orientation: Any = None


@dataclass
class HandCommand:
    """Single-hand motion and/or finger grip command."""

    frame: HandFrame = "O"
    waypoints: list[PalmWaypoint] = field(default_factory=list)
    home: bool = False
    grip: GripMode | None = None
    grip_at: GripTiming = "end"


@dataclass
class AnkleWaypoint:
    """Direct ankle override waypoint in observation frame ``O`` (requires ``base_move is None``)."""

    pos: np.ndarray  # (3,) in O
    t_frac: float | None = None
    duration_s: float | None = None
    rpy_deg: tuple[float, float, float] | None = None
    quat_wxyz: np.ndarray | None = None


@dataclass
class Sparse5Command:
    """Unified parallel whole-body sparse5 command."""

    duration_s: float | None = None
    base_move: BaseMoveSpec | None = None
    pelvis_z: float | None = None
    torso_rpy_deg: tuple[float, float, float] | None = None
    hands: dict[Side, HandCommand] = field(default_factory=dict)
    ankles: dict[Side, list[AnkleWaypoint]] | None = None
    wait_s: float = 0.0
    auto_slow: bool | None = None
    arm_mode: Literal["auto", "free", "hold", "carry", "recover"] = "auto"
    recover: bool = False


def _validate_waypoint_timing(
    waypoints: Sequence[PalmWaypoint] | Sequence[AnkleWaypoint], field_name: str
) -> None:
    has_tfrac = any(wp.t_frac is not None for wp in waypoints)
    has_dur = any(wp.duration_s is not None for wp in waypoints)
    if has_tfrac and has_dur:
        raise CommandRejectedError(
            "CONFLICTING_FIELDS",
            f"{field_name} cannot mix 't_frac' and 'duration_s' on waypoints",
            {"field": field_name},
        )
    prev_t = 0.0
    for i, wp in enumerate(waypoints):
        if wp.t_frac is not None:
            tf = _ensure_finite_float(wp.t_frac, f"{field_name}[{i}].t_frac")
            if not (0.0 < tf <= 1.0):
                raise CommandRejectedError(
                    "OUT_OF_RANGE",
                    f"{field_name}[{i}].t_frac must be in (0, 1], got {tf}",
                    {"field": f"{field_name}[{i}].t_frac", "value": tf},
                )
            if tf <= prev_t + 1e-6 or (tf == 1.0 and i != len(waypoints) - 1):
                raise CommandRejectedError(
                    "INVALID_SCHEMA",
                    f"{field_name} t_frac must increase strictly. Only the last waypoint may use 1.0.",
                    {"field": field_name},
                )
            prev_t = tf
        if wp.duration_s is not None:
            d = _ensure_finite_float(wp.duration_s, f"{field_name}[{i}].duration_s")
            if d <= 0.0:
                raise CommandRejectedError(
                    "OUT_OF_RANGE",
                    f"{field_name}[{i}].duration_s must be > 0, got {d}",
                    {"field": f"{field_name}[{i}].duration_s", "value": d},
                )


def _parse_base_move(raw: Any) -> BaseMoveSpec:
    if isinstance(raw, BaseMoveSpec):
        return raw
    if not isinstance(raw, dict):
        raise CommandRejectedError("INVALID_SCHEMA", "base_move must be a dict")
    allowed = {"target_xy", "turn_deg", "footsteps"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"Unknown base_move keys {sorted(unknown)}; allowed: {sorted(allowed)}",
        )

    target_xy = None
    if raw.get("target_xy") is not None:
        target_xy = _ensure_finite_vec(raw["target_xy"], 2, "base_move.target_xy")
        dist = float(np.linalg.norm(target_xy))
        if dist > 6.0:
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"base_move.target_xy distance {dist:.2f} m exceeds single-command limit (6.0 m); split into multiple commands",
                {"dist_m": dist, "max_dist_m": 6.0},
            )

    turn_deg = _ensure_finite_float(raw.get("turn_deg", 0.0), "base_move.turn_deg")
    if abs(turn_deg) > 360.0:
        raise CommandRejectedError(
            "OUT_OF_RANGE",
            f"base_move.turn_deg={turn_deg} outside [-360, 360]",
            {"turn_deg": turn_deg},
        )

    footsteps: list[FootstepSpec] | None = None
    if raw.get("footsteps") is not None:
        fs_raw = raw["footsteps"]
        if not isinstance(fs_raw, list) or len(fs_raw) == 0:
            raise CommandRejectedError("INVALID_SCHEMA", "base_move.footsteps must be a non-empty list")
        if len(fs_raw) > 24:
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"base_move.footsteps has {len(fs_raw)} steps (max 24)",
                {"num_steps": len(fs_raw)},
            )
        footsteps = []
        for idx, entry in enumerate(fs_raw):
            if not isinstance(entry, dict):
                raise CommandRejectedError("INVALID_SCHEMA", f"base_move.footsteps[{idx}] must be a dict")
            side = entry.get("side")
            if side not in VALID_SIDES:
                raise CommandRejectedError(
                    "INVALID_SCHEMA", f"base_move.footsteps[{idx}].side must be 'left' or 'right', got {side!r}"
                )
            xy = _ensure_finite_vec(entry.get("xy"), 2, f"base_move.footsteps[{idx}].xy")
            yaw_d = _ensure_finite_float(entry.get("yaw_deg", 0.0), f"base_move.footsteps[{idx}].yaw_deg")
            footsteps.append(FootstepSpec(side=side, xy=xy, yaw_deg=yaw_d))  # type: ignore[arg-type]

    if target_xy is None and abs(turn_deg) < 1e-9 and footsteps is None:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            "base_move requires at least one of 'target_xy', non-zero 'turn_deg', or 'footsteps'",
        )
    return BaseMoveSpec(target_xy=target_xy, turn_deg=turn_deg, footsteps=footsteps)


def _parse_hand_command(side: Side, raw: Any) -> HandCommand:
    if isinstance(raw, HandCommand):
        _validate_waypoint_timing(raw.waypoints, f"hands.{side}.waypoints")
        return raw
    if not isinstance(raw, dict):
        raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side} must be a dict")
    allowed = {"frame", "waypoints", "home", "grip", "grip_at"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"Unknown hands.{side} keys {sorted(unknown)}; allowed: {sorted(allowed)}",
        )

    frame = raw.get("frame", "O")
    if not isinstance(frame, str) or frame not in VALID_HAND_FRAMES:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"hands.{side}.frame must be 'O' or 'pelvis', got {frame!r}",
        )

    home = bool(raw.get("home", False))
    grip = raw.get("grip", None)
    if grip is not None and (not isinstance(grip, str) or grip not in VALID_GRIP_MODES):
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"hands.{side}.grip must be one of {sorted(VALID_GRIP_MODES)}, got {grip!r}",
        )

    waypoints: list[PalmWaypoint] = []
    if raw.get("waypoints") is not None:
        wp_list = raw["waypoints"]
        if not isinstance(wp_list, list):
            raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side}.waypoints must be a list")
        if len(wp_list) == 0:
            raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side}.waypoints must have 1..12 items")
        if len(wp_list) > 12:
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"hands.{side}.waypoints has {len(wp_list)} items (max 12)",
                {"count": len(wp_list), "max": 12},
            )
        wp_allowed = {"pos", "t_frac", "duration_s", "orientation", "palm", "quat_wxyz"}
        for i, wp in enumerate(wp_list):
            if not isinstance(wp, dict):
                raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side}.waypoints[{i}] must be a dict")
            wp_unknown = set(wp.keys()) - wp_allowed
            if wp_unknown:
                raise CommandRejectedError(
                    "INVALID_SCHEMA",
                    f"Unknown keys {sorted(wp_unknown)} in hands.{side}.waypoints[{i}]",
                )
            pos = _ensure_finite_vec(wp.get("pos"), 3, f"hands.{side}.waypoints[{i}].pos")
            t_frac = None if wp.get("t_frac") is None else _ensure_finite_float(wp["t_frac"], f"hands.{side}.waypoints[{i}].t_frac")
            dur_s = None if wp.get("duration_s") is None else _ensure_finite_float(wp["duration_s"], f"hands.{side}.waypoints[{i}].duration_s")

            # Support 'orientation', shorthand 'palm', or 'quat_wxyz'
            ori_sources = [k for k in ("orientation", "palm", "quat_wxyz") if wp.get(k) is not None]
            if len(ori_sources) > 1:
                raise CommandRejectedError(
                    "CONFLICTING_FIELDS",
                    f"hands.{side}.waypoints[{i}] specifies multiple orientation keys: {ori_sources}",
                )
            ori_spec: Any = None
            if "orientation" in wp and wp["orientation"] is not None:
                ori_spec = wp["orientation"]
            elif "palm" in wp and wp["palm"] is not None:
                ori_spec = wp["palm"]
            elif "quat_wxyz" in wp and wp["quat_wxyz"] is not None:
                ori_spec = {"quat_wxyz": wp["quat_wxyz"]}
            # Eagerly validate orientation spec
            if ori_spec is not None:
                resolve_palm_orientation(ori_spec, side)

            waypoints.append(PalmWaypoint(pos=pos, t_frac=t_frac, duration_s=dur_s, orientation=ori_spec))

        _validate_waypoint_timing(waypoints, f"hands.{side}.waypoints")

    if home and waypoints:
        raise CommandRejectedError(
            "CONFLICTING_FIELDS",
            f"hands.{side} cannot specify both home=True and explicit waypoints",
        )
    if not home and not waypoints and grip is None:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"hands.{side} must specify at least one of 'waypoints', 'home=True', or 'grip'",
        )

    return HandCommand(
        frame=frame,  # type: ignore[arg-type]
        waypoints=waypoints,
        home=home,
        grip=grip,  # type: ignore[arg-type]
        grip_at=raw.get("grip_at", "end"),
    )


def _parse_ankles(raw: Any) -> dict[Side, list[AnkleWaypoint]]:
    if not isinstance(raw, dict) or len(raw) == 0:
        raise CommandRejectedError("INVALID_SCHEMA", "ankles must be a non-empty dict keyed by 'left'/'right'")
    out: dict[Side, list[AnkleWaypoint]] = {}
    wp_allowed = {"pos", "t_frac", "duration_s", "rpy_deg", "quat_wxyz"}
    for side, wp_list in raw.items():
        if side not in VALID_SIDES:
            raise CommandRejectedError("INVALID_SCHEMA", f"Invalid ankle side {side!r}; expected 'left' or 'right'")
        if not isinstance(wp_list, list) or not (1 <= len(wp_list) <= 12):
            raise CommandRejectedError("INVALID_SCHEMA", f"ankles.{side} must be a list of 1..12 waypoints")
        parsed_wps: list[AnkleWaypoint] = []
        for i, wp in enumerate(wp_list):
            if isinstance(wp, AnkleWaypoint):
                parsed_wps.append(wp)
                continue
            if not isinstance(wp, dict):
                raise CommandRejectedError("INVALID_SCHEMA", f"ankles.{side}[{i}] must be a dict")
            unknown = set(wp.keys()) - wp_allowed
            if unknown:
                raise CommandRejectedError("INVALID_SCHEMA", f"Unknown keys {sorted(unknown)} in ankles.{side}[{i}]")
            pos = _ensure_finite_vec(wp.get("pos"), 3, f"ankles.{side}[{i}].pos")
            t_frac = None if wp.get("t_frac") is None else _ensure_finite_float(wp["t_frac"], f"ankles.{side}[{i}].t_frac")
            dur_s = None if wp.get("duration_s") is None else _ensure_finite_float(wp["duration_s"], f"ankles.{side}[{i}].duration_s")
            rpy_deg = None
            quat_wxyz = None
            if wp.get("rpy_deg") is not None and wp.get("quat_wxyz") is not None:
                raise CommandRejectedError("CONFLICTING_FIELDS", f"ankles.{side}[{i}] cannot specify both rpy_deg and quat_wxyz")
            if wp.get("rpy_deg") is not None:
                v = _ensure_finite_vec(wp["rpy_deg"], 3, f"ankles.{side}[{i}].rpy_deg")
                rpy_deg = (float(v[0]), float(v[1]), float(v[2]))
            if wp.get("quat_wxyz") is not None:
                q = _ensure_finite_vec(wp["quat_wxyz"], 4, f"ankles.{side}[{i}].quat_wxyz")
                if float(np.linalg.norm(q)) < 1e-6:
                    raise CommandRejectedError("INVALID_ORIENTATION", f"ankles.{side}[{i}].quat_wxyz has zero norm")
                quat_wxyz = quat_normalize_wxyz(q)
            parsed_wps.append(AnkleWaypoint(pos=pos, t_frac=t_frac, duration_s=dur_s, rpy_deg=rpy_deg, quat_wxyz=quat_wxyz))
        _validate_waypoint_timing(parsed_wps, f"ankles.{side}")
        out[side] = parsed_wps  # type: ignore[index]
    return out


def _validate_arm_options(mode, recover):
    if not isinstance(mode, str) or mode not in ("auto", "free", "hold", "carry", "recover"):
        raise CommandRejectedError("INVALID_SCHEMA", "arm_mode must be auto, free, hold, carry or recover")
    if not isinstance(recover, bool):
        raise CommandRejectedError("INVALID_SCHEMA", "recover must be a boolean")


def _validate_grip_timing(hands: dict[Side, HandCommand], waypoint_release: bool) -> None:
    for side, hand in hands.items():
        at = hand.grip_at
        if isinstance(at, str):
            if at in VALID_GRIP_TIMINGS:
                continue
            if (waypoint_release and hand.grip == "open" and at in _RELEASE_AT
                    and _RELEASE_AT[at] < len(hand.waypoints)):
                continue
        msg = f"hands.{side}.grip_at must be 'start' or 'end'"
        if waypoint_release:
            msg += ", or 'waypoint_N' for grip='open' at an existing waypoint (count from 1)"
        raise CommandRejectedError("INVALID_SCHEMA", msg)


def parse_command(raw: dict[str, Any] | Sparse5Command, *, waypoint_release: bool = False) -> Sparse5Command:
    """Parse and strictly validate a raw dictionary into a ``Sparse5Command``."""
    if isinstance(raw, Sparse5Command):
        _validate_arm_options(raw.arm_mode, raw.recover)
        _validate_grip_timing(raw.hands, waypoint_release)
        return raw
    if not isinstance(raw, dict):
        raise CommandRejectedError("INVALID_SCHEMA", f"Command must be a dict, got {type(raw).__name__}")

    unknown = set(raw.keys()) - _TOP_LEVEL_KEYS
    if unknown:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            f"Unknown command keys {sorted(unknown)}; allowed: {sorted(_TOP_LEVEL_KEYS)}",
            {"unknown_keys": sorted(unknown)},
        )

    duration_s: float | None = None
    if raw.get("duration_s") is not None:
        duration_s = _ensure_finite_float(raw["duration_s"], "duration_s")
        if not (0.4 <= duration_s <= 8.0):
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"duration_s={duration_s} outside valid range [0.4, 8.0]",
                {"duration_s": duration_s, "min": 0.4, "max": 8.0},
            )

    wait_s = _ensure_finite_float(raw.get("wait_s", 0.0), "wait_s")
    if not (0.0 <= wait_s <= 4.0):
        raise CommandRejectedError(
            "OUT_OF_RANGE",
            f"wait_s={wait_s} outside valid range [0.0, 4.0]",
            {"wait_s": wait_s, "min": 0.0, "max": 4.0},
        )

    if duration_s is not None and (duration_s + wait_s) > 10.0 + 1e-6:
        raise CommandRejectedError(
            "DURATION_LIMIT",
            f"duration_s ({duration_s:.2f}) + wait_s ({wait_s:.2f}) = {duration_s + wait_s:.2f} s exceeds max 10.0 s",
            {"duration_s": duration_s, "wait_s": wait_s, "max_duration_s": 10.0},
        )

    base_move = _parse_base_move(raw["base_move"]) if raw.get("base_move") is not None else None

    pelvis_z: float | None = None
    if raw.get("pelvis_z") is not None:
        pelvis_z = _ensure_finite_float(raw["pelvis_z"], "pelvis_z")
        if pelvis_z <= 0.0:
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"pelvis_z must be positive, got {pelvis_z}",
                {"pelvis_z": pelvis_z},
            )

    torso_rpy_deg: tuple[float, float, float] | None = None
    if raw.get("torso_rpy_deg") is not None:
        rpy = _ensure_finite_vec(raw["torso_rpy_deg"], 3, "torso_rpy_deg")
        r_d, p_d, y_d = float(rpy[0]), float(rpy[1]), float(rpy[2])
        if not (-20.0 <= r_d <= 20.0):
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"torso roll {r_d:.1f} deg outside [-20, 20]",
                {"roll_deg": r_d, "bounds": [-20.0, 20.0]},
            )
        if not (-15.0 <= p_d <= 45.0):
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"torso pitch {p_d:.1f} deg outside [-15, 45]",
                {"pitch_deg": p_d, "bounds": [-15.0, 45.0]},
            )
        if not (-45.0 <= y_d <= 45.0):
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"torso yaw {y_d:.1f} deg outside [-45, 45]",
                {"yaw_deg": y_d, "bounds": [-45.0, 45.0]},
            )
        torso_rpy_deg = (r_d, p_d, y_d)

    hands: dict[Side, HandCommand] = {}
    if raw.get("hands") is not None:
        h_raw = raw["hands"]
        if not isinstance(h_raw, dict):
            raise CommandRejectedError("INVALID_SCHEMA", "hands must be a dict keyed by 'left' and/or 'right'")
        for side, h_spec in h_raw.items():
            if side not in VALID_SIDES:
                raise CommandRejectedError(
                    "INVALID_SCHEMA", f"Invalid hand side {side!r}; expected 'left' or 'right'"
                )
            hands[side] = _parse_hand_command(side, h_spec)  # type: ignore[arg-type, index]
        _validate_grip_timing(hands, waypoint_release)

    ankles: dict[Side, list[AnkleWaypoint]] | None = None
    if raw.get("ankles") is not None:
        if base_move is not None:
            raise CommandRejectedError(
                "CONFLICTING_FIELDS",
                "Cannot specify both 'base_move' and direct 'ankles' override in the same command",
            )
        ankles = _parse_ankles(raw["ankles"])

    auto_slow: bool | None = None
    if "auto_slow" in raw and raw["auto_slow"] is not None:
        raw_as = raw["auto_slow"]
        if not isinstance(raw_as, (bool, np.bool_)):
            raise CommandRejectedError(
                "INVALID_SCHEMA",
                f"auto_slow must be a boolean, got {type(raw_as).__name__}",
                {"field": "auto_slow"},
            )
        auto_slow = bool(raw_as)

    mode = raw.get("arm_mode", "auto")
    recover = raw.get("recover", False)
    _validate_arm_options(mode, recover)

    has_action = any(
        [
            base_move is not None,
            pelvis_z is not None,
            torso_rpy_deg is not None,
            bool(hands),
            recover or mode == "recover",
            ankles is not None,
        ]
    )
    if not has_action and duration_s is None and wait_s <= 0.0:
        raise CommandRejectedError(
            "INVALID_SCHEMA",
            "Empty command: provide at least one motion field or wait_s/duration_s",
        )

    return Sparse5Command(
        duration_s=duration_s,
        base_move=base_move,
        pelvis_z=pelvis_z,
        torso_rpy_deg=torso_rpy_deg,
        hands=hands,
        ankles=ankles,
        wait_s=wait_s,
        auto_slow=auto_slow,
        arm_mode=mode,
        recover=recover,
    )


# ---------------------------------------------------------------------------
# 5. Output Trajectory Schema
# ---------------------------------------------------------------------------


def _landing_heights(path: np.ndarray, floor: float, ramp: np.ndarray, max_step: float) -> np.ndarray:
    """Ease the foot down without spending the speed needed for horizontal travel."""
    z = path[1:, 2] + ramp * (floor - path[1:, 2])
    xy = np.diff(path[:, :2].astype(float), axis=0)
    slack = max_step**2 - (xy * xy).sum(axis=1)
    if np.all(np.diff(z, prepend=path[0, 2]) ** 2 <= slack):
        return z
    # With fixed XY, each interval can move at most sqrt(slack) vertically.
    # Respect both the preceding sample and the remaining distance to stance.
    travel = np.sqrt(np.maximum(slack, 0))
    remaining = np.cumsum(travel[::-1])[::-1]
    previous = float(path[0, 2])
    if np.any(slack < 0) or abs(previous - floor) > remaining[0]:
        raise CommandRejectedError("SPEED_LIMIT", "Cannot land within the requested observation interval.")
    for i, step in enumerate(travel):
        left = remaining[i] - step
        lo = max(previous - step, floor - left)
        hi = min(previous + step, floor + left)
        previous = z[i] = max(lo, min(z[i], hi))
    return z


@dataclass
class CompiledTrajectory:
    """Compiled 50 Hz whole-body sparse5 trajectory ready for policy tracking."""

    fps: float
    sparse5_pos_W: np.ndarray  # (T, 6, 3) float32
    sparse5_quat_W: np.ndarray  # (T, 6, 4) float32 sign-continuous wxyz
    sparse5_pos_O: np.ndarray  # (T, 6, 3) float32
    sparse5_quat_O: np.ndarray  # (T, 6, 4) float32 sign-continuous wxyz
    palm_target_pos_W: dict[str, np.ndarray]  # {"left": (T,3), "right": (T,3)} float32
    palm_target_quat_W: dict[str, np.ndarray]  # {"left": (T,4), "right": (T,4)} float32
    finger_schedule: list[tuple[int, str, str]]  # [(frame_idx, side, grip_mode), ...]
    notes: dict[str, Any] = field(default_factory=dict)

    def control_intervals(self, stop_fraction: float | None = None) -> CompiledTrajectory:
        """Drop the initial sample. An explicit stop also ends policy lookahead.

        During a planned walking interruption, ease a raised ankle down to
        stance within the requested time. Keep the original horizontal track,
        palms and grip times. A sampling-only observation leaves motion intact.
        """
        if stop_fraction is not None and not 0 < stop_fraction < 1:
            raise ValueError("Observation fraction must be strictly between 0 and 1")
        total = len(self.sparse5_pos_W) - 1
        stop = total if stop_fraction is None else max(1, round(total * stop_fraction))
        if not 1 <= stop <= total:
            raise ValueError("Invalid trajectory cut")
        section = slice(1, stop + 1)

        po, qo = self.sparse5_pos_O[section], self.sparse5_quat_O[section]
        pw, qw = self.sparse5_pos_W[section], self.sparse5_quat_W[section]
        if stop < total and self.notes["num_footsteps"]:
            po, qo, pw, qw = po.copy(), qo.copy(), pw.copy(), qw.copy()
            count = min(stop, round(0.2 * self.fps) + 1)
            ramp = min_jerk(np.linspace(0, 1, count)) if count > 1 else np.ones(1)
            for foot in (4, 5):
                path = self.sparse5_pos_O[:, foot]
                floor = float(path[-1, 2])
                if path[stop, 2] <= floor + 0.001:
                    continue
                landing = stop + np.flatnonzero(path[stop:, 2] <= floor + 0.001)[0]
                # O and W differ by SE(2) only. Project once in the local frame.
                po[-count:, foot, 2] = pw[-count:, foot, 2] = _landing_heights(
                    path[stop - count:stop + 1], floor, ramp, self.notes["ankle_speed_limit_mps"] / self.fps
                )
                for q, quat in ((qo, self.sparse5_quat_O), (qw, self.sparse5_quat_W)):
                    q[-count:, foot] = quat_slerp_batch_wxyz(q[-count:, foot], quat[landing, foot], ramp)

        return replace(
            self,
            sparse5_pos_W=pw, sparse5_quat_W=qw,
            sparse5_pos_O=po, sparse5_quat_O=qo,
            palm_target_pos_W={k: v[section] for k, v in self.palm_target_pos_W.items()},
            palm_target_quat_W={k: v[section] for k, v in self.palm_target_quat_W.items()},
            finger_schedule=[(max(0, i - 1), side, grip) for i, side, grip in self.finger_schedule if i <= stop],
            notes={**self.notes, "planned_steps": total, "num_frames": stop},
        )


# ---------------------------------------------------------------------------
# Internal Trajectory Synthesis Helpers
# ---------------------------------------------------------------------------


def _g1_plus_sole_spacing(half_turn: float) -> float:
    # Project both sets of G1+ sole capsules onto the lateral axis halfway
    # between their headings. The toe extends 142 mm from the ankle.
    return 2 * (0.040 + 0.142 * abs(math.sin(half_turn)))


def _retreat_rise(start: OnlineStartState, cmd: Sparse5Command, carrying: bool) -> float:
    """How much of a short backward step coincides with straightening the torso."""
    move = cmd.base_move
    if (
        move is None
        or move.footsteps is not None
        or move.target_xy is None
        or abs(move.turn_deg) > 10.0
        or cmd.duration_s is None
        or cmd.torso_rpy_deg is None
        or any(hand.frame == "O" for hand in cmd.hands.values())
    ):
        return 0.0
    x, y = move.target_xy
    if x >= -0.08 or abs(y) > 0.06 or math.hypot(x, y) > 0.24:
        return 0.0
    w, qx, qy, qz = start.sparse5_quat_O[1]
    # Difference in sin(pitch) is independent of the initial heading.
    pitch = 2.0 * (w * qy - qx * qz)
    rise = pitch - max(0.0, math.sin(math.radians(cmd.torso_rpy_deg[1])))
    lean = (
        min_jerk((pitch - 0.09) / 0.12)
        * min_jerk((rise - 0.04) / 0.22)
        * min_jerk((1.35 - cmd.duration_s) / 0.55)
        * min_jerk(-x / 0.12)
    )
    if not carrying:
        return float(lean)
    dz = cmd.pelvis_z - start.sparse5_pos_O[0, 2]
    depth = (
        min_jerk((dz - 0.05) / 0.04)
        * min_jerk((-x - 0.11) / 0.05)
        * min_jerk((1.35 - cmd.duration_s) / 0.20)
        * min_jerk((rise - 0.01) / 0.05)
    )
    return float(max(lean, 0.75 * depth))


def _high_carry_crouch(start: OnlineStartState, cmd: Sparse5Command) -> bool:
    """A two-hand descent with no intermediate targets or explicit waypoint timing."""
    if (
        cmd.base_move is not None
        or cmd.ankles is not None
        or cmd.recover
        or cmd.arm_mode == "recover"
        or cmd.pelvis_z is None
        or cmd.pelvis_z >= min(0.70, start.sparse5_pos_O[0, 2] - 0.04)
        or cmd.wait_s >= 0.40
        or len(cmd.hands) != 2
    ):
        return False
    for hand in cmd.hands.values():
        if hand.frame != "O" or len(hand.waypoints) != 1:
            return False
        wp = hand.waypoints[0]
        if (
            wp.t_frac is not None
            or wp.duration_s is not None
            or wp.pos[2] <= cmd.pelvis_z + 0.04
            or not isinstance(wp.orientation, str)
            or wp.orientation != "inward"
        ):
            return False
    return True


def _plan_footsteps_O(
    start: OnlineStartState,
    base_move: BaseMoveSpec,
    prof: MorphologyProfile,
    nom: NominalPose,
    *,
    g1_plus_motion: bool = False,
    g1_plus_flow: bool = False,
    g1_plus_safety: bool | None = None,
    retreat_rise: float = 0.0,
    side_time_s: float | None = None,
    forward_time_s: float = 0.0,
) -> tuple[list[tuple[Side, np.ndarray, float]], float, float]:
    """Plan alternating footsteps in ``O`` and return ``(steps, path_len_m, abs_turn_rad)``."""
    if base_move.footsteps is not None:
        steps: list[tuple[Side, np.ndarray, float]] = [
            (fs.side, fs.xy.copy(), math.radians(fs.yaw_deg)) for fs in base_move.footsteps
        ]
        # Estimate path length and yaw change from foot midpoint progression
        cur_l = start.sparse5_pos_O[4, :2].copy()
        cur_r = start.sparse5_pos_O[5, :2].copy()
        cur_ly = yaw_from_quat_wxyz(start.sparse5_quat_O[4])
        cur_ry = yaw_from_quat_wxyz(start.sparse5_quat_O[5])
        prev_mid = 0.5 * (cur_l + cur_r)
        prev_yaw = 0.0
        path_len = 0.0
        turn_sum = 0.0
        for s_side, s_xy, s_yaw in steps:
            if s_side == "left":
                cur_l, cur_ly = s_xy, s_yaw
            else:
                cur_r, cur_ry = s_xy, s_yaw
            mid = 0.5 * (cur_l + cur_r)
            path_len += float(np.linalg.norm(mid - prev_mid))
            mid_yaw = cur_ry + 0.5 * _angle_diff(cur_ly, cur_ry)
            turn_sum += abs(_angle_diff(mid_yaw, prev_yaw))
            prev_mid = mid
            prev_yaw = mid_yaw
        return steps, path_len, turn_sum

    target_xy = np.zeros(2, dtype=np.float64) if base_move.target_xy is None else base_move.target_xy.copy()
    turn_rad = math.radians(base_move.turn_deg)
    dist = float(np.linalg.norm(target_xy))
    if dist < 1e-3 and abs(turn_rad) < 1e-3:
        return [], 0.0, 0.0

    widen = 0.015 if nom.half_stance_y < 0.095 else 0.0
    max_step_len = 0.22 * prof.height_m
    if g1_plus_flow and abs(target_xy[1]) > abs(target_xy[0]):
        max_step_len = 0.215  # lateral lead/trail pairs with a carried posture
    elif g1_plus_flow and target_xy[0] < 0:
        # Avoid compressing a third swing into a rapid rise and retreat.
        max_step_len = 0.19 + 0.05 * min(1.0, 2.0 * retreat_rise)
    max_step_yaw = math.radians(26.0)
    n_strides = max(1, int(math.ceil(dist / max_step_len)), int(math.ceil(abs(turn_rad) / max_step_yaw)))
    start_xy = start.sparse5_pos_O[0, :2].copy()
    stride_yaw = turn_rad / n_strides

    def first_landing_clear(swing: Side, margin: float) -> bool:
        landing = _nominal_foot_xy_from_pelvis(start_xy + target_xy / n_strides, stride_yaw, nom, swing, widen)
        support = 4 if swing == "right" else 5
        span = landing - start.sparse5_pos_O[support, :2]
        if swing == "right":
            span = -span
        stance = yaw_from_quat_wxyz(start.sparse5_quat_O[support])
        half_turn = 0.5 * _angle_diff(stride_yaw, stance)
        width = rot_z_2d(-(stance + half_turn), span)[1]
        return span[1] > 0 and width > _g1_plus_sole_spacing(half_turn) + margin

    lateral = abs(target_xy[1]) > 0.08 and abs(target_xy[1]) >= 0.5 * abs(target_xy[0])
    g1_plus_safety = (g1_plus_motion or g1_plus_flow) if g1_plus_safety is None else bool(g1_plus_safety)
    loaded: Side | None = None
    unloaded: Side | None = None
    straight = abs(target_xy[1]) <= 0.04 and abs(turn_rad) <= 0.12
    if g1_plus_safety and not lateral:
        # A mid-step stop can leave the pelvis directly over one foot.
        # Lifting it first forces a discontinuous shift across the bisector.
        left, right = start.sparse5_pos_O[4:, :2]
        axis = left - right
        offset = (start_xy - 0.5 * (left + right)) @ axis
        if abs(offset) > 0.35 * nom.half_stance_y * np.linalg.norm(axis):
            loaded = "left" if offset > 0 else "right"
            swing = "right" if offset > 0 else "left"
            if (n_strides == 1 or straight) and first_landing_clear(swing, 0.0):
                unloaded = swing

    # A short translation still needs the turn-in-place foot order. Move the
    # pivot between pairs so fine corrections survive a simultaneous turn.
    if dist < 0.04 and abs(turn_rad) > 1e-3:
        n_pairs = n_strides
        first_side: Side = unloaded or ("left" if turn_rad >= 0.0 else "right")
        second_side: Side = "right" if first_side == "left" else "left"
        steps = []
        for k in range(1, n_pairs + 1):
            y_k = turn_rad * (k / n_pairs)
            pivot_xy = start_xy + target_xy * (k / n_pairs) if g1_plus_safety else start_xy
            steps.append((first_side, _nominal_foot_xy_from_pelvis(pivot_xy, y_k, nom, first_side, widen=widen), y_k))
            steps.append((second_side, _nominal_foot_xy_from_pelvis(pivot_xy, y_k, nom, second_side, widen=widen), y_k))
        return steps, dist if g1_plus_safety else 0.0, abs(turn_rad)

    # General translation (+ optional turn)
    # Choose lead foot so legs never cross (lateral motion leads with outer foot)
    if unloaded:
        lead_side: Side = unloaded
    elif abs(float(target_xy[1])) > 0.04:
        lead_side = "left" if float(target_xy[1]) > 0.0 else "right"
    elif abs(turn_rad) > 0.12:
        lead_side = "left" if turn_rad > 0.0 else "right"
    elif g1_plus_flow and retreat_rise > 0.05 and dist > 0.14:
        lead_side = "left" if start.sparse5_pos_O[4, 0] >= start.sparse5_pos_O[5, 0] - 0.02 else "right"
    else:
        motion_dir = target_xy / max(dist, 1e-9)
        proj_l = float(np.dot(start.sparse5_pos_O[4, :2], motion_dir))
        proj_r = float(np.dot(start.sparse5_pos_O[5, :2], motion_dir))
        lead_side = "left" if proj_l <= proj_r else "right"
        if g1_plus_motion and not g1_plus_flow and abs(proj_l - proj_r) < 0.005:
            # Settling and encoder noise can flip a straight walk's first
            # swing, changing the torso pose at a mid-step camera exposure.
            lead_side = "right" if motion_dir[0] > 0 else "left"
    if (
        g1_plus_flow
        and forward_time_s >= 2.0
        and n_strides == 2
        and abs(turn_rad) < max_step_yaw
        and abs(target_xy[1]) < 0.30 * target_xy[0]
    ):
        trailing: Side = "right" if lead_side == "left" else "left"
        foot = start.sparse5_pos_O[5 if trailing == "right" else 4, :2]
        goal = _nominal_foot_xy_from_pelvis(start_xy + target_xy, turn_rad, nom, trailing, widen=widen)
        leg = nom.z0 - np.mean(nom.pos[4:, 2])
        lead = start.sparse5_pos_O[4 if lead_side == "left" else 5, :2]
        outside = turn_rad > 0.0 if trailing == "right" else turn_rad < 0.0
        limit = 0.70
        if (outside or forward_time_s >= 2.4) and dist > 0.60 * leg and foot[0] < lead[0] + 0.035:
            limit = max(0.63, limit - 0.22 * abs(turn_rad))
        if np.linalg.norm(goal - foot) > limit * leg:
            n_strides = 3
            stride_yaw = turn_rad / n_strides
    if (
        g1_plus_flow
        and unloaded is None
        and loaded != "left"
        and forward_time_s
        and n_strides >= 3
        and abs(turn_rad) < max_step_yaw
    ):
        x, y = target_xy
        feet = start.sparse5_pos_O[4:6, :2] - start.sparse5_pos_O[0, :2]
        if (
            abs(y) <= 0.05 * n_strides
            and abs(y) < 0.30 * x
            and abs(feet[0, 0] - feet[1, 0]) <= 0.04
            and abs(feet[:, 0].mean()) < 0.04
            and feet[0, 1] > 0.06
            and feet[1, 1] < -0.06
        ):
            lead_side = "left"
    trail_side: Side = "right" if lead_side == "left" else "left"

    steps = []
    if g1_plus_flow and lateral and side_time_s is not None:
        pairs = math.floor(side_time_s / 0.75 + (0.0 if dist <= 0.56 else 0.5))
        n_strides = max(2, math.ceil(dist / 0.35), min(pairs, math.floor(dist / 0.14 + 0.30)))
        extra = 0.0
        if n_strides >= 3:
            capacity = min(0.35 * n_strides, 0.42 * side_time_s)
            extra = max(0.0, min(0.30 / (n_strides - 1), capacity / dist - 1.0))
        for k in range(1, n_strides + 1):
            frac = k / n_strides
            if k < n_strides:
                frac *= 1.0 + extra
            c_k = start_xy + frac * target_xy
            y_k = frac * turn_rad
            steps.append((lead_side, _nominal_foot_xy_from_pelvis(c_k, y_k, nom, lead_side, widen=widen), y_k))
            steps.append((trail_side, _nominal_foot_xy_from_pelvis(c_k, y_k, nom, trail_side, widen=widen), y_k))
        return steps, dist, abs(turn_rad)
    check_spacing = g1_plus_safety and n_strides > 1
    if check_spacing:
        # A translation along O.x can become a sidestep partway through a turn.
        # Keep 15 mm beyond the projected sole spacing for tracking error.
        half = stride_yaw / 2
        room = 2 * nom.half_stance_y * math.cos(half) - _g1_plus_sole_spacing(half) - 0.015
        shifts = [
            (math.cos(a) * target_xy[1] - math.sin(a) * target_xy[0]) / n_strides
            for a in ((k + 0.5) * stride_yaw for k in range(n_strides))
        ]
        # If only the last interval needs a specific lead foot, work
        # backwards to start on the correct side. This avoids a closing
        # step in the middle of a turn. With only two strides, removing
        # that step can double the distance of the trailing foot's swing.
        if (n_strides >= 3 and not lateral and unloaded is None
                and abs(shifts[-1]) > room >= max(map(abs, shifts[:-1]))):
            left_last = shifts[-1] > 0
            left_first = left_last if n_strides % 2 else not left_last
            if left_first != (lead_side == "left") and trail_side != loaded:
                # At a restart, advancing a foot already well ahead leaves
                # the other foot too far behind for the second swing.
                span = start.sparse5_pos_O[4, :2] - start.sparse5_pos_O[5, :2]
                advance = (span if left_first else -span) @ target_xy
                if advance <= nom.half_stance_y * dist and first_landing_clear(trail_side, 0.015):
                    lead_side, trail_side = trail_side, lead_side
    for i in range(n_strides):
        if check_spacing:
            shift = shifts[i]
            if (shift if lead_side == "left" else -shift) < -room:
                # Bring the trailing foot alongside before advancing the outer
                # foot. Lateral pairs already ended in double support.
                if i and not lateral:
                    center = start_xy + (i / n_strides) * target_xy
                    yaw = (i / n_strides) * turn_rad
                    xy = _nominal_foot_xy_from_pelvis(center, yaw, nom, lead_side, widen)
                    steps.append((lead_side, xy, yaw))
                lead_side, trail_side = trail_side, lead_side
        frac = (i + 1) / n_strides
        c_k = start_xy + frac * target_xy
        y_k = frac * turn_rad
        steps.append((lead_side, _nominal_foot_xy_from_pelvis(c_k, y_k, nom, lead_side, widen), y_k))
        if lateral or i == n_strides - 1:
            steps.append((trail_side, _nominal_foot_xy_from_pelvis(c_k, y_k, nom, trail_side, widen), y_k))
        else:
            lead_side, trail_side = trail_side, lead_side

    return steps, dist, abs(turn_rad)


def _resample_chunk(
    pos: np.ndarray,
    quat: np.ndarray,
    left_stance: np.ndarray,
    right_stance: np.ndarray,
    target_frames: int,
    ease_in: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample ``(N_src, 6, 3/4)`` trajectory to ``target_frames`` via linear pos + SLERP quat."""
    n_src = pos.shape[0]
    if n_src == target_frames and not ease_in:
        return pos, quat, left_stance, right_stance
    idx_f = np.linspace(0.0, float(n_src - 1), target_frames)
    if ease_in:
        idx_f *= 1 - ease_in * (1 - idx_f / (n_src - 1))
    i0 = np.floor(idx_f).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    alpha = idx_f - i0

    pos_out = (1.0 - alpha)[:, None, None] * pos[i0] + alpha[:, None, None] * pos[i1]
    quat_out = quat_slerp_batch_wxyz(quat[i0], quat[i1], np.broadcast_to(alpha[:, None], (target_frames, 6)))
    quat_out = quat_continuity_wxyz(quat_out)
    near_i = np.rint(idx_f).astype(np.int64)
    return pos_out, quat_out, left_stance[near_i].copy(), right_stance[near_i].copy()


def _resolve_knot_times(
    p0: np.ndarray,
    q0: np.ndarray,
    pts: list[np.ndarray],
    quats: list[np.ndarray],
    t_fracs: list[float | None],
    durations: list[float | None],
    motion_dur_s: float,
    *,
    stretch_explicit_durations: bool = False,
) -> np.ndarray:
    """Resolve strictly increasing knot times ``[0.0, t_1, ..., t_M]`` inside ``[0, motion_dur_s]``."""
    m = len(pts)
    if m == 0:
        return np.array([0.0], dtype=np.float64)

    # Case 1: explicit per-segment durations
    if any(d is not None for d in durations):
        seg_durs = [float(d) if d is not None else 0.5 for d in durations]
        cum = np.cumsum(seg_durs)
        total = float(cum[-1])
        # Scale proportionally if total exceeds motion_dur_s OR when auto_slow stretches the command
        if stretch_explicit_durations or total > motion_dur_s + 1e-6:
            scale = motion_dur_s / max(total, 1e-9)
        else:
            scale = 1.0
        return np.concatenate([[0.0], cum * scale])

    # Segment arc-length weights (linear + angular contribution)
    all_p = [p0, *pts]
    all_q = [q0, *quats]
    weights = np.zeros(m, dtype=np.float64)
    for k in range(m):
        dp = float(np.linalg.norm(all_p[k + 1] - all_p[k]))
        dq = float(quat_angle_rad(all_q[k], all_q[k + 1]))
        weights[k] = max(dp + 0.15 * dq, 0.05)

    # Case 2: all or partial t_frac
    knots = np.full(m + 1, np.nan, dtype=np.float64)
    knots[0] = 0.0
    for k, tf in enumerate(t_fracs, start=1):
        if tf is not None:
            knots[k] = float(tf) * motion_dur_s
    if np.isnan(knots[-1]):
        knots[-1] = motion_dur_s

    # Fill any interior NaN knots proportionally by arc-length weight between anchored neighbors
    k = 1
    while k < m:
        if np.isnan(knots[k]):
            start_idx = k - 1
            end_idx = k
            while end_idx <= m and np.isnan(knots[end_idx]):
                end_idx += 1
            t_start = float(knots[start_idx])
            t_end = float(knots[end_idx])
            sub_w = weights[start_idx:end_idx]
            cum_w = np.cumsum(sub_w)
            tot_w = float(cum_w[-1])
            for j in range(start_idx + 1, end_idx):
                knots[j] = t_start + (t_end - t_start) * float(cum_w[j - start_idx - 1]) / max(tot_w, 1e-9)
            k = end_idx
        else:
            k += 1

    return knots


def _interpolate_pose_waypoints(
    times: np.ndarray,
    p0: np.ndarray,
    q0: np.ndarray,
    pts: list[np.ndarray],
    quats: list[np.ndarray],
    knots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate C^2 position + SLERP orientation through ``(knots, [p0,*pts], [q0,*quats])``."""
    n_t = len(times)
    m = len(pts)
    if m == 0:
        return (
            np.broadcast_to(p0, (n_t, 3)).copy(),
            np.broadcast_to(quat_normalize_wxyz(q0), (n_t, 4)).copy(),
        )

    all_p = np.stack([p0, *pts], axis=0)  # (M+1, 3)
    all_q = [quat_normalize_wxyz(q0), *[quat_normalize_wxyz(q) for q in quats]]

    pos_out = np.empty((n_t, 3), dtype=np.float64)
    quat_out = np.empty((n_t, 4), dtype=np.float64)

    t_end = float(knots[-1])
    active_mask = times <= t_end + 1e-9
    t_act = np.clip(times[active_mask], 0.0, t_end)

    # Position interpolation: exact C^2 quintic Hermite (single waypoint = exact min_jerk)
    if m == 1:
        s = min_jerk(t_act / max(t_end, 1e-9))
        pos_out[active_mask] = all_p[0][None, :] + s[:, None] * (all_p[1] - all_p[0])[None, :]
    else:
        # Compute overshoot-free C^2 quintic Hermite tangents (zero vel & acc at endpoints)
        vels = np.zeros_like(all_p)
        for k in range(1, m):
            dt_prev = max(float(knots[k] - knots[k - 1]), 1e-6)
            dt_next = max(float(knots[k + 1] - knots[k]), 1e-6)
            v_prev = (all_p[k] - all_p[k - 1]) / dt_prev
            v_next = (all_p[k + 1] - all_p[k]) / dt_next
            if float(np.dot(v_prev, v_next)) <= 0.0:
                vels[k] = 0.0
            else:
                v_avg = 0.5 * (v_prev + v_next)
                n_avg = float(np.linalg.norm(v_avg))
                n_lim = min(float(np.linalg.norm(v_prev)), float(np.linalg.norm(v_next)))
                if n_avg > n_lim and n_avg > 1e-12:
                    v_avg = v_avg * (n_lim / n_avg)
                vels[k] = v_avg
        pos_out[active_mask] = quintic_hermite(knots, all_p, vels)(t_act)

    if not np.all(active_mask):
        pos_out[~active_mask] = all_p[-1][None, :]

    # Orientation interpolation: piecewise min_jerk SLERP across segments
    quat_out[:] = all_q[-1][None, :]
    for k in range(m):
        tk0, tk1 = float(knots[k]), float(knots[k + 1])
        seg_mask = (times >= tk0 - 1e-9) & (times <= tk1 + 1e-9)
        if not np.any(seg_mask):
            continue
        tau = (times[seg_mask] - tk0) / max(tk1 - tk0, 1e-9)
        s = min_jerk(tau)
        quat_out[seg_mask] = quat_slerp_wxyz(all_q[k], all_q[k + 1], s)

    # Guarantee exact t=0 values (immune to polynomial floating-point noise)
    pos_out[0] = p0
    quat_out[0] = quat_normalize_wxyz(q0)
    quat_out = quat_continuity_wxyz(quat_out)
    return pos_out, quat_out


def _foot_release_envelope(stance: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Return smooth 0->1 ramp that stays 0 until a foot first lifts off (0 everywhere if never swings)."""
    n_t = len(stance)
    swing_idx = np.flatnonzero(~stance)
    if len(swing_idx) == 0:
        return np.zeros(n_t, dtype=np.float64)
    first_lift = int(swing_idx[0])
    # Ramp smoothly over the first swing interval
    t0 = float(times[first_lift])
    # Find end of first contiguous swing
    end_idx = first_lift
    while end_idx + 1 < n_t and not stance[end_idx + 1]:
        end_idx += 1
    t1 = float(times[max(end_idx, first_lift + 1)]) if end_idx > first_lift else (t0 + 0.1)
    env = np.zeros(n_t, dtype=np.float64)
    m = times >= t0
    env[m] = min_jerk((times[m] - t0) / max(t1 - t0, 1e-6))
    return env


def _estimate_initial_duration(
    start: OnlineStartState,
    cmd: Sparse5Command,
    prof: MorphologyProfile,
    nom: NominalPose,
    base_nat_dur_s: float,
    base_path_len_m: float,
    base_turn_rad: float,
    max_wrist_speed_mps: float,
    max_base_speed_mps: float,
) -> float:
    """Estimate a comfortable motion duration when ``cmd.duration_s is None``."""
    est = 0.6
    if base_nat_dur_s > 0.0:
        est = max(est, base_nat_dur_s)
    if base_path_len_m > 0.0:
        est = max(est, base_path_len_m / max(0.75 * max_base_speed_mps, 1e-3))
    if base_turn_rad > 0.0:
        est = max(est, base_turn_rad / 1.2)

    if cmd.pelvis_z is not None:
        dz = abs(float(cmd.pelvis_z) - float(start.sparse5_pos_O[0, 2]))
        est = max(est, 1.9 * dz / 0.35)

    if cmd.torso_rpy_deg is not None:
        q_tgt = quat_mul_wxyz(quat_from_euler_xyz(np.radians(cmd.torso_rpy_deg)), nom.quat[1])
        ang = float(quat_angle_rad(start.sparse5_quat_O[1], q_tgt))
        est = max(est, 1.9 * ang / 1.4)

    for side, hcmd in cmd.hands.items():
        w_idx = 2 if side == "left" else 3
        if hcmd.home:
            lw_rel, rw_rel = _default_wrist_rel_pelvis(nom)
            w_nom = lw_rel if side == "left" else rw_rel
            w_cur = start.sparse5_pos_O[w_idx] - start.sparse5_pos_O[0]
            dist = float(np.linalg.norm(w_nom - w_cur))
            ang = float(quat_angle_rad(start.sparse5_quat_O[w_idx], nom.quat[w_idx]))
            est = max(est, 1.95 * dist / (0.65 * max_wrist_speed_mps), 1.95 * ang / 2.2)
        elif hcmd.waypoints:
            if any(wp.duration_s is not None for wp in hcmd.waypoints):
                est = max(est, sum(float(wp.duration_s or 0.5) for wp in hcmd.waypoints))
            else:
                p0_O, q0_O = start.palm_pose_O(side)
                p_prev = p0_O if hcmd.frame == "O" else (p0_O - start.sparse5_pos_O[0])
                q_prev = q0_O
                tot_dist = 0.0
                tot_ang = 0.0
                for wp in hcmd.waypoints:
                    q_cur = resolve_palm_orientation(wp.orientation, side, default_quat=q_prev)
                    tot_dist += float(np.linalg.norm(wp.pos - p_prev))
                    tot_ang += float(quat_angle_rad(q_prev, q_cur))
                    p_prev, q_prev = wp.pos, q_cur
                est = max(est, 1.95 * tot_dist / (0.65 * max_wrist_speed_mps), 1.95 * tot_ang / 2.2)

    if cmd.ankles is not None:
        for side, wps in cmd.ankles.items():
            a_idx = 4 if side == "left" else 5
            if any(wp.duration_s is not None for wp in wps):
                est = max(est, sum(float(wp.duration_s or 0.5) for wp in wps))
            else:
                p_prev = start.sparse5_pos_O[a_idx]
                tot_dist = 0.0
                for wp in wps:
                    tot_dist += float(np.linalg.norm(wp.pos - p_prev))
                    p_prev = wp.pos
                est = max(est, 1.95 * tot_dist / 0.7)

    return float(max(0.4, est))


# ---------------------------------------------------------------------------
# Core Single-Pass Synthesis (at fixed motion_dur_s)
# ---------------------------------------------------------------------------


def _g1_com_x(pos: np.ndarray, torso_quat: np.ndarray) -> np.ndarray:
    """Quasi-static G1 COM in O. All distances are in metres.

    Least-squares fit to MuJoCo pelvis subtree_com over bilateral knee bends
    (0..0.5 rad beyond nominal), hip offsets, 0..30 deg waist pitch and
    independent shoulder reaches. Average the bare and Dex3 fits since
    virtual palm transforms do not identify the actual hand mass.
    """
    pelvis = pos[:, 0, 0]
    w, x, y, z = torso_quat.T
    sin_pitch = 2.0 * (w * y - x * z)
    return (
        pelvis
        + 0.0222
        + 0.066 * sin_pitch
        + 0.060 * (pos[:, 2, 0] + pos[:, 3, 0] - 2 * pelvis)
        + 0.188 * (pos[:, 4:6, 0].mean(axis=1) - pelvis)
        + 0.186 * (0.76 - pos[:, 0, 2])
    )


def _g1_hip_shift(pos: np.ndarray, quat: np.ndarray, ramp: np.ndarray, *, bilateral_profile=None) -> np.ndarray:
    # Distal capsule centre lines at sole contact (ankle frame). The central
    # capsule ends at x=.039+.093, z=-.025. Its .010 radius extends downward
    # to the floor, not another .010 forward at the contact plane.
    yaw = _yaw_from_quat_batch(quat[0, 4:6])
    if bilateral_profile is not None:
        # Leave the narrow 32 mm toe section clear for load changes.
        support = pos[0, 4:6, 0].mean() + 0.132 * np.cos(yaw).mean() - 0.032
    else:
        tips = np.array([[0.132, 0], [0.130, 0.010], [0.123, 0.018], [0.100, 0.027]])
        toe_x = np.cos(yaw)[:, None] * tips[:, 0] + np.abs(np.sin(yaw))[:, None] * tips[:, 1]
        support = np.max(pos[0, 4:6, 0] + toe_x.max(axis=1)) - 0.020
    excess = _g1_com_x(pos, quat[:, 1]).max() - support
    # Only the pelvis and torso translate. The ankle and wrist terms in
    # the fitted estimator reduce COM translation per metre of hip travel.
    dx = ramp * np.clip(-excess / (1.0 - 0.188 - 2 * 0.060), -0.06, 0.0)
    if bilateral_profile is not None and excess > 0:
        # Limit the whole ramp to the remaining horizontal reach. This
        # preserves smooth motion and leaves both world waypoints intact.
        reach = bilateral_profile.arm_reach_m
        scale = 1.0
        for i, side in enumerate(("left", "right"), 2):
            offset = _shoulder_offset_in_torso(bilateral_profile, side)
            arm = pos[:, i] - pos[:, 1] - quat_rotate_vec(quat[:, 1], offset)
            room = np.sqrt(np.maximum(0, reach**2 - (arm[:, 1:] ** 2).sum(axis=1))) - arm[:, 0]
            scale = min(scale, (room / np.maximum(-dx, 1e-8)).min())
        dx *= max(0.0, scale)
    return dx


def _shape_open_approach(pos, times, knots, origin, pts, hand: HandCommand, side: Side):
    """Keep extended fingers clear between knots without moving a waypoint.

    The C² bump vanishes with its first two derivatives at both ends.
    All subsequent reach and speed checks still apply to the shaped path.
    """
    if hand.grip_at == "end" and hand.grip not in (None, "open"):
        # Lift the fingertips before reaching forward past an edge.
        dx, _, dz = pts[0] - origin
        back = min(0.30 * dx, 0.25 * dz, 0.04)
        if back > 0.0:
            phase = np.minimum(times / knots[1], 1.0)
            arc = (4.0 * phase * (1.0 - phase)) ** 3
            pos[:, 0] -= back * arc
            pos[:, 2] += min(0.15 * dz, 0.75 * back) * arc
    elif hand.grip == "open" and len(pts) > 1:
        # A forward tangent can carry the thumb past the target while
        # descending inward. Ease back only on an overshooting final segment.
        dx, dy, dz = pts[-1] - pts[-2]
        inward = dy if side == "right" else -dy
        back = min(dx, 0.25 * inward, -0.10 * dz, 0.020)
        if back > 0.0:
            phase = np.clip((times - knots[-2]) / (knots[-1] - knots[-2]), 0., 1.)
            inside = (phase > 0.) & (phase < 1.)
            x = pos[:, 0]
            if np.any(inside & (x > pts[-1][0] + 1e-6)):
                arc = (4.0 * phase * (1.0 - phase)) ** 3
                # A single scale keeps the curve smooth and the hand no
                # farther back than the preceding waypoint.
                room = np.min((x[inside] - pts[-2][0]) / arc[inside])
                x -= max(0., min(back, room)) * arc


def _synthesize_motion_pass(
    start: OnlineStartState,
    cmd: Sparse5Command,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    motion_dur_s: float,
    steps: list[tuple[Side, np.ndarray, float]],
    base_chunk_nat: Locomotion | None,
    *,
    stretch_explicit_durations: bool = False,
    enable_com_balance: bool = False,
    g1_plus_motion: bool = False,
    g1_plus_flow: bool = False,
    g1_plus_flow_stance: bool = False,
    advance_crouch: bool = False,
) -> tuple[
    np.ndarray,  # s5_pos_O (N, 6, 3)
    np.ndarray,  # s5_quat_O (N, 6, 4)
    dict[Side, np.ndarray],  # palm_pos_O
    dict[Side, np.ndarray],  # palm_quat_O
    dict[Side, list[tuple[int, float, np.ndarray]]],  # commanded wrist waypoints: (wp_idx, t_k, wrist_pos_O)
    dict[Side, str],  # arm intents
    float,  # motion duration needed to resolve short segments on the next pass
]:
    n_frames = max(2, int(round(motion_dur_s * fps)) + 1)
    times = np.linspace(0.0, motion_dur_s, n_frames)
    u = times / max(motion_dur_s, 1e-9)
    if advance_crouch:
        u = u + 0.30 * min_jerk((0.40 - cmd.wait_s) / 0.20) * u * (1.0 - u)
        times = u * motion_dur_s
    s_u = min_jerk(u)

    # A round trip between two control samples would measure zero speed.
    # On a retimed pass both fractional and explicit knots span the motion.
    # Use the final knot here so unused time after a short move counts too.
    sampling_min_s = 0.0

    def interpolate(p0, q0, pts, quats, knots):
        nonlocal sampling_min_s
        gap = float(np.diff(knots).min())
        if not math.isfinite(gap) or gap <= 0:
            raise CommandRejectedError("INVALID_SCHEMA", "Waypoint times must be finite and strictly increasing.")
        if gap < times[1] - 1e-9:
            intervals = float(knots[-1]) / gap
            if not math.isfinite(intervals):
                raise CommandRejectedError("SPEED_LIMIT", "Waypoint intervals are too short to sample.")
            sampling_min_s = max(sampling_min_s, math.ceil(intervals - 1e-9) / fps)
        return _interpolate_pose_waypoints(times, p0, q0, pts, quats, knots)

    z_start = float(start.sparse5_pos_O[0, 2])
    z_target = float(cmd.pelvis_z) if cmd.pelvis_z is not None else z_start
    recover = cmd.recover or cmd.arm_mode == "recover"

    # --- 1. Pelvis & Ankles (Locomotion vs Stationary / Direct Ankle Override) ---
    base_active = base_chunk_nat is not None and len(steps) > 0
    if base_active:
        # Rise into support before accelerating a one-stride retreat. Warp
        # the phase, not the clock. Explicit steps and flat walks keep their
        # timing, and the usual speed checks still apply to every sample.
        rise = 0.0
        if g1_plus_motion and not g1_plus_flow and len(steps) == 2 and cmd.base_move.footsteps is None:
            path = base_chunk_nat.sparse5_pos[:, 0, :2]
            dx, dy = path[-1] - path[0]
            if dx < -abs(dy):
                rise = min_jerk((z_target - z_start) / 0.06)
        if rise:
            s_u = min_jerk(u / (1 - 0.35 * rise))
        pos_raw, quat_raw, l_st, r_st = _resample_chunk(
            base_chunk_nat.sparse5_pos,
            base_chunk_nat.sparse5_quat,
            base_chunk_nat.left_stance,
            base_chunk_nat.right_stance,
            n_frames,
            ease_in=0.45 * rise,
        )
        # Pelvis XY exact from synthesize_locomotion (pos_raw[0, 0, :2] == start.sparse5_pos_O[0, :2])
        pel_pos = np.empty((n_frames, 3), dtype=np.float64)
        pel_pos[:, :2] = pos_raw[:, 0, :2]
        heading_raw = _yaw_from_quat_batch(quat_raw[:, 0])
        if g1_plus_flow and cmd.base_move.footsteps is None:
            dx, dy = pel_pos[-1, :2] - pel_pos[0, :2]
            forward = min_jerk(abs(dx) / max(0.001, abs(dy)))
            gain = 0.35 if dx > 0 else 0.25
            strength = (
                0.25 * min_jerk((abs(dy) - 0.4) / 0.4) * (1.0 - forward)
                + gain * min_jerk(abs(dx) / 0.2) * forward
            )
            if strength > 0.0:
                ticks = np.arange(n_frames)
                ramp = min_jerk(np.minimum(ticks, n_frames - 1 - ticks) / (0.25 * fps))
                lateral_vec = np.column_stack((-np.sin(heading_raw), np.cos(heading_raw)))
                offset = pos_raw[:, 4:6, :2].mean(axis=1) - pel_pos[:, :2]
                pel_pos[:, :2] += (strength * ramp * (lateral_vec * offset).sum(axis=1))[:, None] * lateral_vec
                _support_guard(pel_pos[:, :2], pos_raw[:, 4:6, :2], np.column_stack((l_st, r_st)))
        pel_pos[0, :2] = start.sparse5_pos_O[0, :2]

        if g1_plus_motion and not g1_plus_flow:
            # Reduce excess G1 sway on forward walks and long sidesteps.
            # Preserve the full weight transfer for retreats and short shuffles.
            # Blend before composing hand paths so explicit O targets stay fixed.
            dx, dy = pel_pos[-1, :2] - pel_pos[0, :2]
            lateral = min_jerk((abs(dy) - abs(dx)) / nom.half_stance_y)
            slide = min_jerk((abs(dy) - 0.4) / 0.4)
            forward = min_jerk(dx / (2 * nom.half_stance_y))
            weight = 0.25 * (lateral * slide + (1 - lateral) * forward)
            if weight:
                ramp = min_jerk(np.minimum(times, motion_dur_s - times) / 0.25)
                mid_y = pos_raw[:, 4:6, 1].mean(axis=1)
                pel_pos[:, 1] += weight * ramp * (mid_y - pel_pos[:, 1])
                _support_guard(pel_pos[:, :2], pos_raw[:, 4:6, :2], np.column_stack((l_st, r_st)))

            # A replan may have to lift the loaded foot to avoid crossing.
            # Spread that transfer over initial double support instead of
            # jumping across the feet's bisector at the first swing sample.
            if cmd.base_move.footsteps is None:
                left, right = start.sparse5_pos_O[4:, :2]
                axis = left - right if steps[0][0] == "left" else right - left
                offset = (pel_pos[0, :2] - 0.5 * (left + right)) @ axis
                if offset > 0.2 * nom.half_stance_y * np.linalg.norm(axis):
                    first = int(np.argmax(l_st != r_st))
                    if first > 1:
                        f = np.arange(1, first) / first
                        blend = 0.8 * f + 0.2 * f * f * (3 - 2 * f)
                        delta = pel_pos[first, :2] - pel_pos[0, :2]
                        pel_pos[1:first, :2] = pel_pos[0, :2] + blend[:, None] * delta

        # Pelvis Z: smooth transition z_start -> z_target + zero-boundary knee-compliance drop
        walk_dz = pos_raw[:, 0, 2] - nom.z0
        walk_dz_cont = walk_dz - (1.0 - s_u) * walk_dz[0] - s_u * walk_dz[-1]
        pel_pos[:, 2] = z_start + s_u * (z_target - z_start) + walk_dz_cont
        pel_pos[0, 2] = z_start

        # Pelvis yaw from chunk; smoothly decay any measured initial roll/pitch to nom.quat[0]
        yaw_arr = np.unwrap(_yaw_from_quat_batch(quat_raw[:, 0]))
        yaw_arr -= yaw_arr[0]  # exact 0.0 at t=0
        t_level = min(0.4, motion_dur_s)
        s_level = min_jerk(np.clip(times / max(t_level, 1e-6), 0.0, 1.0))
        q_pel_rp = quat_slerp_wxyz(start.sparse5_quat_O[0], nom.quat[0], s_level)
        pel_quat = quat_mul_wxyz(quat_from_yaw(yaw_arr), q_pel_rp)
        pel_quat[0] = start.sparse5_quat_O[0]

        # Left/Right ankles: exact t=0 match, smoothly blending initial Z/ori perturbation only once foot swings
        s_l = _foot_release_envelope(l_st, times)
        s_r = _foot_release_envelope(r_st, times)
        lf_pos = pos_raw[:, 4].copy()
        rf_pos = pos_raw[:, 5].copy()
        lf_pos[:, 2] = pos_raw[:, 4, 2] + (1.0 - s_l) * (float(start.sparse5_pos_O[4, 2]) - float(pos_raw[0, 4, 2]))
        rf_pos[:, 2] = pos_raw[:, 5, 2] + (1.0 - s_r) * (float(start.sparse5_pos_O[5, 2]) - float(pos_raw[0, 5, 2]))
        lf_pos[0] = start.sparse5_pos_O[4]
        rf_pos[0] = start.sparse5_pos_O[5]

        q_err_l0 = quat_mul_wxyz(quat_conj_wxyz(quat_raw[0, 4]), start.sparse5_quat_O[4])
        q_err_r0 = quat_mul_wxyz(quat_conj_wxyz(quat_raw[0, 5]), start.sparse5_quat_O[5])
        lf_quat = quat_mul_wxyz(quat_raw[:, 4], quat_slerp_wxyz(q_err_l0, _IDENT_QUAT, s_l))
        rf_quat = quat_mul_wxyz(quat_raw[:, 5], quat_slerp_wxyz(q_err_r0, _IDENT_QUAT, s_r))
        lf_quat[0] = start.sparse5_quat_O[4]
        rf_quat[0] = start.sparse5_quat_O[5]
    else:
        # Stationary base
        yaw_arr = np.zeros(n_frames, dtype=np.float64)
        pel_pos = np.empty((n_frames, 3), dtype=np.float64)
        pel_pos[:, :2] = start.sparse5_pos_O[0, :2][None, :]
        pel_pos[:, 2] = z_start + s_u * (z_target - z_start)
        pel_pos[0] = start.sparse5_pos_O[0]
        flow_stance = (g1_plus_flow or g1_plus_flow_stance) and cmd.base_move is None and cmd.ankles is None
        if cmd.pelvis_z is not None or cmd.torso_rpy_deg is not None or (flow_stance and recover):
            pelvis_goal = nom.quat[0]
            if (
                flow_stance
                and cmd.pelvis_z is not None
                and z_target < 0.63
                and cmd.torso_rpy_deg is not None
                and cmd.torso_rpy_deg[1] > 0
                and len(cmd.hands) == 1
            ):
                side_k, hand_k = next(iter(cmd.hands.items()))
                other_k = 3 if side_k == "left" else 2
                offset_k = start.sparse5_pos_O[other_k] - start.sparse5_pos_O[0]
                resting_k = np.linalg.norm(offset_k - (nom.pos[other_k] - nom.pos[0])) <= 0.20
                if resting_k and hand_k.frame == "O" and hand_k.waypoints:
                    depth_k = min_jerk((0.63 - z_target) / 0.06)
                    pitch_k = depth_k * min(12.0, 0.5 * cmd.torso_rpy_deg[1])
                    pelvis_goal = quat_mul_wxyz(quat_from_euler_xyz([0.0, math.radians(pitch_k), 0.0]), pelvis_goal)
            pel_quat = quat_slerp_wxyz(start.sparse5_quat_O[0], pelvis_goal, s_u)
        else:
            pel_quat = np.broadcast_to(start.sparse5_quat_O[0], (n_frames, 4)).copy()
        pel_quat[0] = start.sparse5_quat_O[0]

        # Ankles: hold start unless overridden in cmd.ankles
        lf_pos = np.broadcast_to(start.sparse5_pos_O[4], (n_frames, 3)).copy()
        rf_pos = np.broadcast_to(start.sparse5_pos_O[5], (n_frames, 3)).copy()
        lf_quat = np.broadcast_to(start.sparse5_quat_O[4], (n_frames, 4)).copy()
        rf_quat = np.broadcast_to(start.sparse5_quat_O[5], (n_frames, 4)).copy()

        if flow_stance and any(hand.home for hand in cmd.hands.values()):
            for i_f, q_f in enumerate((lf_quat, rf_quat), 4):
                if abs(start.sparse5_pos_O[i_f, 2] - nom.pos[i_f, 2]) > 0.03:
                    continue
                level_f = quat_from_yaw(yaw_from_quat_wxyz(q_f[0]))
                q_f[:] = quat_slerp_wxyz(q_f[0], level_f, s_u)

        if cmd.ankles is not None:
            for side, wps in cmd.ankles.items():
                a_idx = 4 if side == "left" else 5
                a_p0 = start.sparse5_pos_O[a_idx]
                a_q0 = start.sparse5_quat_O[a_idx]
                pts = [wp.pos for wp in wps]
                quats: list[np.ndarray] = []
                q_prev = a_q0
                for wp in wps:
                    if wp.quat_wxyz is not None:
                        q_cur = quat_normalize_wxyz(wp.quat_wxyz)
                    elif wp.rpy_deg is not None:
                        q_cur = quat_normalize_wxyz(quat_mul_wxyz(quat_from_euler_xyz(np.radians(wp.rpy_deg)), nom.quat[a_idx]))
                    else:
                        q_cur = q_prev
                    quats.append(q_cur)
                    q_prev = q_cur
                knots = _resolve_knot_times(
                    a_p0,
                    a_q0,
                    pts,
                    quats,
                    [wp.t_frac for wp in wps],
                    [wp.duration_s for wp in wps],
                    motion_dur_s,
                    stretch_explicit_durations=stretch_explicit_durations,
                )
                ap, aq = interpolate(a_p0, a_q0, pts, quats, knots)
                if side == "left":
                    lf_pos, lf_quat = ap, aq
                else:
                    rf_pos, rf_quat = ap, aq

    intents = {
        side: resolve_arm_intent(
            cmd.arm_mode,
            recover,
            cmd.hands.get(side),
            start.sparse5_pos_O[i] - start.sparse5_pos_O[0],
            nom.pos[i] - nom.pos[0],
            prof.arm_reach_m,
            pel_pos[-1, 0] - pel_pos[0, 0] if base_active else None,
            pel_pos[-1, 1] - pel_pos[0, 1] if base_active else 0.0,
        )
        for side, i in (("left", 2), ("right", 3))
    }

    # --- 2. Torso (Synchronized with Pelvis Position & Heading) ---
    torso_rel_0 = start.sparse5_pos_O[1] - start.sparse5_pos_O[0]
    torso_q_rel_0 = start.sparse5_quat_O[1]
    if cmd.torso_rpy_deg is not None or recover:
        torso_rel_tgt = _default_torso_rel_pelvis(nom)
        torso_rel = (1.0 - s_u)[:, None] * torso_rel_0[None, :] + s_u[:, None] * torso_rel_tgt[None, :]
        q_torso_tgt = quat_normalize_wxyz(quat_mul_wxyz(quat_from_euler_xyz(np.radians(cmd.torso_rpy_deg or (0., 0., 0.))), nom.quat[1]))
        torso_q_rel = quat_slerp_wxyz(torso_q_rel_0, q_torso_tgt, s_u)
    else:
        torso_rel = np.broadcast_to(torso_rel_0, (n_frames, 3))
        torso_q_rel = np.broadcast_to(torso_q_rel_0, (n_frames, 4))

    torso_pos = pel_pos + rot_z_2d(yaw_arr, torso_rel)
    torso_quat = quat_mul_wxyz(quat_from_yaw(yaw_arr), torso_q_rel)
    # A neutral RPY target sets the end pose, leaving room for gait yaw between holds.
    if base_active and "free" in intents.values() and not recover and not any(cmd.torso_rpy_deg or ()):
        gait_q = quat_mul_wxyz(quat_raw[:, 1], quat_conj_wxyz(nom.quat[1]))
        torso_quat = quat_mul_wxyz(gait_q, torso_q_rel)
    torso_pos[0] = start.sparse5_pos_O[1]
    torso_quat[0] = start.sparse5_quat_O[1]

    # --- 3. Hands / Palms -> Wrists (Parallel with Pelvis & Base Move) ---
    lw_pos = np.empty((n_frames, 3), dtype=np.float64)
    lw_quat = np.empty((n_frames, 4), dtype=np.float64)
    rw_pos = np.empty((n_frames, 3), dtype=np.float64)
    rw_quat = np.empty((n_frames, 4), dtype=np.float64)
    palm_pos_O_map: dict[Side, np.ndarray] = {}
    palm_quat_O_map: dict[Side, np.ndarray] = {}
    cmd_wrist_wps: dict[Side, list[tuple[int, float, np.ndarray]]] = {}

    lw_nom_rel, rw_nom_rel = _default_wrist_rel_pelvis(nom)

    for side in ("left", "right"):
        w_idx = 2 if side == "left" else 3
        p_loc, q_loc = start.palm_offset_for_side(side)
        w_p0 = start.sparse5_pos_O[w_idx]
        w_q0 = start.sparse5_quat_O[w_idx]
        palm_p0_O, palm_q0_O = wrist_to_palm_pose(w_p0, w_q0, p_loc, q_loc)

        hcmd = cmd.hands.get(side)
        intent = intents[side]
        if intent in ("free", "contact", "carry"):
            if base_active:
                w_rel0 = w_p0 - start.sparse5_pos_O[0]
                if intent == "free":
                    # Preserve the measured initial offset, fading it over the first step.
                    fade = 1. - min_jerk(times / min(.65, motion_dur_s))
                    err = w_rel0 - (nom.pos[w_idx] - nom.pos[0])
                    wp_arr = pel_pos + (pos_raw[:, w_idx] - pos_raw[:, 0]) + rot_z_2d(yaw_arr, fade[:, None] * err)
                    q_err = quat_mul_wxyz(quat_conj_wxyz(nom.quat[w_idx]), w_q0)
                    wq_arr = quat_mul_wxyz(quat_raw[:, w_idx], quat_slerp_wxyz(_IDENT_QUAT, q_err, fade))
                else:
                    wp_arr = pel_pos + rot_z_2d(yaw_arr, w_rel0)
                    wq_arr = quat_mul_wxyz(quat_from_yaw(yaw_arr), w_q0)
                    shoulder = torso_pos + quat_rotate_vec(torso_quat, _shoulder_offset_in_torso(prof, side))
                    reach = wrist_reach_limit(prof) - 1e-6
                    # Preserve XY unless torso motion puts it outside the reach sphere.
                    planar = wp_arr[:, :2] - shoulder[:, :2]
                    length = np.linalg.norm(planar, axis=1, keepdims=True)
                    wp_arr[:, :2] = shoulder[:, :2] + planar * (reach / np.maximum(reach, length))
                    bounds = reach_bounds_z(wp_arr[:, :2], shoulder, reach)
                    wp_arr[:, 2] = np.clip(w_p0[2], *bounds)
            else:
                wp_arr = np.broadcast_to(w_p0, (n_frames, 3)).copy()
                wq_arr = np.broadcast_to(w_q0, (n_frames, 4)).copy()
            wp_arr[0] = w_p0
            wq_arr[0] = w_q0
            pp_arr, pq_arr = wrist_to_palm_pose(wp_arr, wq_arr, p_loc, q_loc)
        elif intent == "recover":
            w_rel0 = w_p0 - start.sparse5_pos_O[0]
            w_rel_nom = lw_nom_rel if side == "left" else rw_nom_rel
            w_rel = (1.0 - s_u)[:, None] * w_rel0[None, :] + s_u[:, None] * w_rel_nom[None, :]
            w_q_rel = quat_slerp_wxyz(w_q0, nom.quat[w_idx], s_u)
            wp_arr = pel_pos + rot_z_2d(yaw_arr, w_rel)
            wq_arr = quat_mul_wxyz(quat_from_yaw(yaw_arr), w_q_rel)
            wp_arr[0] = w_p0
            wq_arr[0] = w_q0
            pp_arr, pq_arr = wrist_to_palm_pose(wp_arr, wq_arr, p_loc, q_loc)
        else:
            assert hcmd is not None
            # Explicit palm waypoints in frame "O" or "pelvis"
            p0_frame = palm_p0_O if hcmd.frame == "O" else (palm_p0_O - start.sparse5_pos_O[0])
            q0_frame = palm_q0_O
            pts = [wp.pos for wp in hcmd.waypoints]
            quats = []
            q_prev = q0_frame
            for wp in hcmd.waypoints:
                q_cur = resolve_palm_orientation(wp.orientation, side, default_quat=q_prev)
                quats.append(q_cur)
                q_prev = q_cur
            knots = _resolve_knot_times(
                p0_frame,
                q0_frame,
                pts,
                quats,
                [wp.t_frac for wp in hcmd.waypoints],
                [wp.duration_s for wp in hcmd.waypoints],
                motion_dur_s,
                stretch_explicit_durations=stretch_explicit_durations,
            )
            pp_frame, pq_frame = interpolate(p0_frame, q0_frame, pts, quats, knots)
            if (
                g1_plus_motion and not base_active and cmd.ankles is None and side in start.open_hands
                and hcmd.frame == "O"
            ):
                _shape_open_approach(pp_frame, times, knots, p0_frame, pts, hcmd, side)
            if hcmd.frame == "O":
                pp_arr = pp_frame
                pq_arr = pq_frame
            else:
                pp_arr = pel_pos + rot_z_2d(yaw_arr, pp_frame)
                pq_arr = quat_mul_wxyz(quat_from_yaw(yaw_arr), pq_frame)
            wp_arr, wq_arr = palm_to_wrist_pose(pp_arr, pq_arr, p_loc, q_loc)
            wp_arr[0] = w_p0
            wq_arr[0] = w_q0
            # Re-verify palm exactness at t=0
            pp_arr[0] = palm_p0_O
            pq_arr[0] = palm_q0_O

            # Record exact wrist positions at each waypoint timestamp for reachability check
            wp_records: list[tuple[int, float, np.ndarray]] = []
            for k in range(1, len(knots)):
                tk = float(knots[k])
                # Evaluate exact wrist pose at tk
                if hcmd.frame == "O":
                    wp_k, _ = palm_to_wrist_pose(pts[k - 1], quats[k - 1], p_loc, q_loc)
                else:
                    pel_k = np.array(
                        [
                            float(np.interp(tk, times, pel_pos[:, d]))
                            for d in range(3)
                        ],
                        dtype=np.float64,
                    )
                    yaw_k = float(np.interp(tk, times, yaw_arr))
                    pp_k_O = pel_k + rot_z_2d(yaw_k, pts[k - 1])
                    pq_k_O = quat_mul_wxyz(quat_from_yaw(yaw_k), quats[k - 1])
                    wp_k, _ = palm_to_wrist_pose(pp_k_O, pq_k_O, p_loc, q_loc)
                wp_records.append((k - 1, tk, wp_k))
            cmd_wrist_wps[side] = wp_records

        if intent in ("free", "recover"):
            # Correct after blending in the measured pose, without displacing
            # the initial snapshot or the exact home endpoint.
            fade = min_jerk(times / 0.25)
            if intent == "recover":
                fade *= min_jerk((motion_dur_s - times) / 0.25)
            clear_free_wrist(prof, side, pel_pos, yaw_arr, wp_arr, wq_arr, fade)
            pp_arr, pq_arr = wrist_to_palm_pose(wp_arr, wq_arr, p_loc, q_loc)

        palm_pos_O_map[side] = pp_arr
        palm_quat_O_map[side] = pq_arr
        if side == "left":
            lw_pos, lw_quat = wp_arr, wq_arr
        else:
            rw_pos, rw_quat = wp_arr, wq_arr

    s5_pos_O = np.stack([pel_pos, torso_pos, lw_pos, rw_pos, lf_pos, rf_pos], axis=1)
    s5_quat_O = np.stack([pel_quat, torso_quat, lw_quat, rw_quat, lf_quat, rf_quat], axis=1)
    if enable_com_balance and prof.name in ("unitree_g1", "unitree_g1_plus") and not base_active and cmd.ankles is None:
        bilateral = g1_plus_motion and all(
            intents[side] == "reach" and cmd.hands[side].frame == "O" for side in ("left", "right")
        )
        dx = _g1_hip_shift(s5_pos_O, s5_quat_O, s_u, bilateral_profile=prof if bilateral else None)
        s5_pos_O[:, :2, 0] += dx[:, None]
        # Keep explicit pelvis-relative paths and home endpoints attached to
        # the shifted pelvis. O targets and planted ankles stay fixed.
        for side, idx in (("left", 2), ("right", 3)):
            hand = cmd.hands.get(side)
            if intents[side] == "recover" or (hand and hand.frame == "pelvis" and hand.waypoints):
                s5_pos_O[:, idx, 0] += dx
                palm_pos_O_map[side][:, 0] += dx
                for _, tk, wp in cmd_wrist_wps.get(side, ()):
                    wp[0] += np.interp(tk, times, dx)
    # Align t=0 quaternion signs directly to start snapshot and enforce fast vectorized sign continuity
    s5_quat_O[0] = _align_quat_sign_row(s5_quat_O[0], start.sparse5_quat_O)
    s5_quat_O = quat_continuity_wxyz(s5_quat_O)
    return s5_pos_O, s5_quat_O, palm_pos_O_map, palm_quat_O_map, cmd_wrist_wps, intents, sampling_min_s


def _check_wrist_reachability(
    s5_pos_O: np.ndarray,
    s5_quat_O: np.ndarray,
    times: np.ndarray,
    cmd: Sparse5Command,
    cmd_wrist_wps: dict[Side, list[tuple[int, float, np.ndarray]]],
    prof: MorphologyProfile,
) -> None:
    """Validate spherical arm reachability for commanded wrists across the entire motion trajectory."""
    max_reach = wrist_reach_limit(prof)

    def _raise_unreachable(
        side: Side,
        dist: float,
        tk: float,
        wrist_pos_O: np.ndarray,
        shoulder_pos_O: np.ndarray,
        *,
        wp_idx: int | None = None,
        frame_idx: int | None = None,
    ) -> None:
        excess = dist - max_reach
        hint_parts: list[str] = ["step closer using base_move"]
        if float(wrist_pos_O[2]) < float(shoulder_pos_O[2]) - 0.25:
            hint_parts.append("crouch lower with pelvis_z")
        hint_parts.append("or lean forward with torso_rpy_deg")
        loc_desc = (
            f"{side} wrist waypoint {wp_idx} at t={tk:.2f}s"
            if wp_idx is not None
            else f"{side} wrist at frame {frame_idx} (t={tk:.2f}s)"
        )
        details: dict[str, Any] = {
            "side": side,
            "t_s": round(tk, 4),
            "dist_m": round(dist, 4),
            "max_reach_m": round(max_reach, 4),
            "excess_m": round(excess, 4),
            "wrist_pos_O": [round(float(v), 4) for v in wrist_pos_O],
            "shoulder_pos_O": [round(float(v), 4) for v in shoulder_pos_O],
        }
        if wp_idx is not None:
            details["waypoint_index"] = wp_idx
        if frame_idx is not None:
            details["frame_index"] = frame_idx
        raise CommandRejectedError(
            "UNREACHABLE_WRIST",
            f"{loc_desc} is {dist:.3f} m from shoulder "
            f"(max reach {max_reach:.3f} m, exceeds by {excess:.3f} m). "
            f"Suggestion: {', '.join(hint_parts)}.",
            details,
        )

    # 1. Check exact waypoint timestamps first (preserves waypoint_index diagnostics)
    for side, wp_list in cmd_wrist_wps.items():
        sh_local = _shoulder_offset_in_torso(prof, side)
        for wp_idx, tk, wrist_pos_O in wp_list:
            t_idx = int(np.clip(np.searchsorted(times, tk), 0, len(times) - 1))
            if 0 < t_idx < len(times):
                t0, t1 = float(times[t_idx - 1]), float(times[t_idx])
                alpha = (tk - t0) / max(t1 - t0, 1e-9) if tk < t1 else 1.0
                alpha = min(1.0, max(0.0, alpha))
                torso_p = (1.0 - alpha) * s5_pos_O[t_idx - 1, 1] + alpha * s5_pos_O[t_idx, 1]
                torso_q = quat_slerp_wxyz(s5_quat_O[t_idx - 1, 1], s5_quat_O[t_idx, 1], np.array([alpha]))[0]
            else:
                torso_p = s5_pos_O[t_idx, 1]
                torso_q = s5_quat_O[t_idx, 1]

            shoulder_pos_O = torso_p + quat_rotate_vec(torso_q, sh_local)
            dist = float(np.linalg.norm(wrist_pos_O - shoulder_pos_O))
            if dist > max_reach:
                _raise_unreachable(side, dist, tk, wrist_pos_O, shoulder_pos_O, wp_idx=wp_idx)

    # 2. Check ALL n_motion samples (0..n_motion-1) for EVERY commanded hand with waypoints or frame="O"
    n_motion = s5_pos_O.shape[0]
    torso_pos = s5_pos_O[:, 1]
    torso_quat = s5_quat_O[:, 1]
    for side, hcmd in cmd.hands.items():
        if not (bool(hcmd.waypoints) or (not hcmd.home and hcmd.frame == "O")):
            continue
        w_idx = 2 if side == "left" else 3
        sh_local = np.broadcast_to(_shoulder_offset_in_torso(prof, side), (n_motion, 3))
        shoulder_pos_all = torso_pos + quat_rotate_vec(torso_quat, sh_local)
        wrist_pos_all = s5_pos_O[:, w_idx]
        dists = np.linalg.norm(wrist_pos_all - shoulder_pos_all, axis=-1)
        worst_idx = int(np.argmax(dists))
        worst_dist = float(dists[worst_idx])
        if worst_dist > max_reach:
            tk = float(times[worst_idx]) if worst_idx < len(times) else 0.0
            _raise_unreachable(
                side,
                worst_dist,
                tk,
                wrist_pos_all[worst_idx],
                shoulder_pos_all[worst_idx],
                frame_idx=worst_idx,
            )


def _measure_peak_speeds(
    s5_pos_O: np.ndarray,
    s5_quat_O: np.ndarray,
    cmd: Sparse5Command,
    fps: float,
) -> tuple[dict[str, float], dict[Side, tuple[float, float]], dict[Side, float]]:
    """Measure true sampled finite-difference peak speeds for wrists, base, and both ankles.

    Returns ``(summary_speeds, wrist_side_speeds, ankle_side_speeds)``.
    """
    n_frames = s5_pos_O.shape[0]
    if n_frames <= 1:
        return (
            {
                "max_wrist_speed_mps": 0.0,
                "max_wrist_ang_speed_radps": 0.0,
                "max_base_speed_mps": 0.0,
                "max_base_yaw_speed_radps": 0.0,
                "max_ankle_speed_mps": 0.0,
            },
            {},
            {"left": 0.0, "right": 0.0},
        )

    pel_yaw = np.unwrap(_yaw_from_quat_batch(s5_quat_O[:, 0]))

    peak_wrist_lin = 0.0
    peak_wrist_ang = 0.0
    wrist_side_speeds: dict[Side, tuple[float, float]] = {}
    for side, idx in (("left", 2), ("right", 3)):
        hcmd = cmd.hands.get(side)
        explicit_world = hcmd is not None and bool(hcmd.waypoints) and hcmd.frame == "O"
        if explicit_world:
            lin = np.linalg.norm(np.diff(s5_pos_O[:, idx], axis=0), axis=-1) * fps
            ang = quat_angle_rad(s5_quat_O[:-1, idx], s5_quat_O[1:, idx]) * fps
        else:
            rel_pos = rot_z_2d(-pel_yaw, s5_pos_O[:, idx] - s5_pos_O[:, 0])
            rel_quat = quat_mul_wxyz(quat_from_yaw(-pel_yaw), s5_quat_O[:, idx])
            lin = np.linalg.norm(np.diff(rel_pos, axis=0), axis=-1) * fps
            ang = quat_angle_rad(rel_quat[:-1], rel_quat[1:]) * fps
        w_lin = float(lin.max())
        w_ang = float(ang.max())
        if (hcmd is not None and (hcmd.waypoints or hcmd.home)) or w_lin > 1e-4 or w_ang > 1e-4:
            wrist_side_speeds[side] = (w_lin, w_ang)
            peak_wrist_lin = max(peak_wrist_lin, w_lin)
            peak_wrist_ang = max(peak_wrist_ang, w_ang)

    # True sampled finite-difference pelvis linear & yaw speeds
    base_lin = np.linalg.norm(np.diff(s5_pos_O[:, 0], axis=0), axis=-1) * fps
    base_yaw = np.abs(np.diff(pel_yaw)) * fps
    peak_base_lin = float(base_lin.max())
    peak_base_yaw = float(base_yaw.max())

    # ALWAYS measure true sampled finite-difference speeds for BOTH ankles (indices 4 and 5)
    ankle_side_speeds: dict[Side, float] = {}
    for side, idx in (("left", 4), ("right", 5)):
        lin = np.linalg.norm(np.diff(s5_pos_O[:, idx], axis=0), axis=-1) * fps
        ankle_side_speeds[side] = float(lin.max())
    peak_ankle_lin = max(ankle_side_speeds["left"], ankle_side_speeds["right"])

    return (
        {
            "max_wrist_speed_mps": peak_wrist_lin,
            "max_wrist_ang_speed_radps": peak_wrist_ang,
            "max_base_speed_mps": peak_base_lin,
            "max_base_yaw_speed_radps": peak_base_yaw,
            "max_ankle_speed_mps": peak_ankle_lin,
        },
        wrist_side_speeds,
        ankle_side_speeds,
    )


# ---------------------------------------------------------------------------
# Public Compilation Entrypoints
# ---------------------------------------------------------------------------


def pelvis_z_bounds(height_m: float) -> tuple[float, float]:
    return 0.42 * height_m, 0.65 * height_m


def compile_command(
    start: OnlineStartState,
    command: Sparse5Command | dict[str, Any],
    *,
    fps: float = 50.0,
    max_wrist_speed_mps: float = 1.2,
    max_wrist_ang_speed_radps: float = 4.0,
    max_base_speed_mps: float = 1.4,
    max_base_yaw_speed_radps: float = 2.0,
    max_ankle_speed_mps: float = 3.2,
    max_duration_s: float = 10.0,
    auto_slow: bool | None = None,
    waist_pitch_bounds_deg: tuple[float, float] | None = None,
    enable_com_balance: bool = False,
    g1_plus_motion: bool = False,
    waypoint_release: bool = False,
    g1_plus_flow: bool = False,
    g1_plus_flow_stance: bool = False,
    g1_plus_flow_turn_preserve: bool = False,
    g1_plus_flow_diag_preserve: bool = False,
) -> CompiledTrajectory:
    """Compile a high-level ``Sparse5Command`` from live ``OnlineStartState`` into a 50 Hz trajectory."""
    t_start = time.perf_counter()
    fps = float(fps)
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError(f"fps must be positive finite, got {fps}")
    max_duration_s = float(max_duration_s)
    if max_duration_s <= 0.0 or not math.isfinite(max_duration_s):
        raise ValueError(f"max_duration_s must be positive finite, got {max_duration_s}")

    cmd = parse_command(command, waypoint_release=waypoint_release)
    if auto_slow is not None:
        use_auto_slow = bool(auto_slow)
    elif cmd.auto_slow is not None:
        use_auto_slow = bool(cmd.auto_slow)
    else:
        use_auto_slow = True
    assert start.profile is not None and start.nominal_pose is not None
    prof = start.profile
    nom = start.nominal_pose
    g1_plus_motion = g1_plus_motion and prof.name == "unitree_g1_plus"
    g1_plus_flow = bool(g1_plus_flow) and prof.name in ("unitree_g1", "unitree_g1_plus")
    g1_plus_flow_stance = bool(g1_plus_flow_stance) and prof.name in ("unitree_g1", "unitree_g1_plus")

    # Reuse home interpolation, speed checks and duration estimation for implicit recovery.
    if cmd.recover or cmd.arm_mode == "recover":
        homes = {side: HandCommand(home=True) for side in ("left", "right")}
        cmd = replace(cmd, hands={**homes, **cmd.hands})
    elif (g1_plus_motion or g1_plus_flow) and cmd.pelvis_z is not None and cmd.arm_mode == "auto":
        # Explicitly repeat the grip in the moving frame to stand up with
        # a load. Omitted hands keep the existing contact-height convention.
        # Use a regular waypoint so reach, speed and grip timing still apply.
        for side, hand in cmd.hands.items():
            if hand.frame == "pelvis" and hand.grip not in (None, "open") and not hand.home and not hand.waypoints:
                offset = start.palm_pose_O(side)[0] - start.sparse5_pos_O[0]
                carry = replace(hand, waypoints=[PalmWaypoint(offset)])
                cmd = replace(cmd, hands={**cmd.hands, side: carry})

    g1_plus_safety_preserved = g1_plus_motion or g1_plus_flow
    if (
        g1_plus_flow
        and (g1_plus_flow_turn_preserve or g1_plus_flow_diag_preserve)
        and cmd.base_move is not None
        and cmd.base_move.footsteps is None
        and cmd.base_move.target_xy is not None
        and float(np.linalg.norm(cmd.base_move.target_xy)) > 0.25
        and (
            abs(float(cmd.base_move.turn_deg)) > 10.0
            or (g1_plus_flow_diag_preserve and abs(float(cmd.base_move.target_xy[1])) > 0.12)
        )
    ):
        # On combined long translation + substantial turn (v3) or long diagonal/lateral
        # walks (v4, |y| > 0.12 m), fall back to the standard G1+ gait while preserving
        # loaded-foot restart and sole-spacing guards, keeping g1_plus_flow intact on
        # straight walks, pure turns, short corrective steps, carry, crouch, and stand-up.
        g1_plus_flow = False
        g1_plus_motion = prof.name == "unitree_g1_plus"

    # Explicit torso targets use a level pelvis. Reject unreachable pitch instead
    # of changing the requested pose or silently saturating the waist.
    if cmd.torso_rpy_deg is not None and waist_pitch_bounds_deg is not None:
        pitch = cmd.torso_rpy_deg[1]
        low, high = waist_pitch_bounds_deg
        if not low - 1e-6 <= pitch <= high + 1e-6:
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"Torso pitch {pitch:g} deg exceeds {prof.name} waist range "
                f"[{low:.3f}, {high:.3f}] deg. Reduce lean or move closer.",
                {"pitch_deg": pitch, "bounds": [low, high]},
            )

    if cmd.pelvis_z is not None:
        z_min, z_max = pelvis_z_bounds(prof.height_m)
        if not (z_min - 1e-6 <= cmd.pelvis_z <= z_max + 1e-6):
            raise CommandRejectedError(
                "OUT_OF_RANGE",
                f"pelvis_z={cmd.pelvis_z:.3f} m outside safe range [{z_min:.3f}, {z_max:.3f}] m "
                f"for {prof.name} (height={prof.height_m:.2f} m)",
                {"pelvis_z": cmd.pelvis_z, "z_min": round(z_min, 4), "z_max": round(z_max, 4)},
            )

    if cmd.ankles is not None:
        for side, wps in cmd.ankles.items():
            sole_z = nom.sole_z_offset[0 if side == "left" else 1]
            for i, wp in enumerate(wps):
                if float(wp.pos[2]) < sole_z - 0.02:
                    raise CommandRejectedError(
                        "OUT_OF_RANGE",
                        f"ankles.{side}[{i}].pos.z={wp.pos[2]:.3f} m is below ground clearance ({sole_z - 0.02:.3f} m)",
                        {"side": side, "waypoint_index": i, "z": float(wp.pos[2]), "min_z": round(sole_z - 0.02, 4)},
                    )
                if float(np.linalg.norm(wp.pos - start.sparse5_pos_O[0])) > 1.25 * prof.height_m:
                    raise CommandRejectedError(
                        "OUT_OF_RANGE",
                        f"ankles.{side}[{i}] target is beyond leg reach envelope",
                        {"side": side, "waypoint_index": i},
                    )

    # Pure wait command (no motion fields at all)
    has_motion = any(
        [
            cmd.base_move is not None,
            cmd.pelvis_z is not None,
            cmd.torso_rpy_deg is not None,
            bool(cmd.hands),
            cmd.ankles is not None,
        ]
    )
    if not has_motion:
        hold_dur = float(cmd.duration_s or 0.0) + float(cmd.wait_s)
        if hold_dur > max_duration_s + 1e-6:
            raise CommandRejectedError(
                "DURATION_LIMIT",
                f"Total hold duration {hold_dur:.2f} s exceeds max_duration_s={max_duration_s:.2f} s.",
                {
                    "duration_s": cmd.duration_s,
                    "wait_s": round(cmd.wait_s, 4),
                    "total_duration_s": round(hold_dur, 4),
                    "max_duration_s": round(max_duration_s, 4),
                },
            )
        n_total = max(2, int(round(hold_dur * fps)) + 1)
        s5_pos_O = np.broadcast_to(start.sparse5_pos_O, (n_total, 6, 3)).copy()
        s5_quat_O = np.broadcast_to(start.sparse5_quat_O, (n_total, 6, 4)).copy()
        s5_pos_W, s5_quat_W = start.obs_frame.O_to_world_pose(s5_pos_O, s5_quat_O)
        assert start.sparse5_quat_W is not None
        s5_quat_W[0] = _align_quat_sign_row(s5_quat_W[0], start.sparse5_quat_W)
        s5_quat_W = quat_continuity_wxyz(s5_quat_W)
        pl_w, ql_w = start.palm_pose_W("left")
        pr_w, qr_w = start.palm_pose_W("right")
        compile_ms = (time.perf_counter() - t_start) * 1000.0
        return CompiledTrajectory(
            fps=fps,
            sparse5_pos_W=s5_pos_W.astype(np.float32),
            sparse5_quat_W=s5_quat_W.astype(np.float32),
            sparse5_pos_O=s5_pos_O.astype(np.float32),
            sparse5_quat_O=s5_quat_O.astype(np.float32),
            palm_target_pos_W={
                "left": np.broadcast_to(pl_w, (n_total, 3)).astype(np.float32).copy(),
                "right": np.broadcast_to(pr_w, (n_total, 3)).astype(np.float32).copy(),
            },
            palm_target_quat_W={
                "left": np.broadcast_to(ql_w, (n_total, 4)).astype(np.float32).copy(),
                "right": np.broadcast_to(qr_w, (n_total, 4)).astype(np.float32).copy(),
            },
            finger_schedule=[],
            notes={
                "compile_ms": round(compile_ms, 3),
                "duration_s": round((n_total - 1) / fps, 4),
                "motion_duration_s": 0.0,
                "wait_s": round(hold_dur, 4),
                "requested_duration_s": cmd.duration_s,
                "stretched": False,
                "stretched_duration_s": None,
                "num_frames": n_total,
                "max_wrist_speed_mps": 0.0,
                "max_wrist_ang_speed_radps": 0.0,
                "max_base_speed_mps": 0.0,
                "max_base_yaw_speed_radps": 0.0,
                "max_ankle_speed_mps": 0.0,
                "num_footsteps": 0,
                "robot": prof.name,
                "arm_intents": {"left": "contact", "right": "contact"},
                "t0_pos_err_m": 0.0,
                "t0_ori_err_deg": 0.0,
            },
        )

    # Plan footsteps and synthesize natural locomotion chunk once (reused if duration stretches)
    steps: list[tuple[Side, np.ndarray, float]] = []
    base_path_len_m = 0.0
    base_turn_rad = 0.0
    base_chunk_nat = None
    base_nat_dur_s = 0.0
    retreat_rise = 0.0
    carrying = False
    side_rate = 0.0
    forward_time_s = 0.0
    carry_release: float | None = None

    if cmd.base_move is not None:
        if g1_plus_flow:
            z0_f = start.sparse5_pos_O[0, 2]
            carrying = (
                use_auto_slow
                and max_ankle_speed_mps >= 3.2
                and max_base_speed_mps >= 1.4
                and cmd.pelvis_z is not None
                and cmd.pelvis_z > z0_f + 0.035
                and not cmd.hands
                and not cmd.recover
                and cmd.arm_mode == "auto"
                and start.sparse5_pos_O[2:4, 2].min() > z0_f + 0.025
            )
            retreat_rise = _retreat_rise(start, cmd, carrying)
            move_f = cmd.base_move
            if (
                use_auto_slow
                and cmd.duration_s is not None
                and move_f.footsteps is None
                and move_f.target_xy is not None
                and not any(h.frame == "O" and h.waypoints for h in cmd.hands.values())
            ):
                x_f, y_f = move_f.target_xy
                rate_f = math.hypot(x_f, y_f) / cmd.duration_s
                if x_f > 0 and rate_f <= min(0.30 * max_base_speed_mps, 0.15 * max_ankle_speed_mps):
                    forward_time_s = cmd.duration_s * min(1.0, max_base_speed_mps / 1.4, max_ankle_speed_mps / 3.2)
                if (
                    abs(move_f.turn_deg) < 8.0
                    and abs(y_f) > max(0.34, 4.0 * abs(x_f))
                    and rate_f <= min(0.30 * max_base_speed_mps, 0.20 * max_ankle_speed_mps)
                ):
                    side_rate = min(1.0, max_base_speed_mps / 1.4, max_ankle_speed_mps / 3.2)
        steps, base_path_len_m, base_turn_rad = _plan_footsteps_O(
            start,
            cmd.base_move,
            prof,
            nom,
            g1_plus_motion=g1_plus_motion,
            g1_plus_flow=g1_plus_flow,
            g1_plus_safety=g1_plus_safety_preserved,
            retreat_rise=retreat_rise,
            side_time_s=cmd.duration_s * side_rate if side_rate else None,
            forward_time_s=forward_time_s,
        )
        if steps:
            r_state = RobotState(
                pelvis_xy=start.sparse5_pos_O[0, :2].copy(),
                pelvis_z=float(start.sparse5_pos_O[0, 2]),
                yaw=0.0,
                lfoot_xy=start.sparse5_pos_O[4, :2].copy(),
                lfoot_yaw=yaw_from_quat_wxyz(start.sparse5_quat_O[4]),
                rfoot_xy=start.sparse5_pos_O[5, :2].copy(),
                rfoot_yaw=yaw_from_quat_wxyz(start.sparse5_quat_O[5]),
            )

            def _flow_gait(duration_val: float | None, rise_val: float):
                rel_val = float(min_jerk((1.0 - duration_val) / 0.2)) if carrying and rise_val and duration_val is not None else None
                return synthesize_locomotion(
                    r_state,
                    prof,
                    nom,
                    fps,
                    steps,
                    duration_s=duration_val,
                    swing_pitch_scale=0.75 if cmd.base_move.footsteps is None else 1.0,
                    retreat_rise=rise_val,
                    carry_release=rel_val,
                    side_step=bool(side_rate),
                ), rel_val

            if g1_plus_flow:
                base_chunk_nat, carry_release = _flow_gait(cmd.duration_s, retreat_rise)
            else:
                base_chunk_nat = synthesize_locomotion(
                    r_state, prof, nom, fps, steps, duration_s=cmd.duration_s,
                    retreat_transfer=g1_plus_motion and cmd.base_move.footsteps is None and len(steps) == 2,
                )
            base_nat_dur_s = (len(base_chunk_nat.sparse5_pos) - 1) / fps

    max_motion_dur = max_duration_s - cmd.wait_s
    if cmd.duration_s is not None:
        motion_dur_s = float(cmd.duration_s)
        if motion_dur_s + cmd.wait_s > max_duration_s + 1e-6:
            raise CommandRejectedError(
                "DURATION_LIMIT",
                f"duration_s ({motion_dur_s:.2f}) + wait_s ({cmd.wait_s:.2f}) = "
                f"{motion_dur_s + cmd.wait_s:.2f} s exceeds max_duration_s={max_duration_s:.2f} s.",
                {
                    "duration_s": round(motion_dur_s, 4),
                    "wait_s": round(cmd.wait_s, 4),
                    "total_duration_s": round(motion_dur_s + cmd.wait_s, 4),
                    "max_duration_s": round(max_duration_s, 4),
                },
            )
    else:
        if max_motion_dur <= 1e-6:
            raise CommandRejectedError(
                "DURATION_LIMIT",
                f"wait_s ({cmd.wait_s:.2f} s) leaves no motion budget within max_duration_s={max_duration_s:.2f} s.",
                {
                    "wait_s": round(cmd.wait_s, 4),
                    "max_duration_s": round(max_duration_s, 4),
                },
            )
        motion_dur_s = _estimate_initial_duration(
            start,
            cmd,
            prof,
            nom,
            base_nat_dur_s,
            base_path_len_m,
            base_turn_rad,
            max_wrist_speed_mps,
            max_base_speed_mps,
        )
        if motion_dur_s + cmd.wait_s > max_duration_s + 1e-6:
            raise CommandRejectedError(
                "SPEED_LIMIT",
                f"Command requires ~{motion_dur_s:.2f} s to satisfy speed limits, exceeding available "
                f"budget {max_motion_dur:.2f} s (max_duration_s={max_duration_s:.1f} s minus wait_s={cmd.wait_s:.1f} s). "
                f"Split into shorter commands.",
                {"required_duration_s": round(motion_dur_s, 3), "max_motion_dur_s": round(max_motion_dur, 3)},
            )

    # Slow shuffles need time for balance transfer even when both feet
    # travel too little to hit the linear velocity cap.
    minimum_s = base_chunk_nat.min_duration_s if base_chunk_nat is not None else 0.0
    side_carry = (
        g1_plus_flow
        and side_rate > 0.0
        and len(cmd.hands) == 2
        and not cmd.recover
        and cmd.arm_mode in ("auto", "carry")
        and all(
            h.frame == "pelvis"
            and len(h.waypoints) == 1
            and h.waypoints[0].t_frac is None
            and h.waypoints[0].duration_s is None
            for h in cmd.hands.values()
        )
    )
    if side_carry:
        transfer_s = base_path_len_m / 0.40
        if transfer_s <= max_motion_dur:
            minimum_s = max(minimum_s, transfer_s)
    # Synthesize & verify true sampled peak speeds (up to 3 auto_slow stretch iterations; NEVER accept unsafe)
    stretched = False
    stretched_duration_s: float | None = None
    stretch_explicit_durations = False
    advance_crouch = g1_plus_flow and use_auto_slow and _high_carry_crouch(start, cmd)
    max_stretch_iters = 3 + int(advance_crouch)

    for _iter in range(max_stretch_iters + 1):
        if g1_plus_flow and stretched and (retreat_rise or side_rate) and cmd.base_move is not None and steps:
            if side_rate:
                steps, _, _ = _plan_footsteps_O(
                    start, cmd.base_move, prof, nom, g1_plus_flow=True, side_time_s=motion_dur_s * side_rate
                )
            else:
                retreat_rise = _retreat_rise(start, replace(cmd, duration_s=motion_dur_s), carrying)
            base_chunk_nat, carry_release = _flow_gait(motion_dur_s, retreat_rise)
            minimum_s = base_chunk_nat.min_duration_s
        (
            s5_pos_O, s5_quat_O, palm_pos_O, palm_quat_O, cmd_wrist_wps, arm_intents, sampling_min_s,
        ) = _synthesize_motion_pass(
            start,
            cmd,
            prof,
            nom,
            fps,
            motion_dur_s,
            steps,
            base_chunk_nat,
            enable_com_balance=enable_com_balance,
            g1_plus_motion=g1_plus_motion,
            g1_plus_flow=g1_plus_flow,
            g1_plus_flow_stance=g1_plus_flow_stance,
            advance_crouch=advance_crouch,
            stretch_explicit_durations=stretch_explicit_durations,
        )
        speeds, wrist_side_speeds, ankle_side_speeds = _measure_peak_speeds(s5_pos_O, s5_quat_O, cmd, fps)
        gait_ratio = max(
            minimum_s / motion_dur_s,
            speeds["max_base_speed_mps"] / max(max_base_speed_mps, 1e-6),
            speeds["max_base_yaw_speed_radps"] / max(max_base_yaw_speed_radps, 1e-6),
            speeds["max_ankle_speed_mps"] / max(max_ankle_speed_mps, 1e-6),
        )
        ratio = max(
            gait_ratio,
            speeds["max_wrist_speed_mps"] / max(max_wrist_speed_mps, 1e-6),
            speeds["max_wrist_ang_speed_radps"] / max(max_wrist_ang_speed_radps, 1e-6),
        )
        if ratio <= 1.0 + 1e-3 and not sampling_min_s:
            break
        if advance_crouch:
            advance_crouch = False
            continue
        if g1_plus_flow and gait_ratio > 1.0 + 1e-3:
            side_rate = 0.0

        # Compute minimum duration needed for the next pass
        if stretch_explicit_durations:
            raw_needed = motion_dur_s * ratio
        else:
            comp_needed = [
                motion_dur_s, minimum_s,
                motion_dur_s * (speeds["max_base_speed_mps"] / max(max_base_speed_mps, 1e-6)),
                motion_dur_s * (speeds["max_base_yaw_speed_radps"] / max(max_base_yaw_speed_radps, 1e-6)),
            ]
            for side, (w_lin, w_ang) in wrist_side_speeds.items():
                hcmd = cmd.hands.get(side)
                w_ratio = max(
                    w_lin / max(max_wrist_speed_mps, 1e-6),
                    w_ang / max(max_wrist_ang_speed_radps, 1e-6),
                )
                if hcmd is not None and hcmd.waypoints and any(wp.duration_s is not None for wp in hcmd.waypoints):
                    exp_tot = sum(float(wp.duration_s or 0.5) for wp in hcmd.waypoints)
                    eff_dur = min(exp_tot, motion_dur_s)
                else:
                    eff_dur = motion_dur_s
                comp_needed.append(eff_dur * w_ratio)
            for side in ("left", "right"):
                a_ratio = ankle_side_speeds[side] / max(max_ankle_speed_mps, 1e-6)
                if cmd.ankles is not None and side in cmd.ankles and any(
                    wp.duration_s is not None for wp in cmd.ankles[side]
                ):
                    exp_tot = sum(float(wp.duration_s or 0.5) for wp in cmd.ankles[side])
                    eff_dur = min(exp_tot, motion_dur_s)
                else:
                    eff_dur = motion_dur_s
                comp_needed.append(eff_dur * a_ratio)
            raw_needed = max(comp_needed)

        # Explicit short segments may fit by using the existing duration.
        # Re-sample and check the actual peak speeds before accepting.
        if sampling_min_s and raw_needed <= motion_dur_s:
            needed_dur = max(motion_dur_s, sampling_min_s)
        else:
            needed_dur = max(motion_dur_s, raw_needed * 1.03, sampling_min_s)
        raw_needed = max(raw_needed, sampling_min_s)
        if needed_dur > max_motion_dur + 1e-6 and raw_needed <= max_motion_dur + 1e-6 and (
            not stretch_explicit_durations or motion_dur_s < max_motion_dur - 1e-6
        ):
            needed_dur = max_motion_dur

        if not use_auto_slow or _iter == max_stretch_iters or needed_dur > max_motion_dur + 1e-6:
            if sampling_min_s:
                raise CommandRejectedError(
                    "SPEED_LIMIT",
                    f"Space hand and ankle waypoints at least one {1000 / fps:g} ms tick apart. "
                    "Use fewer waypoints or allow more time between them.",
                )
            raise CommandRejectedError(
                "SPEED_LIMIT",
                f"Command exceeds safe velocity or gait timing limits ("
                f"wrist={speeds['max_wrist_speed_mps']:.2f}/{max_wrist_speed_mps:.2f} m/s, "
                f"wrist_ang={speeds['max_wrist_ang_speed_radps']:.2f}/{max_wrist_ang_speed_radps:.2f} rad/s, "
                f"base={speeds['max_base_speed_mps']:.2f}/{max_base_speed_mps:.2f} m/s, "
                f"base_yaw={speeds['max_base_yaw_speed_radps']:.2f}/{max_base_yaw_speed_radps:.2f} rad/s, "
                f"ankle={speeds['max_ankle_speed_mps']:.2f}/{max_ankle_speed_mps:.2f} m/s; "
                f"needs {needed_dur:.2f} s, budget={max_motion_dur:.2f} s, auto_slow={use_auto_slow}).",
                {
                    **{k: round(v, 4) for k, v in speeds.items()},
                    "needed_duration_s": round(needed_dur, 4),
                    "min_gait_duration_s": round(minimum_s, 4),
                    "max_motion_dur_s": round(max_motion_dur, 4),
                    "auto_slow": use_auto_slow,
                },
            )

        motion_dur_s = needed_dur
        stretch_explicit_durations = True
        stretched = True
        stretched_duration_s = round(motion_dur_s, 4)

    if motion_dur_s + cmd.wait_s > max_duration_s + 1e-6:
        raise CommandRejectedError(
            "DURATION_LIMIT",
            f"Compiled duration {motion_dur_s + cmd.wait_s:.2f} s exceeds max_duration_s={max_duration_s:.2f} s.",
            {
                "motion_duration_s": round(motion_dur_s, 4),
                "wait_s": round(cmd.wait_s, 4),
                "max_duration_s": round(max_duration_s, 4),
            },
        )

    # Check spherical arm reachability for EVERY commanded hand across ALL motion samples
    n_motion = s5_pos_O.shape[0]
    times_motion = np.linspace(0.0, motion_dur_s, n_motion)
    _check_wrist_reachability(s5_pos_O, s5_quat_O, times_motion, cmd, cmd_wrist_wps, prof)

    # Finger schedule (start=0, end=n_motion - 1 right before wait_s padding)
    finger_schedule: list[tuple[int, str, str]] = []
    for side in ("left", "right"):
        hcmd = cmd.hands.get(side)
        if hcmd is not None and hcmd.grip is not None:
            f_idx = 0 if hcmd.grip_at == "start" else (n_motion - 1)
            if hcmd.grip_at in _RELEASE_AT:
                # Use the final, possibly stretched knot and the first sample
                # at or after it. wait_s is outside the motion time base.
                _, tk, _ = cmd_wrist_wps[side][_RELEASE_AT[hcmd.grip_at]]
                tick = math.ceil(tk * (n_motion - 1) / motion_dur_s - 1e-9)
                f_idx = min(n_motion - 1, max(1, tick))
            finger_schedule.append((f_idx, side, hcmd.grip))
    finger_schedule.sort(key=lambda item: (item[0], item[1]))

    # Append stationary hold padding (wait_s)
    n_wait = int(round(cmd.wait_s * fps)) if cmd.wait_s > 0.0 else 0
    if n_wait > 0:
        s5_pos_O = np.concatenate([s5_pos_O, np.repeat(s5_pos_O[-1:], n_wait, axis=0)], axis=0)
        s5_quat_O = np.concatenate([s5_quat_O, np.repeat(s5_quat_O[-1:], n_wait, axis=0)], axis=0)
        for side in ("left", "right"):
            palm_pos_O[side] = np.concatenate([palm_pos_O[side], np.repeat(palm_pos_O[side][-1:], n_wait, axis=0)], axis=0)
            palm_quat_O[side] = np.concatenate([palm_quat_O[side], np.repeat(palm_quat_O[side][-1:], n_wait, axis=0)], axis=0)

    # Map O -> World W with exact t=0 sign continuity
    s5_pos_W, s5_quat_W = start.obs_frame.O_to_world_pose(s5_pos_O, s5_quat_O)
    assert start.sparse5_pos_W is not None and start.sparse5_quat_W is not None
    s5_quat_W[0] = _align_quat_sign_row(s5_quat_W[0], start.sparse5_quat_W)
    s5_quat_W = quat_continuity_wxyz(s5_quat_W)

    palm_pos_W: dict[str, np.ndarray] = {}
    palm_quat_W: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        pp_w, pq_w = start.obs_frame.O_to_world_pose(palm_pos_O[side], palm_quat_O[side])
        pq_w = quat_continuity_wxyz(pq_w)
        palm_pos_W[side] = pp_w.astype(np.float32)
        palm_quat_W[side] = pq_w.astype(np.float32)

    s5_pos_W_f32 = s5_pos_W.astype(np.float32)
    s5_quat_W_f32 = s5_quat_W.astype(np.float32)
    s5_pos_O_f32 = s5_pos_O.astype(np.float32)
    s5_quat_O_f32 = s5_quat_O.astype(np.float32)

    # Verify exact t=0 continuity diagnostic
    t0_pos_err = float(np.linalg.norm(s5_pos_W_f32[0].astype(np.float64) - start.sparse5_pos_W, axis=-1).max())
    t0_ori_err_deg = float(np.degrees(quat_angle_rad(s5_quat_W_f32[0].astype(np.float64), start.sparse5_quat_W)).max())

    if not (
        np.isfinite(s5_pos_W_f32).all()
        and np.isfinite(s5_quat_W_f32).all()
        and np.isfinite(s5_pos_O_f32).all()
        and np.isfinite(s5_quat_O_f32).all()
    ):
        raise CommandRejectedError("NON_FINITE", "Compiled trajectory contained non-finite values")

    n_total = s5_pos_W_f32.shape[0]
    compile_ms = (time.perf_counter() - t_start) * 1000.0
    notes: dict[str, Any] = {
        "compile_ms": round(compile_ms, 3),
        "duration_s": round((n_total - 1) / fps, 4),
        "motion_duration_s": round(motion_dur_s, 4),
        "wait_s": round(n_wait / fps, 4),
        "requested_duration_s": cmd.duration_s,
        "stretched": stretched,
        "stretched_duration_s": stretched_duration_s,
        "num_frames": n_total,
        "max_wrist_speed_mps": round(speeds["max_wrist_speed_mps"], 4),
        "max_wrist_ang_speed_radps": round(speeds["max_wrist_ang_speed_radps"], 4),
        "max_base_speed_mps": round(speeds["max_base_speed_mps"], 4),
        "max_base_yaw_speed_radps": round(speeds["max_base_yaw_speed_radps"], 4),
        "max_ankle_speed_mps": round(speeds["max_ankle_speed_mps"], 4),
        "ankle_speed_limit_mps": max_ankle_speed_mps,
        "num_footsteps": len(steps),
        "robot": prof.name,
        "arm_intents": dict(arm_intents),
        "t0_pos_err_m": t0_pos_err,
        "t0_ori_err_deg": t0_ori_err_deg,
    }
    if g1_plus_flow:
        if side_carry:
            notes["side_carry"] = True
        if retreat_rise and base_chunk_nat is not None and base_chunk_nat.mode != "shuffle":
            notes["retreat_rise"] = retreat_rise
            if carry_release is not None:
                notes["carry_release"] = carry_release

    return CompiledTrajectory(
        fps=fps,
        sparse5_pos_W=s5_pos_W_f32,
        sparse5_quat_W=s5_quat_W_f32,
        sparse5_pos_O=s5_pos_O_f32,
        sparse5_quat_O=s5_quat_O_f32,
        palm_target_pos_W=palm_pos_W,
        palm_target_quat_W=palm_quat_W,
        finger_schedule=finger_schedule,
        notes=notes,
    )


@dataclass
class OnlineSparse5Compiler:
    """Reusable stateful-config wrapper around ``compile_command``."""

    fps: float = 50.0
    max_wrist_speed_mps: float = 1.2
    max_wrist_ang_speed_radps: float = 4.0
    max_base_speed_mps: float = 1.4
    max_base_yaw_speed_radps: float = 2.0
    max_ankle_speed_mps: float = 3.2
    max_duration_s: float = 10.0
    auto_slow: bool = True
    waist_pitch_bounds_deg: tuple[float, float] | None = None
    enable_com_balance: bool = False
    g1_plus_motion: bool = False
    waypoint_release: bool = False
    g1_plus_flow: bool = False
    g1_plus_flow_stance: bool = False
    g1_plus_flow_turn_preserve: bool = False
    g1_plus_flow_diag_preserve: bool = False

    def compile(
        self,
        start: OnlineStartState,
        command: Sparse5Command | dict[str, Any],
        *,
        auto_slow: bool | None = None,
    ) -> CompiledTrajectory:
        if auto_slow is not None:
            eff_auto: bool | None = bool(auto_slow)
        elif isinstance(command, dict) and "auto_slow" in command and command["auto_slow"] is not None:
            eff_auto = None
        elif isinstance(command, Sparse5Command) and command.auto_slow is not None:
            eff_auto = None
        else:
            eff_auto = self.auto_slow
        return compile_command(
            start,
            command,
            fps=self.fps,
            max_wrist_speed_mps=self.max_wrist_speed_mps,
            max_wrist_ang_speed_radps=self.max_wrist_ang_speed_radps,
            max_base_speed_mps=self.max_base_speed_mps,
            max_base_yaw_speed_radps=self.max_base_yaw_speed_radps,
            max_ankle_speed_mps=self.max_ankle_speed_mps,
            max_duration_s=self.max_duration_s,
            auto_slow=eff_auto,
            waist_pitch_bounds_deg=self.waist_pitch_bounds_deg,
            enable_com_balance=self.enable_com_balance,
            g1_plus_motion=self.g1_plus_motion,
            g1_plus_flow=self.g1_plus_flow,
            g1_plus_flow_stance=self.g1_plus_flow_stance,
            g1_plus_flow_turn_preserve=self.g1_plus_flow_turn_preserve,
            g1_plus_flow_diag_preserve=self.g1_plus_flow_diag_preserve,
            waypoint_release=self.waypoint_release,
        )


__all__ = [
    "SPARSE5_ORDER",
    "AnkleWaypoint",
    "BaseMoveSpec",
    "CommandRejectedError",
    "CompiledTrajectory",
    "FootstepSpec",
    "HandCommand",
    "ObsFrameO",
    "OnlineSparse5Compiler",
    "OnlineStartState",
    "PalmWaypoint",
    "Sparse5Command",
    "compile_command",
    "mat_to_quat_wxyz",
    "palm_axes_from_quat",
    "palm_to_wrist_pose",
    "parse_command",
    "quat_angle_rad",
    "quat_slerp_wxyz",
    "quat_to_mat_wxyz",
    "resolve_palm_orientation",
    "se2_from_pelvis",
    "wrist_to_palm_pose",
    "yaw_from_quat_wxyz",
]
