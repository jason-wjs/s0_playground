"""Object-Centric Loco-Manipulation DSL for agent_synth 2.0.

Pure Python + NumPy/SciPy (zero ``roto``, ``mink``, ``mujoco``, ``yaml``, or ``torch`` imports at
module load), so BOTH the main Python 3.12 environment and ``third_party/roto``'s Python 3.14
environment can import this module cleanly.

Architecture:
    ObjectTrack / GraspConstraint / ContactSchedule
        -> RobotTaskTrack (6 sparse5 bodies: pelvis, torso, l_wrist, r_wrist, l_ankle, r_ankle)
        -> SceneSpec (supports 1 robot today and N cooperative robots sharing ObjectTracks tomorrow)
        -> roto Whole-Trajectory 6D-Slot C++ SQP (roto_solver.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

SPARSE5_ORDER: tuple[str, ...] = (
    "pelvis",
    "torso",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)

FAMILIES: tuple[str, ...] = (
    "loco_stop",
    "crouch_reach",
    "bimanual_carry",
    "articulated_interact",
    "static_balance",
    "composite_task",
)

FAMILY_STAGES: dict[str, tuple[str, ...]] = {
    "loco_stop": ("walk_to_stop", "turn_in_place", "step_adjust"),
    "crouch_reach": ("crouch_pick_place", "torso_lean_reach"),
    "bimanual_carry": ("bimanual_carry_walk", "lift_and_hold"),
    "articulated_interact": ("linear_slide_pull_push", "hinge_arc_open"),
    "static_balance": (
        "static_hold_bimanual",
        "narrow_stance_reach",
        "single_leg_balance",
        "handover_wait_receive",
    ),
    "composite_task": (
        "walk_adjust_pick_carry",
        "walk_drawer_handover",
        "turn_walk_lift_turn",
        "walk_door_walk",
        "adjust_pick_carry_hold",
    ),
}

# ---------------------------------------------------------------------------
# Core Object-Centric & Multi-Robot-Ready Schema
# ---------------------------------------------------------------------------


@dataclass
class ObjectTrack:
    """World-frame trajectory of a physical or virtual manipulated object."""

    name: str
    shape: str
    size_m: tuple[float, float, float]
    pos_w: np.ndarray  # (T, 3) float64
    quat_w: np.ndarray  # (T, 4) float64 wxyz
    mass_kg: float = 0.0

    def __post_init__(self) -> None:
        self.pos_w = np.asarray(self.pos_w, dtype=np.float64)
        self.quat_w = quat_continuity_wxyz(quat_normalize_wxyz(np.asarray(self.quat_w, dtype=np.float64)))
        if self.pos_w.ndim != 2 or self.pos_w.shape[1] != 3:
            raise ValueError(f"ObjectTrack {self.name!r}: pos_w shape {self.pos_w.shape}, expected (T, 3)")
        if self.quat_w.shape != (self.pos_w.shape[0], 4):
            raise ValueError(f"ObjectTrack {self.name!r}: quat_w shape {self.quat_w.shape}, expected (T, 4)")


@dataclass
class GraspConstraint:
    """Rigid attachment between a robot wrist and an ObjectTrack when active."""

    hand: Literal["left", "right"]
    obj_name: str
    local_pos: np.ndarray  # (3,) float64 in object local frame
    local_quat: np.ndarray  # (4,) float64 wxyz in object local frame
    active: np.ndarray  # (T,) bool

    def __post_init__(self) -> None:
        if self.hand not in ("left", "right"):
            raise ValueError(f"Invalid hand {self.hand!r}; expected 'left' or 'right'")
        self.local_pos = np.asarray(self.local_pos, dtype=np.float64).reshape(3)
        self.local_quat = quat_normalize_wxyz(np.asarray(self.local_quat, dtype=np.float64).reshape(4))
        self.active = np.asarray(self.active, dtype=bool).reshape(-1)


@dataclass
class ContactSchedule:
    """Binary foot-ground stance schedule over T frames."""

    left_stance: np.ndarray  # (T,) bool
    right_stance: np.ndarray  # (T,) bool

    def __post_init__(self) -> None:
        self.left_stance = np.asarray(self.left_stance, dtype=bool).reshape(-1)
        self.right_stance = np.asarray(self.right_stance, dtype=bool).reshape(-1)
        if self.left_stance.shape != self.right_stance.shape:
            raise ValueError("left_stance and right_stance must have identical shape (T,)")


@dataclass
class RobotTaskTrack:
    """Target 6-keypoint (sparse5) 6D trajectory and contact schedule for one robot."""

    robot: str
    fps: float
    sparse5_pos: np.ndarray  # (T, 6, 3) float64
    sparse5_quat: np.ndarray  # (T, 6, 4) float64 wxyz
    contacts: ContactSchedule
    family: str
    stages: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    grasps: list[GraspConstraint] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.fps = float(self.fps)
        self.sparse5_pos = np.asarray(self.sparse5_pos, dtype=np.float64)
        self.sparse5_quat = quat_continuity_wxyz(quat_normalize_wxyz(np.asarray(self.sparse5_quat, dtype=np.float64)))
        if self.sparse5_pos.ndim != 3 or self.sparse5_pos.shape[1:] != (6, 3):
            raise ValueError(f"sparse5_pos shape {self.sparse5_pos.shape}, expected (T, 6, 3)")
        t_len = self.sparse5_pos.shape[0]
        if self.sparse5_quat.shape != (t_len, 6, 4):
            raise ValueError(f"sparse5_quat shape {self.sparse5_quat.shape}, expected ({t_len}, 6, 4)")
        if len(self.contacts.left_stance) != t_len:
            raise ValueError(f"contacts len {len(self.contacts.left_stance)} != T={t_len}")


@dataclass
class SceneSpec:
    """Multi-robot-ready scene specification with shared objects and robot task tracks."""

    scene_id: str
    fps: float
    objects: list[ObjectTrack]
    robots: list[RobotTaskTrack]


# ---------------------------------------------------------------------------
# Morphology-Normalized Robot Profiles & Nominal Standing Poses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MorphologyProfile:
    """Pure-Python morphology metadata matching ``s0_assets/*/robot.yaml``."""

    name: str
    height_m: float
    standing_pelvis_z_m: float
    arm_reach_m: float
    total_mass_kg: float
    ankle_pitch_rest_offset_deg: float
    wrist_payload_kg: float
    sparse5_bodies: tuple[str, str, str, str, str, str]
    foot_bodies: tuple[str, str]
    wrist_bodies: tuple[str, str]
    default_joint_pos: dict[str, float]


@dataclass(frozen=True)
class NominalPose:
    """Nominal grounded standing 6-keypoint pose at world origin (facing +X, feet on z=0)."""

    pos: np.ndarray  # (6, 3)
    quat: np.ndarray  # (6, 4) wxyz
    sole_z_offset: tuple[float, float]  # ankle_z - sole_z for (left, right)
    inner_foot_clearance: float  # medial gap from inner sole edge to y=0 (m)

    @property
    def z0(self) -> float:
        return float(self.pos[0, 2])

    @property
    def half_stance_y(self) -> float:
        return 0.5 * abs(float(self.pos[4, 1] - self.pos[5, 1]))


_BUILTIN_PROFILES: dict[str, MorphologyProfile] = {
    "unitree_g1": MorphologyProfile(
        name="unitree_g1",
        height_m=1.29,
        standing_pelvis_z_m=0.76,
        arm_reach_m=0.37,
        total_mass_kg=35.0,
        ankle_pitch_rest_offset_deg=0.0,
        wrist_payload_kg=1.5,
        sparse5_bodies=(
            "pelvis",
            "torso_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ),
        foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
        wrist_bodies=("left_wrist_yaw_link", "right_wrist_yaw_link"),
        default_joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
    ),
    "agibot_a3": MorphologyProfile(
        name="agibot_a3",
        height_m=1.74,
        standing_pelvis_z_m=1.07,
        arm_reach_m=0.52,
        total_mass_kg=56.8,
        ankle_pitch_rest_offset_deg=0.0,
        wrist_payload_kg=2.0,
        sparse5_bodies=(
            "pelvis_link",
            "torso_Link",
            "left_wrist_yaw_Link",
            "right_wrist_yaw_Link",
            "left_ankle_roll_Link",
            "right_ankle_roll_Link",
        ),
        foot_bodies=("left_ankle_roll_Link", "right_ankle_roll_Link"),
        wrist_bodies=("left_wrist_yaw_Link", "right_wrist_yaw_Link"),
        default_joint_pos={
            "left_hip_pitch_joint": -0.1311,
            "left_hip_roll_joint": 0.0056,
            "left_hip_yaw_joint": -0.0348,
            "left_knee_joint": 0.2468,
            "left_ankle_pitch_joint": -0.1204,
            "left_ankle_roll_joint": -0.0078,
            "right_hip_pitch_joint": -0.1311,
            "right_hip_roll_joint": -0.0056,
            "right_hip_yaw_joint": 0.0348,
            "right_knee_joint": 0.2468,
            "right_ankle_pitch_joint": -0.1204,
            "right_ankle_roll_joint": 0.0078,
            "left_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.12,
            "right_shoulder_pitch_joint": 0.3,
            "right_shoulder_roll_joint": -0.12,
            ".*_elbow_joint": 0.8,
        },
    ),
    "unitree_h2": MorphologyProfile(
        name="unitree_h2",
        height_m=1.83,
        standing_pelvis_z_m=1.01,
        arm_reach_m=0.47,
        total_mass_kg=70.0,
        ankle_pitch_rest_offset_deg=16.0,
        wrist_payload_kg=3.0,
        sparse5_bodies=(
            "pelvis",
            "torso_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_pitch_link",
            "right_ankle_pitch_link",
        ),
        foot_bodies=("left_ankle_pitch_link", "right_ankle_pitch_link"),
        wrist_bodies=("left_wrist_yaw_link", "right_wrist_yaw_link"),
        default_joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.35,
            ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
        },
    ),
}

_ROBOT_ALIASES: dict[str, str] = {
    "unitree_g1": "unitree_g1",
    "g1": "unitree_g1",
    "g1mj": "unitree_g1",
    "agibot_a3": "agibot_a3",
    "a3": "agibot_a3",
    "a3_ultra": "agibot_a3",
    "a3_ultra_t3d0": "agibot_a3",
    "unitree_h2": "unitree_h2",
    "h2": "unitree_h2",
}


def _make_default_nominal_poses() -> dict[str, NominalPose]:
    """Measured MuJoCo FK grounded standing 6-keypoint poses for G1, A3, and H2."""
    return {
        "unitree_g1": NominalPose(
            pos=np.array(
                [
                    [0.0, 0.0, 0.7585],
                    [-0.004, 0.0, 0.8025],
                    [0.0973, 0.2145, 0.7341],
                    [0.0973, -0.2145, 0.7341],
                    [-0.0014, 0.1185, 0.0368],
                    [-0.0014, -0.1185, 0.0368],
                ],
                dtype=np.float64,
            ),
            quat=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.9168, 0.0897, 0.3864, 0.0463],
                    [0.9168, -0.0897, 0.3864, -0.0463],
                    [1.0, 0.0, -0.003, 0.0],
                    [1.0, 0.0, -0.003, 0.0],
                ],
                dtype=np.float64,
            ),
            sole_z_offset=(0.0354, 0.0354),
            inner_foot_clearance=0.0808,
        ),
        "agibot_a3": NominalPose(
            pos=np.array(
                [
                    [0.0, 0.0, 1.0709],
                    [-0.020, 0.0, 1.0759],
                    [0.0350, 0.2740, 0.8849],
                    [0.0350, -0.2740, 0.8849],
                    [0.0018, 0.1307, 0.0697],
                    [0.0018, -0.1307, 0.0697],
                ],
                dtype=np.float64,
            ),
            quat=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.8509, 0.0530, 0.5219, 0.0268],
                    [0.8509, -0.0530, 0.5219, -0.0268],
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            sole_z_offset=(0.0686, 0.0686),
            inner_foot_clearance=0.0740,
        ),
        "unitree_h2": NominalPose(
            pos=np.array(
                [
                    [0.0, 0.0, 1.0326],
                    [0.0, 0.0, 1.1556],
                    [-0.0107, 0.2651, 1.0535],
                    [-0.0107, -0.2651, 1.0535],
                    [-0.0457, 0.0743, 0.0574],
                    [-0.0457, -0.0743, 0.0574],
                ],
                dtype=np.float64,
            ),
            quat=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.8172, 0.0672, 0.5687, 0.0654],
                    [0.8172, -0.0672, 0.5687, -0.0654],
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            sole_z_offset=(0.0543, 0.0543),
            inner_foot_clearance=0.0690,
        ),
    }


_DEFAULT_NOMINAL_POSES = _make_default_nominal_poses()


def canonical_robot_name(robot: str) -> str:
    key = str(robot).strip().lower()
    if key in _ROBOT_ALIASES:
        return _ROBOT_ALIASES[key]
    raise KeyError(f"Unknown robot {robot!r}; supported: {sorted(_BUILTIN_PROFILES.keys())}")


def get_robot_profile(robot: str) -> MorphologyProfile:
    """Return morphology profile for any supported robot name or alias."""
    return _BUILTIN_PROFILES[canonical_robot_name(robot)]


def get_default_nominal_pose(robot: str) -> NominalPose:
    """Return built-in FK-measured grounded standing NominalPose for a robot."""
    return _DEFAULT_NOMINAL_POSES[canonical_robot_name(robot)]


def profile_from_s0_spec(spec: Any) -> MorphologyProfile:
    """Build a MorphologyProfile directly from an ``s0_assets.registry.S0RobotSpec``."""
    m = spec.morphology
    return MorphologyProfile(
        name=str(spec.name),
        height_m=float(m.height_m),
        standing_pelvis_z_m=float(m.standing_pelvis_z_m),
        arm_reach_m=float(m.arm_reach_m),
        total_mass_kg=float(m.total_mass_kg),
        ankle_pitch_rest_offset_deg=float(m.ankle_pitch_rest_offset_deg),
        wrist_payload_kg=float(m.wrist_payload_kg),
        sparse5_bodies=tuple(spec.sparse5_bodies),
        foot_bodies=tuple(spec.foot_bodies),
        wrist_bodies=tuple(spec.wrist_bodies),
        default_joint_pos=dict(spec.default_joint_pos),
    )


# ---------------------------------------------------------------------------
# Quaternion & C^2 Spline Primitives (pure NumPy/SciPy, wxyz convention)
# ---------------------------------------------------------------------------


def quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, 1e-12)


def quat_continuity_wxyz(q: np.ndarray) -> np.ndarray:
    """Ensure consecutive frames along axis 0 stay in the same quaternion hemisphere."""
    arr = np.asarray(q, dtype=np.float64).copy()
    if arr.ndim == 2:
        for t in range(1, arr.shape[0]):
            if float(np.dot(arr[t - 1], arr[t])) < 0.0:
                arr[t] = -arr[t]
    elif arr.ndim == 3:
        for t in range(1, arr.shape[0]):
            dots = np.sum(arr[t - 1] * arr[t], axis=-1, keepdims=True)
            arr[t] = np.where(dots < 0.0, -arr[t], arr[t])
    return arr


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    arr = quat_normalize_wxyz(q)
    out = arr.copy()
    out[..., 1:4] = -out[..., 1:4]
    return out


def quat_from_euler_xyz(euler: np.ndarray) -> np.ndarray:
    e = np.asarray(euler, dtype=np.float64)
    shape = e.shape[:-1]
    xyzw = Rotation.from_euler("xyz", e.reshape(-1, 3), degrees=False).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, 0:3]], axis=-1)
    return quat_normalize_wxyz(wxyz.reshape(*shape, 4))


def quat_from_yaw(yaw: np.ndarray | float) -> np.ndarray:
    y = np.asarray(yaw, dtype=np.float64)
    half = 0.5 * y
    zeros = np.zeros_like(half)
    return np.stack([np.cos(half), zeros, zeros, np.sin(half)], axis=-1)


def rot_z_2d(yaw: np.ndarray | float, xy: np.ndarray) -> np.ndarray:
    """Rotate 2D or 3D local vector(s) around +Z by yaw."""
    c = np.cos(yaw)
    s = np.sin(yaw)
    x = xy[..., 0]
    y = xy[..., 1]
    rx = c * x - s * y
    ry = s * x + c * y
    if xy.shape[-1] == 2:
        return np.stack([rx, ry], axis=-1)
    return np.stack([rx, ry, np.broadcast_to(xy[..., 2], rx.shape)], axis=-1)


def quat_rotate_vec(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) v by unit quaternion(s) q_wxyz."""
    q = quat_normalize_wxyz(q_wxyz)
    w = q[..., 0:1]
    u = q[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def min_jerk(tau: np.ndarray) -> np.ndarray:
    """C^2 quintic minimum-jerk polynomial s(tau) with zero 1st & 2nd derivatives at 0 and 1."""
    t = np.clip(tau, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


def c2_bell(tau: np.ndarray) -> np.ndarray:
    """C^2 swing-height bell curve b(tau) = 64 tau^3 (1-tau)^3, peak 1 at 0.5, b=b'=b''=0 at 0,1."""
    t = np.clip(tau, 0.0, 1.0)
    return 64.0 * (t**3) * ((1.0 - t) ** 3)


def c2_excursion_with_plateaus(
    times: np.ndarray,
    rest_val: np.ndarray,
    blocks: list[tuple[float, float, list[np.ndarray]]],
) -> np.ndarray:
    """True C^2 quintic-Hermite (BPoly) excursion returning to rest_val with zero vel & acc at hold joins."""
    dim = int(rest_val.shape[0])
    out = np.broadcast_to(rest_val, (times.shape[0], dim)).copy()
    for t0, t1, waypoints in blocks:
        if t1 <= t0 + 1e-6 or not waypoints:
            continue
        pts = [rest_val, *waypoints, rest_val]
        knots = np.linspace(t0, t1, len(pts))
        y = np.stack(pts, axis=0)  # (M, dim)
        n_k = len(pts)
        # Smooth finite-difference velocities at interior knots, exact 0 vel & 0 acc at hold endpoints
        vels = np.zeros_like(y)
        accs = np.zeros_like(y)
        for k in range(1, n_k - 1):
            vels[k] = (y[k + 1] - y[k - 1]) / max(knots[k + 1] - knots[k - 1], 1e-9)
        mask = (times >= t0) & (times <= t1)
        if not np.any(mask):
            continue
        t_sub = times[mask]
        for d in range(dim):
            yi = [[float(y[k, d]), float(vels[k, d]), float(accs[k, d])] for k in range(n_k)]
            poly = BPoly.from_derivatives(knots, yi)
            out[mask, d] = poly(t_sub)
    return out


# ---------------------------------------------------------------------------
# Composable World State & Smooth Stage Builder
# ---------------------------------------------------------------------------


@dataclass
class RobotState:
    """Instantaneous quasi-static double-support state at stage boundaries."""

    pelvis_xy: np.ndarray  # (2,)
    pelvis_z: float
    yaw: float
    lfoot_xy: np.ndarray  # (2,)
    lfoot_yaw: float
    rfoot_xy: np.ndarray  # (2,)
    rfoot_yaw: float
    carrying_obj: str | None = None
    carry_box_size: tuple[float, float, float] | None = None
    carry_box_mass: float = 0.0
    carry_local_pos_l: np.ndarray | None = None
    carry_local_pos_r: np.ndarray | None = None
    carry_local_quat_l: np.ndarray | None = None
    carry_local_quat_r: np.ndarray | None = None
    carry_rel_pelvis: np.ndarray | None = None  # box center in robot heading frame (dx, dy, dz)

    def copy(self) -> RobotState:
        return RobotState(
            pelvis_xy=self.pelvis_xy.copy(),
            pelvis_z=float(self.pelvis_z),
            yaw=float(self.yaw),
            lfoot_xy=self.lfoot_xy.copy(),
            lfoot_yaw=float(self.lfoot_yaw),
            rfoot_xy=self.rfoot_xy.copy(),
            rfoot_yaw=float(self.rfoot_yaw),
            carrying_obj=self.carrying_obj,
            carry_box_size=self.carry_box_size,
            carry_box_mass=float(self.carry_box_mass),
            carry_local_pos_l=None if self.carry_local_pos_l is None else self.carry_local_pos_l.copy(),
            carry_local_pos_r=None if self.carry_local_pos_r is None else self.carry_local_pos_r.copy(),
            carry_local_quat_l=None if self.carry_local_quat_l is None else self.carry_local_quat_l.copy(),
            carry_local_quat_r=None if self.carry_local_quat_r is None else self.carry_local_quat_r.copy(),
            carry_rel_pelvis=None if self.carry_rel_pelvis is None else self.carry_rel_pelvis.copy(),
        )


@dataclass
class StageChunk:
    """Time-series output of one composable stage before stitching."""

    name: str
    sparse5_pos: np.ndarray  # (T, 6, 3)
    sparse5_quat: np.ndarray  # (T, 6, 4)
    left_stance: np.ndarray  # (T,) bool
    right_stance: np.ndarray  # (T,) bool
    end_state: RobotState
    objects: dict[str, tuple[str, tuple[float, float, float], float, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )  # name -> (shape, size_m, mass_kg, pos_w (T,3), quat_w (T,4))
    grasps: list[tuple[Literal["left", "right"], str, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=list
    )  # (hand, obj_name, local_pos, local_quat, active (T,))


def _initial_state(nom: NominalPose, xy0: tuple[float, float] = (0.0, 0.0), yaw0: float = 0.0) -> RobotState:
    base_xy = np.array(xy0, dtype=np.float64)
    lf_xy = base_xy + rot_z_2d(yaw0, nom.pos[4, :2])
    rf_xy = base_xy + rot_z_2d(yaw0, nom.pos[5, :2])
    pel_xy = base_xy + rot_z_2d(yaw0, nom.pos[0, :2])
    return RobotState(
        pelvis_xy=pel_xy,
        pelvis_z=nom.z0,
        yaw=float(yaw0),
        lfoot_xy=lf_xy,
        lfoot_yaw=float(yaw0),
        rfoot_xy=rf_xy,
        rfoot_yaw=float(yaw0),
    )


def _nominal_foot_xy_from_pelvis(pel_xy: np.ndarray, yaw: float, nom: NominalPose, side: str, widen: float = 0.0) -> np.ndarray:
    idx = 4 if side == "left" else 5
    local = nom.pos[idx, :2].copy()
    local[1] += widen if side == "left" else -widen
    return pel_xy + rot_z_2d(yaw, local)


def _world_from_heading(
    pelvis_pos: np.ndarray,
    yaw: np.ndarray,
    local_offset: np.ndarray,
) -> np.ndarray:
    """Transform heading-frame offset(s) relative to pelvis_pos(T, 3) & yaw(T,) into world coords."""
    return pelvis_pos + rot_z_2d(yaw, local_offset)


def _compose_body_quat(
    yaw: np.ndarray,
    local_euler: np.ndarray,
    nom_quat: np.ndarray,
) -> np.ndarray:
    """Compose heading yaw * local_euler * nominal_body_quat -> (T, 4) wxyz."""
    q_yaw = quat_from_yaw(yaw)
    q_loc = quat_from_euler_xyz(local_euler)
    q_nom = np.broadcast_to(quat_normalize_wxyz(nom_quat), q_yaw.shape)
    return quat_continuity_wxyz(quat_mul_wxyz(quat_mul_wxyz(q_yaw, q_loc), q_nom))


def _default_wrist_rel_pelvis(nom: NominalPose) -> tuple[np.ndarray, np.ndarray]:
    return (nom.pos[2] - nom.pos[0]).copy(), (nom.pos[3] - nom.pos[0]).copy()


def _default_torso_rel_pelvis(nom: NominalPose) -> np.ndarray:
    return (nom.pos[1] - nom.pos[0]).copy()


def _make_carry_box_spec(
    prof: MorphologyProfile,
    nom: NominalPose,
    rng: np.random.Generator,
) -> tuple[tuple[float, float, float], float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute morphology-scaled box dimensions, grasp offsets, and carry position in heading frame."""
    h_scale = prof.height_m / 1.60
    bx = float(rng.uniform(0.16, 0.24) * h_scale)
    # Match nominal wrist width comfortably so arms hold the box naturally without shoulder strain
    nom_w_y = abs(float(nom.pos[2, 1]))
    by = float(np.clip(rng.uniform(1.15, 1.50) * nom_w_y, 0.22 * h_scale, 2.0 * nom_w_y))
    bz = float(rng.uniform(0.16, 0.24) * h_scale)
    mass = float(rng.uniform(0.6, min(3.5, 1.6 * prof.wrist_payload_kg)))

    # Box center in heading frame relative to pelvis
    lw_rel, _ = _default_wrist_rel_pelvis(nom)
    dx = float(np.clip(lw_rel[0] + 0.42 * prof.arm_reach_m, 0.20, 0.34 * h_scale + 0.10))
    dz = float(np.clip(lw_rel[2] + 0.14 * prof.arm_reach_m, -0.05, 0.16 * h_scale))
    carry_rel = np.array([dx, 0.0, dz], dtype=np.float64)

    local_pos_l = np.array([0.0, +0.5 * by, 0.0], dtype=np.float64)
    local_pos_r = np.array([0.0, -0.5 * by, 0.0], dtype=np.float64)
    # Gentle inward wrist orientation relative to nominal wrist pose (safe for H2 ±0.58 rad wrist pitch!)
    local_quat_l = quat_mul_wxyz(quat_from_euler_xyz(np.array([0.0, -0.18, -0.15])), nom.quat[2])
    local_quat_r = quat_mul_wxyz(quat_from_euler_xyz(np.array([0.0, -0.18, +0.15])), nom.quat[3])
    return (bx, by, bz), mass, local_pos_l, local_pos_r, local_quat_l, local_quat_r, carry_rel


def _apply_carry_if_active(
    state: RobotState,
    pelvis_pos: np.ndarray,
    yaw: np.ndarray,
    torso_euler: np.ndarray,
    lw_pos: np.ndarray,
    lw_quat: np.ndarray,
    rw_pos: np.ndarray,
    rw_quat: np.ndarray,
    objects: dict[str, tuple[str, tuple[float, float, float], float, np.ndarray, np.ndarray]],
    grasps: list[tuple[Literal["left", "right"], str, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """If ``state.carrying_obj`` is active, lock both wrists to the carried ObjectTrack."""
    if not state.carrying_obj or state.carry_rel_pelvis is None or state.carry_box_size is None:
        return
    t_len = len(pelvis_pos)
    obj_pos = _world_from_heading(pelvis_pos, yaw, np.broadcast_to(state.carry_rel_pelvis, (t_len, 3)))
    # Slight pitch coupling with torso pitch
    obj_euler = np.zeros((t_len, 3), dtype=np.float64)
    obj_euler[:, 1] = 0.5 * torso_euler[:, 1]
    obj_quat = quat_continuity_wxyz(quat_mul_wxyz(quat_from_yaw(yaw), quat_from_euler_xyz(obj_euler)))

    assert state.carry_local_pos_l is not None and state.carry_local_pos_r is not None
    assert state.carry_local_quat_l is not None and state.carry_local_quat_r is not None

    lw_pos[:] = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(state.carry_local_pos_l, (t_len, 3)))
    rw_pos[:] = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(state.carry_local_pos_r, (t_len, 3)))
    lw_quat[:] = quat_continuity_wxyz(quat_mul_wxyz(obj_quat, np.broadcast_to(state.carry_local_quat_l, (t_len, 4))))
    rw_quat[:] = quat_continuity_wxyz(quat_mul_wxyz(obj_quat, np.broadcast_to(state.carry_local_quat_r, (t_len, 4))))

    objects[state.carrying_obj] = ("box", state.carry_box_size, state.carry_box_mass, obj_pos, obj_quat)
    active = np.ones(t_len, dtype=bool)
    grasps.append(("left", state.carrying_obj, state.carry_local_pos_l.copy(), state.carry_local_quat_l.copy(), active))
    grasps.append(("right", state.carrying_obj, state.carry_local_pos_r.copy(), state.carry_local_quat_r.copy(), active))


# ---------------------------------------------------------------------------
# Core Stepping & Locomotion Primitive (Geometric Balance + C^2 Swing Arcs)
# ---------------------------------------------------------------------------


def _synthesize_footsteps(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    steps: list[tuple[Literal["left", "right"], np.ndarray, float]],
    *,
    stage_name: str,
    step_dur: float | None = None,
    shift_dur: float | None = None,
    hold_after_s: float = 1.6,
    lift_frac: float = 0.075,
    arm_swing_amp: float = 0.14,
) -> StageChunk:
    """Execute a sequence of alternating footsteps with geometric CoM balance and crisp stop hold.

    Each entry in ``steps`` is ``(swing_side, target_foot_xy, target_foot_yaw)``.
    """
    froude = math.sqrt(prof.height_m / 1.50)
    t_shift = (0.32 * froude) if shift_dur is None else float(shift_dur)
    t_swing = (0.62 * froude) if step_dur is None else float(step_dur)
    t_settle = 0.38 * froude
    t_hold = max(0.3, float(hold_after_s))
    lift_h = float(np.clip(lift_frac * prof.height_m, 0.07, 0.18))
    ankle_off = math.radians(prof.ankle_pitch_rest_offset_deg)

    # Pre-plan phase timeline
    # Initial short settle (0.25s) -> for each step: weight shift + swing -> recenter + hold
    t_init = 0.25
    cur_l_xy = state.lfoot_xy.copy()
    cur_r_xy = state.rfoot_xy.copy()
    cur_l_yaw = float(state.lfoot_yaw)
    cur_r_yaw = float(state.rfoot_yaw)
    cur_pel_xy = state.pelvis_xy.copy()
    cur_yaw = float(state.yaw)

    phases: list[dict[str, Any]] = []
    t_cur = 0.0

    # Initial hold
    phases.append(
        {
            "kind": "hold",
            "t0": t_cur,
            "t1": t_cur + t_init,
            "pel_xy0": cur_pel_xy.copy(),
            "pel_xy1": cur_pel_xy.copy(),
            "yaw0": cur_yaw,
            "yaw1": cur_yaw,
            "l_xy0": cur_l_xy.copy(),
            "l_xy1": cur_l_xy.copy(),
            "l_yaw0": cur_l_yaw,
            "l_yaw1": cur_l_yaw,
            "r_xy0": cur_r_xy.copy(),
            "r_xy1": cur_r_xy.copy(),
            "r_yaw0": cur_r_yaw,
            "r_yaw1": cur_r_yaw,
            "l_st": True,
            "r_st": True,
            "swing": None,
        }
    )
    t_cur += t_init

    for side, tgt_xy, tgt_yaw in steps:
        stance_xy = cur_r_xy if side == "left" else cur_l_xy
        # Double-support pre-swing shift: move pelvis XY over the stance foot support region
        mid_before = 0.5 * (cur_l_xy + cur_r_xy)
        pel_shift_xy = mid_before + 0.72 * (stance_xy - mid_before)

        # Weight-shift double support phase
        phases.append(
            {
                "kind": "shift",
                "t0": t_cur,
                "t1": t_cur + t_shift,
                "pel_xy0": cur_pel_xy.copy(),
                "pel_xy1": pel_shift_xy.copy(),
                "yaw0": cur_yaw,
                "yaw1": cur_yaw,
                "l_xy0": cur_l_xy.copy(),
                "l_xy1": cur_l_xy.copy(),
                "l_yaw0": cur_l_yaw,
                "l_yaw1": cur_l_yaw,
                "r_xy0": cur_r_xy.copy(),
                "r_xy1": cur_r_xy.copy(),
                "r_yaw0": cur_r_yaw,
                "r_yaw1": cur_r_yaw,
                "l_st": True,
                "r_st": True,
                "swing": None,
            }
        )
        t_cur += t_shift
        cur_pel_xy = pel_shift_xy.copy()

        # Swing phase (single support): keep pelvis XY anchored over the stance foot support region;
        # only transfer back to the two-foot midpoint after touchdown (next shift or settle phase).
        next_l_xy = tgt_xy.copy() if side == "left" else cur_l_xy.copy()
        next_r_xy = tgt_xy.copy() if side == "right" else cur_r_xy.copy()
        next_l_yaw = float(tgt_yaw) if side == "left" else cur_l_yaw
        next_r_yaw = float(tgt_yaw) if side == "right" else cur_r_yaw
        mid_after = 0.5 * (next_l_xy + next_r_xy)
        pel_end_swing = 0.80 * stance_xy + 0.20 * mid_after
        next_yaw = _angle_mid(next_l_yaw, next_r_yaw)

        phases.append(
            {
                "kind": "swing",
                "t0": t_cur,
                "t1": t_cur + t_swing,
                "pel_xy0": cur_pel_xy.copy(),
                "pel_xy1": pel_end_swing.copy(),
                "yaw0": cur_yaw,
                "yaw1": next_yaw,
                "l_xy0": cur_l_xy.copy(),
                "l_xy1": next_l_xy.copy(),
                "l_yaw0": cur_l_yaw,
                "l_yaw1": next_l_yaw,
                "r_xy0": cur_r_xy.copy(),
                "r_xy1": next_r_xy.copy(),
                "r_yaw0": cur_r_yaw,
                "r_yaw1": next_r_yaw,
                "l_st": side == "right",
                "r_st": side == "left",
                "swing": side,
            }
        )
        t_cur += t_swing
        cur_l_xy, cur_r_xy = next_l_xy, next_r_xy
        cur_l_yaw, cur_r_yaw = next_l_yaw, next_r_yaw
        cur_pel_xy, cur_yaw = pel_end_swing, next_yaw

    # Recenter pelvis over final foot midpoint
    final_mid = 0.5 * (cur_l_xy + cur_r_xy)
    final_yaw = _angle_mid(cur_l_yaw, cur_r_yaw)
    # Account for nominal pelvis-to-feet X offset (e.g. H2 ankles are at x=-0.0457)
    foot_mid_local_x = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    pel_local_offset = np.array([-foot_mid_local_x, 0.0], dtype=np.float64)
    final_pel_xy = final_mid + rot_z_2d(final_yaw, pel_local_offset)

    phases.append(
        {
            "kind": "settle",
            "t0": t_cur,
            "t1": t_cur + t_settle,
            "pel_xy0": cur_pel_xy.copy(),
            "pel_xy1": final_pel_xy.copy(),
            "yaw0": cur_yaw,
            "yaw1": final_yaw,
            "l_xy0": cur_l_xy.copy(),
            "l_xy1": cur_l_xy.copy(),
            "l_yaw0": cur_l_yaw,
            "l_yaw1": cur_l_yaw,
            "r_xy0": cur_r_xy.copy(),
            "r_xy1": cur_r_xy.copy(),
            "r_yaw0": cur_r_yaw,
            "r_yaw1": cur_r_yaw,
            "l_st": True,
            "r_st": True,
            "swing": None,
        }
    )
    t_cur += t_settle

    # Crisp zero-slip stop hold
    phases.append(
        {
            "kind": "hold",
            "t0": t_cur,
            "t1": t_cur + t_hold,
            "pel_xy0": final_pel_xy.copy(),
            "pel_xy1": final_pel_xy.copy(),
            "yaw0": final_yaw,
            "yaw1": final_yaw,
            "l_xy0": cur_l_xy.copy(),
            "l_xy1": cur_l_xy.copy(),
            "l_yaw0": cur_l_yaw,
            "l_yaw1": cur_l_yaw,
            "r_xy0": cur_r_xy.copy(),
            "r_xy1": cur_r_xy.copy(),
            "r_yaw0": cur_r_yaw,
            "r_yaw1": cur_r_yaw,
            "l_st": True,
            "r_st": True,
            "swing": None,
        }
    )
    total_dur = t_cur + t_hold

    num_frames = max(2, int(round(total_dur * fps)) + 1)
    times = np.linspace(0.0, total_dur, num_frames)

    pelvis_pos = np.zeros((num_frames, 3), dtype=np.float64)
    pelvis_pos[:, 2] = nom.z0
    yaw = np.zeros(num_frames, dtype=np.float64)
    lfoot_pos = np.zeros((num_frames, 3), dtype=np.float64)
    rfoot_pos = np.zeros((num_frames, 3), dtype=np.float64)
    lfoot_pos[:, 2] = nom.pos[4, 2]
    rfoot_pos[:, 2] = nom.pos[5, 2]
    lfoot_yaw = np.zeros(num_frames, dtype=np.float64)
    rfoot_yaw = np.zeros(num_frames, dtype=np.float64)
    lfoot_pitch = np.zeros(num_frames, dtype=np.float64)
    rfoot_pitch = np.zeros(num_frames, dtype=np.float64)
    left_stance = np.ones(num_frames, dtype=bool)
    right_stance = np.ones(num_frames, dtype=bool)
    arm_swing_phase = np.zeros(num_frames, dtype=np.float64)  # +1 left-forward, -1 right-forward

    for ph in phases:
        t0, t1 = ph["t0"], ph["t1"]
        mask = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
        if not np.any(mask):
            continue
        tau = (times[mask] - t0) / max(t1 - t0, 1e-9)
        s = min_jerk(tau)

        pelvis_pos[mask, :2] = ph["pel_xy0"][None, :] + s[:, None] * (ph["pel_xy1"] - ph["pel_xy0"])[None, :]
        yaw[mask] = ph["yaw0"] + s * _angle_diff(ph["yaw1"], ph["yaw0"])
        lfoot_pos[mask, :2] = ph["l_xy0"][None, :] + s[:, None] * (ph["l_xy1"] - ph["l_xy0"])[None, :]
        rfoot_pos[mask, :2] = ph["r_xy0"][None, :] + s[:, None] * (ph["r_xy1"] - ph["r_xy0"])[None, :]
        lfoot_yaw[mask] = ph["l_yaw0"] + s * _angle_diff(ph["l_yaw1"], ph["l_yaw0"])
        rfoot_yaw[mask] = ph["r_yaw0"] + s * _angle_diff(ph["r_yaw1"], ph["r_yaw0"])
        left_stance[mask] = ph["l_st"]
        right_stance[mask] = ph["r_st"]

    # Smooth walking-height knee margin + exact Pythagorean leg-reach compliance so tall
    # nearly-straight-leg robots (A3, H2) never hit straight-knee kinematic singularity mid-stride!
    t_walk_start = phases[1]["t0"] if len(phases) > 2 else 0.0
    t_walk_end = phases[-1]["t0"] if len(phases) >= 2 else total_dur
    walk_env = np.zeros(num_frames, dtype=np.float64)
    if t_walk_end > t_walk_start + 1e-4:
        t_ramp = min(0.45, 0.25 * (t_walk_end - t_walk_start))
        m_up = (times >= t_walk_start) & (times < t_walk_start + t_ramp)
        walk_env[m_up] = min_jerk((times[m_up] - t_walk_start) / max(t_ramp, 1e-6))
        m_mid = (times >= t_walk_start + t_ramp) & (times <= t_walk_end - t_ramp)
        walk_env[m_mid] = 1.0
        m_dn = (times > t_walk_end - t_ramp) & (times <= t_walk_end)
        walk_env[m_dn] = 1.0 - min_jerk((times[m_dn] - (t_walk_end - t_ramp)) / max(t_ramp, 1e-6))

    # Effective vertical leg length from pelvis to ankle
    leg_len = max(0.35, float(nom.z0 - 0.5 * (nom.pos[4, 2] + nom.pos[5, 2])))
    nom_d_l = float(np.linalg.norm(nom.pos[0, :2] - nom.pos[4, :2]))
    nom_d_r = float(np.linalg.norm(nom.pos[0, :2] - nom.pos[5, :2]))
    d_l = np.linalg.norm(pelvis_pos[:, :2] - lfoot_pos[:, :2], axis=-1)
    d_r = np.linalg.norm(pelvis_pos[:, :2] - rfoot_pos[:, :2], axis=-1)
    # Continuous Pythagorean drop over both feet (zero discontinuity at liftoff/touchdown)
    base_h_l = math.sqrt(max(leg_len**2 - nom_d_l**2, 0.04))
    base_h_r = math.sqrt(max(leg_len**2 - nom_d_r**2, 0.04))
    drop_l = np.maximum(0.0, base_h_l - np.sqrt(np.maximum(leg_len**2 - d_l**2, 0.04)))
    drop_r = np.maximum(0.0, base_h_r - np.sqrt(np.maximum(leg_len**2 - d_r**2, 0.04)))
    # Smooth max via log-sum-exp / softplus blend + 3.5% walking knee-bend margin
    raw_drop = np.sqrt(0.5 * (drop_l**2 + drop_r**2) + np.maximum(drop_l, drop_r) ** 2) * (1.0 / math.sqrt(1.5))
    pelvis_pos[:, 2] = nom.z0 - 0.035 * nom.z0 * walk_env - 1.15 * raw_drop

    for ph in phases:
        if ph["swing"] is not None:
            t0, t1 = ph["t0"], ph["t1"]
            mask = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
            if not np.any(mask):
                continue
            tau = (times[mask] - t0) / max(t1 - t0, 1e-9)
            bell = c2_bell(tau)
            if ph["swing"] == "left":
                lfoot_pos[mask, 2] = nom.pos[4, 2] + lift_h * bell
                lfoot_pitch[mask] = (0.08 + 0.35 * ankle_off) * bell
                arm_swing_phase[mask] = -bell
            else:
                rfoot_pos[mask, 2] = nom.pos[5, 2] + lift_h * bell
                rfoot_pitch[mask] = (0.08 + 0.35 * ankle_off) * bell
                arm_swing_phase[mask] = +bell

    # Assemble 6 sparse5 poses
    zero3 = np.zeros((num_frames, 3), dtype=np.float64)
    torso_euler = np.zeros((num_frames, 3), dtype=np.float64)
    # Mild natural torso yaw counter-rotation during walking
    torso_euler[:, 2] = -0.05 * arm_swing_phase
    pelvis_quat = _compose_body_quat(yaw, zero3, nom.quat[0])
    torso_pos = _world_from_heading(pelvis_pos, yaw, np.broadcast_to(_default_torso_rel_pelvis(nom), (num_frames, 3)))
    torso_quat = _compose_body_quat(yaw, torso_euler, nom.quat[1])

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_local = np.broadcast_to(lw_rel0, (num_frames, 3)).copy()
    rw_local = np.broadcast_to(rw_rel0, (num_frames, 3)).copy()
    swing_dx = arm_swing_amp * prof.arm_reach_m * arm_swing_phase
    lw_local[:, 0] += swing_dx
    rw_local[:, 0] -= swing_dx
    lw_local[:, 2] += 0.04 * prof.arm_reach_m * np.abs(arm_swing_phase)
    rw_local[:, 2] += 0.04 * prof.arm_reach_m * np.abs(arm_swing_phase)
    lw_pos = _world_from_heading(pelvis_pos, yaw, lw_local)
    rw_pos = _world_from_heading(pelvis_pos, yaw, rw_local)

    lw_e = np.zeros((num_frames, 3), dtype=np.float64)
    rw_e = np.zeros((num_frames, 3), dtype=np.float64)
    lw_e[:, 1] = -0.15 * arm_swing_phase
    rw_e[:, 1] = +0.15 * arm_swing_phase
    lw_quat = _compose_body_quat(yaw, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw, rw_e, nom.quat[3])

    lf_e = np.zeros((num_frames, 3), dtype=np.float64)
    rf_e = np.zeros((num_frames, 3), dtype=np.float64)
    lf_e[:, 1] = lfoot_pitch
    rf_e[:, 1] = rfoot_pitch
    lfoot_quat = _compose_body_quat(lfoot_yaw, lf_e, nom.quat[4])
    rfoot_quat = _compose_body_quat(rfoot_yaw, rf_e, nom.quat[5])

    objects: dict[str, tuple[str, tuple[float, float, float], float, np.ndarray, np.ndarray]] = {}
    grasps: list[tuple[Literal["left", "right"], str, np.ndarray, np.ndarray, np.ndarray]] = []
    _apply_carry_if_active(state, pelvis_pos, yaw, torso_euler, lw_pos, lw_quat, rw_pos, rw_quat, objects, grasps)

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))

    end_state = state.copy()
    end_state.pelvis_xy = final_pel_xy.copy()
    end_state.pelvis_z = nom.z0
    end_state.yaw = final_yaw
    end_state.lfoot_xy = cur_l_xy.copy()
    end_state.lfoot_yaw = cur_l_yaw
    end_state.rfoot_xy = cur_r_xy.copy()
    end_state.rfoot_yaw = cur_r_yaw

    return StageChunk(
        name=stage_name,
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=left_stance,
        right_stance=right_stance,
        end_state=end_state,
        objects=objects,
        grasps=grasps,
    )


def _angle_diff(a: float, b: float) -> float:
    return float((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _angle_mid(a: float, b: float) -> float:
    return float(b + 0.5 * _angle_diff(a, b))


# ---------------------------------------------------------------------------
# Family 1: loco_stop (walk_to_stop, turn_in_place, step_adjust)
# ---------------------------------------------------------------------------


def _stage_walk_to_stop(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    dist_range: tuple[float, float] = (0.5, 2.2),
    hold_s: float | None = None,
    stage_name: str = "walk_to_stop",
) -> StageChunk:
    dist_m = float(rng.uniform(dist_range[0], dist_range[1])) * (prof.height_m / 1.55)
    dist_m = float(np.clip(dist_m, 0.45, 2.30))
    step_len = float(rng.uniform(0.18, 0.25) * prof.height_m)
    n_strides = max(2, int(round(dist_m / step_len)))
    actual_step = dist_m / n_strides
    # Slight lateral widening on narrow-hipped robots (H2) for guaranteed collision clearance
    widen = 0.015 if nom.half_stance_y < 0.095 else 0.0

    yaw = state.yaw
    fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    start_side: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = []

    base_mid = 0.5 * (state.lfoot_xy + state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    cur_center = base_mid - rot_z_2d(yaw, np.array([foot_x0, 0.0]))

    for i in range(n_strides):
        side: Literal["left", "right"] = start_side if (i % 2 == 0) else ("right" if start_side == "left" else "left")
        prog = (i + 1) * actual_step
        tgt_xy = _nominal_foot_xy_from_pelvis(cur_center + prog * fwd, yaw, nom, side, widen=widen)
        steps.append((side, tgt_xy, yaw))
    # Final closing step so both feet end aligned side-by-side
    close_side: Literal["left", "right"] = "right" if steps[-1][0] == "left" else "left"
    steps.append((close_side, _nominal_foot_xy_from_pelvis(cur_center + dist_m * fwd, yaw, nom, close_side, widen=widen), yaw))

    hold = float(rng.uniform(1.5, 2.6)) if hold_s is None else float(hold_s)
    return _synthesize_footsteps(state, prof, nom, fps, steps, stage_name=stage_name, hold_after_s=hold)


def _stage_turn_in_place(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    angle_deg: float | None = None,
    hold_s: float | None = None,
) -> StageChunk:
    if angle_deg is None:
        mag = float(rng.uniform(45.0, 180.0))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        angle_rad = math.radians(sign * mag)
    else:
        angle_rad = math.radians(float(angle_deg))

    max_step_yaw = math.radians(32.0)
    n_pairs = max(1, int(math.ceil(abs(angle_rad) / max_step_yaw)))
    widen = 0.018 if nom.half_stance_y < 0.095 else 0.005

    base_mid = 0.5 * (state.lfoot_xy + state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    pivot_xy = base_mid - rot_z_2d(state.yaw, np.array([foot_x0, 0.0]))

    # Lead with outer foot of the turn so legs never cross
    first_side: Literal["left", "right"] = "left" if angle_rad >= 0.0 else "right"
    second_side: Literal["left", "right"] = "right" if first_side == "left" else "left"

    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = []
    for k in range(1, n_pairs + 1):
        y_k = state.yaw + angle_rad * (k / n_pairs)
        steps.append((first_side, _nominal_foot_xy_from_pelvis(pivot_xy, y_k, nom, first_side, widen=widen), y_k))
        steps.append((second_side, _nominal_foot_xy_from_pelvis(pivot_xy, y_k, nom, second_side, widen=widen), y_k))

    hold = float(rng.uniform(1.5, 2.2)) if hold_s is None else float(hold_s)
    return _synthesize_footsteps(
        state, prof, nom, fps, steps, stage_name="turn_in_place", hold_after_s=hold, arm_swing_amp=0.06
    )


def _stage_step_adjust(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    hold_s: float | None = None,
    n_pairs: int = 2,
) -> StageChunk:
    """Lateral and/or backward micro-stepping near a virtual workbench."""
    yaw = state.yaw
    lat_sign = 1.0 if rng.random() < 0.5 else -1.0
    scale_n = 0.55 if n_pairs == 1 else 1.0
    dx = float(rng.uniform(-0.26, 0.10) * scale_n * (prof.height_m / 1.55))
    dy = float(lat_sign * rng.uniform(0.16, 0.32) * scale_n * (prof.height_m / 1.55))
    widen = 0.015 if nom.half_stance_y < 0.095 else 0.0

    base_mid = 0.5 * (state.lfoot_xy + state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    start_center = base_mid - rot_z_2d(yaw, np.array([foot_x0, 0.0]))
    delta_w = rot_z_2d(yaw, np.array([dx, dy], dtype=np.float64))

    # Lead with the foot on the side of lateral motion so feet never cross!
    lead: Literal["left", "right"] = "left" if dy >= 0.0 else "right"
    trail: Literal["left", "right"] = "right" if lead == "left" else "left"

    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = []
    for k in range(1, n_pairs + 1):
        c_k = start_center + (k / n_pairs) * delta_w
        steps.append((lead, _nominal_foot_xy_from_pelvis(c_k, yaw, nom, lead, widen=widen), yaw))
        steps.append((trail, _nominal_foot_xy_from_pelvis(c_k, yaw, nom, trail, widen=widen), yaw))

    hold = float(rng.uniform(1.4, 2.0)) if hold_s is None else float(hold_s)
    chunk = _synthesize_footsteps(
        state, prof, nom, fps, steps, stage_name="step_adjust", hold_after_s=hold, arm_swing_amp=0.05
    )

    # Place a stationary virtual workbench in front of the robot (pure scene context)
    t_len = chunk.sparse5_pos.shape[0]
    bench_h = 0.50 * prof.height_m
    bench_pos = np.broadcast_to(
        np.array(
            [
                chunk.end_state.pelvis_xy[0] + math.cos(yaw) * (0.55 + 0.25 * prof.arm_reach_m),
                chunk.end_state.pelvis_xy[1] + math.sin(yaw) * (0.55 + 0.25 * prof.arm_reach_m),
                0.5 * bench_h,
            ]
        ),
        (t_len, 3),
    ).copy()
    bench_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()
    chunk.objects.setdefault("workbench", ("box", (0.55, 1.10, bench_h), 0.0, bench_pos, bench_quat))
    return chunk


# ---------------------------------------------------------------------------
# Family 2: crouch_reach (crouch_pick_place, torso_lean_reach)
# ---------------------------------------------------------------------------


def _stage_crouch_pick_place(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    keep_carrying: bool = False,
) -> StageChunk:
    """Smooth crouch (0.68..0.92 * z0) + bimanual pick (and optional place/carry handoff)."""
    z0 = nom.z0
    crouch_frac = float(rng.uniform(0.70, 0.88))
    z_low = crouch_frac * z0
    drop = z0 - z_low
    yaw = state.yaw

    box_size, box_mass, lp_l, lp_r, lq_l, lq_r, carry_rel = _make_carry_box_spec(prof, nom, rng)
    # Low pick target in heading frame
    pick_rel = carry_rel.copy()
    pick_rel[0] += 0.04 * prof.arm_reach_m
    pick_rel[2] = float(carry_rel[2] - 0.82 * drop)
    # Place target shifted laterally (if not keeping carried box for next stage)
    place_rel = pick_rel.copy()
    place_rel[1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.24) * prof.arm_reach_m)

    if keep_carrying:
        # Stand(0.25) -> Crouch & Reach(1.0) -> Grasp Hold(0.35) -> Lift to Carry(1.0) -> Hold(0.4)
        marks = [0.0, 0.25, 1.25, 1.60, 2.60, 3.00]
    else:
        # Stand(0.4) -> Crouch(1.2) -> Grasp(0.4) -> Lift(1.1) -> Shift & Lower(1.3) -> Release(0.4) -> Stand(1.1) -> Hold(0.6)
        marks = [0.0, 0.4, 1.6, 2.0, 3.1, 4.4, 4.8, 5.9, 6.5]
    dur = marks[-1]
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)

    # Pelvis Z and counter-balance X, torso pitch
    pel_z = np.full(t_len, z0, dtype=np.float64)
    pel_dx = np.zeros(t_len, dtype=np.float64)
    torso_pitch = np.zeros(t_len, dtype=np.float64)
    grasp_alpha = np.zeros(t_len, dtype=np.float64)  # 0=nominal wrist, 1=grasping box
    grasp_active = np.zeros(t_len, dtype=bool)
    obj_rel = np.zeros((t_len, 3), dtype=np.float64)

    max_pitch = float(np.clip(0.24 * (drop / max(0.25 * z0, 1e-4)), 0.10, 0.28))

    def _seg(t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        m = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
        s = min_jerk((times[m] - t0) / max(t1 - t0, 1e-9))
        return m, s

    if keep_carrying:
        obj_rel[:] = pick_rel[None, :]
        # Crouch down & reach to box
        m, s = _seg(marks[1], marks[2])
        pel_z[m] = z0 - drop * s
        pel_dx[m] = -0.06 * drop * s
        torso_pitch[m] = max_pitch * s
        grasp_alpha[m] = s
        # Grasp hold at bottom
        m, _ = _seg(marks[2], marks[3])
        pel_z[m] = z_low
        pel_dx[m] = -0.06 * drop
        torso_pitch[m] = max_pitch
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        # Lift to carry pose
        m, s = _seg(marks[3], marks[4])
        pel_z[m] = z_low + drop * s
        pel_dx[m] = -0.06 * drop * (1.0 - s)
        torso_pitch[m] = max_pitch * (1.0 - s)
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        obj_rel[m] = pick_rel[None, :] + s[:, None] * (carry_rel - pick_rel)[None, :]
        # Hold at carry pose
        m, _ = _seg(marks[4], marks[5])
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        obj_rel[m] = carry_rel[None, :]
    else:
        obj_rel[:] = pick_rel[None, :]
        # Crouch & reach
        m, s = _seg(marks[1], marks[2])
        pel_z[m] = z0 - drop * s
        pel_dx[m] = -0.06 * drop * s
        torso_pitch[m] = max_pitch * s
        grasp_alpha[m] = s
        # Grasp hold
        m, _ = _seg(marks[2], marks[3])
        pel_z[m] = z_low
        pel_dx[m] = -0.06 * drop
        torso_pitch[m] = max_pitch
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        # Lift to mid-carry
        m, s = _seg(marks[3], marks[4])
        pel_z[m] = z_low + 0.85 * drop * s
        pel_dx[m] = -0.06 * drop * (1.0 - 0.85 * s)
        torso_pitch[m] = max_pitch * (1.0 - 0.85 * s)
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        obj_rel[m] = pick_rel[None, :] + s[:, None] * (carry_rel - pick_rel)[None, :]
        # Shift laterally & crouch to place
        m, s = _seg(marks[4], marks[5])
        pel_z[m] = (z_low + 0.85 * drop) - 0.85 * drop * s
        pel_dx[m] = -0.06 * drop * (0.15 + 0.85 * s)
        torso_pitch[m] = max_pitch * (0.15 + 0.85 * s)
        grasp_alpha[m] = 1.0
        grasp_active[m] = True
        obj_rel[m] = carry_rel[None, :] + s[:, None] * (place_rel - carry_rel)[None, :]
        # Release hold
        m, _ = _seg(marks[5], marks[6])
        pel_z[m] = z_low
        pel_dx[m] = -0.06 * drop
        torso_pitch[m] = max_pitch
        grasp_alpha[m] = 1.0
        obj_rel[m] = place_rel[None, :]
        # Stand up & retract hands
        m, s = _seg(marks[6], marks[7])
        pel_z[m] = z_low + drop * s
        pel_dx[m] = -0.06 * drop * (1.0 - s)
        torso_pitch[m] = max_pitch * (1.0 - s)
        grasp_alpha[m] = 1.0 - s
        obj_rel[m] = place_rel[None, :]
        # Final hold
        m, _ = _seg(marks[7], marks[8])
        obj_rel[m] = place_rel[None, :]

    yaw_arr = np.full(t_len, yaw, dtype=np.float64)
    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_pos[:, :2] = state.pelvis_xy[None, :] + rot_z_2d(yaw_arr, np.stack([pel_dx, np.zeros(t_len)], axis=-1))
    pelvis_pos[:, 2] = pel_z
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    torso_euler = np.zeros((t_len, 3), dtype=np.float64)
    torso_euler[:, 1] = torso_pitch
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_euler, nom.quat[1])

    # World object pose (box sits at pick/carry/place heights anchored in robot world frame)
    pelvis_ref = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_ref[:, :2] = state.pelvis_xy[None, :]
    pelvis_ref[:, 2] = z0
    obj_pos = _world_from_heading(pelvis_ref, yaw_arr, obj_rel)
    # Keep object bottom safely above floor
    obj_pos[:, 2] = np.maximum(obj_pos[:, 2], 0.5 * box_size[2] + 0.02)
    obj_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_nom = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(lw_rel0, (t_len, 3)))
    rw_nom = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(rw_rel0, (t_len, 3)))
    lw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_l, (t_len, 3)))
    rw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_r, (t_len, 3)))

    lw_pos = (1.0 - grasp_alpha[:, None]) * lw_nom + grasp_alpha[:, None] * lw_grasp
    rw_pos = (1.0 - grasp_alpha[:, None]) * rw_nom + grasp_alpha[:, None] * rw_grasp

    lw_e = np.zeros((t_len, 3), dtype=np.float64)
    rw_e = np.zeros((t_len, 3), dtype=np.float64)
    lw_e[:, 1] = -0.18 * grasp_alpha
    lw_e[:, 2] = -0.15 * grasp_alpha
    rw_e[:, 1] = -0.18 * grasp_alpha
    rw_e[:, 2] = +0.15 * grasp_alpha
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([state.lfoot_xy[0], state.lfoot_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([state.rfoot_xy[0], state.rfoot_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))

    end_state = state.copy()
    if keep_carrying:
        end_state.carrying_obj = "cargo_box"
        end_state.carry_box_size = box_size
        end_state.carry_box_mass = box_mass
        end_state.carry_local_pos_l = lp_l
        end_state.carry_local_pos_r = lp_r
        end_state.carry_local_quat_l = lq_l
        end_state.carry_local_quat_r = lq_r
        end_state.carry_rel_pelvis = carry_rel

    return StageChunk(
        name="crouch_pick_place",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=end_state,
        objects={"cargo_box": ("box", box_size, box_mass, obj_pos, obj_quat)},
        grasps=[
            ("left", "cargo_box", lp_l, lq_l, grasp_active.copy()),
            ("right", "cargo_box", lp_r, lq_r, grasp_active.copy()),
        ],
    )


def _stage_torso_lean_reach(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
) -> StageChunk:
    """Forward torso pitch lean + ZMP backward pelvis shift + extended 6D reach."""
    marks = [0.0, 0.6, 2.0, 3.4, 4.8, 5.6]
    dur = marks[-1]
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw = state.yaw
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)

    lean_pitch = float(rng.uniform(0.16, 0.30))
    lean_yaw = float(rng.uniform(-0.18, 0.18))
    side = str(rng.choice(["left", "right", "both"]))

    alpha = np.zeros(t_len, dtype=np.float64)
    m1 = (times >= marks[1]) & (times <= marks[2])
    alpha[m1] = min_jerk((times[m1] - marks[1]) / (marks[2] - marks[1]))
    m2 = (times > marks[2]) & (times <= marks[3])
    alpha[m2] = 1.0
    m3 = (times > marks[3]) & (times <= marks[4])
    alpha[m3] = 1.0 - min_jerk((times[m3] - marks[3]) / (marks[4] - marks[3]))

    # Counter-balance pelvis slightly back & down to keep CoM centered over feet
    pel_dx = -0.035 * prof.height_m * alpha
    pel_dz = -0.03 * nom.z0 * alpha
    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_pos[:, :2] = state.pelvis_xy[None, :] + rot_z_2d(yaw_arr, np.stack([pel_dx, np.zeros(t_len)], axis=-1))
    pelvis_pos[:, 2] = nom.z0 + pel_dz
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    torso_euler = np.zeros((t_len, 3), dtype=np.float64)
    torso_euler[:, 1] = lean_pitch * alpha
    torso_euler[:, 2] = lean_yaw * alpha
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_euler, nom.quat[1])

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    reach = prof.arm_reach_m
    lw_delta = np.array(
        [
            float(rng.uniform(0.42, 0.62) * reach),
            float(rng.uniform(-0.08, 0.10) * reach),
            float(rng.uniform(-0.10, 0.28) * reach),
        ],
        dtype=np.float64,
    )
    rw_delta = np.array(
        [
            float(rng.uniform(0.42, 0.62) * reach),
            float(rng.uniform(-0.10, 0.08) * reach),
            float(rng.uniform(-0.10, 0.28) * reach),
        ],
        dtype=np.float64,
    )
    if side == "left":
        rw_delta = np.array([-0.08 * reach, -0.05 * reach, -0.04 * reach], dtype=np.float64)
    elif side == "right":
        lw_delta = np.array([-0.08 * reach, +0.05 * reach, -0.04 * reach], dtype=np.float64)

    lw_pos = _world_from_heading(pelvis_pos, yaw_arr, lw_rel0[None, :] + alpha[:, None] * lw_delta[None, :])
    rw_pos = _world_from_heading(pelvis_pos, yaw_arr, rw_rel0[None, :] + alpha[:, None] * rw_delta[None, :])

    lw_e = np.zeros((t_len, 3), dtype=np.float64)
    rw_e = np.zeros((t_len, 3), dtype=np.float64)
    lw_e[:, 1] = -0.22 * alpha if side in ("left", "both") else 0.05 * alpha
    rw_e[:, 1] = -0.22 * alpha if side in ("right", "both") else 0.05 * alpha
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([state.lfoot_xy[0], state.lfoot_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([state.rfoot_xy[0], state.rfoot_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    # Place a small target marker object at the peak reach point
    peak_idx = int(np.argmax(alpha))
    tgt_pt = 0.5 * (lw_pos[peak_idx] + rw_pos[peak_idx]) if side == "both" else (lw_pos[peak_idx] if side == "left" else rw_pos[peak_idx])
    obj_pos = np.broadcast_to(tgt_pt, (t_len, 3)).copy()
    obj_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    return StageChunk(
        name="torso_lean_reach",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=state.copy(),
        objects={"reach_target": ("sphere", (0.08, 0.08, 0.08), 0.0, obj_pos, obj_quat)},
    )


# ---------------------------------------------------------------------------
# Family 3: bimanual_carry (bimanual_carry_walk, lift_and_hold)
# ---------------------------------------------------------------------------


def _stage_bimanual_carry_walk(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    dist_range: tuple[float, float] = (0.7, 1.6),
    hold_s: float | None = None,
    min_strides: int = 3,
) -> StageChunk:
    """Carry a virtual box ObjectTrack with locked L/R GraspConstraints through walk + turn + stop."""
    carry_state = state.copy()
    if carry_state.carrying_obj is None:
        box_size, box_mass, lp_l, lp_r, lq_l, lq_r, carry_rel = _make_carry_box_spec(prof, nom, rng)
        carry_state.carrying_obj = "cargo_box"
        carry_state.carry_box_size = box_size
        carry_state.carry_box_mass = box_mass
        carry_state.carry_local_pos_l = lp_l
        carry_state.carry_local_pos_r = lp_r
        carry_state.carry_local_quat_l = lq_l
        carry_state.carry_local_quat_r = lq_r
        carry_state.carry_rel_pelvis = carry_rel

    dist_m = float(rng.uniform(dist_range[0], dist_range[1])) * (prof.height_m / 1.55)
    dist_m = float(np.clip(dist_m, 0.55, 1.85))
    turn_rad = math.radians(float(rng.uniform(-45.0, 45.0)))
    step_len = float(rng.uniform(0.17, 0.22) * prof.height_m)
    n_strides = max(int(min_strides), int(round(dist_m / step_len)))
    widen = 0.018 if nom.half_stance_y < 0.095 else 0.005

    base_mid = 0.5 * (carry_state.lfoot_xy + carry_state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    cur_center = base_mid - rot_z_2d(carry_state.yaw, np.array([foot_x0, 0.0]))
    cur_yaw = carry_state.yaw
    start_side: Literal["left", "right"] = "left" if turn_rad >= 0.0 else "right"

    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = []
    for i in range(n_strides):
        side: Literal["left", "right"] = start_side if (i % 2 == 0) else ("right" if start_side == "left" else "left")
        dyaw = turn_rad / n_strides
        cur_yaw = cur_yaw + dyaw
        fwd = np.array([math.cos(cur_yaw), math.sin(cur_yaw)], dtype=np.float64)
        cur_center = cur_center + (dist_m / n_strides) * fwd
        steps.append((side, _nominal_foot_xy_from_pelvis(cur_center, cur_yaw, nom, side, widen=widen), cur_yaw))

    close_side: Literal["left", "right"] = "right" if steps[-1][0] == "left" else "left"
    steps.append((close_side, _nominal_foot_xy_from_pelvis(cur_center, cur_yaw, nom, close_side, widen=widen), cur_yaw))

    hold = float(rng.uniform(1.5, 2.2)) if hold_s is None else float(hold_s)
    return _synthesize_footsteps(
        carry_state,
        prof,
        nom,
        fps,
        steps,
        stage_name="bimanual_carry_walk",
        hold_after_s=hold,
        arm_swing_amp=0.0,
    )


def _stage_lift_and_hold(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    compact: bool = False,
) -> StageChunk:
    """Low-to-high bimanual lift of a box ObjectTrack + steady zero-velocity hold + lower."""
    z0 = nom.z0
    yaw = state.yaw
    box_size, box_mass, lp_l, lp_r, lq_l, lq_r, carry_rel = _make_carry_box_spec(prof, nom, rng)

    low_rel = carry_rel.copy()
    low_rel[2] = carry_rel[2] - 0.36 * prof.arm_reach_m - 0.12 * z0
    high_rel = carry_rel.copy()
    high_rel[2] = carry_rel[2] + 0.28 * prof.arm_reach_m
    crouch_drop = float(rng.uniform(0.14, 0.22) * z0)

    if compact:
        marks = [0.0, 0.25, 1.15, 2.25, 3.35, 4.25, 4.95]
    else:
        # Stand(0.4) -> Crouch & Grasp(1.2) -> Lift to High(1.5) -> Steady Hold(2.0) -> Lower(1.3) -> Release & Stand(1.0)
        marks = [0.0, 0.4, 1.6, 3.1, 5.1, 6.4, 7.4]
    dur = marks[-1]
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)

    pel_z = np.full(t_len, z0, dtype=np.float64)
    torso_pitch = np.zeros(t_len, dtype=np.float64)
    grasp_alpha = np.zeros(t_len, dtype=np.float64)
    grasp_active = np.zeros(t_len, dtype=bool)
    obj_rel = np.broadcast_to(low_rel, (t_len, 3)).copy()

    def _seg(t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        m = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
        return m, min_jerk((times[m] - t0) / max(t1 - t0, 1e-9))

    m, s = _seg(marks[1], marks[2])
    pel_z[m] = z0 - crouch_drop * s
    torso_pitch[m] = 0.20 * s
    grasp_alpha[m] = s

    m, s = _seg(marks[2], marks[3])
    pel_z[m] = (z0 - crouch_drop) + crouch_drop * s
    torso_pitch[m] = 0.20 * (1.0 - s)
    grasp_alpha[m] = 1.0
    grasp_active[m] = True
    obj_rel[m] = low_rel[None, :] + s[:, None] * (high_rel - low_rel)[None, :]

    m, _ = _seg(marks[3], marks[4])
    grasp_alpha[m] = 1.0
    grasp_active[m] = True
    obj_rel[m] = high_rel[None, :]

    m, s = _seg(marks[4], marks[5])
    pel_z[m] = z0 - crouch_drop * s
    torso_pitch[m] = 0.20 * s
    grasp_alpha[m] = 1.0
    grasp_active[m] = True
    obj_rel[m] = high_rel[None, :] + s[:, None] * (low_rel - high_rel)[None, :]

    m, s = _seg(marks[5], marks[6])
    pel_z[m] = (z0 - crouch_drop) + crouch_drop * s
    torso_pitch[m] = 0.20 * (1.0 - s)
    grasp_alpha[m] = 1.0 - s
    obj_rel[m] = low_rel[None, :]

    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_pos[:, :2] = state.pelvis_xy[None, :]
    pelvis_pos[:, 2] = pel_z
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    torso_euler = np.zeros((t_len, 3), dtype=np.float64)
    torso_euler[:, 1] = torso_pitch
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_euler, nom.quat[1])

    pelvis_ref = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_ref[:, :2] = state.pelvis_xy[None, :]
    pelvis_ref[:, 2] = z0
    obj_pos = _world_from_heading(pelvis_ref, yaw_arr, obj_rel)
    obj_pos[:, 2] = np.maximum(obj_pos[:, 2], 0.5 * box_size[2] + 0.02)
    obj_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_nom = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(lw_rel0, (t_len, 3)))
    rw_nom = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(rw_rel0, (t_len, 3)))
    lw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_l, (t_len, 3)))
    rw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_r, (t_len, 3)))

    lw_pos = (1.0 - grasp_alpha[:, None]) * lw_nom + grasp_alpha[:, None] * lw_grasp
    rw_pos = (1.0 - grasp_alpha[:, None]) * rw_nom + grasp_alpha[:, None] * rw_grasp
    lw_e = np.zeros((t_len, 3), dtype=np.float64)
    rw_e = np.zeros((t_len, 3), dtype=np.float64)
    lw_e[:, 1] = -0.18 * grasp_alpha
    lw_e[:, 2] = -0.15 * grasp_alpha
    rw_e[:, 1] = -0.18 * grasp_alpha
    rw_e[:, 2] = +0.15 * grasp_alpha
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([state.lfoot_xy[0], state.lfoot_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([state.rfoot_xy[0], state.rfoot_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    return StageChunk(
        name="lift_and_hold",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=state.copy(),
        objects={"lift_box": ("box", box_size, box_mass, obj_pos, obj_quat)},
        grasps=[
            ("left", "lift_box", lp_l, lq_l, grasp_active.copy()),
            ("right", "lift_box", lp_r, lq_r, grasp_active.copy()),
        ],
    )


# ---------------------------------------------------------------------------
# Family 4: articulated_interact (linear_slide_pull_push, hinge_arc_open)
# ---------------------------------------------------------------------------


def _stage_linear_slide_pull_push(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
) -> StageChunk:
    """Pull & push a virtual drawer/cart along a linear rail with coordinated torso lean & stepping."""
    yaw = state.yaw
    reach = prof.arm_reach_m
    pull_dist = float(rng.uniform(0.24, 0.36) * prof.height_m)
    step_back_dist = float(0.60 * pull_dist)
    widen = 0.015 if nom.half_stance_y < 0.095 else 0.0

    # Build coordinated step-back then step-forward base trajectory
    fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    base_mid = 0.5 * (state.lfoot_xy + state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    start_center = base_mid - rot_z_2d(yaw, np.array([foot_x0, 0.0]))
    back_center = start_center - step_back_dist * fwd

    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = [
        ("right", _nominal_foot_xy_from_pelvis(back_center, yaw, nom, "right", widen=widen), yaw),
        ("left", _nominal_foot_xy_from_pelvis(back_center, yaw, nom, "left", widen=widen), yaw),
        ("left", _nominal_foot_xy_from_pelvis(start_center, yaw, nom, "left", widen=widen), yaw),
        ("right", _nominal_foot_xy_from_pelvis(start_center, yaw, nom, "right", widen=widen), yaw),
    ]
    base_chunk = _synthesize_footsteps(
        state, prof, nom, fps, steps, stage_name="linear_slide_pull_push", hold_after_s=1.0, arm_swing_amp=0.0
    )

    s5_pos = base_chunk.sparse5_pos.copy()
    s5_quat = base_chunk.sparse5_quat.copy()
    t_len = s5_pos.shape[0]
    times = np.linspace(0.0, (t_len - 1) / fps, t_len)
    dur = float(times[-1])

    # Compute drawer progress synchronized with pelvis backward displacement along -fwd
    pel_disp = (s5_pos[:, 0, :2] - state.pelvis_xy[None, :]) @ fwd  # <= 0 when stepping back
    min_disp = min(float(pel_disp.min()), -1e-4)
    slide_u = np.clip(pel_disp / min_disp, 0.0, 1.0)  # 0 closed -> 1 open -> 0 closed

    # Smooth approach at start and release at end
    grasp_alpha = np.ones(t_len, dtype=np.float64)
    t_app = min(0.55, 0.12 * dur)
    t_rel = max(dur - 0.65, 0.85 * dur)
    m_app = times < t_app
    grasp_alpha[m_app] = min_jerk(times[m_app] / max(t_app, 1e-6))
    m_rel = times > t_rel
    grasp_alpha[m_rel] = 1.0 - min_jerk((times[m_rel] - t_rel) / max(dur - t_rel, 1e-6))
    grasp_active = grasp_alpha >= 1.0 - 1e-9

    # Drawer world trajectory along -fwd from closed handle position
    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    handle_z = float(nom.z0 + lw_rel0[2] + 0.05 * reach)
    handle_half_y = float(np.clip(abs(nom.pos[2, 1]) * 0.78, 0.11, 0.22))
    handle_closed_xy = state.pelvis_xy + (lw_rel0[0] + 0.45 * reach) * fwd

    obj_pos = np.zeros((t_len, 3), dtype=np.float64)
    obj_pos[:, :2] = handle_closed_xy[None, :] - (pull_dist * slide_u)[:, None] * fwd[None, :]
    obj_pos[:, 2] = handle_z
    obj_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()

    lp_l = np.array([0.0, +handle_half_y, 0.0], dtype=np.float64)
    lp_r = np.array([0.0, -handle_half_y, 0.0], dtype=np.float64)
    lq_l = quat_mul_wxyz(quat_from_euler_xyz(np.array([0.0, -0.20, 0.0])), nom.quat[2])
    lq_r = quat_mul_wxyz(quat_from_euler_xyz(np.array([0.0, -0.20, 0.0])), nom.quat[3])

    lw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_l, (t_len, 3)))
    rw_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_r, (t_len, 3)))

    s5_pos[:, 2] = (1.0 - grasp_alpha[:, None]) * s5_pos[:, 2] + grasp_alpha[:, None] * lw_grasp
    s5_pos[:, 3] = (1.0 - grasp_alpha[:, None]) * s5_pos[:, 3] + grasp_alpha[:, None] * rw_grasp

    # Coordinated mild forward lean when reaching closed drawer, upright/slight pull-back when open
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)
    torso_e = np.zeros((t_len, 3), dtype=np.float64)
    torso_e[:, 1] = 0.14 * grasp_alpha * (1.0 - 1.3 * slide_u)
    s5_quat[:, 1] = _compose_body_quat(yaw_arr, torso_e, nom.quat[1])
    lw_e = np.zeros((t_len, 3), dtype=np.float64)
    lw_e[:, 1] = -0.20 * grasp_alpha
    s5_quat[:, 2] = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    s5_quat[:, 3] = _compose_body_quat(yaw_arr, lw_e, nom.quat[3])

    base_chunk.sparse5_pos = s5_pos
    base_chunk.sparse5_quat = quat_continuity_wxyz(s5_quat)
    base_chunk.objects["drawer"] = ("drawer", (0.35, 2.0 * handle_half_y + 0.12, 0.18), 2.0, obj_pos, obj_quat)
    base_chunk.grasps.append(("left", "drawer", lp_l, lq_l, grasp_active.copy()))
    base_chunk.grasps.append(("right", "drawer", lp_r, lq_r, grasp_active.copy()))
    return base_chunk


def _stage_hinge_arc_open(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
) -> StageChunk:
    """Open a hinged door along a circular arc 6D hand trajectory with step-back/side clearance."""
    yaw = state.yaw
    reach = prof.arm_reach_m
    door_side: Literal["left", "right"] = "right" if rng.random() < 0.5 else "left"
    # Hinge on the SAME lateral side as the active arm: pulling the handle sweeps it backward and
    # slightly outward toward the active shoulder (100% anatomically natural & reachable!).
    #   right hand: hinge_sign = -1 (hinge at -Y), arm_vec0 = [0, +R], open_angle = +theta -> dx = -R sin(theta), dy = -R(1-cos(theta))
    #   left hand:  hinge_sign = +1 (hinge at +Y), arm_vec0 = [0, -R], open_angle = -theta -> dx = -R sin(theta), dy = +R(1-cos(theta))
    hinge_sign = -1.0 if door_side == "right" else +1.0
    open_mag = float(math.radians(rng.uniform(42.0, 58.0)))
    open_angle = -hinge_sign * open_mag
    door_radius = float(rng.uniform(0.32, 0.42) * (prof.height_m / 1.55))
    widen = 0.015 if nom.half_stance_y < 0.095 else 0.0

    # Step back & slightly outward to follow the door handle arc comfortably
    base_mid = 0.5 * (state.lfoot_xy + state.rfoot_xy)
    foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
    start_center = base_mid - rot_z_2d(yaw, np.array([foot_x0, 0.0]))
    arc_dx = -door_radius * math.sin(open_mag)
    arc_dy = hinge_sign * door_radius * (1.0 - math.cos(open_mag))
    clear_local = np.array([0.75 * arc_dx, 0.55 * arc_dy], dtype=np.float64)
    end_center = start_center + rot_z_2d(yaw, clear_local)
    end_yaw = yaw + 0.25 * open_angle

    lead: Literal["left", "right"] = "left" if clear_local[1] >= 0.0 else "right"
    trail: Literal["left", "right"] = "right" if lead == "left" else "left"
    steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = [
        (lead, _nominal_foot_xy_from_pelvis(end_center, end_yaw, nom, lead, widen=widen), end_yaw),
        (trail, _nominal_foot_xy_from_pelvis(end_center, end_yaw, nom, trail, widen=widen), end_yaw),
    ]
    base_chunk = _synthesize_footsteps(
        state, prof, nom, fps, steps, stage_name="hinge_arc_open", hold_after_s=1.2, arm_swing_amp=0.0
    )

    s5_pos = base_chunk.sparse5_pos.copy()
    s5_quat = base_chunk.sparse5_quat.copy()
    t_len = s5_pos.shape[0]
    times = np.linspace(0.0, (t_len - 1) / fps, t_len)
    dur = float(times[-1])

    # Hinge pivot in world frame
    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    hand_idx = 2 if door_side == "left" else 3
    w_rel = lw_rel0 if door_side == "left" else rw_rel0
    handle_z = float(nom.z0 + w_rel[2] + 0.06 * reach)

    handle_closed_local = np.array([w_rel[0] + 0.32 * reach, w_rel[1] * 0.90], dtype=np.float64)
    hinge_local = handle_closed_local + np.array([0.0, hinge_sign * door_radius], dtype=np.float64)
    hinge_world_xy = state.pelvis_xy + rot_z_2d(yaw, hinge_local)
    arm_vec0 = rot_z_2d(yaw, handle_closed_local - hinge_local)

    # Smooth door opening angle synchronized with step-back
    t_app = min(0.45, 0.12 * dur)
    t_open_end = min(dur - 0.85, 0.72 * dur)
    t_rel = max(dur - 0.50, t_open_end + 0.20)

    theta = np.zeros(t_len, dtype=np.float64)
    m_open = (times >= t_app) & (times <= t_open_end)
    theta[m_open] = open_angle * min_jerk((times[m_open] - t_app) / max(t_open_end - t_app, 1e-6))
    theta[times > t_open_end] = open_angle

    grasp_alpha = np.ones(t_len, dtype=np.float64)
    m_app = times < t_app
    grasp_alpha[m_app] = min_jerk(times[m_app] / max(t_app, 1e-6))
    m_rel = times > t_rel
    grasp_alpha[m_rel] = 1.0 - min_jerk((times[m_rel] - t_rel) / max(dur - t_rel, 1e-6))
    grasp_active = grasp_alpha >= 1.0 - 1e-9

    # Circular arc handle position & door panel orientation
    handle_xy = hinge_world_xy[None, :] + rot_z_2d(theta, np.broadcast_to(arm_vec0, (t_len, 2)))
    door_center_xy = 0.5 * (hinge_world_xy[None, :] + handle_xy)
    obj_pos = np.column_stack([door_center_xy, np.full(t_len, handle_z)])
    obj_quat = quat_continuity_wxyz(quat_from_yaw(yaw + theta))

    handle_local_in_door = rot_z_2d(-yaw, handle_xy[0] - door_center_xy[0])
    lp = np.array([handle_local_in_door[0], handle_local_in_door[1], 0.0], dtype=np.float64)
    # Exact rigid local grasp orientation computed at attachment (theta=0):
    # q_local = conj(obj_quat[0]) * wrist_attach_quat, enforced rigidly over all active frames!
    wrist_attach_quat = quat_mul_wxyz(
        quat_from_yaw(yaw),
        quat_mul_wxyz(quat_from_euler_xyz(np.array([0.0, -0.18, 0.0])), nom.quat[hand_idx]),
    )
    lq = quat_normalize_wxyz(quat_mul_wxyz(quat_conj_wxyz(obj_quat[0]), wrist_attach_quat))

    hand_grasp = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp, (t_len, 3)))
    hand_grasp_quat = quat_continuity_wxyz(quat_mul_wxyz(obj_quat, np.broadcast_to(lq, (t_len, 4))))
    s5_pos[:, hand_idx] = (1.0 - grasp_alpha[:, None]) * s5_pos[:, hand_idx] + grasp_alpha[:, None] * hand_grasp

    # Blend smoothly between free hand quat and exact rigid grasp quat (exact during grasp_alpha == 1)
    q_free = s5_quat[:, hand_idx]
    dots = np.sum(q_free * hand_grasp_quat, axis=-1, keepdims=True)
    q_tgt = np.where(dots < 0.0, -hand_grasp_quat, hand_grasp_quat)
    q_blend = quat_normalize_wxyz((1.0 - grasp_alpha[:, None]) * q_free + grasp_alpha[:, None] * q_tgt)
    q_blend[grasp_active] = hand_grasp_quat[grasp_active]
    s5_quat[:, hand_idx] = quat_continuity_wxyz(q_blend)

    base_chunk.sparse5_pos = s5_pos
    base_chunk.sparse5_quat = quat_continuity_wxyz(s5_quat)
    base_chunk.objects["door"] = ("door", (0.04, door_radius, 0.90), 4.0, obj_pos, obj_quat)
    base_chunk.grasps.append((door_side, "door", lp, lq, grasp_active))
    return base_chunk


# ---------------------------------------------------------------------------
# Family 5: static_balance (static_hold_bimanual, narrow_stance_reach,
#                           single_leg_balance, handover_wait_receive)
# ---------------------------------------------------------------------------


def _sample_arm_excursion_6d(
    times: np.ndarray,
    wrist_rel0: np.ndarray,
    reach: float,
    side_sign: float,
    rng: np.random.Generator,
    n_blocks: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    dur = float(times[-1])
    pad = 0.60
    usable = max(dur - 2.0 * pad, 1.5)
    block_span = usable / max(n_blocks, 1)

    pos_blocks: list[tuple[float, float, list[np.ndarray]]] = []
    rot_blocks: list[tuple[float, float, list[np.ndarray]]] = []
    for b in range(n_blocks):
        t_start = pad + b * block_span + float(rng.uniform(0.05, 0.22) * block_span)
        t_end = min(dur - pad, pad + (b + 1) * block_span - float(rng.uniform(0.10, 0.22) * block_span))
        if t_end - t_start < 0.8:
            continue
        n_wp = int(rng.integers(2, 4))
        p_wps: list[np.ndarray] = []
        r_wps: list[np.ndarray] = []
        for _ in range(n_wp):
            dp = np.array(
                [
                    rng.uniform(-0.04, 0.36) * reach,
                    side_sign * rng.uniform(-0.14, 0.24) * reach,
                    rng.uniform(-0.18, 0.36) * reach,
                ],
                dtype=np.float64,
            )
            # Keep orientation offsets safe for H2 wrist pitch (±0.58 rad)
            dr = np.array(
                [
                    rng.uniform(-0.35, 0.35),
                    rng.uniform(-0.30, 0.30),
                    rng.uniform(-0.35, 0.35),
                ],
                dtype=np.float64,
            )
            p_wps.append(wrist_rel0 + dp)
            r_wps.append(dr)
        pos_blocks.append((t_start, t_end, p_wps))
        rot_blocks.append((t_start, t_end, r_wps))

    return (
        c2_excursion_with_plateaus(times, wrist_rel0, pos_blocks),
        c2_excursion_with_plateaus(times, np.zeros(3, dtype=np.float64), rot_blocks),
    )


def _stage_static_hold_bimanual(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    dur_range: tuple[float, float] = (5.5, 7.5),
) -> StageChunk:
    dur = float(rng.uniform(dur_range[0], dur_range[1]))
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw = state.yaw
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)

    pelvis_pos = np.broadcast_to(np.array([state.pelvis_xy[0], state.pelvis_xy[1], nom.z0]), (t_len, 3)).copy()
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[1])

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_loc, lw_e = _sample_arm_excursion_6d(times, lw_rel0, prof.arm_reach_m, +1.0, rng, n_blocks=2)
    rw_loc, rw_e = _sample_arm_excursion_6d(times, rw_rel0, prof.arm_reach_m, -1.0, rng, n_blocks=2)
    lw_pos = _world_from_heading(pelvis_pos, yaw_arr, lw_loc)
    rw_pos = _world_from_heading(pelvis_pos, yaw_arr, rw_loc)
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([state.lfoot_xy[0], state.lfoot_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([state.rfoot_xy[0], state.rfoot_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    objects: dict[str, tuple[str, tuple[float, float, float], float, np.ndarray, np.ndarray]] = {}
    grasps: list[tuple[Literal["left", "right"], str, np.ndarray, np.ndarray, np.ndarray]] = []
    _apply_carry_if_active(
        state, pelvis_pos, yaw_arr, np.zeros((t_len, 3)), lw_pos, lw_quat, rw_pos, rw_quat, objects, grasps
    )

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    return StageChunk(
        name="static_hold_bimanual",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=state.copy(),
        objects=objects,
        grasps=grasps,
    )


def _stage_narrow_stance_reach(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
) -> StageChunk:
    dur = float(rng.uniform(5.5, 6.8))
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw = state.yaw
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)

    # Narrow feet inward preserving at least 3.0 cm collision clearance between soles
    max_inward = max(0.0, nom.inner_foot_clearance - 0.030)
    inward = float(rng.uniform(0.30, 0.65)) * max_inward
    lat_vec = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
    lf_xy = state.lfoot_xy - inward * lat_vec
    rf_xy = state.rfoot_xy + inward * lat_vec

    bow_pitch = float(rng.uniform(0.10, 0.24))
    bow_yaw = float(rng.uniform(-0.18, 0.18))
    bow_roll = float(rng.uniform(-0.06, 0.06))

    alpha = np.zeros(t_len, dtype=np.float64)
    m1 = (times >= 0.7) & (times <= 2.0)
    alpha[m1] = min_jerk((times[m1] - 0.7) / 1.3)
    m2 = (times > 2.0) & (times <= 3.4)
    alpha[m2] = 1.0
    m3 = (times > 3.4) & (times <= 4.7)
    alpha[m3] = 1.0 - min_jerk((times[m3] - 3.4) / 1.3)

    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pel_dx = -0.03 * prof.height_m * alpha
    pelvis_pos[:, :2] = state.pelvis_xy[None, :] + rot_z_2d(yaw_arr, np.stack([pel_dx, np.zeros(t_len)], axis=-1))
    pelvis_pos[:, 2] = nom.z0 - 0.025 * nom.z0 * alpha
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    torso_e = np.stack([bow_roll * alpha, bow_pitch * alpha, bow_yaw * alpha], axis=-1)
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_e, nom.quat[1])

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_loc, lw_e = _sample_arm_excursion_6d(times, lw_rel0, prof.arm_reach_m * 0.80, +1.0, rng, n_blocks=2)
    rw_loc, rw_e = _sample_arm_excursion_6d(times, rw_rel0, prof.arm_reach_m * 0.80, -1.0, rng, n_blocks=2)
    lw_pos = _world_from_heading(pelvis_pos, yaw_arr, lw_loc)
    rw_pos = _world_from_heading(pelvis_pos, yaw_arr, rw_loc)
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([lf_xy[0], lf_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([rf_xy[0], rf_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    end_state = state.copy()
    end_state.lfoot_xy = lf_xy.copy()
    end_state.rfoot_xy = rf_xy.copy()
    return StageChunk(
        name="narrow_stance_reach",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=end_state,
    )


def _stage_single_leg_balance(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
) -> StageChunk:
    is_left_stance = bool(rng.random() < 0.5)
    yaw = state.yaw
    marks = [0.0, 0.5, 1.6, 2.7, 4.3, 5.4, 6.4, 7.0]
    dur = marks[-1]
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)

    stance_xy = state.lfoot_xy if is_left_stance else state.rfoot_xy
    swing_xy = state.rfoot_xy if is_left_stance else state.lfoot_xy
    swing_z0 = nom.pos[5, 2] if is_left_stance else nom.pos[4, 2]
    stance_z0 = nom.pos[4, 2] if is_left_stance else nom.pos[5, 2]

    shift_alpha = np.zeros(t_len, dtype=np.float64)
    m_s1 = (times >= marks[1]) & (times <= marks[2])
    shift_alpha[m_s1] = min_jerk((times[m_s1] - marks[1]) / (marks[2] - marks[1]))
    m_s2 = (times > marks[2]) & (times <= marks[5])
    shift_alpha[m_s2] = 1.0
    m_s3 = (times > marks[5]) & (times <= marks[6])
    shift_alpha[m_s3] = 1.0 - min_jerk((times[m_s3] - marks[5]) / (marks[6] - marks[5]))

    lift_alpha = np.zeros(t_len, dtype=np.float64)
    m_l1 = (times >= marks[2]) & (times <= marks[3])
    lift_alpha[m_l1] = min_jerk((times[m_l1] - marks[2]) / (marks[3] - marks[2]))
    m_l2 = (times > marks[3]) & (times <= marks[4])
    lift_alpha[m_l2] = 1.0
    m_l3 = (times > marks[4]) & (times <= marks[5])
    lift_alpha[m_l3] = 1.0 - min_jerk((times[m_l3] - marks[4]) / (marks[5] - marks[4]))

    pel_shifted_xy = state.pelvis_xy + 0.78 * (stance_xy - state.pelvis_xy)
    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_pos[:, :2] = state.pelvis_xy[None, :] + shift_alpha[:, None] * (pel_shifted_xy - state.pelvis_xy)[None, :]
    pelvis_pos[:, 2] = nom.z0 - 0.015 * nom.z0 * shift_alpha
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    roll_comp = -0.05 if is_left_stance else 0.05
    torso_e = np.zeros((t_len, 3), dtype=np.float64)
    torso_e[:, 0] = roll_comp * shift_alpha
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_e, nom.quat[1])

    # Arms widen slightly for counterbalance
    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    lw_loc = lw_rel0[None, :] + shift_alpha[:, None] * np.array([0.04, +0.16, 0.05]) * prof.arm_reach_m
    rw_loc = rw_rel0[None, :] + shift_alpha[:, None] * np.array([0.04, -0.16, 0.05]) * prof.arm_reach_m
    lw_pos = _world_from_heading(pelvis_pos, yaw_arr, lw_loc)
    rw_pos = _world_from_heading(pelvis_pos, yaw_arr, rw_loc)
    lw_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[3])

    lift_h = float(np.clip(rng.uniform(0.08, 0.13) * prof.height_m, 0.09, 0.22))
    lift_dx = float(rng.uniform(-0.02, 0.05) * (prof.height_m / 1.55))
    swing_pos = np.zeros((t_len, 3), dtype=np.float64)
    swing_pos[:, :2] = swing_xy[None, :] + rot_z_2d(yaw_arr, np.stack([lift_dx * lift_alpha, np.zeros(t_len)], axis=-1))
    swing_pos[:, 2] = swing_z0 + lift_h * lift_alpha

    ankle_off = math.radians(prof.ankle_pitch_rest_offset_deg)
    swing_e = np.zeros((t_len, 3), dtype=np.float64)
    swing_e[:, 1] = 0.40 * ankle_off * lift_alpha

    stance_pos = np.broadcast_to(np.array([stance_xy[0], stance_xy[1], stance_z0]), (t_len, 3)).copy()
    if is_left_stance:
        lfoot_pos = stance_pos
        lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
        rfoot_pos = swing_pos
        rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), swing_e, nom.quat[5])
        left_st = np.ones(t_len, dtype=bool)
        right_st = lift_alpha < 0.02
    else:
        rfoot_pos = stance_pos
        rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])
        lfoot_pos = swing_pos
        lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), swing_e, nom.quat[4])
        right_st = np.ones(t_len, dtype=bool)
        left_st = lift_alpha < 0.02

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    return StageChunk(
        name="single_leg_balance",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=left_st,
        right_stance=right_st,
        end_state=state.copy(),
    )


def _stage_handover_wait_receive(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    *,
    compact: bool = False,
) -> StageChunk:
    """Extended arm handover wait plateau + mild receiving dip & recovery back to neutral."""
    if compact:
        marks = [0.0, 0.25, 1.05, 2.25, 2.65, 3.05, 3.85, 4.30]
    else:
        # Hold(0.4) -> Extend(1.1) -> Wait Plateau(1.8) -> Receive Dip(0.5) -> Recover(0.5) -> Retract(1.1) -> Hold(0.6)
        marks = [0.0, 0.4, 1.5, 3.3, 3.8, 4.3, 5.4, 6.0]
    dur = marks[-1]
    t_len = int(round(dur * fps)) + 1
    times = np.linspace(0.0, dur, t_len)
    yaw = state.yaw
    yaw_arr = np.full(t_len, yaw, dtype=np.float64)
    reach = prof.arm_reach_m
    mode = str(rng.choice(["left", "right", "both"]))

    ext = np.zeros(t_len, dtype=np.float64)
    dip = np.zeros(t_len, dtype=np.float64)

    def _seg(t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        m = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
        return m, min_jerk((times[m] - t0) / max(t1 - t0, 1e-9))

    m, s = _seg(marks[1], marks[2])
    ext[m] = s
    m, _ = _seg(marks[2], marks[5])
    ext[m] = 1.0
    m, s = _seg(marks[3], marks[4])
    dip[m] = s
    m, s = _seg(marks[4], marks[5])
    dip[m] = 1.0 - s
    m, s = _seg(marks[5], marks[6])
    ext[m] = 1.0 - s

    pelvis_pos = np.zeros((t_len, 3), dtype=np.float64)
    pelvis_pos[:, :2] = state.pelvis_xy[None, :] + rot_z_2d(
        yaw_arr, np.stack([-0.02 * prof.height_m * ext, np.zeros(t_len)], axis=-1)
    )
    pelvis_pos[:, 2] = nom.z0 - 0.015 * nom.z0 * dip
    pelvis_quat = _compose_body_quat(yaw_arr, np.zeros((t_len, 3)), nom.quat[0])

    torso_e = np.zeros((t_len, 3), dtype=np.float64)
    torso_e[:, 1] = 0.06 * ext + 0.05 * dip
    torso_pos = _world_from_heading(pelvis_pos, yaw_arr, np.broadcast_to(_default_torso_rel_pelvis(nom), (t_len, 3)))
    torso_quat = _compose_body_quat(yaw_arr, torso_e, nom.quat[1])

    lw_rel0, rw_rel0 = _default_wrist_rel_pelvis(nom)
    l_active = mode in ("left", "both")
    r_active = mode in ("right", "both")

    lw_ext = np.array([0.48 * reach, -0.05 * reach if mode == "both" else 0.02 * reach, 0.22 * reach]) if l_active else np.zeros(3)
    rw_ext = np.array([0.48 * reach, +0.05 * reach if mode == "both" else -0.02 * reach, 0.22 * reach]) if r_active else np.zeros(3)
    dip_vec = np.array([0.0, 0.0, -0.07 * reach], dtype=np.float64)

    lw_pos = _world_from_heading(
        pelvis_pos, yaw_arr, lw_rel0[None, :] + ext[:, None] * lw_ext[None, :] + (dip[:, None] * dip_vec[None, :] if l_active else 0.0)
    )
    rw_pos = _world_from_heading(
        pelvis_pos, yaw_arr, rw_rel0[None, :] + ext[:, None] * rw_ext[None, :] + (dip[:, None] * dip_vec[None, :] if r_active else 0.0)
    )

    lw_e = np.zeros((t_len, 3), dtype=np.float64)
    rw_e = np.zeros((t_len, 3), dtype=np.float64)
    if l_active:
        lw_e[:, 1] = -0.20 * ext
    if r_active:
        rw_e[:, 1] = -0.20 * ext
    lw_quat = _compose_body_quat(yaw_arr, lw_e, nom.quat[2])
    rw_quat = _compose_body_quat(yaw_arr, rw_e, nom.quat[3])

    lfoot_pos = np.broadcast_to(np.array([state.lfoot_xy[0], state.lfoot_xy[1], nom.pos[4, 2]]), (t_len, 3)).copy()
    rfoot_pos = np.broadcast_to(np.array([state.rfoot_xy[0], state.rfoot_xy[1], nom.pos[5, 2]]), (t_len, 3)).copy()
    lfoot_quat = _compose_body_quat(np.full(t_len, state.lfoot_yaw), np.zeros((t_len, 3)), nom.quat[4])
    rfoot_quat = _compose_body_quat(np.full(t_len, state.rfoot_yaw), np.zeros((t_len, 3)), nom.quat[5])

    # Parcel object held/received during handover
    parcel_pos = 0.5 * (lw_pos + rw_pos) if mode == "both" else (lw_pos if l_active else rw_pos)
    parcel_quat = np.broadcast_to(quat_from_yaw(yaw), (t_len, 4)).copy()

    s5_pos = np.stack([pelvis_pos, torso_pos, lw_pos, rw_pos, lfoot_pos, rfoot_pos], axis=1)
    s5_quat = quat_continuity_wxyz(np.stack([pelvis_quat, torso_quat, lw_quat, rw_quat, lfoot_quat, rfoot_quat], axis=1))
    return StageChunk(
        name="handover_wait_receive",
        sparse5_pos=s5_pos,
        sparse5_quat=s5_quat,
        left_stance=np.ones(t_len, dtype=bool),
        right_stance=np.ones(t_len, dtype=bool),
        end_state=state.copy(),
        objects={"parcel": ("box", (0.14, 0.14, 0.12), min(1.0, prof.wrist_payload_kg), parcel_pos, parcel_quat)},
    )


# ---------------------------------------------------------------------------
# Stage Stitching & Family 6: composite_task Grammar Composer
# ---------------------------------------------------------------------------


def _stitch_chunks(
    chunks: Sequence[StageChunk],
    robot_name: str,
    fps: float,
    family: str,
    scene_id: str,
    metadata: dict[str, Any],
    blend_s: float = 0.35,
) -> SceneSpec:
    """Stitch sequential StageChunks with smooth C^2 min-jerk transitions into a SceneSpec."""
    assert len(chunks) >= 1
    blend_frames = max(2, int(round(blend_s * fps)))

    pos_parts: list[np.ndarray] = []
    quat_parts: list[np.ndarray] = []
    ls_parts: list[np.ndarray] = []
    rs_parts: list[np.ndarray] = []
    chunk_spans: list[tuple[int, int]] = []
    blend_spans: list[tuple[int, int, int]] = []  # (prev_chunk_idx, blend_start, blend_end)
    cur_frame = 0

    for i, ch in enumerate(chunks):
        if i > 0:
            # Insert smooth C^2 transition between end of previous chunk and start of current chunk
            p0 = pos_parts[-1][-1]
            p1 = ch.sparse5_pos[0]
            q0 = quat_parts[-1][-1]
            q1 = ch.sparse5_quat[0]
            # Match quaternion signs
            dots = np.sum(q0 * q1, axis=-1, keepdims=True)
            q1 = np.where(dots < 0.0, -q1, q1)

            tau = np.linspace(0.0, 1.0, blend_frames + 2)[1:-1]
            s = min_jerk(tau)
            p_tr = p0[None, :, :] + s[:, None, None] * (p1 - p0)[None, :, :]
            q_tr = quat_normalize_wxyz(q0[None, :, :] + s[:, None, None] * (q1 - q0)[None, :, :])
            b_start = cur_frame
            pos_parts.append(p_tr)
            quat_parts.append(q_tr)
            ls_parts.append(np.ones(len(tau), dtype=bool))
            rs_parts.append(np.ones(len(tau), dtype=bool))
            cur_frame += len(tau)
            blend_spans.append((i - 1, b_start, cur_frame))

        start_f = cur_frame
        pos_parts.append(ch.sparse5_pos)
        quat_parts.append(ch.sparse5_quat)
        ls_parts.append(ch.left_stance)
        rs_parts.append(ch.right_stance)
        cur_frame += len(ch.sparse5_pos)
        chunk_spans.append((start_f, cur_frame))

    full_pos = np.concatenate(pos_parts, axis=0)
    full_quat = quat_continuity_wxyz(np.concatenate(quat_parts, axis=0))
    full_ls = np.concatenate(ls_parts, axis=0)
    full_rs = np.concatenate(rs_parts, axis=0)
    total_t = len(full_pos)

    # Merge ObjectTracks across chunks (objects hold their first/last pose outside active chunks,
    # and use min-jerk C^2 interpolation across stitched transition blends)
    all_obj_names: list[str] = []
    obj_meta: dict[str, tuple[str, tuple[float, float, float], float]] = {}
    for ch in chunks:
        for oname, (oshape, osize, omass, _, _) in ch.objects.items():
            if oname not in obj_meta:
                all_obj_names.append(oname)
                obj_meta[oname] = (oshape, osize, omass)

    merged_objects: list[ObjectTrack] = []
    obj_by_name: dict[str, ObjectTrack] = {}
    for oname in all_obj_names:
        oshape, osize, omass = obj_meta[oname]
        opos = np.zeros((total_t, 3), dtype=np.float64)
        oquat = np.zeros((total_t, 4), dtype=np.float64)
        oquat[:, 0] = 1.0
        filled = np.zeros(total_t, dtype=bool)
        for ch, (sf, ef) in zip(chunks, chunk_spans):
            if oname in ch.objects:
                _, _, _, p_sub, q_sub = ch.objects[oname]
                opos[sf:ef] = p_sub
                oquat[sf:ef] = q_sub
                filled[sf:ef] = True
        # Smooth min-jerk fill across adjacent blend intervals where both neighboring chunks hold the object
        for prev_i, bs, be in blend_spans:
            if oname in chunks[prev_i].objects and oname in chunks[prev_i + 1].objects:
                p0 = opos[bs - 1]
                p1 = opos[be]
                q0 = oquat[bs - 1]
                q1 = oquat[be]
                if float(np.dot(q0, q1)) < 0.0:
                    q1 = -q1
                n_b = be - bs
                tau = np.linspace(0.0, 1.0, n_b + 2)[1:-1]
                s = min_jerk(tau)
                opos[bs:be] = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
                oquat[bs:be] = quat_normalize_wxyz(q0[None, :] + s[:, None] * (q1 - q0)[None, :])
                filled[bs:be] = True
        # Fill any remaining outer/interior gaps cleanly
        idx_valid = np.flatnonzero(filled)
        if len(idx_valid) > 0:
            first_v, last_v = int(idx_valid[0]), int(idx_valid[-1])
            opos[:first_v] = opos[first_v]
            oquat[:first_v] = oquat[first_v]
            opos[last_v + 1 :] = opos[last_v]
            oquat[last_v + 1 :] = oquat[last_v]
            gaps = np.flatnonzero(~filled)
            gaps = gaps[(gaps > first_v) & (gaps < last_v)]
            if len(gaps) > 0:
                for ax in range(3):
                    opos[gaps, ax] = np.interp(gaps, idx_valid, opos[idx_valid, ax])
                for ax in range(4):
                    oquat[gaps, ax] = np.interp(gaps, idx_valid, oquat[idx_valid, ax])
                oquat = quat_normalize_wxyz(oquat)
        track_obj = ObjectTrack(name=oname, shape=oshape, size_m=osize, pos_w=opos, quat_w=oquat, mass_kg=omass)
        merged_objects.append(track_obj)
        obj_by_name[oname] = track_obj

    # Merge GraspConstraints and preserve continuous active grasp across adjacent blend intervals
    merged_grasps: list[GraspConstraint] = []
    grasp_map: dict[tuple[Literal["left", "right"], str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, (sf, ef) in zip(chunks, chunk_spans):
        for hand, oname, lp, lq, act in ch.grasps:
            key = (hand, oname)
            if key not in grasp_map:
                grasp_map[key] = (lp.copy(), lq.copy(), np.zeros(total_t, dtype=bool))
            grasp_map[key][2][sf:ef] |= act

    for (hand, oname), (lp, lq, act) in grasp_map.items():
        w_idx = 2 if hand == "left" else 3
        obj_tr = obj_by_name.get(oname)
        if obj_tr is not None:
            for _, bs, be in blend_spans:
                if bs > 0 and be < total_t and bool(act[bs - 1]) and bool(act[be]):
                    act[bs:be] = True
                    full_pos[bs:be, w_idx] = obj_tr.pos_w[bs:be] + quat_rotate_vec(
                        obj_tr.quat_w[bs:be], np.broadcast_to(lp, (be - bs, 3))
                    )
                    full_quat[bs:be, w_idx] = quat_mul_wxyz(
                        obj_tr.quat_w[bs:be], np.broadcast_to(lq, (be - bs, 4))
                    )
        merged_grasps.append(GraspConstraint(hand=hand, obj_name=oname, local_pos=lp, local_quat=lq, active=act))

    full_quat = quat_continuity_wxyz(full_quat)

    track = RobotTaskTrack(
        robot=robot_name,
        fps=fps,
        sparse5_pos=full_pos,
        sparse5_quat=full_quat,
        contacts=ContactSchedule(left_stance=full_ls, right_stance=full_rs),
        family=family,
        stages=[ch.name for ch in chunks],
        metadata=dict(metadata),
        grasps=merged_grasps,
    )
    return SceneSpec(scene_id=scene_id, fps=fps, objects=merged_objects, robots=[track])


def _compose_composite_task(
    state: RobotState,
    prof: MorphologyProfile,
    nom: NominalPose,
    fps: float,
    rng: np.random.Generator,
    recipe: str | None = None,
) -> list[StageChunk]:
    """Grammar composer chaining 3-4 stages into a 10-16s multi-phase loco-manipulation task."""
    recipes = FAMILY_STAGES["composite_task"]
    chosen = recipe if recipe in recipes else str(rng.choice(recipes))
    chunks: list[StageChunk] = []
    st = state.copy()

    if chosen == "walk_adjust_pick_carry":
        c1 = _stage_walk_to_stop(st, prof, nom, fps, rng, dist_range=(0.45, 0.60), hold_s=0.30)
        chunks.append(c1)
        st = c1.end_state
        c2 = _stage_step_adjust(st, prof, nom, fps, rng, hold_s=0.30, n_pairs=1)
        chunks.append(c2)
        st = c2.end_state
        c3 = _stage_crouch_pick_place(st, prof, nom, fps, rng, keep_carrying=True)
        chunks.append(c3)
        st = c3.end_state
        c4 = _stage_bimanual_carry_walk(st, prof, nom, fps, rng, dist_range=(0.50, 0.65), hold_s=0.80, min_strides=2)
        chunks.append(c4)
    elif chosen == "walk_drawer_handover":
        c1 = _stage_walk_to_stop(st, prof, nom, fps, rng, dist_range=(0.45, 0.65), hold_s=0.30)
        chunks.append(c1)
        st = c1.end_state
        c2 = _stage_linear_slide_pull_push(st, prof, nom, fps, rng)
        chunks.append(c2)
        st = c2.end_state
        c3 = _stage_handover_wait_receive(st, prof, nom, fps, rng, compact=True)
        chunks.append(c3)
    elif chosen == "turn_walk_lift_turn":
        c1 = _stage_turn_in_place(st, prof, nom, fps, rng, angle_deg=float(rng.choice([-30.0, 30.0])), hold_s=0.30)
        chunks.append(c1)
        st = c1.end_state
        c2 = _stage_walk_to_stop(st, prof, nom, fps, rng, dist_range=(0.45, 0.60), hold_s=0.30)
        chunks.append(c2)
        st = c2.end_state
        c3 = _stage_lift_and_hold(st, prof, nom, fps, rng, compact=True)
        chunks.append(c3)
        st = c3.end_state
        c4 = _stage_turn_in_place(st, prof, nom, fps, rng, angle_deg=float(rng.choice([-30.0, 30.0])), hold_s=0.70)
        chunks.append(c4)
    elif chosen == "walk_door_walk":
        c1 = _stage_walk_to_stop(st, prof, nom, fps, rng, dist_range=(0.50, 0.75), hold_s=0.35)
        chunks.append(c1)
        st = c1.end_state
        c2 = _stage_hinge_arc_open(st, prof, nom, fps, rng)
        chunks.append(c2)
        st = c2.end_state
        c3 = _stage_walk_to_stop(st, prof, nom, fps, rng, dist_range=(0.50, 0.75), hold_s=1.0)
        chunks.append(c3)
    else:  # adjust_pick_carry_hold
        c1 = _stage_step_adjust(st, prof, nom, fps, rng, hold_s=0.30, n_pairs=1)
        chunks.append(c1)
        st = c1.end_state
        c2 = _stage_crouch_pick_place(st, prof, nom, fps, rng, keep_carrying=True)
        chunks.append(c2)
        st = c2.end_state
        c3 = _stage_bimanual_carry_walk(st, prof, nom, fps, rng, dist_range=(0.50, 0.65), hold_s=0.30, min_strides=2)
        chunks.append(c3)
        st = c3.end_state
        c4 = _stage_static_hold_bimanual(st, prof, nom, fps, rng, dur_range=(2.0, 2.4))
        chunks.append(c4)

    return chunks


# ---------------------------------------------------------------------------
# Public Generator Entry Points
# ---------------------------------------------------------------------------


def generate_scene(
    robot: str,
    family: str,
    seed: int = 42,
    *,
    fps: float = 30.0,
    stage: str | None = None,
    profile: MorphologyProfile | None = None,
    nominal_pose: NominalPose | None = None,
    scene_id: str | None = None,
) -> SceneSpec:
    """Generate one deterministic single-robot loco-manipulation ``SceneSpec``.

    Parameters:
        robot: Robot name or alias (``unitree_g1``, ``agibot_a3``, ``unitree_h2``).
        family: One of ``FAMILIES``.
        seed: Deterministic RNG seed.
        fps: Trajectory sample rate (30.0 Hz default for native ``roto`` SQP).
        stage: Optional specific sub-stage inside ``family`` (randomly chosen if None).
        profile: Optional custom ``MorphologyProfile``.
        nominal_pose: Optional exact FK-measured ``NominalPose`` (defaults to built-in FK preset).
        scene_id: Optional identifier for the scene.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    canon = canonical_robot_name(robot)
    prof = profile if profile is not None else get_robot_profile(canon)
    nom = nominal_pose if nominal_pose is not None else get_default_nominal_pose(canon)

    rng = np.random.default_rng(int(seed))
    state = _initial_state(nom)
    sub = stage if stage is not None else str(rng.choice(FAMILY_STAGES[family]))

    if family == "loco_stop":
        if sub == "walk_to_stop":
            chunks = [_stage_walk_to_stop(state, prof, nom, fps, rng)]
        elif sub == "turn_in_place":
            chunks = [_stage_turn_in_place(state, prof, nom, fps, rng)]
        elif sub == "step_adjust":
            chunks = [_stage_step_adjust(state, prof, nom, fps, rng)]
        else:
            raise ValueError(f"Unknown loco_stop stage {sub!r}")
    elif family == "crouch_reach":
        if sub == "crouch_pick_place":
            chunks = [_stage_crouch_pick_place(state, prof, nom, fps, rng, keep_carrying=False)]
        elif sub == "torso_lean_reach":
            chunks = [_stage_torso_lean_reach(state, prof, nom, fps, rng)]
        else:
            raise ValueError(f"Unknown crouch_reach stage {sub!r}")
    elif family == "bimanual_carry":
        if sub == "bimanual_carry_walk":
            chunks = [_stage_bimanual_carry_walk(state, prof, nom, fps, rng)]
        elif sub == "lift_and_hold":
            chunks = [_stage_lift_and_hold(state, prof, nom, fps, rng)]
        else:
            raise ValueError(f"Unknown bimanual_carry stage {sub!r}")
    elif family == "articulated_interact":
        if sub == "linear_slide_pull_push":
            chunks = [_stage_linear_slide_pull_push(state, prof, nom, fps, rng)]
        elif sub == "hinge_arc_open":
            chunks = [_stage_hinge_arc_open(state, prof, nom, fps, rng)]
        else:
            raise ValueError(f"Unknown articulated_interact stage {sub!r}")
    elif family == "static_balance":
        if sub == "static_hold_bimanual":
            chunks = [_stage_static_hold_bimanual(state, prof, nom, fps, rng)]
        elif sub == "narrow_stance_reach":
            chunks = [_stage_narrow_stance_reach(state, prof, nom, fps, rng)]
        elif sub == "single_leg_balance":
            chunks = [_stage_single_leg_balance(state, prof, nom, fps, rng)]
        elif sub == "handover_wait_receive":
            chunks = [_stage_handover_wait_receive(state, prof, nom, fps, rng)]
        else:
            raise ValueError(f"Unknown static_balance stage {sub!r}")
    elif family == "composite_task":
        chunks = _compose_composite_task(state, prof, nom, fps, rng, recipe=sub)
    else:
        raise ValueError(f"Unhandled family {family!r}")

    sid = scene_id or f"synth_{canon}_{family}_{sub}_s{int(seed)}"
    meta = {
        "robot": canon,
        "family": family,
        "sub_stage": sub,
        "seed": int(seed),
        "height_m": prof.height_m,
        "standing_pelvis_z_m": prof.standing_pelvis_z_m,
        "arm_reach_m": prof.arm_reach_m,
    }
    return _stitch_chunks(chunks, canon, fps, family, sid, meta)


def generate_multi_robot_coop_scene(
    robots: Sequence[str],
    seed: int = 42,
    *,
    fps: float = 30.0,
    scene_id: str | None = None,
) -> SceneSpec:
    """Build a multi-robot cooperative carry ``SceneSpec`` where 2 robots share one ObjectTrack.

    Demonstrates that ``SceneSpec`` natively supports cooperative multi-robot loco-manipulation
    sharing a single ``ObjectTrack`` with per-robot ``GraspConstraint``s.
    """
    if len(robots) != 2:
        raise ValueError(f"Expected 2 robots for cooperative carry, got {len(robots)}")
    rng = np.random.default_rng(int(seed))
    r0, r1 = canonical_robot_name(robots[0]), canonical_robot_name(robots[1])
    p0, p1 = get_robot_profile(r0), get_robot_profile(r1)
    n0, n1 = get_default_nominal_pose(r0), get_default_nominal_pose(r1)

    beam_len = 1.15
    carry_z = 0.5 * (n0.pos[2, 2] + n1.pos[2, 2]) + 0.05
    # Robot 0 at x=-0.75 facing +X, Robot 1 at x=+0.75 facing -X, both walking laterally (+Y) together
    dist_y = float(rng.uniform(0.55, 0.90))
    n_steps = 4
    t_step = 0.65
    t_hold = 1.2

    def _lat_walk(prof: MorphologyProfile, nom: NominalPose, x0: float, yaw0: float) -> StageChunk:
        st = _initial_state(nom, xy0=(x0, 0.0), yaw0=yaw0)
        foot_x0 = 0.5 * float(nom.pos[4, 0] + nom.pos[5, 0])
        base_c = 0.5 * (st.lfoot_xy + st.rfoot_xy) - rot_z_2d(yaw0, np.array([foot_x0, 0.0]))
        lead: Literal["left", "right"] = "left" if math.cos(yaw0) >= 0.0 else "right"
        trail: Literal["left", "right"] = "right" if lead == "left" else "left"
        steps: list[tuple[Literal["left", "right"], np.ndarray, float]] = []
        for k in range(1, n_steps + 1):
            c_k = base_c + np.array([0.0, dist_y * (k / n_steps)], dtype=np.float64)
            steps.append((lead, _nominal_foot_xy_from_pelvis(c_k, yaw0, nom, lead), yaw0))
            steps.append((trail, _nominal_foot_xy_from_pelvis(c_k, yaw0, nom, trail), yaw0))
        return _synthesize_footsteps(
            st, prof, nom, fps, steps, stage_name="coop_carry_walk", step_dur=t_step, shift_dur=0.28, hold_after_s=t_hold, arm_swing_amp=0.0
        )

    c0 = _lat_walk(p0, n0, -0.75, 0.0)
    c1 = _lat_walk(p1, n1, +0.75, math.pi)
    t_len = min(len(c0.sparse5_pos), len(c1.sparse5_pos))

    obj_pos = np.zeros((t_len, 3), dtype=np.float64)
    obj_pos[:, 0] = 0.5 * (c0.sparse5_pos[:t_len, 0, 0] + c1.sparse5_pos[:t_len, 0, 0])
    obj_pos[:, 1] = 0.5 * (c0.sparse5_pos[:t_len, 0, 1] + c1.sparse5_pos[:t_len, 0, 1])
    obj_pos[:, 2] = carry_z
    obj_quat = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (t_len, 4)).copy()
    beam = ObjectTrack(name="shared_beam", shape="box", size_m=(beam_len, 0.24, 0.16), pos_w=obj_pos, quat_w=obj_quat, mass_kg=4.0)

    tracks: list[RobotTaskTrack] = []
    for rname, ch, nom, end_sign in ((r0, c0, n0, -1.0), (r1, c1, n1, +1.0)):
        pos = ch.sparse5_pos[:t_len].copy()
        quat = ch.sparse5_quat[:t_len].copy()
        lp_l = np.array([end_sign * 0.45 * beam_len, -end_sign * 0.14, 0.0], dtype=np.float64)
        lp_r = np.array([end_sign * 0.45 * beam_len, +end_sign * 0.14, 0.0], dtype=np.float64)
        # Exact rigid local grasp orientations at attachment (t=0): q_local = conj(obj_quat[0]) * wrist_quat[0]
        lq_l = quat_normalize_wxyz(quat_mul_wxyz(quat_conj_wxyz(obj_quat[0]), quat[0, 2]))
        lq_r = quat_normalize_wxyz(quat_mul_wxyz(quat_conj_wxyz(obj_quat[0]), quat[0, 3]))
        pos[:, 2] = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_l, (t_len, 3)))
        pos[:, 3] = obj_pos + quat_rotate_vec(obj_quat, np.broadcast_to(lp_r, (t_len, 3)))
        quat[:, 2] = quat_continuity_wxyz(quat_mul_wxyz(obj_quat, np.broadcast_to(lq_l, (t_len, 4))))
        quat[:, 3] = quat_continuity_wxyz(quat_mul_wxyz(obj_quat, np.broadcast_to(lq_r, (t_len, 4))))
        act = np.ones(t_len, dtype=bool)
        tracks.append(
            RobotTaskTrack(
                robot=rname,
                fps=fps,
                sparse5_pos=pos,
                sparse5_quat=quat,
                contacts=ContactSchedule(left_stance=ch.left_stance[:t_len], right_stance=ch.right_stance[:t_len]),
                family="bimanual_carry",
                stages=["coop_carry_walk"],
                metadata={"seed": int(seed), "cooperative": True},
                grasps=[
                    GraspConstraint(hand="left", obj_name="shared_beam", local_pos=lp_l, local_quat=lq_l, active=act),
                    GraspConstraint(hand="right", obj_name="shared_beam", local_pos=lp_r, local_quat=lq_r, active=act),
                ],
            )
        )

    return SceneSpec(
        scene_id=scene_id or f"coop_{r0}_{r1}_s{int(seed)}",
        fps=fps,
        objects=[beam],
        robots=tracks,
    )
