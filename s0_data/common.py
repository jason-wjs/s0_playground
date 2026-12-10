"""Shared headless MuJoCo, quaternion, resampling, and clip I/O utilities for s0_data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from s0_assets.registry import S0RobotSpec

# Canonical 29-DoF joint order of LAFAN1 G1 CSVs (root_pos(3), root_quat_xyzw(4), joints(29))
G1_LAFAN_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


# ---------------------------------------------------------------------------
# Quaternion & rotation helpers (wxyz convention unless explicitly named)
# ---------------------------------------------------------------------------


def quat_normalize_wxyz(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > eps, norm, 1.0)
    out = q / safe
    # Replace zero-norm rows with identity quaternion
    bad = (norm <= eps).squeeze(-1)
    if np.any(bad):
        out = out.copy()
        out[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_continuity_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Enforce hemisphere continuity along axis 0 for a (T, ..., 4) quaternion trajectory."""
    q = quat_normalize_wxyz(q_wxyz).copy()
    if q.shape[0] <= 1:
        return q
    for t in range(1, q.shape[0]):
        dots = np.sum(q[t - 1] * q[t], axis=-1, keepdims=True)
        q[t] = np.where(dots < 0.0, -q[t], q[t])
    return q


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


def quat_from_euler_xyz(euler_xyz_rad: np.ndarray) -> np.ndarray:
    """Intrinsic/extrinsic XYZ Euler angles (rad) -> wxyz quaternion."""
    xyzw = Rotation.from_euler("xyz", np.asarray(euler_xyz_rad, dtype=np.float64)).as_quat()
    return quat_xyzw_to_wxyz(xyzw)


def quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized spherical linear interpolation between unit wxyz quaternions.

    Args:
        q0: (..., 4) wxyz
        q1: (..., 4) wxyz
        alpha: (...) interpolation weights in [0, 1]
    """
    q0 = quat_normalize_wxyz(q0)
    q1 = quat_normalize_wxyz(q1)
    a = np.asarray(alpha, dtype=np.float64)[..., None]

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    # Linear fallback when quaternions are nearly identical
    linear = quat_normalize_wxyz((1.0 - a) * q0 + a * q1)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    use_slerp = sin_theta > 1e-6
    safe_sin = np.where(use_slerp, sin_theta, 1.0)
    w0 = np.sin((1.0 - a) * theta) / safe_sin
    w1 = np.sin(a * theta) / safe_sin
    slerp = quat_normalize_wxyz(w0 * q0 + w1 * q1)
    return np.where(use_slerp, slerp, linear)


def resample_motion(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    src_fps: float,
    target_fps: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample (root_pos, root_quat_wxyz, joint_pos) from src_fps to target_fps.

    Uses linear interpolation for positions/joints and SLERP for root quaternion,
    matching PartyMimic's MotionLib resampling grid.
    """
    if src_fps <= 0.0 or target_fps <= 0.0:
        raise ValueError(f"FPS must be positive, got src={src_fps}, target={target_fps}")

    p = np.asarray(root_pos, dtype=np.float64)
    q = quat_continuity_wxyz(np.asarray(root_quat_wxyz, dtype=np.float64))
    j = np.asarray(joint_pos, dtype=np.float64)
    t_src = p.shape[0]
    if t_src == 0:
        raise ValueError("Cannot resample empty motion clip.")
    if t_src == 1 or abs(src_fps - target_fps) < 1e-3:
        return p.astype(np.float32), q.astype(np.float32), j.astype(np.float32)

    dt_target = 1.0 / float(target_fps)
    dur = (t_src - 1) / float(src_fps)
    n_dst = int(np.floor(dur / dt_target + 1e-9)) + 1
    t_grid = np.arange(n_dst, dtype=np.float64) * dt_target * float(src_fps)
    i0 = np.clip(np.floor(t_grid).astype(np.int64), 0, t_src - 2)
    i1 = i0 + 1
    alpha = np.clip(t_grid - i0.astype(np.float64), 0.0, 1.0)

    p_dst = p[i0] * (1.0 - alpha[:, None]) + p[i1] * alpha[:, None]
    j_dst = j[i0] * (1.0 - alpha[:, None]) + j[i1] * alpha[:, None]
    q_dst = quat_continuity_wxyz(quat_slerp_wxyz(q[i0], q[i1], alpha))
    return p_dst.astype(np.float32), q_dst.astype(np.float32), j_dst.astype(np.float32)


# ---------------------------------------------------------------------------
# MuJoCo & RobotSpec helpers
# ---------------------------------------------------------------------------


def build_mj_joint_qpos_indices(
    model: mujoco.MjModel,
    joint_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (qpos_indices, joint_ids) matching ``joint_names`` in order."""
    qpos_idx = np.empty(len(joint_names), dtype=np.int64)
    jnt_ids = np.empty(len(joint_names), dtype=np.int64)
    for i, name in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint {name!r} not found in MuJoCo model.")
        jnt_ids[i] = jid
        qpos_idx[i] = int(model.jnt_qposadr[jid])
    return qpos_idx, jnt_ids


def compute_foot_sole_offsets(
    model: mujoco.MjModel,
    foot_bodies: Sequence[str],
    fallback: float = -0.04,
) -> dict[str, float]:
    """Compute local-frame lowest collision z offset (sole_z - body_z) per foot body."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    offsets: dict[str, float] = {}
    for body_name in foot_bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"Foot body {body_name!r} not found in MuJoCo model.")
        body_z = float(data.xpos[bid, 2])
        min_z = float("inf")
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) != bid:
                continue
            if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            gtype = int(model.geom_type[gid])
            gz = float(data.geom_xpos[gid, 2])
            gsize = model.geom_size[gid]
            if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                low = gz - float(gsize[0])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                rot = data.geom_xmat[gid].reshape(3, 3)
                low = gz - (abs(float(rot[2, 2])) * float(gsize[1]) + float(gsize[0]))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                rot = data.geom_xmat[gid].reshape(3, 3)
                low = gz - float(np.sum(np.abs(rot[2, :]) * gsize))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                rot = data.geom_xmat[gid].reshape(3, 3)
                low = gz - (abs(float(rot[2, 2])) * float(gsize[1]) + np.hypot(rot[2, 0], rot[2, 1]) * float(gsize[0]))
            else:
                low = gz
            min_z = min(min_z, low)
        offsets[body_name] = float(min_z - body_z) if np.isfinite(min_z) else float(fallback)
    return offsets


def compute_grounded_standing_qpos(
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    sole_offsets: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return a standing qpos with default_joint_pos and lowest foot sole resting on z = 0."""
    if sole_offsets is None:
        sole_offsets = compute_foot_sole_offsets(model, spec.foot_bodies)
    qpos_idx, _ = build_mj_joint_qpos_indices(model, spec.joint_names)
    data = mujoco.MjData(model)
    data.qpos[0:3] = spec.init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_idx] = np.asarray(spec.default_joint_pos_list(), dtype=np.float64)
    mujoco.mj_forward(model, data)

    lowest_sole_z = min(
        float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fb), 2]) + sole_offsets[fb]
        for fb in spec.foot_bodies
    )
    data.qpos[2] -= lowest_sole_z
    mujoco.mj_forward(model, data)
    return data.qpos.copy(), sole_offsets


# ---------------------------------------------------------------------------
# Clip loading & saving
# ---------------------------------------------------------------------------


def load_lafan_g1_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load LAFAN1 G1 CSV (root_pos(3), root_quat_xyzw(4), joints(29)).

    Returns:
        root_pos: (T, 3) float32
        root_quat_wxyz: (T, 4) float32
        joint_pos: (T, 29) float32 in G1_LAFAN_JOINT_NAMES order
    """
    raw = np.loadtxt(csv_path, delimiter=",")
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.shape[1] != 7 + len(G1_LAFAN_JOINT_NAMES):
        raise ValueError(
            f"Expected {7 + len(G1_LAFAN_JOINT_NAMES)} columns in LAFAN1 G1 CSV {csv_path}, got {raw.shape}"
        )
    root_pos = raw[:, 0:3].astype(np.float32)
    root_quat_wxyz = quat_continuity_wxyz(quat_xyzw_to_wxyz(raw[:, 3:7])).astype(np.float32)
    joint_pos = raw[:, 7:].astype(np.float32)
    return root_pos, root_quat_wxyz, joint_pos


def reorder_joints(
    joint_pos: np.ndarray,
    src_joint_names: Sequence[str],
    dst_joint_names: Sequence[str],
) -> np.ndarray:
    """Reorder joint_pos (T, J_src) from src_joint_names into dst_joint_names order."""
    src_map = {name: idx for idx, name in enumerate(src_joint_names)}
    missing = [name for name in dst_joint_names if name not in src_map]
    if missing:
        raise KeyError(f"Cannot reorder joints; missing from source: {missing}")
    indices = [src_map[name] for name in dst_joint_names]
    return np.asarray(joint_pos[:, indices], dtype=np.float32)


def progress_bar(iterable: Any = None, **kwargs: Any) -> Any:
    """Return a tqdm progress bar if installed, otherwise a lightweight no-op shim."""
    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        if iterable is not None:
            return iterable

        class _NoOpBar:
            def update(self, _n: int = 1) -> None:
                pass

            def close(self) -> None:
                pass

        return _NoOpBar()


def save_raw_clip_npz(
    output_path: Path,
    *,
    fps: float,
    joint_names: Sequence[str],
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    **extra: Any,
) -> Path:
    """Save a canonical retarget/synth clip .npz file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "fps": np.float32(fps),
        "joint_names": np.asarray(list(joint_names), dtype=str),
        "root_pos": np.asarray(root_pos, dtype=np.float32),
        "root_quat": quat_continuity_wxyz(np.asarray(root_quat, dtype=np.float64)).astype(np.float32),
        "joint_pos": np.asarray(joint_pos, dtype=np.float32),
    }
    for k, v in extra.items():
        if v is not None:
            payload[k] = v
    np.savez_compressed(output_path, **payload)
    return output_path
