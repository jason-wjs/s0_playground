"""Dexterous hand rigid-body inertia profiles and virtual-palm transforms.

Design invariants:
  - Pure rigid-body inertia composition via the exact 3D parallel-axis theorem
    (Steiner's theorem) on ``model.body_mass``, ``body_ipos``, ``body_inertia``,
    and ``body_iquat``.
  - Never injects hand collision geometry into training MJCFs (preserves RL
    convergence stability on human MoCap corpora).
  - Provides deterministic ``T_wrist_to_palm`` virtual-palm / TCP kinematics and
    read-only offline palm-envelope clearance auditing for Sim2Sim evaluation.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import mujoco
import numpy as np
import yaml

from s0_assets.registry import ASSETS_ROOT, S0RobotSpec

AttachMode = Literal["replace_body", "replace_distal", "add_to_body"]
Side = Literal["left", "right"]

_MIN_INERTIA = 1e-9


def _refresh_model_constants(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Refresh MuJoCo derived inertia constants without overwriting live ``data.qpos``/``qvel``."""
    scratch = mujoco.MjData(model)
    mujoco.mj_setConst(model, scratch)
    mujoco.mj_forward(model, data)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to ``(3, 3)`` rotation matrix."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert right-handed ``(3, 3)`` rotation matrix to canonical unit quaternion ``[w, x, y, z]``."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of ``(..., 4)`` wxyz quaternions."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    norm = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norm, 1e-12)


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v`` by unit wxyz quaternion(s) ``q``."""
    q_w = q[..., :1]
    q_v = q[..., 1:4]
    t = 2.0 * np.cross(q_v, v)
    return v + q_w * t + np.cross(q_v, t)


def box_diag_inertia(mass_kg: float, size_xyz_m: Sequence[float]) -> tuple[float, float, float]:
    """Principal moments of inertia for a uniform solid box ``(lx, ly, lz)`` about its COM."""
    lx, ly, lz = (float(size_xyz_m[0]), float(size_xyz_m[1]), float(size_xyz_m[2]))
    m = float(mass_kg)
    return (
        m * (ly * ly + lz * lz) / 12.0,
        m * (lx * lx + lz * lz) / 12.0,
        m * (lx * lx + ly * ly) / 12.0,
    )


def compose_rigid_bodies(
    components: Sequence[tuple[float, np.ndarray, np.ndarray]],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compose rigid bodies in a shared body frame using the exact 3D parallel-axis theorem.

    Args:
        components: Sequence of ``(mass_kg, com_body_3, inertia_about_own_com_3x3)``
            expressed in the common body coordinate frame.

    Returns:
        ``(total_mass, total_com_3, principal_diag_3, principal_iquat_wxyz_4)`` ready
        for MuJoCo's ``body_mass``, ``body_ipos``, ``body_inertia``, and ``body_iquat``.
    """
    valid: list[tuple[float, np.ndarray, np.ndarray]] = []
    for mass, com, inertia in components:
        m = float(mass)
        if m < 0.0:
            raise ValueError(f"Rigid body mass must be non-negative, got {m}")
        if m == 0.0:
            continue
        c = np.asarray(com, dtype=np.float64).reshape(3)
        I_mat = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
        valid.append((m, c, 0.5 * (I_mat + I_mat.T)))

    if not valid:
        raise ValueError("compose_rigid_bodies requires at least one positive-mass component")

    total_mass = float(sum(m for m, _, _ in valid))
    total_com = sum(m * c for m, c, _ in valid) / total_mass

    I_total = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for m, c, I_mat in valid:
        d = c - total_com
        I_total += I_mat + m * (float(np.dot(d, d)) * eye3 - np.outer(d, d))

    I_total = 0.5 * (I_total + I_total.T)
    evals, evecs = np.linalg.eigh(I_total)
    # Sort descending (MuJoCo convention) and enforce right-handed rotation matrix (det = +1)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], _MIN_INERTIA)
    Q = evecs[:, order].copy()
    if float(np.linalg.det(Q)) < 0.0:
        Q[:, 2] *= -1.0

    iquat = _mat_to_quat_wxyz(Q)
    return total_mass, total_com, evals, iquat


@dataclass(frozen=True)
class HandSpec:
    """Canonical physical and virtual-palm specification of a mounted dexterous hand."""

    name: str
    robot: str
    display_name: str
    attach_mode: AttachMode
    target_bodies: tuple[str, str]  # (left_body, right_body)
    mass_kg: float
    com_offset_m: tuple[float, float, float]
    diag_inertia: tuple[float, float, float]
    palm_offset_m: tuple[float, float, float]
    palm_quat_wxyz: tuple[float, float, float, float]
    palm_envelope_half_extents_m: tuple[float, float, float]
    flange_mass_kg: float = 0.0
    flange_com_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    flange_diag_inertia: tuple[float, float, float] = (0.0, 0.0, 0.0)
    default_object_payload_kg: float = 0.5
    mirror_right_y: bool = True
    spec_sha256: str = ""

    def _side_vec(self, vec: tuple[float, float, float], side: Side) -> np.ndarray:
        arr = np.array(vec, dtype=np.float64)
        if side == "right" and self.mirror_right_y:
            arr[1] = -arr[1]
        return arr

    def com_for_side(self, side: Side) -> np.ndarray:
        return self._side_vec(self.com_offset_m, side)

    def flange_com_for_side(self, side: Side) -> np.ndarray:
        return self._side_vec(self.flange_com_m, side)

    def palm_offset_for_side(self, side: Side) -> np.ndarray:
        return self._side_vec(self.palm_offset_m, side)

    def palm_quat_for_side(self, side: Side) -> np.ndarray:
        q = np.array(self.palm_quat_wxyz, dtype=np.float64)
        if side == "right" and self.mirror_right_y:
            # Mirror across XZ plane negates qx and qz
            q = np.array([q[0], -q[1], q[2], -q[3]], dtype=np.float64)
        n = float(np.linalg.norm(q))
        return q / max(n, 1e-12)


def _compute_hand_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _load_robot_hands_yaml(robot: str) -> dict[str, HandSpec]:
    yaml_path = ASSETS_ROOT / robot / "hands.yaml"
    if not yaml_path.exists():
        return {}
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("hands", {}) or {}
    out: dict[str, HandSpec] = {}
    for hname, h in entries.items():
        attach_mode = str(h.get("attach_mode", "replace_distal"))
        if attach_mode not in ("replace_body", "replace_distal", "add_to_body"):
            raise ValueError(f"Unsupported attach_mode {attach_mode!r} in {yaml_path} for hand {hname!r}")
        tb = tuple(str(x) for x in h["target_bodies"])
        if len(tb) != 2:
            raise ValueError(f"hand {hname!r} target_bodies must have length 2 (left, right), got {tb}")
        com = tuple(float(x) for x in h["com_offset_m"])
        diag_i = tuple(float(x) for x in h["diag_inertia"])
        palm_off = tuple(float(x) for x in h["palm_offset_m"])
        palm_q = tuple(float(x) for x in h.get("palm_quat_wxyz", (1.0, 0.0, 0.0, 0.0)))
        env_half = tuple(float(x) for x in h["palm_envelope_half_extents_m"])
        f_mass = float(h.get("flange_mass_kg", 0.0))
        f_com = tuple(float(x) for x in h.get("flange_com_m", (0.0, 0.0, 0.0)))
        f_diag = tuple(float(x) for x in h.get("flange_diag_inertia", (0.0, 0.0, 0.0)))
        obj_kg = float(h.get("default_object_payload_kg", 0.5))
        mirror_y = bool(h.get("mirror_right_y", True))
        if attach_mode == "replace_distal" and f_mass <= 0.0:
            raise ValueError(f"hand {hname!r} uses replace_distal and requires flange_mass_kg > 0")
        if float(h["mass_kg"]) <= 0.0:
            raise ValueError(f"hand {hname!r} mass_kg must be positive")
        hash_payload = {
            "robot": robot,
            "name": hname,
            "attach_mode": attach_mode,
            "target_bodies": list(tb),
            "mass_kg": float(h["mass_kg"]),
            "com_offset_m": list(com),
            "diag_inertia": list(diag_i),
            "flange_mass_kg": f_mass,
            "flange_com_m": list(f_com),
            "flange_diag_inertia": list(f_diag),
            "palm_offset_m": list(palm_off),
            "palm_quat_wxyz": list(palm_q),
            "palm_envelope_half_extents_m": list(env_half),
            "mirror_right_y": mirror_y,
        }
        out[str(hname)] = HandSpec(
            name=str(hname),
            robot=str(robot),
            display_name=str(h.get("display_name", hname)),
            attach_mode=attach_mode,  # type: ignore[arg-type]
            target_bodies=(tb[0], tb[1]),
            mass_kg=float(h["mass_kg"]),
            com_offset_m=(com[0], com[1], com[2]),
            diag_inertia=(diag_i[0], diag_i[1], diag_i[2]),
            palm_offset_m=(palm_off[0], palm_off[1], palm_off[2]),
            palm_quat_wxyz=(palm_q[0], palm_q[1], palm_q[2], palm_q[3]),
            palm_envelope_half_extents_m=(env_half[0], env_half[1], env_half[2]),
            flange_mass_kg=f_mass,
            flange_com_m=(f_com[0], f_com[1], f_com[2]),
            flange_diag_inertia=(f_diag[0], f_diag[1], f_diag[2]),
            default_object_payload_kg=obj_kg,
            mirror_right_y=mirror_y,
            spec_sha256=_compute_hand_sha256(hash_payload),
        )
    return out


def list_hands(robot: str | None = None) -> list[str]:
    """Return available hand names for a robot, or ``robot/hand`` keys across all robots."""
    if robot is not None:
        return sorted(_load_robot_hands_yaml(robot).keys())
    found: list[str] = []
    for p in sorted(ASSETS_ROOT.glob("*/hands.yaml")):
        r = p.parent.name
        for h in sorted(_load_robot_hands_yaml(r).keys()):
            found.append(f"{r}/{h}")
    return found


def get_hand_spec(robot: str, hand_name: str) -> HandSpec:
    """Load a validated ``HandSpec`` for ``(robot, hand_name)``."""
    hands = _load_robot_hands_yaml(robot)
    if hand_name not in hands:
        raise KeyError(
            f"Unknown hand {hand_name!r} for robot {robot!r}. Available: {sorted(hands.keys())}"
        )
    return hands[hand_name]


def compute_virtual_palm_pose(
    wrist_pos: np.ndarray,
    wrist_quat_wxyz: np.ndarray,
    hand_spec: HandSpec | None,
    *,
    side: Side,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform ``wrist_yaw_link`` pose(s) into Virtual Palm / TCP pose(s).

    If ``hand_spec`` is ``None``, returns the bare wrist pose unchanged.
    Supports both single ``(3,)/(4,)`` and batched ``(..., 3)/(..., 4)`` arrays.
    """
    pos = np.asarray(wrist_pos, dtype=np.float64)
    quat = np.asarray(wrist_quat_wxyz, dtype=np.float64)
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12)
    if hand_spec is None:
        return pos.copy(), quat.copy()
    offset = hand_spec.palm_offset_for_side(side)
    offset_b = np.broadcast_to(offset, pos.shape)
    palm_pos = pos + _quat_rotate_vec(quat, offset_b)
    q_local = hand_spec.palm_quat_for_side(side)
    q_local_b = np.broadcast_to(q_local, quat.shape)
    palm_quat = _quat_mul_wxyz(quat, q_local_b)
    return palm_pos, palm_quat


def apply_hand_inertia(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_spec: S0RobotSpec,
    hand_spec: HandSpec,
    *,
    object_payload_kg: float = 0.0,
) -> dict[str, Any]:
    """Apply pure rigid-body hand (+ optional grasped-object) inertia to a compiled MuJoCo model.

    Modifies ONLY ``body_mass``, ``body_ipos``, ``body_inertia``, and ``body_iquat``
    of the left/right hand target bodies and refreshes derived constants via
    ``mujoco.mj_setConst``. Never alters collision geoms.

    Returns a snapshot dict suitable for ``restore_hand_inertia`` alongside per-side diagnostics.
    """
    if hand_spec.robot != robot_spec.name:
        raise ValueError(
            f"HandSpec robot {hand_spec.robot!r} does not match S0RobotSpec {robot_spec.name!r}"
        )
    if float(object_payload_kg) < 0.0:
        raise ValueError(f"object_payload_kg must be >= 0, got {object_payload_kg}")

    snapshot = {
        "body_mass": model.body_mass.copy(),
        "body_ipos": model.body_ipos.copy(),
        "body_inertia": model.body_inertia.copy(),
        "body_iquat": model.body_iquat.copy(),
    }

    sides: tuple[Side, Side] = ("left", "right")
    applied_info: dict[str, Any] = {}
    obj_kg = float(object_payload_kg)
    # Approximate grasped object as a small 6 cm cube centered at the virtual palm / TCP
    obj_I = np.diag(box_diag_inertia(obj_kg, (0.06, 0.06, 0.06))) if obj_kg > 0.0 else np.zeros((3, 3))

    for side, body_name in zip(sides, hand_spec.target_bodies):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(
                f"HandSpec {hand_spec.name!r} target body {body_name!r} not found in MuJoCo model"
            )

        components: list[tuple[float, np.ndarray, np.ndarray]] = []
        if hand_spec.attach_mode == "add_to_body":
            R_old = _quat_wxyz_to_mat(model.body_iquat[bid])
            I_old = R_old @ np.diag(model.body_inertia[bid]) @ R_old.T
            components.append((float(model.body_mass[bid]), model.body_ipos[bid].copy(), I_old))
        elif hand_spec.attach_mode == "replace_distal":
            components.append(
                (
                    float(hand_spec.flange_mass_kg),
                    hand_spec.flange_com_for_side(side),
                    np.diag(np.asarray(hand_spec.flange_diag_inertia, dtype=np.float64)),
                )
            )
        elif hand_spec.attach_mode == "replace_body":
            pass  # Replace entire placeholder child body (e.g. A3 left/right_hand_Link)

        components.append(
            (
                float(hand_spec.mass_kg),
                hand_spec.com_for_side(side),
                np.diag(np.asarray(hand_spec.diag_inertia, dtype=np.float64)),
            )
        )
        if obj_kg > 0.0:
            components.append((obj_kg, hand_spec.palm_offset_for_side(side), obj_I))

        m_tot, com_tot, diag_tot, iquat_tot = compose_rigid_bodies(components)
        old_mass = float(model.body_mass[bid])
        model.body_mass[bid] = m_tot
        model.body_ipos[bid] = com_tot
        model.body_inertia[bid] = diag_tot
        model.body_iquat[bid] = iquat_tot
        applied_info[side] = {
            "body_name": body_name,
            "body_id": int(bid),
            "old_mass_kg": round(old_mass, 5),
            "new_mass_kg": round(m_tot, 5),
            "delta_mass_kg": round(m_tot - old_mass, 5),
            "new_com_m": [round(float(x), 5) for x in com_tot],
            "new_diag_inertia": [round(float(x), 7) for x in diag_tot],
        }

    _refresh_model_constants(model, data)
    return {"snapshot": snapshot, "sides": applied_info, "object_payload_kg": obj_kg}


def restore_hand_inertia(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    snapshot: dict[str, np.ndarray],
) -> None:
    """Restore body inertia arrays previously captured by ``apply_hand_inertia``."""
    model.body_mass[:] = snapshot["body_mass"]
    model.body_ipos[:] = snapshot["body_ipos"]
    model.body_inertia[:] = snapshot["body_inertia"]
    model.body_iquat[:] = snapshot["body_iquat"]
    _refresh_model_constants(model, data)


@contextmanager
def mounted_hand_context(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_spec: S0RobotSpec,
    hand_spec: HandSpec | None,
    *,
    object_payload_kg: float = 0.0,
) -> Iterator[dict[str, Any] | None]:
    """Context manager that temporarily mounts a hand's pure rigid-body inertia."""
    if hand_spec is None:
        if float(object_payload_kg) <= 0.0:
            yield None
            return
        # Bare-wrist fallback: add object point mass directly to wrist bodies at wrist COM
        snapshot = {
            "body_mass": model.body_mass.copy(),
            "body_ipos": model.body_ipos.copy(),
            "body_inertia": model.body_inertia.copy(),
            "body_iquat": model.body_iquat.copy(),
        }
        try:
            for bname in robot_spec.wrist_bodies:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    model.body_mass[bid] += float(object_payload_kg)
            _refresh_model_constants(model, data)
            yield {"bare_wrist_object_payload_kg": float(object_payload_kg)}
        finally:
            restore_hand_inertia(model, data, snapshot)
        return

    res = apply_hand_inertia(
        model,
        data,
        robot_spec,
        hand_spec,
        object_payload_kg=object_payload_kg,
    )
    try:
        yield res
    finally:
        restore_hand_inertia(model, data, res["snapshot"])


def _point_to_aabb_signed_dist(p: np.ndarray, half: np.ndarray) -> float:
    """Exact signed distance from 3D point ``p`` to origin-centered AABB ``[-half, +half]``."""
    q = np.abs(p) - half
    outside = float(np.linalg.norm(np.maximum(q, 0.0)))
    inside = float(min(max(float(q[0]), float(q[1]), float(q[2])), 0.0))
    return outside + inside


def _segment_to_aabb_signed_dist(a: np.ndarray, b: np.ndarray, half: np.ndarray) -> float:
    """Minimum signed distance between 3D line segment ``[a, b]`` and AABB ``[-half, +half]``."""
    d_ab = b - a
    if float(np.dot(d_ab, d_ab)) < 1e-18:
        return _point_to_aabb_signed_dist(a, half)

    # First check exact ray-AABB slab intersection on u in [0, 1] for penetration depth
    u_min, u_max = 0.0, 1.0
    intersects = True
    for i in range(3):
        if abs(float(d_ab[i])) < 1e-15:
            if abs(float(a[i])) > float(half[i]):
                intersects = False
                break
        else:
            t1 = (-float(half[i]) - float(a[i])) / float(d_ab[i])
            t2 = (float(half[i]) - float(a[i])) / float(d_ab[i])
            lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
            u_min = max(u_min, lo)
            u_max = min(u_max, hi)
            if u_min > u_max:
                intersects = False
                break

    if intersects:
        # Inside AABB: sample interior interval [u_min, u_max] to find deepest negative signed distance
        us = np.linspace(u_min, u_max, 9)
        pts = a[None, :] + us[:, None] * d_ab[None, :]
        return float(min(_point_to_aabb_signed_dist(pt, half) for pt in pts))

    # Outside AABB: convex 1D golden-section minimization of distance to AABB on u in [0, 1]
    lo, hi = 0.0, 1.0
    phi = 0.5 * (5.0 ** 0.5 - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _point_to_aabb_signed_dist(a + c * d_ab, half)
    fd = _point_to_aabb_signed_dist(a + d * d_ab, half)
    for _ in range(36):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _point_to_aabb_signed_dist(a + c * d_ab, half)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _point_to_aabb_signed_dist(a + d * d_ab, half)
    return float(min(fc, fd, _point_to_aabb_signed_dist(a, half), _point_to_aabb_signed_dist(b, half)))


def _obb_vs_obb_sat_clearance(
    c1: np.ndarray,
    R1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    R2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Exact 15-axis Separating Axis Theorem (SAT) signed clearance between two 3D OBBs.

    Returns a positive value (lower bound on Euclidean separation) if disjoint, or a
    negative value (signed penetration along minimum-overlap separating axis) if intersecting.
    """
    t = c2 - c1
    axes: list[np.ndarray] = [R1[:, 0], R1[:, 1], R1[:, 2], R2[:, 0], R2[:, 1], R2[:, 2]]
    for i in range(3):
        for j in range(3):
            ax = np.cross(R1[:, i], R2[:, j])
            n = float(np.linalg.norm(ax))
            if n > 1e-9:
                axes.append(ax / n)

    max_sep = -float("inf")
    for ax in axes:
        r1 = float(np.sum(h1 * np.abs(R1.T @ ax)))
        r2 = float(np.sum(h2 * np.abs(R2.T @ ax)))
        dist = abs(float(np.dot(t, ax)))
        sep = dist - (r1 + r2)
        if sep > max_sep:
            max_sep = sep
    return float(max_sep)


def audit_hand_envelope_clearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_spec: S0RobotSpec,
    hand_spec: HandSpec,
) -> dict[str, Any]:
    """Read-only offline audit of orientation-aware palm OBB clearance (inter-hand and vs body).

    Does NOT mutate ``model`` or affect physics simulation. Treats each hand as a full 3D
    oriented bounding box ``(p_palm, R_palm, palm_envelope_half_extents_m)`` and checks:
      1. Inter-hand OBB vs OBB via 15-axis SAT.
      2. Palm OBB vs every non-arm collision geom using exact narrow-phase tests for
         sphere, capsule, and box geoms, and true enclosing ``geom_rbound`` for meshes/others
         (broad-phase uses true enclosing radii only; never shrinks bounding radii).
    """
    mujoco.mj_forward(model, data)
    half = np.asarray(hand_spec.palm_envelope_half_extents_m, dtype=np.float64)
    palm_enclosing_r = float(np.linalg.norm(half))

    wrist_bids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in robot_spec.wrist_bodies
    ]
    palms: list[tuple[np.ndarray, np.ndarray]] = []
    for side, wbid in zip(("left", "right"), wrist_bids):
        p_w = data.xpos[wbid].copy()
        q_w = data.xquat[wbid].copy()
        p_palm, q_palm = compute_virtual_palm_pose(p_w, q_w, hand_spec, side=side)  # type: ignore[arg-type]
        palms.append((p_palm, _quat_wxyz_to_mat(q_palm)))

    # 1. Inter-hand OBB-vs-OBB clearance (15-axis SAT)
    inter_hand_clearance_m = _obb_vs_obb_sat_clearance(
        palms[0][0], palms[0][1], half, palms[1][0], palms[1][1], half
    )

    # 2. Palm OBB vs non-arm collision geoms
    excluded_substrings = ("shoulder", "elbow", "wrist", "hand", "arm", "floor", "ground")
    min_body_clearance_m = float("inf")
    closest_geom = ""
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        gtype = int(model.geom_type[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        bid = int(model.geom_bodyid[g])
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if any(tok in bname for tok in excluded_substrings):
            continue

        gpos = data.geom_xpos[g]
        gmat = data.geom_xmat[g].reshape(3, 3)
        gsize = model.geom_size[g]
        g_rbound = float(model.geom_rbound[g])
        if g_rbound <= 0.0:
            g_rbound = float(np.linalg.norm(gsize))

        for p_palm, R_palm in palms:
            # Exact conservative broad-phase rejection using true enclosing radii only
            broad_clr = float(np.linalg.norm(p_palm - gpos)) - (palm_enclosing_r + g_rbound)
            if broad_clr >= min_body_clearance_m:
                continue

            if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                c_loc = R_palm.T @ (gpos - p_palm)
                clr = _point_to_aabb_signed_dist(c_loc, half) - float(gsize[0])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                radius = float(gsize[0])
                half_len = float(gsize[1])
                axis_w = gmat[:, 2] * half_len
                a_loc = R_palm.T @ ((gpos - axis_w) - p_palm)
                b_loc = R_palm.T @ ((gpos + axis_w) - p_palm)
                clr = _segment_to_aabb_signed_dist(a_loc, b_loc, half) - radius
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                clr = _obb_vs_obb_sat_clearance(p_palm, R_palm, half, gpos, gmat, gsize[:3])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0:
                mid = int(model.geom_dataid[g])
                v0 = int(model.mesh_vertadr[mid])
                nv = int(model.mesh_vertnum[mid])
                if nv > 0:
                    verts = model.mesh_vert[v0 : v0 + nv]
                    vmin = np.min(verts, axis=0)
                    vmax = np.max(verts, axis=0)
                    c_mesh = gpos + gmat @ (0.5 * (vmin + vmax))
                    h_mesh = 0.5 * (vmax - vmin)
                    clr = _obb_vs_obb_sat_clearance(p_palm, R_palm, half, c_mesh, gmat, h_mesh)
                else:
                    c_loc = R_palm.T @ (gpos - p_palm)
                    clr = _point_to_aabb_signed_dist(c_loc, half) - g_rbound
            else:
                # Conservative enclosing sphere against palm OBB (zero false negatives for cylinder/ellipsoid)
                c_loc = R_palm.T @ (gpos - p_palm)
                clr = _point_to_aabb_signed_dist(c_loc, half) - g_rbound

            if clr < min_body_clearance_m:
                min_body_clearance_m = clr
                closest_geom = bname

    min_clearance_m = min(inter_hand_clearance_m, min_body_clearance_m)
    return {
        "inter_hand_clearance_mm": round(inter_hand_clearance_m * 1000.0, 2),
        "min_body_clearance_mm": round(min_body_clearance_m * 1000.0, 2) if np.isfinite(min_body_clearance_m) else None,
        "closest_body": closest_geom,
        "min_clearance_mm": round(min_clearance_m * 1000.0, 2),
        "collision": bool(min_clearance_m < 0.0),
    }
