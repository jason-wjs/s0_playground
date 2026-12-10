"""Whole-trajectory 6D-slot ``roto`` C++ SQP solver for ``agent_synth 2.0``.

Designed to run inside ``third_party/roto/.venv/bin/python`` (Python 3.14) using ONLY stdlib +
``numpy`` + ``scipy`` + ``mujoco`` + ``roto`` + pure-NumPy ``s0_data.agent_synth.dsl`` (zero
``yaml``, ``torch``, ``mink``, or ``s0_assets.registry`` imports).

Features:
- Unconditionally pins BLAS/OpenMP thread counts to 1 before importing numeric libraries.
- Maps ``unitree_g1``, ``agibot_a3``, and ``unitree_h2`` to their exact ``roto`` asset directories.
- Builds an 18-slot 6D tracking ``roto.retarget.problem.Problem`` (3 slots per sparse5 body, with
  foot slots placed directly on the sole plane so ``roto``'s Huber ground-contact rows automatically
  pin stance feet with zero slip).
- Enforces hard physical feasibility (finite qpos, ``self_collision_mm <= 1.0``,
  ``floor_penetration_mm <= 2.0``).
- Saves standard ``roto_npz`` clips readable by ``MotionLib.load_clip_arrays(..., fmt="roto_npz")``
  and ``fmt="auto"`` with zero schema changes.
- Supports multi-worker CPU parallelism (``--workers``), atomic writes, resumability, and emits
  ``train_synth_manifest.json`` + ``heldout_synth_manifest.json``.
"""

from __future__ import annotations

import os

# Pin BLAS/OpenMP threads to 1 BEFORE importing numpy/scipy/mujoco/roto.
BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
for _env_key in BLAS_THREAD_ENV_VARS:
    os.environ[_env_key] = "1"

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

# Ensure repo root is importable when executed directly inside third_party/roto/.venv/bin/python
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
import roto
from roto.ground import FLOOR
from roto.retarget.config import SqpConfig
from roto.retarget.problem import Problem, Robot, Source, load_robot
from roto.retarget.qa import STANCE_HEEL, STANCE_TOE, clip_qa
from roto.retarget.solver import solve

from s0_data.agent_synth.dsl import (
    FAMILIES,
    FAMILY_STAGES,
    MorphologyProfile,
    NominalPose,
    RobotTaskTrack,
    SceneSpec,
    canonical_robot_name,
    generate_scene,
    get_robot_profile,
    quat_normalize_wxyz,
)

# ---------------------------------------------------------------------------
# Robot Mapping & Feasibility Thresholds
# ---------------------------------------------------------------------------

ROTO_ROBOT_MAP: dict[str, str] = {
    "unitree_g1": "unitree_g1",
    "agibot_a3": "a3_ultra_t3d0",
    "unitree_h2": str(REPO_ROOT / "s0_assets" / "unitree_h2" / "roto"),
}

GENERATOR_VERSION = 2
MAX_SELF_COLLISION_MM = 1.0
MAX_FLOOR_PENETRATION_MM = 2.0
SLOT_RADIUS_M = 0.06


def assign_split(clip_idx: int, heldout_fraction: float) -> Literal["train", "heldout"]:
    """Deterministic, extension-invariant split rule.

    Growing ``num_clips_per_type`` NEVER moves an existing clip between ``train`` and ``heldout``:
    - clip_idx == 0 is always ``train`` (unless heldout_fraction >= 1.0).
    - clip_idx % stride == 1 is ``heldout`` where ``stride = max(2, round(1 / heldout_fraction))``.
    """
    frac = float(heldout_fraction)
    if frac <= 0.0:
        return "train"
    if frac >= 1.0:
        return "heldout"
    stride = max(2, int(round(1.0 / frac)))
    return "heldout" if (int(clip_idx) % stride == 1) else "train"


def deterministic_job_seed(base_seed: int, tag: str, clip_idx: int) -> int:
    """Stable per-job seed independent of ``num_clips_per_type`` or family ordering."""
    payload = f"{int(base_seed)}:{tag}:{int(clip_idx)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") & 0x7FFFFFFF

# Energy-matched 18-slot sparse5 weights + 2 soft elbow anti-nullspace hints (prevents 7-DoF arm swivel drift)
_BODY_POINT_COSTS: tuple[float, ...] = (150.0, 120.0, 160.0, 160.0, 250.0, 250.0)
_BODY_NORMAL_COSTS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
_ELBOW_HINT_POINT_COST: float = 6.0


def default_sqp_config() -> SqpConfig:
    """Default SqpConfig calibrated for 18-slot 6D sparse5 tracking at 30 Hz."""
    return SqpConfig(
        w_point=1.0,
        w_normal=4.0,
        w_acc=10.0,
        w_root_acc=3e3,
        w_root_rot=3e2,
        ground_margin=0.001,
        contact_full=0.01,
        contact_zero=0.03,
        contact_speed=0.02,
        w_contact=250.0,
        contact_delta=0.003,
        coll_margin=0.01,
        w_coll=1e4,
        max_iter=30,
    )


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _atomic_write_npz(dest: Path, **arrays: Any) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.stem}.", suffix=".tmp.npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(dest: Path, payload: Mapping[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.stem}.", suffix=".tmp.json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Robot Context: Grounded Standing Pose + 18 Sparse5 6D Slot Geometry
# ---------------------------------------------------------------------------


@dataclass
class RobotRotoContext:
    """Loaded ``roto`` assets, grounded standing pose, and 18-slot 6D (+2 elbow hint) geometry."""

    robot_name: str
    roto_arg: str
    profile: MorphologyProfile
    roto_robot: Robot
    model: mujoco.MjModel
    standing_qpos: np.ndarray  # (nq,) grounded default_joint_pos
    nominal_pose: NominalPose
    slot_body_names: np.ndarray  # (K,) str (18 sparse5 + 2 elbow hints)
    slot_local_pos: np.ndarray  # (K, 3) float64
    slot_local_normals: np.ndarray  # (K, 3) float64
    slot_point_costs: np.ndarray  # (K,) float64
    slot_normal_costs: np.ndarray  # (K,) float64
    slot_sparse5_idx: np.ndarray  # (18,) int in [0..5]
    elbow_rel_torso: np.ndarray  # (2, 3) nominal left/right elbow offset in torso frame
    wrist_rel_torso: np.ndarray  # (2, 3) nominal left/right wrist offset in torso frame
    head_rel_torso: np.ndarray | None  # (3,) nominal head offset in torso frame (if robot has actuated head joints)
    toe_local: np.ndarray  # (2, 3) left/right toe local pos on foot body
    heel_local: np.ndarray  # (2, 3) left/right heel local pos on foot body
    hinge_names: tuple[str, ...]
    hinge_qadr: np.ndarray


def build_robot_context(robot: str, ground_margin: float = 0.001) -> RobotRotoContext:
    """Load ``roto`` robot + compute exact FK grounded standing pose and 18-slot geometry."""
    canon = canonical_robot_name(robot)
    roto_arg = ROTO_ROBOT_MAP[canon]
    prof = get_robot_profile(canon)
    roto_robot = load_robot(roto_arg)
    model = roto.kin.load_model(roto_robot.model_path)

    # Verify all 6 sparse5 bodies exist in the roto MJCF
    for bname in prof.sparse5_bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            raise KeyError(f"[{canon}] sparse5 body {bname!r} not found in roto MJCF {roto_robot.model_path}")

    # Build grounded standing qpos from default_joint_pos
    q_stand = np.array(model.qpos0, dtype=np.float64)
    q_stand[0:3] = [0.0, 0.0, 1.0]
    q_stand[3:7] = [1.0, 0.0, 0.0, 0.0]
    for j in range(1, model.njnt):
        jname = model.joint(j).name
        val = 0.0
        for pat, v in prof.default_joint_pos.items():
            if re.fullmatch(pat, jname):
                val = float(v)
        q_stand[model.jnt_qposadr[j]] = val

    data = mujoco.MjData(model)
    data.qpos[:] = q_stand
    mujoco.mj_kinematics(model, data)

    floor_bodies = np.asarray(roto_robot.slots["floor_body_names"]).astype(str)
    floor_local = np.asarray(roto_robot.slots["floor_local_pos"], dtype=np.float64)
    floor_bid = np.array([model.body(n).id for n in floor_bodies], dtype=int)
    floor_world = roto.kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), floor_bid, floor_local)[0]
    min_z = float(floor_world[:, 2].min())
    q_stand[2] -= min_z - float(ground_margin)

    data.qpos[:] = q_stand
    mujoco.mj_kinematics(model, data)

    # Extract exact 6-keypoint standing poses
    s5_pos = np.zeros((6, 3), dtype=np.float64)
    s5_quat = np.zeros((6, 4), dtype=np.float64)
    for i, bname in enumerate(prof.sparse5_bodies):
        bid = model.body(bname).id
        s5_pos[i] = data.xpos[bid]
        s5_quat[i] = quat_normalize_wxyz(data.xquat[bid])

    # Extract exact sole geometry & inner foot clearance from roto's floor_local_pos
    foot_sole_z: list[float] = []
    toe_local = np.zeros((2, 3), dtype=np.float64)
    heel_local = np.zeros((2, 3), dtype=np.float64)
    sole_triplets: list[np.ndarray] = []
    left_min_y = float("inf")
    right_max_y = float("-inf")

    for fi, fbody in enumerate(prof.foot_bodies):
        sel = floor_bodies == fbody
        if not np.any(sel):
            raise ValueError(f"[{canon}] No floor_local_pos samples for foot body {fbody!r}")
        pts = floor_local[sel]
        z_sole = float(pts[:, 2].min())
        x_heel = float(np.percentile(pts[:, 0], 12.0))
        x_toe = float(np.percentile(pts[:, 0], 88.0))
        y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
        y_mid = 0.5 * (y_min + y_max)
        y_half = max(0.015, 0.5 * (y_max - y_min))

        foot_sole_z.append(-z_sole)
        heel_local[fi] = [x_heel, y_mid, z_sole]
        toe_local[fi] = [x_toe, y_mid, z_sole]
        # 3 non-collinear points directly on the sole plane -> full 6D pose + automatic roto contact pinning!
        sole_triplets.append(
            np.array(
                [
                    [x_heel, y_mid, z_sole],
                    [x_toe, y_mid + 0.65 * y_half, z_sole],
                    [x_toe, y_mid - 0.65 * y_half, z_sole],
                ],
                dtype=np.float64,
            )
        )

        # World Y clearance of foot sole at standing pose
        fbid = model.body(fbody).id
        wpts = pts @ data.xmat[fbid].reshape(3, 3).T + data.xpos[fbid]
        if fi == 0:
            left_min_y = float(wpts[:, 1].min())
        else:
            right_max_y = float(wpts[:, 1].max())

    inner_clear = max(0.0, min(left_min_y, -right_max_y))
    nominal_pose = NominalPose(
        pos=s5_pos,
        quat=s5_quat,
        sole_z_offset=(foot_sole_z[0], foot_sole_z[1]),
        inner_foot_clearance=inner_clear,
    )

    # Assemble 18 sparse5 6D slots (3 slots per body)
    body_names_list: list[str] = []
    local_pos_list: list[np.ndarray] = []
    local_nrm_list: list[np.ndarray] = []
    p_costs_list: list[float] = []
    n_costs_list: list[float] = []
    s5_idx_list: list[int] = []

    ortho_pos = np.eye(3, dtype=np.float64) * SLOT_RADIUS_M
    ortho_nrm = np.eye(3, dtype=np.float64)
    sole_nrm = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    for bi, bname in enumerate(prof.sparse5_bodies):
        is_foot = bi in (4, 5)
        lpos = sole_triplets[bi - 4] if is_foot else ortho_pos
        lnrm = sole_nrm if is_foot else ortho_nrm
        for k in range(3):
            body_names_list.append(bname)
            local_pos_list.append(lpos[k])
            local_nrm_list.append(lnrm[k])
            p_costs_list.append(_BODY_POINT_COSTS[bi])
            n_costs_list.append(_BODY_NORMAL_COSTS[bi])
            s5_idx_list.append(bi)

    # Add 2 soft elbow anti-nullspace position hints (eliminates 7-DoF arm swivel drift in SQP)
    all_bodies = [model.body(i).name for i in range(1, model.nbody)]
    l_elbow = next(n for n in all_bodies if "left_elbow" in n.lower())
    r_elbow = next(n for n in all_bodies if "right_elbow" in n.lower())
    torso_bid = model.body(prof.sparse5_bodies[1]).id
    torso_r0 = data.xmat[torso_bid].reshape(3, 3)
    torso_p0 = data.xpos[torso_bid]
    elbow_rel_torso = np.stack(
        [
            torso_r0.T @ (data.xpos[model.body(l_elbow).id] - torso_p0),
            torso_r0.T @ (data.xpos[model.body(r_elbow).id] - torso_p0),
        ],
        axis=0,
    )
    wrist_rel_torso = np.stack(
        [
            torso_r0.T @ (data.xpos[model.body(prof.sparse5_bodies[2]).id] - torso_p0),
            torso_r0.T @ (data.xpos[model.body(prof.sparse5_bodies[3]).id] - torso_p0),
        ],
        axis=0,
    )
    for eb in (l_elbow, r_elbow):
        body_names_list.append(eb)
        local_pos_list.append(np.zeros(3, dtype=np.float64))
        local_nrm_list.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        p_costs_list.append(_ELBOW_HINT_POINT_COST)
        n_costs_list.append(0.0)

    # If the roto MJCF has actuated head joints (e.g. A3 / H2 31-DoF models), add 2 soft head slots
    # so the head stays neutral (matching 29-DoF locked-head training models) with zero nullspace drift!
    head_bodies = [
        n
        for n in all_bodies
        if "head" in n.lower() and model.body_jntnum[model.body(n).id] > 0
    ]
    head_rel_torso: np.ndarray | None = None
    if head_bodies:
        head_tip = head_bodies[-1]
        hbid = model.body(head_tip).id
        head_rel_torso = torso_r0.T @ (data.xpos[hbid] - torso_p0)
        for ax_vec in (np.array([SLOT_RADIUS_M, 0.0, 0.0]), np.array([0.0, 0.0, SLOT_RADIUS_M])):
            body_names_list.append(head_tip)
            local_pos_list.append(ax_vec)
            local_nrm_list.append(ax_vec / SLOT_RADIUS_M)
            p_costs_list.append(_ELBOW_HINT_POINT_COST)
            n_costs_list.append(1.0)

    hinge_jids, _, hinge_qadr = roto.kin.hinges(model)
    hinge_names = tuple(model.joint(int(j)).name for j in hinge_jids)

    return RobotRotoContext(
        robot_name=canon,
        roto_arg=roto_arg,
        profile=prof,
        roto_robot=roto_robot,
        model=model,
        standing_qpos=q_stand,
        nominal_pose=nominal_pose,
        slot_body_names=np.asarray(body_names_list, dtype=str),
        slot_local_pos=np.asarray(local_pos_list, dtype=np.float64),
        slot_local_normals=np.asarray(local_nrm_list, dtype=np.float64),
        slot_point_costs=np.asarray(p_costs_list, dtype=np.float64),
        slot_normal_costs=np.asarray(n_costs_list, dtype=np.float64),
        slot_sparse5_idx=np.asarray(s5_idx_list, dtype=np.int64),
        elbow_rel_torso=elbow_rel_torso,
        wrist_rel_torso=wrist_rel_torso,
        head_rel_torso=head_rel_torso,
        toe_local=toe_local,
        heel_local=heel_local,
        hinge_names=hinge_names,
        hinge_qadr=hinge_qadr,
    )


# ---------------------------------------------------------------------------
# Problem Construction, Solving & Physical Feasibility Checks
# ---------------------------------------------------------------------------


def _quats_to_mats_wxyz(quats: np.ndarray) -> np.ndarray:
    """Convert (..., 4) wxyz unit quaternions to (..., 3, 3) rotation matrices."""
    q = quat_normalize_wxyz(quats)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)
    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 = 2.0 * (yz - wx)
    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (xx + yy)
    return np.stack(
        [
            np.stack([m00, m01, m02], axis=-1),
            np.stack([m10, m11, m12], axis=-1),
            np.stack([m20, m21, m22], axis=-1),
        ],
        axis=-2,
    )


def build_problem_from_track(
    track: RobotTaskTrack,
    ctx: RobotRotoContext,
) -> tuple[Problem, Source, dict[str, Any]]:
    """Build a 18-slot 6D ``roto.retarget.problem.Problem`` and QA ``Source`` from a ``RobotTaskTrack``."""
    pos = np.asarray(track.sparse5_pos, dtype=np.float64)  # (T, 6, 3)
    quat = np.asarray(track.sparse5_quat, dtype=np.float64)  # (T, 6, 4)
    rot = _quats_to_mats_wxyz(quat)  # (T, 6, 3, 3)

    b_idx = ctx.slot_sparse5_idx  # (18,)
    n_s5 = len(b_idx)
    targets_s5 = np.einsum("tkab,kb->tka", rot[:, b_idx], ctx.slot_local_pos[:n_s5]) + pos[:, b_idx]
    normals_s5 = np.einsum("tkab,kb->tka", rot[:, b_idx], ctx.slot_local_normals[:n_s5])
    normals_s5 = normals_s5 / np.maximum(np.linalg.norm(normals_s5, axis=-1, keepdims=True), 1e-12)

    # Ensure stance foot sole targets are strictly grounded at z = ground_margin (0.001 m)
    # so roto's contacts.contact_rows activates full-strength zero-slip Huber rows cleanly!
    ls = track.contacts.left_stance
    rs = track.contacts.right_stance
    targets_s5[ls, 12:15, 2] = np.maximum(0.001, np.minimum(targets_s5[ls, 12:15, 2], 0.004))
    targets_s5[rs, 15:18, 2] = np.maximum(0.001, np.minimum(targets_s5[rs, 15:18, 2], 0.004))

    # Compute 2 soft elbow anti-nullspace position hints in world frame
    torso_rot = rot[:, 1]  # (T, 3, 3)
    torso_pos = pos[:, 1]  # (T, 3)
    elbow_nom_w = np.einsum("tab,eb->tea", torso_rot, ctx.elbow_rel_torso) + torso_pos[:, None, :]
    wrist_nom_w = np.einsum("tab,eb->tea", torso_rot, ctx.wrist_rel_torso) + torso_pos[:, None, :]
    elbow_targets = elbow_nom_w + 0.35 * (pos[:, 2:4] - wrist_nom_w)
    elbow_normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), elbow_targets.shape).copy()

    target_parts = [targets_s5, elbow_targets]
    normal_parts = [normals_s5, elbow_normals]

    # Optional 2 soft head slots (keeps actuated head joints neutral on A3/H2)
    if ctx.head_rel_torso is not None:
        head_origin_w = np.einsum("tab,b->ta", torso_rot, ctx.head_rel_torso) + torso_pos  # (T, 3)
        head_axes = np.array([[SLOT_RADIUS_M, 0.0, 0.0], [0.0, 0.0, SLOT_RADIUS_M]], dtype=np.float64)
        head_targets = np.einsum("tab,kb->tka", torso_rot, head_axes) + head_origin_w[:, None, :]
        head_normals = np.einsum("tab,kb->tka", torso_rot, head_axes / SLOT_RADIUS_M)
        head_normals = head_normals / np.maximum(np.linalg.norm(head_normals, axis=-1, keepdims=True), 1e-12)
        target_parts.append(head_targets)
        normal_parts.append(head_normals)

    targets = np.concatenate(target_parts, axis=1)
    normal_targets = np.concatenate(normal_parts, axis=1)

    # Compute world toe & heel tracks for roto QA slip metrics
    foot_rot = rot[:, 4:6]  # (T, 2, 3, 3)
    foot_pos = pos[:, 4:6]  # (T, 2, 3)
    toe = np.einsum("tfab,fb->tfa", foot_rot, ctx.toe_local) + foot_pos
    heel = np.einsum("tfab,fb->tfa", foot_rot, ctx.heel_local) + foot_pos

    src = Source(
        fps=float(track.fps),
        targets=targets,
        normal_targets=normal_targets,
        toe=toe,
        heel=heel,
    )

    # Use grounded standing pose as bind_qpos so warm start begins on the exact standing branch!
    rest_qpos = np.vstack([ctx.roto_robot.rest_qpos, ctx.standing_qpos[None]])
    problem = Problem(
        model_path=ctx.roto_robot.model_path,
        fps=float(track.fps),
        body_names=ctx.slot_body_names,
        local_pos=ctx.slot_local_pos,
        local_normals=ctx.slot_local_normals,
        point_costs=ctx.slot_point_costs,
        normal_costs=ctx.slot_normal_costs,
        targets=targets,
        normal_targets=normal_targets,
        bind_qpos=ctx.standing_qpos,
        floor_body_names=ctx.roto_robot.slots["floor_body_names"],
        floor_local_pos=ctx.roto_robot.slots["floor_local_pos"],
        floor_hull_tol=float(ctx.roto_robot.slots["floor_hull_tol"]),
        rest_qpos=rest_qpos,
        ground=FLOOR,
    )
    qa_slots = {
        "body_names": ctx.slot_body_names,
        "local_pos": ctx.slot_local_pos,
        "foot_body_names": ctx.roto_robot.slots["foot_body_names"],
    }
    return problem, src, qa_slots


def compute_feasibility(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    fps: float,
    qa: Mapping[str, Any],
    toe: np.ndarray,
    heel: np.ndarray,
    reason: str,
) -> dict[str, Any]:
    q = np.asarray(qpos, dtype=np.float64)
    _, dofs, qadr = roto.kin.hinges(model)
    qj = q[:, qadr]
    vlim = roto.kin.velocity_limits(model)[dofs]
    t_len = len(qj)

    if t_len >= 2 and qj.shape[1] > 0:
        dq = np.abs(np.diff(qj, axis=0))
        max_vel_ratio = float(((dq * float(fps)) / np.maximum(vlim[None, :], 1e-9)).max())
        max_joint_step_deg = float(np.degrees(dq.max()))
    else:
        max_vel_ratio = 0.0
        max_joint_step_deg = 0.0

    if t_len >= 4 and qj.shape[1] > 0:
        max_joint_jerk = float((np.abs(np.diff(qj, n=3, axis=0)) * (float(fps) ** 3)).max())
    else:
        max_joint_jerk = 0.0

    toe_h, heel_h = toe[..., 2], heel[..., 2]
    stance = (toe_h - toe_h.min(axis=0) < STANCE_TOE) & (heel_h - heel_h.min(axis=0) < STANCE_HEEL)
    stance_steps = int((stance[1:] & stance[:-1]).sum()) if t_len >= 2 else 0

    self_col_mm = float(qa["selfcol_max_mm"])
    floor_pen_mm = float(qa["pen_max_mm"])
    stationary = bool(reason == "stationary")
    finite_ok = bool(np.isfinite(q).all() and math.isfinite(self_col_mm) and math.isfinite(floor_pen_mm))
    feasible = bool(
        stationary
        and finite_ok
        and self_col_mm <= MAX_SELF_COLLISION_MM
        and floor_pen_mm <= MAX_FLOOR_PENETRATION_MM
    )

    def _opt(val: Any) -> float | None:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None

    return {
        "feasible": feasible,
        "stationary": stationary,
        "self_collision_mm": self_col_mm,
        "floor_penetration_mm": floor_pen_mm,
        "max_vel_ratio": max_vel_ratio,
        "max_joint_step_deg": max_joint_step_deg,
        "max_joint_jerk": max_joint_jerk,
        "source_slip_cms": _opt(qa.get("slip_cms")),
        "ground_slip_cms": _opt(qa.get("ground_slip_cms_mean")),
        "stance_steps": stance_steps,
        "ground_contact_steps": int(qa.get("ground_contact_steps", 0)),
        "contact_steps": int(qa.get("contact_steps", 0)),
        "limit_viol_max_deg": _opt(qa.get("limit_viol_max_deg")),
    }


def solve_track(
    track: RobotTaskTrack,
    ctx: RobotRotoContext,
    *,
    scene_id: str,
    cfg: SqpConfig | None = None,
    requested_seed: int | None = None,
    solve_seed: int | None = None,
    stage: str | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Solve one ``RobotTaskTrack`` with ``roto`` whole-trajectory SQP and return arrays + QA/feasibility."""
    t0 = time.perf_counter()
    sqp_cfg = default_sqp_config() if cfg is None else cfg
    problem, src, qa_slots = build_problem_from_track(track, ctx)
    q, info = solve(problem, sqp_cfg)
    qa = clip_qa(q, info, src, ctx.model, qa_slots, FLOOR)
    feas = compute_feasibility(ctx.model, q, float(info["fps"]), qa, src.toe, src.heel, str(info["reason"]))
    elapsed = time.perf_counter() - t0

    q_f32 = np.asarray(q, dtype=np.float32)
    root_pos = np.ascontiguousarray(q_f32[:, 0:3])
    root_quat = np.ascontiguousarray(q_f32[:, 3:7])
    joint_pos = np.ascontiguousarray(q_f32[:, ctx.hinge_qadr])

    eff_stage = stage if stage is not None else str(track.metadata.get("sub_stage") or (track.stages[0] if track.stages else ""))
    eff_solve_seed = solve_seed if solve_seed is not None else track.metadata.get("seed")
    eff_req_seed = requested_seed if requested_seed is not None else eff_solve_seed

    s0_meta = _sanitize_json(
        {
            "version": GENERATOR_VERSION,
            "generator_version": GENERATOR_VERSION,
            "subset": "agent_synth",
            "split": str(split),
            "robot": ctx.robot_name,
            "roto_robot": ctx.roto_arg,
            "scene_id": scene_id,
            "family": track.family,
            "stage": eff_stage,
            "stages": list(track.stages),
            "seed": eff_solve_seed,
            "requested_seed": eff_req_seed,
            "solve_seed": eff_solve_seed,
            "frames": int(len(q_f32)),
            "fps": float(info["fps"]),
            "duration_s": round((len(q_f32) - 1) / float(info["fps"]), 3),
            "solve_seconds": round(float(info["time_s"]), 3),
            "wall_seconds": round(elapsed, 3),
            "iterations": int(info["iterations"]),
            "reason": str(info["reason"]),
            "qa": qa,
            "feasibility": feas,
            "track_metadata": track.metadata,
        }
    )

    return {
        "qpos": q_f32,
        "fps": float(info["fps"]),
        "joint_names": np.asarray(ctx.hinge_names),
        "joint_pos": joint_pos,
        "root_pos": root_pos,
        "root_quat": root_quat,
        "s0_meta": s0_meta,
        "qa": _sanitize_json(qa),
        "feasibility": _sanitize_json(feas),
        "info": _sanitize_json(info),
    }


def save_solved_clip(out_path: Path, stem: str, solved: Mapping[str, Any]) -> None:
    """Save standard ``roto_npz`` (also directly readable as ``s0_npz`` / ``auto``)."""
    _atomic_write_npz(
        out_path,
        fps=np.float64(solved["fps"]),
        qpos=np.asarray(solved["qpos"], dtype=np.float32),
        joint_names=np.asarray(solved["joint_names"]),
        joint_pos=np.asarray(solved["joint_pos"], dtype=np.float32),
        root_pos=np.asarray(solved["root_pos"], dtype=np.float32),
        root_quat=np.asarray(solved["root_quat"], dtype=np.float32),
        stem=np.asarray(stem),
        s0_meta=np.asarray(json.dumps(solved["s0_meta"], allow_nan=False)),
    )


def solve_and_save_clip(
    robot: str,
    family: str,
    seed: int,
    out_path: Path,
    *,
    fps: float = 30.0,
    stage: str | None = None,
    split: str = "train",
    ctx: RobotRotoContext | None = None,
    cfg: SqpConfig | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Generate a DSL scene, solve with ``roto`` SQP, verify convergence & feasibility, and save ``.npz``."""
    rctx = build_robot_context(robot) if ctx is None else ctx
    req_seed = int(seed)
    last_solved: dict[str, Any] | None = None
    for attempt in range(max_retries + 1):
        cur_seed = req_seed + attempt * 10007
        scene: SceneSpec = generate_scene(
            rctx.robot_name,
            family,
            seed=cur_seed,
            fps=fps,
            stage=stage,
            profile=rctx.profile,
            nominal_pose=rctx.nominal_pose,
        )
        track = scene.robots[0]
        eff_stage = stage if stage is not None else str(track.metadata.get("sub_stage") or "")
        solved = solve_track(
            track,
            rctx,
            scene_id=scene.scene_id,
            cfg=cfg,
            requested_seed=req_seed,
            solve_seed=cur_seed,
            stage=eff_stage,
            split=split,
        )
        last_solved = solved
        if solved["feasibility"]["feasible"] and solved["feasibility"]["stationary"]:
            save_solved_clip(out_path, out_path.stem, solved)
            return {
                "status": "ok",
                "split": str(split),
                "path": str(out_path),
                "stem": out_path.stem,
                "family": family,
                "stage": eff_stage,
                "stages": track.stages,
                "scene_id": scene.scene_id,
                "seed": cur_seed,
                "requested_seed": req_seed,
                "solve_seed": cur_seed,
                "attempt": attempt,
                "frames": int(len(solved["qpos"])),
                "fps": float(solved["fps"]),
                "solve_seconds": solved["s0_meta"]["solve_seconds"],
                "wall_seconds": solved["s0_meta"]["wall_seconds"],
                "iterations": solved["s0_meta"]["iterations"],
                "reason": solved["s0_meta"]["reason"],
                "feasibility": solved["feasibility"],
            }

    assert last_solved is not None
    return {
        "status": "rejected",
        "split": str(split),
        "path": str(out_path),
        "stem": out_path.stem,
        "family": family,
        "stage": stage,
        "seed": req_seed,
        "requested_seed": req_seed,
        "reason": last_solved["s0_meta"]["reason"],
        "feasibility": last_solved["feasibility"],
    }


# ---------------------------------------------------------------------------
# Resumable Multi-Worker Batch Generation + Manifest Emission
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, RobotRotoContext] = {}


def _worker_init(robot_name: str) -> None:
    for k in BLAS_THREAD_ENV_VARS:
        os.environ[k] = "1"
    _WORKER_CTX["ctx"] = build_robot_context(robot_name)


def _try_resume_clip(
    out_path: Path,
    *,
    expected_robot: str,
    expected_family: str,
    expected_stage: str,
    expected_requested_seed: int,
    expected_fps: float,
    expected_split: str,
    expected_nq: int,
) -> dict[str, Any] | None:
    if not out_path.is_file():
        return None
    try:
        with np.load(out_path, allow_pickle=False) as z:
            if not {"qpos", "fps", "joint_names", "s0_meta"}.issubset(set(z.files)):
                return None
            qpos = z["qpos"]
            if qpos.ndim != 2 or len(qpos) == 0 or qpos.shape[1] != expected_nq or not np.isfinite(qpos).all():
                return None
            fps_arr = float(np.asarray(z["fps"]).reshape(-1)[0])
            if not math.isfinite(fps_arr) or abs(fps_arr - float(expected_fps)) > 1e-3:
                return None
            meta = json.loads(str(np.asarray(z["s0_meta"]).item()))
        if not isinstance(meta, dict):
            return None
        if int(meta.get("generator_version", -1)) != GENERATOR_VERSION:
            return None
        if meta.get("robot") != expected_robot:
            return None
        if meta.get("family") != expected_family:
            return None
        if meta.get("stage") != expected_stage:
            return None
        if meta.get("requested_seed") != int(expected_requested_seed):
            return None
        if meta.get("split") != expected_split:
            return None
        if abs(float(meta.get("fps", -1.0)) - float(expected_fps)) > 1e-3:
            return None
        feas = meta.get("feasibility", {})
        if not isinstance(feas, dict) or not (feas.get("feasible") is True and feas.get("stationary") is True):
            return None
        return {
            "status": "ok",
            "resumed": True,
            "split": expected_split,
            "path": str(out_path),
            "stem": out_path.stem,
            "family": expected_family,
            "stage": expected_stage,
            "stages": meta.get("stages", []),
            "scene_id": meta.get("scene_id", out_path.stem),
            "seed": meta.get("solve_seed", meta.get("seed")),
            "requested_seed": int(expected_requested_seed),
            "solve_seed": meta.get("solve_seed", meta.get("seed")),
            "frames": int(len(qpos)),
            "fps": float(meta["fps"]),
            "solve_seconds": meta.get("solve_seconds", 0.0),
            "wall_seconds": 0.0,
            "iterations": meta.get("iterations", 0),
            "reason": meta.get("reason", "stationary"),
            "feasibility": feas,
        }
    except Exception:
        return None


def _worker_run_one(job: tuple[str, str, str, int, str, str, float, bool]) -> dict[str, Any]:
    robot_name, family, stage, req_seed, split, out_path_str, fps, overwrite = job
    ctx = _WORKER_CTX["ctx"]
    out_path = Path(out_path_str)
    if not overwrite:
        resumed = _try_resume_clip(
            out_path,
            expected_robot=ctx.robot_name,
            expected_family=family,
            expected_stage=stage,
            expected_requested_seed=req_seed,
            expected_fps=fps,
            expected_split=split,
            expected_nq=int(ctx.model.nq),
        )
        if resumed is not None:
            return resumed
    return solve_and_save_clip(
        robot_name,
        family,
        req_seed,
        out_path,
        fps=fps,
        stage=stage,
        split=split,
        ctx=ctx,
    )


def generate_dataset(
    robot: str,
    output_dir: Path,
    *,
    families: Sequence[str] = FAMILIES,
    stage_requests: Sequence[tuple[str, str, str]] | None = None,
    num_clips_per_type: int = 4,
    seed: int = 42,
    fps: float = 30.0,
    workers: int = 1,
    overwrite: bool = False,
    heldout_fraction: float = 0.15,
) -> dict[str, Any]:
    """Generate a full synthetic dataset for ``robot`` under disjoint ``train/`` & ``heldout/`` dirs.

    ``stage_requests`` optionally supplies explicit ``(family, stage, tag)`` items (used when exact
    stage generation is requested, e.g., legacy ``--clip-types`` mapping).
    """
    canon = canonical_robot_name(robot)
    out_dir = output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build deduplicated deterministic job plan with extension-invariant split assignment
    jobs: list[tuple[str, str, str, int, str, str, float, bool]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    seen_paths: set[str] = set()

    if stage_requests is not None:
        for fam, stage, tag in stage_requests:
            if fam not in FAMILIES:
                raise ValueError(f"Unknown family {fam!r}; expected one of {FAMILIES}")
            if stage not in FAMILY_STAGES[fam]:
                raise ValueError(f"Unknown stage {stage!r} for family {fam!r}")
            for idx in range(int(num_clips_per_type)):
                key = (fam, tag, idx)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                split = assign_split(idx, heldout_fraction)
                req_seed = deterministic_job_seed(int(seed), f"{fam}:{tag}", idx)
                clip_name = f"synth_{canon}_{tag}_{idx:04d}.npz"
                clip_path = out_dir / split / fam / clip_name
                if str(clip_path) in seen_paths:
                    raise RuntimeError(f"Duplicate output clip path detected: {clip_path}")
                seen_paths.add(str(clip_path))
                jobs.append((canon, fam, stage, req_seed, split, str(clip_path), float(fps), bool(overwrite)))
    else:
        dedup_families: list[str] = []
        for fam in families:
            if fam not in FAMILIES:
                raise ValueError(f"Unknown family {fam!r}; expected subset of {FAMILIES}")
            if fam not in dedup_families:
                dedup_families.append(fam)
        for fam in dedup_families:
            sub_stages = FAMILY_STAGES[fam]
            for idx in range(int(num_clips_per_type)):
                sub = sub_stages[idx % len(sub_stages)]
                key = (fam, fam, idx)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                split = assign_split(idx, heldout_fraction)
                req_seed = deterministic_job_seed(int(seed), fam, idx)
                clip_name = f"synth_{canon}_{fam}_{idx:04d}.npz"
                clip_path = out_dir / split / fam / clip_name
                if str(clip_path) in seen_paths:
                    raise RuntimeError(f"Duplicate output clip path detected: {clip_path}")
                seen_paths.add(str(clip_path))
                jobs.append((canon, fam, sub, req_seed, split, str(clip_path), float(fps), bool(overwrite)))

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    eff_workers = max(1, min(int(workers), len(jobs)))

    if eff_workers == 1:
        _worker_init(canon)
        for j in jobs:
            results.append(_worker_run_one(j))
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=mp_ctx,
            initializer=_worker_init,
            initargs=(canon,),
        ) as pool:
            for rec in pool.map(_worker_run_one, jobs):
                results.append(rec)

    wall_total = time.perf_counter() - t0
    ok_recs = [r for r in results if r["status"] == "ok"]
    rej_recs = [r for r in results if r["status"] != "ok"]

    train_clips: list[dict[str, Any]] = []
    heldout_clips: list[dict[str, Any]] = []
    for r in sorted(ok_recs, key=lambda rec: rec["path"]):
        rel = str(Path(r["path"]).relative_to(out_dir))
        entry = {
            "path": rel,
            "format": "roto_npz",
            "subset": "agent_synth",
            "family": r["family"],
            "stage": r.get("stage"),
            "stages": r["stages"],
            "scene_id": r["scene_id"],
            "name": r["stem"],
            "frames": r["frames"],
            "fps": r["fps"],
        }
        if r["split"] == "heldout":
            heldout_clips.append(entry)
        else:
            train_clips.append(entry)

    train_manifest = {
        "version": GENERATOR_VERSION,
        "split": "train",
        "robot": canon,
        "format": "roto_npz",
        "data_root": str(out_dir),
        "clips": train_clips,
    }
    heldout_manifest = {
        "version": GENERATOR_VERSION,
        "split": "eval",
        "robot": canon,
        "format": "roto_npz",
        "data_root": str(out_dir),
        "clips": heldout_clips,
    }
    _atomic_write_json(out_dir / "train_synth_manifest.json", train_manifest)
    _atomic_write_json(out_dir / "heldout_synth_manifest.json", heldout_manifest)

    summary = {
        "generator_version": GENERATOR_VERSION,
        "robot": canon,
        "output_dir": str(out_dir),
        "fps": float(fps),
        "requested": len(jobs),
        "ok": len(ok_recs),
        "rejected": len(rej_recs),
        "train_clips": len(train_clips),
        "heldout_clips": len(heldout_clips),
        "wall_seconds": round(wall_total, 2),
        "records": results,
    }
    _atomic_write_json(out_dir / "synth_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_stage_spec(raw: str) -> tuple[str, str, str]:
    """Parse ``family:stage`` or ``family:stage:tag`` into ``(family, stage, tag)``."""
    parts = [p.strip() for p in raw.split(":") if p.strip()]
    if len(parts) == 2:
        fam, stg = parts
        return fam, stg, stg
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise argparse.ArgumentTypeError(f"Invalid --stage-specs item {raw!r}; expected 'family:stage[:tag]'")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="roto_solver",
        description="agent_synth 2.0: Object-Centric DSL -> roto Whole-Trajectory 6D-Slot SQP.",
    )
    p.add_argument("--robot", type=str, required=True, help="Target robot (unitree_g1, agibot_a3, unitree_h2).")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for roto_npz clips & manifests.")
    p.add_argument("--num-clips-per-type", type=int, default=4, help="Clips per family/stage (default: 4).")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed (default: 42).")
    p.add_argument("--fps", type=float, default=30.0, help="Target solve FPS (default: 30.0).")
    p.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes (default: 1).")
    p.add_argument("--overwrite", action="store_true", help="Re-solve and overwrite existing clips.")
    p.add_argument(
        "--heldout-fraction",
        type=float,
        default=0.15,
        help="Fraction of clips per family assigned to heldout_synth_manifest.json (default: 0.15).",
    )
    p.add_argument(
        "--families",
        "--clip-types",
        dest="families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        help="Subset of loco-manipulation families to generate.",
    )
    p.add_argument(
        "--stage-specs",
        nargs="+",
        type=_parse_stage_spec,
        default=None,
        help="Explicit family:stage[:tag] specifications (overrides --families when provided).",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = generate_dataset(
        robot=args.robot,
        output_dir=args.output_dir,
        families=args.families,
        stage_requests=args.stage_specs,
        num_clips_per_type=args.num_clips_per_type,
        seed=args.seed,
        fps=args.fps,
        workers=args.workers,
        overwrite=args.overwrite,
        heldout_fraction=args.heldout_fraction,
    )
    print(
        f"[agent_synth 2.0] robot={summary['robot']} ok={summary['ok']}/{summary['requested']} "
        f"rejected={summary['rejected']} train={summary['train_clips']} heldout={summary['heldout_clips']} "
        f"wall={summary['wall_seconds']:.2f}s -> {summary['output_dir']}"
    )
    if summary["ok"] == 0 and summary["requested"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
