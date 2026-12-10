"""ECHO Unitree G1 -> ``roto`` whole-trajectory SQP retargeting pipeline.

Designed to run cleanly inside ``third_party/roto``'s Python 3.14 environment using only
stdlib + numpy + scipy + mujoco + roto (no ``s0_train`` / ``torch`` imports).

Features:
- Unconditionally pins BLAS/OpenMP thread counts to 1 before importing numeric libraries and in
  all spawned worker subprocess environments.
- Accepts ``--catalog`` + ``--data-root``, ``--split-json`` + ``--data-root``, or ``--input-file``.
- Validates ``g1_targets.npz`` ``slot_ids`` and ``part_ids`` against the loaded target ``roto.Robot``
  before solving any clip.
- Verifies IsaacLab BFS -> MuJoCo DFS body/joint ordering on ``g1_retarget.xml`` via MuJoCo FK
  for BOTH body positions (``< 1.0 mm``) and sign-invariant quaternions (``< 0.5 deg``), tracking
  explicit ``fk_status`` in ``{"verified", "reconstructed", "unverified"}``; interprets bare
  ``qpos`` files in MuJoCo model order unless explicit ``joint_names`` are provided.
- Estimates ONE capture-level floor ``z0`` from the full clip's physical G1 sole geometry BEFORE
  slicing into chunks; merges short tails so chunks cover ``[0, T)`` with zero dropped frames.
- Derives collision-free deterministic chunk output IDs from normalized source path +
  ``[start_frame, end_frame)`` via SHA-256, asserts 100% unique destination paths before sharding,
  and publishes ``.npz`` files (with embedded ``s0_meta`` and pre-computed feasibility metrics)
  via NFS-safe unique temp files + atomic ``os.replace``.
- Idempotent resume validates ``s0_meta`` against source path, frame slice, robot, binding hash,
  and feasibility metrics; recovers missing summary entries or re-solves corrupt/mismatched files.
- Bounded in-flight worker subprocess supervision with per-clip timeout (``--clip-timeout``) and
  per-worker crash (segfault/OOM) isolation so one bad clip never aborts the shard.
"""

from __future__ import annotations

import os

# Unconditionally pin BLAS/OpenMP/Accelerate/BLIS threads to 1 BEFORE importing numpy/scipy/mujoco/roto.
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
import csv
import fcntl
import hashlib
import json
import math
import re
import select
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
import roto
from roto.datasets import timing
from roto.retarget.clip import Clip, build_problem, clip_robot, versions
from roto.retarget.problem import Robot, Source, load_robot
from roto.retarget.qa import STANCE_HEEL, STANCE_TOE, clip_qa
from roto.retarget.solver import solve
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]

# Built-in robot aliases for roto assets and precomputed G1 surface bindings
_ROBOT_ALIASES: dict[str, tuple[str, Path]] = {
    "agibot_a3": ("a3_ultra_t3d0", REPO_ROOT / "s0_assets" / "agibot_a3" / "roto" / "g1_targets.npz"),
    "a3": ("a3_ultra_t3d0", REPO_ROOT / "s0_assets" / "agibot_a3" / "roto" / "g1_targets.npz"),
    "a3_ultra_t3d0": ("a3_ultra_t3d0", REPO_ROOT / "s0_assets" / "agibot_a3" / "roto" / "g1_targets.npz"),
    "unitree_h2": (
        str(REPO_ROOT / "s0_assets" / "unitree_h2" / "roto"),
        REPO_ROOT / "s0_assets" / "unitree_h2" / "roto" / "g1_targets.npz",
    ),
    "h2": (
        str(REPO_ROOT / "s0_assets" / "unitree_h2" / "roto"),
        REPO_ROOT / "s0_assets" / "unitree_h2" / "roto" / "g1_targets.npz",
    ),
    "unitree_g1": (
        "unitree_g1",
        REPO_ROOT / "s0_assets" / "unitree_g1" / "roto" / "g1_targets.npz",
    ),
    "g1": (
        "unitree_g1",
        REPO_ROOT / "s0_assets" / "unitree_g1" / "roto" / "g1_targets.npz",
    ),
}

_MOTION_DECODE_PREFIXES: tuple[str, ...] = (
    "Qingtong_decoder_1000",
    "segmented_clean_20261022",
    "elbow_clean_20261022",
    "torso_thigh_clean_20261025",
    "manual_clean_20261022",
)

# soma.py-style floor estimation constants (adapted for G1 where z=0 is nominal floor)
STANCE_BAND = 0.01
FLOOR_CLAMP = 0.15
LIFT_GAP = 0.03
OTHER_GAP = 0.03
LIFTED_LEVEL = 0.01
G1_PRIOR_Z0 = 0.0
MIN_STANCE = 10

FK_VERIFY_TOL_MM = 1.0
FK_VERIFY_TOL_DEG = 0.5
VALID_FK_STATUSES: frozenset[str] = frozenset({"verified", "reconstructed", "unverified"})
DEFAULT_CLIP_TIMEOUT_S = 120.0
DEFAULT_MIN_CHUNK_FRAMES = 250

_BINDING_HASH_KEYS: tuple[str, ...] = (
    "slot_ids",
    "part_ids",
    "target_slot_ids",
    "target_part_ids",
    "g1_body_names",
    "g1_local_pos",
    "g1_local_normals",
    "scale",
    "g1_foot_bodies",
    "g1_toe_local_pos",
    "g1_heel_local_pos",
)

_REQUIRED_FEASIBILITY_KEYS: tuple[str, ...] = (
    "self_collision_mm",
    "floor_penetration_mm",
    "max_vel_ratio",
    "source_slip_cms",
    "ground_slip_cms",
    "stance_steps",
    "ground_contact_steps",
    "contact_steps",
    "max_joint_step_deg",
    "max_joint_jerk",
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON."""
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


def _pinned_child_env() -> dict[str, str]:
    """Return child process environment with all BLAS/OpenMP thread vars unconditionally pinned to 1."""
    env = dict(os.environ)
    for k in BLAS_THREAD_ENV_VARS:
        env[k] = "1"
    return env


def normalize_source_motion(motion_path: str) -> str:
    """Normalize a source-relative motion path for deterministic hashing and metadata comparison."""
    s = motion_path.replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    s = re.sub(r"/+", "/", s)
    return s


def classify_subset(motion_path: str) -> str:
    """Classify an ECHO motion path into its canonical subset."""
    norm = normalize_source_motion(motion_path)
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return "other"
    if parts[0] == "augmentation" or "augmentation" in parts[:-1]:
        return "augmentation"
    if norm.startswith("motion_data_full/AMASS_LAFAN_Qingtong/") or "AMASS_LAFAN_Qingtong" in parts[:-1]:
        return "lafan1"
    if parts[0] == "100style" or "100style" in parts[:-1]:
        return "100style"
    if norm.startswith("motion_data_full/sonic_filtered/") or "sonic_filtered" in parts[:-1]:
        return "bones_seed"
    if any(p in _MOTION_DECODE_PREFIXES for p in parts[:-1]):
        return "motion_decode"
    return "other"


def chunk_output_identity(
    source_motion: str,
    subset: str,
    start_frame: int,
    end_frame: int,
) -> tuple[str, str, str]:
    """Derive deterministic, collision-free ``(clip_id, bucket_2hex, rel_path)`` for one chunk.

    Computed unconditionally from the normalized ``source_motion`` path and ``[start_frame, end_frame)``
    via SHA-256 (16 hex chars), completely independent of what other clips exist in the invocation.
    """
    norm_motion = normalize_source_motion(source_motion)
    key_str = f"{norm_motion}\0{int(start_frame)}:{int(end_frame)}"
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
    sha16 = digest[:16]
    bucket = digest[:2]
    p = Path(norm_motion)
    raw_prefix = p.parent.name if (p.stem.lower() == "motion" and p.parent.name) else p.stem
    if raw_prefix.lower().endswith(".motion"):
        raw_prefix = raw_prefix[:-7]
    safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_prefix).strip("_")[:48] or "clip"
    clip_id = f"{safe_prefix}_{sha16}"
    rel_path = f"{subset}/{bucket}/{clip_id}.npz"
    return clip_id, bucket, rel_path


def _compute_binding_sha256(g1_targets: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over binding payload arrays (matches ``bind_g1_to_robot.py``)."""
    h = hashlib.sha256()
    for key in _BINDING_HASH_KEYS:
        if key == "target_slot_ids" and key not in g1_targets:
            arr = np.asarray(g1_targets["slot_ids"])
        elif key == "target_part_ids" and key not in g1_targets:
            arr = np.asarray(g1_targets["part_ids"])
        else:
            arr = np.asarray(g1_targets[key])
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\0")
        if arr.dtype.kind in ("U", "S", "O"):
            joined = "\0".join(str(x) for x in arr.reshape(-1).tolist())
            h.update(b"str\0")
            h.update(joined.encode("utf-8"))
        else:
            canon = np.ascontiguousarray(arr, dtype=np.float64 if arr.dtype.kind == "f" else np.int64)
            h.update(str(canon.dtype).encode("utf-8"))
            h.update(b"\0")
            h.update(canon.tobytes())
        h.update(b"\n")
    return h.hexdigest()


def validate_g1_targets(g1_targets: Mapping[str, np.ndarray], tgt_robot: Robot) -> str:
    """Validate ``g1_targets.npz`` matches ``tgt_robot``'s ``slot_ids`` and ``part_ids``; return ``binding_sha256``."""
    required = {
        "slot_ids",
        "part_ids",
        "g1_body_names",
        "g1_local_pos",
        "g1_local_normals",
        "scale",
        "g1_foot_bodies",
        "g1_toe_local_pos",
        "g1_heel_local_pos",
    }
    missing = required - set(g1_targets.keys())
    if missing:
        raise ValueError(f"g1_targets.npz is missing required keys: {sorted(missing)}")

    tgt_slot_ids = np.asarray(tgt_robot.slots["slot_ids"], dtype=np.int32)
    tgt_part_ids = np.asarray(tgt_robot.slots["part_ids"], dtype=np.int32)
    gt_slot_ids = np.asarray(g1_targets["slot_ids"], dtype=np.int32)
    gt_part_ids = np.asarray(g1_targets["part_ids"], dtype=np.int32)

    if not np.array_equal(gt_slot_ids, tgt_slot_ids):
        raise ValueError(
            f"g1_targets.npz slot_ids do not match target robot {tgt_robot.asset_dir.name!r} "
            f"(binding shape={gt_slot_ids.shape}, robot shape={tgt_slot_ids.shape})"
        )
    if not np.array_equal(gt_part_ids, tgt_part_ids):
        raise ValueError(
            f"g1_targets.npz part_ids do not match target robot {tgt_robot.asset_dir.name!r}"
        )
    if "target_slot_ids" in g1_targets:
        if not np.array_equal(np.asarray(g1_targets["target_slot_ids"], dtype=np.int32), tgt_slot_ids):
            raise ValueError(
                f"g1_targets.npz target_slot_ids do not match target robot {tgt_robot.asset_dir.name!r}"
            )
    if "target_part_ids" in g1_targets:
        if not np.array_equal(np.asarray(g1_targets["target_part_ids"], dtype=np.int32), tgt_part_ids):
            raise ValueError(
                f"g1_targets.npz target_part_ids do not match target robot {tgt_robot.asset_dir.name!r}"
            )

    n_slots = len(tgt_slot_ids)
    pos = np.asarray(g1_targets["g1_local_pos"], dtype=np.float64)
    nrm = np.asarray(g1_targets["g1_local_normals"], dtype=np.float64)
    if pos.shape != (n_slots, 3) or nrm.shape != (n_slots, 3):
        raise ValueError(
            f"g1_targets.npz local arrays have invalid shapes: pos={pos.shape}, nrm={nrm.shape}, expected ({n_slots}, 3)"
        )
    if not (np.isfinite(pos).all() and np.isfinite(nrm).all()):
        raise ValueError("g1_targets.npz contains non-finite g1_local_pos or g1_local_normals")
    scale = float(g1_targets["scale"])
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"g1_targets.npz has invalid scale={scale}")

    computed_sha = _compute_binding_sha256(g1_targets)
    if "binding_sha256" in g1_targets:
        stored_sha = str(np.asarray(g1_targets["binding_sha256"]).reshape(-1)[0]).strip()
        if stored_sha != computed_sha:
            raise ValueError(
                f"g1_targets.npz binding_sha256 mismatch: stored={stored_sha!r}, computed={computed_sha!r}"
            )
        return stored_sha
    return computed_sha


def canonical_robot_id(roto_robot: str, tgt_robot: Robot) -> str:
    """Stable identifier for the target robot recorded in ``s0_meta`` for resume validation."""
    if roto_robot in roto.retarget.problem.ROBOTS:
        return roto_robot
    return str(tgt_robot.asset_dir.resolve())


def get_g1_bfs_order(model: mujoco.MjModel) -> tuple[list[int], list[str], list[int], list[str]]:
    """Return IsaacLab BFS 30-body IDs/names and 29-joint qpos addresses/names from G1 MJCF."""
    children: dict[int, list[int]] = {i: [] for i in range(model.nbody)}
    for b in range(1, model.nbody):
        children[int(model.body_parentid[b])].append(b)

    bfs_body_ids: list[int] = []
    q: deque[int] = deque([1])  # pelvis (first non-world body)
    while q:
        b = q.popleft()
        bfs_body_ids.append(b)
        q.extend(children[b])

    bfs_body_names = [model.body(b).name for b in bfs_body_ids]
    bfs_joint_qadr: list[int] = []
    bfs_joint_names: list[str] = []
    for b in bfs_body_ids[1:]:
        j = int(model.body_jntadr[b])
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Expected single hinge joint on G1 BFS body {model.body(b).name!r}")
        bfs_joint_qadr.append(int(model.jnt_qposadr[j]))
        bfs_joint_names.append(model.joint(j).name)
    return bfs_body_ids, bfs_body_names, bfs_joint_qadr, bfs_joint_names


def _resolve_joint_qadrs(
    model: mujoco.MjModel,
    bfs_joint_qadr: Sequence[int],
    joint_names: Sequence[str] | None,
    *,
    joint_order: str = "bfs",
) -> list[int]:
    if joint_names is not None:
        return [int(model.jnt_qposadr[model.joint(str(name)).id]) for name in joint_names]
    if joint_order == "bfs":
        return list(bfs_joint_qadr)
    if joint_order == "model":
        _, _, model_qadr = roto.kin.hinges(model)
        return [int(x) for x in model_qadr.tolist()]
    raise ValueError(f"Unsupported joint_order={joint_order!r}; expected 'bfs' or 'model'")


def _resolve_body_ids(
    model: mujoco.MjModel,
    bfs_body_ids: Sequence[int],
    bfs_body_names: Sequence[str],
    body_names: Sequence[str] | None,
) -> tuple[list[int], list[str]]:
    if body_names is None:
        return list(bfs_body_ids), list(bfs_body_names)
    names = [str(n) for n in body_names]
    ids = [int(model.body(n).id) for n in names]
    return ids, names


def compute_g1_fk_body_poses(
    g1_model: mujoco.MjModel,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    joint_names: Sequence[str] | None = None,
    joint_order: str = "bfs",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute (T, 30, 3) body_pos_w and (T, 30, 4) body_quat_w (wxyz) in IsaacLab BFS order via MuJoCo FK."""
    bfs_body_ids, bfs_body_names, bfs_joint_qadr, _ = get_g1_bfs_order(g1_model)
    qadrs = _resolve_joint_qadrs(g1_model, bfs_joint_qadr, joint_names, joint_order=joint_order)
    rp = np.asarray(root_pos, dtype=np.float64)
    rq = np.asarray(root_quat_wxyz, dtype=np.float64)
    jp = np.asarray(joint_pos, dtype=np.float64)

    if not (np.isfinite(rp).all() and np.isfinite(rq).all() and np.isfinite(jp).all()):
        raise ValueError("Non-finite values in root_pos / root_quat / joint_pos")
    if jp.ndim != 2 or jp.shape[1] != len(qadrs):
        raise ValueError(f"joint_pos shape {jp.shape} != expected (T, {len(qadrs)})")
    if rp.shape != (len(jp), 3) or rq.shape != (len(jp), 4):
        raise ValueError(f"root pose shape mismatch: root_pos={rp.shape}, root_quat={rq.shape}, T={len(jp)}")
    rq_norms = np.linalg.norm(rq, axis=-1, keepdims=True)
    if float(rq_norms.min()) < 1e-8:
        raise ValueError("Near-zero root quaternion norm encountered")
    rq = rq / rq_norms

    t_len = len(jp)
    n_bodies = len(bfs_body_ids)
    body_pos = np.empty((t_len, n_bodies, 3), dtype=np.float64)
    body_quat = np.empty((t_len, n_bodies, 4), dtype=np.float64)

    data = mujoco.MjData(g1_model)
    for t in range(t_len):
        data.qpos[:] = g1_model.qpos0
        data.qpos[0:3] = rp[t]
        data.qpos[3:7] = rq[t]
        for k, qadr in enumerate(qadrs):
            data.qpos[qadr] = jp[t, k]
        mujoco.mj_kinematics(g1_model, data)
        body_pos[t] = data.xpos[bfs_body_ids]
        body_quat[t] = data.xquat[bfs_body_ids]
    return body_pos, body_quat, bfs_body_names


def verify_g1_fk(
    g1_model: mujoco.MjModel,
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    joint_pos: np.ndarray,
    *,
    body_names: Sequence[str] | None = None,
    joint_names: Sequence[str] | None = None,
    n_samples: int = 16,
    tol_mm: float = FK_VERIFY_TOL_MM,
    tol_deg: float = FK_VERIFY_TOL_DEG,
) -> tuple[float, float]:
    """Verify stored ECHO ``body_pos_w`` (< ``tol_mm``) and ``body_quat_w`` (< ``tol_deg``, sign-invariant)
    against MuJoCo FK on ``g1_retarget.xml`` across all 30 bodies.

    Returns ``(max_pos_err_mm, max_quat_err_deg)``.
    """
    bp = np.asarray(body_pos_w, dtype=np.float64)
    bq = np.asarray(body_quat_w, dtype=np.float64)
    jp = np.asarray(joint_pos, dtype=np.float64)

    if not (np.isfinite(bp).all() and np.isfinite(bq).all() and np.isfinite(jp).all()):
        raise ValueError("Non-finite values detected in ECHO G1 FK verification inputs")

    bfs_body_ids, bfs_body_names, bfs_joint_qadr, _ = get_g1_bfs_order(g1_model)
    body_ids, names = _resolve_body_ids(g1_model, bfs_body_ids, bfs_body_names, body_names)
    qadrs = _resolve_joint_qadrs(g1_model, bfs_joint_qadr, joint_names, joint_order="bfs")

    if bp.ndim != 3 or bp.shape[1:] != (len(body_ids), 3):
        raise ValueError(f"body_pos_w shape {bp.shape}, expected (T, {len(body_ids)}, 3)")
    if bq.ndim != 3 or bq.shape != (bp.shape[0], len(body_ids), 4):
        raise ValueError(f"body_quat_w shape {bq.shape}, expected ({bp.shape[0]}, {len(body_ids)}, 4)")
    if jp.ndim != 2 or jp.shape != (bp.shape[0], len(qadrs)):
        raise ValueError(f"joint_pos shape {jp.shape}, expected ({bp.shape[0]}, {len(qadrs)})")
    if len(jp) == 0:
        raise ValueError("Empty trajectory passed to verify_g1_fk")

    pelvis_idx = names.index("pelvis")
    t_len = len(jp)
    idxs = np.unique(np.linspace(0, t_len - 1, min(t_len, max(1, n_samples)), dtype=int))
    data = mujoco.MjData(g1_model)

    max_pos_err_mm = 0.0
    max_quat_err_deg = 0.0
    for t in idxs:
        st_q = bq[t]
        st_norms = np.linalg.norm(st_q, axis=-1, keepdims=True)
        if float(st_norms.min()) < 1e-8:
            raise ValueError(f"Near-zero body quaternion norm at frame {int(t)}")
        st_q_unit = st_q / st_norms

        data.qpos[:] = g1_model.qpos0
        data.qpos[0:3] = bp[t, pelvis_idx]
        data.qpos[3:7] = st_q_unit[pelvis_idx]
        for k, qadr in enumerate(qadrs):
            data.qpos[qadr] = float(jp[t, k])
        mujoco.mj_kinematics(g1_model, data)

        fk_pos = data.xpos[body_ids]
        pos_err_mm = float(np.linalg.norm(fk_pos - bp[t], axis=-1).max() * 1000.0)
        if pos_err_mm > max_pos_err_mm:
            max_pos_err_mm = pos_err_mm

        fk_q = data.xquat[body_ids]
        fk_q_unit = fk_q / np.maximum(np.linalg.norm(fk_q, axis=-1, keepdims=True), 1e-12)
        # Sign-invariant quaternion angular distance: 2 * arccos(|dot(q1, q2)|)
        abs_dots = np.clip(np.abs(np.sum(fk_q_unit * st_q_unit, axis=-1)), 0.0, 1.0)
        quat_err_deg = float(np.degrees(2.0 * np.arccos(abs_dots)).max())
        if quat_err_deg > max_quat_err_deg:
            max_quat_err_deg = quat_err_deg

    if max_pos_err_mm >= tol_mm or max_quat_err_deg >= tol_deg:
        raise AssertionError(
            f"ECHO G1 BFS->DFS MuJoCo FK mismatch: "
            f"max_pos_err={max_pos_err_mm:.4f} mm (tol {tol_mm:.4f} mm), "
            f"max_quat_err={max_quat_err_deg:.4f} deg (tol {tol_deg:.4f} deg)"
        )
    return max_pos_err_mm, max_quat_err_deg


@dataclass(frozen=True)
class LoadedG1Clip:
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_names: list[str]
    fps: float
    fk_status: str  # "verified" | "reconstructed" | "unverified"
    fk_pos_err_mm: float | None
    fk_quat_err_deg: float | None


def load_echo_g1_npz(
    path: Path,
    g1_model: mujoco.MjModel,
    *,
    verify_fk: bool = False,
) -> LoadedG1Clip:
    """Load an ECHO G1 ``.npz`` clip into a ``LoadedG1Clip`` with explicit ``fk_status``."""
    with np.load(path, allow_pickle=True) as z:
        files = set(z.files)
        fps = float(np.asarray(z["fps"]).reshape(-1)[0]) if "fps" in files else 50.0
        if not (math.isfinite(fps) and fps > 0.0):
            raise ValueError(f"{path}: invalid fps={fps}")
        joint_names = [str(x) for x in np.asarray(z["joint_names"]).tolist()] if "joint_names" in files else None
        body_names = [str(x) for x in np.asarray(z["body_names"]).tolist()] if "body_names" in files else None

        has_bodies = "body_pos_w" in files and "body_quat_w" in files
        if has_bodies:
            body_pos_w = np.asarray(z["body_pos_w"], dtype=np.float64)
            body_quat_w = np.asarray(z["body_quat_w"], dtype=np.float64)
            if not (np.isfinite(body_pos_w).all() and np.isfinite(body_quat_w).all()):
                raise ValueError(f"{path}: non-finite values in body_pos_w or body_quat_w")
            if len(body_pos_w) == 0:
                raise ValueError(f"{path}: empty body_pos_w")
            _, resolved_names = _resolve_body_ids(g1_model, *get_g1_bfs_order(g1_model)[:2], body_names)
            if verify_fk and "joint_pos" in files:
                joint_pos = np.asarray(z["joint_pos"], dtype=np.float64)
                pos_err_mm, quat_err_deg = verify_g1_fk(
                    g1_model,
                    body_pos_w,
                    body_quat_w,
                    joint_pos,
                    body_names=body_names,
                    joint_names=joint_names,
                )
                return LoadedG1Clip(
                    body_pos_w=body_pos_w,
                    body_quat_w=body_quat_w,
                    body_names=resolved_names,
                    fps=fps,
                    fk_status="verified",
                    fk_pos_err_mm=pos_err_mm,
                    fk_quat_err_deg=quat_err_deg,
                )
            return LoadedG1Clip(
                body_pos_w=body_pos_w,
                body_quat_w=body_quat_w,
                body_names=resolved_names,
                fps=fps,
                fk_status="unverified",
                fk_pos_err_mm=None,
                fk_quat_err_deg=None,
            )

        # Fallback: reconstruct body poses via MuJoCo FK
        if "joint_pos" in files and "root_pos" in files and "root_quat" in files:
            root_pos = np.asarray(z["root_pos"], dtype=np.float64)
            root_quat = np.asarray(z["root_quat"], dtype=np.float64)
            joint_pos = np.asarray(z["joint_pos"], dtype=np.float64)
            joint_order = "bfs"
        elif "qpos" in files:
            qpos = np.asarray(z["qpos"], dtype=np.float64)
            if qpos.ndim != 2 or qpos.shape[1] < 8:
                raise ValueError(f"{path}: invalid bare qpos shape {qpos.shape}")
            root_pos = qpos[:, 0:3]
            root_quat = qpos[:, 3:7]
            joint_pos = qpos[:, 7:]
            # Bare qpos hinges follow MuJoCo model order unless explicit joint_names are provided.
            joint_order = "model"
            if joint_names is not None and len(joint_names) == joint_pos.shape[1] + 1:
                joint_names = joint_names[1:]
        else:
            raise KeyError(
                f"{path}: expected ('body_pos_w', 'body_quat_w') or ('root_pos', 'root_quat', 'joint_pos') or 'qpos'"
            )

        body_pos_w, body_quat_w, resolved_names = compute_g1_fk_body_poses(
            g1_model,
            root_pos,
            root_quat,
            joint_pos,
            joint_names=joint_names,
            joint_order=joint_order,
        )
        return LoadedG1Clip(
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
            body_names=resolved_names,
            fps=fps,
            fk_status="reconstructed",
            fk_pos_err_mm=None,
            fk_quat_err_deg=None,
        )


def _resting(z: np.ndarray) -> np.ndarray:
    return z <= np.percentile(z, 5) + STANCE_BAND


def _estimate_floor_from_heights(
    z_feet: np.ndarray,
    all_min: np.ndarray,
    lowest_body_names: np.ndarray,
    foot_bodies: Sequence[str],
) -> dict[str, Any]:
    """Core ``soma.py``-style floor height estimator given per-frame foot heights (2, T) and lowest body heights (T,)."""
    feet = [str(b) for b in foot_bodies]
    notes: list[str] = []
    stance = np.stack([_resting(zf) for zf in z_feet])
    levels = [float(np.median(zf[on])) for zf, on in zip(z_feet, stance)]
    rests = np.ones(2, dtype=bool)
    if abs(levels[0] - levels[1]) > LIFT_GAP:
        lifted = int(np.argmax(levels))
        side, other = ("left", "right") if lifted == 0 else ("right", "left")
        rests[lifted] = False
        notes.append(
            f"{side} foot never rests ({(levels[lifted] - levels[1 - lifted]) * 1000:.0f} mm "
            f"above the {other} foot); using the {other} foot"
        )
    stance_any = stance[rests].any(axis=0)
    z0 = float(np.median(z_feet[rests].min(axis=0)[stance_any]))
    n_stance = int(stance_any.sum())
    z_left, z_right = np.where(rests, levels, z0).tolist()

    z_all = float(np.median(all_min[_resting(all_min)]))
    if z0 - z_all > OTHER_GAP:
        if z0 > LIFTED_LEVEL:
            notes.append(
                f"both feet lifted ({z0 * 1000:.0f} mm; lowest resting surface at {z_all * 1000:.0f} mm); "
                f"floor from G1 prior {G1_PRIOR_Z0 * 1000:.0f} mm"
            )
            z0 = z_left = z_right = G1_PRIOR_Z0
            n_stance = 0
        else:
            notes.append(f"a non-foot body rests {(z0 - z_all) * 1000:.0f} mm below the feet (lying or seated)")
    if 0 < n_stance < MIN_STANCE:
        notes.append(f"only {n_stance} stance frames; floor from G1 prior {G1_PRIOR_Z0 * 1000:.0f} mm")
        z0 = z_left = z_right = G1_PRIOR_Z0
        n_stance = 0

    bodies, counts = np.unique(lowest_body_names, return_counts=True)
    top = str(bodies[counts.argmax()])
    if top not in feet:
        notes.append(f"lowest surface is on {top} in {counts.max() / len(all_min):.0%} of frames")
    if abs(z0) > FLOOR_CLAMP:
        notes.append(f"z0 {z0 * 1000:.0f} mm clamped to +-{FLOOR_CLAMP * 1000:.0f} mm")
    z0, z_left, z_right = np.clip([z0, z_left, z_right], -FLOOR_CLAMP, FLOOR_CLAMP).tolist()
    return dict(z0=z0, z_left=z_left, z_right=z_right, n_stance_frames=n_stance, note="; ".join(notes) or "ok")


def extract_g1_body_hull_points(g1_model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Per-body convex hull vertices of G1's visual meshes in each body's local frame."""
    data = mujoco.MjData(g1_model)
    mujoco.mj_kinematics(g1_model, data)
    raw: dict[str, list[np.ndarray]] = {}
    for g, v_local in roto.kin.visual_meshes(g1_model):
        if int(g1_model.geom_bodyid[g]) == 0 or int(g1_model.geom_group[g]) == 3:
            continue
        bid = int(g1_model.body_weldid[g1_model.geom_bodyid[g]])
        bname = g1_model.body(bid).name
        rb = data.xmat[bid].reshape(3, 3)
        pb = data.xpos[bid]
        rg = data.geom_xmat[g].reshape(3, 3)
        pg = data.geom_xpos[g]
        pw = np.asarray(v_local, dtype=np.float64) @ rg.T + pg
        p_body = (pw - pb) @ rb
        raw.setdefault(bname, []).append(p_body)

    hulls: dict[str, np.ndarray] = {}
    for bname, parts in raw.items():
        pts = np.concatenate(parts, axis=0)
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:
            pass
        hulls[bname] = np.ascontiguousarray(pts, dtype=np.float64)
    return hulls


def estimate_capture_g1_floor(
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    body_names: Sequence[str],
    g1_model: mujoco.MjModel,
    foot_bodies: Sequence[str],
    *,
    body_hulls: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Estimate ONE capture-level floor ``z0`` from the full clip's physical G1 sole & visual-hull geometry."""
    hulls = extract_g1_body_hull_points(g1_model) if body_hulls is None else body_hulls
    name_to_idx = {str(n): i for i, n in enumerate(body_names)}
    feet = [str(b) for b in foot_bodies]
    for fb in feet:
        if fb not in hulls or fb not in name_to_idx:
            raise ValueError(f"Missing physical G1 sole hull or pose for foot body {fb!r}")

    active_bodies = [str(n) for n in body_names if str(n) in hulls]
    t_len = len(body_pos_w)
    min_z_per_body = np.empty((len(active_bodies), t_len), dtype=np.float64)

    for bi, bname in enumerate(active_bodies):
        src_i = name_to_idx[bname]
        q = np.asarray(body_quat_w[:, src_i], dtype=np.float64)
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        # Third row of rotation matrix R_z from wxyz quaternion:
        # [2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)]
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        r_row2 = np.stack(
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            axis=-1,
        )  # (T, 3)
        z_world = r_row2 @ hulls[bname].T + body_pos_w[:, src_i, 2:3]  # (T, V)
        min_z_per_body[bi] = z_world.min(axis=1)

    active_to_pos = {b: i for i, b in enumerate(active_bodies)}
    z_feet = np.stack([min_z_per_body[active_to_pos[fb]] for fb in feet], axis=0)  # (2, T)
    lowest_idx = np.argmin(min_z_per_body, axis=0)
    all_min = min_z_per_body[lowest_idx, np.arange(t_len)]
    active_arr = np.asarray(active_bodies, dtype=str)
    lowest_body_names = active_arr[lowest_idx]
    return _estimate_floor_from_heights(z_feet, all_min, lowest_body_names, feet)


def estimate_g1_floor(targets: np.ndarray, body_names: np.ndarray, foot_bodies: np.ndarray) -> dict[str, Any]:
    """``soma.py``-style floor height estimation on G1-scale (T, K, 3) targets (fallback helper)."""
    names = np.asarray(body_names).astype(str)
    feet = [str(b) for b in foot_bodies]
    z_feet = np.stack([targets[:, names == body, 2].min(axis=1) for body in feet])
    all_min = targets[:, :, 2].min(axis=1)
    lowest_body_names = names[targets[:, :, 2].argmin(axis=1)]
    return _estimate_floor_from_heights(z_feet, all_min, lowest_body_names, feet)


def g1_poses_to_source(
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    body_names: Sequence[str],
    src_fps: float,
    g1_targets: Mapping[str, np.ndarray],
    *,
    floor: Mapping[str, Any] | None = None,
    g1_model: mujoco.MjModel | None = None,
    body_hulls: Mapping[str, np.ndarray] | None = None,
) -> tuple[Source, dict[str, Any]]:
    """Convert G1 world body poses into a Froude-scaled, floor-aligned 30 fps ``roto.Source``.

    When ``floor`` is provided (capture-level floor estimated from the full clip's physical G1 sole
    geometry before chunk slicing), it is used directly for consistent floor alignment across chunks.
    """
    scale = float(g1_targets["scale"])
    slot_bodies = np.asarray(g1_targets["g1_body_names"]).astype(str)
    slot_local_pos = np.asarray(g1_targets["g1_local_pos"], dtype=np.float64)
    slot_local_nrm = np.asarray(g1_targets["g1_local_normals"], dtype=np.float64)
    foot_bodies = np.asarray(g1_targets["g1_foot_bodies"]).astype(str)
    toe_local = np.asarray(g1_targets["g1_toe_local_pos"], dtype=np.float64)
    heel_local = np.asarray(g1_targets["g1_heel_local_pos"], dtype=np.float64)

    # Select only bodies referenced by slots or feet before slerping for speed
    name_to_src = {str(n): i for i, n in enumerate(body_names)}
    used_names = sorted(set(slot_bodies.tolist()) | set(foot_bodies.tolist()))
    used_src_idx = np.array([name_to_src[n] for n in used_names], dtype=np.int64)
    used_to_local = {n: i for i, n in enumerate(used_names)}
    slot_u_idx = np.array([used_to_local[n] for n in slot_bodies], dtype=np.int64)
    foot_u_idx = np.array([used_to_local[n] for n in foot_bodies], dtype=np.int64)

    pos_u = np.asarray(body_pos_w[:, used_src_idx], dtype=np.float64)
    quat_u = np.asarray(body_quat_w[:, used_src_idx], dtype=np.float64)
    quat_u = quat_u / np.maximum(np.linalg.norm(quat_u, axis=-1, keepdims=True), 1e-12)
    t_src, n_used = pos_u.shape[:2]
    rot_u = (
        Rotation.from_quat(quat_u[..., [1, 2, 3, 0]].reshape(-1, 4))
        .as_matrix()
        .reshape(t_src, n_used, 3, 3)
    )

    # Froude sqrt(s) duration scaling to 30 fps (matching roto.datasets.parc)
    tau = timing.source_frames(t_src, float(src_fps), scale)
    rot_out, pos_out = timing.resample(rot_u, pos_u, tau)

    # Evaluate slot positions, normals, and foot toe/heel in G1 metres
    targets_g1 = np.einsum("tkab,kb->tka", rot_out[:, slot_u_idx], slot_local_pos) + pos_out[:, slot_u_idx]
    normals = np.einsum("tkab,kb->tka", rot_out[:, slot_u_idx], slot_local_nrm)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    toe_g1 = np.einsum("tfab,fb->tfa", rot_out[:, foot_u_idx], toe_local) + pos_out[:, foot_u_idx]
    heel_g1 = np.einsum("tfab,fb->tfa", rot_out[:, foot_u_idx], heel_local) + pos_out[:, foot_u_idx]

    # Floor-align stance feet to z = 0 in G1 frame BEFORE scaling by s
    if floor is not None:
        used_floor = dict(floor)
    elif g1_model is not None:
        used_floor = estimate_capture_g1_floor(
            body_pos_w,
            body_quat_w,
            body_names,
            g1_model,
            foot_bodies,
            body_hulls=body_hulls,
        )
    else:
        used_floor = estimate_g1_floor(targets_g1, slot_bodies, foot_bodies)

    z_shift = np.array([0.0, 0.0, float(used_floor["z0"])], dtype=np.float64)

    src = Source(
        fps=float(timing.OUTPUT_FPS),
        targets=(targets_g1 - z_shift) * scale,
        normal_targets=normals,
        toe=(toe_g1 - z_shift) * scale,
        heel=(heel_g1 - z_shift) * scale,
    )
    return src, used_floor


def compute_chunks(
    n_frames: int,
    *,
    max_chunk_frames: int = 1500,
    chunk_frames: int = 1000,
    min_chunk_frames: int = DEFAULT_MIN_CHUNK_FRAMES,
) -> list[tuple[int, int]]:
    """Deterministically split long clips (> ``max_chunk_frames``) into ``chunk_frames`` windows.

    Never drops short tails: any tail shorter than ``min_chunk_frames`` is merged into the
    preceding chunk, guaranteeing exact ``[0, n_frames)`` full interval coverage.
    """
    if n_frames <= 0:
        raise ValueError(f"n_frames must be > 0, got {n_frames}")
    if chunk_frames <= 0:
        raise ValueError(f"chunk_frames must be > 0, got {chunk_frames}")

    if n_frames <= max_chunk_frames:
        chunks = [(0, n_frames)]
    else:
        chunks = []
        start = 0
        while start < n_frames:
            end = min(start + chunk_frames, n_frames)
            rem = end - start
            if chunks and end == n_frames and rem < min_chunk_frames:
                prev_s, _ = chunks[-1]
                chunks[-1] = (prev_s, end)
                break
            chunks.append((start, end))
            start = end

    # Assert exact [0, n_frames) full contiguous interval coverage
    if not chunks or chunks[0][0] != 0 or chunks[-1][1] != n_frames:
        raise AssertionError(f"Chunks {chunks} do not cover [0, {n_frames})")
    for i, (s, e) in enumerate(chunks):
        if not (0 <= s < e <= n_frames):
            raise AssertionError(f"Invalid chunk interval {(s, e)} for n_frames={n_frames}")
        if i > 0 and s != chunks[i - 1][1]:
            raise AssertionError(f"Non-contiguous chunks at index {i}: {chunks[i - 1]} -> {(s, e)}")
    return chunks


def _count_source_stance_steps(toe: np.ndarray, heel: np.ndarray) -> int:
    """Count consecutive source stance foot-steps matching ``roto.retarget.qa.trajectory_metrics``."""
    t_arr = np.asarray(toe, dtype=np.float64)
    h_arr = np.asarray(heel, dtype=np.float64)
    if t_arr.size == 0 or h_arr.size == 0 or len(t_arr) < 2:
        return 0
    toe_h = t_arr[..., 2]
    heel_h = h_arr[..., 2]
    stance = (toe_h - toe_h.min(axis=0) < STANCE_TOE) & (heel_h - heel_h.min(axis=0) < STANCE_HEEL)
    both = stance[1:] & stance[:-1]
    return int(both.sum())


def _optional_finite_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _require_finite_float(qa: Mapping[str, Any], key: str) -> float:
    if key not in qa:
        raise KeyError(f"Required roto QA key missing: {key!r}")
    val = qa[key]
    if val is None:
        raise ValueError(f"Required roto QA key {key!r} is None")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Required roto QA key {key!r} is non-finite: {val!r}")
    return f


def compute_feasibility_metrics(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    fps: float,
    qa: Mapping[str, Any],
    *,
    toe: np.ndarray | None = None,
    heel: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute explicit physical feasibility metrics directly from ``roto``'s model and QA record.

    - Requires finite ``selfcol_max_mm`` and ``pen_max_mm`` in ``qa`` (raises rather than defaulting to 0).
    - Keeps ``source_slip_cms`` and ``ground_slip_cms`` as separate fields (``None`` when undefined).
    - Records explicit ``stance_steps``, ``ground_contact_steps``, and ``contact_steps`` sample counts.
    - Sets ``max_joint_step_deg`` / ``max_vel_ratio`` to ``None`` if ``T < 2`` and ``max_joint_jerk``
      to ``None`` if ``T < 4``.
    """
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim != 2 or len(q) == 0:
        raise ValueError(f"Invalid qpos shape for feasibility metrics: {q.shape}")
    if not (math.isfinite(float(fps)) and float(fps) > 0.0):
        raise ValueError(f"Invalid fps for feasibility metrics: {fps}")

    self_collision_mm = _require_finite_float(qa, "selfcol_max_mm")
    floor_penetration_mm = _require_finite_float(qa, "pen_max_mm")

    _, dofs, qadr = roto.kin.hinges(model)
    qj = q[:, qadr]
    vlim = roto.kin.velocity_limits(model)[dofs]
    t_len = len(qj)

    if t_len >= 2 and qj.shape[1] > 0:
        dq = np.abs(np.diff(qj, axis=0))
        vel_ratios = (dq * float(fps)) / np.maximum(vlim[None, :], 1e-9)
        max_vel_ratio: float | None = float(vel_ratios.max())
        max_joint_step_deg: float | None = float(np.degrees(dq.max()))
    else:
        max_vel_ratio = None
        max_joint_step_deg = None

    if t_len >= 4 and qj.shape[1] > 0:
        jerk = np.abs(np.diff(qj, n=3, axis=0)) * (float(fps) ** 3)
        max_joint_jerk: float | None = float(jerk.max())
    else:
        max_joint_jerk = None

    source_slip_cms = _optional_finite_float(qa.get("slip_cms"))
    ground_slip_cms = _optional_finite_float(qa.get("ground_slip_cms_mean"))

    if toe is not None and heel is not None:
        stance_steps: int | None = _count_source_stance_steps(toe, heel)
    elif qa.get("stance_steps") is not None:
        stance_steps = int(qa["stance_steps"])
    else:
        stance_steps = None

    ground_contact_steps = (
        int(qa["ground_contact_steps"]) if qa.get("ground_contact_steps") is not None else None
    )
    contact_steps = int(qa["contact_steps"]) if qa.get("contact_steps") is not None else None

    return {
        "self_collision_mm": self_collision_mm,
        "floor_penetration_mm": floor_penetration_mm,
        "max_vel_ratio": max_vel_ratio,
        "source_slip_cms": source_slip_cms,
        "ground_slip_cms": ground_slip_cms,
        "stance_steps": stance_steps,
        "ground_contact_steps": ground_contact_steps,
        "contact_steps": contact_steps,
        "max_joint_step_deg": max_joint_step_deg,
        "max_joint_jerk": max_joint_jerk,
    }


def _is_valid_feasibility_dict(feas: Any, n_frames: int) -> bool:
    if not isinstance(feas, dict):
        return False
    for key in _REQUIRED_FEASIBILITY_KEYS:
        if key not in feas:
            return False
    for req_num in ("self_collision_mm", "floor_penetration_mm"):
        val = feas.get(req_num)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    if n_frames >= 2:
        for req_num in ("max_vel_ratio", "max_joint_step_deg"):
            val = feas.get(req_num)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return False
    if n_frames >= 4:
        val = feas.get("max_joint_jerk")
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    return True


def _atomic_write_npz(dest: Path, **arrays: Any) -> None:
    """NFS-safe atomic ``.npz`` publication using a unique temp file in ``dest.parent`` + ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent,
        prefix=f".{dest.stem}.",
        suffix=".tmp.npz",
    )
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


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line_bytes = (json.dumps(_sanitize_json(record), allow_nan=False) + "\n").encode("utf-8")
    with open(path, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size > 0:
            f.seek(size - 1)
            if f.read(1) != b"\n":
                # Repair a torn trailing JSONL fragment left by an interrupted write
                scan_len = min(size, 65536)
                f.seek(size - scan_len)
                tail = f.read(scan_len)
                last_nl = tail.rfind(b"\n")
                cut_pos = (size - scan_len + last_nl + 1) if last_nl >= 0 else 0
                f.seek(cut_pos)
                frag = f.read(size - cut_pos).strip()
                try:
                    json.loads(frag.decode("utf-8"))
                    # Complete JSON object just missing trailing newline
                    f.seek(0, os.SEEK_END)
                    f.write(b"\n")
                except Exception:
                    f.truncate(cut_pos)
                    f.seek(cut_pos)
        f.write(line_bytes)
        f.flush()


def _load_existing_ok_summary_keys(summary_path: Path) -> set[tuple[str, str]]:
    """Return ``(rel_path, binding_sha256)`` keys that already have a valid ``status == 'ok'`` entry."""
    keys: set[tuple[str, str]] = set()
    if not summary_path.is_file():
        return keys
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok" and rec.get("rel_path") and rec.get("binding_sha256"):
                    keys.add((str(rec["rel_path"]), str(rec["binding_sha256"])))
    except OSError:
        return set()
    return keys


def _try_recover_existing_clip(
    out_npz: Path,
    *,
    source_motion: str,
    start_frame: int,
    end_frame: int,
    robot_id: str,
    binding_sha256: str,
    clip_id: str,
    rel_path: str,
    subset: str,
    chunk_tag: int | None,
    expected_nq: int | None = None,
    expected_fps: float | None = None,
) -> dict[str, Any] | None:
    """Validate an existing output ``.npz`` and recover its summary record from ``s0_meta``, or return ``None``."""
    try:
        with np.load(out_npz, allow_pickle=False) as z:
            files = set(z.files)
            if not {"qpos", "fps", "s0_meta"}.issubset(files):
                return None
            qpos = z["qpos"]
            if qpos.ndim != 2 or len(qpos) == 0 or not np.isfinite(qpos).all():
                return None
            if expected_nq is not None and qpos.shape[1] != int(expected_nq):
                return None
            fps_val = float(np.asarray(z["fps"]).reshape(-1)[0])
            if not math.isfinite(fps_val) or fps_val <= 0.0:
                return None
            if expected_fps is not None and abs(fps_val - float(expected_fps)) > 0.5:
                return None
            n_out_frames = int(len(qpos))
            meta_raw = str(np.asarray(z["s0_meta"]).item())
            meta = json.loads(meta_raw)
    except Exception:
        return None

    if not isinstance(meta, dict):
        return None
    if meta.get("source_motion") != source_motion:
        return None
    if meta.get("start_frame") != int(start_frame) or meta.get("end_frame") != int(end_frame):
        return None
    if meta.get("robot") != robot_id:
        return None
    if meta.get("binding_sha256") != binding_sha256:
        return None
    if meta.get("fk_status") not in VALID_FK_STATUSES:
        return None
    roto_rec = meta.get("roto_record")
    if not isinstance(roto_rec, dict) or roto_rec.get("status") != "ok":
        return None
    if int(roto_rec.get("frames", -1)) != n_out_frames:
        return None
    feas = meta.get("feasibility")
    if not _is_valid_feasibility_dict(feas, n_out_frames):
        return None

    recovered = dict(roto_rec)
    recovered.update(
        {
            "stem": clip_id,
            "rel_path": rel_path,
            "source_motion": source_motion,
            "subset": subset,
            "chunk_idx": chunk_tag,
            "src_frame_start": int(start_frame),
            "src_frame_end": int(end_frame),
            "robot": robot_id,
            "binding_sha256": binding_sha256,
            "fk_status": meta["fk_status"],
            "fk_pos_err_mm": meta.get("fk_pos_err_mm"),
            "fk_quat_err_deg": meta.get("fk_quat_err_deg"),
            "resumed": True,
            **feas,
        }
    )
    return recovered


@dataclass(frozen=True)
class ClipTask:
    source_motion: str
    abs_path: Path
    subset: str
    span_s: float
    known_frames: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_motion": self.source_motion,
            "abs_path": str(self.abs_path),
            "subset": self.subset,
            "span_s": float(self.span_s),
            "known_frames": self.known_frames,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClipTask:
        kf = d.get("known_frames")
        return cls(
            source_motion=str(d["source_motion"]),
            abs_path=Path(str(d["abs_path"])),
            subset=str(d["subset"]),
            span_s=float(d["span_s"]),
            known_frames=int(kf) if kf is not None else None,
        )


def resolve_robot_and_targets(robot_arg: str, g1_targets_arg: Path | None) -> tuple[str, Path]:
    """Resolve ``--robot`` and ``--g1-targets`` into ``(roto_robot_arg, g1_targets_path)``."""
    if robot_arg in _ROBOT_ALIASES:
        roto_robot, default_gt = _ROBOT_ALIASES[robot_arg]
        gt_path = g1_targets_arg.expanduser().resolve() if g1_targets_arg else default_gt
    else:
        roto_robot = robot_arg
        if g1_targets_arg is not None:
            gt_path = g1_targets_arg.expanduser().resolve()
        else:
            cand = Path(robot_arg).expanduser().resolve() / "g1_targets.npz"
            if not cand.is_file():
                raise FileNotFoundError(f"g1_targets.npz not found at {cand}; pass --g1-targets explicitly.")
            gt_path = cand
    if not gt_path.is_file():
        raise FileNotFoundError(
            f"g1_targets.npz not found at {gt_path}. Run s0_data/retarget/bind_g1_to_robot.py first."
        )
    return roto_robot, gt_path


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("1", "true", "t", "yes", "y")


def collect_clip_tasks(
    *,
    catalog: Path | None,
    split_json: Path | None,
    input_file: Path | None,
    data_root: Path | None,
    subsets_filter: set[str] | None,
    max_chunk_frames: int = 1500,
    chunk_frames: int = 1000,
    min_chunk_frames: int = DEFAULT_MIN_CHUNK_FRAMES,
) -> list[ClipTask]:
    """Build deterministic list of ``ClipTask`` items sorted by length descending.

    Asserts 100% unique destination paths across the complete work plan BEFORE sharding.
    """
    raw_items: list[tuple[str, Path, str, float, int | None]] = []

    if input_file is not None:
        p = input_file.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")
        rel = (
            str(p.relative_to(data_root.expanduser().resolve()))
            if (data_root and p.is_relative_to(data_root.expanduser().resolve()))
            else str(p)
        )
        norm_rel = normalize_source_motion(rel)
        sub = classify_subset(norm_rel)
        raw_items.append((norm_rel, p, sub, float(p.stat().st_size), None))
    elif split_json is not None:
        if data_root is None:
            raise ValueError("--data-root is required with --split-json")
        root = data_root.expanduser().resolve()
        payload = json.loads(split_json.expanduser().resolve().read_text(encoding="utf-8"))
        for entry in payload.get("clips", []):
            motion = normalize_source_motion(str(entry["motion"]))
            sub = str(entry.get("subset") or classify_subset(motion))
            span = float(entry.get("span_s", 0.0) or 0.0)
            kf_raw = entry.get("frames") or entry.get("num_frames")
            kf = int(kf_raw) if kf_raw is not None and int(kf_raw) > 0 else None
            raw_items.append((motion, root / motion, sub, span, kf))
    elif catalog is not None:
        if data_root is None:
            raise ValueError("--data-root is required with --catalog")
        root = data_root.expanduser().resolve()
        with open(catalog.expanduser().resolve(), "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "use_for_training" in row and not _parse_bool(row.get("use_for_training")):
                    continue
                motion_raw = (row.get("motion") or row.get("rel_path") or row.get("path") or "").strip()
                if not motion_raw:
                    continue
                motion = normalize_source_motion(motion_raw)
                sub = classify_subset(motion)
                fps = float(row["fps"]) if row.get("fps") else 50.0
                kf: int | None = None
                if row.get("frames") or row.get("num_frames"):
                    try:
                        kf_val = int(round(float(row.get("frames") or row.get("num_frames") or 0)))
                        if kf_val > 0:
                            kf = kf_val
                    except ValueError:
                        kf = None
                if row.get("span_s"):
                    span = float(row["span_s"])
                elif kf is not None:
                    span = float(kf) / max(fps, 1.0)
                else:
                    span = 0.0
                raw_items.append((motion, root / motion, sub, span, kf))
    else:
        raise ValueError("One of --catalog, --split-json, or --input-file is required")

    if subsets_filter:
        raw_items = [it for it in raw_items if it[2] in subsets_filter]

    # Sort by duration descending (tie-break by source_motion) for optimal shard/worker load balance
    raw_items.sort(key=lambda it: (-it[3], it[0]))

    tasks = [
        ClipTask(
            source_motion=motion,
            abs_path=abs_p,
            subset=sub,
            span_s=span,
            known_frames=kf,
        )
        for motion, abs_p, sub, span, kf in raw_items
    ]

    # Assert 100% unique destination paths across the complete work plan BEFORE sharding.
    seen_sources: set[str] = set()
    seen_dest_paths: set[str] = set()
    for task in tasks:
        if task.source_motion in seen_sources:
            raise ValueError(
                f"Duplicate source_motion in work plan before sharding: {task.source_motion!r}"
            )
        seen_sources.add(task.source_motion)
        if task.known_frames is not None:
            chunks = compute_chunks(
                task.known_frames,
                max_chunk_frames=max_chunk_frames,
                chunk_frames=chunk_frames,
                min_chunk_frames=min_chunk_frames,
            )
        else:
            chunks = [(0, -1)]
        for s_idx, e_idx in chunks:
            _, _, rel_path = chunk_output_identity(task.source_motion, task.subset, s_idx, e_idx)
            if rel_path in seen_dest_paths:
                raise RuntimeError(
                    f"Destination path collision detected in work plan before sharding: {rel_path!r} "
                    f"(source_motion={task.source_motion!r}, slice=[{s_idx}, {e_idx}))"
                )
            seen_dest_paths.add(rel_path)

    return tasks


# Per-process worker state (initialized once per worker process)
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(roto_robot: str, g1_targets_path: str, g1_robot: str) -> None:
    for k in BLAS_THREAD_ENV_VARS:
        os.environ[k] = "1"

    tgt_robot = load_robot(roto_robot)
    tgt_model = roto.kin.load_model(tgt_robot.model_path)
    g1_bot = load_robot(g1_robot)
    g1_model = roto.kin.load_model(g1_bot.model_path)
    with np.load(g1_targets_path) as z:
        g1_targets = {k: z[k] for k in z.files}

    binding_sha256 = validate_g1_targets(g1_targets, tgt_robot)
    robot_id = canonical_robot_id(roto_robot, tgt_robot)
    g1_body_hulls = extract_g1_body_hull_points(g1_model)

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "tgt_robot": tgt_robot,
            "tgt_model": tgt_model,
            "g1_model": g1_model,
            "g1_body_hulls": g1_body_hulls,
            "g1_targets": g1_targets,
            "g1_targets_path": Path(g1_targets_path),
            "binding_sha256": binding_sha256,
            "robot_id": robot_id,
            "fk_checked": False,
        }
    )


def _process_clip_task(
    task: ClipTask,
    output_dir_str: str,
    summary_path_str: str,
    max_chunk_frames: int,
    chunk_frames: int,
    overwrite: bool,
    verify_fk_always: bool,
    *,
    min_chunk_frames: int = DEFAULT_MIN_CHUNK_FRAMES,
    existing_ok_keys: set[tuple[str, str]] | None = None,
    on_chunk_done: Any | None = None,
) -> tuple[int, int, int]:
    """Process one ``ClipTask`` and return lightweight ``(ok_cnt, skip_cnt, err_cnt)`` counts."""
    ctx = _WORKER_CTX
    tgt_robot: Robot = ctx["tgt_robot"]
    tgt_model: mujoco.MjModel = ctx["tgt_model"]
    g1_model: mujoco.MjModel = ctx["g1_model"]
    g1_body_hulls: dict[str, np.ndarray] = ctx["g1_body_hulls"]
    g1_targets: dict[str, np.ndarray] = ctx["g1_targets"]
    g1_targets_path: Path = ctx["g1_targets_path"]
    binding_sha256: str = ctx["binding_sha256"]
    robot_id: str = ctx["robot_id"]
    out_dir = Path(output_dir_str)
    summary_path = Path(summary_path_str)
    ok_keys = existing_ok_keys if existing_ok_keys is not None else set()

    default_clip_id, _, _ = chunk_output_identity(task.source_motion, task.subset, 0, -1)

    if not task.abs_path.is_file():
        rec = {
            "stem": default_clip_id,
            "rel_path": None,
            "source_motion": task.source_motion,
            "subset": task.subset,
            "chunk_idx": None,
            "robot": robot_id,
            "binding_sha256": binding_sha256,
            "status": "missing",
            "error": f"File not found: {task.abs_path}",
        }
        _append_jsonl(summary_path, rec)
        return 0, 0, 1

    do_verify = verify_fk_always or (not ctx["fk_checked"])
    try:
        loaded = load_echo_g1_npz(
            task.abs_path,
            g1_model,
            verify_fk=do_verify,
        )
        # Only mark worker FK cache verified after an actual "verified" pass!
        if loaded.fk_status == "verified":
            ctx["fk_checked"] = True
    except Exception as exc:
        rec = {
            "stem": default_clip_id,
            "rel_path": None,
            "source_motion": task.source_motion,
            "subset": task.subset,
            "chunk_idx": None,
            "robot": robot_id,
            "binding_sha256": binding_sha256,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        _append_jsonl(summary_path, rec)
        return 0, 0, 1

    n_src = len(loaded.body_pos_w)
    chunks = compute_chunks(
        n_src,
        max_chunk_frames=max_chunk_frames,
        chunk_frames=chunk_frames,
        min_chunk_frames=min_chunk_frames,
    )
    is_chunked = len(chunks) > 1

    # Assert unique destination paths across all chunks of this clip
    chunk_identities = [
        chunk_output_identity(task.source_motion, task.subset, s_idx, e_idx)
        for s_idx, e_idx in chunks
    ]
    if len({rp for _, _, rp in chunk_identities}) != len(chunks):
        raise RuntimeError(f"Chunk destination collision within clip {task.source_motion!r}")

    # Estimate ONE capture-level floor from the full clip's physical G1 sole geometry BEFORE slicing into chunks!
    foot_bodies = np.asarray(g1_targets["g1_foot_bodies"]).astype(str)
    capture_floor = estimate_capture_g1_floor(
        loaded.body_pos_w,
        loaded.body_quat_w,
        loaded.body_names,
        g1_model,
        foot_bodies,
        body_hulls=g1_body_hulls,
    )

    ok_cnt = skip_cnt = err_cnt = 0

    for c_idx, ((s_idx, e_idx), (clip_id, _, rel_path)) in enumerate(zip(chunks, chunk_identities)):
        chunk_tag = c_idx if is_chunked else None
        out_npz = out_dir / rel_path

        if out_npz.exists() and not overwrite:
            recovered = _try_recover_existing_clip(
                out_npz,
                source_motion=task.source_motion,
                start_frame=s_idx,
                end_frame=e_idx,
                robot_id=robot_id,
                binding_sha256=binding_sha256,
                clip_id=clip_id,
                rel_path=rel_path,
                subset=task.subset,
                chunk_tag=chunk_tag,
                expected_nq=int(tgt_model.nq),
                expected_fps=float(timing.OUTPUT_FPS),
            )
            if recovered is not None:
                if (rel_path, binding_sha256) not in ok_keys:
                    _append_jsonl(summary_path, recovered)
                    ok_keys.add((rel_path, binding_sha256))
                skip_cnt += 1
                if on_chunk_done is not None:
                    on_chunk_done("skipped")
                continue

        t0 = time.perf_counter()
        try:
            src, floor = g1_poses_to_source(
                loaded.body_pos_w[s_idx:e_idx],
                loaded.body_quat_w[s_idx:e_idx],
                loaded.body_names,
                loaded.fps,
                g1_targets,
                floor=capture_floor,
            )
            clip_info = {
                "source_motion": task.source_motion,
                "subset": task.subset,
                "chunk_idx": chunk_tag,
                "src_frame_start": int(s_idx),
                "src_frame_end": int(e_idx),
                "src_fps": float(loaded.fps),
                "scale": float(g1_targets["scale"]),
                "source_floor": floor,
                "fk_status": loaded.fk_status,
                "fk_pos_err_mm": loaded.fk_pos_err_mm,
                "fk_quat_err_deg": loaded.fk_quat_err_deg,
                "binding_sha256": binding_sha256,
            }
            clip = Clip(
                source=src,
                name=clip_id,
                info=clip_info,
                files={"g1_targets": g1_targets_path},
            )
            extra = {"versions": versions(tgt_robot, clip.files), **clip.info}
            q, info = solve(build_problem(clip, tgt_robot))
            info.update(extra)
            qa = clip_qa(q, info, clip.source, tgt_model, clip_robot(clip, tgt_robot).slots, clip.ground)
            info["qa"] = qa

            q_f32 = np.asarray(q, dtype=np.float32)
            fps_out = float(info["fps"])
            roto_rec = {
                "stem": clip_id,
                "status": "ok",
                "frames": int(info["frames"]),
                "seconds": round(time.perf_counter() - t0, 2),
                "solve_seconds": float(info["time_s"]),
                "iterations": int(info["iterations"]),
                "reason": str(info["reason"]),
                "max_violations": _sanitize_json(info["max_violations"]),
                "qa": _sanitize_json(qa),
            }

            # Compute ALL feasibility metrics BEFORE atomically publishing out_npz!
            feas = compute_feasibility_metrics(
                tgt_model,
                q_f32,
                fps_out,
                qa,
                toe=src.toe,
                heel=src.heel,
            )

            s0_meta = _sanitize_json(
                {
                    "version": 1,
                    "source_motion": task.source_motion,
                    "start_frame": int(s_idx),
                    "end_frame": int(e_idx),
                    "chunk_idx": chunk_tag,
                    "subset": task.subset,
                    "rel_path": rel_path,
                    "robot": robot_id,
                    "binding_sha256": binding_sha256,
                    "fk_status": loaded.fk_status,
                    "fk_pos_err_mm": loaded.fk_pos_err_mm,
                    "fk_quat_err_deg": loaded.fk_quat_err_deg,
                    "feasibility": feas,
                    "roto_record": roto_rec,
                }
            )

            npz_arrays: dict[str, Any] = {
                "qpos": q_f32,
                "fps": np.float64(fps_out),
                "stem": np.asarray(clip_id),
                "joint_names": np.asarray([tgt_model.joint(j).name for j in range(tgt_model.njnt)]),
                "info": np.asarray(json.dumps(info)),
                "s0_meta": np.asarray(json.dumps(s0_meta, allow_nan=False)),
            }
            if clip.arrays is not None:
                npz_arrays.update(clip.arrays(info))

            _atomic_write_npz(out_npz, **npz_arrays)

            summary_rec = {
                **roto_rec,
                "rel_path": rel_path,
                "source_motion": task.source_motion,
                "subset": task.subset,
                "chunk_idx": chunk_tag,
                "src_frame_start": int(s_idx),
                "src_frame_end": int(e_idx),
                "robot": robot_id,
                "binding_sha256": binding_sha256,
                "fk_status": loaded.fk_status,
                "fk_pos_err_mm": loaded.fk_pos_err_mm,
                "fk_quat_err_deg": loaded.fk_quat_err_deg,
                **feas,
            }
            _append_jsonl(summary_path, summary_rec)
            ok_keys.add((rel_path, binding_sha256))
            ok_cnt += 1
            if on_chunk_done is not None:
                on_chunk_done("ok")
        except Exception as exc:
            rec = {
                "stem": clip_id,
                "rel_path": rel_path,
                "source_motion": task.source_motion,
                "subset": task.subset,
                "chunk_idx": chunk_tag,
                "src_frame_start": int(s_idx),
                "src_frame_end": int(e_idx),
                "robot": robot_id,
                "binding_sha256": binding_sha256,
                "fk_status": loaded.fk_status,
                "status": "error",
                "seconds": round(time.perf_counter() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }
            _append_jsonl(summary_path, rec)
            err_cnt += 1
            if on_chunk_done is not None:
                on_chunk_done("error")

    return ok_cnt, skip_cnt, err_cnt


def _run_worker_subprocess(
    in_fd: int,
    out_fd: int,
    roto_robot: str,
    g1_targets_path: str,
    g1_robot: str,
    output_dir_str: str,
    summary_path_str: str,
    max_chunk_frames: int,
    chunk_frames: int,
    min_chunk_frames: int,
    overwrite: bool,
    verify_fk_always: bool,
) -> int:
    """Dedicated worker subprocess main loop communicating over private pipe FDs."""
    with os.fdopen(in_fd, "r", encoding="utf-8", buffering=1) as fin, os.fdopen(
        out_fd, "w", encoding="utf-8", buffering=1
    ) as fout:
        def _send(payload: Mapping[str, Any]) -> None:
            fout.write(json.dumps(payload) + "\n")
            fout.flush()

        try:
            _init_worker(roto_robot, g1_targets_path, g1_robot)
            existing_ok_keys = _load_existing_ok_summary_keys(Path(summary_path_str))
        except Exception as exc:
            _send({"type": "init_error", "error": f"{type(exc).__name__}: {exc}"})
            return 1

        _send({"type": "ready"})

        for line in fin:
            s = line.strip()
            if not s:
                continue
            msg = json.loads(s)
            if msg.get("type") == "stop":
                break
            task = ClipTask.from_dict(msg["task"])
            ok_c, skip_c, err_c = _process_clip_task(
                task,
                output_dir_str,
                summary_path_str,
                max_chunk_frames,
                chunk_frames,
                overwrite,
                verify_fk_always,
                min_chunk_frames=min_chunk_frames,
                existing_ok_keys=existing_ok_keys,
                on_chunk_done=lambda st: _send({"type": "heartbeat", "chunk_status": st}),
            )
            _send({"type": "done", "ok": ok_c, "skip": skip_c, "err": err_c})
    return 0


@dataclass
class _WorkerHandle:
    slot_id: int
    proc: subprocess.Popen[bytes]
    read_fd: int
    write_fd: int
    read_buf: bytearray
    task: ClipTask | None = None
    deadline: float = 0.0
    started_at: float = 0.0


def _close_worker_handle(wh: _WorkerHandle, *, kill: bool = False) -> int | None:
    rc: int | None = None
    try:
        os.close(wh.write_fd)
    except OSError:
        pass
    try:
        os.close(wh.read_fd)
    except OSError:
        pass
    if kill:
        if wh.proc.poll() is None:
            try:
                wh.proc.terminate()
                wh.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                wh.proc.kill()
                wh.proc.wait(timeout=5.0)
            except OSError:
                pass
        rc = wh.proc.returncode
    else:
        try:
            rc = wh.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            wh.proc.kill()
            rc = wh.proc.wait(timeout=5.0)
    return rc


def _spawn_worker_handle(
    slot_id: int,
    *,
    roto_robot: str,
    g1_targets_path: Path,
    g1_robot: str,
    output_dir: Path,
    summary_path: Path,
    max_chunk_frames: int,
    chunk_frames: int,
    min_chunk_frames: int,
    overwrite: bool,
    verify_fk: bool,
    startup_timeout_s: float = 60.0,
    worker_cmd_override: Sequence[str] | None = None,
) -> _WorkerHandle:
    c_read, p_write = os.pipe()
    p_read, c_write = os.pipe()

    if worker_cmd_override is not None:
        cmd = [
            *worker_cmd_override,
            "--_worker-in-fd",
            str(c_read),
            "--_worker-out-fd",
            str(c_write),
        ]
    else:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-in-fd",
            str(c_read),
            "--_worker-out-fd",
            str(c_write),
            "--robot",
            roto_robot,
            "--g1-targets",
            str(g1_targets_path),
            "--g1-robot",
            g1_robot,
            "--output-dir",
            str(output_dir),
            "--_worker-summary-path",
            str(summary_path),
            "--max-chunk-frames",
            str(int(max_chunk_frames)),
            "--chunk-frames",
            str(int(chunk_frames)),
            "--min-chunk-frames",
            str(int(min_chunk_frames)),
        ]
        if overwrite:
            cmd.append("--overwrite")
        if verify_fk:
            cmd.append("--verify-fk")

    try:
        proc = subprocess.Popen(
            cmd,
            pass_fds=(c_read, c_write),
            env=_pinned_child_env(),
            close_fds=True,
        )
    except BaseException:
        os.close(c_read)
        os.close(p_write)
        os.close(p_read)
        os.close(c_write)
        raise

    os.close(c_read)
    os.close(c_write)

    wh = _WorkerHandle(
        slot_id=slot_id,
        proc=proc,
        read_fd=p_read,
        write_fd=p_write,
        read_buf=bytearray(),
    )

    # Wait for worker ready handshake
    ready_deadline = time.monotonic() + startup_timeout_s
    while True:
        rem = ready_deadline - time.monotonic()
        if rem <= 0:
            _close_worker_handle(wh, kill=True)
            raise RuntimeError(f"Worker slot {slot_id} timed out during initialization")
        rlist, _, _ = select.select([wh.read_fd], [], [], min(rem, 0.5))
        if not rlist:
            if wh.proc.poll() is not None:
                rc = _close_worker_handle(wh, kill=True)
                raise RuntimeError(f"Worker slot {slot_id} exited during initialization (rc={rc})")
            continue
        chunk = os.read(wh.read_fd, 4096)
        if not chunk:
            rc = _close_worker_handle(wh, kill=True)
            raise RuntimeError(f"Worker slot {slot_id} closed pipe during initialization (rc={rc})")
        wh.read_buf.extend(chunk)
        if b"\n" in wh.read_buf:
            nl = wh.read_buf.index(b"\n")
            line = bytes(wh.read_buf[:nl]).decode("utf-8")
            del wh.read_buf[: nl + 1]
            msg = json.loads(line)
            if msg.get("type") == "ready":
                return wh
            _close_worker_handle(wh, kill=True)
            raise RuntimeError(f"Worker slot {slot_id} init failed: {msg.get('error', msg)}")


def _drain_lines(wh: _WorkerHandle) -> tuple[list[dict[str, Any]], bool]:
    """Read available bytes from ``wh.read_fd`` and return ``(parsed_messages, eof)``."""
    chunk = os.read(wh.read_fd, 65536)
    eof = len(chunk) == 0
    if chunk:
        wh.read_buf.extend(chunk)
    msgs: list[dict[str, Any]] = []
    while b"\n" in wh.read_buf:
        nl = wh.read_buf.index(b"\n")
        raw_line = bytes(wh.read_buf[:nl]).decode("utf-8").strip()
        del wh.read_buf[: nl + 1]
        if raw_line:
            msgs.append(json.loads(raw_line))
    return msgs, eof


def _run_supervised_workers(
    shard_tasks: Sequence[ClipTask],
    *,
    workers: int,
    clip_timeout_s: float,
    roto_robot: str,
    g1_targets_path: Path,
    g1_robot: str,
    robot_id: str,
    binding_sha256: str,
    output_dir: Path,
    summary_path: Path,
    max_chunk_frames: int,
    chunk_frames: int,
    min_chunk_frames: int,
    overwrite: bool,
    verify_fk: bool,
    worker_cmd_override: Sequence[str] | None = None,
) -> tuple[int, int, int]:
    """Run ``shard_tasks`` with bounded in-flight scheduling, per-clip timeout, and crash isolation.

    Returns ``(ok_cnt, skip_cnt, err_cnt)`` without retaining completed result dicts in memory.
    """
    if not shard_tasks:
        return 0, 0, 0

    n_workers = max(1, min(int(workers), len(shard_tasks)))
    task_iter = iter(shard_tasks)
    total_tasks = len(shard_tasks)
    completed_tasks = 0
    ok_cnt = skip_cnt = err_cnt = 0
    t_start = time.monotonic()

    def _spawn(slot_id: int) -> _WorkerHandle:
        return _spawn_worker_handle(
            slot_id,
            roto_robot=roto_robot,
            g1_targets_path=g1_targets_path,
            g1_robot=g1_robot,
            output_dir=output_dir,
            summary_path=summary_path,
            max_chunk_frames=max_chunk_frames,
            chunk_frames=chunk_frames,
            min_chunk_frames=min_chunk_frames,
            overwrite=overwrite,
            verify_fk=verify_fk,
            worker_cmd_override=worker_cmd_override,
        )

    def _task_timeout_s(task: ClipTask) -> float:
        est_frames = task.known_frames if task.known_frames is not None else int(round(task.span_s * 50.0))
        if est_frames > max_chunk_frames and chunk_frames > 0:
            est_chunks = max(1, math.ceil(est_frames / float(chunk_frames)))
            return float(clip_timeout_s) * float(est_chunks)
        return float(clip_timeout_s)

    def _write_task(wh: _WorkerHandle, task: ClipTask) -> _WorkerHandle:
        payload = (json.dumps({"type": "task", "task": task.to_dict()}) + "\n").encode("utf-8")
        try:
            os.write(wh.write_fd, payload)
        except OSError:
            slot_id = wh.slot_id
            _close_worker_handle(wh, kill=True)
            wh = _spawn(slot_id)
            os.write(wh.write_fd, payload)
        now = time.monotonic()
        wh.task = task
        wh.started_at = now
        wh.deadline = now + _task_timeout_s(task)
        return wh

    def _dispatch(wh: _WorkerHandle) -> _WorkerHandle | None:
        try:
            task = next(task_iter)
        except StopIteration:
            return None
        return _write_task(wh, task)

    def _record_supervisor_failure(task: ClipTask, status: str, elapsed_s: float, error_msg: str) -> None:
        clip_id, _, _ = chunk_output_identity(task.source_motion, task.subset, 0, -1)
        rec = {
            "stem": clip_id,
            "rel_path": None,
            "source_motion": task.source_motion,
            "subset": task.subset,
            "chunk_idx": None,
            "robot": robot_id,
            "binding_sha256": binding_sha256,
            "status": status,
            "seconds": round(elapsed_s, 2),
            "error": error_msg,
        }
        _append_jsonl(summary_path, rec)

    active: dict[int, _WorkerHandle] = {}
    try:
        for slot_id in range(n_workers):
            wh = _spawn(slot_id)
            dispatched = _dispatch(wh)
            if dispatched is not None:
                active[dispatched.read_fd] = dispatched
            else:
                _close_worker_handle(wh, kill=False)

        while active:
            now = time.monotonic()
            min_rem = min(max(0.0, wh.deadline - now) for wh in active.values())
            wait_s = min(min_rem, 0.5)
            rlist, _, _ = select.select(list(active.keys()), [], [], wait_s)

            # 1. Process messages / unexpected EOF from readable workers
            for fd in rlist:
                wh = active.get(fd)
                if wh is None:
                    continue
                msgs, eof = _drain_lines(wh)
                finished_task = False
                for msg in msgs:
                    mtype = msg.get("type")
                    if mtype == "heartbeat":
                        # Per-clip deadline stays fixed from clip dispatch (no timeout reset).
                        pass
                    elif mtype == "done":
                        ok_cnt += int(msg.get("ok", 0))
                        skip_cnt += int(msg.get("skip", 0))
                        err_cnt += int(msg.get("err", 0))
                        completed_tasks += 1
                        wh.task = None
                        finished_task = True
                        if completed_tasks % 20 == 0 or completed_tasks == total_tasks:
                            el = time.monotonic() - t_start
                            print(
                                f"[g1_to_roto] [{completed_tasks}/{total_tasks}] ok={ok_cnt} "
                                f"skip={skip_cnt} err={err_cnt} elapsed={el:.1f}s",
                                flush=True,
                            )

                if eof:
                    active.pop(fd, None)
                    crashed_task = wh.task
                    elapsed_s = time.monotonic() - wh.started_at
                    slot_id = wh.slot_id
                    rc = _close_worker_handle(wh, kill=True)
                    if crashed_task is not None:
                        _record_supervisor_failure(
                            crashed_task,
                            status="error",
                            elapsed_s=elapsed_s,
                            error_msg=f"Worker crashed on clip (exit_code={rc})",
                        )
                        err_cnt += 1
                        completed_tasks += 1
                        if completed_tasks % 20 == 0 or completed_tasks == total_tasks:
                            el = time.monotonic() - t_start
                            print(
                                f"[g1_to_roto] [{completed_tasks}/{total_tasks}] ok={ok_cnt} "
                                f"skip={skip_cnt} err={err_cnt} elapsed={el:.1f}s",
                                flush=True,
                            )
                    # Replace crashed worker if more tasks remain
                    try:
                        next_task = next(task_iter)
                    except StopIteration:
                        next_task = None
                    if next_task is not None:
                        new_wh = _spawn(slot_id)
                        payload = (json.dumps({"type": "task", "task": next_task.to_dict()}) + "\n").encode("utf-8")
                        now_d = time.monotonic()
                        os.write(new_wh.write_fd, payload)
                        new_wh.task = next_task
                        new_wh.started_at = now_d
                        new_wh.deadline = now_d + float(clip_timeout_s)
                        active[new_wh.read_fd] = new_wh
                elif finished_task:
                    active.pop(fd, None)
                    dispatched = _dispatch(wh)
                    if dispatched is not None:
                        active[dispatched.read_fd] = dispatched
                    else:
                        try:
                            os.write(wh.write_fd, b'{"type":"stop"}\n')
                        except OSError:
                            pass
                        _close_worker_handle(wh, kill=False)

            # 2. Enforce per-clip timeout across all busy workers
            now = time.monotonic()
            timed_out_fds = [
                fd for fd, wh in active.items() if wh.task is not None and now >= wh.deadline
            ]
            for fd in timed_out_fds:
                wh = active.pop(fd, None)
                if wh is None or wh.task is None:
                    continue
                timed_task = wh.task
                elapsed_s = now - wh.started_at
                slot_id = wh.slot_id
                _close_worker_handle(wh, kill=True)
                _record_supervisor_failure(
                    timed_task,
                    status="timeout",
                    elapsed_s=elapsed_s,
                    error_msg=f"Clip timed out after {clip_timeout_s:.1f}s",
                )
                err_cnt += 1
                completed_tasks += 1
                if completed_tasks % 20 == 0 or completed_tasks == total_tasks:
                    el = time.monotonic() - t_start
                    print(
                        f"[g1_to_roto] [{completed_tasks}/{total_tasks}] ok={ok_cnt} "
                        f"skip={skip_cnt} err={err_cnt} elapsed={el:.1f}s",
                        flush=True,
                    )
                # Replace ONLY the timed-out worker if more tasks remain
                try:
                    next_task = next(task_iter)
                except StopIteration:
                    next_task = None
                if next_task is not None:
                    new_wh = _spawn(slot_id)
                    payload = (json.dumps({"type": "task", "task": next_task.to_dict()}) + "\n").encode("utf-8")
                    now_d = time.monotonic()
                    os.write(new_wh.write_fd, payload)
                    new_wh.task = next_task
                    new_wh.started_at = now_d
                    new_wh.deadline = now_d + float(clip_timeout_s)
                    active[new_wh.read_fd] = new_wh
    finally:
        for wh in list(active.values()):
            _close_worker_handle(wh, kill=True)
        active.clear()

    return ok_cnt, skip_cnt, err_cnt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Retarget ECHO Unitree G1 .npz clips to a target robot via roto SQP."
    )
    ap.add_argument(
        "--robot",
        type=str,
        required=True,
        help="Target robot name (agibot_a3, unitree_h2, unitree_g1, a3_ultra_t3d0) or roto asset directory.",
    )
    ap.add_argument(
        "--g1-targets",
        type=Path,
        default=None,
        help="Path to g1_targets.npz (auto-resolved from s0_assets/<robot>/roto/g1_targets.npz if omitted).",
    )
    ap.add_argument(
        "--g1-robot",
        type=str,
        default="unitree_g1",
        help="Source G1 roto robot name or asset dir (default: unitree_g1).",
    )
    inp = ap.add_mutually_exclusive_group(required=False)
    inp.add_argument("--catalog", type=Path, help="ECHO dataset_catalog.csv path.")
    inp.add_argument("--split-json", type=Path, help="Split JSON path (train.json / heldout.json).")
    inp.add_argument("--input-file", type=Path, help="Single ECHO G1 .npz file.")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root directory of ECHO G1 motion files (required for --catalog / --split-json).",
    )
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for retargeted .npz files.")
    ap.add_argument("--workers", type=int, default=1, help="Number of worker processes (default: 1).")
    ap.add_argument("--shard-id", type=int, default=0, help="0-based shard index (default: 0).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards (default: 1).")
    ap.add_argument(
        "--subsets",
        type=str,
        default=None,
        help="Optional comma-separated subset filter (e.g. lafan1,100style,bones_seed).",
    )
    ap.add_argument(
        "--max-chunk-frames",
        type=int,
        default=1500,
        help="Clips longer than this many source frames are chunked (default: 1500).",
    )
    ap.add_argument(
        "--chunk-frames",
        type=int,
        default=1000,
        help="Target source frames per chunk for long clips (default: 1000).",
    )
    ap.add_argument(
        "--min-chunk-frames",
        type=int,
        default=DEFAULT_MIN_CHUNK_FRAMES,
        help=f"Merge trailing tails shorter than this into previous chunk (default: {DEFAULT_MIN_CHUNK_FRAMES}).",
    )
    ap.add_argument(
        "--clip-timeout",
        type=float,
        default=DEFAULT_CLIP_TIMEOUT_S,
        help=f"Per-clip timeout in seconds before terminating and replacing worker (default: {DEFAULT_CLIP_TIMEOUT_S}).",
    )
    ap.add_argument("--max-clips", type=int, default=None, help="Limit number of source clips processed.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output .npz files.")
    ap.add_argument(
        "--verify-fk",
        action="store_true",
        help="Verify stored body_pos_w & body_quat_w against MuJoCo FK on every clip (default: first verified clip per worker).",
    )
    # Internal worker-subprocess arguments (hidden from normal usage)
    ap.add_argument("--_worker-in-fd", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-out-fd", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-summary-path", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Internal worker subprocess mode
    if args._worker_in_fd is not None or args._worker_out_fd is not None:
        if args._worker_in_fd is None or args._worker_out_fd is None or args._worker_summary_path is None:
            raise SystemExit("ERROR: internal worker flags incomplete")
        roto_robot, gt_path = resolve_robot_and_targets(args.robot, args.g1_targets)
        return _run_worker_subprocess(
            in_fd=int(args._worker_in_fd),
            out_fd=int(args._worker_out_fd),
            roto_robot=roto_robot,
            g1_targets_path=str(gt_path),
            g1_robot=args.g1_robot,
            output_dir_str=str(args.output_dir.expanduser().resolve()),
            summary_path_str=str(args._worker_summary_path.expanduser().resolve()),
            max_chunk_frames=int(args.max_chunk_frames),
            chunk_frames=int(args.chunk_frames),
            min_chunk_frames=int(args.min_chunk_frames),
            overwrite=bool(args.overwrite),
            verify_fk_always=bool(args.verify_fk),
        )

    if args.catalog is None and args.split_json is None and args.input_file is None:
        raise SystemExit("ERROR: one of --catalog, --split-json, or --input-file is required")
    if args.num_shards < 1:
        raise SystemExit("ERROR: --num-shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit(f"ERROR: --shard-id must be in [0, {args.num_shards - 1}]")
    if args.chunk_frames < 30:
        raise SystemExit("ERROR: --chunk-frames must be >= 30")
    if args.min_chunk_frames < 1:
        raise SystemExit("ERROR: --min-chunk-frames must be >= 1")
    if not (math.isfinite(float(args.clip_timeout)) and float(args.clip_timeout) > 0.0):
        raise SystemExit("ERROR: --clip-timeout must be a finite value > 0")

    roto_robot, gt_path = resolve_robot_and_targets(args.robot, args.g1_targets)

    # Validate g1_targets.npz against target roto.Robot BEFORE solving any clip!
    tgt_robot = load_robot(roto_robot)
    with np.load(gt_path) as z_gt:
        gt_fields = {k: z_gt[k] for k in z_gt.files}
    binding_sha256 = validate_g1_targets(gt_fields, tgt_robot)
    robot_id = canonical_robot_id(roto_robot, tgt_robot)

    subsets_filter = (
        {s.strip() for s in args.subsets.split(",") if s.strip()} if args.subsets else None
    )

    all_tasks = collect_clip_tasks(
        catalog=args.catalog,
        split_json=args.split_json,
        input_file=args.input_file,
        data_root=args.data_root,
        subsets_filter=subsets_filter,
        max_chunk_frames=int(args.max_chunk_frames),
        chunk_frames=int(args.chunk_frames),
        min_chunk_frames=int(args.min_chunk_frames),
    )
    # Deterministic modulo/round-robin sharding after descending length sort
    shard_tasks = [t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_id]
    if args.max_clips is not None and args.max_clips > 0:
        shard_tasks = shard_tasks[: args.max_clips]

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"summary_shard_{args.shard_id:03d}_of_{args.num_shards:03d}.jsonl"

    workers = max(1, int(args.workers))
    print(
        f"[g1_to_roto] robot={roto_robot} g1_targets={gt_path.name} sha={binding_sha256[:12]} "
        f"shard={args.shard_id}/{args.num_shards} clips={len(shard_tasks)}/{len(all_tasks)} "
        f"workers={workers} timeout={float(args.clip_timeout):.1f}s -> {out_dir}",
        flush=True,
    )

    ok_cnt, skip_cnt, err_cnt = _run_supervised_workers(
        shard_tasks,
        workers=workers,
        clip_timeout_s=float(args.clip_timeout),
        roto_robot=roto_robot,
        g1_targets_path=gt_path,
        g1_robot=args.g1_robot,
        robot_id=robot_id,
        binding_sha256=binding_sha256,
        output_dir=out_dir,
        summary_path=summary_path,
        max_chunk_frames=int(args.max_chunk_frames),
        chunk_frames=int(args.chunk_frames),
        min_chunk_frames=int(args.min_chunk_frames),
        overwrite=bool(args.overwrite),
        verify_fk=bool(args.verify_fk),
    )

    print(
        f"[g1_to_roto] DONE shard={args.shard_id}/{args.num_shards} "
        f"ok={ok_cnt} skipped={skip_cnt} errors={err_cnt} summary={summary_path}",
        flush=True,
    )
    return 1 if err_cnt > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
