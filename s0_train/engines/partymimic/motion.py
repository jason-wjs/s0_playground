"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies.

Supports:
- Lossless pure-float32 compact storage (``COMPACT_FRAMES`` / ``PM_COMPACT_MOTION=0|1``):
  stores only primary states ``root_p (N,3) fp32``, ``root_quat (N,4) fp32``, ``q (N,J) fp32``,
  ``clip_id (N,) int32``, ``frame_bin (N,) int32``, ``ref_contact (N,F) uint8``, and per-clip
  ``ref_floor (C,F) fp32`` (~154 B/frame for 29-DoF ≈ 34.0 GB at 2.21e8 frames), computing
  ``root_R``, ``root_v``, ``root_w``, ``qd``, ``root_v_local``, ``root_w_local``, ``root_gz``,
  ``ref_contact``, and ``ref_floor`` on-the-fly with exact central-difference parity.
- Zero-copy direct loaders for ECHO G1 (IsaacLab BFS -> MuJoCo DFS remapping), raw ``roto``
  (``qpos`` + ``joint_names`` subsetting, e.g. 31 -> 29 on AgiBot A3), and packed ``s0_npz``.
- JSON manifest & split loading (``MotionLib.from_manifest``) with parallel disk I/O and
  streaming flat-binary disk caching (``--motion_cache`` / auto-cache).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Callable, Sequence
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from . import terrain
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, so3_exp, so3_log, yaw_mat

if TYPE_CHECKING:
    from .kinematics import Kinematics
    from .robot import MotionArrays, RobotSpec

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
LAZY_FK_FRAMES = 20_000_000  # above this many frames the tracked-body states are not stored (PM_LAZY_FK=0/1 forces)
COMPACT_FRAMES = 10_000_000  # above this many frames use lossless pure-fp32 compact storage (PM_COMPACT_MOTION=0/1 forces)

CACHE_VERSION = 2
AUTO_CACHE_MIN_CLIPS = 1000
LOAD_BATCH_CLIPS = 4096
CACHE_READ_CHUNK_FRAMES = 524_288

GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)

# --interface: what the policy is told about the reference. "joint": root motion + joint positions / velocities per goal
# frame (GOAL_Q_OFFSET layout). "sparse5": poses of five keypoints per goal frame in the reference's own current pelvis
# heading frame, pelvis position + 6D (9), head 6D (6), then left wrist, right wrist, left ankle, right ankle position
# + 6D (9 each); no joint or velocity channel.
INTERFACES = ("joint", "sparse5")
SPARSE5_FRAME = 9 + 6 + 4 * 9
# sparse5 observation block (mdp.MDP.kp_err): wrist / ankle position (4 x 3) and orientation (4 x 3, so3_log) errors and
# the head orientation error (3) of the robot against reference frame f, both relative to their own pelvis heading frame
SPARSE5_ERR = 4 * 3 + 4 * 3 + 3
# --obs_err (joint interface only): "kp" adds sparse5's keypoint-error block for the decoder
OBS_ERRS = ("none", "kp")
# --global_err (sparse5 only): "anchor" appends Anchor-style global root/velocity/4-limb error + loc validity/age
GLOBAL_ERR_MODES = ("none", "anchor")
GLOBAL_ERR_DIM = 3 + 3 + 4 * 3 + 1 + 1  # 20: e_root(3), v_root(3), e_kp_global(12), loc_valid(1), loc_age_norm(1)

# Exact IsaacLab BFS 29-DoF joint order used by ECHO G1 `.npz` exports
ECHO_G1_ISAACLAB_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

_G1_NAMES = frozenset(("unitree_g1", "g1", "g1mj", "unitree_g1_plus", "g1_plus", "g1p", "g1_pl"))


def sample_sparse5_edits(
    batch: int, device: torch.device, pos_std: float, ori_std: float, clean_ankle_targets: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Keep the full draws and wrist/torso edits when ablating only ankle target noise."""
    dp = dR = None
    if pos_std > 0.0:
        dp = torch.randn(batch, 4, 3, device=device) * pos_std  # wrists, ankles
        if clean_ankle_targets in ("position", "both"):
            dp[:, 2:] = 0.
    if ori_std > 0.0:
        angles = torch.randn(batch, 5, 3, device=device) * ori_std  # torso, wrists, ankles
        if clean_ankle_targets in ("orientation", "both"):
            angles[:, 3:] = 0.
        dR = so3_exp(angles)
    return dp, dR


def sparse5_bodies(tracked: tuple[str, ...], explicit: tuple[str, ...] | None = None) -> list[int]:
    """Tracked-body indices of (pelvis, torso/head, left wrist, right wrist, left ankle, right ankle)."""
    if explicit is not None:
        assert len(explicit) == 6, f"Expected 6 sparse5 bodies, got {explicit}"
        return [tracked.index(n) for n in explicit]
    head = next(n for n in ("waist_yaw_link", "torso_link", "torso_Link") if n in tracked)
    wrist = [n for n in tracked if "_wrist_" in n]
    ankle = [n for n in tracked if "_ankle_" in n]
    names = [
        tracked[0],
        head,
        *(next(n for n in wrist if n.startswith(s)) for s in ("left", "right")),
        *(next(n for n in ankle if n.startswith(s)) for s in ("left", "right")),
    ]
    return [tracked.index(n) for n in names]


# ---------------------------------------------------------------------------
# Direct multi-format clip loaders (ECHO G1, roto, s0_npz) & manifest parser
# ---------------------------------------------------------------------------


def _reorder_joints_np(
    joint_pos: np.ndarray,
    src_names: Sequence[str],
    dst_names: Sequence[str],
) -> np.ndarray:
    """Reorder ``(T, J_src)`` joint positions from ``src_names`` into ``dst_names`` order."""
    src_tuple = tuple(str(x) for x in src_names)
    dst_tuple = tuple(str(x) for x in dst_names)
    if src_tuple == dst_tuple:
        return np.asarray(joint_pos, dtype=np.float32)
    src_map = {n: i for i, n in enumerate(src_tuple)}
    missing = [n for n in dst_tuple if n not in src_map]
    if missing:
        raise KeyError(f"Cannot remap joints into target order; missing from source: {missing}")
    idx = [src_map[n] for n in dst_tuple]
    return np.ascontiguousarray(joint_pos[:, idx], dtype=np.float32)


_G1_FK_LOCK = threading.Lock()
_G1_FK_MODEL_CACHE: tuple[Any, list[int]] | None = None
_G1_FK_TLS = threading.local()


def _get_g1_fk_model() -> tuple[Any, list[int], Any] | None:
    """Return thread-safe ``(mj_model, qpos_adrs, mj_data)`` for G1 BFS-vs-DFS verification."""
    global _G1_FK_MODEL_CACHE
    try:
        import mujoco
        from s0_assets.registry import get_robot_spec
    except Exception:
        return None

    if _G1_FK_MODEL_CACHE is None:
        with _G1_FK_LOCK:
            if _G1_FK_MODEL_CACHE is None:
                try:
                    spec = get_robot_spec("unitree_g1")
                    m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
                    adrs = [
                        int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)])
                        for j in spec.joint_names
                    ]
                    _G1_FK_MODEL_CACHE = (m, adrs)
                except Exception:
                    return None
    m, adrs = _G1_FK_MODEL_CACHE
    data = getattr(_G1_FK_TLS, "g1_data", None)
    if data is None:
        import mujoco

        data = mujoco.MjData(m)
        _G1_FK_TLS.g1_data = data
    return m, adrs, data


def _verify_echo_g1_bfs_vs_dfs(
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    joint_pos: np.ndarray,
    robot_joint_names: Sequence[str] | None,
) -> bool:
    """Verify whether an unnamed G1 `.npz` stores joints in IsaacLab BFS order vs MuJoCo DFS order.

    Compares FK body-position clouds under both BFS->DFS and identity (DFS) mappings against
    stored ``body_pos_w`` on the highest-deflection sample frame. Returns True ONLY when BFS
    clearly matches stored ``body_pos_w`` (< 2 cm error and < 0.5x DFS error), ensuring legacy
    DFS clips or synthetic/unverified clips are never silently permuted.
    """
    bp = np.asarray(body_pos_w, dtype=np.float64)
    bq = np.asarray(body_quat_w, dtype=np.float64)
    jp = np.asarray(joint_pos, dtype=np.float32)
    if bp.ndim != 3 or bp.shape[0] == 0 or bp.shape[1] < 2 or bq.ndim != 3 or jp.ndim != 2:
        return False

    norms = np.linalg.norm(jp, axis=-1)
    t = int(np.argmax(norms))
    if float(norms[t]) < 1e-4:
        return False

    fk_res = _get_g1_fk_model()
    if fk_res is None:
        return False
    m, adrs, data = fk_res

    import mujoco
    from s0_assets.registry import get_robot_spec

    dst_names = tuple(robot_joint_names) if robot_joint_names is not None else get_robot_spec("unitree_g1").joint_names
    j_raw = jp[t]
    j_from_bfs = _reorder_joints_np(j_raw[None, :], ECHO_G1_ISAACLAB_JOINTS, dst_names)[0]
    j_as_dfs = j_raw

    root_p = bp[t, 0]
    root_q = bq[t, 0]
    qnorm = float(np.linalg.norm(root_q))
    if not np.isfinite(qnorm) or qnorm < 1e-6:
        return False
    root_q = root_q / qnorm

    def _fk_cloud(j_vec: np.ndarray) -> np.ndarray:
        data.qpos[0:3] = root_p
        data.qpos[3:7] = root_q
        for idx_j, adr in enumerate(adrs):
            data.qpos[adr] = float(j_vec[idx_j])
        mujoco.mj_kinematics(m, data)
        return data.xpos[1:].copy()

    def _directed_err(fk_pts: np.ndarray, ref_pts: np.ndarray) -> float:
        d = np.linalg.norm(ref_pts[:, None, :] - fk_pts[None, :, :], axis=-1)
        return float(d.min(axis=1).mean())

    ref_pts = bp[t]
    err_bfs = _directed_err(_fk_cloud(j_from_bfs), ref_pts)
    err_dfs = _directed_err(_fk_cloud(j_as_dfs), ref_pts)
    return bool(np.isfinite(err_bfs) and err_bfs < 0.02 and err_bfs < 0.5 * err_dfs)


def load_clip_arrays(
    path: str,
    *,
    robot_joint_names: Sequence[str] | None = None,
    robot_name: str | None = None,
    fmt: str | None = None,
    fallback_loader: Callable[[str], MotionArrays] | None = None,
) -> MotionArrays:
    """Load ``(root_p, root_quat_wxyz, joint_pos, fps)`` from ECHO G1, roto, s0_npz, or fallback formats."""
    if not path.endswith(".npz"):
        if fallback_loader is not None:
            return fallback_loader(path)
        raw = np.loadtxt(path, delimiter=",")
        if raw.ndim == 1:
            raw = raw[None, :]
        p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:]
        quat = np.concatenate((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
        return p.astype(np.float32), quat.astype(np.float32), j.astype(np.float32), 30.0

    with np.load(path, allow_pickle=True) as d:
        files = set(d.files)
        eff_fmt = (fmt or "").strip().lower()
        if not eff_fmt or eff_fmt == "auto":
            if "qpos" in files and "joint_pos" not in files:
                eff_fmt = "roto_npz"
            elif "joint_names" in files:
                eff_fmt = "s0_npz"
            elif (
                "joint_pos" in files
                and "body_pos_w" in files
                and "body_quat_w" in files
                and "qpos" not in files
                and "root_pos" not in files
                and "sparse5_pos_w" not in files
                and "body_names" not in files
                and d["joint_pos"].shape[-1] == len(ECHO_G1_ISAACLAB_JOINTS)
                and (robot_name is None or robot_name in _G1_NAMES)
                and (robot_joint_names is None or set(robot_joint_names) == set(ECHO_G1_ISAACLAB_JOINTS))
                and _verify_echo_g1_bfs_vs_dfs(d["body_pos_w"], d["body_quat_w"], d["joint_pos"], robot_joint_names)
            ):
                eff_fmt = "echo_g1"
            else:
                eff_fmt = "s0_npz"

        if eff_fmt == "roto_npz":
            qpos = np.asarray(d["qpos"], dtype=np.float32)
            if qpos.ndim != 2 or qpos.shape[1] < 8:
                raise ValueError(f"Invalid roto qpos shape {qpos.shape} in {path}")
            p = qpos[:, 0:3]
            quat = qpos[:, 3:7]
            hinges = qpos[:, 7:]
            if robot_joint_names is not None:
                if "joint_names" in files:
                    src_names = [str(x) for x in np.asarray(d["joint_names"]).tolist()]
                    if len(src_names) == hinges.shape[1] + 1:
                        src_hinges = src_names[1:]  # drop leading floating/free root joint
                    elif len(src_names) == hinges.shape[1]:
                        src_hinges = src_names
                    else:
                        raise ValueError(
                            f"roto joint_names len {len(src_names)} != hinges dim {hinges.shape[1]} in {path}"
                        )
                    j = _reorder_joints_np(hinges, src_hinges, robot_joint_names)
                elif hinges.shape[1] == len(robot_joint_names):
                    j = hinges
                else:
                    raise ValueError(
                        f"roto hinges dim {hinges.shape[1]} != robot num_joints {len(robot_joint_names)} in {path}"
                    )
            else:
                j = hinges
            fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 30.0
            return p, quat, j, fps

        if eff_fmt == "echo_g1":
            if "body_pos_w" in files and "body_quat_w" in files:
                p = np.asarray(d["body_pos_w"][:, 0], dtype=np.float32)
                quat = np.asarray(d["body_quat_w"][:, 0], dtype=np.float32)
            elif "root_pos" in files and "root_quat" in files:
                p = np.asarray(d["root_pos"], dtype=np.float32)
                quat = np.asarray(d["root_quat"], dtype=np.float32)
            else:
                raise KeyError(f"ECHO G1 clip {path} missing body_pos_w/body_quat_w")
            j = np.asarray(d["joint_pos"], dtype=np.float32)
            if robot_joint_names is not None:
                if "joint_names" in files:
                    src_names = [str(x) for x in np.asarray(d["joint_names"]).tolist()]
                    j = _reorder_joints_np(j, src_names, robot_joint_names)
                else:
                    j = _reorder_joints_np(j, ECHO_G1_ISAACLAB_JOINTS, robot_joint_names)
            fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 50.0
            return p, quat, j, fps

        # Default: s0_npz (packed or raw s0 clip)
        if "root_pos" in files and "root_quat" in files:
            p = np.asarray(d["root_pos"], dtype=np.float32)
            quat = np.asarray(d["root_quat"], dtype=np.float32)
        elif "body_pos_w" in files and "body_quat_w" in files:
            p = np.asarray(d["body_pos_w"][:, 0], dtype=np.float32)
            quat = np.asarray(d["body_quat_w"][:, 0], dtype=np.float32)
        else:
            raise KeyError(f"NPZ clip {path} missing root_pos/root_quat or body_pos_w/body_quat_w")
        j = np.asarray(d["joint_pos"], dtype=np.float32)
        if "joint_names" in files and robot_joint_names is not None:
            src_names = [str(x) for x in np.asarray(d["joint_names"]).tolist()]
            j = _reorder_joints_np(j, src_names, robot_joint_names)
        fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 50.0
        return p, quat, j, fps


def make_clip_loader(robot: RobotSpec, fmt: str | None = None) -> Callable[[str], MotionArrays]:
    """Build a clip loader bound to ``robot`` supporting ECHO G1, roto, s0_npz, and robot fallback."""
    joint_names = tuple(robot.joint_names)
    robot_name = robot.name
    fallback = robot.load_motion

    def _load(path: str) -> MotionArrays:
        return load_clip_arrays(
            path,
            robot_joint_names=joint_names,
            robot_name=robot_name,
            fmt=fmt,
            fallback_loader=fallback,
        )

    return _load


def _resolve_clip_path(raw_path: str, data_root: Path | None, manifest_dir: Path) -> str:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return str(p)
    if data_root is not None:
        cand = data_root / p
        if cand.exists():
            return str(cand.resolve())
    cand2 = manifest_dir / p
    if cand2.exists():
        return str(cand2.resolve())
    return str((data_root / p) if data_root is not None else cand2)


_TRAIN_SPLIT_ALIASES = frozenset(("train", "training"))
_DEV_SPLIT_ALIASES = frozenset(("dev", "val", "validation"))
_HELDOUT_SPLIT_ALIASES = frozenset(("heldout", "held_out", "test"))
_EVAL_SPLIT_ALIASES = frozenset(("eval",)) | _DEV_SPLIT_ALIASES | _HELDOUT_SPLIT_ALIASES
_MANIFEST_META_KEYS = frozenset(("version", "robot", "split", "data_root", "root", "base_dir", "counts", "format"))


def _canonical_split(name: str) -> str:
    s = name.strip().lower()
    if s in _TRAIN_SPLIT_ALIASES:
        return "train"
    if s in _EVAL_SPLIT_ALIASES:
        return "eval"
    return s


def _splits_compatible(declared: str, requested: str) -> bool:
    d = declared.strip().lower()
    r = requested.strip().lower()
    if _canonical_split(d) != _canonical_split(r):
        return False
    if r in _DEV_SPLIT_ALIASES and d in _HELDOUT_SPLIT_ALIASES:
        return False
    if r in _HELDOUT_SPLIT_ALIASES and d in _DEV_SPLIT_ALIASES:
        return False
    return True


def parse_manifest(
    manifest_path: str | Path,
    *,
    split: str | None = None,
    data_root: str | Path | None = None,
    extra_dirs: Sequence[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Parse a JSON motion manifest or split file into normalized clip entry dicts.

    Supports:
    - ``{"clips": [{"path"|"motion": ..., "format": ..., "subset": ..., "weight": ..., "sha256": ...}, ...]}``
    - ``s0_data.retarget.splits`` ``train.json`` / ``heldout.json`` (with ``"motion"`` key + external ``data_root``)
    - Split JSONs with ``train`` / ``eval`` / ``heldout`` / ``test`` / ``val`` keys (list of entries,
      ``{"clips": [...]}``, or ``{"subsets": {"lafan1": [...]}}``) + ``data_root`` + split-scoped ``extra_dirs``
    - Accepted-list ``manifest.json`` (``{"accepted": [{"output_file": ...}, ...]}``)

    Strict split & ``extra_dirs`` scoping:
    - If the manifest declares a top-level ``"split"`` that conflicts with the requested ``split``
      (e.g. manifest says ``"train"`` and caller asks for ``"eval"`` / ``"heldout"``), raises ``ValueError``.
    - Top-level list ``"extra_dirs"`` applies ONLY to training splits (never leaks into ``eval``/``heldout``);
      eval extra directories must be explicitly scoped via ``"eval_extra_dirs"`` / ``"extra_dirs_eval"`` /
      ``{"extra_dirs": {"eval": [...]}}`` or under the eval split object itself.
    """
    mpath = Path(manifest_path).expanduser().resolve()
    manifest_dir = mpath.parent
    raw = json.loads(mpath.read_text(encoding="utf-8"))

    declared_split: str | None = None
    if isinstance(raw, dict) and raw.get("split") is not None and str(raw.get("split")).strip():
        declared_split = str(raw["split"]).strip()
        if split is not None and not _splits_compatible(declared_split, split):
            raise ValueError(
                f"Manifest {mpath} declares split={declared_split!r}, cannot load requested split={split!r}"
            )

    data_root_val = data_root or (raw.get("data_root") or raw.get("root") or raw.get("base_dir") if isinstance(raw, dict) else None)
    if data_root_val:
        dr = Path(str(data_root_val)).expanduser()
        resolved_root: Path | None = dr if dr.is_absolute() else (manifest_dir / dr).resolve()
    else:
        resolved_root = None

    default_fmt = (raw.get("format") or "auto") if isinstance(raw, dict) else "auto"
    eff_split = (
        _canonical_split(split)
        if split is not None
        else (_canonical_split(declared_split) if declared_split is not None else "train")
    )

    split_local_extra_dirs: list[str | Path] = []

    def _checked_subsets(mapping: dict[Any, Any], *, require_all_lists: bool) -> dict[str, list[Any]]:
        bad_meta = [str(sk) for sk, sv in mapping.items() if sk in _MANIFEST_META_KEYS and (require_all_lists or isinstance(sv, list))]
        if bad_meta:
            raise ValueError(f"Reserved metadata key(s) {bad_meta} cannot hold clip lists in {mpath}")
        if require_all_lists:
            return {str(sk): list(sv) for sk, sv in mapping.items()}
        return {str(sk): list(sv) for sk, sv in mapping.items() if isinstance(sv, list)}

    def _select_container(obj: Any) -> tuple[list[Any], dict[str, list[Any]] | None]:
        if isinstance(obj, list):
            return obj, None
        if not isinstance(obj, dict):
            raise ValueError(f"Unsupported manifest structure in {mpath}: {type(obj).__name__}")
        if split is not None:
            req_l = split.strip().lower()
            req_canon = _canonical_split(split)
            cand_keys = [split]
            if req_l in _DEV_SPLIT_ALIASES:
                cand_keys.extend(["dev", "val", "validation"])
                if "train" not in obj or (declared_split is not None and _splits_compatible(declared_split, split)):
                    cand_keys.append("clips")
            elif req_l in _HELDOUT_SPLIT_ALIASES:
                cand_keys.extend(["heldout", "held_out", "test"])
                if "train" not in obj or (declared_split is not None and _splits_compatible(declared_split, split)):
                    cand_keys.append("clips")
            elif req_canon == "eval":
                cand_keys.extend(["eval", "heldout", "held_out", "test", "val", "validation", "dev"])
                # Only allow top-level "clips" fallback when this manifest is not a multi-split file with "train"
                if "train" not in obj or (declared_split is not None and _canonical_split(declared_split) == "eval"):
                    cand_keys.append("clips")
            elif req_canon == "train":
                cand_keys.extend(["train", "training", "clips", "accepted"])
            seen_keys: set[str] = set()
            for k in cand_keys:
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                if k in obj:
                    sub = obj[k]
                    if isinstance(sub, dict):
                        if sub.get("extra_dirs"):
                            split_local_extra_dirs.extend(list(sub["extra_dirs"]))
                        if "clips" in sub:
                            return list(sub["clips"]), None
                        if "subsets" in sub and isinstance(sub["subsets"], dict):
                            return [], _checked_subsets(sub["subsets"], require_all_lists=True)
                        # mapping subset -> list of clips (forbid smuggling clips under reserved metadata keys)
                        return [], _checked_subsets(sub, require_all_lists=False)
                    if isinstance(sub, list):
                        return sub, None
            raise KeyError(f"Split {split!r} not found in manifest {mpath} (keys={list(obj.keys())})")
        if "clips" in obj and isinstance(obj["clips"], list):
            return obj["clips"], None
        if "accepted" in obj and isinstance(obj["accepted"], list):
            return obj["accepted"], None
        if "train" in obj:
            sub = obj["train"]
            if isinstance(sub, list):
                return sub, None
            if isinstance(sub, dict):
                if sub.get("extra_dirs"):
                    split_local_extra_dirs.extend(list(sub["extra_dirs"]))
                if "clips" in sub:
                    return list(sub["clips"]), None
                if "subsets" in sub:
                    return [], _checked_subsets(sub["subsets"], require_all_lists=True)
        if "subsets" in obj and isinstance(obj["subsets"], dict):
            return [], _checked_subsets(obj["subsets"], require_all_lists=True)
        raise KeyError(f"Manifest {mpath} missing 'clips', 'accepted', 'train', or 'subsets' key.")

    items, subset_map = _select_container(raw)

    # Collect split-scoped extra_dirs so training synthetic dirs NEVER leak into eval/heldout
    raw_extra_dirs: list[str | Path] = list(split_local_extra_dirs)
    if isinstance(raw, dict):
        top_ed = raw.get("extra_dirs")
        if isinstance(top_ed, dict):
            for dk in (split, eff_split):
                if dk and top_ed.get(dk):
                    raw_extra_dirs.extend(list(top_ed[dk]))
                    break
        elif isinstance(top_ed, (list, tuple)) and eff_split == "train":
            raw_extra_dirs.extend(list(top_ed))

        if eff_split == "train":
            for ek in ("extra_dirs_train", "train_extra_dirs"):
                if raw.get(ek):
                    raw_extra_dirs.extend(list(raw[ek]))
        elif eff_split == "eval":
            req_l = (split or declared_split or "eval").strip().lower()
            if req_l in _DEV_SPLIT_ALIASES:
                eval_extra_keys = (
                    "dev_extra_dirs",
                    "extra_dirs_dev",
                    "val_extra_dirs",
                    "extra_dirs_val",
                    "eval_extra_dirs",
                    "extra_dirs_eval",
                )
            elif req_l in _HELDOUT_SPLIT_ALIASES:
                eval_extra_keys = ("heldout_extra_dirs", "extra_dirs_heldout", "eval_extra_dirs", "extra_dirs_eval")
            else:
                eval_extra_keys = ("eval_extra_dirs", "extra_dirs_eval", "heldout_extra_dirs", "extra_dirs_heldout")
            for ek in eval_extra_keys:
                if raw.get(ek):
                    raw_extra_dirs.extend(list(raw[ek]))
        else:
            for ek in (f"extra_dirs_{eff_split}", f"{eff_split}_extra_dirs"):
                if raw.get(ek):
                    raw_extra_dirs.extend(list(raw[ek]))
    if extra_dirs:
        raw_extra_dirs.extend(extra_dirs)

    entries: list[dict[str, Any]] = []

    def _add_item(item: Any, fallback_subset: str = "") -> None:
        if isinstance(item, str):
            resolved = _resolve_clip_path(item, resolved_root, manifest_dir)
            subset = fallback_subset or Path(resolved).parent.name
            entries.append(
                {
                    "path": resolved,
                    "format": default_fmt,
                    "subset": subset,
                    "weight": 1.0,
                    "name": os.path.splitext(os.path.basename(resolved))[0],
                    "sha256": None,
                }
            )
            return
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported clip entry type {type(item).__name__} in {mpath}")
        raw_p = item.get("path") or item.get("motion") or item.get("rel_path") or item.get("file") or item.get("output_file")
        if not raw_p:
            raise KeyError(f"Manifest clip entry missing 'path'/'motion' in {mpath}: {item}")
        resolved = _resolve_clip_path(str(raw_p), resolved_root, manifest_dir)
        subset = str(item.get("subset") or item.get("clip_source") or fallback_subset or Path(resolved).parent.name)
        fmt = str(item.get("format") or default_fmt)
        weight = float(item.get("weight", 1.0))
        name = str(item.get("name") or os.path.splitext(os.path.basename(resolved))[0])
        sha = item.get("sha256")
        rec: dict[str, Any] = {
            "path": resolved,
            "format": fmt,
            "subset": subset,
            "weight": weight,
            "name": name,
            "sha256": str(sha) if sha else None,
        }
        for ancestry_key in ("source_capture", "capture_id", "source_group", "source_motion"):
            val = item.get(ancestry_key)
            if val is not None and str(val).strip():
                rec[ancestry_key] = str(val)
        entries.append(rec)

    if subset_map is not None:
        for sname, sclips in subset_map.items():
            for it in sclips:
                _add_item(it, fallback_subset=sname)
    else:
        for it in items:
            _add_item(it)

    for ed in raw_extra_dirs:
        ed_path = Path(str(ed)).expanduser()
        if not ed_path.is_absolute():
            ed_path = (resolved_root / ed_path) if (resolved_root is not None and (resolved_root / ed_path).exists()) else (manifest_dir / ed_path)
        ed_path = ed_path.resolve()
        if not ed_path.exists():
            continue
        # If extra_dir is an agent_synth 2.0 root with split manifests, load ONLY the matching split (no heldout leak!)
        split_man_name = "train_synth_manifest.json" if eff_split == "train" else "heldout_synth_manifest.json"
        split_man = ed_path / split_man_name
        if split_man.is_file():
            for se in parse_manifest(split_man, split=eff_split):
                se["subset"] = "agent_synth"
                entries.append(se)
            continue
        # Otherwise prefer explicit split subdir (<ed>/train or <ed>/heldout) if present
        split_subdir = ed_path / ("train" if eff_split == "train" else "heldout")
        scan_root = split_subdir if split_subdir.is_dir() else ed_path
        found = sorted(scan_root.rglob("*.npz"))
        is_synth_dir = (
            split_subdir.is_dir()
            or ed_path.name.lower() in ("agent_synth", "synth")
            or ed_path.parent.name.lower() in ("agent_synth", "synth")
        )
        sub_name = "agent_synth" if is_synth_dir else ed_path.name
        for fp in found:
            entries.append(
                {
                    "path": str(fp),
                    "format": "auto",
                    "subset": sub_name,
                    "weight": 1.0,
                    "name": fp.stem,
                    "sha256": None,
                }
            )

    if not entries:
        raise ValueError(f"No clips resolved from manifest {mpath} (split={split!r})")
    return entries


# ---------------------------------------------------------------------------
# Fast numpy resampling + streaming flat-binary disk cache
# ---------------------------------------------------------------------------


def _resample_clip_np(
    p: np.ndarray,
    quat: np.ndarray,
    j: np.ndarray,
    src_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a clip to 50 Hz (1 / CONTROL_DT) in pure float32 numpy (GIL-free)."""
    p = np.asarray(p, dtype=np.float32)
    quat = np.asarray(quat, dtype=np.float32)
    j = np.asarray(j, dtype=np.float32)
    T_src = int(p.shape[0])
    if T_src <= 0:
        raise ValueError("Empty motion clip (0 frames)")
    qnorm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(qnorm, np.float32(1e-12))

    if T_src == 1 or abs(float(src_fps) - (1.0 / CONTROL_DT)) < 1e-4:
        return (
            np.ascontiguousarray(p, dtype=np.float32),
            np.ascontiguousarray(quat, dtype=np.float32),
            np.ascontiguousarray(j, dtype=np.float32),
        )

    dur = (T_src - 1) / float(src_fps)
    n = int(np.floor(dur / CONTROL_DT)) + 1
    t = np.arange(n, dtype=np.float32) * np.float32(CONTROL_DT * float(src_fps))
    i0 = np.clip(np.floor(t).astype(np.int64), 0, T_src - 2)
    a = np.clip(t - i0.astype(np.float32), np.float32(0.0), np.float32(1.0))

    p_out = p[i0] * (np.float32(1.0) - a[:, None]) + p[i0 + 1] * a[:, None]
    j_out = j[i0] * (np.float32(1.0) - a[:, None]) + j[i0 + 1] * a[:, None]

    q0, q1 = quat[i0], quat[i0 + 1]
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), np.float32(0.0), np.float32(1.0))
    theta = np.arccos(dot)
    s = np.sin(theta)
    at = a[:, None]
    small = s < np.float32(1e-6)
    safe_s = np.where(small, np.float32(1.0), s + np.float32(1e-12))
    w0 = np.where(small, np.float32(1.0) - at, np.sin((np.float32(1.0) - at) * theta) / safe_s)
    w1 = np.where(small, at, np.sin(at * theta) / safe_s)
    q_out = w0 * q0 + w1 * q1
    q_out = q_out / np.maximum(np.linalg.norm(q_out, axis=-1, keepdims=True), np.float32(1e-12))
    return (
        np.ascontiguousarray(p_out, dtype=np.float32),
        np.ascontiguousarray(q_out, dtype=np.float32),
        np.ascontiguousarray(j_out, dtype=np.float32),
    )


def _stat_token(fp: str) -> str:
    try:
        st = os.stat(fp)
        return f"{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return "missing"


def _cache_fingerprint(
    files: Sequence[str],
    formats: Sequence[str | None],
    robot_name: str | None,
    joint_names: Sequence[str] | None,
    file_hashes: Sequence[str | None] | None = None,
) -> str:
    """Compute a full SHA-256 fingerprint over ALL input files (path, size, mtime_ns or sha256), format, robot, and dt."""
    h = hashlib.sha256()
    h.update(f"v={CACHE_VERSION}|dt={CONTROL_DT}|robot={robot_name}|J={list(joint_names or [])}|n={len(files)}\n".encode())
    hashes = file_hashes if file_hashes is not None else [None] * len(files)
    if len(files) >= 4096:
        from concurrent.futures import ThreadPoolExecutor

        stat_toks = []
        with ThreadPoolExecutor(max_workers=32) as pool:
            for start in range(0, len(files), 4096):
                stat_toks.extend(pool.map(_stat_token, files[start : start + 4096]))
    else:
        stat_toks = [_stat_token(fp) for fp in files]
    for fp, fm, fhash, stat_tok in zip(files, formats, hashes, stat_toks):
        h.update(f"{fp}|{fm or ''}|{stat_tok}|sha256:{fhash or ''}\n".encode())
    return h.hexdigest()


def _try_load_cache_meta(gen_dir: Path, fingerprint: str, *, load_task: bool = False) -> dict[str, Any] | None:
    """Return validated metadata dict if ``gen_dir`` holds a complete, uncorrupted generation matching ``fingerprint``."""
    meta_file = gen_dir / "meta.json"
    if not meta_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("version") != CACHE_VERSION or meta.get("fingerprint") != fingerprint:
            return None
        N = int(meta["num_frames"])
        J = int(meta["num_joints"])
        p_f = gen_dir / "root_p.f32"
        q_f = gen_dir / "root_quat.f32"
        j_f = gen_dir / "q.f32"
        if not (p_f.exists() and q_f.exists() and j_f.exists()):
            return None
        if (
            p_f.stat().st_size != N * 3 * 4
            or q_f.stat().st_size != N * 4 * 4
            or j_f.stat().st_size != N * J * 4
        ):
            return None
        if load_task and meta.get("task_clips"):
            frames = sum(meta["lens"][i] for i in meta["task_clips"])
            if (gen_dir / "r_task.f32").stat().st_size != frames * 6 * 7 * 4:
                return None
        return meta
    except Exception:
        return None


def _resolve_existing_cache_gen(
    cache_dir: Path, fingerprint: str, *, load_task: bool = False
) -> tuple[Path, dict[str, Any]] | None:
    """Locate a valid fingerprint-addressed cache subdirectory under ``cache_dir``."""
    for subdir in (cache_dir / fingerprint[:16], cache_dir / fingerprint):
        meta = _try_load_cache_meta(subdir, fingerprint, load_task=load_task)
        if meta is not None:
            return subdir, meta
    return None


def _num_load_workers(n_files: int) -> int:
    env_w = os.environ.get("PM_LOAD_WORKERS")
    if env_w is not None:
        return max(1, int(env_w))
    if n_files < 64:
        return 1
    return min(32, max(4, os.cpu_count() or 8))


def _load_task(path: str, loader: Callable[[str], MotionArrays], source=None) -> np.ndarray | None:
    if not path.endswith(".npz"):
        return None
    with np.load(path) as data:
        if "r_task_sparse5" not in data.files:
            return None
        task = data["r_task_sparse5"]
    p, _, _, fps = source if source is not None else loader(path)
    if task.shape != (len(p), 6, 7) or task.dtype != np.float32 or not np.isfinite(task).all():
        raise ValueError(f"{path}: expected finite float32 r_task_sparse5 ({len(p)}, 6, 7)")
    if np.any(np.linalg.norm(task[..., 3:], axis=-1) < 1e-6):
        raise ValueError(f"{path}: zero r_task_sparse5 quaternion")
    if abs(fps - 1 / CONTROL_DT) < 1e-4:
        return task
    # Same timestamps and shortest-arc SLERP as the teacher, independently per body.
    poses = [_resample_clip_np(x[:, :3], x[:, 3:], x[:, :0], fps) for x in task.transpose(1, 0, 2)]
    return np.stack([np.concatenate((pos, rot), -1) for pos, rot, _ in poses], axis=1)


def _load_one_resampled(
    path: str,
    loader: Callable[[str], MotionArrays],
    load_task: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    source = loader(path)
    task = _load_task(path, loader, source) if load_task else None
    return (*_resample_clip_np(*source), task)


def _resampled_clips(files, loaders, *, load_task: bool = False):
    workers = _num_load_workers(len(files))
    flags = [load_task] * len(files)
    if workers == 1:
        yield from map(_load_one_resampled, files, loaders, flags)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(files), LOAD_BATCH_CLIPS):
                batch = slice(start, start + LOAD_BATCH_CLIPS)
                yield from pool.map(_load_one_resampled, files[batch], loaders[batch], flags[batch])


def _load_tasks_parallel(
    files: Sequence[str],
    loaders: Sequence[Callable[[str], MotionArrays]],
) -> dict[int, np.ndarray]:
    workers = _num_load_workers(len(files))
    tasks: dict[int, np.ndarray] = {}
    if workers == 1:
        for i, task in enumerate(map(_load_task, files, loaders)):
            if task is not None:
                tasks[i] = task
        return tasks
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(files), LOAD_BATCH_CLIPS):
            batch = slice(start, start + LOAD_BATCH_CLIPS)
            for offset, task in enumerate(pool.map(_load_task, files[batch], loaders[batch])):
                if task is not None:
                    tasks[start + offset] = task
    return tasks


def _stream_build_cache(
    cache_dir: Path,
    fingerprint: str,
    files: Sequence[str],
    loaders: Sequence[Callable[[str], MotionArrays]],
    names: Sequence[str],
    subsets: Sequence[str],
    *,
    load_task: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Stream-load clips into a staging temp dir and atomically publish ``<cache_dir>/<fingerprint[:16]>/``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{fingerprint[:16]}_", dir=str(cache_dir)))

    lens: list[int] = []
    num_joints: int | None = None
    task_clips: list[int] = []
    try:
        with (
            open(tmp_dir / "root_p.f32", "wb") as fp_p,
            open(tmp_dir / "root_quat.f32", "wb") as fp_q,
            open(tmp_dir / "q.f32", "wb") as fp_j,
        ):
            for i, (p_arr, q_arr, j_arr, task) in enumerate(_resampled_clips(files, loaders, load_task=load_task)):
                if num_joints is None:
                    num_joints = int(j_arr.shape[1])
                lens.append(int(p_arr.shape[0]))
                fp_p.write(p_arr.tobytes())
                fp_q.write(q_arr.tobytes())
                fp_j.write(j_arr.tobytes())
                if task is not None:
                    task_clips.append(i)
                    with open(tmp_dir / "r_task.f32", "ab") as stream:
                        task.tofile(stream)

        meta: dict[str, Any] = {
            "version": CACHE_VERSION,
            "fingerprint": fingerprint,
            "num_frames": int(sum(lens)),
            "num_joints": int(num_joints or 0),
            "lens": lens,
            "names": list(names),
            "subsets": list(subsets),
        }
        if load_task:
            meta["task_clips"] = task_clips
        (tmp_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        # Atomically publish the completed staging directory into <cache_dir>/<fingerprint[:16]>/
        gen_dir = cache_dir / fingerprint[:16]
        published_dir: Path | None = None
        try:
            os.rename(tmp_dir, gen_dir)
            published_dir = gen_dir
        except OSError:
            # Concurrent builder may have published gen_dir first, or a stale/colliding dir exists
            existing = _try_load_cache_meta(gen_dir, fingerprint, load_task=load_task)
            if existing is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return gen_dir, existing
            # Check for rare 64-bit prefix collision with a valid different generation
            other_valid = False
            try:
                other_meta = json.loads((gen_dir / "meta.json").read_text(encoding="utf-8"))
                other_valid = other_meta.get("version") == CACHE_VERSION and other_meta.get("fingerprint") != fingerprint
            except Exception:
                other_valid = False
            if other_valid:
                full_dir = cache_dir / fingerprint
                try:
                    os.rename(tmp_dir, full_dir)
                    published_dir = full_dir
                except OSError:
                    existing_full = _try_load_cache_meta(full_dir, fingerprint, load_task=load_task)
                    if existing_full is not None:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        return full_dir, existing_full
                    raise
            else:
                # Stale/corrupted target directory: move aside atomically and replace
                stale = cache_dir / f".stale_{fingerprint[:16]}_{os.getpid()}"
                try:
                    os.rename(gen_dir, stale)
                    shutil.rmtree(stale, ignore_errors=True)
                except OSError:
                    pass
                try:
                    os.rename(tmp_dir, gen_dir)
                    published_dir = gen_dir
                except OSError:
                    existing = _try_load_cache_meta(gen_dir, fingerprint, load_task=load_task)
                    if existing is not None:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        return gen_dir, existing
                    raise

        assert published_dir is not None
        # Atomically update latest marker (informational only; readers always address by fingerprint)
        try:
            marker_tmp = cache_dir / f".latest.json.tmp.{os.getpid()}"
            marker_tmp.write_text(
                json.dumps({"generation": published_dir.name, "fingerprint": fingerprint, "version": CACHE_VERSION}),
                encoding="utf-8",
            )
            os.replace(marker_tmp, cache_dir / "latest.json")
        except OSError:
            pass
        return published_dir, meta
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _read_cache_to_device(
    cache_dir: Path,
    meta: dict[str, Any],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream flat float32 binary cache files directly into pre-allocated device tensors."""
    N = int(meta["num_frames"])
    J = int(meta["num_joints"])
    mm_p = np.memmap(cache_dir / "root_p.f32", dtype=np.float32, mode="r", shape=(N, 3))
    mm_q = np.memmap(cache_dir / "root_quat.f32", dtype=np.float32, mode="r", shape=(N, 4))
    mm_j = np.memmap(cache_dir / "q.f32", dtype=np.float32, mode="r", shape=(N, J))

    root_p = torch.empty((N, 3), dtype=torch.float32, device=device)
    root_quat = torch.empty((N, 4), dtype=torch.float32, device=device)
    q = torch.empty((N, J), dtype=torch.float32, device=device)

    for s in range(0, N, CACHE_READ_CHUNK_FRAMES):
        e = min(s + CACHE_READ_CHUNK_FRAMES, N)
        root_p[s:e].copy_(torch.from_numpy(np.array(mm_p[s:e], copy=True)), non_blocking=True)
        root_quat[s:e].copy_(torch.from_numpy(np.array(mm_q[s:e], copy=True)), non_blocking=True)
        q[s:e].copy_(torch.from_numpy(np.array(mm_j[s:e], copy=True)), non_blocking=True)

    del mm_p, mm_q, mm_j
    return root_p, root_quat, q


def _load_in_memory_to_device(
    files: Sequence[str],
    loaders: Sequence[Callable[[str], MotionArrays]],
    device: str,
    *,
    load_task: bool = False,
):
    """Parallel load + resample into single pre-allocated device tensors without 2x cat spike."""
    clips = list(_resampled_clips(files, loaders, load_task=load_task))
    tasks = {i: clip[3] for i, clip in enumerate(clips) if clip[3] is not None} if load_task else {}
    lens = [int(c[0].shape[0]) for c in clips]
    N = int(sum(lens))
    J = int(clips[0][2].shape[1]) if clips else 0

    root_p = torch.empty((N, 3), dtype=torch.float32, device=device)
    root_quat = torch.empty((N, 4), dtype=torch.float32, device=device)
    q = torch.empty((N, J), dtype=torch.float32, device=device)

    offset = 0
    for idx in range(len(clips)):
        p_arr, q_arr, j_arr, _ = clips[idx]
        clips[idx] = None  # type: ignore[assignment]  # release numpy memory immediately
        n = int(p_arr.shape[0])
        root_p[offset : offset + n].copy_(torch.from_numpy(p_arr), non_blocking=True)
        root_quat[offset : offset + n].copy_(torch.from_numpy(q_arr), non_blocking=True)
        q[offset : offset + n].copy_(torch.from_numpy(j_arr), non_blocking=True)
        offset += n

    return root_p, root_quat, q, lens, tasks


# ---------------------------------------------------------------------------
# Lazy views for compact pure-float32 mode & lazy FK
# ---------------------------------------------------------------------------


class _CompactView:
    """Zero-storage indexed view over derived motion quantities in compact pure-fp32 mode.

    Supports arbitrary tensor indexing ``view[f]`` (hot path inside ``torch.compile`` / CUDA graphs),
    slices ``view[s:e]``, tuple indexing ``view[:, :2]``, and convenience tensor methods for callers
    that inspect small libraries eagerly.
    """

    def __init__(self, lib: MotionLib, kind: str):
        self.lib = lib
        self.kind = kind

    @property
    def device(self) -> torch.device:
        return self.lib.root_p.device

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    @property
    def shape(self) -> tuple[int, ...]:
        N = self.lib.num_frames
        k = self.kind
        if k == "root_R":
            return (N, 3, 3)
        if k in ("root_v", "root_w", "root_v_local", "root_w_local"):
            return (N, 3)
        if k == "qd":
            return (N, int(self.lib.q.shape[-1]))
        if k == "root_gz":
            return (N,)
        if k == "ref_contact":
            return (N, int(self.lib._ref_contact_u8.shape[-1]))
        if k == "ref_floor":
            return (N, int(self.lib._ref_floor_clip.shape[-1]))
        raise ValueError(f"Unknown compact view kind: {k}")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        return self.lib.num_frames

    def _eval(self, f: torch.Tensor) -> torch.Tensor:
        return self.lib._compact_eval(self.kind, f)

    def __getitem__(self, idx: Any) -> torch.Tensor:
        if torch.is_tensor(idx):
            return self._eval(idx)

        dev = self.lib.root_p.device
        if isinstance(idx, tuple):
            first, rest = idx[0], idx[1:]
            if first is Ellipsis:
                val = self._eval(torch.arange(self.lib.num_frames, device=dev, dtype=torch.long))
                return val[(Ellipsis,) + rest]
            if isinstance(first, int):
                f_idx = first if first >= 0 else self.lib.num_frames + first
                val = self._eval(torch.tensor(f_idx, device=dev, dtype=torch.long))
                return val[rest] if rest else val
            if isinstance(first, slice):
                start, stop, step = first.indices(self.lib.num_frames)
                f_t = torch.arange(start, stop, step, device=dev, dtype=torch.long)
                val = self._eval(f_t)
                return val[(slice(None),) + rest] if rest else val
            f_t = first if torch.is_tensor(first) else torch.as_tensor(first, device=dev, dtype=torch.long)
            val = self._eval(f_t)
            return val[(slice(None),) * f_t.ndim + rest] if rest else val

        if isinstance(idx, int):
            f_idx = idx if idx >= 0 else self.lib.num_frames + idx
            return self._eval(torch.tensor(f_idx, device=dev, dtype=torch.long))
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.lib.num_frames)
            return self._eval(torch.arange(start, stop, step, device=dev, dtype=torch.long))
        if idx is Ellipsis:
            return self._eval(torch.arange(self.lib.num_frames, device=dev, dtype=torch.long))
        return self._eval(torch.as_tensor(idx, device=dev, dtype=torch.long))

    def _all(self) -> torch.Tensor:
        return self._eval(torch.arange(self.lib.num_frames, device=self.lib.root_p.device, dtype=torch.long))

    def cpu(self) -> torch.Tensor:
        return self._all().cpu()

    def numpy(self) -> np.ndarray:
        return self._all().detach().cpu().numpy()

    def clone(self) -> torch.Tensor:
        return self._all().clone()

    def float(self) -> torch.Tensor:
        return self._all().float()

    def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._all().to(*args, **kwargs)

    def norm(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._all().norm(*args, **kwargs)

    def abs(self) -> torch.Tensor:
        return self._all().abs()

    def __mul__(self, other: Any) -> torch.Tensor:
        rhs = other._all() if isinstance(other, _CompactView) else other
        return self._all() * rhs

    def __rmul__(self, other: Any) -> torch.Tensor:
        lhs = other._all() if isinstance(other, _CompactView) else other
        return lhs * self._all()


class _LazyBodies:
    """body_p / body_R / body_v / body_w (k = 0..3) of a library without stored body states: indexing with frames
    computes them by forward kinematics (``bodies``); ``sel`` keeps only those tracked bodies (keypoints)."""

    def __init__(self, lib: MotionLib, k: int, sel: torch.Tensor | list[int] | None = None):
        self.lib, self.k, self.sel = lib, k, sel

    def __getitem__(self, f):
        x = self.lib.bodies(f)[self.k]
        if self.sel is None:
            return x
        if torch.is_tensor(self.sel):
            dim = -3 if self.k == 1 else -2
            return x.index_select(dim, self.sel)
        return x[..., self.sel, :] if self.k != 1 else x[..., self.sel, :, :]


class _TaskSparseView:
    """Zero-allocation indexed view over sparse dual-ref sidecar tensors (has_r_task / r_task_pos / r_task_quat)."""

    def __init__(self, lib: MotionLib, kind: str):
        self.lib = lib
        self.kind = kind

    @property
    def device(self) -> torch.device:
        return self.lib.root_p.device

    @property
    def dtype(self) -> torch.dtype:
        return torch.bool if self.kind == "mask" else torch.float32

    @property
    def shape(self) -> tuple[int, ...]:
        N = self.lib.num_frames
        if self.kind == "mask":
            return (N,)
        if self.kind == "pos":
            return (N, 6, 3)
        return (N, 6, 4)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        return self.lib.num_frames

    def _eval_frames(self, f: torch.Tensor) -> torch.Tensor:
        mask, pos, quat = self.lib.task_lookup(f)
        if self.kind == "mask":
            return mask
        if self.kind == "pos":
            return pos
        return quat

    def __getitem__(self, idx: Any) -> torch.Tensor:
        if torch.is_tensor(idx):
            return self._eval_frames(idx)
        if isinstance(idx, int):
            f = idx + self.lib.num_frames if idx < 0 else idx
            return self._eval_frames(torch.tensor(f, dtype=torch.long, device=self.device))
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.lib.num_frames)
            f = torch.arange(start, stop, step, dtype=torch.long, device=self.device)
            return self._eval_frames(f)
        if isinstance(idx, tuple):
            first = idx[0]
            rest = idx[1:]
            if first is Ellipsis:
                f = torch.arange(self.lib.num_frames, dtype=torch.long, device=self.device)
                return self._eval_frames(f)[idx]
            vals = self[first]
            if not rest:
                return vals
            if isinstance(first, int):
                return vals[rest]
            return vals[(slice(None), *rest)]
        raise TypeError(f"Unsupported index type for _TaskSparseView: {type(idx).__name__}")


# ---------------------------------------------------------------------------
# MotionLib
# ---------------------------------------------------------------------------


class MotionLib:
    _cancel_table: torch.Tensor | None = None
    terrain_boxes: torch.Tensor | None = None  # --terrain: (num_clips, terrain.BOXES, terrain.BOX), set_terrain
    interface = "joint"
    obs_err = "none"  # --obs_err: error block of the joint interface (mdp.obs_err_dim)
    kp: list[int] | None = None  # sparse5 / --obs_err kp: tracked-body indices of the keypoints (sparse5_bodies)
    future_pad_prob: float = 0.0  # training-time repeat-pad augmentation probability for future frames
    kp_perturb_pos: float = 0.0  # Stage-2 online 6-DoF keypoint position perturbation std (m)
    kp_perturb_ori: float = 0.0  # Stage-2 online 6-DoF keypoint orientation perturbation std (rad)

    def __init__(
        self,
        files: list[str],
        kin: Kinematics,
        device: str,
        load_motion: Callable[[str], MotionArrays] | Sequence[Callable[[str], MotionArrays]],
        *,
        names: list[str] | None = None,
        subsets: list[str] | None = None,
        weights: list[float] | None = None,
        formats: Sequence[str | None] | None = None,
        file_hashes: Sequence[str | None] | None = None,
        cache_path: str | Path | None = None,
        dual_ref: bool = False,
        robot_name: str | None = None,
        joint_names: Sequence[str] | None = None,
    ):
        assert len(files) > 0, "MotionLib requires at least one motion file"
        self.device = device
        self.kin = kin
        self.joint_names = joint_names
        self.files = list(files)
        self.names = list(names) if names is not None else [os.path.splitext(os.path.basename(f))[0] for f in files]
        self.subsets = list(subsets) if subsets is not None else [Path(f).parent.name for f in files]
        self.clip_weights = torch.tensor(weights, dtype=torch.float32, device=device) if weights is not None else None

        if callable(load_motion):
            loaders: list[Callable[[str], MotionArrays]] = [load_motion] * len(files)
        else:
            loaders = list(load_motion)
            assert len(loaders) == len(files), (len(loaders), len(files))

        fmt_list: list[str | None] = list(formats) if formats is not None else [None] * len(files)

        # Resolve optional atomic, fingerprint-addressed binary cache
        cache_dir = Path(cache_path).expanduser().resolve() if cache_path is not None else None
        self.cache_gen_dir: Path | None = None
        loaded_from_cache = False
        if cache_dir is not None:
            fp = _cache_fingerprint(files, fmt_list, robot_name, joint_names, file_hashes=file_hashes)
            found = _resolve_existing_cache_gen(cache_dir, fp, load_task=dual_ref)
            if found is not None:
                gen_dir, meta = found
                try:
                    self.root_p, self.root_quat, self.q = _read_cache_to_device(gen_dir, meta, device)
                    lens = [int(x) for x in meta["lens"]]
                    self.cache_gen_dir = gen_dir
                    loaded_from_cache = True
                except Exception:
                    loaded_from_cache = False
            if not loaded_from_cache:
                try:
                    gen_dir, meta = _stream_build_cache(
                        cache_dir, fp, files, loaders, self.names, self.subsets, load_task=dual_ref
                    )
                    self.root_p, self.root_quat, self.q = _read_cache_to_device(gen_dir, meta, device)
                    lens = [int(x) for x in meta["lens"]]
                    self.cache_gen_dir = gen_dir
                    loaded_from_cache = True
                except OSError:
                    # Read-only filesystem or quota issue: gracefully fall back to in-memory loading
                    loaded_from_cache = False

        if not loaded_from_cache:
            self.root_p, self.root_quat, self.q, lens, tasks = _load_in_memory_to_device(
                files, loaders, device, load_task=dual_ref
            )
        else:
            tasks: dict[int, np.ndarray] = {}
            if dual_ref:
                if "task_clips" in meta:
                    if meta["task_clips"]:
                        raw = np.memmap(gen_dir / "r_task.f32", dtype=np.float32, mode="c").reshape(-1, 6, 7)
                        offset = 0
                        for i in meta["task_clips"]:
                            tasks[i] = raw[offset : offset + lens[i]]
                            offset += lens[i]
                else:
                    # Pre-sidecar cache or cache built with dual_ref=False: discover optional sidecars on demand
                    # and persist r_task.f32 alongside the teacher cache when writable.
                    tasks = _load_tasks_parallel(files, loaders)
                    task_clips_sorted = sorted(tasks)
                    try:
                        if task_clips_sorted:
                            tmp_task = gen_dir / f".r_task.f32.tmp.{os.getpid()}"
                            with open(tmp_task, "wb") as stream:
                                for i in task_clips_sorted:
                                    np.asarray(tasks[i], dtype=np.float32).tofile(stream)
                            os.replace(tmp_task, gen_dir / "r_task.f32")
                        meta_updated = dict(meta)
                        meta_updated["task_clips"] = task_clips_sorted
                        tmp_meta = gen_dir / f".meta.json.tmp.{os.getpid()}"
                        tmp_meta.write_text(json.dumps(meta_updated), encoding="utf-8")
                        os.replace(tmp_meta, gen_dir / "meta.json")
                    except OSError:
                        pass

        self.num_frames = int(sum(lens))
        self.dual_ref = dual_ref and bool(tasks)
        self._clip_task_offset: torch.Tensor | None = None
        self._r_task_pos_sparse: torch.Tensor | None = None
        self._r_task_quat_sparse: torch.Tensor | None = None
        self.has_r_task: _TaskSparseView | None = None
        self.r_task_pos: _TaskSparseView | None = None
        self.r_task_quat: _TaskSparseView | None = None
        if self.dual_ref:
            task_clip_ids = sorted(tasks)
            total_task_frames = int(sum(lens[i] for i in task_clip_ids))
            clip_off = np.full(len(lens), -1, dtype=np.int32)
            pos_buf = np.zeros((total_task_frames + 1, 6, 3), dtype=np.float32)
            quat_buf = np.zeros((total_task_frames + 1, 6, 4), dtype=np.float32)
            quat_buf[0, :, 0] = 1.0
            cursor = 1
            for i in task_clip_ids:
                n_i = lens[i]
                arr = tasks[i]
                clip_off[i] = cursor
                pos_buf[cursor : cursor + n_i] = arr[..., :3]
                quat_buf[cursor : cursor + n_i] = arr[..., 3:]
                cursor += n_i
            self._clip_task_offset = torch.from_numpy(clip_off).to(device)
            self._r_task_pos_sparse = torch.from_numpy(pos_buf).to(device)
            self._r_task_quat_sparse = torch.from_numpy(quat_buf).to(device)
            self.has_r_task = _TaskSparseView(self, "mask")
            self.r_task_pos = _TaskSparseView(self, "pos")
            self.r_task_quat = _TaskSparseView(self, "quat")
            del pos_buf, quat_buf, clip_off
        del tasks
        compact_env = os.environ.get("PM_COMPACT_MOTION")
        self.compact = (self.num_frames > COMPACT_FRAMES) if compact_env is None else (compact_env == "1")

        # Clip boundaries (computed on CPU in O(C), zero per-clip CUDA syncs)
        lens_np = np.asarray(lens, dtype=np.int64)
        clip_start_np = np.zeros(len(lens), dtype=np.int64)
        if len(lens) > 1:
            np.cumsum(lens_np[:-1], out=clip_start_np[1:])
        self.clip_len = torch.from_numpy(lens_np).to(device)
        self.clip_start = torch.from_numpy(clip_start_np).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)

        # 1 s bins (vectorized on CPU in O(num_bins))
        nb_per_clip = (lens_np + BIN_FRAMES - 1) // BIN_FRAMES
        bin_clip_np = np.repeat(np.arange(len(lens), dtype=np.int64), nb_per_clip)
        cum_nb = np.cumsum(nb_per_clip)
        bin_local = np.arange(int(cum_nb[-1]), dtype=np.int64) - np.repeat(cum_nb - nb_per_clip, nb_per_clip)
        bin_start_np = clip_start_np[bin_clip_np] + bin_local * BIN_FRAMES
        self.bin_clip = torch.from_numpy(bin_clip_np).to(device)
        self.bin_start = torch.from_numpy(bin_start_np).to(device)
        self.num_bins = int(len(bin_start_np))

        # Per-frame clip_id & frame_bin (int32 in compact mode, int64 in eager mode; chunked to avoid peak RAM spikes)
        id_dtype = torch.int32 if self.compact else torch.long
        self.clip_id = torch.empty(self.num_frames, dtype=id_dtype, device=device)
        self.frame_bin = torch.empty(self.num_frames, dtype=id_dtype, device=device)
        chunk = 1_048_576
        for s in range(0, self.num_frames, chunk):
            e = min(s + chunk, self.num_frames)
            fr = torch.arange(s, e, device=device, dtype=torch.long)
            self.clip_id[s:e] = (torch.searchsorted(self.clip_start, fr, right=True) - 1).to(id_dtype)
            self.frame_bin[s:e] = (torch.searchsorted(self.bin_start, fr, right=True) - 1).to(id_dtype)

        # Derived state storage: None in compact mode (computed lazily), eager tensors in standard mode
        self._root_R: torch.Tensor | None = None
        self._root_v: torch.Tensor | None = None
        self._root_w: torch.Tensor | None = None
        self._qd: torch.Tensor | None = None
        self._root_v_local: torch.Tensor | None = None
        self._root_w_local: torch.Tensor | None = None
        self._root_gz: torch.Tensor | None = None

        self._body_p: torch.Tensor | None = None
        self._body_R: torch.Tensor | None = None
        self._body_v: torch.Tensor | None = None
        self._body_w: torch.Tensor | None = None
        self._kp_p: torch.Tensor | None = None
        self._kp_R: torch.Tensor | None = None

        self._has_ref_contact = False
        self._ref_contact: torch.Tensor | None = None
        self._ref_floor: torch.Tensor | None = None
        self._ref_contact_u8: torch.Tensor | None = None
        self._ref_floor_clip: torch.Tensor | None = None
        self.ref_margin: float = 0.015

        if not self.compact:
            with torch.no_grad():
                self._root_R = quat_to_mat(self.root_quat)
                self._root_v = torch.empty_like(self.root_p)
                self._root_w = torch.empty_like(self.root_p)
                self._qd = torch.empty_like(self.q)
                for s_i, n_i in zip(clip_start_np.tolist(), lens):
                    e_i = s_i + n_i
                    self._root_v[s_i:e_i] = _gradient(self.root_p[s_i:e_i], CONTROL_DT)
                    self._qd[s_i:e_i] = _gradient(self.q[s_i:e_i], CONTROL_DT)
                    self._root_w[s_i:e_i] = _rot_gradient(self._root_R[s_i:e_i], CONTROL_DT)
                Rt = self._root_R.transpose(-1, -2)
                self._root_v_local = (Rt @ self._root_v.unsqueeze(-1)).squeeze(-1)
                self._root_w_local = (Rt @ self._root_w.unsqueeze(-1)).squeeze(-1)
                self._root_gz = self._root_R[:, 2, 2]

        lazy_env = os.environ.get("PM_LAZY_FK")
        # tracked-body states take 1.3 KB per frame (G1): compact/large libraries recompute them from root + joints
        if self.compact:
            if lazy_env == "0":
                warnings.warn(
                    "PM_LAZY_FK=0 is incompatible with compact motion mode (would materialize full-library body states); "
                    "forcing lazy_fk=True.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self.lazy_fk = True
        else:
            self.lazy_fk = (self.num_frames > LAZY_FK_FRAMES) if lazy_env is None else (lazy_env == "1")
        if not self.lazy_fk:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    f = torch.arange(s, e, device=device, dtype=torch.long)
                    out = kin.forward(*self.ref_state(f))
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self._body_p, self._body_R, self._body_v, self._body_w = (
                    torch.cat(bp),
                    torch.cat(bR),
                    torch.cat(bv),
                    torch.cat(bw),
                )

    # ---- Compact on-the-fly evaluators (pure PyTorch, torch.compile / CUDA-graph safe) ----

    def _diff_indices(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_l = f.long()
        cid = self.clip_id[f_l].long()
        c_start = self.clip_start[cid]
        c_end = self.clip_end[cid]
        f_prev = torch.maximum(f_l - 1, c_start)
        f_next = torch.minimum(f_l + 1, c_end)
        span = (f_next - f_prev).to(torch.float32)
        dt = torch.where(span > 0, span * CONTROL_DT, torch.ones_like(span))
        return f_prev, f_next, span, dt

    def _compact_root_R(self, f: torch.Tensor) -> torch.Tensor:
        return quat_to_mat(self.root_quat[f.long()])

    def _compact_root_v(self, f: torch.Tensor) -> torch.Tensor:
        f_prev, f_next, _, dt = self._diff_indices(f)
        return (self.root_p[f_next] - self.root_p[f_prev]) / dt.unsqueeze(-1)

    def _compact_qd(self, f: torch.Tensor) -> torch.Tensor:
        f_prev, f_next, _, dt = self._diff_indices(f)
        return (self.q[f_next] - self.q[f_prev]) / dt.unsqueeze(-1)

    def _compact_root_w(self, f: torch.Tensor) -> torch.Tensor:
        f_prev, f_next, span, dt = self._diff_indices(f)
        R_prev = quat_to_mat(self.root_quat[f_prev])
        R_next = quat_to_mat(self.root_quat[f_next])
        w = so3_log(mm3(R_next, R_prev.transpose(-1, -2))) / dt.unsqueeze(-1)
        return torch.where((span > 0).unsqueeze(-1), w, torch.zeros_like(w))

    def _compact_root_gz(self, f: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.root_quat[f.long()], dim=-1)
        x, y = q[..., 1], q[..., 2]
        return 1.0 - 2.0 * (x * x + y * y)

    def _compact_eval(self, kind: str, f: torch.Tensor) -> torch.Tensor:
        if kind == "root_R":
            return self._compact_root_R(f)
        if kind == "root_v":
            return self._compact_root_v(f)
        if kind == "root_w":
            return self._compact_root_w(f)
        if kind == "qd":
            return self._compact_qd(f)
        if kind == "root_v_local":
            Rt = self._compact_root_R(f).transpose(-1, -2)
            return mv3(Rt, self._compact_root_v(f))
        if kind == "root_w_local":
            Rt = self._compact_root_R(f).transpose(-1, -2)
            return mv3(Rt, self._compact_root_w(f))
        if kind == "root_gz":
            return self._compact_root_gz(f)
        if kind == "ref_contact":
            assert self._ref_contact_u8 is not None
            return self._ref_contact_u8[f.long()].float()
        if kind == "ref_floor":
            assert self._ref_floor_clip is not None
            return self._ref_floor_clip[self.clip_id[f.long()].long()]
        raise ValueError(f"Unknown compact view kind: {kind}")

    # ---- Derived attribute properties (auto-rebind safely on shallow copy / --pipeline) ----

    @property
    def root_R(self):
        return _CompactView(self, "root_R") if self.compact else self._root_R

    @property
    def root_v(self):
        return _CompactView(self, "root_v") if self.compact else self._root_v

    @property
    def root_w(self):
        return _CompactView(self, "root_w") if self.compact else self._root_w

    @property
    def qd(self):
        return _CompactView(self, "qd") if self.compact else self._qd

    @property
    def root_v_local(self):
        return _CompactView(self, "root_v_local") if self.compact else self._root_v_local

    @property
    def root_w_local(self):
        return _CompactView(self, "root_w_local") if self.compact else self._root_w_local

    @property
    def root_gz(self):
        return _CompactView(self, "root_gz") if self.compact else self._root_gz

    @property
    def body_p(self):
        return _LazyBodies(self, 0) if self.lazy_fk else self._body_p

    @property
    def body_R(self):
        return _LazyBodies(self, 1) if self.lazy_fk else self._body_R

    @property
    def body_v(self):
        return _LazyBodies(self, 2) if self.lazy_fk else self._body_v

    @property
    def body_w(self):
        return _LazyBodies(self, 3) if self.lazy_fk else self._body_w

    @property
    def kp_p(self):
        if self.kp is None:
            raise AttributeError("kp_p is only available after set_interface('sparse5' or obs_err='kp')")
        return _LazyBodies(self, 0, getattr(self, "_kp_idx", self.kp)) if self.lazy_fk else self._kp_p

    @property
    def kp_R(self):
        if self.kp is None:
            raise AttributeError("kp_R is only available after set_interface('sparse5' or obs_err='kp')")
        return _LazyBodies(self, 1, getattr(self, "_kp_idx", self.kp)) if self.lazy_fk else self._kp_R

    @property
    def ref_contact(self):
        if not self._has_ref_contact:
            raise AttributeError("ref_contact not set; call set_ref_contact() first")
        return _CompactView(self, "ref_contact") if self.compact else self._ref_contact

    @property
    def ref_floor(self):
        if not self._has_ref_contact:
            raise AttributeError("ref_floor not set; call set_ref_contact() first")
        return _CompactView(self, "ref_floor") if self.compact else self._ref_floor

    def memory_bytes(self) -> int:
        """Total tensor bytes held by this MotionLib instance."""
        seen: set[int] = set()
        total = 0
        for v in vars(self).values():
            if torch.is_tensor(v) and id(v) not in seen:
                seen.add(id(v))
                total += v.numel() * v.element_size()
        return total

    # ---- Feature / cluster helpers (chunked to avoid full-library materialization) ----

    def bin_features(self) -> torch.Tensor:
        """(num_bins, 5) per 1 s bin of the reference: root height mean and std, log(1 + horizontal root speed),
        |yaw rate|, log(1 + joint speed norm)."""
        nb = self.num_bins
        dev = self.device
        cnt = torch.zeros(nb, device=dev, dtype=torch.float32)
        s_z = torch.zeros(nb, device=dev, dtype=torch.float32)
        s_z2 = torch.zeros(nb, device=dev, dtype=torch.float32)
        s_sp = torch.zeros(nb, device=dev, dtype=torch.float32)
        s_wz = torch.zeros(nb, device=dev, dtype=torch.float32)
        s_qd = torch.zeros(nb, device=dev, dtype=torch.float32)

        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                f = torch.arange(s, e, device=dev, dtype=torch.long)
                fb = self.frame_bin[s:e].long()
                z = self.root_p[s:e, 2]
                rv = self._compact_root_v(f) if self.compact else self._root_v[s:e]
                rw = self._compact_root_w(f) if self.compact else self._root_w[s:e]
                jqd = self._compact_qd(f) if self.compact else self._qd[s:e]

                cnt.index_add_(0, fb, torch.ones_like(z))
                s_z.index_add_(0, fb, z)
                s_z2.index_add_(0, fb, z * z)
                s_sp.index_add_(0, fb, rv[:, :2].norm(dim=-1))
                s_wz.index_add_(0, fb, rw[:, 2].abs())
                s_qd.index_add_(0, fb, jqd.norm(dim=-1))

        mz = s_z / cnt
        sz = (s_z2 / cnt - mz**2).clamp(min=0).sqrt()
        sp = torch.log1p(s_sp / cnt)
        return torch.stack((mz, sz, sp, s_wz / cnt, torch.log1p(s_qd / cnt)), -1)

    @torch.no_grad()
    def bin_clusters(self, k: int, iters: int = 50, seed: int = 0, chunk_bins: int = 65536) -> torch.Tensor:
        """k-means labels (num_bins,) of the standardized bin_features (chunked so num_bins x k never OOMs)."""
        x = self.bin_features()
        n_bins = int(x.shape[0])
        k_eff = min(max(1, int(k)), n_bins)
        if n_bins <= 1:
            return torch.zeros(n_bins, dtype=torch.long, device=x.device)
        x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = x[torch.randperm(n_bins, generator=g)[:k_eff].to(x.device)].clone()
        dev = x.device
        dim = int(x.shape[1])
        for _ in range(iters):
            sums = torch.zeros((k_eff, dim), dtype=torch.float32, device=dev)
            cnts = torch.zeros(k_eff, dtype=torch.float32, device=dev)
            for s in range(0, n_bins, chunk_bins):
                e = min(s + chunk_bins, n_bins)
                xc = x[s:e]
                a = torch.cdist(xc, c).argmin(1)
                sums.index_add_(0, a, xc)
                cnts.index_add_(0, a, torch.ones(e - s, dtype=torch.float32, device=dev))
            c = torch.where((cnts > 0).unsqueeze(1), sums / cnts.clamp(min=1.0).unsqueeze(1), c)
        lab = torch.empty(n_bins, dtype=torch.long, device=dev)
        for s in range(0, n_bins, chunk_bins):
            e = min(s + chunk_bins, n_bins)
            lab[s:e] = torch.cdist(x[s:e], c).argmin(1)
        return lab

    # ---- Constructors ----

    @staticmethod
    def from_dir(
        path: str,
        robot: RobotSpec,
        kin: Kinematics,
        device: str,
        *,
        cache_path: str | Path | None = None,
        dual_ref: bool = False,
    ) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        if not files:  # humanoid_s0 motion library: npz clips of world body states, pelvis first
            files = sorted(glob.glob(os.path.join(path, "*.npz")))
        loader = make_clip_loader(robot)
        resolved_cache = _resolve_auto_cache(cache_path, Path(path), "dir", robot.name, len(files))
        return MotionLib(
            files,
            kin,
            device,
            loader,
            cache_path=resolved_cache,
            dual_ref=dual_ref,
            robot_name=robot.name,
            joint_names=robot.joint_names,
        )

    @staticmethod
    def from_manifest(
        manifest_path: str | Path,
        robot: RobotSpec,
        kin: Kinematics,
        device: str,
        *,
        cache_path: str | Path | None = None,
        dual_ref: bool = False,
        split: str | None = None,
        data_root: str | Path | None = None,
        extra_dirs: Sequence[str | Path] | None = None,
    ) -> MotionLib:
        """Load a MotionLib from a JSON manifest or split file (supports ECHO G1, roto, s0_npz)."""
        entries = parse_manifest(manifest_path, split=split, data_root=data_root, extra_dirs=extra_dirs)
        files = [e["path"] for e in entries]
        formats = [e["format"] for e in entries]
        names = [e["name"] for e in entries]
        subsets = [e["subset"] for e in entries]
        file_hashes = [e.get("sha256") for e in entries]
        weights_raw = [float(e["weight"]) for e in entries]
        weights = weights_raw if any(abs(w - 1.0) > 1e-6 for w in weights_raw) else None

        loader_by_fmt: dict[str, Callable[[str], MotionArrays]] = {}
        loaders: list[Callable[[str], MotionArrays]] = []
        for fm in formats:
            if fm not in loader_by_fmt:
                loader_by_fmt[fm] = make_clip_loader(robot, fmt=fm)
            loaders.append(loader_by_fmt[fm])

        mpath = Path(manifest_path).expanduser().resolve()
        stem_tag = f"{mpath.stem}_{split}" if split else mpath.stem
        resolved_cache = _resolve_auto_cache(cache_path, mpath.parent, stem_tag, robot.name, len(files))

        return MotionLib(
            files,
            kin,
            device,
            loaders,
            names=names,
            subsets=subsets,
            weights=weights,
            formats=formats,
            file_hashes=file_hashes,
            cache_path=resolved_cache,
            dual_ref=dual_ref,
            robot_name=robot.name,
            joint_names=robot.joint_names,
        )

    # ---- Contact, FK, terrain, interface, goal ----

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax."""
        num_clips = len(self.names)
        num_feet = len(feet)
        self.ref_margin = margin
        self._has_ref_contact = True

        if self.compact:
            self._ref_contact_u8 = torch.empty((self.num_frames, num_feet), dtype=torch.uint8, device=self.device)
            self._ref_floor_clip = torch.zeros((num_clips, num_feet), dtype=torch.float32, device=self.device)
            if num_feet == 0:
                return
            starts = self.clip_start.tolist()
            lens = self.clip_len.tolist()
            # Stream in clip batches (~65536 frames per batch) so we never allocate full (N, F) fp32 z/vh tensors
            with torch.no_grad():
                c_idx = 0
                while c_idx < num_clips:
                    b_start = starts[c_idx]
                    c_end = c_idx
                    batch_frames = 0
                    while c_end < num_clips and (batch_frames == 0 or batch_frames + lens[c_end] <= 65536):
                        batch_frames += lens[c_end]
                        c_end += 1
                    b_end = b_start + batch_frames

                    # Compute z & vh for [b_start, b_end) (sub-chunk if a single clip > 65536 frames)
                    z_parts, vh_parts = [], []
                    for s in range(b_start, b_end, 65536):
                        e = min(s + 65536, b_end)
                        f = torch.arange(s, e, device=self.device, dtype=torch.long)
                        bp, _, bv, _ = self.bodies(f)
                        zf = bp[:, feet, 2]
                        if self.terrain_boxes is not None:
                            zf = zf - terrain.top(self.terrain_boxes[self.clip_id[f].long()], bp[:, feet, 0], bp[:, feet, 1])
                        z_parts.append(zf)
                        vh_parts.append(bv[:, feet, :2].norm(dim=-1))
                    z_b = z_parts[0] if len(z_parts) == 1 else torch.cat(z_parts, 0)
                    vh_b = vh_parts[0] if len(vh_parts) == 1 else torch.cat(vh_parts, 0)

                    for c in range(c_idx, c_end):
                        loc_s = starts[c] - b_start
                        loc_e = loc_s + lens[c]
                        zc = z_b[loc_s:loc_e]
                        vhc = vh_b[loc_s:loc_e]
                        fl = zc.quantile(q, dim=0)
                        self._ref_floor_clip[c] = fl
                        self._ref_contact_u8[starts[c] : starts[c] + lens[c]] = (
                            (zc < fl + margin) & (vhc < vmax)
                        ).to(torch.uint8)
                    c_idx = c_end
            return

        # Standard (non-compact) mode
        z, vh = [], []
        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                f = torch.arange(s, min(s + 65536, self.num_frames), device=self.device, dtype=torch.long)
                bp, _, bv, _ = self.bodies(f)
                zf = bp[:, feet, 2]
                if self.terrain_boxes is not None:  # height above the terrain under the foot
                    zf = zf - terrain.top(self.terrain_boxes[self.clip_id[f].long()], bp[:, feet, 0], bp[:, feet, 1])
                z.append(zf), vh.append(bv[:, feet, :2].norm(dim=-1))
        z_t, vh_t = torch.cat(z), torch.cat(vh)
        floor = torch.zeros_like(z_t)
        if num_feet > 0:
            for s, n in zip(self.clip_start.tolist(), self.clip_len.tolist()):
                floor[s : s + n] = z_t[s : s + n].quantile(q, dim=0)
        self._ref_contact = ((z_t < floor + margin) & (vh_t < vmax)).float()
        self._ref_floor = floor

    def bodies(self, f: torch.Tensor):
        """Tracked-body positions, rotations, linear and angular velocities of reference frames f (any shape)."""
        if self.lazy_fk:
            p, R, v, w, q, qd = self.ref_state(f)
            return self.kin.forward(p, R, v, w, q, qd)
        f_l = f.long()
        return self._body_p[f_l], self._body_R[f_l], self._body_v[f_l], self._body_w[f_l]

    def set_terrain(self, motion_dir: str) -> int:
        """Load the clips' terrain (terrain.load) before set_ref_contact; returns the number of terrain clips."""
        self.terrain_boxes, n = terrain.load(motion_dir, self.names, self.device)
        return n

    def set_interface(
        self,
        interface: str,
        tracked: tuple[str, ...],
        obs_err: str = "none",
        explicit_sparse5: tuple[str, ...] | None = None,
        global_err: str = "none",
    ) -> None:
        assert interface in INTERFACES, interface
        assert obs_err in OBS_ERRS and (obs_err == "none" or interface == "joint"), (interface, obs_err)
        assert global_err in GLOBAL_ERR_MODES and (global_err == "none" or interface == "sparse5"), (interface, global_err)
        self.interface, self.obs_err, self.global_err = interface, obs_err, global_err
        if interface == "sparse5" or obs_err == "kp":
            self.kp = sparse5_bodies(tuple(tracked), explicit=explicit_sparse5)
            # Pre-materialized device index tensor so CUDA graph capture never copies a Python list from host
            self._kp_idx = torch.tensor(self.kp, dtype=torch.long, device=self.root_p.device)
            if not self.lazy_fk:
                assert self._body_p is not None and self._body_R is not None
                self._kp_p = self._body_p.index_select(1, self._kp_idx).contiguous()
                self._kp_R = self._body_R.index_select(1, self._kp_idx).contiguous()

    def goal_dim(self, K: int) -> int:
        if self.interface == "sparse5":
            return K * SPARSE5_FRAME
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f.long()].long()]
        fut = f.long().unsqueeze(-1) + torch.arange(1, K + 1, device=f.device, dtype=torch.long)
        return torch.minimum(fut, end.unsqueeze(-1))

    def joint_aux_loss(self, f: torch.Tensor, K: int, predicted: torch.Tensor, q0: torch.Tensor) -> torch.Tensor:
        """Supervise the auxiliary decoder only on windows consistent with the announced plan."""
        target = (self.q[self.future_frames(f, K)] - q0).flatten(1)
        error = (predicted - target).square()
        if self._cancel_table is None:
            return error.mean()
        clip = self.clip_id[f.long()].long()
        local = f.long() - self.clip_start[clip]
        cut, resume, _ = self._cancel_table[clip].unbind(-1)
        # A window ending exactly on either boundary still matches task_lookup.
        hidden = ((local < cut) & (local + K > cut)) | ((local < resume) & (local + K > resume))
        return error.mean(-1).masked_fill(hidden, 0.).sum() / (~hidden).sum().clamp_min(1)

    def enable_cancel_preview(self, path, manifest, K: int) -> str:
        """Use only announced commands in policy goals. Leave the executed task and reward unchanged."""
        if not self.dual_ref or self.interface != "sparse5" or K != 10 or self._cancel_table is not None:
            raise ValueError("cancel_preview requires a fresh dual-ref sparse5 library with 10 goals")
        ids = [i for i, name in enumerate(self.names) if name.endswith("_rd_v5_cancel_step")]
        preview = Path(path).read_bytes()
        with np.load(io.BytesIO(preview), allow_pickle=False) as data:
            blob = Path(manifest).read_bytes()
            if str(data["manifest_sha256"].item()) != hashlib.sha256(blob).hexdigest():
                raise ValueError("cancel_preview manifest mismatch")
            if not ids or data["names"].tolist() != [self.names[i] for i in ids]:
                raise ValueError("cancel_preview clip order mismatch")
            cuts, pauses, plans = data["cuts"], data["pauses"], data["plans"]
        if (plans.shape != (len(ids), K, 6, 7) or plans.dtype != np.float32 or not np.isfinite(plans).all()
                or np.any(np.abs(np.linalg.norm(plans[..., 3:], axis=-1) - 1) > 1e-4)):
            raise ValueError("invalid cancel_preview plans")
        source = json.loads(blob)
        if source.get("split") != "train" or any(c.get("split", "train") != "train" for c in source["clips"]):
            raise ValueError("cancel_preview requires a training manifest")
        entries = [c for c in source["clips"] if c.get("family") == "rd_v5_cancel_step"]
        lengths = self.clip_len[ids].cpu().numpy()
        if ([e["name"] for e in entries] != [self.names[i] for i in ids]
                or [e["frames"] for e in entries] != lengths.tolist()
                or [e["cancel"]["cut_frame"] for e in entries] != cuts.tolist()
                or [e["cancel"]["idle_frames"] for e in entries] != pauses.tolist()):
            raise ValueError("cancel_preview boundaries differ from manifest")
        if (any(x.shape != (len(ids),) or x.dtype.kind != "i" or (x < K).any() for x in (cuts, pauses))
                or (cuts >= lengths).any() or (pauses >= lengths - cuts - 1).any()
                or (self._clip_task_offset[ids] < 0).any()):
            raise ValueError("invalid cancel_preview boundaries")
        ends = self._clip_task_offset[ids].long() + torch.as_tensor(cuts + pauses, device=self.device)
        indices = ends[:, None] - torch.arange(K + 1, device=self.device)
        for values in (self._r_task_pos_sparse, self._r_task_quat_sparse):
            window = values[indices]
            if not torch.equal(window, window[:, -1:].expand_as(window)):
                raise ValueError("cancel_preview requires a stationary final idle window")
        # Entries store local cut tick, last tick of idle and first sparse row of the abandoned plan.
        table = np.full((len(self.names), 3), -1, dtype=np.int64)
        table[ids, 0], table[ids, 1] = cuts, cuts + pauses
        table[ids, 2] = len(self._r_task_pos_sparse) + K * np.arange(len(ids))
        plan = torch.as_tensor(plans.reshape(-1, 6, 7), device=self.device)
        self._r_task_pos_sparse = torch.cat((self._r_task_pos_sparse, plan[..., :3]))
        self._r_task_quat_sparse = torch.cat((self._r_task_quat_sparse, plan[..., 3:]))
        self._cancel_table = torch.as_tensor(table, device=self.device)
        return hashlib.sha256(preview).hexdigest()

    def task_lookup(self, f: torch.Tensor, *, preview_origin=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) sparse dual-ref lookup: returns ``(has_task_mask, task_pos, task_quat)`` for arbitrary frame tensor ``f``."""
        assert self._clip_task_offset is not None
        assert self._r_task_pos_sparse is not None and self._r_task_quat_sparse is not None
        f_l = f.long()
        cid = self.clip_id[f_l].long()
        off = self._clip_task_offset[cid]
        mask = off >= 0
        local = f_l - self.clip_start[cid]
        idx = torch.where(mask, off.long() + local, torch.zeros_like(f_l))
        if preview_origin is not None and self._cancel_table is not None:
            # f contains the same clip's clamped f0+1..f0+10 (or repeated f0 for pad augmentation).
            now = preview_origin.long()
            clip = self.clip_id[now].long()
            origin = (now - self.clip_start[clip])[:, None]
            cut, resume, alt = self._cancel_table[clip][:, None, :].unbind(-1)
            # Up to the cut the actor sees the walking plan, with no hint of the stop.
            idx = torch.where((origin < cut) & (local > cut), alt + local - cut - 1, idx)
            # During idle the actor knows only the hold, with no hint of the next command.
            idx = torch.where((origin >= cut) & (origin < resume) & (local > resume), off.long() + origin, idx)
        return mask, self._r_task_pos_sparse[idx], self._r_task_quat_sparse[idx]

    def task_root(self, f):
        p, R = self.root_p[f], self.root_R[f]
        if self.dual_ref:
            mask, t_pos, t_quat = self.task_lookup(f)
            m1 = mask.unsqueeze(-1)
            p = torch.where(m1, t_pos[..., 0, :], p)
            R = torch.where(m1.unsqueeze(-1), quat_to_mat(t_quat[..., 0, :]), R)
        return p, R

    def keypoints(self, f, *, teacher=False, preview_origin=None):
        """Sidecars are already in clip coordinates. WM mirroring never consumes reference frames.
        Offline mirrors must swap L/R pairs and negate y and quaternion x,z on both references.
        """
        if self.lazy_fk:
            bp, bR, _, _ = self.bodies(f)
            p, R = bp.index_select(-2, self._kp_idx), bR.index_select(-3, self._kp_idx)
        else:
            p, R = self.kp_p[f], self.kp_R[f]
        if self.dual_ref and not teacher:
            if preview_origin is None:
                mask, t_pos, t_quat = self.task_lookup(f)
            else:
                mask, t_pos, t_quat = self.task_lookup(f, preview_origin=preview_origin)
            m2 = mask[..., None, None]
            p = torch.where(m2, t_pos, p)
            R = torch.where(m2.unsqueeze(-1), quat_to_mat(t_quat), R)
        return p, R

    def goal(
        self,
        f: torch.Tensor,
        K: int,
        train_aug: bool = False,
        kp_dp: torch.Tensor | None = None,
        kp_dR: torch.Tensor | None = None,
        teacher: bool = False,
        consistent_kp_edits: bool = False,
    ) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame.

        Args:
            kp_dp: Optional rollout-consistent position offset ``(B, 4, 3)`` in reference yaw frame
                for ``[left_wrist, right_wrist, left_ankle, right_ankle]`` (shared with ``mdp.reward``).
            kp_dR: Optional rollout-consistent right-multiplied rotation offset ``(B, 5, 3, 3)``
                for ``[torso, left_wrist, right_wrist, left_ankle, right_ankle]`` (shared with ``mdp.reward``).
        """
        f_l = f.long()
        fut = self.future_frames(f_l, K)  # (B, K)
        if train_aug and self.future_pad_prob > 0.0:
            pad_mask = torch.rand(f_l.shape[0], 1, device=f_l.device) < self.future_pad_prob
            fut = torch.where(pad_mask, f_l.unsqueeze(-1).expand_as(fut), fut)
        if self.dual_ref and not teacher and self.interface == "sparse5":
            root_p_f, root_R_f = self.task_root(f_l)
        else:
            root_p_f, root_R_f = self.root_p[f_l], self.root_R[f_l]
        H = yaw_mat(root_R_f)  # (B, 3, 3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        if self.interface == "sparse5":
            Hk = Ht.unsqueeze(2)
            if not teacher and getattr(self, "_cancel_table", None) is not None:
                if K != 10:
                    raise ValueError("cancel_preview requires 10 future frames")
                kp_p, kp_R = self.keypoints(fut, preview_origin=f_l)
            else:
                kp_p, kp_R = self.keypoints(fut, teacher=teacher)
            p = mv3(Hk, kp_p - root_p_f[:, None, None])  # (B, K, 6, 3)
            r_mat = mm3(Hk, kp_R)  # (B, K, 6, 3, 3)
            if kp_dp is not None:
                p = p.clone()
                delta = kp_dp.unsqueeze(1)
                if consistent_kp_edits:
                    # Edits are local to each future heading, but goal features
                    # are expressed in the current heading.
                    future_yaw = yaw_mat(kp_R[:, :, 0]).unsqueeze(2)
                    delta = mv3(Hk, mv3(future_yaw, delta))
                p[:, :, 2:] = p[:, :, 2:] + delta
            if kp_dR is not None:
                r_mat = r_mat.clone()
                r_mat[:, :, 1:] = mm3(r_mat[:, :, 1:], kp_dR.unsqueeze(1))
            r = mat_to_6d(r_mat)  # (B, K, 6, 6)
            feats = torch.cat(
                (p[:, :, 0], r[:, :, 0], r[:, :, 1], torch.cat((p[:, :, 2:], r[:, :, 2:]), -1).flatten(-2)), -1
            )
            return feats.reshape(f_l.shape[0], -1)

        dp = mv3(Ht, self.root_p[fut] - root_p_f.unsqueeze(1))
        if self.compact:
            R_fut = self._compact_root_R(fut)
            Rt_fut = R_fut.transpose(-1, -2)
            f_prev, f_next, span, dt = self._diff_indices(fut)
            dt1 = dt.unsqueeze(-1)
            v_fut = (self.root_p[f_next] - self.root_p[f_prev]) / dt1
            qd_fut = (self.q[f_next] - self.q[f_prev]) / dt1
            R_prev = quat_to_mat(self.root_quat[f_prev])
            R_next = quat_to_mat(self.root_quat[f_next])
            w_fut = so3_log(mm3(R_next, R_prev.transpose(-1, -2))) / dt1
            w_fut = torch.where((span > 0).unsqueeze(-1), w_fut, torch.zeros_like(w_fut))
            v_loc = mv3(Rt_fut, v_fut)
            w_loc = mv3(Rt_fut, w_fut)
        else:
            R_fut = self._root_R[fut]
            v_loc = self._root_v_local[fut]
            w_loc = self._root_w_local[fut]
            qd_fut = self._qd[fut]
        rot = mat_to_6d(mm3(Ht, R_fut))
        feats = torch.cat((dp, rot, v_loc, w_loc, self.q[fut], qd_fut * 0.1), -1)  # (B, K, 15+2J)
        return feats.reshape(f_l.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        f_l = f.long()
        if not self.compact:
            return (
                self.root_p[f_l],
                self._root_R[f_l],
                self._root_v[f_l],
                self._root_w[f_l],
                self.q[f_l],
                self._qd[f_l],
            )
        f_prev, f_next, span, dt = self._diff_indices(f_l)
        dt1 = dt.unsqueeze(-1)
        p = self.root_p[f_l]
        R = quat_to_mat(self.root_quat[f_l])
        v = (self.root_p[f_next] - self.root_p[f_prev]) / dt1
        R_prev = quat_to_mat(self.root_quat[f_prev])
        R_next = quat_to_mat(self.root_quat[f_next])
        w = so3_log(mm3(R_next, R_prev.transpose(-1, -2))) / dt1
        w = torch.where((span > 0).unsqueeze(-1), w, torch.zeros_like(w))
        q = self.q[f_l]
        qd = (self.q[f_next] - self.q[f_prev]) / dt1
        return p, R, v, w, q, qd


def _resolve_auto_cache(
    cache_path: str | Path | None,
    base_dir: Path,
    tag: str,
    robot_name: str,
    num_clips: int,
) -> Path | None:
    if cache_path is not None:
        return Path(cache_path)
    env_cache = os.environ.get("PM_MOTION_CACHE")
    if env_cache is not None:
        val = env_cache.strip()
        if val in ("0", "false", "False", "no", "none", ""):
            return None
        if val not in ("1", "true", "True", "yes"):
            return Path(val)
        return base_dir / f".{tag}_{robot_name}_mcache"
    if num_clips >= AUTO_CACHE_MIN_CLIPS:
        return base_dir / f".{tag}_{robot_name}_mcache"
    return None


def load_npz(path: str):
    d = np.load(path)
    return d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"], float(d["fps"].reshape(-1)[0])


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    if x.shape[0] <= 1:
        return g
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def _rot_gradient(R: torch.Tensor, dt: float) -> torch.Tensor:
    w = torch.zeros(R.shape[0], 3, dtype=R.dtype, device=R.device)
    if R.shape[0] <= 1:
        return w
    w[1:-1] = so3_log(mm3(R[2:], R[:-2].transpose(-1, -2))) / (2 * dt)
    w[0] = so3_log(mm3(R[1], R[0].T)) / dt
    w[-1] = so3_log(mm3(R[-1], R[-2].T)) / dt
    return w
