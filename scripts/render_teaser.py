#!/usr/bin/env python3
"""Unified headless MuJoCo multi-cell animated WebP teaser renderer for s0_playground.

Synthesizes visual presentation practices from roto, ame2_minimal, SparseToBody,
and ScaleBFM into a single offscreen renderer supporting three showcase modes:

  1. ``retarget``    -- Kinematic replay (roto / ECHO G1 BFS->DFS / s0_pack / s0_synth)
                        with automatic roto-style physical feasibility HUD badges
                        (Self-Coll, Floor, Vel ratio, Slip).
  2. ``agent_synth`` -- Procedural SparseToBody pose showcase (Static Hold / Crouch /
                        Narrow Stance / Single-Leg) with live 3D sparse5 6D target
                        spheres & RGB XYZ coordinate triad arrows.
  3. ``tracking``    -- Closed-loop MuJoCo sim2sim rollouts (Sim2SimEvaluator +
                        Sparse5RuntimePolicy, supporting AgiBot A3 --closed-chain)
                        OR recorded rollout .npz replay, with live 3D sparse5 target
                        frames, fading wrist/ankle trajectory trails, and MPJPE/KP HUD.

Outputs compact 24-bit animated ``.webp`` (default 25 fps, quality=82, method=4)
for GitHub README embedding, with optional ``--mp4`` export.

Examples:
    python scripts/render_teaser.py --mode retarget --config teaser_retarget.json --out docs/retarget.webp
    python scripts/render_teaser.py --mode agent_synth --config teaser_synth.json --out docs/synth.webp --mp4
    python scripts/render_teaser.py --mode tracking --config teaser_tracking.json --out docs/tracking.webp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

# Configure headless MuJoCo OpenGL backend BEFORE importing mujoco.
def _bootstrap_mujoco_gl(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    gl_choice: str | None = None
    for idx, tok in enumerate(args):
        if tok == "--gl" and idx + 1 < len(args):
            gl_choice = args[idx + 1].strip().lower()
            break
        if tok.startswith("--gl="):
            gl_choice = tok.split("=", 1)[1].strip().lower()
            break
    if gl_choice in ("egl", "osmesa", "glfw"):
        os.environ["MUJOCO_GL"] = gl_choice
    elif "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"


_bootstrap_mujoco_gl()

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features as pil_features

from s0_assets.registry import S0RobotSpec, get_robot_spec
from s0_data.common import (
    G1_LAFAN_JOINT_NAMES,
    build_mj_joint_qpos_indices,
    compute_foot_sole_offsets,
    load_lafan_g1_csv,
    quat_continuity_wxyz,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
    reorder_joints,
    resample_motion,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Joint Orders
# ---------------------------------------------------------------------------

RenderMode = Literal["retarget", "agent_synth", "tracking"]

# Exact IsaacLab / ECHO G1 29-DoF BFS joint order (pelvis -> legs+waist -> arms)
G1_ISAACLAB_BFS_JOINT_NAMES: tuple[str, ...] = (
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

DEFAULT_COL_TITLES: dict[str, list[str]] = {
    "retarget": ["Locomotion", "Agile Jump", "Crouch / Floor", "Stylized"],
    "agent_synth": ["Static Hold", "Crouch", "Narrow Stance", "Single-Leg"],
    "tracking": ["Held-out Agile", "6D Keypoint Edit", "Stillness & Single-Leg", "Payload & Push"],
}

ROBOT_DISPLAY_NAMES: dict[str, str] = {
    "unitree_g1": "Unitree G1",
    "agibot_a3": "AgiBot A3",
    "unitree_h2": "Unitree H2",
}

# Colors (RGBA uint8 for Pillow HUD)
HUD_BG_TOP = (15, 23, 42, 195)
HUD_BG_BOT = (15, 23, 42, 212)
HUD_BANNER_BG = (11, 18, 32, 255)
HUD_STRIP_BG = (18, 27, 46, 255)
HUD_DIVIDER = (45, 62, 89, 255)
TEXT_LIGHT = (241, 245, 249, 255)
TEXT_MUTED = (148, 163, 184, 255)
BADGE_GREEN = (34, 197, 94, 255)
BADGE_AMBER = (245, 158, 11, 255)
BADGE_RED = (239, 68, 68, 255)
BADGE_CYAN = (56, 189, 248, 255)
BADGE_EMERALD = (16, 185, 129, 255)
BADGE_SLATE = (51, 65, 85, 230)

# 3D MuJoCo RGBA colors for sparse5 keypoints (pelvis, torso, l_wrist, r_wrist, l_ankle, r_ankle)
SPARSE5_SYNTH_COLORS = np.array(
    [
        [0.98, 0.72, 0.12, 0.90],  # pelvis: warm gold
        [0.24, 0.68, 0.98, 0.90],  # torso: sky blue
        [0.12, 0.86, 0.56, 0.92],  # left wrist: emerald
        [0.12, 0.86, 0.56, 0.92],  # right wrist: emerald
        [0.96, 0.40, 0.34, 0.92],  # left ankle: coral
        [0.96, 0.40, 0.34, 0.92],  # right ankle: coral
    ],
    dtype=np.float32,
)

SPARSE5_TRACK_COLORS = np.array(
    [
        [0.10, 0.92, 0.68, 0.85],  # pelvis: bright emerald
        [0.14, 0.84, 0.96, 0.85],  # torso: bright cyan
        [0.10, 0.95, 0.62, 0.92],  # left wrist: bright emerald
        [0.10, 0.95, 0.62, 0.92],  # right wrist: bright emerald
        [0.12, 0.80, 0.98, 0.92],  # left ankle: bright cyan
        [0.12, 0.80, 0.98, 0.92],  # right ankle: bright cyan
    ],
    dtype=np.float32,
)

TRIAD_AXIS_COLORS = np.array(
    [
        [0.96, 0.24, 0.24, 0.95],  # X: red
        [0.18, 0.88, 0.42, 0.95],  # Y: green
        [0.20, 0.56, 0.98, 0.95],  # Z: blue
    ],
    dtype=np.float32,
)

# ---------------------------------------------------------------------------
# Configuration Dataclasses & Parsing
# ---------------------------------------------------------------------------


@dataclass
class CameraConfig:
    azimuth: float | None = None  # Explicit MuJoCo camera azimuth (deg); if None uses yaw0 + azimuth_offset
    azimuth_offset: float = 135.0  # Relative to robot initial heading (135 deg = 3/4 front-left view)
    elevation: float = -16.0
    distance: float | None = None  # Auto-tuned from robot morphology height if None
    lookat_z_ratio: float = 0.50
    smooth_alpha: float = 0.14
    follow_yaw: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> CameraConfig:
        if not raw:
            return cls()
        return cls(
            azimuth=None if raw.get("azimuth") is None else float(raw["azimuth"]),
            azimuth_offset=float(raw.get("azimuth_offset", 135.0)),
            elevation=float(raw.get("elevation", -16.0)),
            distance=None if raw.get("distance") is None else float(raw["distance"]),
            lookat_z_ratio=float(raw.get("lookat_z_ratio", 0.50)),
            smooth_alpha=float(raw.get("smooth_alpha", 0.14)),
            follow_yaw=bool(raw.get("follow_yaw", False)),
        )


@dataclass
class CellConfig:
    row: int
    col: int
    robot: str
    motion: Path | None = None
    mjcf: Path | None = None
    use_roto_mjcf: bool = False
    closed_chain: bool = False
    policy: Path | None = None
    tier1_task: str | None = None
    rollout: Path | None = None
    joint_order: str = "auto"  # "auto" | "bfs" | "dfs"
    title: str = ""
    subtitle: str = ""
    capability: str = ""
    start_frame: int = 0
    end_frame: int | None = None
    speed: float = 1.0
    wrist_payload_kg: float = 0.0
    push_step_range: tuple[int, int] | None = None
    push_force_world: tuple[float, float, float] | None = None
    metrics: dict[str, float] | None = None
    recompute_metrics: bool = False
    anchor_relative: bool = False
    camera: CameraConfig = field(default_factory=CameraConfig)


@dataclass
class GridConfig:
    mode: RenderMode
    rows: int
    cols: int
    cells: list[CellConfig]
    title: str = ""
    subtitle: str = ""
    row_labels: list[str] = field(default_factory=list)
    row_subtitles: list[str] = field(default_factory=list)
    col_titles: list[str] = field(default_factory=list)
    cell_width: int = 384
    cell_height: int = 288
    fps: float = 25.0
    max_frames: int | None = None
    duration_s: float | None = None
    quality: int = 82
    method: int = 4


def _resolve_path(raw_path: str | Path | None, base_dir: Path) -> Path | None:
    if raw_path is None or str(raw_path).strip() == "":
        return None
    p = Path(str(raw_path)).expanduser()
    if p.is_absolute():
        return p
    cand = (base_dir / p).resolve()
    if cand.exists():
        return cand
    repo_cand = (REPO_ROOT / p).resolve()
    if repo_cand.exists():
        return repo_cand
    return cand


def _parse_cell_dict(
    raw: dict[str, Any],
    *,
    default_row: int,
    default_col: int,
    base_dir: Path,
    default_closed_chain: bool = False,
) -> CellConfig:
    row = int(raw.get("row", default_row))
    col = int(raw.get("col", default_col))
    robot = str(raw["robot"])
    push_range = raw.get("push_step_range")
    push_force = raw.get("push_force_world")
    raw_metrics = raw.get("metrics")
    metrics = {str(k): float(v) for k, v in raw_metrics.items()} if isinstance(raw_metrics, dict) else None

    return CellConfig(
        row=row,
        col=col,
        robot=robot,
        motion=_resolve_path(raw.get("motion"), base_dir),
        mjcf=_resolve_path(raw.get("mjcf"), base_dir),
        use_roto_mjcf=bool(raw.get("use_roto_mjcf", False)),
        closed_chain=bool(raw.get("closed_chain", default_closed_chain)),
        policy=_resolve_path(raw.get("policy"), base_dir),
        tier1_task=None if raw.get("tier1_task") is None else str(raw["tier1_task"]),
        rollout=_resolve_path(raw.get("rollout"), base_dir),
        joint_order=str(raw.get("joint_order", "auto")).lower(),
        title=str(raw.get("title", "")),
        subtitle=str(raw.get("subtitle", "")),
        capability=str(raw.get("capability", "")),
        start_frame=int(raw.get("start_frame", 0)),
        end_frame=None if raw.get("end_frame") is None else int(raw["end_frame"]),
        speed=float(raw.get("speed", 1.0)),
        wrist_payload_kg=float(raw.get("wrist_payload_kg", 0.0)),
        push_step_range=(int(push_range[0]), int(push_range[1])) if push_range is not None else None,
        push_force_world=(float(push_force[0]), float(push_force[1]), float(push_force[2]))
        if push_force is not None
        else None,
        metrics=metrics,
        recompute_metrics=bool(raw.get("recompute_metrics", False)),
        anchor_relative=bool(raw.get("anchor_relative", False)),
        camera=CameraConfig.from_dict(raw.get("camera")),
    )


def parse_grid_config_dict(
    raw: dict[str, Any],
    *,
    base_dir: Path | None = None,
    mode_override: RenderMode | None = None,
    default_closed_chain: bool = False,
) -> GridConfig:
    """Parse a teaser grid JSON dictionary into a validated :class:`GridConfig`."""
    bdir = (base_dir or Path.cwd()).resolve()
    mode_str = str(mode_override or raw.get("mode", "retarget")).lower()
    if mode_str not in ("retarget", "agent_synth", "tracking"):
        raise ValueError(f"Unsupported teaser mode {mode_str!r}; expected retarget | agent_synth | tracking")
    mode: RenderMode = mode_str  # type: ignore[assignment]

    cells: list[CellConfig] = []
    if "grid" in raw and isinstance(raw["grid"], list):
        grid_2d = raw["grid"]
        rows = int(raw.get("rows", len(grid_2d)))
        cols = int(raw.get("cols", max((len(r) for r in grid_2d), default=0)))
        for r_idx, row_items in enumerate(grid_2d):
            for c_idx, cell_raw in enumerate(row_items):
                if cell_raw is None:
                    continue
                cells.append(
                    _parse_cell_dict(
                        cell_raw,
                        default_row=r_idx,
                        default_col=c_idx,
                        base_dir=bdir,
                        default_closed_chain=default_closed_chain,
                    )
                )
    elif "cells" in raw and isinstance(raw["cells"], list):
        raw_cells = raw["cells"]
        cols = int(raw.get("cols", 0))
        rows = int(raw.get("rows", 0))
        if rows <= 0 or cols <= 0:
            max_r = max((int(c.get("row", 0)) for c in raw_cells), default=0)
            max_c = max((int(c.get("col", 0)) for c in raw_cells), default=0)
            if any("row" in c or "col" in c for c in raw_cells):
                rows = max(rows, max_r + 1)
                cols = max(cols, max_c + 1)
            else:
                cols = cols if cols > 0 else len(raw_cells)
                rows = rows if rows > 0 else max(1, math.ceil(len(raw_cells) / max(1, cols)))
        for idx, cell_raw in enumerate(raw_cells):
            if cell_raw is None:
                continue
            cells.append(
                _parse_cell_dict(
                    cell_raw,
                    default_row=idx // max(1, cols),
                    default_col=idx % max(1, cols),
                    base_dir=bdir,
                    default_closed_chain=default_closed_chain,
                )
            )
    else:
        raise ValueError("Teaser config must contain either a 2D 'grid' or flat 'cells' list.")

    if rows <= 0 or cols <= 0 or not cells:
        raise ValueError(f"Invalid grid shape ({rows}x{cols}) with {len(cells)} cells.")

    for c in cells:
        if not (0 <= c.row < rows and 0 <= c.col < cols):
            raise ValueError(f"Cell ({c.row}, {c.col}) out of bounds for {rows}x{cols} grid.")

    # Auto-populate column titles and row labels from robot specs if omitted
    col_titles = [str(x) for x in raw.get("col_titles", [])]
    if not col_titles:
        defaults = DEFAULT_COL_TITLES.get(mode, [])
        col_titles = [defaults[i] if i < len(defaults) else f"Motion {i + 1}" for i in range(cols)]
    elif len(col_titles) < cols:
        col_titles.extend(f"Col {i + 1}" for i in range(len(col_titles), cols))

    row_labels = [str(x) for x in raw.get("row_labels", [])]
    row_subtitles = [str(x) for x in raw.get("row_subtitles", [])]
    if not row_labels:
        for r in range(rows):
            row_cells = [c for c in cells if c.row == r]
            if row_cells:
                spec = get_robot_spec(row_cells[0].robot)
                base_name = ROBOT_DISPLAY_NAMES.get(spec.name, spec.name)
                if mode == "tracking" and any(c.closed_chain for c in row_cells):
                    row_labels.append(f"{base_name}\n[Closed-Chain]")
                else:
                    row_labels.append(base_name)
            else:
                row_labels.append(f"Row {r + 1}")
    if not row_subtitles:
        for r in range(rows):
            row_cells = [c for c in cells if c.row == r]
            if row_cells:
                spec = get_robot_spec(row_cells[0].robot)
                row_subtitles.append(f"{spec.morphology.height_m:.2f}m · {spec.num_joints} DoF")
            else:
                row_subtitles.append("")

    return GridConfig(
        mode=mode,
        rows=rows,
        cols=cols,
        cells=cells,
        title=str(raw.get("title", "")),
        subtitle=str(raw.get("subtitle", "")),
        row_labels=row_labels,
        row_subtitles=row_subtitles,
        col_titles=col_titles,
        cell_width=int(raw.get("cell_width", 384)),
        cell_height=int(raw.get("cell_height", 288)),
        fps=float(raw.get("fps", 25.0)),
        max_frames=None if raw.get("max_frames") is None else int(raw["max_frames"]),
        duration_s=None if raw.get("duration_s") is None else float(raw["duration_s"]),
        quality=int(raw.get("quality", 82)),
        method=int(raw.get("method", 4)),
    )


def load_grid_config(
    config_path: str | Path,
    *,
    mode_override: RenderMode | None = None,
    default_closed_chain: bool = False,
) -> GridConfig:
    p = Path(config_path).expanduser().resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    return parse_grid_config_dict(
        raw,
        base_dir=p.parent,
        mode_override=mode_override,
        default_closed_chain=default_closed_chain,
    )


# ---------------------------------------------------------------------------
# Motion Loading, ECHO G1 BFS -> DFS Remap, and Resampling
# ---------------------------------------------------------------------------


def remap_echo_g1_bfs_to_dfs(
    joint_pos: np.ndarray,
    target_joint_names: Sequence[str] = G1_LAFAN_JOINT_NAMES,
) -> np.ndarray:
    """Remap ECHO / IsaacLab G1 29-DoF BFS joint trajectories into MuJoCo DFS order."""
    arr = np.asarray(joint_pos, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != len(G1_ISAACLAB_BFS_JOINT_NAMES):
        raise ValueError(
            f"Expected (T, {len(G1_ISAACLAB_BFS_JOINT_NAMES)}) ECHO G1 joint_pos, got {arr.shape}"
        )
    return reorder_joints(arr, G1_ISAACLAB_BFS_JOINT_NAMES, target_joint_names)


def resolve_robot_mjcf(spec: S0RobotSpec, cell: CellConfig) -> Path:
    """Resolve the MJCF XML path for a cell (explicit override > closed_chain > roto > train.xml)."""
    if cell.mjcf is not None:
        return cell.mjcf
    if cell.closed_chain:
        if spec.eval_mjcf_path is None:
            raise ValueError(f"[{spec.name}] closed_chain=True requested but robot.yaml has no eval_mjcf.")
        return spec.eval_mjcf_path
    if cell.use_roto_mjcf:
        custom_roto = spec.root_dir / "roto"
        for xml in sorted(custom_roto.glob("*.xml")):
            return xml.resolve()
        roto_builtin = {"unitree_g1": "unitree_g1", "agibot_a3": "a3_ultra_t3d0"}.get(spec.name)
        if roto_builtin:
            roto_dir = REPO_ROOT / "third_party" / "roto" / "assets" / roto_builtin
            for xml in sorted(roto_dir.glob("*.xml")):
                return xml.resolve()
    return spec.mjcf_path


def _extract_roto_qa(npz_data: Any) -> dict[str, Any] | None:
    if "info" not in npz_data.files:
        return None
    try:
        raw_info = npz_data["info"]
        info_str = raw_info.item() if hasattr(raw_info, "item") else str(raw_info)
        parsed = json.loads(str(info_str))
        qa = parsed.get("qa") if isinstance(parsed, dict) else None
        return qa if isinstance(qa, dict) else None
    except Exception:
        return None


def _detect_echo_bfs_vs_dfs(
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    body_pos_w: np.ndarray | None,
) -> bool:
    """Return True if unnamed G1 joint_pos matches ECHO BFS better than MuJoCo DFS."""
    j_arr = np.asarray(joint_pos, dtype=np.float64)
    rp_arr = np.asarray(root_pos, dtype=np.float64)
    rq_arr = np.asarray(root_quat, dtype=np.float64)
    if j_arr.ndim == 1:
        j_arr = j_arr[None, :]
        rp_arr = rp_arr[None, :]
        rq_arr = rq_arr[None, :]
    if spec.name != "unitree_g1" or j_arr.shape[1] != len(G1_ISAACLAB_BFS_JOINT_NAMES):
        return False
    if body_pos_w is None:
        return True
    bp_arr = np.asarray(body_pos_w, dtype=np.float64)
    if bp_arr.ndim == 2:
        bp_arr = bp_arr[None, :, :]
    if bp_arr.ndim != 3 or bp_arr.shape[1] < 10:
        return True

    # Pick the frame with the largest joint excursion so a neutral-zero frame 0 cannot tie-break ambiguously.
    t_chk = int(np.argmax(np.linalg.norm(j_arr, axis=1)))
    t_bp = min(t_chk, bp_arr.shape[0] - 1)
    rp0 = rp_arr[t_chk]
    rq0 = rq_arr[t_chk]
    jp0 = j_arr[t_chk]
    bp0 = bp_arr[t_bp]

    # Compare FK link-position cloud distances under BFS remap vs DFS direct order.
    qpos_idx, _ = build_mj_joint_qpos_indices(model, spec.joint_names)
    data = mujoco.MjData(model)

    def _cloud_err(q_dfs: np.ndarray) -> float:
        data.qpos[:] = model.qpos0
        data.qpos[0:3] = rp0
        data.qpos[3:7] = quat_normalize_wxyz(rq0)
        data.qpos[qpos_idx] = q_dfs
        mujoco.mj_kinematics(model, data)
        fk_pts = data.xpos[1:]  # all non-world bodies
        # Chamfer-style nearest body match against bp0
        dists = np.linalg.norm(fk_pts[:, None, :] - bp0[None, :, :], axis=-1)
        return float(np.mean(np.min(dists, axis=1)))

    q_bfs_remapped = remap_echo_g1_bfs_to_dfs(jp0[None, :].astype(np.float32), spec.joint_names)[0]
    err_bfs = _cloud_err(q_bfs_remapped)
    err_dfs = _cloud_err(jp0)
    return err_bfs <= err_dfs


def _build_full_qpos(
    model: mujoco.MjModel,
    joint_names: Sequence[str],
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
) -> np.ndarray:
    T = int(root_pos.shape[0])
    qpos = np.broadcast_to(model.qpos0, (T, model.nq)).copy()
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = quat_continuity_wxyz(quat_normalize_wxyz(root_quat_wxyz))
    qpos_idx, _ = build_mj_joint_qpos_indices(model, joint_names)
    qpos[:, qpos_idx] = joint_pos
    return qpos


def _extract_commanded_sparse5(
    npz_data: Any,
    files: set[str],
    expected_len: int,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Extract explicitly stored commanded/target sparse5 keypoints if present in an .npz."""
    pair_candidates = (
        ("cmd_sparse5_pos_w", "cmd_sparse5_quat_w"),
        ("cmd_sparse5_pos", "cmd_sparse5_quat"),
        ("target_sparse5_pos_w", "target_sparse5_quat_w"),
        ("target_sparse5_pos", "target_sparse5_quat"),
        ("cmd_kp_pos", "cmd_kp_rot"),
        ("target_kp_pos", "target_kp_rot"),
    )
    for pos_k, rot_k in pair_candidates:
        if pos_k in files:
            pos = np.asarray(npz_data[pos_k], dtype=np.float32)
            if pos.ndim == 3 and pos.shape == (expected_len, 6, 3):
                if rot_k in files:
                    rot = np.asarray(npz_data[rot_k], dtype=np.float32)
                else:
                    rot = np.zeros((expected_len, 6, 4), dtype=np.float32)
                    rot[..., 0] = 1.0
                return pos, rot

    packed_candidates = ("cmd_sparse5_kp", "target_sparse5_kp", "cmd_kp", "target_kp")
    for k in packed_candidates:
        if k in files:
            arr = np.asarray(npz_data[k], dtype=np.float32)
            if arr.ndim == 2 and arr.shape == (expected_len, 42):
                arr = arr.reshape(expected_len, 6, 7)
            if arr.ndim == 3 and arr.shape == (expected_len, 6, 7):
                return arr[:, :, :3], arr[:, :, 3:7]

    return None, None


@dataclass
class LoadedMotion:
    qpos: np.ndarray  # (T, model.nq)
    fps: float
    source_format: str
    roto_qa: dict[str, Any] | None = None
    sparse5_pos: np.ndarray | None = None  # (T, 6, 3) achieved FK keypoints if pre-packed
    sparse5_quat: np.ndarray | None = None  # (T, 6, 4) wxyz achieved FK keypoints if pre-packed
    cmd_sparse5_pos: np.ndarray | None = None  # (T, 6, 3) commanded IK targets if explicitly stored
    cmd_sparse5_quat: np.ndarray | None = None  # (T, 6, 4|3x3) commanded IK targets if explicitly stored
    tracked_body_pos: np.ndarray | None = None  # (T, B, 3)
    terrain_boxes: np.ndarray | None = None


def load_kinematic_motion(
    motion_path: Path,
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    *,
    joint_order: str = "auto",
    default_fps: float = 30.0,
) -> LoadedMotion:
    """Load roto, ECHO G1 (BFS->DFS), s0_pack, s0_synth/raw .npz, or LAFAN .csv into ``model.nq`` qpos."""
    suffix = motion_path.suffix.lower()
    if suffix == ".csv":
        root_pos, root_quat, g1_j = load_lafan_g1_csv(motion_path)
        jpos = reorder_joints(g1_j, G1_LAFAN_JOINT_NAMES, spec.joint_names)
        qpos = _build_full_qpos(model, spec.joint_names, root_pos, root_quat, jpos)
        return LoadedMotion(qpos=qpos, fps=default_fps, source_format="lafan_csv")

    if suffix != ".npz":
        raise ValueError(f"Unsupported motion extension {suffix!r} for {motion_path}")

    d = np.load(motion_path, allow_pickle=True)
    files = set(d.files)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else float(default_fps)
    roto_qa = _extract_roto_qa(d)
    terrain_boxes = np.asarray(d["terrain_boxes"], dtype=np.float64) if "terrain_boxes" in files else None

    # 1. Native roto output: qpos (T, 7 + J_roto)
    if "qpos" in files and "joint_pos" not in files:
        raw_qpos = np.asarray(d["qpos"], dtype=np.float64)
        if raw_qpos.ndim != 2 or raw_qpos.shape[1] < 8:
            raise ValueError(f"Invalid roto qpos shape {raw_qpos.shape} in {motion_path}")
        if raw_qpos.shape[1] == model.nq and "joint_names" not in files:
            qpos = raw_qpos.copy()
            qpos[:, 3:7] = quat_continuity_wxyz(quat_normalize_wxyz(qpos[:, 3:7]))
        else:
            root_pos = raw_qpos[:, 0:3]
            root_quat = raw_qpos[:, 3:7]
            hinges = raw_qpos[:, 7:]
            if "joint_names" in files:
                src_names = [str(x) for x in np.asarray(d["joint_names"]).tolist()]
                if len(src_names) == hinges.shape[1] + 1:
                    src_hinges = src_names[1:]
                elif len(src_names) == hinges.shape[1]:
                    src_hinges = src_names
                else:
                    raise ValueError(
                        f"roto joint_names length {len(src_names)} does not match hinges dim {hinges.shape[1]} in {motion_path}"
                    )
                missing_spec = [j for j in spec.joint_names if j not in src_hinges]
                if missing_spec:
                    raise KeyError(
                        f"roto clip {motion_path} missing required {spec.name} joints: {missing_spec}"
                    )
                # Map every joint that exists in the target MuJoCo model (e.g. A3 31 -> 29 drops head joints cleanly)
                T = raw_qpos.shape[0]
                qpos = np.broadcast_to(model.qpos0, (T, model.nq)).copy()
                qpos[:, 0:3] = root_pos
                qpos[:, 3:7] = quat_continuity_wxyz(quat_normalize_wxyz(root_quat))
                for col_i, jname in enumerate(src_hinges):
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                    if jid >= 0:
                        qpos[:, int(model.jnt_qposadr[jid])] = hinges[:, col_i]
            elif hinges.shape[1] == spec.num_joints:
                qpos = _build_full_qpos(model, spec.joint_names, root_pos, root_quat, hinges)
            else:
                raise ValueError(
                    f"Cannot align roto qpos dim {raw_qpos.shape[1]} to model.nq={model.nq} in {motion_path}"
                )
        cmd_s5_pos, cmd_s5_quat = _extract_commanded_sparse5(d, files, int(qpos.shape[0]))
        return LoadedMotion(
            qpos=qpos,
            fps=fps,
            source_format="roto",
            roto_qa=roto_qa,
            cmd_sparse5_pos=cmd_s5_pos,
            cmd_sparse5_quat=cmd_s5_quat,
            terrain_boxes=terrain_boxes,
        )

    # 2. s0_pack / s0_synth / ECHO G1 .npz (has joint_pos)
    if "joint_pos" not in files:
        raise KeyError(f"Unsupported .npz format in {motion_path}; keys={sorted(files)}")

    joint_pos = np.asarray(d["joint_pos"], dtype=np.float32)
    if "root_pos" in files and "root_quat" in files:
        root_pos = np.asarray(d["root_pos"], dtype=np.float64)
        root_quat = np.asarray(d["root_quat"], dtype=np.float64)
    elif "body_pos_w" in files and "body_quat_w" in files:
        root_pos = np.asarray(d["body_pos_w"][:, 0], dtype=np.float64)
        root_quat = np.asarray(d["body_quat_w"][:, 0], dtype=np.float64)
    else:
        raise KeyError(f"Missing root pose in {motion_path}; keys={sorted(files)}")

    source_format = "s0_pack" if "sparse5_pos_w" in files else "s0_raw"

    if "joint_names" in files:
        src_names = [str(x) for x in np.asarray(d["joint_names"]).tolist()]
        if tuple(src_names) != spec.joint_names:
            joint_pos = reorder_joints(joint_pos, src_names, spec.joint_names)
    else:
        # Handle ECHO G1 BFS -> DFS remap
        use_bfs = False
        if joint_order == "bfs":
            use_bfs = True
        elif joint_order == "dfs":
            use_bfs = False
        else:
            body_pos_w = np.asarray(d["body_pos_w"], dtype=np.float64) if "body_pos_w" in files else None
            if spec.name == "unitree_g1" and joint_pos.shape[1] == len(G1_ISAACLAB_BFS_JOINT_NAMES):
                use_bfs = _detect_echo_bfs_vs_dfs(model, spec, root_pos, root_quat, joint_pos, body_pos_w)
        if use_bfs:
            joint_pos = remap_echo_g1_bfs_to_dfs(joint_pos, spec.joint_names)
            source_format = "echo_g1"

    qpos = _build_full_qpos(model, spec.joint_names, root_pos, root_quat, joint_pos)

    sparse5_pos = np.asarray(d["sparse5_pos_w"], dtype=np.float32) if "sparse5_pos_w" in files else None
    sparse5_quat = np.asarray(d["sparse5_quat_w"], dtype=np.float32) if "sparse5_quat_w" in files else None
    cmd_s5_pos, cmd_s5_quat = _extract_commanded_sparse5(d, files, int(qpos.shape[0]))
    tracked_body_pos = None
    if "body_pos_w" in files and "body_names" in files:
        bnames = [str(x) for x in np.asarray(d["body_names"]).tolist()]
        if all(b in bnames for b in spec.tracked_bodies):
            bidx = [bnames.index(b) for b in spec.tracked_bodies]
            tracked_body_pos = np.asarray(d["body_pos_w"][:, bidx, :], dtype=np.float32)

    return LoadedMotion(
        qpos=qpos,
        fps=fps,
        source_format=source_format,
        roto_qa=roto_qa,
        sparse5_pos=sparse5_pos,
        sparse5_quat=sparse5_quat,
        cmd_sparse5_pos=cmd_s5_pos,
        cmd_sparse5_quat=cmd_s5_quat,
        tracked_body_pos=tracked_body_pos,
        terrain_boxes=terrain_boxes,
    )


def compute_sparse5_fk(
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    qpos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame ``(T, 6, 3)`` positions and ``(T, 6, 4)`` wxyz quats for ``spec.sparse5_bodies``."""
    pos, quat, _ = compute_tracked_and_sparse5_fk(model, spec, qpos)
    return pos, quat


def compute_tracked_and_sparse5_fk(
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    qpos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-frame sparse5 ``(T, 6, 3)``, ``(T, 6, 4)`` and tracked-body ``(T, B, 3)`` FK."""
    data = mujoco.MjData(model)
    s5_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.sparse5_bodies]
    if any(b < 0 for b in s5_bids):
        missing = [b for b, bid in zip(spec.sparse5_bodies, s5_bids) if bid < 0]
        raise ValueError(f"[{spec.name}] Missing sparse5 bodies in MJCF: {missing}")
    tb_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.tracked_bodies]
    if any(b < 0 for b in tb_bids):
        missing = [b for b, bid in zip(spec.tracked_bodies, tb_bids) if bid < 0]
        raise ValueError(f"[{spec.name}] Missing tracked bodies in MJCF: {missing}")

    T = int(qpos.shape[0])
    pos = np.zeros((T, 6, 3), dtype=np.float32)
    quat = np.zeros((T, 6, 4), dtype=np.float32)
    tracked_pos = np.zeros((T, len(tb_bids), 3), dtype=np.float32)
    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        for k, bid in enumerate(s5_bids):
            pos[t, k] = data.xpos[bid]
            quat[t, k] = data.xquat[bid]
        for b_i, bid in enumerate(tb_bids):
            tracked_pos[t, b_i] = data.xpos[bid]
    return pos, quat_continuity_wxyz(quat).astype(np.float32), tracked_pos


def resample_indices(
    src_len: int,
    src_fps: float,
    dst_fps: float,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    speed: float = 1.0,
    max_frames: int | None = None,
) -> np.ndarray:
    """Return integer frame indices sampling ``[start_frame, end_frame)`` at ``dst_fps * speed``."""
    s0 = max(0, min(int(start_frame), max(0, src_len - 1)))
    s1 = src_len if end_frame is None else max(s0 + 1, min(int(end_frame), src_len))
    span = max(1, s1 - s0)
    if span == 1:
        n = 1 if max_frames is None else max(1, int(max_frames))
        return np.full(n, s0, dtype=np.int64)
    eff_src_fps = max(1e-3, float(src_fps) * max(1e-3, float(speed)))
    dur = (span - 1) / eff_src_fps
    n_out = max(1, int(math.floor(dur * float(dst_fps) + 1e-9)) + 1)
    if max_frames is not None:
        n_out = min(n_out, max(1, int(max_frames)))
    t_src = np.arange(n_out, dtype=np.float64) * (eff_src_fps / float(dst_fps))
    idx = s0 + np.clip(np.rint(t_src).astype(np.int64), 0, span - 1)
    return idx


# ---------------------------------------------------------------------------
# Physical Feasibility Metrics (roto-style)
# ---------------------------------------------------------------------------


@dataclass
class FeasibilityMetrics:
    self_coll_mm: float
    floor_mm: float
    vel_ratio: float
    slip_cms: float | None
    source: str = "computed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "self_coll_mm": round(float(self.self_coll_mm), 3),
            "floor_mm": round(float(self.floor_mm), 3),
            "vel_ratio": round(float(self.vel_ratio), 3),
            "slip_cms": None if self.slip_cms is None else round(float(self.slip_cms), 3),
            "source": self.source,
        }


def find_self_collision_body_pairs(
    model: mujoco.MjModel,
    *,
    min_joint_distance: int = 3,
) -> set[tuple[int, int]]:
    """Return canonical ``(b1, b2)`` body pairs scored for self-collision (matching roto.collision.tree_pairs)."""
    weld = np.asarray(model.body_weldid, dtype=int)
    parent = np.asarray(model.body_parentid, dtype=int)
    anc: list[list[int]] = [[] for _ in range(model.nbody)]
    for b in range(1, model.nbody):
        cur = int(weld[b])
        while cur != 0:
            anc[b].append(cur)
            cur = int(weld[parent[cur]])

    col_geoms: dict[int, list[int]] = {}
    for b in range(1, model.nbody):
        gs = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == b
            and int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
            and bool(model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        if gs:
            col_geoms[b] = gs

    skip: set[tuple[int, int]] = set()
    for i in range(model.nexclude):
        sig = int(model.exclude_signature[i])
        b1, b2 = sig >> 16, sig & 0xFFFF
        skip.add((min(b1, b2), max(b1, b2)))

    # Exclude pairs already in contact at qpos0 (joint housings / rest overlap)
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    for i in range(data.ncon):
        c = data.contact[i]
        if float(c.dist) < 0.0:
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if b1 > 0 and b2 > 0:
                skip.add((min(b1, b2), max(b1, b2)))

    bodies = sorted(col_geoms.keys())
    valid: set[tuple[int, int]] = set()
    for i, a in enumerate(bodies):
        anc_a_set = set(anc[a])
        for b in bodies[i + 1 :]:
            pair = (a, b)
            if pair in skip:
                continue
            common = next((len(anc[b]) - j for j, x in enumerate(anc[b]) if x in anc_a_set), 0)
            if len(anc[a]) + len(anc[b]) - 2 * common < min_joint_distance:
                continue
            compatible = any(
                (int(model.geom_contype[g1]) & int(model.geom_conaffinity[g2]))
                or (int(model.geom_contype[g2]) & int(model.geom_conaffinity[g1]))
                for g1 in col_geoms[a]
                for g2 in col_geoms[b]
            )
            if compatible:
                valid.add(pair)
    return valid


def _normalize_terrain_aabbs(terrain_boxes: np.ndarray | None) -> np.ndarray:
    """Convert ``terrain_boxes`` ``(B, 8, 3)`` corners or ``(B, 6)`` ``[lo, hi]`` into ``(B, 6)`` AABBs."""
    if terrain_boxes is None:
        return np.zeros((0, 6), dtype=np.float64)
    arr = np.asarray(terrain_boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 6), dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        lo = np.min(arr, axis=1)
        hi = np.max(arr, axis=1)
        return np.concatenate([lo, hi], axis=1)
    if arr.ndim == 2 and arr.shape[1] == 6:
        return arr.copy()
    raise ValueError(f"Unsupported terrain_boxes shape {arr.shape}; expected (B, 8, 3) or (B, 6)")


def _extract_model_terrain_aabbs(model: mujoco.MjModel) -> np.ndarray:
    """Extract ``(B, 6)`` world-frame AABBs for any non-plane static terrain geoms attached to worldbody."""
    aabbs: list[np.ndarray] = []
    data: mujoco.MjData | None = None
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != 0:
            continue
        gtype = int(model.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if data is None:
            data = mujoco.MjData(model)
            mujoco.mj_kinematics(model, data)
        center = data.geom_xpos[gid]
        rot = data.geom_xmat[gid].reshape(3, 3)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = np.sum(np.abs(rot) * model.geom_size[gid][None, :], axis=1)
            aabbs.append(np.concatenate([center - half, center + half]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            if mid >= 0:
                adr = int(model.mesh_vertadr[mid])
                num = int(model.mesh_vertnum[mid])
                if num > 0:
                    verts_w = model.mesh_vert[adr : adr + num] @ rot.T + center[None, :]
                    aabbs.append(np.concatenate([np.min(verts_w, axis=0), np.max(verts_w, axis=0)]))
    return np.stack(aabbs, axis=0) if aabbs else np.zeros((0, 6), dtype=np.float64)


def terrain_surface_height(xy: np.ndarray, terrain_aabbs: np.ndarray | None) -> np.ndarray:
    """Return rendered terrain surface height ``z >= 0`` at horizontal world coordinates ``xy`` ``(..., 2)``."""
    pts = np.asarray(xy, dtype=np.float64)
    shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    z = np.zeros(flat.shape[0], dtype=np.float64)
    if terrain_aabbs is not None and terrain_aabbs.shape[0] > 0:
        inside = (
            (flat[:, 0:1] >= terrain_aabbs[None, :, 0])
            & (flat[:, 0:1] <= terrain_aabbs[None, :, 3])
            & (flat[:, 1:2] >= terrain_aabbs[None, :, 1])
            & (flat[:, 1:2] <= terrain_aabbs[None, :, 4])
        )
        box_z = np.where(inside, terrain_aabbs[None, :, 5], 0.0)
        z = np.maximum(0.0, np.max(box_z, axis=1))
    return z.reshape(shape)


def _geom_lowest_z(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> float:
    gtype = int(model.geom_type[gid])
    gz = float(data.geom_xpos[gid, 2])
    gsize = model.geom_size[gid]
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return gz - float(gsize[0])
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        rot = data.geom_xmat[gid].reshape(3, 3)
        return gz - (abs(float(rot[2, 2])) * float(gsize[1]) + float(gsize[0]))
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        rot = data.geom_xmat[gid].reshape(3, 3)
        return gz - float(np.sum(np.abs(rot[2, :]) * gsize))
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        rot = data.geom_xmat[gid].reshape(3, 3)
        return gz - (abs(float(rot[2, 2])) * float(gsize[1]) + math.hypot(rot[2, 0], rot[2, 1]) * float(gsize[0]))
    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        rot = data.geom_xmat[gid].reshape(3, 3)
        return gz - float(np.linalg.norm(rot[2, :] * gsize))
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            adr = int(model.mesh_vertadr[mid])
            num = int(model.mesh_vertnum[mid])
            if num > 0:
                verts = model.mesh_vert[adr : adr + num]
                rot_z = data.geom_xmat[gid].reshape(3, 3)[2]
                return gz + float(np.min(verts @ rot_z))
    return gz


def _geom_lowest_point(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> np.ndarray:
    """Return the world-frame ``(x, y, z)`` of the lowest point on collision geom ``gid``."""
    gtype = int(model.geom_type[gid])
    center = data.geom_xpos[gid].copy()
    gsize = model.geom_size[gid]
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return np.array([center[0], center[1], center[2] - float(gsize[0])], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        rot = data.geom_xmat[gid].reshape(3, 3)
        axis = rot[:, 2] * float(gsize[1])
        end = center - axis if axis[2] >= 0.0 else center + axis
        return np.array([end[0], end[1], end[2] - float(gsize[0])], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        rot = data.geom_xmat[gid].reshape(3, 3)
        signs = np.where(rot[2, :] > 1e-9, 1.0, np.where(rot[2, :] < -1e-9, -1.0, 0.0))
        return center - (rot @ (signs * gsize))
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        rot = data.geom_xmat[gid].reshape(3, 3)
        axis_z = float(rot[2, 2])
        sign_z = 1.0 if axis_z > 1e-9 else (-1.0 if axis_z < -1e-9 else 0.0)
        p = center - sign_z * float(gsize[1]) * rot[:, 2]
        e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        d_rim = -e_z + axis_z * rot[:, 2]
        n_rim = float(np.linalg.norm(d_rim))
        if n_rim > 1e-9:
            p = p + float(gsize[0]) * (d_rim / n_rim)
        return p
    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        rot = data.geom_xmat[gid].reshape(3, 3)
        rt_ez = rot[2, :]
        denom = float(np.linalg.norm(rt_ez * gsize))
        if denom > 1e-12:
            return center - (rot @ ((gsize * gsize) * rt_ez)) / denom
        return center
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            adr = int(model.mesh_vertadr[mid])
            num = int(model.mesh_vertnum[mid])
            if num > 0:
                rot = data.geom_xmat[gid].reshape(3, 3)
                verts = model.mesh_vert[adr : adr + num]
                idx = int(np.argmin(verts @ rot[2]))
                return center + (rot @ verts[idx])
    return center


def _hinge_velocity_limits(model: mujoco.MjModel, spec: S0RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(qpos_addrs, vel_limits_rad_s)`` for every hinge joint in ``model``."""
    qadrs: list[int] = []
    vlims: list[float] = []
    # Check roto custom numeric ``velocity_limit/<joint>`` first
    custom_vlim: dict[str, float] = {}
    for nid in range(model.nnumeric):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_NUMERIC, nid) or ""
        if name.startswith("velocity_limit/"):
            jname = name.split("/", 1)[1]
            adr = int(model.numeric_adr[nid])
            custom_vlim[jname] = float(model.numeric_data[adr])

    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname in custom_vlim and custom_vlim[jname] > 0:
            vlim = custom_vlim[jname]
        else:
            try:
                vlim = float(spec.actuator_for_joint(jname).velocity_limit)
            except KeyError:
                vlim = 30.0
        qadrs.append(int(model.jnt_qposadr[jid]))
        vlims.append(max(1e-3, vlim))
    return np.asarray(qadrs, dtype=np.int64), np.asarray(vlims, dtype=np.float64)


def compute_feasibility_metrics(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    fps: float,
    spec: S0RobotSpec,
    *,
    roto_qa: dict[str, Any] | None = None,
    overrides: dict[str, float] | None = None,
    recompute: bool = False,
    terrain_boxes: np.ndarray | None = None,
    stance_tol_m: float = 0.025,
) -> FeasibilityMetrics:
    """Compute exact every-native-frame physical feasibility metrics (Self-Coll, Floor, Vel ratio, Slip)."""
    qpos = np.asarray(qpos, dtype=np.float64)
    T = int(qpos.shape[0])

    # 1. Velocity ratio over full trajectory (fast vectorized numpy)
    qadrs, vlims = _hinge_velocity_limits(model, spec)
    if T > 1 and qadrs.size > 0:
        dq = np.abs(np.diff(qpos[:, qadrs], axis=0)) * float(fps)
        vel_ratio = float(np.max(dq / vlims[None, :]))
    else:
        vel_ratio = 0.0

    # Check if we can read precomputed whole-clip roto QA metrics (unless recompute=True)
    if roto_qa is not None and not recompute:
        sc = roto_qa.get("selfcol_max_mm")
        fl = roto_qa.get("pen_max_mm")
        has_sl_key = ("slip_cms" in roto_qa) or ("ground_slip_cms_mean" in roto_qa)
        sl = roto_qa.get("slip_cms")
        if sl is None or not (isinstance(sl, (int, float)) and np.isfinite(sl)):
            sl = roto_qa.get("ground_slip_cms_mean")
        sl_val: float | None = float(sl) if (isinstance(sl, (int, float)) and np.isfinite(sl)) else None
        if (
            isinstance(sc, (int, float))
            and np.isfinite(sc)
            and isinstance(fl, (int, float))
            and np.isfinite(fl)
            and (sl_val is not None or has_sl_key)
        ):
            m = FeasibilityMetrics(
                self_coll_mm=float(sc),
                floor_mm=float(fl),
                vel_ratio=vel_ratio,
                slip_cms=sl_val,
                source="roto_qa",
            )
            return _apply_metric_overrides(m, overrides)

    # 2. Exact every-native-frame MuJoCo kinematics + collision sweep (never stride/skip frames)
    data = mujoco.MjData(model)
    valid_pairs = find_self_collision_body_pairs(model)
    robot_col_geoms = [
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) > 0
        and int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
        and bool(model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    # Fallback to all non-plane body geoms if model has no collision flags set
    if not robot_col_geoms:
        robot_col_geoms = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) > 0 and int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
        ]

    terrain_aabbs = _normalize_terrain_aabbs(terrain_boxes)
    if terrain_aabbs.shape[0] == 0:
        terrain_aabbs = _extract_model_terrain_aabbs(model)
    has_terrain = terrain_aabbs.shape[0] > 0

    # Match foot bodies (case-insensitive, with ankle_roll fallback for roto MJCFs)
    all_bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
    lower_to_bid = {n.lower(): i for i, n in enumerate(all_bnames) if n}
    foot_bids: list[int] = []
    valid_foot_names: list[str] = []
    for fb in spec.foot_bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fb)
        if bid < 0:
            bid = lower_to_bid.get(fb.lower(), -1)
        if bid >= 0:
            foot_bids.append(bid)
            valid_foot_names.append(all_bnames[bid])
    # Compute sole offset per foot body (using collision geoms OR visual mesh vertices on roto MJCFs)
    sole_offsets = compute_foot_sole_offsets(model, valid_foot_names) if valid_foot_names else {}
    # Refine sole offset from mesh vertices when a body has no primitive collision geom (roto MJCFs)
    tmp_d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, tmp_d)
    for fb, bid in zip(valid_foot_names, foot_bids):
        # Also inspect child body (e.g. ankle_roll_link under ankle_pitch_link on H2 roto MJCF)
        body_set = {bid} | {i for i in range(model.nbody) if int(model.body_parentid[i]) == bid}
        rb = tmp_d.xmat[bid].reshape(3, 3)
        pb = tmp_d.xpos[bid]
        z_min = sole_offsets.get(fb, 0.0)
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) not in body_set:
                continue
            mid = int(model.geom_dataid[g])
            if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and mid >= 0:
                va = int(model.mesh_vertadr[mid])
                vn = int(model.mesh_vertnum[mid])
                verts = model.mesh_vert[va : va + vn]
                if len(verts) > 0:
                    rg = tmp_d.geom_xmat[g].reshape(3, 3)
                    pg = tmp_d.geom_xpos[g]
                    vw = verts @ rg.T + pg
                    vl = (vw - pb) @ rb
                    z_min = min(z_min, float(vl[:, 2].min()))
        sole_offsets[fb] = z_min
    sole_vecs = [np.array([0.0, 0.0, sole_offsets[fb]], dtype=np.float64) for fb in valid_foot_names]

    max_self_coll_m = 0.0
    min_clearance_m = float("inf")
    foot_sole_pos = np.zeros((T, len(foot_bids), 3), dtype=np.float64)

    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)

        # Self-collision penetration depth AND world/terrain contact penetration
        for ci in range(data.ncon):
            c = data.contact[ci]
            if float(c.dist) >= 0.0:
                continue
            b1 = int(model.geom_bodyid[c.geom1])
            b2 = int(model.geom_bodyid[c.geom2])
            if b1 == 0 or b2 == 0:
                # Exact MuJoCo contact penetration against floor/terrain box geoms (catches partial step-edge overlap)
                if has_terrain and float(c.dist) < min_clearance_m:
                    min_clearance_m = float(c.dist)
                continue
            pair = (min(b1, b2), max(b1, b2))
            if pair in valid_pairs:
                max_self_coll_m = max(max_self_coll_m, -float(c.dist))

        # Lowest robot geom clearance relative to rendered terrain surface height (or z = 0 floor)
        if has_terrain:
            for gid in robot_col_geoms:
                pt = _geom_lowest_point(model, data, gid)
                surf_z = float(terrain_surface_height(pt[:2], terrain_aabbs))
                clearance = float(pt[2]) - surf_z
                if clearance < min_clearance_m:
                    min_clearance_m = clearance
        else:
            for gid in robot_col_geoms:
                low = _geom_lowest_z(model, data, gid)
                if low < min_clearance_m:
                    min_clearance_m = low

        # Foot sole tracking for stance slip on every native frame
        for f_i, (bid, svec) in enumerate(zip(foot_bids, sole_vecs)):
            rot = data.xmat[bid].reshape(3, 3)
            foot_sole_pos[t, f_i] = data.xpos[bid] + (rot @ svec)

    floor_mm = max(0.0, -min_clearance_m) * 1000.0 if np.isfinite(min_clearance_m) else 0.0
    self_coll_mm = max_self_coll_m * 1000.0

    # Stance foot horizontal slip speed (cm/s) against real support surface height (NEVER min(z_f))
    slip_means: list[float] = []
    if T > 1 and len(foot_bids) > 0:
        for f_i in range(len(foot_bids)):
            xy_f = foot_sole_pos[:, f_i, :2]
            z_f = foot_sole_pos[:, f_i, 2]
            support_z = terrain_surface_height(xy_f, terrain_aabbs) if has_terrain else np.zeros(T, dtype=np.float64)
            stance = z_f <= (support_z + float(stance_tol_m))
            both = stance[1:] & stance[:-1]
            if np.any(both):
                dxy = np.linalg.norm(np.diff(xy_f, axis=0), axis=-1)
                slip_means.append(float(np.mean(dxy[both])) * float(fps) * 100.0)
    slip_cms: float | None = float(np.mean(slip_means)) if slip_means else None

    m = FeasibilityMetrics(
        self_coll_mm=self_coll_mm,
        floor_mm=floor_mm,
        vel_ratio=vel_ratio,
        slip_cms=slip_cms,
        source="computed",
    )
    return _apply_metric_overrides(m, overrides)


def _apply_metric_overrides(m: FeasibilityMetrics, overrides: dict[str, float] | None) -> FeasibilityMetrics:
    if not overrides:
        return m
    if "slip_cms" in overrides:
        raw_slip = overrides["slip_cms"]
        slip_val: float | None = None if (raw_slip is None or not math.isfinite(float(raw_slip))) else float(raw_slip)
    else:
        slip_val = m.slip_cms
    return FeasibilityMetrics(
        self_coll_mm=float(overrides.get("self_coll_mm", m.self_coll_mm)),
        floor_mm=float(overrides.get("floor_mm", m.floor_mm)),
        vel_ratio=float(overrides.get("vel_ratio", m.vel_ratio)),
        slip_cms=slip_val,
        source="override",
    )


# ---------------------------------------------------------------------------
# Studio MuJoCo Scene Builder & 3D Overlays
# ---------------------------------------------------------------------------


def build_studio_model(
    mjcf_path: Path,
    *,
    cell_width: int,
    cell_height: int,
    terrain_boxes: np.ndarray | None = None,
) -> mujoco.MjModel:
    """Load an MJCF into a bright studio scene (checkerboard ground, soft 3-point lighting, offscreen FBO)."""
    mspec = mujoco.MjSpec.from_file(str(mjcf_path))

    # Ensure offscreen framebuffer is large enough for the requested cell dimensions
    mspec.visual.global_.offwidth = max(int(mspec.visual.global_.offwidth), int(cell_width), 640)
    mspec.visual.global_.offheight = max(int(mspec.visual.global_.offheight), int(cell_height), 480)
    mspec.visual.quality.shadowsize = max(int(mspec.visual.quality.shadowsize), 2048)

    # Soft studio headlight so dark robot parts remain legible
    mspec.visual.headlight.ambient = [0.35, 0.36, 0.39]
    mspec.visual.headlight.diffuse = [0.55, 0.56, 0.58]
    mspec.visual.headlight.specular = [0.22, 0.22, 0.24]

    # Remove any pre-existing skybox texture so our bright studio skybox is guaranteed active
    for existing_tex in list(mspec.textures):
        if existing_tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            mspec.delete(existing_tex)

    # Studio skybox gradient (bright clean studio backdrop)
    sky = mspec.add_texture()
    sky.name = "s0_studio_skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.95, 0.965, 0.985]
    sky.rgb2 = [0.80, 0.85, 0.91]
    sky.width = 512
    sky.height = 3072

    # Crisp studio checkerboard floor texture + material
    ftex = mspec.add_texture()
    ftex.name = "s0_studio_checker_tex"
    ftex.type = mujoco.mjtTexture.mjTEXTURE_2D
    ftex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    ftex.rgb1 = [0.93, 0.945, 0.965]
    ftex.rgb2 = [0.835, 0.865, 0.905]
    ftex.mark = mujoco.mjtMark.mjMARK_EDGE
    ftex.markrgb = [0.75, 0.79, 0.85]
    ftex.width = 512
    ftex.height = 512

    fmat = mspec.add_material()
    fmat.name = "s0_studio_floor_mat"
    if hasattr(fmat, "textures"):
        tlist = list(fmat.textures)
        tlist[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "s0_studio_checker_tex"
        fmat.textures = tlist
    elif hasattr(fmat, "texture"):
        fmat.texture = "s0_studio_checker_tex"
    fmat.texrepeat = [16.0, 16.0]
    fmat.texuniform = True
    fmat.reflectance = 0.08
    fmat.shininess = 0.12
    fmat.specular = 0.10

    # Restyle existing ground plane or add one at z = 0
    planes = [g for g in mspec.worldbody.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    if planes:
        for g in planes:
            g.material = "s0_studio_floor_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]
    else:
        g = mspec.worldbody.add_geom()
        g.name = "s0_studio_ground"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50.0, 50.0, 0.1]
        g.pos = [0.0, 0.0, 0.0]
        g.material = "s0_studio_floor_mat"
        g.rgba = [1.0, 1.0, 1.0, 1.0]
        g.contype = 0
        g.conaffinity = 0

    # Optional PARC terrain boxes from roto clip
    if terrain_boxes is not None and len(terrain_boxes) > 0:
        for i, box in enumerate(terrain_boxes):
            mname = f"s0_terrain_box_{i}"
            mspec.add_mesh(name=mname, uservert=np.asarray(box, dtype=np.float64).ravel())
            tg = mspec.worldbody.add_geom()
            tg.name = f"s0_terrain_geom_{i}"
            tg.type = mujoco.mjtGeom.mjGEOM_MESH
            tg.meshname = mname
            tg.rgba = [0.76, 0.80, 0.85, 1.0]
            tg.contype = 0
            tg.conaffinity = 0

    # Soft studio 3-point lighting
    mspec.worldbody.add_light(
        name="s0_key_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[3.0, -3.5, 5.5],
        dir=[-0.42, 0.48, -0.77],
        diffuse=[0.78, 0.78, 0.76],
        specular=[0.25, 0.25, 0.25],
        ambient=[0.18, 0.19, 0.21],
        castshadow=True,
    )
    mspec.worldbody.add_light(
        name="s0_fill_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-3.5, 2.5, 3.8],
        dir=[0.55, -0.40, -0.73],
        diffuse=[0.32, 0.36, 0.42],
        specular=[0.08, 0.08, 0.10],
        ambient=[0.05, 0.06, 0.08],
        castshadow=False,
    )

    return mspec.compile()


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize_wxyz(np.asarray(q, dtype=np.float64))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_yaw_deg(q: np.ndarray) -> float:
    w, x, y, z = quat_normalize_wxyz(np.asarray(q, dtype=np.float64))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(yaw)


def _append_sphere(scene: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64).reshape(3),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32).reshape(4),
    )
    scene.ngeom += 1


def _append_arrow(
    scene: mujoco.MjvScene,
    p_from: np.ndarray,
    p_to: np.ndarray,
    width: float,
    rgba: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    p0 = np.asarray(p_from, dtype=np.float64).reshape(3)
    p1 = np.asarray(p_to, dtype=np.float64).reshape(3)
    if float(np.linalg.norm(p1 - p0)) < 1e-5:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(mujoco.mjtGeom.mjGEOM_ARROW),
        np.zeros(3, dtype=np.float64),
        p0,
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32).reshape(4),
    )
    mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_ARROW), float(width), p0, p1)
    scene.ngeom += 1


def add_sparse5_overlay(
    scene: mujoco.MjvScene,
    kp_pos: np.ndarray,
    kp_rot: np.ndarray,
    *,
    style: Literal["agent_synth", "tracking"] = "agent_synth",
    axis_len: float = 0.145,
    sphere_r: float = 0.036,
) -> None:
    """Inject 6D sparse5 target spheres + RGB XYZ triad arrows into a MuJoCo ``MjvScene``."""
    colors = SPARSE5_SYNTH_COLORS if style == "agent_synth" else SPARSE5_TRACK_COLORS
    n_kp = min(int(kp_pos.shape[0]), len(colors))
    for k in range(n_kp):
        p = np.asarray(kp_pos[k], dtype=np.float64).reshape(3)
        rot_item = np.asarray(kp_rot[k], dtype=np.float64)
        R = rot_item.reshape(3, 3) if rot_item.size == 9 else _quat_wxyz_to_rotmat(rot_item.reshape(4))
        _append_sphere(scene, p, sphere_r, colors[k])
        for ax in range(3):
            _append_arrow(scene, p, p + axis_len * R[:, ax], width=0.008, rgba=TRIAD_AXIS_COLORS[ax])


def add_trail_overlay(
    scene: mujoco.MjvScene,
    kp_pos_hist: np.ndarray,
    kp_indices: Sequence[int] = (2, 3, 4, 5),
    *,
    max_radius: float = 0.013,
) -> None:
    """Inject short fading trajectory trail spheres on wrists & ankles into ``MjvScene``."""
    n = int(kp_pos_hist.shape[0])
    if n <= 1:
        return
    for k in kp_indices:
        if k >= kp_pos_hist.shape[1]:
            continue
        base_rgb = SPARSE5_TRACK_COLORS[k, :3]
        for i in range(n - 1):
            frac = float(i + 1) / float(n)  # oldest -> newest in (0, 1)
            r = max_radius * (0.35 + 0.65 * frac)
            alpha = 0.12 + 0.68 * (frac**1.4)
            rgba = np.array([base_rgb[0], base_rgb[1], base_rgb[2], alpha], dtype=np.float32)
            _append_sphere(scene, kp_pos_hist[i, k], r, rgba)


def add_push_arrow(scene: mujoco.MjvScene, pelvis_pos: np.ndarray, force_world: Sequence[float]) -> None:
    """Inject a vivid external push force arrow acting on the robot pelvis."""
    f = np.asarray(force_world, dtype=np.float64).reshape(3)
    mag = float(np.linalg.norm(f))
    if mag < 1e-3:
        return
    u = f / mag
    length = float(np.clip(0.18 + 0.004 * mag, 0.22, 0.50))
    p_tip = np.asarray(pelvis_pos, dtype=np.float64).reshape(3)
    p_tail = p_tip - u * length
    _append_arrow(scene, p_tail, p_tip, width=0.018, rgba=np.array([0.98, 0.35, 0.12, 0.95], dtype=np.float32))


class TrackingCamera:
    """Smooth pelvis-following studio camera tuned to robot morphology height."""

    def __init__(self, spec: S0RobotSpec, cfg: CameraConfig, init_pelvis_pos: np.ndarray, init_root_quat: np.ndarray):
        self.cfg = cfg
        self.height_m = float(spec.morphology.height_m)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.elevation = float(cfg.elevation)
        self.cam.distance = float(cfg.distance) if cfg.distance is not None else max(2.15, 2.08 * self.height_m)
        self.yaw0 = _quat_wxyz_to_yaw_deg(init_root_quat)
        self.cam.azimuth = float(cfg.azimuth) if cfg.azimuth is not None else (self.yaw0 + float(cfg.azimuth_offset))

        base_z = float(cfg.lookat_z_ratio) * self.height_m
        self.lookat = np.array([float(init_pelvis_pos[0]), float(init_pelvis_pos[1]), base_z], dtype=np.float64)
        self.init_pelvis_z = float(init_pelvis_pos[2])
        self.base_z = base_z
        self.cam.lookat[:] = self.lookat

    def update(self, pelvis_pos: np.ndarray, root_quat: np.ndarray) -> mujoco.MjvCamera:
        a = float(np.clip(self.cfg.smooth_alpha, 0.01, 1.0))
        target_z = max(0.28 * self.height_m, self.base_z + 0.45 * (float(pelvis_pos[2]) - self.init_pelvis_z))
        target = np.array([float(pelvis_pos[0]), float(pelvis_pos[1]), target_z], dtype=np.float64)
        self.lookat = (1.0 - a) * self.lookat + a * target
        self.cam.lookat[:] = self.lookat
        if self.cfg.follow_yaw and self.cfg.azimuth is None:
            yaw = _quat_wxyz_to_yaw_deg(root_quat)
            self.cam.azimuth = yaw + float(self.cfg.azimuth_offset)
        return self.cam


# ---------------------------------------------------------------------------
# Tracking Mode: Live Closed-Loop Sim2Sim or Recorded Rollout Replay
# ---------------------------------------------------------------------------


@dataclass
class TrackingReference:
    """Canonical resampled reference trajectory for closed-loop tracking rollouts."""

    sparse5_kp: np.ndarray  # (T, 6, 7) pos(3) + wxyz quat(4) at target_fps
    tracked_body_pos: np.ndarray | None  # (T, len(spec.tracked_bodies), 3) at target_fps
    fps: float
    source_format: str
    init_root_pos: np.ndarray | None = None  # (3,)
    init_root_quat: np.ndarray | None = None  # (4,) wxyz
    init_joint_pos: np.ndarray | None = None  # (J,) in spec.joint_names order
    init_root_vel: np.ndarray | None = None  # (6,) [v_world(3), omega_body(3)]
    init_joint_vel: np.ndarray | None = None  # (J,) in spec.joint_names order


def _resample_sparse5_kp(kp: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    arr = np.asarray(kp, dtype=np.float64)
    if arr.shape[0] <= 1 or abs(float(src_fps) - float(dst_fps)) < 1e-3:
        out = arr.copy()
        out[:, :, 3:7] = quat_continuity_wxyz(quat_normalize_wxyz(out[:, :, 3:7]))
        return out.astype(np.float32)
    T_src = arr.shape[0]
    dur = (T_src - 1) / float(src_fps)
    n_dst = max(1, int(math.floor(dur * float(dst_fps) + 1e-9)) + 1)
    t = np.arange(n_dst, dtype=np.float64) * (float(src_fps) / float(dst_fps))
    i0 = np.clip(np.floor(t).astype(np.int64), 0, T_src - 2)
    alpha = np.clip(t - i0.astype(np.float64), 0.0, 1.0)
    pos = arr[i0, :, :3] * (1.0 - alpha[:, None, None]) + arr[i0 + 1, :, :3] * alpha[:, None, None]
    q_cont = quat_continuity_wxyz(quat_normalize_wxyz(arr[:, :, 3:7]))
    quat = quat_continuity_wxyz(quat_slerp_wxyz(q_cont[i0], q_cont[i0 + 1], alpha[:, None]))
    return np.concatenate([pos, quat], axis=-1).astype(np.float32)


def load_tracking_reference(
    motion_path: Path,
    spec: S0RobotSpec,
    *,
    target_fps: float = 50.0,
    joint_order: str = "auto",
) -> TrackingReference:
    """Load any supported motion clip via the canonical named-joint loader and produce FK references.

    Handles ECHO G1 (BFS->DFS remap), native ``roto`` ``qpos`` + ``joint_names`` (including A3 31->29),
    ``s0_pack`` / ``s0_raw`` ``.npz``, LAFAN ``.csv``, and keypoint-only ``sparse5_kp``/``ref_kp`` ``.npz``.
    """
    path = Path(motion_path)
    if path.suffix.lower() == ".npz":
        d = np.load(path, allow_pickle=True)
        files = set(d.files)
        if ("qpos" not in files and "joint_pos" not in files) and ("sparse5_kp" in files or "ref_kp" in files):
            key = "sparse5_kp" if "sparse5_kp" in files else "ref_kp"
            fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else float(target_fps)
            kp = np.asarray(d[key], dtype=np.float32)
            if kp.ndim == 2 and kp.shape[1] == 42:
                kp = kp.reshape(-1, 6, 7)
            kp_res = _resample_sparse5_kp(kp, fps, target_fps)
            return TrackingReference(
                sparse5_kp=kp_res,
                tracked_body_pos=None,
                fps=float(target_fps),
                source_format="sparse5_kp",
            )

    clean_model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    loaded = load_kinematic_motion(path, clean_model, spec, joint_order=joint_order)
    qpos_idx, jnt_ids = build_mj_joint_qpos_indices(clean_model, spec.joint_names)
    dof_idx = np.array([int(clean_model.jnt_dofadr[jid]) for jid in jnt_ids], dtype=np.int64)

    root_pos_src = loaded.qpos[:, 0:3]
    root_quat_src = loaded.qpos[:, 3:7]
    joint_pos_src = loaded.qpos[:, qpos_idx]

    root_pos, root_quat, joint_pos = resample_motion(
        root_pos_src,
        root_quat_src,
        joint_pos_src,
        loaded.fps,
        target_fps=float(target_fps),
    )
    qpos_ref = _build_full_qpos(clean_model, spec.joint_names, root_pos, root_quat, joint_pos)
    s5_pos, s5_quat, tracked_pos = compute_tracked_and_sparse5_fk(clean_model, spec, qpos_ref)
    sparse5_kp = np.concatenate([s5_pos, s5_quat], axis=-1).astype(np.float32)

    qvel0 = np.zeros(clean_model.nv, dtype=np.float64)
    if len(qpos_ref) >= 2:
        mujoco.mj_differentiatePos(clean_model, qvel0, 1.0 / float(target_fps), qpos_ref[0], qpos_ref[1])

    return TrackingReference(
        sparse5_kp=sparse5_kp,
        tracked_body_pos=tracked_pos,
        fps=float(target_fps),
        source_format=loaded.source_format,
        init_root_pos=qpos_ref[0, 0:3].copy(),
        init_root_quat=qpos_ref[0, 3:7].copy(),
        init_joint_pos=qpos_ref[0, qpos_idx].copy(),
        init_root_vel=qvel0[0:6].copy(),
        init_joint_vel=qvel0[dof_idx].copy(),
    )


@dataclass
class TrackingRollout:
    robot_qpos: np.ndarray  # (T, model.nq)
    ref_kp_pos: np.ndarray  # (T, 6, 3)
    ref_kp_rot: np.ndarray  # (T, 6, 4) wxyz or (T, 6, 3, 3)
    mpjpe_mm: np.ndarray | None  # (T,) real tracked-body MPJPE, or None when full-body ref is unavailable
    kp_err_mm: np.ndarray  # (T,)
    fps: float
    closed_chain: bool
    fell: bool = False
    has_policy: bool = True
    push_step_range: tuple[int, int] | None = None
    push_force_world: tuple[float, float, float] | None = None


def _load_recorded_rollout(
    rollout_path: Path,
    model: mujoco.MjModel,
    spec: S0RobotSpec,
    cell: CellConfig,
) -> TrackingRollout:
    d = np.load(rollout_path, allow_pickle=True)
    files = set(d.files)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 50.0

    if "robot_qpos" in files:
        qpos = np.asarray(d["robot_qpos"], dtype=np.float64)
    elif "qpos" in files:
        qpos = np.asarray(d["qpos"], dtype=np.float64)
    else:
        raise KeyError(f"Recorded rollout {rollout_path} missing 'robot_qpos' (or 'qpos').")

    T = int(qpos.shape[0])
    if "ref_kp_pos" in files:
        ref_kp_pos = np.asarray(d["ref_kp_pos"], dtype=np.float32)
        if "ref_kp_rot" in files:
            ref_kp_rot = np.asarray(d["ref_kp_rot"], dtype=np.float32)
        else:
            ref_kp_rot = np.zeros((T, 6, 4), dtype=np.float32)
            ref_kp_rot[..., 0] = 1.0
    elif "ref_kp" in files:
        ref_kp = np.asarray(d["ref_kp"], dtype=np.float32).reshape(T, 6, 7)
        ref_kp_pos = ref_kp[:, :, :3]
        ref_kp_rot = ref_kp[:, :, 3:7]
    else:
        raise KeyError(f"Recorded rollout {rollout_path} missing 'ref_kp_pos' or 'ref_kp'.")

    # Align qpos to model.nq if needed
    if qpos.shape[1] != model.nq:
        raise ValueError(
            f"Recorded rollout robot_qpos dim {qpos.shape[1]} != model.nq {model.nq} for {spec.name} "
            f"(closed_chain={cell.closed_chain})."
        )

    act_s5_pos: np.ndarray | None = None
    act_tracked_pos: np.ndarray | None = None

    if "kp_err_mm" in files:
        raw_kp = np.asarray(d["kp_err_mm"], dtype=np.float32)
        kp_err_mm = np.full(T, float(raw_kp.reshape(-1)[0]), dtype=np.float32) if raw_kp.size == 1 else raw_kp.reshape(T)
    else:
        act_s5_pos, _, act_tracked_pos = compute_tracked_and_sparse5_fk(model, spec, qpos)
        kp_err_mm = (np.mean(np.linalg.norm(act_s5_pos - ref_kp_pos, axis=-1), axis=-1) * 1000.0).astype(np.float32)

    mpjpe_mm: np.ndarray | None = None
    if "mpjpe_mm" in files:
        raw_mpjpe = np.asarray(d["mpjpe_mm"], dtype=np.float32)
        if raw_mpjpe.size > 0 and np.all(np.isfinite(raw_mpjpe)):
            mpjpe_mm = (
                np.full(T, float(raw_mpjpe.reshape(-1)[0]), dtype=np.float32)
                if raw_mpjpe.size == 1
                else raw_mpjpe.reshape(T)
            )
    elif "ref_tracked_body_pos" in files or "ref_body_pos_w" in files:
        ref_key = "ref_tracked_body_pos" if "ref_tracked_body_pos" in files else "ref_body_pos_w"
        ref_tb = np.asarray(d[ref_key], dtype=np.float32)
        if "body_names" in files and ref_tb.ndim == 3:
            bnames = [str(x) for x in np.asarray(d["body_names"]).tolist()]
            if all(b in bnames for b in spec.tracked_bodies):
                ref_tb = ref_tb[:, [bnames.index(b) for b in spec.tracked_bodies], :]
        if ref_tb.shape == (T, len(spec.tracked_bodies), 3):
            if act_tracked_pos is None:
                _, _, act_tracked_pos = compute_tracked_and_sparse5_fk(model, spec, qpos)
            mpjpe_mm = (np.mean(np.linalg.norm(act_tracked_pos - ref_tb, axis=-1), axis=-1) * 1000.0).astype(np.float32)

    if cell.metrics:
        if "kp_err_mm" in cell.metrics:
            kp_err_mm = np.full(T, float(cell.metrics["kp_err_mm"]), dtype=np.float32)
        if "mpjpe_mm" in cell.metrics:
            mpjpe_mm = np.full(T, float(cell.metrics["mpjpe_mm"]), dtype=np.float32)

    return TrackingRollout(
        robot_qpos=qpos,
        ref_kp_pos=ref_kp_pos,
        ref_kp_rot=ref_kp_rot,
        mpjpe_mm=mpjpe_mm,
        kp_err_mm=kp_err_mm,
        fps=fps,
        closed_chain=cell.closed_chain,
        fell=bool(np.asarray(d["fell"]).item()) if "fell" in files else False,
        has_policy=bool(np.asarray(d["has_policy"]).item()) if "has_policy" in files else True,
        push_step_range=cell.push_step_range,
        push_force_world=cell.push_force_world,
    )


def _run_live_tracking_rollout(
    spec: S0RobotSpec,
    cell: CellConfig,
    *,
    max_sim_steps: int | None = None,
    save_path: Path | None = None,
) -> TrackingRollout:
    """Run closed-loop MuJoCo rollout via Sim2SimEvaluator + Sparse5RuntimePolicy."""
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator
    from s0_bridge.sim2sim.suite_tier1 import generate_tier1_tasks

    evaluator = Sim2SimEvaluator(spec, closed_chain=cell.closed_chain)
    policy: Sparse5RuntimePolicy | None = None
    if cell.policy is not None:
        pcfg = Sparse5PolicyConfig.from_yaml(cell.policy)
        policy = Sparse5RuntimePolicy(pcfg, expected_robot=spec.name)

    push_range = cell.push_step_range
    push_force = cell.push_force_world
    ref: TrackingReference | None = None
    ref_tracked_pos: np.ndarray | None = None

    if cell.motion is not None:
        ref = load_tracking_reference(
            cell.motion,
            spec,
            target_fps=evaluator.control_freq_hz,
            joint_order=cell.joint_order,
        )
        ref_traj = ref.sparse5_kp
        ref_tracked_pos = ref.tracked_body_pos
    else:
        standing_kp = evaluator.get_standing_keypoints()
        tasks = generate_tier1_tasks(spec, standing_kp, fps=evaluator.control_freq_hz)
        task_name = cell.tier1_task or "static_hold"
        matched = [t for t in tasks if t.name == task_name]
        if not matched:
            raise ValueError(f"Unknown tier1_task {task_name!r}; available: {[t.name for t in tasks]}")
        task = matched[0]
        ref_traj = task.trajectory
        if push_range is None and task.push_step_range is not None:
            push_range = task.push_step_range
            push_force = task.push_force_world

    T_full = int(ref_traj.shape[0])
    n_steps = T_full if max_sim_steps is None else min(T_full, max(1, int(max_sim_steps)))

    disturb_fn = None
    if push_range is not None and push_force is not None:
        s0, s1 = push_range
        fx, fy, fz = push_force
        pbid = evaluator.pelvis_body_id

        def _disturb(step_idx: int, _m: Any, dat: Any) -> None:
            if s0 <= step_idx < s1:
                dat.xfrc_applied[pbid, 0] += fx
                dat.xfrc_applied[pbid, 1] += fy
                dat.xfrc_applied[pbid, 2] += fz

        disturb_fn = _disturb

    W = policy.W if policy is not None else 10
    kp = policy.cfg.joint_kp if policy is not None else evaluator.kp
    kd = policy.cfg.joint_kd if policy is not None else evaluator.kd
    eff = policy.cfg.effort_limit if policy is not None else evaluator.effort_limit

    # Initialize MuJoCo state from clip's first reference state (root_pos[0], root_quat[0], q[0], root_vel[0], qvel[0])
    if ref is not None and ref.init_root_pos is not None:
        evaluator.reset(
            root_pos=ref.init_root_pos,
            root_quat=ref.init_root_quat,
            joint_pos=ref.init_joint_pos,
        )
        if ref.init_root_vel is not None:
            evaluator.data.qvel[0:6] = np.asarray(ref.init_root_vel, dtype=np.float64)
        if ref.init_joint_vel is not None:
            for i in range(evaluator.J):
                evaluator.data.qvel[evaluator.j_dofadr[i]] = float(ref.init_joint_vel[i])
        mujoco.mj_forward(evaluator.model, evaluator.data)
    else:
        evaluator.reset()
    if policy is not None:
        policy.reset()

    tracked_bids = [mujoco.mj_name2id(evaluator.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.tracked_bodies]
    has_full_body_ref = ref_tracked_pos is not None and all(b >= 0 for b in tracked_bids)

    rec_qpos = np.zeros((n_steps, evaluator.model.nq), dtype=np.float64)
    rec_ref_pos = np.zeros((n_steps, 6, 3), dtype=np.float32)
    rec_ref_rot = np.zeros((n_steps, 6, 4), dtype=np.float32)
    rec_kp_err = np.zeros(n_steps, dtype=np.float32)
    rec_mpjpe: np.ndarray | None = np.zeros(n_steps, dtype=np.float32) if has_full_body_ref else None

    fell = False
    actual_steps = 0
    for t in range(n_steps):
        idx = np.minimum(np.arange(t, t + W + 1), T_full - 1)
        ref_win = ref_traj[idx]
        t_next = min(t + 1, T_full - 1)

        if policy is not None:
            q, qd = evaluator.read_joint_state()
            quat_wxyz, angvel_b = evaluator.read_root_imu()
            q_target, _ = policy.step(q, qd, quat_wxyz, angvel_b, ref_win)
        else:
            q_target = evaluator.default_qpos

        evaluator._apply_pd_and_step(
            q_target,
            kp,
            kd,
            eff,
            wrist_payload_kg=cell.wrist_payload_kg,
            disturbance_fn=disturb_fn,
            step_idx=t,
        )
        # Refresh body poses (xpos, xquat, xmat) after mj_step before scoring post-step state against ref[t + 1]
        mujoco.mj_forward(evaluator.model, evaluator.data)

        rec_qpos[t] = evaluator.data.qpos
        cur_kp = evaluator.read_sparse5_keypoints()
        ref_kp_pos_t = ref_traj[t_next, :, :3].copy()
        ref_kp_rot_t = ref_traj[t_next, :, 3:7].copy()
        ref_tb_t = ref_tracked_pos[t_next].copy() if (rec_mpjpe is not None and ref_tracked_pos is not None) else None

        if cell.anchor_relative:
            # Pelvis-anchor alignment (identical to PartyMimic / eval_benchmark.py):
            # align reference root XY + heading yaw to the robot's current pelvis pose.
            cur_rp = cur_kp[0, :3].astype(np.float64)
            ref_rp = ref_kp_pos_t[0].astype(np.float64)
            R_cur = _quat_wxyz_to_rotmat(cur_kp[0, 3:7])
            R_ref = _quat_wxyz_to_rotmat(ref_kp_rot_t[0])
            dR_full = R_cur @ R_ref.T
            dyaw = math.atan2(float(dR_full[1, 0]), float(dR_full[0, 0]))
            cy, sy = math.cos(dyaw), math.sin(dyaw)
            dR_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            anchor = np.array([cur_rp[0], cur_rp[1], ref_rp[2]], dtype=np.float64)
            ref_kp_pos_t = (anchor[None, :] + (ref_kp_pos_t.astype(np.float64) - ref_rp[None, :]) @ dR_yaw.T).astype(np.float32)
            q_yaw = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
            for k_i in range(ref_kp_rot_t.shape[0]):
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, q_yaw, ref_kp_rot_t[k_i].astype(np.float64))
                ref_kp_rot_t[k_i] = q_out.astype(np.float32)
            if ref_tb_t is not None:
                ref_tb_t = (anchor[None, :] + (ref_tb_t.astype(np.float64) - ref_rp[None, :]) @ dR_yaw.T).astype(np.float32)

        rec_ref_pos[t] = ref_kp_pos_t
        rec_ref_rot[t] = ref_kp_rot_t

        kp_err_m = float(np.mean(np.linalg.norm(cur_kp[:, :3] - ref_kp_pos_t, axis=-1)))
        rec_kp_err[t] = kp_err_m * 1000.0

        if rec_mpjpe is not None and ref_tb_t is not None:
            cur_tb = np.array([evaluator.data.xpos[b] for b in tracked_bids], dtype=np.float32)
            rec_mpjpe[t] = float(np.mean(np.linalg.norm(cur_tb - ref_tb_t, axis=-1))) * 1000.0

        actual_steps = t + 1
        fell_now, _ = evaluator._is_fallen()
        if fell_now:
            fell = True
            break

    rec_qpos = rec_qpos[:actual_steps]
    rec_ref_pos = rec_ref_pos[:actual_steps]
    rec_ref_rot = rec_ref_rot[:actual_steps]
    rec_kp_err = rec_kp_err[:actual_steps]
    if rec_mpjpe is not None:
        rec_mpjpe = rec_mpjpe[:actual_steps]

    if cell.metrics:
        if "kp_err_mm" in cell.metrics:
            rec_kp_err[:] = float(cell.metrics["kp_err_mm"])
        if "mpjpe_mm" in cell.metrics:
            rec_mpjpe = np.full(actual_steps, float(cell.metrics["mpjpe_mm"]), dtype=np.float32)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_payload: dict[str, Any] = {
            "fps": np.float32(evaluator.control_freq_hz),
            "robot_qpos": rec_qpos.astype(np.float32),
            "ref_kp_pos": rec_ref_pos,
            "ref_kp_rot": rec_ref_rot,
            "kp_err_mm": rec_kp_err,
            "fell": np.bool_(fell),
            "closed_chain": np.bool_(cell.closed_chain),
            "has_policy": np.bool_(policy is not None),
        }
        if rec_mpjpe is not None:
            save_payload["mpjpe_mm"] = rec_mpjpe
        np.savez_compressed(save_path, **save_payload)

    return TrackingRollout(
        robot_qpos=rec_qpos,
        ref_kp_pos=rec_ref_pos,
        ref_kp_rot=rec_ref_rot,
        mpjpe_mm=rec_mpjpe,
        kp_err_mm=rec_kp_err,
        fps=float(evaluator.control_freq_hz),
        closed_chain=cell.closed_chain,
        fell=fell,
        has_policy=(policy is not None),
        push_step_range=push_range,
        push_force_world=push_force,
    )


# ---------------------------------------------------------------------------
# Pillow Font & HUD Drawing + Grid Stitching
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)
_REG_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (bold, int(size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = _BOLD_FONT_CANDIDATES if bold else _REG_FONT_CANDIDATES
    for path in candidates:
        if os.path.exists(path):
            try:
                f = ImageFont.truetype(path, int(size))
                _FONT_CACHE[key] = f
                return f
            except Exception:
                continue
    try:
        f = ImageFont.load_default(size=int(size))  # Pillow >= 10.1
    except TypeError:
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: Any,
    *,
    dot_color: tuple[int, int, int, int] | None = None,
    bg_color: tuple[int, int, int, int] = (30, 41, 59, 225),
    text_color: tuple[int, int, int, int] = TEXT_LIGHT,
    pad_x: int = 6,
    pad_y: int = 3,
) -> int:
    tw, th = _text_size(draw, text, font)
    dot_w = 10 if dot_color is not None else 0
    w = pad_x * 2 + dot_w + tw
    h = th + pad_y * 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=max(4, h // 2), fill=bg_color)
    tx = x + pad_x
    if dot_color is not None:
        r = 3
        cy = y + h // 2
        draw.ellipse([tx, cy - r, tx + 2 * r, cy + r], fill=dot_color)
        tx += dot_w
    draw.text((tx, y + pad_y - 1), text, font=font, fill=text_color)
    return w


def _self_coll_color(mm: float) -> tuple[int, int, int, int]:
    if mm <= 0.05:
        return BADGE_GREEN
    if mm <= 2.0:
        return BADGE_AMBER
    return BADGE_RED


def _floor_color(mm: float) -> tuple[int, int, int, int]:
    if mm <= 1.0:
        return BADGE_GREEN
    if mm <= 5.0:
        return BADGE_AMBER
    return BADGE_RED


def _vel_color(ratio: float) -> tuple[int, int, int, int]:
    if ratio <= 1.0:
        return BADGE_GREEN
    if ratio <= 1.25:
        return BADGE_AMBER
    return BADGE_RED


def _slip_color(cms: float | None) -> tuple[int, int, int, int]:
    if cms is None or not math.isfinite(cms):
        return TEXT_MUTED
    if cms <= 5.0:
        return BADGE_GREEN
    if cms <= 15.0:
        return BADGE_AMBER
    return BADGE_RED


def format_slip_text(slip_cms: float | None) -> str:
    if slip_cms is None or not math.isfinite(float(slip_cms)):
        return "Slip: N/A"
    return f"Slip: {float(slip_cms):.1f}cm/s"


def format_tracking_hud_text(
    tracking_mpjpe_mm: float | None,
    tracking_kp_mm: float | None,
) -> str:
    kp_val = 0.0 if tracking_kp_mm is None else float(tracking_kp_mm)
    if tracking_mpjpe_mm is not None and math.isfinite(float(tracking_mpjpe_mm)):
        return f"MPJPE: {float(tracking_mpjpe_mm):.1f} mm | KP: {kp_val:.1f} mm"
    return f"KP: {kp_val:.1f} mm"


def draw_cell_hud(
    frame_rgb: np.ndarray,
    *,
    mode: RenderMode,
    top_title: str = "",
    top_badge: str = "",
    top_badge_color: tuple[int, int, int, int] = BADGE_CYAN,
    feasibility: FeasibilityMetrics | None = None,
    tracking_mpjpe_mm: float | None = None,
    tracking_kp_mm: float | None = None,
    capability: str = "",
    synth_badge: str = "Sparse5 FK",
    synth_caption: str = "",
) -> Image.Image:
    """Composite crisp dark-translucent top header bar and bottom metric pill bar onto a cell frame."""
    base = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    W, H = base.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    scale = max(0.75, min(1.35, W / 384.0))
    f_title = load_font(max(10, int(round(13 * scale))), bold=True)
    f_pill = load_font(max(9, int(round(10.5 * scale))), bold=True)
    f_small = load_font(max(9, int(round(10 * scale))), bold=False)

    # Top header bar
    if top_title or top_badge:
        top_h = max(24, int(round(26 * scale)))
        draw.rectangle([0, 0, W, top_h], fill=HUD_BG_TOP)
        if top_title:
            draw.text((8, max(3, (top_h - _text_size(draw, top_title, f_title)[1]) // 2 - 1)), top_title, font=f_title, fill=TEXT_LIGHT)
        if top_badge:
            bw, bh = _text_size(draw, top_badge, f_pill)
            pw = bw + 12
            ph = bh + 6
            px = max(6, W - pw - 6)
            py = max(2, (top_h - ph) // 2)
            draw.rounded_rectangle([px, py, px + pw, py + ph], radius=ph // 2, fill=(30, 41, 59, 235), outline=top_badge_color, width=1)
            draw.text((px + 6, py + 2), top_badge, font=f_pill, fill=top_badge_color)

    # Bottom metric pill bar
    if mode == "retarget" and feasibility is not None:
        pills = [
            (f"Self-Coll: {feasibility.self_coll_mm:.1f}mm", _self_coll_color(feasibility.self_coll_mm)),
            (f"Floor: {feasibility.floor_mm:.1f}mm", _floor_color(feasibility.floor_mm)),
            (f"Vel: {feasibility.vel_ratio:.2f}x", _vel_color(feasibility.vel_ratio)),
            (format_slip_text(feasibility.slip_cms), _slip_color(feasibility.slip_cms)),
        ]
        # Auto-wrap cleanly into 1 or 2 rows depending on cell width
        pill_h = _text_size(draw, "Ag", f_pill)[1] + 6
        gap = 5
        rows_layout: list[list[tuple[str, tuple[int, int, int, int], int]]] = [[]]
        cur_w = 6
        for txt, col in pills:
            est_w = _text_size(draw, txt, f_pill)[0] + 22
            if rows_layout[-1] and cur_w + est_w + 6 > W:
                rows_layout.append([])
                cur_w = 6
            rows_layout[-1].append((txt, col, est_w))
            cur_w += est_w + gap

        bot_h = len(rows_layout) * (pill_h + 4) + 6
        y0 = H - bot_h
        draw.rectangle([0, y0, W, H], fill=HUD_BG_BOT)
        for r_i, r_items in enumerate(rows_layout):
            x = 6
            y = y0 + 4 + r_i * (pill_h + 4)
            for txt, dot_col, _ in r_items:
                w_used = _draw_pill(draw, x, y, txt, f_pill, dot_color=dot_col, pad_x=5, pad_y=3)
                x += w_used + gap

    elif mode == "agent_synth":
        bot_h = max(24, int(round(26 * scale)))
        y0 = H - bot_h
        draw.rectangle([0, y0, W, H], fill=HUD_BG_BOT)
        x = 6
        py = y0 + max(2, (bot_h - (_text_size(draw, "Ag", f_pill)[1] + 6)) // 2)
        w1 = _draw_pill(draw, x, py, synth_badge or "Sparse5 FK", f_pill, dot_color=BADGE_EMERALD, pad_x=6, pad_y=3)
        if synth_caption:
            draw.text((x + w1 + 8, py + 3), synth_caption, font=f_small, fill=TEXT_LIGHT)

    elif mode == "tracking":
        kp_val = 0.0 if tracking_kp_mm is None else float(tracking_kp_mm)
        hud_text = format_tracking_hud_text(tracking_mpjpe_mm, tracking_kp_mm)
        pill_h = _text_size(draw, "Ag", f_pill)[1] + 6
        need_two_rows = bool(capability) and (_text_size(draw, hud_text + capability, f_pill)[0] + 54 > W)
        bot_h = (2 * (pill_h + 4) + 6) if need_two_rows else (pill_h + 10)
        y0 = H - bot_h
        draw.rectangle([0, y0, W, H], fill=HUD_BG_BOT)
        dot_c = BADGE_GREEN if kp_val <= 45.0 else (BADGE_AMBER if kp_val <= 90.0 else BADGE_RED)
        w1 = _draw_pill(draw, 6, y0 + 5, hud_text, f_pill, dot_color=dot_c, pad_x=6, pad_y=3)
        if capability:
            if need_two_rows:
                _draw_pill(draw, 6, y0 + 5 + pill_h + 4, capability, f_pill, dot_color=BADGE_CYAN, pad_x=6, pad_y=3)
            else:
                _draw_pill(draw, 6 + w1 + 6, y0 + 5, capability, f_pill, dot_color=BADGE_CYAN, pad_x=6, pad_y=3)

    return Image.alpha_composite(base, overlay).convert("RGB")


def stitch_grid_frame(
    cell_images: dict[tuple[int, int], Image.Image],
    cfg: GridConfig,
    *,
    divider_px: int = 2,
) -> Image.Image:
    """Stitch per-cell PIL images into a clean mosaic with column headers and left row labels."""
    cw, ch = cfg.cell_width, cfg.cell_height
    has_banner = bool(cfg.title.strip())
    has_col_headers = any(t.strip() for t in cfg.col_titles)
    has_row_labels = any(l.strip() for l in cfg.row_labels)

    banner_h = 44 if has_banner else 0
    col_hdr_h = 30 if has_col_headers else 0
    row_lbl_w = 132 if has_row_labels else 0

    total_w = row_lbl_w + cfg.cols * cw + (cfg.cols - 1) * divider_px + (divider_px if has_row_labels else 0)
    total_h = banner_h + col_hdr_h + cfg.rows * ch + (cfg.rows - 1) * divider_px + (divider_px if has_col_headers else 0)

    canvas = Image.new("RGB", (total_w, total_h), HUD_DIVIDER[:3])
    draw = ImageDraw.Draw(canvas)

    f_banner = load_font(17, bold=True)
    f_sub = load_font(12, bold=False)
    f_col = load_font(13, bold=True)
    f_row = load_font(13, bold=True)
    f_row_sub = load_font(10, bold=False)

    # Optional top banner
    if has_banner:
        draw.rectangle([0, 0, total_w, banner_h], fill=HUD_BANNER_BG[:3])
        draw.text((14, 7), cfg.title, font=f_banner, fill=TEXT_LIGHT[:3])
        if cfg.subtitle:
            draw.text((14, 26), cfg.subtitle, font=f_sub, fill=TEXT_MUTED[:3])

    grid_x0 = row_lbl_w + (divider_px if has_row_labels else 0)
    grid_y0 = banner_h + col_hdr_h + (divider_px if has_col_headers else 0)

    # Corner block
    if has_row_labels and has_col_headers:
        draw.rectangle([0, banner_h, row_lbl_w, banner_h + col_hdr_h], fill=HUD_STRIP_BG[:3])
        mode_tag = cfg.mode.upper().replace("_", " ")
        mw, mh = _text_size(draw, mode_tag, f_row_sub)
        draw.text(((row_lbl_w - mw) // 2, banner_h + (col_hdr_h - mh) // 2), mode_tag, font=f_row_sub, fill=BADGE_CYAN[:3])

    # Column headers
    if has_col_headers:
        for c in range(cfg.cols):
            x = grid_x0 + c * (cw + divider_px)
            draw.rectangle([x, banner_h, x + cw, banner_h + col_hdr_h], fill=HUD_STRIP_BG[:3])
            title = cfg.col_titles[c] if c < len(cfg.col_titles) else ""
            tw, th = _text_size(draw, title, f_col)
            draw.text((x + (cw - tw) // 2, banner_h + (col_hdr_h - th) // 2 - 1), title, font=f_col, fill=TEXT_LIGHT[:3])

    # Left row labels
    if has_row_labels:
        for r in range(cfg.rows):
            y = grid_y0 + r * (ch + divider_px)
            draw.rectangle([0, y, row_lbl_w, y + ch], fill=HUD_STRIP_BG[:3])
            label = cfg.row_labels[r] if r < len(cfg.row_labels) else f"Row {r + 1}"
            sub = cfg.row_subtitles[r] if r < len(cfg.row_subtitles) else ""
            lines = label.split("\n")
            line_heights = [_text_size(draw, ln, f_row)[1] for ln in lines]
            sub_h = _text_size(draw, sub, f_row_sub)[1] if sub else 0
            block_h = sum(line_heights) + max(0, len(lines) - 1) * 4 + (sub_h + 6 if sub else 0)
            cy = y + (ch - block_h) // 2
            for ln, lh in zip(lines, line_heights):
                lw, _ = _text_size(draw, ln, f_row)
                color = BADGE_CYAN[:3] if ln.startswith("[") else TEXT_LIGHT[:3]
                draw.text(((row_lbl_w - lw) // 2, cy), ln, font=f_row, fill=color)
                cy += lh + 4
            if sub:
                sw, _ = _text_size(draw, sub, f_row_sub)
                draw.text(((row_lbl_w - sw) // 2, cy + 2), sub, font=f_row_sub, fill=TEXT_MUTED[:3])

    # Paste cells
    placeholder: Image.Image | None = None
    for r in range(cfg.rows):
        for c in range(cfg.cols):
            x = grid_x0 + c * (cw + divider_px)
            y = grid_y0 + r * (ch + divider_px)
            img = cell_images.get((r, c))
            if img is None:
                if placeholder is None:
                    placeholder = Image.new("RGB", (cw, ch), (22, 30, 46))
                img = placeholder
            elif img.size != (cw, ch):
                img = img.resize((cw, ch), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, y))

    return canvas


# ---------------------------------------------------------------------------
# Animated WebP & Optional MP4 Exporters
# ---------------------------------------------------------------------------


def save_animated_webp(
    frames: Sequence[Image.Image],
    out_path: str | Path,
    *,
    fps: float = 25.0,
    quality: int = 82,
    method: int = 4,
) -> Path:
    """Save RGB PIL frames as a compact 24-bit animated WebP (Pillow primary, ffmpeg libwebp fallback)."""
    if not frames:
        raise ValueError("Cannot save animated WebP from empty frame list.")
    out = Path(out_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(10, int(round(1000.0 / max(1e-3, float(fps)))))

    if pil_features.check("webp"):
        try:
            rgb_frames = [f.convert("RGB") for f in frames]
            rgb_frames[0].save(
                str(out),
                format="WEBP",
                save_all=True,
                append_images=rgb_frames[1:],
                duration=duration_ms,
                loop=0,
                quality=int(quality),
                method=int(method),
            )
            if out.exists() and out.stat().st_size > 0:
                return out
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Neither Pillow webp_anim nor ffmpeg is available to encode animated WebP.")
    w, h = frames[0].size
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.3f}",
        "-i",
        "-",
        "-c:v",
        "libwebp",
        "-lossless",
        "0",
        "-compression_level",
        str(int(method)),
        "-q:v",
        str(int(quality)),
        "-loop",
        "0",
        "-an",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames:
            proc.stdin.write(f.convert("RGB").tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg libwebp encoding failed (rc={ret}): {stderr}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    return out


def save_mp4(
    frames: Sequence[Image.Image],
    out_path: str | Path,
    *,
    fps: float = 25.0,
    crf: int = 20,
) -> Path:
    """Save RGB PIL frames as H.264 MP4 via ffmpeg."""
    if not frames:
        raise ValueError("Cannot save MP4 from empty frame list.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for --mp4 export.")
    out = Path(out_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.3f}",
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-movflags",
        "+faststart",
        "-an",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames:
            proc.stdin.write(f.convert("RGB").tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed (rc={ret}): {stderr}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    return out


# ---------------------------------------------------------------------------
# Per-Cell Rendering Pipeline
# ---------------------------------------------------------------------------


def _render_cell_frames(
    cell: CellConfig,
    cfg: GridConfig,
    *,
    save_rollouts_dir: Path | None = None,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Render all output frames for a single grid cell and return ``(frames, cell_report)``."""
    spec = get_robot_spec(cell.robot)
    mjcf_path = resolve_robot_mjcf(spec, cell)

    max_out_frames = cfg.max_frames
    if cfg.duration_s is not None and cfg.duration_s > 0:
        dur_frames = max(1, int(round(cfg.duration_s * cfg.fps)))
        max_out_frames = dur_frames if max_out_frames is None else min(max_out_frames, dur_frames)

    feasibility: FeasibilityMetrics | None = None
    tracking_rollout: TrackingRollout | None = None
    loaded: LoadedMotion | None = None
    clean_model: mujoco.MjModel | None = None
    sparse5_pos: np.ndarray | None = None
    sparse5_rot: np.ndarray | None = None
    synth_sparse5_is_target: bool = False
    terrain_boxes: np.ndarray | None = None

    if cfg.mode in ("retarget", "agent_synth"):
        if cell.motion is None:
            raise ValueError(f"Cell ({cell.row},{cell.col}) requires 'motion' in mode={cfg.mode!r}.")
        clean_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        loaded = load_kinematic_motion(cell.motion, clean_model, spec, joint_order=cell.joint_order)
        terrain_boxes = loaded.terrain_boxes
        qpos_traj = loaded.qpos
        src_fps = loaded.fps

        if cfg.mode == "agent_synth":
            if loaded.cmd_sparse5_pos is not None and loaded.cmd_sparse5_quat is not None:
                sparse5_pos, sparse5_rot = loaded.cmd_sparse5_pos, loaded.cmd_sparse5_quat
                synth_sparse5_is_target = True
            elif loaded.sparse5_pos is not None and loaded.sparse5_quat is not None:
                sparse5_pos, sparse5_rot = loaded.sparse5_pos, loaded.sparse5_quat
                synth_sparse5_is_target = False
            else:
                sparse5_pos, sparse5_rot = compute_sparse5_fk(clean_model, spec, qpos_traj)
                synth_sparse5_is_target = False
    else:
        # mode == "tracking"
        if cell.rollout is not None:
            clean_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
            tracking_rollout = _load_recorded_rollout(cell.rollout, clean_model, spec, cell)
        else:
            max_sim_steps = None
            if max_out_frames is not None:
                # 50 Hz sim control vs cfg.fps output (include start_frame offset if set)
                max_sim_steps = (
                    max(0, int(cell.start_frame))
                    + int(math.ceil(max_out_frames * (50.0 / max(1e-3, cfg.fps)) * max(0.1, cell.speed)))
                    + 2
                )
            save_p = (
                save_rollouts_dir / f"rollout_r{cell.row}_c{cell.col}_{spec.name}.npz"
                if save_rollouts_dir is not None
                else None
            )
            tracking_rollout = _run_live_tracking_rollout(
                spec,
                cell,
                max_sim_steps=max_sim_steps,
                save_path=save_p,
            )
        qpos_traj = tracking_rollout.robot_qpos
        src_fps = tracking_rollout.fps
        sparse5_pos = tracking_rollout.ref_kp_pos
        sparse5_rot = tracking_rollout.ref_kp_rot

    frame_indices = resample_indices(
        len(qpos_traj),
        src_fps,
        cfg.fps,
        start_frame=cell.start_frame,
        end_frame=cell.end_frame,
        speed=cell.speed,
        max_frames=max_out_frames,
    )

    if cfg.mode == "retarget" and clean_model is not None and loaded is not None:
        uncapped_indices = resample_indices(
            len(qpos_traj),
            src_fps,
            cfg.fps,
            start_frame=0,
            end_frame=None,
            speed=cell.speed,
            max_frames=None,
        )
        is_cropped = (
            int(cell.start_frame) > 0
            or (cell.end_frame is not None and int(cell.end_frame) < len(qpos_traj))
            or len(frame_indices) < len(uncapped_indices)
        )
        if is_cropped:
            s0 = int(np.min(frame_indices))
            s1 = int(np.max(frame_indices)) + 1
        else:
            s0 = 0
            s1 = len(qpos_traj)
        feasibility = compute_feasibility_metrics(
            clean_model,
            qpos_traj[s0:s1],
            src_fps,
            spec,
            roto_qa=None if is_cropped else loaded.roto_qa,
            overrides=cell.metrics,
            recompute=cell.recompute_metrics or is_cropped,
            terrain_boxes=terrain_boxes,
        )

    # Build studio-styled render model and offscreen Renderer
    render_model = build_studio_model(
        mjcf_path,
        cell_width=cfg.cell_width,
        cell_height=cfg.cell_height,
        terrain_boxes=terrain_boxes,
    )
    render_data = mujoco.MjData(render_model)
    pelvis_bid = mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_BODY, spec.sparse5_bodies[0])
    if pelvis_bid < 0:
        pelvis_bid = 1

    # Initialize smooth tracking camera from first sampled frame
    render_data.qpos[:] = qpos_traj[frame_indices[0]]
    mujoco.mj_kinematics(render_model, render_data)
    cam_tracker = TrackingCamera(
        spec,
        cell.camera,
        init_pelvis_pos=render_data.xpos[pelvis_bid].copy(),
        init_root_quat=render_data.xquat[pelvis_bid].copy(),
    )

    top_title = cell.title
    top_badge = ""
    top_badge_color = BADGE_CYAN
    synth_badge = "IK Target" if synth_sparse5_is_target else "Sparse5 FK"
    if cfg.mode == "retarget" and loaded is not None:
        fmt_tag = {"roto": "roto", "echo_g1": "ECHO", "s0_pack": "s0-pack", "s0_raw": "kin", "lafan_csv": "LAFAN"}.get(
            loaded.source_format, loaded.source_format
        )
        top_badge = cell.subtitle or fmt_tag
    elif cfg.mode == "agent_synth":
        top_badge = cell.subtitle or synth_badge
        top_badge_color = BADGE_EMERALD if synth_sparse5_is_target else BADGE_CYAN
    elif cfg.mode == "tracking" and tracking_rollout is not None:
        if not tracking_rollout.has_policy:
            top_badge = "PD Stand Baseline"
            top_badge_color = BADGE_AMBER
            if not top_title:
                if cell.closed_chain:
                    top_title = "Closed-Chain"
                elif cell.wrist_payload_kg > 0:
                    top_title = f"+{cell.wrist_payload_kg:.1f}kg/hand"
        elif cell.closed_chain:
            top_badge = "Closed-Chain"
            top_badge_color = BADGE_EMERALD
        elif cell.wrist_payload_kg > 0:
            top_badge = f"+{cell.wrist_payload_kg:.1f}kg/hand"
            top_badge_color = BADGE_AMBER
        elif cell.subtitle:
            top_badge = cell.subtitle

    capability = cell.capability or (cfg.col_titles[cell.col] if cell.col < len(cfg.col_titles) else "")
    trail_len = max(6, int(round(0.55 * cfg.fps)))
    trail_buf: list[np.ndarray] = []

    frames: list[Image.Image] = []
    with mujoco.Renderer(render_model, height=cfg.cell_height, width=cfg.cell_width) as renderer:
        for t_idx in frame_indices:
            render_data.qpos[:] = qpos_traj[t_idx]
            mujoco.mj_kinematics(render_model, render_data)
            pelvis_pos = render_data.xpos[pelvis_bid].copy()
            pelvis_quat = render_data.xquat[pelvis_bid].copy()
            cam = cam_tracker.update(pelvis_pos, pelvis_quat)

            renderer.update_scene(render_data, camera=cam)

            if cfg.mode == "agent_synth" and sparse5_pos is not None and sparse5_rot is not None:
                add_sparse5_overlay(
                    renderer.scene,
                    sparse5_pos[t_idx],
                    sparse5_rot[t_idx],
                    style="agent_synth",
                    axis_len=0.105 * (spec.morphology.height_m / 1.5),
                    sphere_r=0.022 * (spec.morphology.height_m / 1.5),
                )
            elif cfg.mode == "tracking" and tracking_rollout is not None:
                kp_p = tracking_rollout.ref_kp_pos[t_idx]
                kp_r = tracking_rollout.ref_kp_rot[t_idx]
                trail_buf.append(kp_p.copy())
                if len(trail_buf) > trail_len:
                    trail_buf.pop(0)
                add_trail_overlay(renderer.scene, np.stack(trail_buf, axis=0))
                add_sparse5_overlay(
                    renderer.scene,
                    kp_p,
                    kp_r,
                    style="tracking",
                    axis_len=0.11 * (spec.morphology.height_m / 1.5),
                    sphere_r=0.021 * (spec.morphology.height_m / 1.5),
                )
                if (
                    tracking_rollout.push_step_range is not None
                    and tracking_rollout.push_force_world is not None
                    and tracking_rollout.push_step_range[0] <= int(t_idx) < tracking_rollout.push_step_range[1]
                ):
                    add_push_arrow(renderer.scene, pelvis_pos, tracking_rollout.push_force_world)

            rgb = renderer.render()
            img = draw_cell_hud(
                rgb,
                mode=cfg.mode,
                top_title=top_title,
                top_badge=top_badge,
                top_badge_color=top_badge_color,
                feasibility=feasibility,
                tracking_mpjpe_mm=(
                    float(tracking_rollout.mpjpe_mm[t_idx])
                    if (tracking_rollout is not None and tracking_rollout.mpjpe_mm is not None)
                    else None
                ),
                tracking_kp_mm=float(tracking_rollout.kp_err_mm[t_idx]) if tracking_rollout is not None else None,
                capability=capability,
                synth_badge=synth_badge,
                synth_caption=f"Pelvis z={pelvis_pos[2]:.2f}m" if cfg.mode == "agent_synth" else "",
            )
            frames.append(img)

    report: dict[str, Any] = {
        "row": cell.row,
        "col": cell.col,
        "robot": spec.name,
        "num_frames": len(frames),
        "mjcf": str(mjcf_path),
        "top_badge": top_badge,
    }
    if feasibility is not None:
        report["feasibility"] = feasibility.to_dict()
    if cfg.mode == "agent_synth":
        report["agent_synth"] = {
            "sparse5_source": "commanded_target" if synth_sparse5_is_target else "achieved_fk",
            "badge": synth_badge,
        }
    if tracking_rollout is not None:
        report["tracking"] = {
            "mean_mpjpe_mm": (
                round(float(np.mean(tracking_rollout.mpjpe_mm)), 2)
                if tracking_rollout.mpjpe_mm is not None
                else None
            ),
            "mean_kp_err_mm": round(float(np.mean(tracking_rollout.kp_err_mm)), 2),
            "closed_chain": tracking_rollout.closed_chain,
            "fell": tracking_rollout.fell,
            "has_policy": tracking_rollout.has_policy,
        }
    return frames, report


def render_teaser_grid(
    cfg: GridConfig,
    out_webp: str | Path,
    *,
    out_mp4: str | Path | None = None,
    save_rollouts_dir: Path | None = None,
) -> dict[str, Any]:
    """Render all cells in ``cfg``, stitch into a multi-cell mosaic, and export WebP (+ optional MP4)."""
    per_cell_frames: dict[tuple[int, int], list[Image.Image]] = {}
    cell_reports: list[dict[str, Any]] = []

    for cell in cfg.cells:
        c_frames, c_rep = _render_cell_frames(cell, cfg, save_rollouts_dir=save_rollouts_dir)
        per_cell_frames[(cell.row, cell.col)] = c_frames
        cell_reports.append(c_rep)

    n_frames = max((len(v) for v in per_cell_frames.values()), default=0)
    if cfg.max_frames is not None:
        n_frames = min(n_frames, int(cfg.max_frames))
    if n_frames <= 0:
        raise RuntimeError("No frames rendered for teaser grid.")

    mosaic_frames: list[Image.Image] = []
    for f_i in range(n_frames):
        slot_imgs = {
            pos: flist[f_i % len(flist)]
            for pos, flist in per_cell_frames.items()
            if flist
        }
        mosaic_frames.append(stitch_grid_frame(slot_imgs, cfg))

    webp_path = save_animated_webp(
        mosaic_frames,
        out_webp,
        fps=cfg.fps,
        quality=cfg.quality,
        method=cfg.method,
    )
    mp4_path = save_mp4(mosaic_frames, out_mp4, fps=cfg.fps) if out_mp4 is not None else None

    return {
        "mode": cfg.mode,
        "grid": f"{cfg.rows}x{cfg.cols}",
        "num_frames": len(mosaic_frames),
        "fps": cfg.fps,
        "resolution": list(mosaic_frames[0].size),
        "webp": str(webp_path),
        "webp_bytes": webp_path.stat().st_size,
        "mp4": None if mp4_path is None else str(mp4_path),
        "cells": cell_reports,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_teaser.py",
        description="Unified headless MuJoCo multi-cell animated WebP teaser renderer for s0_playground.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("retarget", "agent_synth", "tracking"),
        default=None,
        help="Rendering mode (overrides 'mode' in --config; default: retarget).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to grid layout JSON config.")
    parser.add_argument("--out", type=Path, required=True, help="Output animated .webp path.")
    parser.add_argument(
        "--mp4",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Optional MP4 export (pass flag alone to save next to --out, or provide explicit .mp4 path).",
    )
    parser.add_argument("--fps", type=float, default=None, help="Output FPS (default: 25 or config value).")
    parser.add_argument("--quality", type=int, default=None, help="WebP quality 0..100 (default: 82).")
    parser.add_argument("--method", type=int, default=None, help="WebP compression method 0..6 (default: 4).")
    parser.add_argument("--cell-width", type=int, default=None, help="Per-cell render width in px (default: 384).")
    parser.add_argument("--cell-height", type=int, default=None, help="Per-cell render height in px (default: 288).")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap total output frames.")
    parser.add_argument("--duration", type=float, default=None, help="Cap output duration in seconds.")
    parser.add_argument(
        "--closed-chain",
        action="store_true",
        help="Default closed_chain=True for tracking cells (e.g. AgiBot A3 eval_closed_chain.xml).",
    )
    parser.add_argument(
        "--gl",
        type=str,
        choices=("auto", "egl", "osmesa", "glfw"),
        default="auto",
        help="MuJoCo OpenGL backend (default: auto -> egl).",
    )
    parser.add_argument(
        "--save-rollouts-dir",
        type=Path,
        default=None,
        help="Optional directory to save live tracking rollouts as .npz for fast re-rendering.",
    )
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON summary report output path.")
    # Quick single-cell CLI convenience (when --config is omitted)
    parser.add_argument("--robot", type=str, default=None, help="Single-cell quick mode: robot name/alias.")
    parser.add_argument("--motion", type=Path, default=None, help="Single-cell quick mode: motion .npz/.csv.")
    parser.add_argument("--policy", type=Path, default=None, help="Single-cell quick mode: policy .yaml.")
    parser.add_argument("--rollout", type=Path, default=None, help="Single-cell quick mode: recorded rollout .npz.")
    parser.add_argument("--tier1-task", type=str, default=None, help="Single-cell quick mode: Tier-1 task name.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    mode_override: RenderMode | None = args.mode  # type: ignore[assignment]

    if args.config is not None:
        cfg = load_grid_config(
            args.config,
            mode_override=mode_override,
            default_closed_chain=bool(args.closed_chain),
        )
    else:
        if args.robot is None:
            raise SystemExit("ERROR: Provide --config <grid.json> or --robot <name> for single-cell rendering.")
        mode: RenderMode = mode_override or "retarget"
        raw_single: dict[str, Any] = {
            "mode": mode,
            "rows": 1,
            "cols": 1,
            "cells": [
                {
                    "row": 0,
                    "col": 0,
                    "robot": args.robot,
                    "motion": None if args.motion is None else str(args.motion),
                    "policy": None if args.policy is None else str(args.policy),
                    "rollout": None if args.rollout is None else str(args.rollout),
                    "tier1_task": args.tier1_task,
                    "closed_chain": bool(args.closed_chain),
                }
            ],
        }
        cfg = parse_grid_config_dict(raw_single, base_dir=Path.cwd(), mode_override=mode)

    if args.fps is not None:
        cfg.fps = float(args.fps)
    if args.quality is not None:
        cfg.quality = int(args.quality)
    if args.method is not None:
        cfg.method = int(args.method)
    if args.cell_width is not None:
        cfg.cell_width = int(args.cell_width)
    if args.cell_height is not None:
        cfg.cell_height = int(args.cell_height)
    if args.max_frames is not None:
        cfg.max_frames = int(args.max_frames)
    if args.duration is not None:
        cfg.duration_s = float(args.duration)

    out_mp4: Path | None = None
    if args.mp4 is not None:
        out_mp4 = args.out.with_suffix(".mp4") if args.mp4 == "__AUTO__" else Path(args.mp4)

    summary = render_teaser_grid(
        cfg,
        args.out,
        out_mp4=out_mp4,
        save_rollouts_dir=args.save_rollouts_dir,
    )
    text = json.dumps(summary, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
