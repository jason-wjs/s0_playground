#!/usr/bin/env python3
"""PartyMimic-style held-out benchmark evaluator for System-0 Playground.

Evaluates one or more checkpoints (``.pt`` via PartyMimic GPU ``TrackingSim`` rollout OR
exported ``.yaml``/``.onnx`` via CPU MuJoCo ``Sim2SimEvaluator``, including AgiBot A3
``--closed-chain``) on a held-out manifest/split JSON grouped by ``subset``.

Metrics:
  - ``mean_body_pos_err_mm`` (unweighted mean over subsets)
  - Per-subset ``body_pos_err_mm`` + ``completion_pct``
  - ``kp_pos_err_mm`` & ``kp_ori_err_deg`` (on ``sparse5`` bodies)
  - Optional Tier-1 stillness slip (``mm/s``) via ``--tier1``
  - Training ``wall_clock_min`` (from ``metrics.jsonl``, ``train_log.csv``, checkpoint, or metadata)

Outputs in ``--out-dir``:
  - ``benchmark.json``
  - ``benchmark_table.md``
  - ``wall_clock_vs_error.png``
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Sequence

import numpy as np

# Configure headless MuJoCo EGL backend before any lazy `import mujoco` when DISPLAY is unset
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

# Allow running directly as `python scripts/eval_benchmark.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TIER1_STILLNESS_STEPS = 150  # 3.0 s @ 50 Hz (shared across GPU & MuJoCo)
TIER1_CONTACT_MARGIN_M = 0.015  # 1.5 cm above standing foot origin height (shared across GPU & MuJoCo)


def _backend_display_name(backend: str | None) -> str:
    mapping = {
        "partymimic_gpu": "GPU-Warp",
        "mujoco_sim2sim": "MuJoCo-Open",
        "mujoco_sim2sim_closed_chain": "MuJoCo-Closed",
    }
    return mapping.get(str(backend or ""), str(backend or "-"))


# ---------------------------------------------------------------------------
# Checkpoint metadata & wall-clock resolution
# ---------------------------------------------------------------------------


def parse_iter_from_name(path: str | Path) -> int | None:
    m = re.search(r"ckpt_(\d+)", Path(path).stem)
    return int(m.group(1)) if m else None


def resolve_wall_clock_min(
    ckpt_path: str | Path,
    *,
    iteration: int | None = None,
    ckpt_wall_s: float | None = None,
    meta_override: dict[str, Any] | None = None,
) -> float | None:
    """Resolve main-loop training wall-clock minutes.

    Priority:
      1. Explicit ``meta_override`` (``--wall-clock-min`` / ``--metadata``)
      2. Embedded checkpoint ``wall_clock_s`` / ``wall_time`` (preferred over external logs)
      3. Matching ``metrics.jsonl`` iteration row
      4. Matching ``train_log.csv`` iteration row
    """
    if meta_override is not None:
        if "wall_clock_min" in meta_override and meta_override["wall_clock_min"] is not None:
            return round(float(meta_override["wall_clock_min"]), 3)
        if "wall_clock_s" in meta_override and meta_override["wall_clock_s"] is not None:
            return round(float(meta_override["wall_clock_s"]) / 60.0, 3)

    # 1. Checkpoint embedded wall_clock_s / wall_time (preferred)
    if ckpt_wall_s is not None and math.isfinite(float(ckpt_wall_s)):
        return round(float(ckpt_wall_s) / 60.0, 3)

    p = Path(ckpt_path).expanduser().resolve()
    run_dir = p.parent
    target_iter = iteration if iteration is not None else parse_iter_from_name(p)

    # 2. metrics.jsonl fallback
    metrics_jsonl = run_dir / "metrics.jsonl"
    if metrics_jsonl.exists():
        rows: list[tuple[int | None, float]] = []
        for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ws = rec.get("wall_clock_s")
            if ws is None and rec.get("wall_h") is not None:
                ws = float(rec["wall_h"]) * 3600.0
            if ws is None:
                continue
            it_v = rec.get("iter", rec.get("iteration"))
            rows.append((int(it_v) if it_v is not None else None, float(ws)))
        if rows:
            if target_iter is not None:
                best = min(
                    rows,
                    key=lambda r: abs((r[0] if r[0] is not None else -10**9) - target_iter),
                )
                return round(best[1] / 60.0, 3)
            return round(rows[-1][1] / 60.0, 3)

    # 3. train_log.csv fallback (PartyMimic native log)
    train_csv = run_dir / "train_log.csv"
    if train_csv.exists():
        csv_rows: list[tuple[int, float]] = []
        with train_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    it_v = int(float(r["iteration"]))
                    wh = float(r["wall_h"])
                    csv_rows.append((it_v, wh * 60.0))
                except (KeyError, ValueError, TypeError):
                    continue
        if csv_rows:
            if target_iter is not None:
                best = min(csv_rows, key=lambda r: abs(r[0] - target_iter))
                return round(best[1], 3)
            return round(csv_rows[-1][1], 3)

    return None


def _parse_ckpt_arg(spec_str: str) -> tuple[str, Path]:
    """Parse ``[label=]path`` into ``(label, Path)``."""
    if "=" in spec_str and not Path(spec_str).exists():
        label, raw_path = spec_str.split("=", 1)
        p = Path(raw_path).expanduser().resolve()
        return label.strip(), p
    p = Path(spec_str).expanduser().resolve()
    label = f"{p.parent.name}/{p.stem}" if p.stem in ("last", "policy") else p.stem
    return label, p


def _resolve_policy_yaml(path: Path) -> Path:
    if path.suffix.lower() in (".yaml", ".yml"):
        return path
    if path.suffix.lower() == ".onnx":
        for cand in (path.with_suffix(".yaml"), path.with_suffix(".yml"), path.parent / "policy.yaml"):
            if cand.exists():
                return cand
    raise FileNotFoundError(f"Could not resolve policy YAML for {path}")


# ---------------------------------------------------------------------------
# Subset aggregation
# ---------------------------------------------------------------------------


def aggregate_clip_metrics(
    per_clip: list[dict[str, Any]],
    subset_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-clip metrics into per-subset summaries and unweighted subset means."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_clip:
        grouped[str(rec["subset"])].append(rec)

    subsets = list(subset_order) if subset_order is not None else sorted(grouped.keys())
    subsets = [s for s in subsets if s in grouped]

    def _mean_valid(vals: Sequence[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return round(float(np.mean(clean)), 2) if clean else None

    per_subset: dict[str, dict[str, Any]] = {}
    for s in subsets:
        items = grouped[s]
        per_subset[s] = {
            "num_clips": len(items),
            "body_pos_err_mm": _mean_valid([x.get("body_pos_err_mm") for x in items]),
            "completion_pct": round(100.0 * float(np.mean([1.0 if x["completed"] else 0.0 for x in items])), 2),
            "mean_progress_pct": round(100.0 * float(np.mean([x["progress"] for x in items])), 2),
            "kp_pos_err_mm": _mean_valid([x.get("kp_pos_err_mm") for x in items]),
            "kp_ori_err_deg": _mean_valid([x.get("kp_ori_err_deg") for x in items]),
        }

    valid_b_sub = [per_subset[s]["body_pos_err_mm"] for s in subsets if per_subset[s]["body_pos_err_mm"] is not None]
    valid_kp_sub = [per_subset[s]["kp_pos_err_mm"] for s in subsets if per_subset[s]["kp_pos_err_mm"] is not None]
    valid_ko_sub = [per_subset[s]["kp_ori_err_deg"] for s in subsets if per_subset[s]["kp_ori_err_deg"] is not None]
    mean_body = float(np.mean(valid_b_sub)) if valid_b_sub else None
    mean_comp = float(np.mean([per_subset[s]["completion_pct"] for s in subsets])) if subsets else 0.0
    mean_kp_pos = float(np.mean(valid_kp_sub)) if valid_kp_sub else None
    mean_kp_ori = float(np.mean(valid_ko_sub)) if valid_ko_sub else None

    return {
        "mean_body_pos_err_mm": round(mean_body, 2) if mean_body is not None else None,
        "mean_completion_pct": round(mean_comp, 2),
        "kp_pos_err_mm": round(mean_kp_pos, 2) if mean_kp_pos is not None else None,
        "kp_ori_err_deg": round(mean_kp_ori, 2) if mean_kp_ori is not None else None,
        "per_subset": per_subset,
    }


# ---------------------------------------------------------------------------
# Shared SO(3) geodesic orientation error (exact atan2, zero floor on GPU & CPU)
# ---------------------------------------------------------------------------


def _rot_angle_deg_torch(Ra: Any, Rb: Any) -> Any:
    """Exact geodesic angle (deg) between rotation matrices ``Ra, Rb (..., 3, 3)`` via ``atan2``."""
    import torch

    R_rel = torch.matmul(Ra.transpose(-1, -2), Rb)
    v = torch.stack(
        (
            R_rel[..., 2, 1] - R_rel[..., 1, 2],
            R_rel[..., 0, 2] - R_rel[..., 2, 0],
            R_rel[..., 1, 0] - R_rel[..., 0, 1],
        ),
        dim=-1,
    )
    sin_t = 0.5 * torch.linalg.norm(v, dim=-1)
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_t = 0.5 * (tr - 1.0)
    return torch.atan2(sin_t, cos_t) * (180.0 / math.pi)


def _rot_angle_deg_np(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Exact geodesic angle (deg) between rotation matrices ``Ra, Rb (3, 3)`` via ``atan2``."""
    R_rel = Ra.T @ Rb
    vx = float(R_rel[2, 1] - R_rel[1, 2])
    vy = float(R_rel[0, 2] - R_rel[2, 0])
    vz = float(R_rel[1, 0] - R_rel[0, 1])
    sin_t = 0.5 * math.sqrt(vx * vx + vy * vy + vz * vz)
    cos_t = 0.5 * (float(R_rel[0, 0] + R_rel[1, 1] + R_rel[2, 2]) - 1.0)
    return math.degrees(math.atan2(sin_t, cos_t))


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q = q / n
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _so3_log_np(R: np.ndarray) -> np.ndarray:
    """Exact SO(3) log map (rotation vector) in float64."""
    v = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    v_norm = float(np.linalg.norm(v))
    sin_t = 0.5 * v_norm
    cos_t = 0.5 * (float(R[0, 0] + R[1, 1] + R[2, 2]) - 1.0)
    theta = math.atan2(sin_t, cos_t)
    if theta < 1e-7:
        return 0.5 * v
    if v_norm > 1e-10:
        return (theta / v_norm) * v
    # Near pi: axis from diagonal of (R + I) / 2
    diag = np.maximum(0.5 * (np.diag(R) + 1.0), 0.0)
    axis = np.sqrt(diag)
    k = int(np.argmax(axis))
    for i in range(3):
        if i != k and R[k, i] < 0.0:
            axis[i] = -axis[i]
    an = float(np.linalg.norm(axis))
    return (theta / max(an, 1e-12)) * axis


def _init_ref_velocities_np(
    rp: np.ndarray,
    rq: np.ndarray,
    jq: np.ndarray,
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute initial frame-0 reference velocities ``(v_world, w_body, qd)`` matching ``MotionLib``."""
    J = int(jq.shape[-1])
    if int(rp.shape[0]) <= 1:
        return (
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.zeros(J, dtype=np.float64),
        )
    v_world = (np.asarray(rp[1], dtype=np.float64) - np.asarray(rp[0], dtype=np.float64)) / dt
    R0 = _quat_to_mat_np(rq[0])
    R1 = _quat_to_mat_np(rq[1])
    w_world = _so3_log_np(R1 @ R0.T) / dt
    w_body = R0.T @ w_world
    qd = (np.asarray(jq[1], dtype=np.float64) - np.asarray(jq[0], dtype=np.float64)) / dt
    return v_world, w_body, qd


# ---------------------------------------------------------------------------
# Evaluation Backend 1: PartyMimic GPU TrackingSim (.pt checkpoints)
# ---------------------------------------------------------------------------


def evaluate_pt_checkpoint(
    ckpt_path: Path,
    entries: list[dict[str, Any]],
    *,
    robot_name: str | None = None,
    device: str = "cuda:0",
    max_batch_envs: int = 256,
    seed: int = 0,
    run_tier1: bool = False,
    terrain_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a PartyMimic ``.pt`` checkpoint on held-out clips via GPU ``TrackingSim``."""
    import torch

    import s0_train.engines.partymimic.grip as grip
    import s0_train.engines.partymimic.networks as networks
    import s0_train.engines.partymimic.terrain as terrain
    from s0_assets.registry import get_robot_spec
    from s0_train.engines.partymimic.dr import XiLayout
    from s0_train.engines.partymimic.env import TrackingSim, make_sim
    from s0_train.engines.partymimic.kinematics import Kinematics
    from s0_train.engines.partymimic.mdp import MDP
    from s0_train.engines.partymimic.motion import MotionLib, make_clip_loader, sparse5_bodies
    from s0_train.engines.partymimic.networks import Policy, policy_kwargs
    from s0_train.engines.partymimic.robot import get_robot
    from s0_train.engines.partymimic.rotations import mm3, mv3, yaw_mat

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)

    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    a_ = ck.get("args", {})
    ckpt_robot = a_.get("robot") or ck.get("robot")
    if robot_name and ckpt_robot:
        if get_robot_spec(str(robot_name)).name != get_robot_spec(str(ckpt_robot)).name:
            raise ValueError(
                f"Checkpoint robot {ckpt_robot!r} does not match requested --robot {robot_name!r}; "
                "cross-robot evaluation is only supported via MuJoCo Sim2Sim ONNX/YAML with --allow-cross-robot"
            )
    eff_robot = robot_name or ckpt_robot
    if not eff_robot:
        raise ValueError(f"Cannot resolve robot for checkpoint {ckpt_path}; pass --robot")
    robot = get_robot(str(eff_robot))
    kin = Kinematics(robot, device)

    terrain.enabled = bool(a_.get("terrain", False))
    grip.enabled = bool(a_.get("grip", False))

    files = [e["path"] for e in entries]
    formats = [e["format"] for e in entries]
    names = [e["name"] for e in entries]
    subsets = [e["subset"] for e in entries]
    file_hashes = [e.get("sha256") for e in entries]
    loader_cache: dict[str, Any] = {}
    loaders = []
    for fm in formats:
        if fm not in loader_cache:
            loader_cache[fm] = make_clip_loader(robot, fmt=fm)
        loaders.append(loader_cache[fm])

    motion = MotionLib(
        files,
        kin,
        device,
        loaders,
        names=names,
        subsets=subsets,
        formats=formats,
        file_hashes=file_hashes,
        robot_name=robot.name,
        joint_names=robot.joint_names,
    )
    interface = a_.get("interface", "joint")
    obs_err = a_.get("obs_err") or "none"
    motion.set_interface(interface, robot.tracked_bodies, obs_err, explicit_sparse5=robot.sparse5_bodies)
    kp_idx = sparse5_bodies(robot.tracked_bodies, explicit=robot.sparse5_bodies)

    if terrain.enabled:
        cand_dirs: list[Path] = []
        if terrain_dir is not None:
            cand_dirs.append(Path(terrain_dir))
        if a_.get("motion_dir"):
            cand_dirs.append(Path(str(a_["motion_dir"])))
        if files:
            cand_dirs.append(Path(files[0]).parent)
        chosen_tdir = next((d for d in cand_dirs if (d / "terrain.json").exists()), cand_dirs[0] if cand_dirs else Path("."))
        motion.set_terrain(str(chosen_tdir))

    K = int(a_.get("goal_frames", 10))
    Hh = int(a_.get("hist", 10))
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in str(a_.get(key, default)).split(","))  # noqa: E731

    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim, robot.sensing)
    pi = Policy(
        mdp.obs_dim,
        motion.goal_dim(K),
        robot.num_joints,
        hist=Hh,
        enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
        dec_hidden=widths("dec_hidden", "2048,1024,512,256"),
        **policy_kwargs(a_, robot),
    ).to(device)
    pi.load_state_dict(ck["pi"])
    pi.eval()

    C = len(entries)
    sim_cfg = make_sim(robot)
    batch_n = min(C, max(1, int(max_batch_envs)))
    env = TrackingSim(sim_cfg, batch_n, robot, motion, mdp, device, eval_mode=True, randomize=False)

    per_clip: list[dict[str, Any]] = []
    with torch.no_grad():
        for c0 in range(0, C, batch_n):
            c1 = min(c0 + batch_n, C)
            m_batch = c1 - c0
            clip_ids = torch.arange(c0, c1, device=device, dtype=torch.long)
            if m_batch < batch_n:
                pad = torch.full((batch_n - m_batch,), c0, device=device, dtype=torch.long)
                clip_of = torch.cat((clip_ids, pad), 0)
            else:
                clip_of = clip_ids

            ids = torch.arange(batch_n, device=device, dtype=torch.long)
            env.done_eval[:] = False
            env.failed_eval[:] = False
            env.reset(ids, motion.clip_start[clip_of].clone())
            clip_start = motion.clip_start[clip_of]
            clip_end = motion.clip_end[clip_of]
            clip_len = motion.clip_len[clip_of]
            max_f = torch.maximum(clip_start, clip_end - 1)

            survived_steps = torch.zeros(batch_n, device=device)
            cnt_body = torch.zeros(batch_n, device=device)
            cnt_kp = torch.zeros(batch_n, device=device)
            cnt_ko = torch.zeros(batch_n, device=device)
            sum_body_mm = torch.zeros(batch_n, device=device)
            sum_kp_mm = torch.zeros(batch_n, device=device)
            sum_kp_deg = torch.zeros(batch_n, device=device)
            hist = None

            while not bool(env.done_eval[:m_batch].all()):
                o = env.observe()
                hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                a = pi(hist, motion.goal(env.f, K))
                alive = ~env.done_eval.clone()
                out = env.step(a)

                # Post-step state compared to reference frame f+1 (clamped to clip_end for 1-frame clips)
                S1 = env.state()
                f_ref = torch.minimum(out["f"] + 1, clip_end)
                p, R, v, w, q, qd = S1
                bp, bR, _, _ = kin.forward(p, R, v, w, q, qd)
                rp, rR = motion.root_p[f_ref], motion.root_R[f_ref]
                mbp, mbR, _, _ = motion.bodies(f_ref)
                dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
                anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
                ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
                ref_bR = mm3(dR.unsqueeze(-3), mbR)

                b_err_mm = (ref_bp - bp).norm(dim=-1).mean(dim=-1) * 1000.0
                k_err_mm = (ref_bp[:, kp_idx] - bp[:, kp_idx]).norm(dim=-1).mean(dim=-1) * 1000.0
                k_ori_deg = _rot_angle_deg_torch(ref_bR[:, kp_idx], bR[:, kp_idx]).mean(dim=-1)

                # Mask only finite, eligible steps before summing (never 0.0 * NaN -> NaN)
                valid_b = alive & torch.isfinite(b_err_mm)
                valid_k = alive & torch.isfinite(k_err_mm)
                valid_o = alive & torch.isfinite(k_ori_deg)
                sum_body_mm += torch.where(valid_b, b_err_mm, torch.zeros_like(b_err_mm))
                cnt_body += valid_b.float()
                sum_kp_mm += torch.where(valid_k, k_err_mm, torch.zeros_like(k_err_mm))
                cnt_kp += valid_k.float()
                sum_kp_deg += torch.where(valid_o, k_ori_deg, torch.zeros_like(k_ori_deg))
                cnt_ko += valid_o.float()
                survived_steps += (alive & ~out["term"]).float()
                env.f = torch.minimum(env.f, max_f)

            cnt_b_list = cnt_body[:m_batch].cpu().tolist()
            cnt_k_list = cnt_kp[:m_batch].cpu().tolist()
            cnt_o_list = cnt_ko[:m_batch].cpu().tolist()
            b_mm_list = (sum_body_mm[:m_batch] / cnt_body[:m_batch].clamp(min=1.0)).cpu().tolist()
            k_mm_list = (sum_kp_mm[:m_batch] / cnt_kp[:m_batch].clamp(min=1.0)).cpu().tolist()
            k_deg_list = (sum_kp_deg[:m_batch] / cnt_ko[:m_batch].clamp(min=1.0)).cpu().tolist()
            failed_list = env.failed_eval[:m_batch].cpu().tolist()
            prog_list = (survived_steps[:m_batch] / (clip_len[:m_batch] - 1).clamp(min=1).float()).clamp(max=1.0).cpu().tolist()

            for loc_i in range(m_batch):
                e_rec = entries[c0 + loc_i]
                per_clip.append(
                    {
                        "clip_id": _entry_clip_id(e_rec),
                        "name": e_rec["name"],
                        "subset": e_rec["subset"],
                        "completed": not bool(failed_list[loc_i]),
                        "progress": float(prog_list[loc_i]),
                        "body_pos_err_mm": float(b_mm_list[loc_i]) if cnt_b_list[loc_i] > 0 else None,
                        "kp_pos_err_mm": float(k_mm_list[loc_i]) if cnt_k_list[loc_i] > 0 else None,
                        "kp_ori_err_deg": float(k_deg_list[loc_i]) if cnt_o_list[loc_i] > 0 else None,
                    }
                )

    raw_wall_s = ck.get("wall_clock_s", ck.get("wall_time"))
    agg = aggregate_clip_metrics(per_clip)

    s0_spec = get_robot_spec(robot.name)
    mean_err = agg["mean_body_pos_err_mm"]
    pct_height = (
        round(float(mean_err) / (s0_spec.morphology.height_m * 10.0), 3)
        if mean_err is not None and s0_spec.morphology.height_m > 0
        else None
    )
    # GPU-Warp lacks CPU MuJoCo motor/self-collision/latency checks; do NOT emit a release hard_gates verdict.
    return {
        "backend": "partymimic_gpu",
        "robot": robot.name,
        "iter": int(ck["iteration"]) if "iteration" in ck else parse_iter_from_name(ckpt_path),
        "ckpt_wall_s": float(raw_wall_s) if raw_wall_s is not None else None,
        "tier1_stillness_slip_mm_s": (
            None
            if not run_tier1
            else _eval_pt_stillness_slip_mm_s(env, pi, robot, K, Hh, device, interface=interface, obs_err=obs_err)
        ),
        "mean_body_pos_err_pct_height": pct_height,
        "hard_gates": None,
        **agg,
        "per_clip": per_clip,
    }


def _eval_pt_stillness_slip_mm_s(
    env: Any,
    pi: Any,
    robot: Any,
    K: int,
    Hh: int,
    device: str,
    *,
    interface: str = "joint",
    obs_err: str = "none",
) -> float:
    """Measure contact-gated stance-foot horizontal slip (mm/s) over 3.0 s on frozen nominal standing pose."""
    import torch

    from s0_assets.registry import get_robot_spec
    import s0_train.engines.partymimic.terrain as terrain
    from s0_assets.registry import get_robot_spec
    from s0_train.engines.partymimic.dr import XiLayout
    from s0_train.engines.partymimic.mdp import MDP
    from s0_train.engines.partymimic.motion import MotionLib, make_clip_loader

    feet = [robot.tracked_bodies.index(b) for b in (robot.foot_bodies or ()) if b in robot.tracked_bodies]
    if not feet:
        return 0.0

    s0_spec = get_robot_spec(robot.name)
    p0 = np.asarray(s0_spec.init_pos, dtype=np.float32).reshape(1, 3)
    q0_quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    jq0 = np.asarray(robot.default_joint_pos_list(), dtype=np.float32).reshape(1, -1)

    with tempfile.TemporaryDirectory(prefix="s0_still_") as td:
        still_npz = Path(td) / "still_stand.npz"
        np.savez_compressed(
            still_npz,
            fps=np.array([50.0], dtype=np.float32),
            root_pos=np.repeat(p0, 2, axis=0),
            root_quat=np.repeat(q0_quat, 2, axis=0),
            joint_pos=np.repeat(jq0, 2, axis=0),
            joint_names=np.asarray(robot.joint_names, dtype=str),
        )
        still_motion = MotionLib(
            [str(still_npz)],
            env.mdp.kin,
            device,
            make_clip_loader(robot, fmt="s0_npz"),
            names=["still_stand"],
            subsets=["tier1"],
            formats=["s0_npz"],
            robot_name=robot.name,
            joint_names=robot.joint_names,
        )
        still_motion.set_interface(interface, robot.tracked_bodies, obs_err, explicit_sparse5=robot.sparse5_bodies)
        if terrain.enabled:
            still_motion.set_terrain(td)

        still_mdp = MDP(
            env.mdp.kin,
            still_motion,
            torch.tensor(robot.default_joint_pos_list(), device=device),
            XiLayout(robot, device).dim,
            robot.sensing,
        )

        orig_motion, orig_mdp = env.motion, env.mdp
        if getattr(orig_motion, "grip_sep", None) is not None:
            still_motion.grip_sep = torch.zeros(still_motion.num_frames, device=device, dtype=orig_motion.grip_sep.dtype)
        try:
            env.motion, env.mdp = still_motion, still_mdp
            with torch.no_grad():
                ids = torch.arange(env.N, device=device, dtype=torch.long)
                zeros = torch.zeros(env.N, dtype=torch.long, device=device)
                env.done_eval[:] = False
                env.failed_eval[:] = False
                env.reset(ids, zeros)

                bp0, _, _, _ = env.mdp.kin.forward(*still_motion.ref_state(torch.zeros(1, dtype=torch.long, device=device)))
                z_stand = bp0[0, feet, 2]

                hist = None
                slips: list[float] = []
                frozen_goal = still_motion.goal(zeros, K)
                for _ in range(TIER1_STILLNESS_STEPS):
                    env.f.zero_()
                    o = env.observe()
                    hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                    a = pi(hist, frozen_goal)
                    out = env.step(a)
                    S1 = env.state()
                    bp, _, bv, _ = env.mdp.kin.forward(*S1)
                    in_contact = bp[0, feet, 2] <= (z_stand + TIER1_CONTACT_MARGIN_M)
                    v_xy_mm = bv[0, feet, :2].norm(dim=-1) * 1000.0
                    if bool(in_contact.any()):
                        vals = v_xy_mm[in_contact]
                        vals = vals[torch.isfinite(vals)]
                        slips.append(float(vals.mean().item()) if vals.numel() > 0 else 0.0)
                    else:
                        slips.append(0.0)
                    if bool(out["term"][0].item()):
                        break
        finally:
            env.motion, env.mdp = orig_motion, orig_mdp
    return round(float(np.mean(slips)), 2) if slips else 0.0


# ---------------------------------------------------------------------------
# Evaluation Backend 2: CPU MuJoCo Sim2Sim (.yaml / .onnx, incl. --closed-chain)
# ---------------------------------------------------------------------------


def _yaw_mat_np(R: np.ndarray) -> np.ndarray:
    fx, fy = float(R[0, 0]), float(R[1, 0])
    n = math.hypot(fx, fy) + 1e-9
    c, s = fx / n, fy / n
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _eval_sim2sim_stillness(evaluator: Any, policy: Any) -> dict[str, Any]:
    """Measure contact-gated stance-foot horizontal slip (mm/s) over 3.0 s on frozen nominal standing pose.

    Guarded against policy exceptions, non-finite actions, and physics blowups so callers preserve all
    other clip diagnostics and fail the stillness hard gate cleanly.
    """
    import mujoco

    if not evaluator.foot_bids:
        return {"slip_mm_s": None, "completed": False, "contact_steps": 0, "failure_code": "NO_FOOT_BODIES"}

    evaluator.reset()
    policy.reset()
    standing_kp = evaluator.read_sparse5_keypoints()
    z_stand = [float(evaluator.data.xpos[bid, 2]) for bid in evaluator.foot_bids]
    ref_root_z = float(standing_kp[0, 2])
    ref_win = np.repeat(standing_kp[None, :, :], policy.W + 1, axis=0)

    cvel = np.zeros(6, dtype=np.float64)
    slips: list[float] = []
    completed = True
    failure_code: str | None = None

    for t in range(TIER1_STILLNESS_STEPS):
        q_s, qd_s = evaluator.read_joint_state()
        quat_s, angvel_b = evaluator.read_root_imu()
        try:
            q_target, _ = evaluator.policy_step(policy, q_s, qd_s, quat_s, angvel_b, ref_win)
        except Exception:
            completed, failure_code = False, "POLICY_ERR"
            break
        if not np.all(np.isfinite(q_target)):
            completed, failure_code = False, "POLICY_ERR"
            break

        evaluator._apply_pd_and_step(q_target, *evaluator.control_gains(policy), step_idx=t)
        mujoco.mj_forward(evaluator.model, evaluator.data)

        q_finite = bool(np.all(np.isfinite(evaluator.data.qpos)) and np.all(np.isfinite(evaluator.data.qvel)))
        blowup = (
            bool(getattr(evaluator, "last_step_blowup", False))
            or (not q_finite)
            or float(np.max(np.abs(evaluator.data.qpos))) > 1e3
            or float(np.max(np.abs(evaluator.data.qvel))) > 1e3
        )
        if blowup:
            completed, failure_code = False, "BLOWUP"
            break

        step_slips: list[float] = []
        for fi, bid in enumerate(evaluator.foot_bids):
            if float(evaluator.data.xpos[bid, 2]) <= z_stand[fi] + TIER1_CONTACT_MARGIN_M:
                mujoco.mj_objectVelocity(evaluator.model, evaluator.data, mujoco.mjtObj.mjOBJ_BODY, bid, cvel, 0)
                w_w = cvel[0:3]
                v_com = cvel[3:6]
                r_off = evaluator.data.xpos[bid] - evaluator.data.xipos[bid]
                v_orig = v_com + np.cross(w_w, r_off)
                speed_mm = float(math.hypot(float(v_orig[0]), float(v_orig[1]))) * 1000.0
                if math.isfinite(speed_mm):
                    step_slips.append(speed_mm)
        if step_slips:
            slips.append(float(np.mean(step_slips)))

        sim_p = evaluator.data.xpos[evaluator.pelvis_body_id]
        sim_R = evaluator.data.xmat[evaluator.pelvis_body_id].reshape(3, 3)
        fall_z = abs(ref_root_z - float(sim_p[2])) > 0.25
        fall_tilt = abs(1.0 - float(sim_R[2, 2])) > 0.8
        if fall_z or fall_tilt:
            completed = False
            failure_code = "FALL_TILT" if fall_tilt else "FALL_Z"
            break

    contact_steps = len(slips)
    slip_mm_s = round(float(np.mean(slips)), 2) if (completed and contact_steps > 0) else None
    return {
        "slip_mm_s": slip_mm_s,
        "completed": completed,
        "contact_steps": contact_steps,
        "failure_code": failure_code,
    }


def _eval_sim2sim_stillness_slip_mm_s(evaluator: Any, policy: Any) -> float | None:
    """Backward-compatible wrapper returning stillness slip (mm/s) or None on failure / zero contact."""
    return _eval_sim2sim_stillness(evaluator, policy)["slip_mm_s"]


# ---------------------------------------------------------------------------
# 5D Evaluation Helpers: Selection, FFT Smoothness, Hard Gates, Contact Sheet
# ---------------------------------------------------------------------------

_ROBUSTNESS_SUBSET_PRIORITY = ("lafan1", "100style", "bones_seed", "motion_decode")
_SELF_COLL_PEN_M = 0.005
_DISTURB_MIN_RECOVERY_STEPS = 25  # >= 0.5 s post-push recovery window at 50 Hz


def _entry_clip_id(e_rec: dict[str, Any]) -> str:
    return str(e_rec.get("clip_id") or e_rec.get("rel_path") or e_rec["path"])


def _quantize_latency_ms(ms: float, physics_freq_hz: float) -> tuple[int, float]:
    """Quantize requested latency (ms) to physics substeps; reject nonzero ms rounding to 0."""
    step_ms = 1000.0 / float(physics_freq_hz)
    substeps = int(round(float(ms) / step_ms))
    if float(ms) > 0.0 and substeps == 0:
        raise ValueError(
            f"Nonzero latency {ms} ms quantizes to 0 substeps at {physics_freq_hz:g} Hz "
            f"(minimum nonzero step is {step_ms:g} ms)"
        )
    return substeps, round(substeps * step_ms, 3)


def _parse_latency_ms(raw: str | Sequence[float]) -> list[float]:
    if isinstance(raw, str):
        vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    else:
        vals = [float(x) for x in raw]
    if not vals:
        return [0.0, 10.0, 20.0]
    for v in vals:
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"Invalid latency value (ms): {v}")
    return vals


def _fmt_latency_key(ms: float) -> str:
    return f"{int(round(ms))}ms" if abs(ms - round(ms)) < 1e-6 else f"{ms:g}ms"


def _even_subsample(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    if cap <= 0 or len(items) <= cap:
        return list(items)
    if cap == 1:
        return [items[0]]
    idxs = [int(round(i * (len(items) - 1) / (cap - 1))) for i in range(cap)]
    return [items[i] for i in idxs]


def _select_fast_proxy_entries(
    entries: list[dict[str, Any]],
    *,
    default_cap: int = 6,
    lafan1_cap: int = 8,
) -> list[dict[str, Any]]:
    """Deterministically cap to a balanced fast screening slice (~25 clips: max 6/subset + up to 8 LAFAN1)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        grouped.setdefault(str(e["subset"]), []).append(e)
    out: list[dict[str, Any]] = []
    for subset, items in grouped.items():
        cap = lafan1_cap if subset.lower() == "lafan1" else default_cap
        out.extend(_even_subsample(items, cap))
    return out


def _select_robustness_probe_entries(
    entries: list[dict[str, Any]],
    *,
    max_clips: int = 8,
    per_subset: int = 2,
) -> list[dict[str, Any]]:
    """Deterministic 8-clip robustness probe (2 per subset prioritizing lafan1, 100style, bones_seed, motion_decode)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        grouped.setdefault(str(e["subset"]), []).append(e)
    ordered_subsets = [s for s in _ROBUSTNESS_SUBSET_PRIORITY if s in grouped]
    ordered_subsets.extend(sorted(s for s in grouped if s not in ordered_subsets))

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()
    for s in ordered_subsets:
        for item in _even_subsample(grouped[s], per_subset):
            if len(chosen) >= max_clips:
                break
            if id(item) not in chosen_ids:
                chosen.append(item)
                chosen_ids.add(id(item))
        if len(chosen) >= max_clips:
            break

    if len(chosen) < min(max_clips, len(entries)):
        for item in entries:
            if len(chosen) >= max_clips:
                break
            if id(item) not in chosen_ids:
                chosen.append(item)
                chosen_ids.add(id(item))
    return chosen


def _compute_hf_action_energy_pct(q_targets: np.ndarray, dt: float, cutoff_hz: float = 8.0) -> float | None:
    """Percentage of Parseval-weighted FFT AC power in ``q_target`` above ``cutoff_hz`` (at 50 Hz, Nyquist 25 Hz)."""
    if q_targets.ndim != 2 or q_targets.shape[0] < 4:
        return None
    N = int(q_targets.shape[0])
    x = q_targets.astype(np.float64) - np.mean(q_targets, axis=0, keepdims=True)
    power = np.abs(np.fft.rfft(x, axis=0)) ** 2
    # One-sided rfft -> two-sided Parseval energy: double interior bins; keep DC (0) & even-N Nyquist (-1) single.
    if N % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0
    freqs = np.fft.rfftfreq(N, d=dt)
    total_p = float(np.sum(power[freqs > 0.0]))
    if total_p <= 1e-12:
        return 0.0
    hf_p = float(np.sum(power[freqs > cutoff_hz]))
    return 100.0 * hf_p / total_p


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def evaluate_hard_gates(res: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Stage-1 CPU MuJoCo deliverable hard gates.

    Every mandatory metric must be present and finite before ``all_passed`` can be ``True``
    (missing metrics evaluate to ``False`` rather than being silently skipped).
    ``lafan1_completion_pct`` is included only when ``lafan1`` is present in ``per_subset``.
    """
    gates: dict[str, Any] = {}

    comp = _finite_float(res.get("mean_completion_pct"))
    gates["completion_pct"] = bool(comp is not None and comp >= 94.0)

    per_sub = res.get("per_subset") or {}
    if "lafan1" in per_sub:
        laf_comp = _finite_float(per_sub["lafan1"].get("completion_pct"))
        gates["lafan1_completion_pct"] = bool(laf_comp is not None and laf_comp >= 80.0)

    err_mm = _finite_float(res.get("mean_body_pos_err_mm"))
    gates["mean_body_pos_err_mm"] = bool(err_mm is not None and err_mm <= 26.0)

    slip = _finite_float(res.get("tier1_stillness_slip_mm_s"))
    raw_ok = res.get("tier1_stillness_completed")
    still_ok = True if ("tier1_stillness_completed" not in res) else bool(raw_ok)
    raw_sc = res.get("tier1_stillness_contact_steps")
    still_contacts = 1 if ("tier1_stillness_contact_steps" not in res) else (int(raw_sc) if raw_sc is not None else 0)
    gates["stillness_slip_mm_s"] = bool(slip is not None and still_ok and still_contacts > 0 and slip <= 3.0)

    lat_sweep = res.get("latency_sweep") or {}
    lat_20 = _finite_float((lat_sweep.get("20ms") or {}).get("completion_pct")) if isinstance(lat_sweep, dict) else None
    gates["latency_20ms_completion_pct"] = bool(lat_20 is not None and lat_20 >= 80.0)

    tsat = _finite_float(res.get("torque_sat_pct"))
    gates["torque_sat_pct"] = bool(tsat is not None and tsat <= 5.0)

    scoll = _finite_float(res.get("self_collision_pct"))
    gates["self_collision_pct"] = bool(scoll is not None and scoll <= 1.0)

    gates["all_passed"] = all(bool(v) for v in gates.values())
    return gates


def _prepare_clip_ref(
    e_rec: dict[str, Any],
    spec: Any,
    ref_model: Any,
    ref_data: Any,
    ref_qpos_adrs: list[int],
    ref_tracked_bids: list[int],
    ref_sparse5_bids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import mujoco
    from s0_train.engines.partymimic.motion import _resample_clip_np, load_clip_arrays

    rp_raw, rq_raw, jq_raw, src_fps = load_clip_arrays(
        e_rec["path"],
        robot_joint_names=spec.joint_names,
        robot_name=spec.name,
        fmt=e_rec.get("format", "auto"),
    )
    rp, rq, jq = _resample_clip_np(rp_raw, rq_raw, jq_raw, src_fps)
    T = int(rp.shape[0])
    B = len(ref_tracked_bids)
    ref_bp = np.zeros((T, B, 3), dtype=np.float64)
    ref_bR = np.zeros((T, B, 3, 3), dtype=np.float64)
    ref_kp = np.zeros((T, 6, 7), dtype=np.float32)

    for t in range(T):
        ref_data.qpos[0:3] = rp[t]
        ref_data.qpos[3:7] = rq[t]
        for j_i, adr in enumerate(ref_qpos_adrs):
            ref_data.qpos[adr] = float(jq[t, j_i])
        mujoco.mj_kinematics(ref_model, ref_data)
        for bi, bid in enumerate(ref_tracked_bids):
            ref_bp[t, bi] = ref_data.xpos[bid]
            ref_bR[t, bi] = ref_data.xmat[bid].reshape(3, 3)
        for ki, bid in enumerate(ref_sparse5_bids):
            ref_kp[t, ki, :3] = ref_data.xpos[bid]
            ref_kp[t, ki, 3:7] = ref_data.xquat[bid]
    return rp, rq, jq, ref_bp, ref_bR, ref_kp


def _rollout_sim2sim_clip(
    evaluator: Any,
    policy: Any,
    e_rec: dict[str, Any],
    ref_bundle: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    sim_tracked_bids: list[int],
    sim_sparse5_bids: list[int],
    kp_in_tracked: list[int],
    z_stand_feet: list[float],
    action_delay_substeps: int = 0,
    wrist_payload_kg: float = 0.0,
    disturbance_fn: Callable[[int, Any, Any], None] | None = None,
    post_disturb_start_step: int | None = None,
    record_qpos: bool = False,
    continue_after_fail_steps: int = 0,
) -> dict[str, Any]:
    """Run a single closed-loop CPU MuJoCo rollout and return tracking + 5D motor safety telemetry."""
    import mujoco
    from s0_train.engines.partymimic.motion import CONTROL_DT

    rp, rq, jq, ref_bp, ref_bR, ref_kp = ref_bundle
    T = int(rp.shape[0])
    W = policy.W
    dt = 1.0 / float(evaluator.control_freq_hz)

    v0_world, w0_body, qd0 = _init_ref_velocities_np(rp, rq, jq, dt=CONTROL_DT)
    evaluator.reset(root_pos=rp[0], root_quat=rq[0], joint_pos=jq[0])
    evaluator.data.qvel[0:3] = v0_world
    evaluator.data.qvel[3:6] = w0_body
    evaluator.data.qvel[evaluator.j_dofadr] = qd0
    mujoco.mj_forward(evaluator.model, evaluator.data)
    policy.reset()

    completed_steps = 0
    fell = False
    failure_code: str | None = None
    t_fail: int | None = None
    post_fail_rem = 0

    body_errs_mm: list[float] = []
    kp_errs_mm: list[float] = []
    kp_ori_errs_deg: list[float] = []
    recovery_kp_errs_mm: list[float] = []
    tracking_errors = []
    sat_ratios: list[float] = []
    q_targets: list[np.ndarray] = []
    self_coll_flags: list[bool] = []
    stance_yaw_rates: list[float] = []
    recorded_frames: list[tuple[int, np.ndarray, float]] = []

    # Track actual foot-ground contacts & previous heading yaw for contact-gated yaw-rate telemetry
    n_feet = len(evaluator.foot_bids)
    init_contacts, _ = evaluator.read_foot_contacts_and_slip()
    prev_foot_contact = [bool(init_contacts[fi]) if fi < len(init_contacts) else False for fi in range(n_feet)]
    prev_foot_yaw: list[float | None] = []
    for fi, bid in enumerate(evaluator.foot_bids):
        if prev_foot_contact[fi]:
            Rf = evaluator.data.xmat[bid].reshape(3, 3)
            prev_foot_yaw.append(math.atan2(float(Rf[1, 0]), float(Rf[0, 0])))
        else:
            prev_foot_yaw.append(None)

    n_steps = max(1, T - 1)
    for t in range(n_steps):
        idx = np.minimum(np.arange(t, t + W + 1), T - 1)
        ref_win = ref_kp[idx]
        q_s, qd_s = evaluator.read_joint_state()
        quat_s, angvel_b = evaluator.read_root_imu()
        try:
            q_target, _ = evaluator.policy_step(policy, q_s, qd_s, quat_s, angvel_b, ref_win)
        except Exception:
            if not fell:
                fell, failure_code, t_fail = True, "POLICY_ERR", int(t)
            break
        if not np.all(np.isfinite(q_target)):
            if not fell:
                fell, failure_code, t_fail = True, "POLICY_ERR", int(t)
            break

        sat = evaluator._apply_pd_and_step(
            q_target,
            *evaluator.control_gains(policy),
            wrist_payload_kg=wrist_payload_kg,
            disturbance_fn=disturbance_fn,
            step_idx=t,
            action_delay_substeps=action_delay_substeps,
        )
        mujoco.mj_forward(evaluator.model, evaluator.data)

        q_finite = bool(np.all(np.isfinite(evaluator.data.qpos)) and np.all(np.isfinite(evaluator.data.qvel)))
        blowup = (
            bool(getattr(evaluator, "last_step_blowup", False))
            or (not q_finite)
            or float(np.max(np.abs(evaluator.data.qpos))) > 1e3
            or float(np.max(np.abs(evaluator.data.qvel))) > 1e3
        )

        f_ref = min(t + 1, T - 1)
        r_p = ref_bp[f_ref, 0]
        r_R = ref_bR[f_ref, 0]
        step_err_mm = float("nan")

        if not blowup:
            sim_p = evaluator.data.xpos[sim_tracked_bids[0]].copy()
            sim_R = evaluator.data.xmat[sim_tracked_bids[0]].reshape(3, 3).copy()
            sim_bp = np.array([evaluator.data.xpos[bid] for bid in sim_tracked_bids], dtype=np.float64)
            sim_kp_p = np.array([evaluator.data.xpos[bid] for bid in sim_sparse5_bids], dtype=np.float64)
            sim_kp_R = np.array([evaluator.data.xmat[bid].reshape(3, 3) for bid in sim_sparse5_bids], dtype=np.float64)

            dR = _yaw_mat_np(sim_R @ r_R.T)
            anchor = np.array([sim_p[0], sim_p[1], r_p[2]], dtype=np.float64)
            ref_bp_anc = anchor[None, :] + (ref_bp[f_ref] - r_p[None, :]) @ dR.T
            ref_kp_anc_p = ref_bp_anc[kp_in_tracked]
            ref_kp_anc_R = np.einsum("ij,kjl->kil", dR, ref_bR[f_ref, kp_in_tracked])

            b_err = float(np.mean(np.linalg.norm(ref_bp_anc - sim_bp, axis=-1))) * 1000.0
            k_err = float(np.mean(np.linalg.norm(ref_kp_anc_p - sim_kp_p, axis=-1))) * 1000.0
            k_ori = float(np.mean([_rot_angle_deg_np(ref_kp_anc_R[k], sim_kp_R[k]) for k in range(6)]))
            step_err_mm = b_err

            if not fell:
                q_targets.append(np.asarray(q_target, dtype=np.float64).copy())
                sat_ratios.append(float(sat))
                step_self_coll = evaluator.has_self_collision(_SELF_COLL_PEN_M)
                self_coll_flags.append(step_self_coll)
                foot_contacts, _ = evaluator.read_foot_contacts_and_slip()
                for fi, bid in enumerate(evaluator.foot_bids):
                    in_con = bool(foot_contacts[fi]) if fi < len(foot_contacts) else False
                    if in_con:
                        Rf = evaluator.data.xmat[bid].reshape(3, 3)
                        yaw_now = math.atan2(float(Rf[1, 0]), float(Rf[0, 0]))
                        if prev_foot_contact[fi] and prev_foot_yaw[fi] is not None:
                            dyaw = math.atan2(
                                math.sin(yaw_now - prev_foot_yaw[fi]),
                                math.cos(yaw_now - prev_foot_yaw[fi]),
                            )
                            yaw_deg_s = abs(math.degrees(dyaw)) / dt
                            if math.isfinite(yaw_deg_s):
                                stance_yaw_rates.append(yaw_deg_s)
                        prev_foot_yaw[fi] = yaw_now
                    else:
                        prev_foot_yaw[fi] = None
                    prev_foot_contact[fi] = in_con

                if math.isfinite(b_err):
                    body_errs_mm.append(b_err)
                    tracking_errors.append((
                        1000 * np.linalg.norm(sim_p - r_p),
                        _rot_angle_deg_np(ref_kp_anc_R[1], sim_kp_R[1]),
                        1000 * np.linalg.norm(ref_kp_anc_p[2:4] - sim_kp_p[2:4], axis=-1).mean(),
                    ))
                if math.isfinite(k_err):
                    kp_errs_mm.append(k_err)
                    if post_disturb_start_step is not None and t >= post_disturb_start_step:
                        recovery_kp_errs_mm.append(k_err)
                if math.isfinite(k_ori):
                    kp_ori_errs_deg.append(k_ori)

            if record_qpos:
                recorded_frames.append((int(t), evaluator.data.qpos.copy(), step_err_mm))

            fall_z = abs(float(r_p[2]) - float(sim_p[2])) > 0.25
            fall_tilt = abs(float(r_R[2, 2]) - float(sim_R[2, 2])) > 0.8
            pm_term = fall_z or fall_tilt
        else:
            if not fell:
                q_targets.append(np.asarray(q_target, dtype=np.float64).copy())
                sat_ratios.append(float(sat))
                self_coll_flags.append(False)
            fall_z, fall_tilt, pm_term = False, False, True

        if fell:
            if blowup:
                break
            post_fail_rem -= 1
            if post_fail_rem <= 0:
                break
            continue

        if pm_term:
            fell = True
            t_fail = int(t)
            if blowup:
                failure_code = "BLOWUP"
            elif any(self_coll_flags[-5:]):
                failure_code = "SELF_COLL_FAIL"
            elif sat_ratios and float(np.mean(sat_ratios[-5:])) >= 0.50:
                failure_code = "TORQUE_SAT_FAIL"
            elif fall_tilt:
                failure_code = "FALL_TILT"
            else:
                failure_code = "FALL_Z"
            if continue_after_fail_steps > 0 and not blowup:
                post_fail_rem = int(continue_after_fail_steps)
                continue
            break
        completed_steps += 1

    # Compute per-clip motor safety & smoothness stats
    rate_sq_sum = 0.0
    rate_count = 0
    action_rate_rms = 0.0
    hf_energy_pct: float | None = None
    if len(q_targets) >= 2:
        q_arr = np.stack(q_targets, axis=0)
        rates = np.diff(q_arr, axis=0) / dt
        rate_sq_sum = float(np.sum(rates * rates))
        rate_count = int(rates.size)
        action_rate_rms = float(math.sqrt(rate_sq_sum / max(1, rate_count)))
        hf_energy_pct = _compute_hf_action_energy_pct(q_arr, dt, cutoff_hz=8.0)

    n_tel = len(sat_ratios)
    torque_sat_pct = round(100.0 * float(np.mean(sat_ratios)), 3) if n_tel > 0 else 0.0
    self_coll_steps = sum(1 for flag in self_coll_flags if flag)
    self_coll_pct = round(100.0 * float(self_coll_steps) / float(max(1, len(self_coll_flags))), 3)
    yaw_rate_mean = round(float(np.mean(stance_yaw_rates)), 2) if stance_yaw_rates else 0.0

    rec: dict[str, Any] = {
        "clip_id": _entry_clip_id(e_rec),
        "name": e_rec["name"],
        "subset": e_rec["subset"],
        "completed": not fell,
        "progress": float(completed_steps) / float(n_steps),
        "body_pos_err_mm": float(np.mean(body_errs_mm)) if body_errs_mm else None,
        "pelvis_pos_err_mm": float(np.mean([x[0] for x in tracking_errors])) if tracking_errors else None,
        "torso_ori_err_deg": float(np.mean([x[1] for x in tracking_errors])) if tracking_errors else None,
        "wrist_pos_err_mm": float(np.mean([x[2] for x in tracking_errors])) if tracking_errors else None,
        "kp_pos_err_mm": float(np.mean(kp_errs_mm)) if kp_errs_mm else None,
        "kp_ori_err_deg": float(np.mean(kp_ori_errs_deg)) if kp_ori_errs_deg else None,
        "failure_code": failure_code,
        "t_fail": t_fail,
        "t_fail_s": round(float(t_fail) * CONTROL_DT, 3) if t_fail is not None else None,
        "torque_sat_pct": torque_sat_pct,
        "action_rate_rms": round(action_rate_rms, 3),
        "hf_action_energy_pct": round(hf_energy_pct, 2) if hf_energy_pct is not None else None,
        "self_collision_pct": self_coll_pct,
        "stance_foot_yaw_rate_deg_s": yaw_rate_mean,
        "_internal": {
            "path": e_rec["path"],
            "rate_sq_sum": rate_sq_sum,
            "rate_count": rate_count,
            "sat_sum": float(np.sum(sat_ratios)),
            "sat_count": n_tel,
            "self_coll_steps": self_coll_steps,
            "self_coll_count": len(self_coll_flags),
            "yaw_sum": float(np.sum(stance_yaw_rates)),
            "yaw_count": len(stance_yaw_rates),
            "recovery_kp_errs_mm": recovery_kp_errs_mm,
            "kp_errs_mm": kp_errs_mm,
            "recorded_frames": recorded_frames,
        },
    }
    return rec


def _eval_sim2sim_disturbance_test(
    evaluator: Any,
    policy: Any,
    spec: Any,
    probe_entries: list[dict[str, Any]],
    ref_loader: Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    sim_tracked_bids: list[int],
    sim_sparse5_bids: list[int],
    kp_in_tracked: list[int],
    z_stand_feet: list[float],
    fallback_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Morphology-normalized wrist point-mass payload (0.75 * spec.wrist_payload_kg/hand) + lateral impulse (dv=0.25 m/s)."""
    import mujoco

    payload_per_hand_kg = round(0.75 * float(spec.morphology.wrist_payload_kg), 4)
    impulse_dv_ms = 0.25
    impulse_dur_s = 0.20
    impulse_steps = max(1, int(round(impulse_dur_s * float(evaluator.control_freq_hz))))
    impulse_force_n = float(spec.morphology.total_mass_kg) * impulse_dv_ms / impulse_dur_s
    pelvis_bid = int(evaluator.pelvis_body_id)
    min_recovery_steps = _DISTURB_MIN_RECOVERY_STEPS
    min_clip_steps = 5 + impulse_steps + min_recovery_steps  # >= 40 steps (0.8 s) to fit push + >= 0.5 s recovery

    def _make_push_fn(start_step: int) -> Callable[[int, Any, Any], None]:
        end_step = start_step + impulse_steps

        def _fn(step_idx: int, _model: Any, data: Any) -> None:
            if start_step <= step_idx < end_step:
                data.xfrc_applied[pelvis_bid, 1] += impulse_force_n

        return _fn

    completed_flags: list[bool] = []
    recovery_errs: list[float] = []

    # Temporarily add wrist payload point masses directly to model.body_mass so BOTH inertia & gravity match dr.py
    saved_body_mass = evaluator.model.body_mass.copy()
    try:
        if payload_per_hand_kg > 0.0:
            for bid in evaluator.wrist_bids:
                evaluator.model.body_mass[bid] += payload_per_hand_kg
            mujoco.mj_setConst(evaluator.model, evaluator.data)

        # 1. Standing hold trial (3.0 s = TIER1_STILLNESS_STEPS, impulse at t = 1.0 s -> steps [50, 60), recovery >= 60)
        evaluator.reset()
        policy.reset()
        standing_kp = evaluator.read_sparse5_keypoints()
        ref_root_z = float(standing_kp[0, 2])
        ref_win = np.repeat(standing_kp[None, :, :], policy.W + 1, axis=0)
        stand_start = 50
        push_stand = _make_push_fn(stand_start)
        stand_fell = False
        stand_post_errs: list[float] = []
        for t in range(TIER1_STILLNESS_STEPS):
            q_s, qd_s = evaluator.read_joint_state()
            quat_s, angvel_b = evaluator.read_root_imu()
            try:
                q_target, _ = evaluator.policy_step(policy, q_s, qd_s, quat_s, angvel_b, ref_win)
            except Exception:
                stand_fell = True
                break
            if not np.all(np.isfinite(q_target)):
                stand_fell = True
                break
            evaluator._apply_pd_and_step(
                q_target,
                *evaluator.control_gains(policy),
                wrist_payload_kg=0.0,  # payload already in model.body_mass
                disturbance_fn=push_stand,
                step_idx=t,
            )
            mujoco.mj_forward(evaluator.model, evaluator.data)
            q_finite = bool(np.all(np.isfinite(evaluator.data.qpos)) and np.all(np.isfinite(evaluator.data.qvel)))
            if (
                bool(getattr(evaluator, "last_step_blowup", False))
                or (not q_finite)
                or float(np.max(np.abs(evaluator.data.qpos))) > 1e3
                or float(np.max(np.abs(evaluator.data.qvel))) > 1e3
            ):
                stand_fell = True
                break
            cur_kp = evaluator.read_sparse5_keypoints()
            sim_p = evaluator.data.xpos[evaluator.pelvis_body_id]
            sim_R = evaluator.data.xmat[evaluator.pelvis_body_id].reshape(3, 3)
            dR = _yaw_mat_np(sim_R)
            anchor = np.array([sim_p[0], sim_p[1], ref_root_z], dtype=np.float64)
            ref_kp_anc = anchor[None, :] + (standing_kp[:, :3].astype(np.float64) - standing_kp[0:1, :3].astype(np.float64)) @ dR.T
            k_err = float(np.mean(np.linalg.norm(ref_kp_anc - cur_kp[:, :3].astype(np.float64), axis=-1))) * 1000.0
            if math.isfinite(k_err) and t >= stand_start + impulse_steps:
                stand_post_errs.append(k_err)
            if abs(ref_root_z - float(sim_p[2])) > 0.25 or abs(1.0 - float(sim_R[2, 2])) > 0.8:
                stand_fell = True
                break
        completed_flags.append(not stand_fell)
        if stand_post_errs:
            recovery_errs.append(float(np.mean(stand_post_errs)))

        # 2. Up to 4 probe clips long enough for full impulse + >= 0.5 s recovery window (1 per subset first)
        cand_pool: list[dict[str, Any]] = list(probe_entries)
        if fallback_entries:
            seen_ids = {_entry_clip_id(e) for e in cand_pool}
            for e in fallback_entries:
                if _entry_clip_id(e) not in seen_ids:
                    cand_pool.append(e)
                    seen_ids.add(_entry_clip_id(e))

        chosen_4: list[tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]] = []
        chosen_ids: set[str] = set()
        seen_sub: set[str] = set()
        for pass_unique_sub in (True, False):
            for e in cand_pool:
                if len(chosen_4) >= 4:
                    break
                cid = _entry_clip_id(e)
                if cid in chosen_ids:
                    continue
                if pass_unique_sub and e["subset"] in seen_sub:
                    continue
                ref_b = ref_loader(e)
                n_steps = max(0, int(ref_b[0].shape[0]) - 1)
                if n_steps < min_clip_steps:
                    continue
                t_start = 50 if n_steps >= 50 + impulse_steps + min_recovery_steps else max(5, (n_steps - impulse_steps - min_recovery_steps) // 2)
                chosen_4.append((e, ref_b, t_start))
                chosen_ids.add(cid)
                seen_sub.add(e["subset"])

        for e_rec, ref_b, t_start in chosen_4:
            rec = _rollout_sim2sim_clip(
                evaluator,
                policy,
                e_rec,
                ref_b,
                sim_tracked_bids=sim_tracked_bids,
                sim_sparse5_bids=sim_sparse5_bids,
                kp_in_tracked=kp_in_tracked,
                z_stand_feet=z_stand_feet,
                wrist_payload_kg=0.0,  # payload already in model.body_mass
                disturbance_fn=_make_push_fn(t_start),
                post_disturb_start_step=t_start + impulse_steps,
            )
            completed_flags.append(bool(rec["completed"]))
            rec_errs = rec["_internal"]["recovery_kp_errs_mm"]
            if rec_errs:
                recovery_errs.append(float(np.mean(rec_errs)))
    finally:
        evaluator.model.body_mass[:] = saved_body_mass
        mujoco.mj_setConst(evaluator.model, evaluator.data)

    return {
        "payload_per_hand_kg": round(payload_per_hand_kg, 3),
        "impulse_dv_ms": impulse_dv_ms,
        "n_trials": len(completed_flags),
        "n_recovery_trials": len(recovery_errs),
        "completion_pct": round(100.0 * float(np.mean([1.0 if ok else 0.0 for ok in completed_flags])), 2),
        "recovery_kp_err_mm": round(float(np.mean(recovery_errs)), 2) if recovery_errs else None,
    }


def _render_failure_contact_sheet(
    evaluator: Any,
    policy: Any,
    spec: Any,
    per_clip: list[dict[str, Any]],
    entry_by_id: dict[str, dict[str, Any]],
    ref_loader: Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    sim_tracked_bids: list[int],
    sim_sparse5_bids: list[int],
    kp_in_tracked: list[int],
    z_stand_feet: list[float],
    out_png: Path,
    label: str = "ckpt",
) -> Path | None:
    """Render Top-4 failure (or worst-error) diagnostic contact sheet via headless MuJoCo + PIL."""
    if not per_clip:
        return None
    import mujoco
    from PIL import Image, ImageDraw
    from s0_train.engines.partymimic.motion import CONTROL_DT

    ranked = sorted(
        per_clip,
        key=lambda r: (
            0 if not r.get("completed", True) else 1,
            -(float(r["body_pos_err_mm"]) if r.get("body_pos_err_mm") is not None else 1e9),
        ),
    )
    selected = ranked[:4]

    cell_w, cell_h = 320, 240
    header_h = 32
    try:
        renderer = mujoco.Renderer(evaluator.model, height=cell_h, width=cell_w)
    except Exception as exc:
        print(f"[eval_benchmark] skipping failure contact sheet (headless MuJoCo GL unavailable: {exc})", file=sys.stderr)
        return None

    try:
        n_rows = len(selected)
        canvas = Image.new("RGB", (4 * cell_w, header_h + n_rows * cell_h), color=(18, 20, 24))
        draw_root = ImageDraw.Draw(canvas)
        n_failed = sum(1 for r in per_clip if not r.get("completed", True))
        draw_root.text(
            (10, 8),
            f"{label} | {spec.name} | Top-{n_rows} Diagnostics ({n_failed}/{len(per_clip)} failed)",
            fill=(240, 244, 248),
        )

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 2.6 * max(0.7, float(spec.morphology.height_m) / 1.5)
        cam.azimuth = 135.0
        cam.elevation = -15.0

        for row_i, clip_rec in enumerate(selected):
            cid = str(clip_rec.get("clip_id") or "")
            e_rec = entry_by_id.get(cid)
            t_fail = clip_rec.get("t_fail")
            code_str = str(clip_rec.get("failure_code") or "OK")

            frames: list[tuple[int, np.ndarray, float]] = []
            if e_rec is not None:
                ref_b = ref_loader(e_rec)
                replay = _rollout_sim2sim_clip(
                    evaluator,
                    policy,
                    e_rec,
                    ref_b,
                    sim_tracked_bids=sim_tracked_bids,
                    sim_sparse5_bids=sim_sparse5_bids,
                    kp_in_tracked=kp_in_tracked,
                    z_stand_feet=z_stand_feet,
                    record_qpos=True,
                    continue_after_fail_steps=10,
                )
                frames = replay["_internal"]["recorded_frames"]

            if not frames:
                # Render labeled dark placeholder row when clip fails at t=0 with no physics frames
                for col_i in range(4):
                    cell = Image.new("RGB", (cell_w, cell_h), color=(28, 22, 26))
                    cd = ImageDraw.Draw(cell)
                    cd.rectangle([(0, 0), (cell_w, 20)], fill=(15, 18, 24))
                    cd.rectangle([(0, cell_h - 20), (cell_w, cell_h)], fill=(15, 18, 24))
                    cd.text((6, 4), f"{str(clip_rec['name'])[:26]} | {code_str}", fill=(255, 110, 110))
                    cd.text((14, cell_h // 2 - 8), f"NO FRAMES ({code_str} @ t={0.0 if t_fail is None else t_fail * CONTROL_DT:.2f}s)", fill=(235, 180, 180))
                    cd.text((6, cell_h - 16), f"subset={clip_rec['subset']} | err=N/A", fill=(210, 215, 220))
                    cd.rectangle([(0, 0), (cell_w - 1, cell_h - 1)], outline=(230, 60, 60), width=2)
                    canvas.paste(cell, (col_i * cell_w, header_h + row_i * cell_h))
                continue

            if t_fail is not None:
                offsets = (-75, -38, -5, 10)  # -1.5s, -0.75s, -0.1s, +0.2s at 50 Hz
                frame_by_t = {ft: idx for idx, (ft, _, _) in enumerate(frames)}
                pick_idxs: list[int] = []
                for off in offsets:
                    target_t = int(t_fail) + off
                    if target_t in frame_by_t:
                        pick_idxs.append(frame_by_t[target_t])
                    else:
                        best_idx = min(range(len(frames)), key=lambda i: abs(frames[i][0] - target_t))
                        pick_idxs.append(best_idx)
            else:
                pick_idxs = [int(i) for i in np.linspace(0, len(frames) - 1, 4)]

            for col_i, f_idx in enumerate(pick_idxs):
                ft, qpos_snap, err_mm = frames[f_idx]
                evaluator.data.qpos[:] = qpos_snap
                evaluator.data.qvel[:] = 0.0
                mujoco.mj_forward(evaluator.model, evaluator.data)
                pel = evaluator.data.xpos[evaluator.pelvis_body_id]
                cam.lookat[:] = [float(pel[0]), float(pel[1]), max(0.35, float(pel[2]) * 0.85)]
                renderer.update_scene(evaluator.data, camera=cam)
                rgb = renderer.render()

                cell = Image.fromarray(rgb)
                cd = ImageDraw.Draw(cell)
                cd.rectangle([(0, 0), (cell_w, 20)], fill=(15, 18, 24))
                cd.rectangle([(0, cell_h - 20), (cell_w, cell_h)], fill=(15, 18, 24))
                title_col = (255, 110, 110) if t_fail is not None else (140, 235, 175)
                cd.text((6, 4), f"{str(clip_rec['name'])[:26]} | {code_str}", fill=title_col)
                err_txt = f"{err_mm:.1f}mm" if math.isfinite(err_mm) else "NaN"
                t_txt = f"t={ft * CONTROL_DT:.2f}s"
                if t_fail is not None:
                    dt_fail = (ft - int(t_fail)) * CONTROL_DT
                    t_txt += f" ({dt_fail:+.2f}s)"
                cd.text((6, cell_h - 16), f"{t_txt} | err={err_txt}", fill=(235, 240, 245))
                if t_fail is not None and col_i == 2:
                    cd.rectangle([(0, 0), (cell_w - 1, cell_h - 1)], outline=(230, 60, 60), width=2)
                canvas.paste(cell, (col_i * cell_w, header_h + row_i * cell_h))

        out_png.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_png)
        return out_png
    except Exception as exc:
        print(f"[eval_benchmark] failure contact sheet rendering skipped: {exc}", file=sys.stderr)
        return None
    finally:
        renderer.close()


def _resolve_synth_eval_entries(synth_dir: Path) -> list[dict[str, Any]]:
    """Resolve heldout-only synthetic clip entries from ``--synth-dir``.

    Precedence (zero train/heldout leakage):
    1. ``heldout_synth_manifest.json`` -> load ONLY clips declared in the heldout manifest.
    2. ``heldout/`` subdirectory -> glob ONLY ``<synth_dir>/heldout/**/*.npz``.
    3. Legacy v1 flat directory fallback -> ``sorted(synth_dir.rglob("*.npz"))``.
    """
    sdir = Path(synth_dir).expanduser().resolve()
    if not sdir.exists():
        return []
    heldout_manifest = sdir / "heldout_synth_manifest.json"
    if heldout_manifest.is_file():
        from s0_train.engines.partymimic.motion import parse_manifest

        raw = json.loads(heldout_manifest.read_text(encoding="utf-8"))
        if not raw.get("clips"):
            return []
        return parse_manifest(heldout_manifest, split="eval")
    heldout_subdir = sdir / "heldout"
    if heldout_subdir.is_dir():
        files = sorted(heldout_subdir.rglob("*.npz"))
    else:
        files = sorted(sdir.rglob("*.npz"))
    return [{"path": str(sf), "format": "auto", "subset": "agent_synth", "name": sf.stem} for sf in files]


def evaluate_sim2sim_checkpoint(
    ckpt_path: Path,
    entries: list[dict[str, Any]],
    *,
    robot_name: str | None = None,
    closed_chain: bool = False,
    neck_mode: str = "neutral_pd",
    pd_source: str = "policy",
    effort_source: str = "policy",
    allow_cross_robot: bool = False,
    hand_name: str | None = None,
    object_payload_kg: float | None = None,
    run_dex_baseline: bool = False,
    run_tier1: bool = False,
    eval_5d: bool = False,
    synth_dir: Path | None = None,
    latency_ms: Sequence[float] = (0.0, 10.0, 20.0),
    contact_sheet_path: Path | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Evaluate an exported ``.yaml``/``.onnx`` policy via MuJoCo ``Sim2SimEvaluator`` (5D-capable)."""
    import mujoco

    from s0_assets.hands import get_hand_spec
    from s0_assets.registry import get_robot_spec
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator
    from s0_bridge.sim2sim.suite_dex_baseline import run_dex_baseline_suite

    yaml_path = _resolve_policy_yaml(ckpt_path)
    cfg = Sparse5PolicyConfig.from_yaml(yaml_path)
    # Bind exact explicit .onnx file in memory so two .onnx files beside one policy.yaml never share weights
    if ckpt_path.suffix.lower() == ".onnx":
        cfg = dataclasses.replace(cfg, model_path=ckpt_path.expanduser().resolve())

    eff_robot = robot_name or cfg.robot
    if not eff_robot:
        raise ValueError(f"Cannot resolve robot for checkpoint {ckpt_path}; pass --robot")
    spec = get_robot_spec(str(eff_robot))
    hand_spec = get_hand_spec(spec.name, hand_name) if hand_name else None
    from s0_bridge.sim2sim.control import ControlStats

    policy = Sparse5RuntimePolicy(cfg, target_joint_names=spec.joint_names)
    evaluator = Sim2SimEvaluator(
        spec, closed_chain=closed_chain, hand_spec=hand_spec, neck_mode=neck_mode,
        pd_source=pd_source, effort_source=effort_source, allow_cross_robot=allow_cross_robot,
    )
    evaluator.configure(policy)
    main_stats = ControlStats(evaluator.names)

    # Reference FK model (open-chain training MJCF matching tracked_bodies / sparse5_bodies)
    ref_model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    ref_data = mujoco.MjData(ref_model)
    ref_qpos_adrs = [
        int(ref_model.jnt_qposadr[mujoco.mj_name2id(ref_model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in spec.joint_names
    ]
    ref_tracked_bids = [mujoco.mj_name2id(ref_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.tracked_bodies]
    ref_sparse5_bids = [mujoco.mj_name2id(ref_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.sparse5_bodies]

    sim_tracked_bids = [mujoco.mj_name2id(evaluator.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.tracked_bodies]
    sim_sparse5_bids = list(evaluator.sparse5_bids)
    kp_in_tracked = [spec.tracked_bodies.index(b) for b in spec.sparse5_bodies]

    # Nominal standing foot heights for stance-foot yaw-rate telemetry
    evaluator.reset()
    z_stand_feet = [float(evaluator.data.xpos[bid, 2]) for bid in evaluator.foot_bids]

    # Cache probe-clip reference FK if needed by 5D latency/disturbance sweeps
    probe_entries = _select_robustness_probe_entries(entries, max_clips=8, per_subset=2) if eval_5d else []
    probe_paths = {e["path"] for e in probe_entries}
    probe_ref_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _load_ref(e_rec: dict[str, Any]):
        p = e_rec["path"]
        if p in probe_ref_cache:
            return probe_ref_cache[p]
        bundle = _prepare_clip_ref(e_rec, spec, ref_model, ref_data, ref_qpos_adrs, ref_tracked_bids, ref_sparse5_bids)
        if p in probe_paths:
            probe_ref_cache[p] = bundle
        return bundle

    per_clip: list[dict[str, Any]] = []
    main_by_id: dict[str, dict[str, Any]] = {}
    entry_by_id: dict[str, dict[str, Any]] = {}
    total_rate_sq = 0.0
    total_rate_cnt = 0
    total_sat_sum = 0.0
    total_sat_cnt = 0
    total_scoll_steps = 0
    total_scoll_cnt = 0
    total_yaw_sum = 0.0
    total_yaw_cnt = 0
    hf_vals: list[float] = []
    failure_counts: dict[str, int] = defaultdict(int)

    for e_rec in entries:
        ref_b = _load_ref(e_rec)
        rec = _rollout_sim2sim_clip(
            evaluator,
            policy,
            e_rec,
            ref_b,
            sim_tracked_bids=sim_tracked_bids,
            sim_sparse5_bids=sim_sparse5_bids,
            kp_in_tracked=kp_in_tracked,
            z_stand_feet=z_stand_feet,
        )
        main_stats.merge(evaluator.stats)
        internal = rec.pop("_internal")
        total_rate_sq += internal["rate_sq_sum"]
        total_rate_cnt += internal["rate_count"]
        total_sat_sum += internal["sat_sum"]
        total_sat_cnt += internal["sat_count"]
        total_scoll_steps += internal["self_coll_steps"]
        total_scoll_cnt += internal["self_coll_count"]
        total_yaw_sum += internal["yaw_sum"]
        total_yaw_cnt += internal["yaw_count"]
        if rec["hf_action_energy_pct"] is not None:
            hf_vals.append(float(rec["hf_action_energy_pct"]))
        if rec["failure_code"] is not None:
            failure_counts[str(rec["failure_code"])] += 1

        cid = str(rec["clip_id"])
        per_clip.append(rec)
        main_by_id[cid] = rec
        entry_by_id[cid] = e_rec

    # Dimension 3: Guarded stillness trial & optional agent_synth primitive evaluation
    still_slip_mm_s: float | None = None
    still_completed: bool | None = None
    still_contact_steps: int | None = None
    if run_tier1 or eval_5d:
        still_info = _eval_sim2sim_stillness(evaluator, policy)
        still_slip_mm_s = still_info["slip_mm_s"]
        still_completed = bool(still_info["completed"])
        still_contact_steps = int(still_info["contact_steps"])

    agent_synth_res: dict[str, Any] | None = None
    if synth_dir is not None:
        synth_entries = _resolve_synth_eval_entries(Path(synth_dir))
        synth_clips: list[dict[str, Any]] = []
        for se in synth_entries:
            s_ref = _prepare_clip_ref(se, spec, ref_model, ref_data, ref_qpos_adrs, ref_tracked_bids, ref_sparse5_bids)
            s_rec = _rollout_sim2sim_clip(
                evaluator,
                policy,
                se,
                s_ref,
                sim_tracked_bids=sim_tracked_bids,
                sim_sparse5_bids=sim_sparse5_bids,
                kp_in_tracked=kp_in_tracked,
                z_stand_feet=z_stand_feet,
            )
            s_rec.pop("_internal", None)
            synth_clips.append(s_rec)
        s_agg = aggregate_clip_metrics(synth_clips)
        agent_synth_res = {
            "n_clips": len(synth_clips),
            "completion_pct": s_agg["mean_completion_pct"],
            "kp_pos_err_mm": s_agg["kp_pos_err_mm"],
            "kp_ori_err_deg": s_agg["kp_ori_err_deg"],
            "mean_body_pos_err_mm": s_agg["mean_body_pos_err_mm"],
        }

    # Dimension 4: Latency sweep & morphology-normalized push+payload disturbance test
    latency_sweep: dict[str, dict[str, Any]] | None = None
    disturbance_test: dict[str, Any] | None = None
    if eval_5d:
        latency_sweep = {}
        for ms in _parse_latency_ms(latency_ms):
            delay_substeps, effective_ms = _quantize_latency_ms(ms, float(evaluator.physics_freq_hz))
            lat_recs: list[dict[str, Any]] = []
            for pe in probe_entries:
                pe_id = _entry_clip_id(pe)
                if delay_substeps == 0 and pe_id in main_by_id:
                    lat_recs.append(main_by_id[pe_id])
                else:
                    l_rec = _rollout_sim2sim_clip(
                        evaluator,
                        policy,
                        pe,
                        _load_ref(pe),
                        sim_tracked_bids=sim_tracked_bids,
                        sim_sparse5_bids=sim_sparse5_bids,
                        kp_in_tracked=kp_in_tracked,
                        z_stand_feet=z_stand_feet,
                        action_delay_substeps=delay_substeps,
                    )
                    l_rec.pop("_internal", None)
                    lat_recs.append(l_rec)
            valid_errs = [float(r["body_pos_err_mm"]) for r in lat_recs if r.get("body_pos_err_mm") is not None]
            comp_pct = round(100.0 * float(np.mean([1.0 if r["completed"] else 0.0 for r in lat_recs])), 2) if lat_recs else 0.0
            latency_sweep[_fmt_latency_key(ms)] = {
                "requested_ms": float(ms),
                "substeps": int(delay_substeps),
                "effective_ms": float(effective_ms),
                "completion_pct": comp_pct,
                "body_err_mm": round(float(np.mean(valid_errs)), 2) if valid_errs else None,
            }

        disturbance_test = _eval_sim2sim_disturbance_test(
            evaluator,
            policy,
            spec,
            probe_entries,
            _load_ref,
            sim_tracked_bids=sim_tracked_bids,
            sim_sparse5_bids=sim_sparse5_bids,
            kp_in_tracked=kp_in_tracked,
            z_stand_feet=z_stand_feet,
            fallback_entries=entries,
        )

    # Top-4 failure diagnostic contact sheet (optional)
    saved_contact_sheet: Path | None = None
    if contact_sheet_path is not None:
        saved_contact_sheet = _render_failure_contact_sheet(
            evaluator,
            policy,
            spec,
            per_clip,
            entry_by_id,
            _load_ref,
            sim_tracked_bids=sim_tracked_bids,
            sim_sparse5_bids=sim_sparse5_bids,
            kp_in_tracked=kp_in_tracked,
            z_stand_feet=z_stand_feet,
            out_png=Path(contact_sheet_path),
            label=label or ckpt_path.stem,
        )

    # Optional M1 Mounted-Hand Baseline Suite (--dex-baseline requires --hand)
    dex_baseline_res: dict[str, Any] | None = None
    if run_dex_baseline:
        if hand_spec is None:
            raise ValueError("--dex-baseline requires --hand <hand_profile>")
        synth_paths_for_dex: list[Path] | None = None
        if synth_dir is not None:
            s_entries = _resolve_synth_eval_entries(Path(synth_dir))
            synth_paths_for_dex = [Path(e["path"]) for e in s_entries]
        dex_baseline_res = run_dex_baseline_suite(
            evaluator,
            policy,
            spec,
            hand_spec,
            object_payload_kg=object_payload_kg,
            clip_paths=synth_paths_for_dex,
        )

    agg = aggregate_clip_metrics(per_clip)
    mean_err = agg["mean_body_pos_err_mm"]
    pct_height = (
        round(float(mean_err) / (float(spec.morphology.height_m) * 10.0), 3)
        if mean_err is not None and spec.morphology.height_m > 0
        else None
    )

    failed_clips = [
        {
            "clip_id": r["clip_id"],
            "subset": r["subset"],
            "name": r["name"],
            "failure_code": r["failure_code"],
            "t_fail": r["t_fail"],
            "t_fail_s": r["t_fail_s"],
            "body_pos_err_mm": r["body_pos_err_mm"],
        }
        for r in per_clip
        if not r["completed"]
    ]

    tracking = {}
    for key in ("pelvis_pos_err_mm", "torso_ori_err_deg", "wrist_pos_err_mm"):
        values = [row[key] for row in per_clip if row[key] is not None]
        tracking[key] = float(np.mean(values)) if values else None
    res: dict[str, Any] = {
        **tracking,
        **evaluator.metadata(),
        **main_stats.report(),
        "backend": "mujoco_sim2sim_closed_chain" if closed_chain else "mujoco_sim2sim",
        "robot": spec.name,
        "iter": parse_iter_from_name(ckpt_path),
        "ckpt_wall_s": None,
        "tier1_stillness_slip_mm_s": still_slip_mm_s,
        "tier1_stillness_completed": still_completed,
        "tier1_stillness_contact_steps": still_contact_steps,
        "mean_body_pos_err_pct_height": pct_height,
        "torque_sat_pct": round(100.0 * total_sat_sum / float(max(1, total_sat_cnt)), 3),
        "action_rate_rms": round(math.sqrt(total_rate_sq / float(max(1, total_rate_cnt))), 3),
        "hf_action_energy_pct": round(float(np.mean(hf_vals)), 2) if hf_vals else 0.0,
        "self_collision_pct": round(100.0 * float(total_scoll_steps) / float(max(1, total_scoll_cnt)), 3),
        "stance_foot_yaw_rate_deg_s": round(total_yaw_sum / float(max(1, total_yaw_cnt)), 2) if total_yaw_cnt > 0 else 0.0,
        "failure_summary": dict(sorted(failure_counts.items())),
        "failed_clips": failed_clips,
        **agg,
        "per_clip": per_clip,
    }
    if agent_synth_res is not None:
        res["agent_synth"] = agent_synth_res
    if latency_sweep is not None:
        res["latency_sweep"] = latency_sweep
    if disturbance_test is not None:
        res["disturbance_test"] = disturbance_test
    if hand_spec is not None:
        res["hand"] = {"name": hand_spec.name, "spec_sha256": hand_spec.spec_sha256, "mass_kg": hand_spec.mass_kg}
    if dex_baseline_res is not None:
        res["dex_baseline"] = dex_baseline_res
    if saved_contact_sheet is not None:
        res["failure_contact_sheet"] = str(saved_contact_sheet)
    res["hard_gates"] = evaluate_hard_gates(res)
    return res


# ---------------------------------------------------------------------------
# Report formatters: PartyMimic Markdown table + Wall-Clock vs Error PNG
# ---------------------------------------------------------------------------


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format a PartyMimic-style Markdown table from a benchmark report dictionary."""
    ckpts = report.get("checkpoints", [])
    subsets = list(report.get("subsets", []))
    if not subsets:
        seen: list[str] = []
        for c in ckpts:
            for s in c.get("per_subset", {}):
                if s not in seen:
                    seen.append(s)
        subsets = seen

    has_slip = any(c.get("tier1_stillness_slip_mm_s") is not None for c in ckpts)
    robots_in_rows = [str(c["robot"]) for c in ckpts if c.get("robot")]
    multi_robot = len(set(robots_in_rows)) > 1

    header = ["Checkpoint", "Backend"]
    if multi_robot:
        header.append("Robot")
    header.extend(["Main-Loop Wall (min)", "Mean Err (mm)", "Comp (%)", "KP Pos (mm)", "KP Ori (deg)"])
    if has_slip:
        header.append("Still Slip (mm/s)")
    for s in subsets:
        header.append(f"{s} (mm / %)")

    lines = [
        f"# Held-Out Motion Tracking Benchmark ({report.get('robot', 'unknown')})",
        "",
    ]
    if report.get("manifest"):
        lines.append(f"- Manifest: `{report['manifest']}`")
    lines.append("- Timer: Main-loop wall-clock (excludes startup/data loading)")
    lines.append("")

    aligns = ["---", "---"] + (["---"] if multi_robot else []) + ["---:"] * (len(header) - (3 if multi_robot else 2))
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(aligns) + " |")

    for c in ckpts:
        wall_v = c.get("wall_clock_min")
        wall_s = f"{float(wall_v):.1f}" if wall_v is not None else "-"
        mean_err_v = c.get("mean_body_pos_err_mm")
        mean_err = f"{float(mean_err_v):.1f}" if mean_err_v is not None else "-"
        mean_comp = f"{float(c.get('mean_completion_pct', 0.0)):.1f}"
        kp_pos_v = c.get("kp_pos_err_mm")
        kp_pos = f"{float(kp_pos_v):.1f}" if kp_pos_v is not None else "-"
        kp_ori_v = c.get("kp_ori_err_deg")
        kp_ori = f"{float(kp_ori_v):.2f}" if kp_ori_v is not None else "-"
        row = [str(c.get("label", "ckpt")), _backend_display_name(c.get("backend"))]
        if multi_robot:
            row.append(str(c.get("robot") or report.get("robot", "-")))
        row.extend([wall_s, mean_err, mean_comp, kp_pos, kp_ori])
        if has_slip:
            sv = c.get("tier1_stillness_slip_mm_s")
            row.append(f"{float(sv):.2f}" if sv is not None else "-")
        ps = c.get("per_subset", {})
        for s in subsets:
            if s in ps:
                b_v = ps[s].get("body_pos_err_mm")
                b_s = f"{float(b_v):.1f}" if b_v is not None else "-"
                row.append(f"{b_s} / {float(ps[s]['completion_pct']):.1f}%")
            else:
                row.append("-")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")

    # Optional 5D telemetry & hard-gate summary block (preserves main table backward compatibility)
    has_5d_or_gates = any(
        c.get("hard_gates") is not None
        or c.get("torque_sat_pct") is not None
        or c.get("latency_sweep") is not None
        for c in ckpts
    )
    if has_5d_or_gates:
        lines.append("## 5D Telemetry & Hard-Gate Verdict")
        lines.append("")
        for c in ckpts:
            lbl = str(c.get("label", "ckpt"))
            parts: list[str] = []
            if c.get("mean_body_pos_err_pct_height") is not None:
                parts.append(f"Err%H={float(c['mean_body_pos_err_pct_height']):.2f}%")
            if c.get("torque_sat_pct") is not None:
                parts.append(f"TorqueSat={float(c['torque_sat_pct']):.2f}%")
            if c.get("self_collision_pct") is not None:
                parts.append(f"SelfColl={float(c['self_collision_pct']):.2f}%")
            if c.get("action_rate_rms") is not None:
                parts.append(f"ActRate={float(c['action_rate_rms']):.2f}rad/s")
            if c.get("hf_action_energy_pct") is not None:
                parts.append(f"HF>8Hz={float(c['hf_action_energy_pct']):.1f}%")
            if c.get("stance_foot_yaw_rate_deg_s") is not None:
                parts.append(f"FootYaw={float(c['stance_foot_yaw_rate_deg_s']):.1f}deg/s")
            lat = c.get("latency_sweep")
            if isinstance(lat, dict) and lat:
                lat_txt = ", ".join(f"{k}:{float(v['completion_pct']):.1f}%" for k, v in lat.items())
                parts.append(f"Latency[{lat_txt}]")
            dist = c.get("disturbance_test")
            if isinstance(dist, dict):
                parts.append(
                    f"Disturb({dist.get('payload_per_hand_kg')}kg+{dist.get('impulse_dv_ms')}m/s):"
                    f"{float(dist.get('completion_pct', 0.0)):.1f}%"
                )
            synth = c.get("agent_synth")
            if isinstance(synth, dict):
                parts.append(f"AgentSynth({synth.get('n_clips', 0)}):{float(synth.get('completion_pct', 0.0)):.1f}%")
            hg = c.get("hard_gates")
            if isinstance(hg, dict):
                verdict = "PASS" if hg.get("all_passed") else "FAIL"
                failed_keys = [k for k, v in hg.items() if k != "all_passed" and not v]
                gate_txt = f"HardGates={verdict}" + (f" (failed: {', '.join(failed_keys)})" if failed_keys else "")
                parts.append(gate_txt)
            if parts:
                lines.append(f"- **{lbl}**: " + " | ".join(parts))
        lines.append("")

    return "\n".join(lines)


def plot_wall_clock_vs_error(report: dict[str, Any], out_png: str | Path) -> Path:
    """Plot held-out body position error (mm) vs main-loop wall-clock time (min)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpts = list(report.get("checkpoints", []))
    subsets = list(report.get("subsets", []))
    if not subsets:
        seen: list[str] = []
        for c in ckpts:
            for s in c.get("per_subset", {}):
                if s not in seen:
                    seen.append(s)
        subsets = seen

    # Omit checkpoints with unknown wall_clock_min from the time-axis plot (never plot list index as minutes!)
    timed_pts: list[tuple[float, dict[str, Any]]] = []
    for c in ckpts:
        w = c.get("wall_clock_min")
        if w is not None and math.isfinite(float(w)):
            timed_pts.append((float(w), c))

    has_wall = len(timed_pts) > 0
    if has_wall:
        pts = sorted(timed_pts, key=lambda t: t[0])
    else:
        pts = [(float(i), c) for i, c in enumerate(ckpts)]

    xs = [p[0] for p in pts]
    ys_mean = [float(p[1].get("mean_body_pos_err_mm", 0.0)) for p in pts]
    ys_comp = [float(p[1].get("mean_completion_pct", 0.0)) for p in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

    # Panel 1: Held-out body position error vs wall-clock compute
    for s in subsets:
        s_xs, s_ys = [], []
        for x, c in pts:
            ps = c.get("per_subset", {})
            if s in ps:
                s_xs.append(x)
                s_ys.append(float(ps[s]["body_pos_err_mm"]))
        if s_xs:
            ax1.plot(s_xs, s_ys, linestyle="--", marker=".", alpha=0.65, linewidth=1.3, label=s)

    ax1.plot(xs, ys_mean, color="#1f2937", marker="o", linewidth=2.4, markersize=6, label="Mean (all subsets)")
    for x, y, (_, c) in zip(xs, ys_mean, pts):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    xlabel = "Main-Loop Wall-Clock Compute (min)" if has_wall else "Checkpoint Index"
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Held-Out Body Pos Error (mm)")
    ax1.set_title(f"{report.get('robot', 'Robot')}: Error vs Main-Loop Wall-Clock")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, frameon=True)

    # Panel 2: Completion % vs wall-clock compute
    for s in subsets:
        s_xs, s_ys = [], []
        for x, c in pts:
            ps = c.get("per_subset", {})
            if s in ps:
                s_xs.append(x)
                s_ys.append(float(ps[s]["completion_pct"]))
        if s_xs:
            ax2.plot(s_xs, s_ys, linestyle="--", marker=".", alpha=0.65, linewidth=1.3, label=s)

    ax2.plot(xs, ys_comp, color="#0f766e", marker="s", linewidth=2.4, markersize=5.5, label="Mean Completion")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Clip Completion (%)")
    ax2.set_ylim(-2.0, 105.0)
    ax2.set_title("Held-Out Completion Rate")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_benchmark_outputs(report: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write ``benchmark.json``, ``benchmark_table.md``, and ``wall_clock_vs_error.png``."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "benchmark.json"
    md_path = out / "benchmark_table.md"
    png_path = out / "wall_clock_vs_error.png"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_benchmark_markdown(report), encoding="utf-8")
    plot_wall_clock_vs_error(report, png_path)
    return {"json": json_path, "markdown": md_path, "plot": png_path}


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _limit_entries_per_subset(entries: list[dict[str, Any]], max_per_subset: int | None) -> list[dict[str, Any]]:
    if max_per_subset is None or max_per_subset <= 0:
        return entries
    counts: dict[str, int] = defaultdict(int)
    out: list[dict[str, Any]] = []
    for e in entries:
        s = e["subset"]
        if counts[s] < max_per_subset:
            out.append(e)
            counts[s] += 1
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PartyMimic-style held-out motion tracking benchmark evaluator."
    )
    parser.add_argument("--robot", type=str, default=None, help="Robot name/alias (e.g. unitree_g1, agibot_a3, unitree_h2)")
    parser.add_argument("--manifest", type=Path, default=None, help="Held-out manifest or split JSON")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional base directory for relative clip paths in manifest")
    parser.add_argument("--split", type=str, default="eval", help="Split key inside manifest JSON (default: eval)")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="*",
        default=[],
        help="One or more checkpoints (.pt, .yaml, .onnx), optionally prefixed with label=path",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for benchmark.json, .md, .png")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device for .pt evaluation (default: cuda:0)")
    parser.add_argument("--max-batch-envs", type=int, default=256, help="Max GPU envs per batch for .pt eval")
    parser.add_argument("--max-clips-per-subset", type=int, default=None, help="Optional cap on clips per subset")
    parser.add_argument("--fast-proxy", action="store_true", help="Deterministic balanced screening slice (~25 clips: max 6/subset + up to 8 LAFAN1)")
    from s0_bridge.sim2sim.control import add_control_args

    add_control_args(parser)
    parser.add_argument("--closed-chain", action="store_true", help="Use closed-chain MJCF in MuJoCo Sim2Sim (e.g. AgiBot A3)")
    parser.add_argument("--hand", type=str, default=None, help="Optional dexterous hand inertia profile (e.g. dex3_1, omnihand_std, inspire_rh56)")
    parser.add_argument("--object-payload-kg", type=float, default=None, help="Optional grasped object payload (kg/hand) for --dex-baseline")
    parser.add_argument("--dex-baseline", action="store_true", help="Run M1 mounted-hand baseline suite (Scenarios A/B/C + DexGates)")
    parser.add_argument("--tier1", action="store_true", help="Also compute Tier-1 stillness slip (mm/s)")
    parser.add_argument("--eval-5d", action="store_true", help="Enable full 5-dimension evaluation (latency sweep, push+payload, motor safety, contact sheet)")
    parser.add_argument("--contact-sheet", action="store_true", help="Render Top-4 failure diagnostic contact sheet PNG (when GL is available)")
    parser.add_argument("--synth-dir", type=Path, default=None, help="Optional directory of agent_synth .npz clips to evaluate")
    parser.add_argument("--latency-ms", type=str, default="0,10,20", help="Comma-separated action-delay sweep in ms for --eval-5d (default: 0,10,20)")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional JSON mapping label/path -> {wall_clock_min, iter}")
    parser.add_argument("--wall-clock-min", type=float, nargs="*", default=None, help="Optional explicit wall_clock_min per checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-json", type=Path, default=None, help="Skip rollout and render table + PNG from existing benchmark.json")
    return parser


def main(argv: list[str] | None = None) -> None:
    from s0_bridge.sim2sim.control import control_options

    args = build_parser().parse_args(argv)

    if args.from_json is not None:
        report = json.loads(args.from_json.read_text(encoding="utf-8"))
        paths = write_benchmark_outputs(report, args.out_dir)
        print(f"[eval_benchmark] rendered from {args.from_json} -> {paths['markdown']} & {paths['plot']}")
        return

    if args.manifest is None or not args.checkpoints:
        raise SystemExit("--manifest and --checkpoints are required unless --from-json is provided.")

    from s0_train.engines.partymimic.motion import parse_manifest

    entries = parse_manifest(args.manifest, split=args.split, data_root=args.data_root)
    if args.fast_proxy:
        entries = _select_fast_proxy_entries(entries)
    entries = _limit_entries_per_subset(entries, args.max_clips_per_subset)
    subset_order = sorted({e["subset"] for e in entries})
    latency_ms_list = _parse_latency_ms(args.latency_ms)

    meta_map: dict[str, Any] = {}
    if args.metadata is not None and args.metadata.exists():
        meta_map = json.loads(args.metadata.read_text(encoding="utf-8"))

    ckpt_results: list[dict[str, Any]] = []
    manifest_resolved = args.manifest.expanduser().resolve()
    terrain_dir = args.data_root.expanduser().resolve() if args.data_root is not None else manifest_resolved.parent
    out_dir_resolved = args.out_dir.expanduser().resolve()

    for idx, raw_spec in enumerate(args.checkpoints):
        label, ckpt_path = _parse_ckpt_arg(raw_spec)
        override = meta_map.get(label) or meta_map.get(str(ckpt_path)) or meta_map.get(ckpt_path.name)
        if args.wall_clock_min is not None and idx < len(args.wall_clock_min):
            override = dict(override or {})
            override["wall_clock_min"] = float(args.wall_clock_min[idx])

        suffix = ckpt_path.suffix.lower()
        if suffix == ".pt":
            if args.pd_source != "policy" or args.effort_source != "policy" or args.neck_mode != "neutral_pd" or args.allow_cross_robot:
                raise ValueError("Control overrides and cross-robot evaluation require an exported YAML/ONNX bundle")
            if args.hand is not None or args.dex_baseline or args.object_payload_kg is not None:
                raise ValueError(
                    "--hand, --object-payload-kg, and --dex-baseline are only supported for CPU MuJoCo "
                    f"Sim2Sim checkpoints (.yaml/.onnx), not GPU .pt checkpoint {ckpt_path}"
                )
            res = evaluate_pt_checkpoint(
                ckpt_path,
                entries,
                robot_name=args.robot,
                device=args.device,
                max_batch_envs=args.max_batch_envs,
                seed=args.seed,
                run_tier1=bool(args.tier1 or args.eval_5d),
                terrain_dir=terrain_dir,
            )
        elif suffix in (".yaml", ".yml", ".onnx"):
            safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "ckpt"
            sheet_path = (out_dir_resolved / f"{safe_label}_failures.png") if (args.eval_5d or args.contact_sheet) else None
            res = evaluate_sim2sim_checkpoint(
                ckpt_path,
                entries,
                robot_name=args.robot,
                closed_chain=args.closed_chain,
                **control_options(args),
                hand_name=args.hand,
                object_payload_kg=args.object_payload_kg,
                run_dex_baseline=bool(args.dex_baseline),
                run_tier1=bool(args.tier1 or args.eval_5d),
                eval_5d=args.eval_5d,
                synth_dir=args.synth_dir,
                latency_ms=latency_ms_list,
                contact_sheet_path=sheet_path,
                label=label,
            )
        else:
            raise ValueError(f"Unsupported checkpoint extension {suffix!r}: {ckpt_path}")

        wall_min = resolve_wall_clock_min(
            ckpt_path,
            iteration=res.get("iter"),
            ckpt_wall_s=res.get("ckpt_wall_s"),
            meta_override=override,
        )

        row_rec: dict[str, Any] = {
            "label": label,
            "checkpoint": str(ckpt_path),
            "robot": res.get("robot"),
            "backend": res["backend"],
            "iter": res.get("iter"),
            "wall_clock_min": wall_min,
            "mean_body_pos_err_mm": res["mean_body_pos_err_mm"],
            "mean_body_pos_err_pct_height": res.get("mean_body_pos_err_pct_height"),
            "mean_completion_pct": res["mean_completion_pct"],
            "kp_pos_err_mm": res["kp_pos_err_mm"],
            "kp_ori_err_deg": res["kp_ori_err_deg"],
            "tier1_stillness_slip_mm_s": res.get("tier1_stillness_slip_mm_s"),
            "per_subset": res["per_subset"],
        }
        for opt_key in (
            "pelvis_pos_err_mm", "torso_ori_err_deg", "wrist_pos_err_mm",
            "policy_robot", "cross_robot_eval", "pd_source", "effort_source", "neck_mode",
            "policy_loc_mode", "loc_ticks", "loc_fresh_ticks",
            "joint_names", "kp", "kd", "effort_limit", "action_scale", "auxiliary_joint_names",
            "auxiliary_kp", "auxiliary_kd", "auxiliary_effort_limit",
            "torque_saturation_pct", "velocity_saturation_pct", "neck_tracking",
            "tier1_stillness_completed",
            "tier1_stillness_contact_steps",
            "torque_sat_pct",
            "action_rate_rms",
            "hf_action_energy_pct",
            "self_collision_pct",
            "stance_foot_yaw_rate_deg_s",
            "failure_summary",
            "failed_clips",
            "agent_synth",
            "latency_sweep",
            "disturbance_test",
            "hand",
            "dex_baseline",
            "failure_contact_sheet",
            "hard_gates",
        ):
            if opt_key in res and res[opt_key] is not None:
                row_rec[opt_key] = res[opt_key]
        ckpt_results.append(row_rec)

    unique_robots = list(dict.fromkeys(str(c["robot"]) for c in ckpt_results if c.get("robot")))
    report_robot = unique_robots[0] if len(unique_robots) == 1 else (", ".join(unique_robots) if unique_robots else (args.robot or "unknown"))

    report = {
        "robot": report_robot,
        "manifest": str(manifest_resolved),
        "split": args.split,
        "closed_chain": bool(args.closed_chain),
        "fast_proxy": bool(args.fast_proxy),
        "eval_5d": bool(args.eval_5d),
        "subsets": subset_order,
        "checkpoints": ckpt_results,
    }
    paths = write_benchmark_outputs(report, args.out_dir)
    print(format_benchmark_markdown(report))
    print(f"[eval_benchmark] saved -> {paths['json']}, {paths['markdown']}, {paths['plot']}")


if __name__ == "__main__":
    main()
