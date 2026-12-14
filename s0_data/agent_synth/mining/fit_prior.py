#!/usr/bin/env python3
"""Offline cross-embodiment motion prior mining & fitting from retargeted datasets.

Runs on retargeted ``roto_npz`` datasets (e.g. ``tele3:/data_sjy/sjy/motion_data/retargted_motion``)
across ``unitree_g1``, ``agibot_a3``, and ``unitree_h2`` using MuJoCo FK to extract
biomechanical gait/coordination laws and export per-robot ``motion_prior.json`` files plus
a zero-leakage ``baseline_human_ref.json`` computed exclusively from held-out splits.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Pin BLAS/OMP threads to 1 per worker before numpy/mujoco imports
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 else _PARENTS[-1]
if (REPO_ROOT / "s0_assets").is_dir() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np

from s0_assets.registry import get_robot_spec
from s0_data.common import (
    build_mj_joint_qpos_indices,
    compute_foot_sole_offsets,
    compute_grounded_standing_qpos,
)

ROBOTS = ("unitree_g1", "agibot_a3", "unitree_h2")
GRAVITY = 9.81
PHASE_BINS = 64

# 100STYLE styles that represent natural everyday locomotion (exclude stylized/exaggerated walks)
_NATURAL_100STYLE_RE = re.compile(
    r"(Neutral|Natural|Normal|Standard|Walk|Turn|Step|Casual|Calm)", re.IGNORECASE
)
_EXCLUDED_100STYLE_RE = re.compile(
    r"(Drunk|Zombie|Chicken|Dinosaur|Penguin|Flapping|Hop|Skip|Jump|Crawl|Fairy|Aeroplane|Kick|Punch|Dance|Star|Limping|Wounded|Old|Wild|Silly|Duck|Monkey|Gorilla)",
    re.IGNORECASE,
)

# Per-worker cached MuJoCo model/data
_WORKER_CTX: dict[str, Any] = {}


def _yaw_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _pitch_roll_from_quat_wxyz(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    return pitch, roll


def _angle_wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _world_to_heading(pos_w: np.ndarray, pel_w: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Transform (T, ..., 3) world positions into pelvis-centered heading frame."""
    d = pos_w - pel_w
    c = np.cos(-yaw)
    s = np.sin(-yaw)
    if d.ndim == 3:
        c = c[:, None]
        s = s[:, None]
    x = c * d[..., 0] - s * d[..., 1]
    y = s * d[..., 0] + c * d[..., 1]
    z = d[..., 2]
    return np.stack([x, y, z], axis=-1)


def _smooth_bool_runs(mask: np.ndarray, min_run: int = 3) -> np.ndarray:
    """Remove isolated short True/False glitches shorter than min_run frames."""
    out = mask.astype(bool).copy()
    n = len(out)
    if n < 2 * min_run:
        return out
    for target_val in (True, False):
        i = 0
        while i < n:
            if out[i] == target_val:
                j = i
                while j < n and out[j] == target_val:
                    j += 1
                if (j - i) < min_run and i > 0 and j < n:
                    out[i:j] = not target_val
                i = j
            else:
                i += 1
    return out


def _init_worker(robot: str) -> None:
    spec = get_robot_spec(robot)
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    data = mujoco.MjData(model)
    qpos_idx, _ = build_mj_joint_qpos_indices(model, spec.joint_names)
    sole_offsets = compute_foot_sole_offsets(model, spec.foot_bodies)
    stand_qpos, _ = compute_grounded_standing_qpos(model, spec, sole_offsets)
    data.qpos[:] = stand_qpos
    mujoco.mj_forward(model, data)

    s5_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.sparse5_bodies]
    nom_pos = np.array([data.xpos[bid] for bid in s5_ids], dtype=np.float64)
    nom_quat = np.array([data.xquat[bid] for bid in s5_ids], dtype=np.float64)
    l_sole_off = float(sole_offsets[spec.foot_bodies[0]])
    r_sole_off = float(sole_offsets[spec.foot_bodies[1]])
    z0 = float(nom_pos[0, 2])
    ankle_z0 = 0.5 * float(nom_pos[4, 2] + nom_pos[5, 2])
    leg_len = max(0.35, z0 - ankle_z0)
    half_stance_y = max(0.05, 0.5 * abs(float(nom_pos[4, 1] - nom_pos[5, 1])))
    l_pitch0, _ = _pitch_roll_from_quat_wxyz(nom_quat[4])
    r_pitch0, _ = _pitch_roll_from_quat_wxyz(nom_quat[5])
    lw_rel0 = nom_pos[2] - nom_pos[0]
    rw_rel0 = nom_pos[3] - nom_pos[0]

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "robot": robot,
            "spec": spec,
            "model": model,
            "data": data,
            "qpos_idx": qpos_idx,
            "s5_ids": s5_ids,
            "l_sole_off": l_sole_off,
            "r_sole_off": r_sole_off,
            "z0": z0,
            "ankle_z0": ankle_z0,
            "leg_len": leg_len,
            "arm_reach": float(spec.morphology.arm_reach_m),
            "height_m": float(spec.morphology.height_m),
            "half_stance_y": half_stance_y,
            "ankle_pitch0": 0.5 * float(l_pitch0 + r_pitch0),
            "lw_rel0": lw_rel0,
            "rw_rel0": rw_rel0,
            "stand_qpos": stand_qpos,
        }
    )


def _extract_clip_stats(clip_path: str) -> dict[str, Any] | None:
    ctx = _WORKER_CTX
    try:
        npz = np.load(clip_path, allow_pickle=True)
    except Exception:
        return None
    if "qpos" not in npz or "joint_names" not in npz:
        return None

    qpos_raw = np.asarray(npz["qpos"], dtype=np.float64)
    fps = float(npz["fps"]) if "fps" in npz else 30.0
    if qpos_raw.ndim != 2 or qpos_raw.shape[0] < int(0.8 * fps) or fps <= 1.0:
        return None
    if not np.isfinite(qpos_raw).all():
        return None

    # Map npz joint columns (after 7-DoF root) to spec.joint_names
    jn = [str(x) for x in npz["joint_names"]]
    # First entry is free/floating base joint
    body_jn = jn[1:] if len(jn) == qpos_raw.shape[1] - 6 else jn
    if len(body_jn) != qpos_raw.shape[1] - 7:
        return None
    name_to_col = {name: 7 + idx for idx, name in enumerate(body_jn)}
    spec = ctx["spec"]
    try:
        src_cols = np.array([name_to_col[name] for name in spec.joint_names], dtype=np.int64)
    except KeyError:
        return None

    model = ctx["model"]
    data = ctx["data"]
    qpos_idx = ctx["qpos_idx"]
    s5_ids = ctx["s5_ids"]
    T = qpos_raw.shape[0]

    s5_pos = np.empty((T, 6, 3), dtype=np.float64)
    s5_quat = np.empty((T, 6, 4), dtype=np.float64)
    stand_qpos = ctx["stand_qpos"]

    for t in range(T):
        data.qpos[:] = stand_qpos
        data.qpos[0:7] = qpos_raw[t, 0:7]
        data.qpos[qpos_idx] = qpos_raw[t, src_cols]
        mujoco.mj_kinematics(model, data)
        for k, bid in enumerate(s5_ids):
            s5_pos[t, k] = data.xpos[bid]
            s5_quat[t, k] = data.xquat[bid]

    dt = 1.0 / fps
    z0 = ctx["z0"]
    leg_len = ctx["leg_len"]
    arm_reach = ctx["arm_reach"]
    half_stance_y = ctx["half_stance_y"]
    froude_vel_scale = math.sqrt(GRAVITY * leg_len)
    froude_time_scale = math.sqrt(leg_len / GRAVITY)

    pel_pos = s5_pos[:, 0]
    pel_yaw = np.unwrap(_yaw_from_quat_wxyz(s5_quat[:, 0]))
    pel_pitch, pel_roll = _pitch_roll_from_quat_wxyz(s5_quat[:, 0])
    torso_yaw = np.unwrap(_yaw_from_quat_wxyz(s5_quat[:, 1]))
    torso_pitch, torso_roll = _pitch_roll_from_quat_wxyz(s5_quat[:, 1])

    # Upright walking mask: exclude falling/crawling/deep-squat/extreme-tilt frames
    upright = (
        (pel_pos[:, 2] > 0.78 * z0)
        & (pel_pos[:, 2] < 1.12 * z0)
        & (np.abs(pel_pitch) < math.radians(22.0))
        & (np.abs(pel_roll) < math.radians(22.0))
        & (np.abs(torso_pitch) < math.radians(30.0))
    )
    if upright.mean() < 0.5:
        return None

    # Velocities
    pel_vel_xy = np.gradient(pel_pos[:, :2], dt, axis=0)
    pel_speed = np.linalg.norm(pel_vel_xy, axis=-1)
    yaw_rate = np.gradient(pel_yaw, dt)
    heading_vec = np.stack([np.cos(pel_yaw), np.sin(pel_yaw)], axis=-1)
    fwd_speed = np.sum(pel_vel_xy * heading_vec, axis=-1)

    l_vel_xy = np.linalg.norm(np.gradient(s5_pos[:, 4, :2], dt, axis=0), axis=-1)
    r_vel_xy = np.linalg.norm(np.gradient(s5_pos[:, 5, :2], dt, axis=0), axis=-1)
    l_sole_z = s5_pos[:, 4, 2] + ctx["l_sole_off"]
    r_sole_z = s5_pos[:, 5, 2] + ctx["r_sole_off"]
    # Subtract per-clip floor baseline (1st percentile of lowest sole) for robustness
    floor_z = float(np.percentile(np.minimum(l_sole_z, r_sole_z), 2))
    l_h = np.maximum(0.0, l_sole_z - floor_z)
    r_h = np.maximum(0.0, r_sole_z - floor_z)

    # Stance contact detection with hysteresis smoothing
    l_st = _smooth_bool_runs((l_h < 0.025) & (l_vel_xy < 0.22), min_run=3)
    r_st = _smooth_bool_runs((r_h < 0.025) & (r_vel_xy < 0.22), min_run=3)

    # Exclude jumping/running clips with substantial flight phase
    flight_frac = float(np.mean((~l_st) & (~r_st) & upright))
    if flight_frac > 0.08:
        return None

    # Body-frame coordinates
    body_pos = _world_to_heading(s5_pos, pel_pos[:, None, :], pel_yaw)
    l_pitch, _ = _pitch_roll_from_quat_wxyz(s5_quat[:, 4])
    r_pitch, _ = _pitch_roll_from_quat_wxyz(s5_quat[:, 5])
    l_pitch_rel = l_pitch - ctx["ankle_pitch0"]
    r_pitch_rel = r_pitch - ctx["ankle_pitch0"]
    torso_yaw_rel = _angle_wrap(torso_yaw - pel_yaw)

    # Extract individual swing events (for step length, lift height, swing duration, shuffle stats)
    steps_out: list[list[float]] = []
    # Columns: [side(0=L,1=R), step_len_norm, lift_norm, swing_dur_norm, fr_speed,
    #           yaw_delta_abs, apex_tau, peak_pitch_rad, pel_drop_norm, step_len_m, lift_m, fwd_frac]
    swing_z_curves: list[np.ndarray] = []
    swing_pitch_curves: list[np.ndarray] = []
    turn_samples: list[list[float]] = []  # [yaw_rate_radps, torso_yaw_lead_rad]

    # Collect turning lead samples
    turn_mask = upright & (np.abs(yaw_rate) > 0.25) & (np.abs(yaw_rate) < 2.5)
    if np.any(turn_mask):
        idx_t = np.flatnonzero(turn_mask)[::3]
        for k in idx_t:
            turn_samples.append([float(yaw_rate[k]), float(torso_yaw_rel[k])])

    for side_idx, (st_arr, foot_idx, h_arr, pitch_arr) in enumerate(
        ((l_st, 4, l_h, l_pitch_rel), (r_st, 5, r_h, r_pitch_rel))
    ):
        other_st = r_st if side_idx == 0 else l_st
        # Find False runs (swing phases)
        sw = ~st_arr
        padded = np.concatenate([[False], sw, [False]])
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        for i0, i1 in zip(starts, ends):
            if i0 < 2 or i1 >= T - 2:
                continue
            dur = (i1 - i0) * dt
            if dur < 0.16 or dur > 1.35:
                continue
            if not np.all(upright[i0:i1]):
                continue
            # Require other foot mostly in stance (walking, not jumping)
            if float(np.mean(other_st[i0:i1])) < 0.80:
                continue
            p_start = s5_pos[i0 - 1, foot_idx, :2]
            p_end = s5_pos[min(i1, T - 1), foot_idx, :2]
            step_vec = p_end - p_start
            step_len = float(np.linalg.norm(step_vec))
            if step_len > 1.35 * leg_len:
                continue
            lift_seg = h_arr[i0:i1]
            lift_m = float(np.max(lift_seg))
            if lift_m < 0.004 or lift_m > 0.45 * leg_len:
                continue
            apex_tau = float(np.argmax(lift_seg)) / max(1, len(lift_seg) - 1)
            fr_spd = float(np.mean(pel_speed[i0:i1])) / froude_vel_scale
            mean_fwd = float(np.mean(fwd_speed[i0:i1]))
            fwd_frac = mean_fwd / max(float(np.mean(pel_speed[i0:i1])), 1e-4)
            yaw_d = abs(float(pel_yaw[min(i1, T - 1)] - pel_yaw[i0]))
            pel_drop = float(z0 - np.min(pel_pos[i0:i1, 2])) / leg_len
            peak_pitch = float(np.max(np.abs(pitch_arr[i0:i1])))

            steps_out.append(
                [
                    float(side_idx),
                    step_len / leg_len,
                    lift_m / leg_len,
                    dur / froude_time_scale,
                    fr_spd,
                    yaw_d,
                    apex_tau,
                    peak_pitch,
                    pel_drop,
                    step_len,
                    lift_m,
                    fwd_frac,
                ]
            )
            if step_len > 0.12 * leg_len and lift_m > 0.025 and fwd_frac > 0.65:
                grid = np.linspace(0.0, len(lift_seg) - 1, 33)
                swing_z_curves.append(np.interp(grid, np.arange(len(lift_seg)), lift_seg / lift_m))
                swing_pitch_curves.append(np.interp(grid, np.arange(len(lift_seg)), pitch_arr[i0:i1]))

    # Extract full stride cycles (Left liftoff -> next Left liftoff) for continuous phase curves
    # Phase 0.0 = Left liftoff, ~0.5 = Right liftoff, 1.0 = next Left liftoff
    l_lo = np.flatnonzero(l_st[:-1] & ~l_st[1:]) + 1
    cycles_pel_z: list[np.ndarray] = []
    cycles_pel_y: list[np.ndarray] = []
    cycles_torso_yaw: list[np.ndarray] = []
    cycles_torso_pitch: list[np.ndarray] = []
    cycles_lw_x: list[np.ndarray] = []
    cycles_rw_x: list[np.ndarray] = []
    cycles_lw_z: list[np.ndarray] = []
    cycles_rw_z: list[np.ndarray] = []
    cycles_lf_x: list[np.ndarray] = []
    cycles_rf_x: list[np.ndarray] = []
    cycles_meta: list[list[float]] = []  # [fr_speed, ds_ratio, r_arm_leg, arm_ptp_norm, torso_ptp_deg, pel_z_ptp_norm, pel_drop_norm]

    for c_idx in range(len(l_lo) - 1):
        i0, i1 = int(l_lo[c_idx]), int(l_lo[c_idx + 1])
        dur = (i1 - i0) * dt
        if dur < 0.55 or dur > 2.2:
            continue
        if not np.all(upright[i0:i1]):
            continue
        # Must contain one clean right liftoff roughly near the middle (0.35..0.65)
        r_lo_in = np.flatnonzero(r_st[i0 : i1 - 1] & ~r_st[i0 + 1 : i1])
        if len(r_lo_in) != 1:
            continue
        r_frac = float(r_lo_in[0]) / max(1, i1 - i0)
        if not (0.35 <= r_frac <= 0.65):
            continue
        # Predominantly forward walking (not spinning or backwards)
        mean_spd = float(np.mean(pel_speed[i0:i1]))
        mean_fwd = float(np.mean(fwd_speed[i0:i1]))
        if mean_spd < 0.20 * froude_vel_scale or mean_fwd < 0.70 * mean_spd:
            continue
        if abs(float(pel_yaw[i1] - pel_yaw[i0])) > math.radians(35.0):
            continue
        # Exclude hands raised high (carrying / waving / reaching) so arm-swing prior reflects free walking
        lw_z_rel = body_pos[i0:i1, 2, 2]
        rw_z_rel = body_pos[i0:i1, 3, 2]
        if float(np.max(lw_z_rel)) > 0.25 * leg_len or float(np.max(rw_z_rel)) > 0.25 * leg_len:
            continue

        grid = np.linspace(0.0, i1 - i0 - 1, PHASE_BINS, endpoint=False)
        src_x = np.arange(i1 - i0)

        def _resamp(arr: np.ndarray) -> np.ndarray:
            return np.interp(grid, src_x, arr[i0:i1])

        pel_z_n = (_resamp(pel_pos[:, 2]) - z0) / leg_len
        # Pelvis lateral offset relative to midpoint of both feet in heading frame
        foot_mid_y = 0.5 * (body_pos[:, 4, 1] + body_pos[:, 5, 1])
        pel_y_n = (-_resamp(foot_mid_y)) / half_stance_y  # +Y = pelvis shifted toward left foot
        t_yaw = _resamp(torso_yaw_rel)
        t_pitch = _resamp(torso_pitch)
        lw_x_n = (_resamp(body_pos[:, 2, 0]) - float(ctx["lw_rel0"][0])) / arm_reach
        rw_x_n = (_resamp(body_pos[:, 3, 0]) - float(ctx["rw_rel0"][0])) / arm_reach
        lw_z_n = (_resamp(body_pos[:, 2, 2]) - float(ctx["lw_rel0"][2])) / arm_reach
        rw_z_n = (_resamp(body_pos[:, 3, 2]) - float(ctx["rw_rel0"][2])) / arm_reach
        lf_x_n = _resamp(body_pos[:, 4, 0]) / leg_len
        rf_x_n = _resamp(body_pos[:, 5, 0]) / leg_len

        # Contralateral correlation: left wrist vs left foot should be negative (anti-phase)
        if np.std(lw_x_n) > 1e-4 and np.std(lf_x_n) > 1e-4 and np.std(rw_x_n) > 1e-4 and np.std(rf_x_n) > 1e-4:
            r_l = float(np.corrcoef(lw_x_n, lf_x_n)[0, 1])
            r_r = float(np.corrcoef(rw_x_n, rf_x_n)[0, 1])
            r_arm_leg = 0.5 * (r_l + r_r)
        else:
            r_arm_leg = 0.0

        ds_ratio = float(np.mean(l_st[i0:i1] & r_st[i0:i1]))
        arm_ptp_n = 0.5 * (float(np.ptp(lw_x_n)) + float(np.ptp(rw_x_n)))
        torso_ptp_deg = float(np.degrees(np.ptp(t_yaw)))
        pel_z_ptp_n = float(np.ptp(pel_z_n))
        pel_drop_n = float(-np.min(pel_z_n))

        cycles_pel_z.append(pel_z_n)
        cycles_pel_y.append(pel_y_n)
        cycles_torso_yaw.append(t_yaw)
        cycles_torso_pitch.append(t_pitch)
        cycles_lw_x.append(lw_x_n)
        cycles_rw_x.append(rw_x_n)
        cycles_lw_z.append(lw_z_n)
        cycles_rw_z.append(rw_z_n)
        cycles_lf_x.append(lf_x_n)
        cycles_rf_x.append(rf_x_n)
        cycles_meta.append([mean_spd / froude_vel_scale, ds_ratio, r_arm_leg, arm_ptp_n, torso_ptp_deg, pel_z_ptp_n, pel_drop_n])

    # Walking speed envelopes (upright non-jumping clips)
    walk_frames = upright & (pel_speed > 0.15) & (pel_speed < 2.5)
    speed_env = None
    if np.sum(walk_frames) >= 15:
        ankle_spd = np.maximum(l_vel_xy[walk_frames], r_vel_xy[walk_frames])
        speed_env = [
            float(np.percentile(pel_speed[walk_frames], 95)),
            float(np.percentile(ankle_spd, 95)),
            float(np.percentile(np.abs(yaw_rate[walk_frames]), 95)),
        ]

    if not steps_out and not cycles_meta and not turn_samples:
        return None

    return {
        "steps": steps_out,
        "swing_z": swing_z_curves,
        "swing_pitch": swing_pitch_curves,
        "turn": turn_samples,
        "cycles_pel_z": cycles_pel_z,
        "cycles_pel_y": cycles_pel_y,
        "cycles_torso_yaw": cycles_torso_yaw,
        "cycles_torso_pitch": cycles_torso_pitch,
        "cycles_lw_x": cycles_lw_x,
        "cycles_rw_x": cycles_rw_x,
        "cycles_lw_z": cycles_lw_z,
        "cycles_rw_z": cycles_rw_z,
        "cycles_meta": cycles_meta,
        "speed_env": speed_env,
    }


def _fit_fourier(curve: np.ndarray, harmonics: tuple[int, ...]) -> dict[str, float]:
    """Fit mean + cosine/sine Fourier coefficients over [0, 1) uniform phase grid."""
    n = len(curve)
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    out: dict[str, float] = {"mean": round(float(np.mean(curve)), 5)}
    for k in harmonics:
        ck = float(2.0 / n * np.sum(curve * np.cos(k * phi)))
        sk = float(2.0 / n * np.sum(curve * np.sin(k * phi)))
        out[f"c{k}"] = round(ck, 5)
        out[f"s{k}"] = round(sk, 5)
    return out


def _select_training_clips(manifest_path: Path, max_per_subset: dict[str, int], seed: int = 42) -> list[str]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_sub: dict[str, list[str]] = {}
    for entry in man["clips"]:
        sub = str(entry.get("subset", ""))
        path = str(entry["path"])
        motion = str(entry.get("motion", path))
        if sub == "100style":
            if _EXCLUDED_100STYLE_RE.search(motion):
                continue
            if not _NATURAL_100STYLE_RE.search(motion):
                continue
        by_sub.setdefault(sub, []).append(path)

    rng = np.random.default_rng(seed)
    selected: list[str] = []
    for sub, cap in max_per_subset.items():
        pool = sorted(by_sub.get(sub, []))
        if not pool:
            continue
        if len(pool) <= cap:
            selected.extend(pool)
        else:
            idx = rng.choice(len(pool), size=cap, replace=False)
            selected.extend(pool[i] for i in sorted(idx))
    return selected


def _aggregate_robot(
    robot: str,
    clip_paths: list[str],
    workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    _init_worker(robot)
    meta_ctx = {
        "z0": _WORKER_CTX["z0"],
        "ankle_z0": _WORKER_CTX["ankle_z0"],
        "leg_len": _WORKER_CTX["leg_len"],
        "arm_reach": _WORKER_CTX["arm_reach"],
        "height_m": _WORKER_CTX["height_m"],
        "half_stance_y": _WORKER_CTX["half_stance_y"],
        "ankle_pitch0_deg": math.degrees(_WORKER_CTX["ankle_pitch0"]),
    }

    steps_all: list[list[float]] = []
    swing_z_all: list[np.ndarray] = []
    swing_p_all: list[np.ndarray] = []
    turn_all: list[list[float]] = []
    cyc_pel_z: list[np.ndarray] = []
    cyc_pel_y: list[np.ndarray] = []
    cyc_tyaw: list[np.ndarray] = []
    cyc_tpitch: list[np.ndarray] = []
    cyc_lwx: list[np.ndarray] = []
    cyc_rwx: list[np.ndarray] = []
    cyc_lwz: list[np.ndarray] = []
    cyc_rwz: list[np.ndarray] = []
    cyc_meta: list[list[float]] = []
    speed_envs: list[list[float]] = []
    ok_clips = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(robot,),
    ) as ex:
        for res in ex.map(_extract_clip_stats, clip_paths, chunksize=8):
            if res is None:
                continue
            ok_clips += 1
            steps_all.extend(res["steps"])
            swing_z_all.extend(res["swing_z"])
            swing_p_all.extend(res["swing_pitch"])
            turn_all.extend(res["turn"])
            cyc_pel_z.extend(res["cycles_pel_z"])
            cyc_pel_y.extend(res["cycles_pel_y"])
            cyc_tyaw.extend(res["cycles_torso_yaw"])
            cyc_tpitch.extend(res["cycles_torso_pitch"])
            cyc_lwx.extend(res["cycles_lw_x"])
            cyc_rwx.extend(res["cycles_rw_x"])
            cyc_lwz.extend(res["cycles_lw_z"])
            cyc_rwz.extend(res["cycles_rw_z"])
            cyc_meta.extend(res["cycles_meta"])
            if res["speed_env"] is not None:
                speed_envs.append(res["speed_env"])

    elapsed = time.perf_counter() - t0
    steps = np.asarray(steps_all, dtype=np.float64) if steps_all else np.zeros((0, 12))
    cmeta = np.asarray(cyc_meta, dtype=np.float64) if cyc_meta else np.zeros((0, 7))
    turns = np.asarray(turn_all, dtype=np.float64) if turn_all else np.zeros((0, 2))
    senv = np.asarray(speed_envs, dtype=np.float64) if speed_envs else np.zeros((0, 3))

    leg_len = meta_ctx["leg_len"]
    arm_reach = meta_ctx["arm_reach"]

    # 1. Fit step_len_norm = a0 + a1 * Fr (forward walking steps)
    fwd_steps = steps[(steps[:, 11] > 0.65) & (steps[:, 4] >= 0.08) & (steps[:, 4] <= 0.65)] if len(steps) else steps
    if len(fwd_steps) >= 30:
        A = np.column_stack([np.ones(len(fwd_steps)), fwd_steps[:, 4]])
        sl_coef, *_ = np.linalg.lstsq(A, fwd_steps[:, 1], rcond=None)
        dur_coef, *_ = np.linalg.lstsq(A, fwd_steps[:, 3], rcond=None)
    else:
        sl_coef = np.array([0.22, 1.15])
        dur_coef = np.array([1.75, -0.85])

    # 2. Fit lift_norm = c0 + c1 * step_len_norm + c2 * Fr (all clean steps including shuffles!)
    clean_steps = steps[(steps[:, 1] >= 0.01) & (steps[:, 1] <= 1.1) & (steps[:, 2] <= 0.35)] if len(steps) else steps
    if len(clean_steps) >= 30:
        B = np.column_stack([np.ones(len(clean_steps)), clean_steps[:, 1], clean_steps[:, 4]])
        lift_coef, *_ = np.linalg.lstsq(B, clean_steps[:, 2], rcond=None)
        # Ensure physically sensible positive floor + monotonic slope
        lift_c0 = float(np.clip(lift_coef[0], 0.015, 0.055))
        lift_c1 = float(np.clip(lift_coef[1], 0.05, 0.25))
        lift_c2 = float(np.clip(lift_coef[2], 0.0, 0.15))
    else:
        lift_c0, lift_c1, lift_c2 = 0.024, 0.13, 0.04

    shuffle_steps = clean_steps[clean_steps[:, 9] <= 0.14] if len(clean_steps) else np.zeros((0, 12))
    walk_steps = fwd_steps[fwd_steps[:, 9] >= 0.20] if len(fwd_steps) else np.zeros((0, 12))
    apex_tau = float(np.median(walk_steps[:, 6])) if len(walk_steps) else 0.45

    # Swing shape & pitch median curves
    if swing_z_all:
        sz_med = np.median(np.asarray(swing_z_all), axis=0)
        sz_med = np.clip(sz_med, 0.0, 1.0)
        sz_med[0] = 0.0
        sz_med[-1] = 0.0
        if sz_med.max() > 1e-4:
            sz_med /= sz_med.max()
    else:
        t33 = np.linspace(0.0, 1.0, 33)
        sz_med = np.sin(np.pi * t33) ** 2

    if swing_p_all:
        sp_med = np.median(np.asarray(swing_p_all), axis=0)
    else:
        sp_med = np.zeros(33)

    # 3. Fit continuous gait-cycle phase curves (symmetrized L/R for clean bilateral symmetry!)
    if len(cyc_pel_z) >= 20:
        # Filter to clean anti-phase natural walking cycles for arm/torso/pelvis templates
        pel_z_med = np.median(np.asarray(cyc_pel_z), axis=0)
        pel_y_med = np.median(np.asarray(cyc_pel_y), axis=0)
        tyaw_med = np.median(np.asarray(cyc_tyaw), axis=0)
        tpitch_med = np.median(np.asarray(cyc_tpitch), axis=0)
        lwx_med = np.median(np.asarray(cyc_lwx), axis=0)
        rwx_med = np.median(np.asarray(cyc_rwx), axis=0)
        lwz_med = np.median(np.asarray(cyc_lwz), axis=0)
        rwz_med = np.median(np.asarray(cyc_rwz), axis=0)

        # Symmetrize L/R by half-cycle shift
        half = PHASE_BINS // 2
        pel_z_sym = 0.5 * (pel_z_med + np.roll(pel_z_med, half))
        pel_y_sym = 0.5 * (pel_y_med - np.roll(pel_y_med, half))
        tyaw_sym = 0.5 * (tyaw_med - np.roll(tyaw_med, half))
        lwx_sym = 0.5 * (lwx_med + np.roll(rwx_med, half))
        lwz_sym = 0.5 * (lwz_med + np.roll(rwz_med, half))
        ref_fr = float(np.median(cmeta[:, 0]))
        ds_med = float(np.median(cmeta[:, 1]))
        # Fit ds_ratio vs Fr
        A_ds = np.column_stack([np.ones(len(cmeta)), cmeta[:, 0]])
        ds_coef, *_ = np.linalg.lstsq(A_ds, cmeta[:, 1], rcond=None)
    else:
        phi = np.linspace(0.0, 2.0 * np.pi, PHASE_BINS, endpoint=False)
        pel_z_sym = -0.025 + 0.015 * np.cos(2.0 * phi)
        pel_y_sym = -0.25 * np.sin(phi)
        tyaw_sym = 0.05 * np.sin(phi)
        tpitch_med = np.full(PHASE_BINS, 0.04)
        lwx_sym = -0.18 * np.sin(phi)
        lwz_sym = 0.03 * np.abs(np.sin(phi))
        ref_fr = 0.30
        ds_med = 0.22
        ds_coef = np.array([0.32, -0.35])

    # Turning torso lead slope
    if len(turns) >= 30:
        slope = float(np.dot(turns[:, 0], turns[:, 1]) / max(float(np.dot(turns[:, 0], turns[:, 0])), 1e-6))
        torso_lead_gain = float(np.clip(slope, 0.0, 0.25))
    else:
        torso_lead_gain = 0.08

    # Speed limits (p90 of real walking speeds -> realistic non-over-conservative online limits)
    if len(senv) >= 10:
        p90_base = float(np.percentile(senv[:, 0], 85))
        p90_ankle = float(np.percentile(senv[:, 1], 90))
        p90_yaw = float(np.percentile(senv[:, 2], 85))
    else:
        p90_base, p90_ankle, p90_yaw = 1.25, 3.2, 1.8

    prior = {
        "version": 1,
        "robot": robot,
        "source": "tele3_retargeted_motion",
        "morphology_ref": {k: round(float(v), 5) for k, v in meta_ctx.items()},
        "gait": {
            "ref_froude": round(ref_fr, 4),
            "step_len_norm_a0": round(float(np.clip(sl_coef[0], 0.12, 0.45)), 4),
            "step_len_norm_a1": round(float(np.clip(sl_coef[1], 0.50, 1.80)), 4),
            "step_len_norm_min": 0.12,
            "step_len_norm_max": round(float(np.percentile(walk_steps[:, 1], 90)) if len(walk_steps) else 0.72, 4),
            "swing_dur_norm_b0": round(float(np.clip(dur_coef[0], 1.10, 2.30)), 4),
            "swing_dur_norm_b1": round(float(np.clip(dur_coef[1], -1.60, -0.10)), 4),
            "ds_ratio_c0": round(float(np.clip(ds_coef[0], 0.16, 0.42)), 4),
            "ds_ratio_c1": round(float(np.clip(ds_coef[1], -0.60, -0.05)), 4),
            "ds_ratio_min": 0.12,
            "ds_ratio_max": 0.34,
        },
        "swing": {
            "lift_norm_c0": round(lift_c0, 5),
            "lift_norm_c1": round(lift_c1, 5),
            "lift_norm_c2": round(lift_c2, 5),
            "lift_min_m": round(max(0.018, 0.022 * leg_len), 4),
            "lift_max_m": round(min(0.16, 0.18 * leg_len), 4),
            "apex_tau": round(float(np.clip(apex_tau, 0.32, 0.62)), 4),
            "z_curve_33": [round(float(v), 4) for v in sz_med],
            "pitch_curve_33_rad": [round(float(v), 4) for v in sp_med],
        },
        "pelvis": {
            "z_wave_norm": _fit_fourier(pel_z_sym, (2,)),
            "y_sway_norm": _fit_fourier(pel_y_sym, (1,)),
            "max_walk_drop_norm": round(float(np.clip(np.percentile(cmeta[:, 6], 75) if len(cmeta) else 0.055, 0.025, 0.075)), 4),
        },
        "torso": {
            "yaw_counter_rad": _fit_fourier(tyaw_sym, (1,)),
            "pitch_walk_mean_rad": round(float(np.clip(np.mean(tpitch_med), -0.05, 0.14)), 4),
            "turn_yaw_lead_gain": round(torso_lead_gain, 4),
        },
        "arm_swing": {
            "left_x_norm": _fit_fourier(lwx_sym, (1,)),
            "left_z_norm": _fit_fourier(lwz_sym, (1, 2)),
            "pitch_amp_rad": round(float(np.clip(1.6 * np.ptp(lwx_sym), 0.12, 0.45)), 4),
        },
        "speed_limits": {
            "walk_base_mps_p85": round(p90_base, 3),
            "walk_ankle_mps_p90": round(p90_ankle, 3),
            "walk_yaw_radps_p85": round(p90_yaw, 3),
        },
        "calibration_stats": {
            "clips_scanned": len(clip_paths),
            "clips_used": ok_clips,
            "steps_extracted": int(len(steps)),
            "shuffle_steps_extracted": int(len(shuffle_steps)),
            "cycles_extracted": int(len(cmeta)),
            "turn_samples": int(len(turns)),
            "elapsed_s": round(elapsed, 2),
        },
    }

    # Distribution summary (used for baseline_human_ref.json on heldout split!)
    def _quantiles(arr: np.ndarray) -> dict[str, float] | None:
        if len(arr) == 0:
            return None
        q = np.percentile(arr, [10, 25, 50, 75, 90])
        return {
            "n": int(len(arr)),
            "p10": round(float(q[0]), 5),
            "p25": round(float(q[1]), 5),
            "p50": round(float(q[2]), 5),
            "p75": round(float(q[3]), 5),
            "p90": round(float(q[4]), 5),
            "mean": round(float(np.mean(arr)), 5),
        }

    dist_summary = {
        "robot": robot,
        "morphology_ref": prior["morphology_ref"],
        "stats": prior["calibration_stats"],
        "walk_step_len_norm": _quantiles(walk_steps[:, 1]) if len(walk_steps) else None,
        "walk_lift_norm": _quantiles(walk_steps[:, 2]) if len(walk_steps) else None,
        "walk_lift_m": _quantiles(walk_steps[:, 10]) if len(walk_steps) else None,
        "shuffle_lift_m": _quantiles(shuffle_steps[:, 10]) if len(shuffle_steps) else None,
        "shuffle_lift_norm": _quantiles(shuffle_steps[:, 2]) if len(shuffle_steps) else None,
        "cycle_froude": _quantiles(cmeta[:, 0]) if len(cmeta) else None,
        "cycle_ds_ratio": _quantiles(cmeta[:, 1]) if len(cmeta) else None,
        "cycle_r_arm_leg": _quantiles(cmeta[:, 2]) if len(cmeta) else None,
        "cycle_arm_ptp_norm": _quantiles(cmeta[:, 3]) if len(cmeta) else None,
        "cycle_arm_ptp_cm": _quantiles(cmeta[:, 3] * arm_reach * 100.0) if len(cmeta) else None,
        "cycle_torso_yaw_ptp_deg": _quantiles(cmeta[:, 4]) if len(cmeta) else None,
        "cycle_pelvis_z_ptp_norm": _quantiles(cmeta[:, 5]) if len(cmeta) else None,
        "cycle_pelvis_drop_norm": _quantiles(cmeta[:, 6]) if len(cmeta) else None,
        "cycle_pelvis_drop_cm": _quantiles(cmeta[:, 6] * leg_len * 100.0) if len(cmeta) else None,
        "samples": {
            "walk_step_len_norm": [round(float(x), 4) for x in walk_steps[:500, 1]] if len(walk_steps) else [],
            "walk_lift_norm": [round(float(x), 4) for x in walk_steps[:500, 2]] if len(walk_steps) else [],
            "shuffle_lift_norm": [round(float(x), 4) for x in shuffle_steps[:500, 2]] if len(shuffle_steps) else [],
            "cycle_pelvis_drop_norm": [round(float(x), 4) for x in cmeta[:500, 6]] if len(cmeta) else [],
            "cycle_arm_ptp_norm": [round(float(x), 4) for x in cmeta[:500, 3]] if len(cmeta) else [],
            "cycle_torso_yaw_ptp_deg": [round(float(x), 4) for x in cmeta[:500, 4]] if len(cmeta) else [],
            "cycle_r_arm_leg": [round(float(x), 4) for x in cmeta[:500, 2]] if len(cmeta) else [],
        },
    }
    return prior, dist_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit data-driven motion priors from tele3 retargeted datasets.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing unitree_g1/agibot_a3/unitree_h2")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for motion_prior_<robot>.json and baseline_human_ref.json")
    parser.add_argument("--robots", nargs="+", default=list(ROBOTS))
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    human_ref: dict[str, Any] = {"version": 1, "source": "heldout_manifest_full.json", "robots": {}}

    train_caps = {
        "lafan1": 400,
        "100style": 1200,
        "motion_decode": 2200,
        "bones_seed": 1200,
    }

    for robot in args.robots:
        r_dir = args.data_root / robot
        train_man = r_dir / "train_manifest_s1_100pct.json"
        heldout_man = r_dir / "heldout_manifest_full.json"

        train_clips = _select_training_clips(train_man, train_caps, seed=args.seed)
        print(f"[{robot}] Mining {len(train_clips)} train clips with {args.workers} workers...", flush=True)
        prior, train_dist = _aggregate_robot(robot, train_clips, workers=args.workers)
        out_prior = args.out_dir / f"motion_prior_{robot}.json"
        out_prior.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
        print(f"[{robot}] Saved {out_prior} ({prior['calibration_stats']})", flush=True)

        held_clips = [str(e["path"]) for e in json.loads(heldout_man.read_text(encoding="utf-8"))["clips"]]
        print(f"[{robot}] Extracting heldout reference ({len(held_clips)} clips)...", flush=True)
        _, held_dist = _aggregate_robot(robot, held_clips, workers=min(args.workers, 32))
        human_ref["robots"][robot] = held_dist
        human_ref["robots"][f"{robot}_train_dist"] = {k: v for k, v in train_dist.items() if k != "samples"}

    ref_path = args.out_dir / "baseline_human_ref.json"
    ref_path.write_text(json.dumps(human_ref, indent=2) + "\n", encoding="utf-8")
    print(f"Saved heldout human reference to {ref_path}", flush=True)


if __name__ == "__main__":
    main()
