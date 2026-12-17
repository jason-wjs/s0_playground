"""M1 Mounted-Hand Baseline Evaluation Suite (Dex-Ready Sim2Sim).

Measures the real-world Command-Execution Gap when mounting pure rigid-body
dexterous hand inertia (G1+Dex3-1, A3+OmniHand Std, H2+Inspire RH56) + optional
grasped object load without altering training collision geometry:

  - Scenario A (Loaded Reach Hold): 1.0 s smooth ramp to forward bimanual
    manipulation hold + 3.0 s freeze (steady-state scored on final 2.0 s).
    Measures Virtual-Palm position error, signed Z-droop, wrist orientation
    error, peak-to-peak micro-jitter, stance slip, action smoothness, hardware
    safety, and read-only palm-envelope clearance.
  - Scenario B (Paired Bare-vs-Mounted On-Time Arrival): identical clips/seeds
    evaluated under ``bare_wrist``, ``hand_empty``, and ``hand_plus_obj`` in
    fixed WORLD coordinates (no anchor alignment hiding walk drift). Records
    On-Time Arrival Rate at scheduled grasp/target timestamps plus optional
    triple-track ``(L1 nominal, L2 dispatched, L2 measured)`` traces.
  - Scenario C (3D Wrist Contact Wrench Rejection): 4 independent 3D palm
    wrenches (``pull_x``, ``push_x``, ``lateral_y``, ``step_unload_z``) with
    0.30 s step + sudden release + 1.0 s recovery, enforcing anti-dodge stance
    foot slip (``<= 5 mm``).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import mujoco
import numpy as np

from s0_assets.hands import (
    HandSpec,
    audit_hand_envelope_clearance,
    compute_virtual_palm_pose,
    get_hand_spec,
    mounted_hand_context,
    restore_hand_inertia,
)
from s0_assets.registry import S0RobotSpec, get_robot_spec
from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_bridge.sim2sim.control import add_control_args, control_options
from s0_bridge.sim2sim.runner import Sim2SimEvaluator, load_sparse5_motion_npz

_WRENCH_FORCE_N = 12.0
_WRENCH_TORQUE_NM = 1.0


@contextmanager
def _bare_base_context(evaluator: Sim2SimEvaluator) -> Iterator[None]:
    """Ensure paired bare-vs-mounted trials always start from bare-wrist inertia, then restore."""
    base = getattr(evaluator, "_base_inertia_snapshot", None)
    if base is None:
        yield
        return
    saved = {
        "body_mass": evaluator.model.body_mass.copy(),
        "body_ipos": evaluator.model.body_ipos.copy(),
        "body_inertia": evaluator.model.body_inertia.copy(),
        "body_iquat": evaluator.model.body_iquat.copy(),
    }
    restore_hand_inertia(evaluator.model, evaluator.data, base)
    try:
        yield
    finally:
        restore_hand_inertia(evaluator.model, evaluator.data, saved)


def _quat_err_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64))), 0.0, 1.0))
    return float(np.degrees(2.0 * math.acos(dot)))


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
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


def _compute_hf_energy_pct(q_targets: np.ndarray, fps: float, cutoff_hz: float = 8.0) -> float:
    """One-sided FFT high-frequency action energy ratio (> cutoff_hz), properly doubling interior bins."""
    arr = np.asarray(q_targets, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4:
        return 0.0
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    spec_fft = np.fft.rfft(centered, axis=0)
    power = np.sum(np.abs(spec_fft) ** 2, axis=1)
    n = arr.shape[0]
    if n % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fps))
    total = float(np.sum(power[1:]))  # exclude DC
    if total <= 1e-12:
        return 0.0
    hf = float(np.sum(power[freqs > cutoff_hz]))
    return round(100.0 * hf / total, 3)


def _smooth_ramp(n: int, ramp_steps: int) -> np.ndarray:
    """C1 raised-cosine ramp from 0 to 1 over ``ramp_steps``, then held at 1."""
    w = np.ones(n, dtype=np.float32)
    r = max(1, min(int(ramp_steps), n))
    t = np.linspace(0.0, 1.0, r, dtype=np.float32)
    w[:r] = 0.5 * (1.0 - np.cos(np.pi * t))
    return w


def _build_forward_reach_hold_traj(
    spec: S0RobotSpec,
    standing_kp: np.ndarray,
    *,
    fps: float = 50.0,
    ramp_s: float = 1.0,
    hold_s: float = 3.0,
) -> tuple[np.ndarray, int]:
    """Generate a smooth 1.0 s forward bimanual manipulation reach + 3.0 s static hold."""
    base = np.asarray(standing_kp, dtype=np.float32).reshape(6, 7)
    ramp_steps = int(round(ramp_s * fps))
    hold_steps = int(round(hold_s * fps))
    total_steps = ramp_steps + hold_steps
    w = _smooth_ramp(total_steps, ramp_steps)
    reach = float(spec.morphology.arm_reach_m)

    traj = np.repeat(base[None, :, :], total_steps, axis=0)
    # Forward (+X) and slightly upward (+Z) manipulation workspace where eccentric hand gravity torque peaks
    dx = 0.25 * reach
    dz = 0.12 * reach
    traj[:, 2, 0] += w * dx
    traj[:, 2, 2] += w * dz
    traj[:, 3, 0] += w * dx
    traj[:, 3, 2] += w * dz
    return traj, ramp_steps


def _step_and_check(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None,
    ref_win: np.ndarray,
    *,
    step_idx: int,
    disturbance_fn: Callable[[int, mujoco.MjModel, mujoco.MjData], None] | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Execute one 50 Hz control tick and return ``(q_target, torque_sat, failed)``."""
    kp_gain, kd_gain, eff_lim = evaluator.control_gains(policy)

    if policy is not None:
        q, qd = evaluator.read_joint_state()
        quat_wxyz, angvel_b = evaluator.read_root_imu()
        try:
            q_target, _ = policy.step(q, qd, quat_wxyz, angvel_b, ref_win, input_in_target_order=True)
        except Exception:
            return evaluator.default_qpos.copy(), 0.0, True
        if not np.all(np.isfinite(q_target)):
            return evaluator.default_qpos.copy(), 0.0, True
    else:
        q_target = evaluator.default_qpos.copy()

    sat = evaluator._apply_pd_and_step(
        q_target,
        kp_gain,
        kd_gain,
        eff_lim,
        wrist_payload_kg=0.0,
        disturbance_fn=disturbance_fn,
        step_idx=step_idx,
    )
    mujoco.mj_forward(evaluator.model, evaluator.data)
    finite = bool(np.all(np.isfinite(evaluator.data.qpos)) and np.all(np.isfinite(evaluator.data.qvel)))
    blowup = bool(getattr(evaluator, "last_step_blowup", False)) or (not finite)
    if not blowup:
        blowup = float(np.max(np.abs(evaluator.data.qpos))) > 1e3 or float(np.max(np.abs(evaluator.data.qvel))) > 1e3
    fell, _tilt = evaluator._is_fallen() if not blowup else (True, 180.0)
    return np.asarray(q_target, dtype=np.float32), float(sat), bool(blowup or fell)


def _ref_virtual_palms(ref_kp_frame: np.ndarray, hand_spec: HandSpec | None) -> tuple[np.ndarray, np.ndarray]:
    """Compute target left/right virtual palm positions ``(2, 3)`` and quats ``(2, 4)``."""
    lp, lq = compute_virtual_palm_pose(ref_kp_frame[2, :3], ref_kp_frame[2, 3:7], hand_spec, side="left")
    rp, rq = compute_virtual_palm_pose(ref_kp_frame[3, :3], ref_kp_frame[3, 3:7], hand_spec, side="right")
    return np.stack([lp, rp], axis=0), np.stack([lq, rq], axis=0)


def _cur_virtual_palms(cur_kp_frame: np.ndarray, hand_spec: HandSpec | None) -> tuple[np.ndarray, np.ndarray]:
    lp, lq = compute_virtual_palm_pose(cur_kp_frame[2, :3], cur_kp_frame[2, 3:7], hand_spec, side="left")
    rp, rq = compute_virtual_palm_pose(cur_kp_frame[3, :3], cur_kp_frame[3, 3:7], hand_spec, side="right")
    return np.stack([lp, rp], axis=0), np.stack([lq, rq], axis=0)


def run_loaded_reach_hold(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None,
    spec: S0RobotSpec,
    hand_spec: HandSpec | None,
    *,
    object_payload_kg: float = 0.0,
    score_hand_spec: HandSpec | None = None,
    ramp_s: float = 1.0,
    hold_s: float = 3.0,
    settle_s: float = 1.0,
) -> dict[str, Any]:
    """Scenario A: Forward bimanual reach + 3.0 s static hold; scores droop, ori, and micro-jitter.

    ``score_hand_spec`` controls which ``T_wrist_to_palm`` is used to project wrist poses to the
    virtual palm (pass the target ``HandSpec`` even during the bare-wrist paired run so bare vs
    mounted virtual-palm errors are measured on the exact same lever arm).
    """
    fps = float(evaluator.control_freq_hz)
    W = policy.W if policy is not None else 10
    palm_spec = score_hand_spec if score_hand_spec is not None else hand_spec

    with mounted_hand_context(
        evaluator.model,
        evaluator.data,
        spec,
        hand_spec,
        object_payload_kg=object_payload_kg,
    ):
        standing_kp = evaluator.get_standing_keypoints()
        traj, ramp_steps = _build_forward_reach_hold_traj(spec, standing_kp, fps=fps, ramp_s=ramp_s, hold_s=hold_s)
        T = int(traj.shape[0])
        steady_start = min(T - 1, ramp_steps + int(round(settle_s * fps)))

        evaluator.reset()
        if policy is not None:
            policy.reset()

        failed = False
        q_targets: list[np.ndarray] = []
        sat_vals: list[float] = []
        coll_vals: list[float] = []
        slip_vals: list[float] = []
        steady_palm_cur: list[np.ndarray] = []  # (N_steady, 2, 3)
        steady_palm_err_m: list[float] = []
        steady_z_droop_l_m: list[float] = []
        steady_z_droop_r_m: list[float] = []
        steady_wrist_ori_deg: list[float] = []
        env_clearances_mm: list[float] = []
        env_colls: list[float] = []

        n_trans = max(1, T - 1)
        for t in range(n_trans):
            idx = np.minimum(np.arange(t, t + W + 1), T - 1)
            ref_win = traj[idx]
            t_next = min(t + 1, T - 1)
            q_tgt, sat, fail_now = _step_and_check(evaluator, policy, ref_win, step_idx=t)
            q_targets.append(q_tgt)
            sat_vals.append(sat)
            coll_vals.append(1.0 if evaluator.has_self_collision() else 0.0)
            if fail_now:
                failed = True
                break

            cur_kp = evaluator.read_sparse5_keypoints()
            ref_cur = traj[t_next]
            cur_pp, _ = _cur_virtual_palms(cur_kp, palm_spec)
            ref_pp, _ = _ref_virtual_palms(ref_cur, palm_spec)

            if t_next >= steady_start:
                steady_palm_cur.append(cur_pp.copy())
                steady_palm_err_m.append(float(np.mean(np.linalg.norm(cur_pp - ref_pp, axis=-1))))
                # Positive Z-droop means actual palm hangs below reference palm; track per hand so +/- cannot cancel
                steady_z_droop_l_m.append(float(ref_pp[0, 2] - cur_pp[0, 2]))
                steady_z_droop_r_m.append(float(ref_pp[1, 2] - cur_pp[1, 2]))
                ori_l = _quat_err_deg(cur_kp[2, 3:7], ref_cur[2, 3:7])
                ori_r = _quat_err_deg(cur_kp[3, 3:7], ref_cur[3, 3:7])
                steady_wrist_ori_deg.append(0.5 * (ori_l + ori_r))
                contacts, slip = evaluator.read_foot_contacts_and_slip()
                if any(contacts):
                    slip_vals.append(float(slip) * 1000.0)
                if palm_spec is not None and (t_next - steady_start) % 5 == 0:
                    aud = audit_hand_envelope_clearance(evaluator.model, evaluator.data, spec, palm_spec)
                    env_clearances_mm.append(float(aud["min_clearance_mm"]))
                    env_colls.append(1.0 if aud["collision"] else 0.0)

        completed = not failed and len(steady_palm_cur) > 0
        q_arr = np.stack(q_targets, axis=0) if q_targets else np.zeros((0, evaluator.J), dtype=np.float32)
        act_rate = float(np.sqrt(np.mean((np.diff(q_arr, axis=0) * fps) ** 2))) if q_arr.shape[0] >= 2 else 0.0
        hf_pct = _compute_hf_energy_pct(q_arr, fps=fps, cutoff_hz=8.0)

        jitter_p2p_mm: float | None = None
        if len(steady_palm_cur) >= 2:
            pc = np.stack(steady_palm_cur, axis=0)  # (N, 2, 3)
            span_l = float(np.linalg.norm(np.max(pc[:, 0], axis=0) - np.min(pc[:, 0], axis=0))) * 1000.0
            span_r = float(np.linalg.norm(np.max(pc[:, 1], axis=0) - np.min(pc[:, 1], axis=0))) * 1000.0
            jitter_p2p_mm = round(0.5 * (span_l + span_r), 3)

        droop_l_mm = round(float(np.mean(steady_z_droop_l_m)) * 1000.0, 2) if steady_z_droop_l_m else None
        droop_r_mm = round(float(np.mean(steady_z_droop_r_m)) * 1000.0, 2) if steady_z_droop_r_m else None
        droop_mean_mm = (
            round(0.5 * (droop_l_mm + droop_r_mm), 2)
            if (droop_l_mm is not None and droop_r_mm is not None)
            else None
        )
        droop_max_abs_mm = (
            round(max(abs(droop_l_mm), abs(droop_r_mm)), 2)
            if (droop_l_mm is not None and droop_r_mm is not None)
            else None
        )

        return {
            **evaluator.stats.report(),
            "completed": completed,
            "steps": len(q_targets),
            "total_steps": n_trans,
            "palm_pos_err_mm": round(float(np.mean(steady_palm_err_m)) * 1000.0, 2) if steady_palm_err_m else None,
            "palm_pos_p95_mm": round(float(np.percentile(steady_palm_err_m, 95)) * 1000.0, 2) if steady_palm_err_m else None,
            "palm_z_droop_mm": droop_mean_mm,
            "palm_z_droop_left_mm": droop_l_mm,
            "palm_z_droop_right_mm": droop_r_mm,
            "palm_z_droop_max_abs_mm": droop_max_abs_mm,
            "wrist_ori_err_deg": round(float(np.mean(steady_wrist_ori_deg)), 2) if steady_wrist_ori_deg else None,
            "palm_jitter_p2p_mm": jitter_p2p_mm,
            "stance_slip_mm_s": round(float(np.mean(slip_vals)), 3) if slip_vals else None,
            "act_rate_rad_s": round(act_rate, 3),
            "hf_gt8hz_pct": hf_pct,
            "torque_sat_pct": round(float(np.mean(sat_vals)) * 100.0, 3) if sat_vals else 0.0,
            "self_coll_pct": round(float(np.mean(coll_vals)) * 100.0, 3) if coll_vals else 0.0,
            "hand_envelope_min_clearance_mm": round(float(np.min(env_clearances_mm)), 2) if env_clearances_mm else None,
            "hand_envelope_coll_pct": round(float(np.mean(env_colls)) * 100.0, 3) if env_colls else None,
        }


def run_wrist_3d_wrench_suite(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None,
    spec: S0RobotSpec,
    hand_spec: HandSpec | None,
    *,
    object_payload_kg: float = 0.0,
    force_n: float = _WRENCH_FORCE_N,
    torque_nm: float = _WRENCH_TORQUE_NM,
) -> dict[str, Any]:
    """Scenario C: 4 independent 3D contact wrench trials at the right virtual palm.

    Tests ``pull_x``, ``push_x``, ``lateral_y``, and ``step_unload_z`` (0.30 s step +
    sudden release + 1.0 s recovery). Measures peak palm deviation, recovery error in
    ``[+0.5 s, +1.0 s]`` after unload, and max horizontal stance-ankle displacement
    to prevent stepping/sliding away from the wrench.
    """
    fps = float(evaluator.control_freq_hz)
    W = policy.W if policy is not None else 10
    trials_spec = [
        ("pull_x", (-force_n, 0.0, 0.0), (torque_nm, 0.0, 0.0)),
        ("push_x", (force_n, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("lateral_y", (0.0, force_n, 0.0), (0.0, 0.0, 0.0)),
        ("step_unload_z", (0.0, 0.0, -force_n), (0.0, 0.0, 0.0)),
    ]

    ramp_s = 1.0
    settle_s = 0.8
    wrench_s = 0.30
    recover_s = 1.0
    total_hold_s = settle_s + wrench_s + recover_s

    per_trial: list[dict[str, Any]] = []
    right_wrist_bid = int(evaluator.wrist_bids[1])
    right_target_bid = right_wrist_bid
    if hand_spec is not None:
        tb_id = mujoco.mj_name2id(evaluator.model, mujoco.mjtObj.mjOBJ_BODY, hand_spec.target_bodies[1])
        if tb_id >= 0:
            right_target_bid = int(tb_id)

    with mounted_hand_context(
        evaluator.model,
        evaluator.data,
        spec,
        hand_spec,
        object_payload_kg=object_payload_kg,
    ):
        standing_kp = evaluator.get_standing_keypoints()
        traj, ramp_steps = _build_forward_reach_hold_traj(
            spec, standing_kp, fps=fps, ramp_s=ramp_s, hold_s=total_hold_s
        )
        T = int(traj.shape[0])
        t_wrench_start = ramp_steps + int(round(settle_s * fps))
        t_wrench_end = t_wrench_start + max(1, int(round(wrench_s * fps)))
        t_rec_start = t_wrench_end + int(round(0.50 * fps))

        for name, f_vec, tau_vec in trials_spec:
            f_world = np.asarray(f_vec, dtype=np.float64)
            tau_world = np.asarray(tau_vec, dtype=np.float64)

            def _wrench_fn(step_idx: int, _model: mujoco.MjModel, data: mujoco.MjData) -> None:
                if t_wrench_start <= step_idx < t_wrench_end:
                    # Apply force & torque at virtual palm -> exact equivalent spatial wrench at xipos[target_bid]
                    p_w = data.xpos[right_wrist_bid]
                    q_w = data.xquat[right_wrist_bid]
                    p_palm, _ = compute_virtual_palm_pose(p_w, q_w, hand_spec, side="right")
                    lever = p_palm - data.xipos[right_target_bid]
                    data.xfrc_applied[right_target_bid, 0:3] += f_world
                    data.xfrc_applied[right_target_bid, 3:6] += tau_world + np.cross(lever, f_world)

            evaluator.reset()
            if policy is not None:
                policy.reset()

            failed = False
            ankle_xy_ref: np.ndarray | None = None
            max_ankle_slip_m = 0.0
            peak_palm_dev_m = 0.0
            rec_errs_m: list[float] = []
            env_colls: list[float] = []

            n_trans = max(1, T - 1)
            for t in range(n_trans):
                idx = np.minimum(np.arange(t, t + W + 1), T - 1)
                ref_win = traj[idx]
                t_next = min(t + 1, T - 1)
                _, _sat, fail_now = _step_and_check(
                    evaluator, policy, ref_win, step_idx=t, disturbance_fn=_wrench_fn
                )
                if fail_now:
                    failed = True
                    break

                cur_kp = evaluator.read_sparse5_keypoints()
                ref_cur = traj[t_next]
                if t == t_wrench_start - 1:
                    ankle_xy_ref = cur_kp[4:6, :2].astype(np.float64).copy()

                if t >= t_wrench_start:
                    cur_pp, _ = _cur_virtual_palms(cur_kp, hand_spec)
                    ref_pp, _ = _ref_virtual_palms(ref_cur, hand_spec)
                    dev_r = float(np.linalg.norm(cur_pp[1] - ref_pp[1]))
                    peak_palm_dev_m = max(peak_palm_dev_m, dev_r)
                    if ankle_xy_ref is not None:
                        slip_now = float(np.max(np.linalg.norm(cur_kp[4:6, :2] - ankle_xy_ref, axis=-1)))
                        max_ankle_slip_m = max(max_ankle_slip_m, slip_now)
                    if hand_spec is not None and (t - t_wrench_start) % 5 == 0:
                        aud = audit_hand_envelope_clearance(evaluator.model, evaluator.data, spec, hand_spec)
                        env_colls.append(1.0 if aud["collision"] else 0.0)
                    if t >= t_rec_start:
                        rec_errs_m.append(dev_r)

            completed = not failed and len(rec_errs_m) > 0
            per_trial.append(
                {
                    "trial": name,
                    **evaluator.stats.report(),
                    "completed": completed,
                    "peak_palm_dev_mm": round(peak_palm_dev_m * 1000.0, 2) if completed else None,
                    "recovery_palm_err_mm": round(float(np.mean(rec_errs_m)) * 1000.0, 2) if rec_errs_m else None,
                    "stance_foot_slip_mm": round(max_ankle_slip_m * 1000.0, 2) if completed else None,
                    "hand_envelope_coll_pct": round(float(np.mean(env_colls)) * 100.0, 3) if env_colls else None,
                }
            )

    comp_pct = round(100.0 * float(np.mean([1.0 if r["completed"] else 0.0 for r in per_trial])), 2)
    valid_peaks = [r["peak_palm_dev_mm"] for r in per_trial if r["peak_palm_dev_mm"] is not None]
    valid_recs = [r["recovery_palm_err_mm"] for r in per_trial if r["recovery_palm_err_mm"] is not None]
    valid_slips = [r["stance_foot_slip_mm"] for r in per_trial if r["stance_foot_slip_mm"] is not None]
    valid_env = [r["hand_envelope_coll_pct"] for r in per_trial if r["hand_envelope_coll_pct"] is not None]
    return {
        "force_n": float(force_n),
        "torque_nm": float(torque_nm),
        "completion_pct": comp_pct,
        "mean_peak_palm_dev_mm": round(float(np.mean(valid_peaks)), 2) if valid_peaks else None,
        "mean_recovery_palm_err_mm": round(float(np.mean(valid_recs)), 2) if valid_recs else None,
        "max_stance_foot_slip_mm": round(float(np.max(valid_slips)), 2) if valid_slips else None,
        "mean_hand_envelope_coll_pct": round(float(np.mean(valid_env)), 3) if valid_env else None,
        "trials": per_trial,
    }


def _quat_angvel_world(q0: np.ndarray, q1: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-frame angular velocity ``(3,)`` from unit wxyz ``q0 -> q1`` over ``dt``."""
    if dt <= 1e-9:
        return np.zeros(3, dtype=np.float64)
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    a_inv = np.array([a[0], -a[1], -a[2], -a[3]], dtype=np.float64)
    dq = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(dq, b, a_inv)
    ang = 2.0 * math.atan2(float(np.linalg.norm(dq[1:4])), max(float(abs(dq[0])), 1e-12))
    sin_half = float(np.linalg.norm(dq[1:4]))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return (dq[1:4] / sin_half) * (ang / dt)


def _extract_grasp_onset_steps(grasp_active: np.ndarray, fps_src: float, target_fps: float, T_target: int) -> list[int]:
    """Detect rising-edge grasp onsets independently per hand column and map to ``target_fps``."""
    ga = np.asarray(grasp_active, dtype=bool)
    if ga.ndim == 0 or ga.shape[0] <= 1:
        return []
    cols = ga[:, None] if ga.ndim == 1 else ga.reshape(ga.shape[0], -1)
    onsets: set[int] = set()
    for c in range(cols.shape[1]):
        col = cols[:, c]
        edges = np.where(col[1:] & (~col[:-1]))[0] + 1
        for s in edges:
            s_tgt = int(round(float(s) * float(target_fps) / max(float(fps_src), 1e-3)))
            if 1 <= s_tgt < T_target:
                onsets.add(s_tgt)
    return sorted(onsets)


def resolve_heldout_clips(clips_dir: Path) -> list[Path]:
    """Resolve heldout-only synthetic `.npz` clips without leaking `train/` split clips."""
    cdir = Path(clips_dir).expanduser().resolve()
    if not cdir.exists():
        return []
    heldout_manifest = cdir / "heldout_synth_manifest.json"
    if heldout_manifest.is_file():
        raw = json.loads(heldout_manifest.read_text(encoding="utf-8"))
        entries = raw.get("clips") or raw.get("motions") or []
        out: list[Path] = []
        for e in entries:
            rel = e["path"] if isinstance(e, dict) else str(e)
            p = Path(rel)
            if not p.is_absolute():
                p = (cdir / p).resolve()
            if p.is_file():
                out.append(p)
        return sorted(out)
    heldout_subdir = cdir / "heldout"
    if heldout_subdir.is_dir():
        return sorted(heldout_subdir.rglob("*.npz"))
    if (cdir / "train").is_dir() or (cdir / "train_synth_manifest.json").is_file():
        return []
    return sorted(cdir.rglob("*.npz"))


def _load_clip_with_init(
    clip_path: Path,
    spec: S0RobotSpec,
    target_fps: float,
) -> dict[str, Any]:
    """Load sparse5 trajectory, frame-0 pose + velocity initial state, and scheduled arrival steps."""
    ref_kp = load_sparse5_motion_npz(clip_path, spec, target_fps=target_fps)
    T = int(ref_kp.shape[0])
    d = np.load(str(clip_path), allow_pickle=True)
    fps_src = float(d["fps"].reshape(-1)[0]) if "fps" in d else target_fps
    dt_src = 1.0 / max(fps_src, 1e-3)

    init_root_pos = None
    init_root_quat = None
    init_joint_pos = None
    init_root_vel = None
    init_joint_vel = None
    if "root_pos" in d and "root_quat" in d and "joint_pos" in d:
        rp_arr = np.asarray(d["root_pos"], dtype=np.float64)
        rq_arr = np.asarray(d["root_quat"], dtype=np.float64)
        q_arr = np.asarray(d["joint_pos"], dtype=np.float64)
        if "joint_names" in d:
            raw_names = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in d["joint_names"]]
            name_to_idx = {n: i for i, n in enumerate(raw_names)}
            if all(n in name_to_idx for n in spec.joint_names):
                col_idx = [name_to_idx[n] for n in spec.joint_names]
                q_arr = q_arr[:, col_idx]
        init_root_pos = rp_arr[0]
        init_root_quat = rq_arr[0]
        if q_arr.shape[1] == spec.num_joints:
            init_joint_pos = q_arr[0]
            if rp_arr.shape[0] >= 2:
                v_lin = (rp_arr[1] - rp_arr[0]) / dt_src
                v_ang_w = _quat_angvel_world(rq_arr[0], rq_arr[1], dt_src)
                R0 = _quat_wxyz_to_rotmat(rq_arr[0])
                # MuJoCo freejoint qvel[0:3]=world linear vel, qvel[3:6]=local body angular vel
                init_root_vel = np.concatenate([v_lin, R0.T @ v_ang_w])
                init_joint_vel = (q_arr[1] - q_arr[0]) / dt_src
    elif "qpos" in d:
        qp = np.asarray(d["qpos"], dtype=np.float64)
        if qp.shape[1] >= 7 + spec.num_joints:
            init_root_pos = qp[0, 0:3]
            init_root_quat = qp[0, 3:7]
            init_joint_pos = qp[0, 7 : 7 + spec.num_joints]
            if qp.shape[0] >= 2:
                v_lin = (qp[1, 0:3] - qp[0, 0:3]) / dt_src
                v_ang_w = _quat_angvel_world(qp[0, 3:7], qp[1, 3:7], dt_src)
                R0 = _quat_wxyz_to_rotmat(qp[0, 3:7])
                init_root_vel = np.concatenate([v_lin, R0.T @ v_ang_w])
                init_joint_vel = (qp[1, 7 : 7 + spec.num_joints] - qp[0, 7 : 7 + spec.num_joints]) / dt_src

    # Scheduled evaluation/grasp arrival steps: per-hand grasp-onset transitions if present, else 75% and terminal
    eval_steps = _extract_grasp_onset_steps(d["grasp_active"], fps_src, target_fps, T) if "grasp_active" in d else []
    if not eval_steps:
        eval_steps = sorted({max(1, int(round(0.75 * (T - 1)))), max(1, T - 1)})

    return {
        "name": clip_path.stem,
        "path": str(clip_path),
        "ref_kp": ref_kp,
        "init_root_pos": init_root_pos,
        "init_root_quat": init_root_quat,
        "init_joint_pos": init_joint_pos,
        "init_root_vel": init_root_vel,
        "init_joint_vel": init_joint_vel,
        "eval_steps": eval_steps,
    }


def _build_builtin_arrival_tasks(
    evaluator: Sim2SimEvaluator,
    spec: S0RobotSpec,
    *,
    fps: float = 50.0,
) -> list[dict[str, Any]]:
    """Fallback deterministic manipulation tasks when no external synth clips are supplied."""
    standing = evaluator.get_standing_keypoints()
    reach = float(spec.morphology.arm_reach_m)
    z0 = float(spec.morphology.standing_pelvis_z_m)
    tasks: list[dict[str, Any]] = []

    # 1. Forward bimanual reach
    t_fw, ramp = _build_forward_reach_hold_traj(spec, standing, fps=fps, ramp_s=1.2, hold_s=1.5)
    tasks.append({"name": "builtin_forward_reach", "path": "builtin", "ref_kp": t_fw, "init_root_pos": None, "init_root_quat": None, "init_joint_pos": None, "eval_steps": [ramp + int(0.5 * fps), t_fw.shape[0] - 1]})

    # 2. Crouch & forward reach
    t_cr = t_fw.copy()
    w = _smooth_ramp(t_cr.shape[0], ramp)
    t_cr[:, 0:4, 2] -= w[:, None] * min(0.12, 0.12 * z0)
    tasks.append({"name": "builtin_crouch_reach", "path": "builtin", "ref_kp": t_cr, "init_root_pos": None, "init_root_quat": None, "init_joint_pos": None, "eval_steps": [ramp + int(0.5 * fps), t_cr.shape[0] - 1]})

    # 3. Asymmetric lateral right reach
    t_lat = np.repeat(standing[None, :, :], int(round(2.5 * fps)), axis=0)
    wl = _smooth_ramp(t_lat.shape[0], int(round(1.0 * fps)))
    t_lat[:, 3, 0] += wl * (0.22 * reach)
    t_lat[:, 3, 1] -= wl * (0.14 * reach)
    t_lat[:, 3, 2] += wl * (0.14 * reach)
    tasks.append({"name": "builtin_right_lateral_reach", "path": "builtin", "ref_kp": t_lat, "init_root_pos": None, "init_root_quat": None, "init_joint_pos": None, "eval_steps": [int(1.5 * fps), t_lat.shape[0] - 1]})
    return tasks


def _anchor_align_ref_kp(cur_kp: np.ndarray, ref_kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cur_rp = cur_kp[0, :3].astype(np.float64)
    ref_rp = ref_kp[0, :3].astype(np.float64)
    R_cur = _quat_wxyz_to_rotmat(cur_kp[0, 3:7])
    R_ref = _quat_wxyz_to_rotmat(ref_kp[0, 3:7])
    dR = R_cur @ R_ref.T
    dyaw = math.atan2(float(dR[1, 0]), float(dR[0, 0]))
    cy, sy = math.cos(dyaw), math.sin(dyaw)
    dR_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    anchor = np.array([cur_rp[0], cur_rp[1], ref_rp[2]], dtype=np.float64)
    pos_a = anchor[None, :] + (ref_kp[:, :3].astype(np.float64) - ref_rp[None, :]) @ dR_yaw.T
    q_yaw = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
    rot_a = np.zeros((6, 4), dtype=np.float64)
    for k in range(6):
        mujoco.mju_mulQuat(rot_a[k], q_yaw, ref_kp[k, 3:7].astype(np.float64))
    return pos_a, rot_a


def run_paired_arrival_suite(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None,
    spec: S0RobotSpec,
    hand_spec: HandSpec,
    *,
    clip_paths: Sequence[Path] | None = None,
    object_payload_kg: float | None = None,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    """Scenario B: Paired ``bare_wrist`` vs ``hand_empty`` vs ``hand_plus_obj`` On-Time Arrival.

    Evaluates every clip in fixed WORLD coordinates (no anchor alignment) using the same
    ``T_wrist_to_palm`` virtual palm transform across all 3 conditions, plus anchor-relative
    palm tracking and optional triple-track ``(L1 nominal, L2 dispatched, L2 measured)`` `.npz`
    recording.
    """
    fps = float(evaluator.control_freq_hz)
    W = policy.W if policy is not None else 10
    obj_kg = hand_spec.default_object_payload_kg if object_payload_kg is None else float(object_payload_kg)

    if clip_paths is None:
        tasks = _build_builtin_arrival_tasks(evaluator, spec, fps=fps)
    else:
        resolved_paths = [Path(p) for p in clip_paths]
        if not resolved_paths:
            raise ValueError("clip_paths was explicitly provided but contains no held-out clips")
        tasks = [_load_clip_with_init(p, spec, target_fps=fps) for p in resolved_paths]

    conditions: list[tuple[str, HandSpec | None, float]] = [
        ("bare_wrist", None, 0.0),
        ("hand_empty", hand_spec, 0.0),
        ("hand_plus_obj", hand_spec, obj_kg),
    ]

    cond_results: dict[str, Any] = {}
    for cond_name, mount_spec, payload_kg in conditions:
        per_clip: list[dict[str, Any]] = []
        with mounted_hand_context(
            evaluator.model,
            evaluator.data,
            spec,
            mount_spec,
            object_payload_kg=payload_kg,
        ):
            for task in tasks:
                ref_kp = task["ref_kp"]
                T = int(ref_kp.shape[0])
                eval_steps = task["eval_steps"]

                if task["init_root_pos"] is not None:
                    evaluator.reset(
                        root_pos=task["init_root_pos"],
                        root_quat=task["init_root_quat"],
                        joint_pos=task["init_joint_pos"],
                    )
                    if task.get("init_root_vel") is not None:
                        evaluator.data.qvel[0:6] = np.asarray(task["init_root_vel"], dtype=np.float64)
                    if task.get("init_joint_vel") is not None:
                        jvel = np.asarray(task["init_joint_vel"], dtype=np.float64)
                        for i in range(evaluator.J):
                            evaluator.data.qvel[evaluator.j_dofadr[i]] = float(jvel[i])
                    mujoco.mj_forward(evaluator.model, evaluator.data)
                else:
                    evaluator.reset()
                if policy is not None:
                    policy.reset()

                n_trans = max(1, T - 1)
                failed = False
                steps_done = 0
                world_palm_errs_m: list[float] = []
                anchor_palm_errs_m: list[float] = []
                wrist_ori_errs_deg: list[float] = []
                sat_vals: list[float] = []
                coll_vals: list[float] = []
                env_colls: list[float] = []

                # Triple-track buffers (passthrough: L2 dispatched == L1 nominal; index t -> post-step t_next = t+1)
                l1_nominal = np.zeros((n_trans, 6, 7), dtype=np.float32)
                l2_dispatched = np.zeros((n_trans, 6, 7), dtype=np.float32)
                l2_measured = np.zeros((n_trans, 6, 7), dtype=np.float32)
                meas_palm_pos = np.zeros((n_trans, 2, 3), dtype=np.float32)
                nom_palm_pos = np.zeros((n_trans, 2, 3), dtype=np.float32)
                eval_world_pos_mm: list[float] = []
                eval_world_ori_deg: list[float] = []

                for t in range(n_trans):
                    idx = np.minimum(np.arange(t, t + W + 1), T - 1)
                    ref_win = ref_kp[idx]
                    t_next = min(t + 1, T - 1)
                    l1_nominal[t] = ref_kp[t_next]
                    l2_dispatched[t] = ref_kp[t_next]  # Option A: pure passthrough

                    _, sat, fail_now = _step_and_check(evaluator, policy, ref_win, step_idx=t)
                    sat_vals.append(sat)
                    coll_vals.append(1.0 if evaluator.has_self_collision() else 0.0)
                    if fail_now:
                        failed = True
                        break

                    cur_kp = evaluator.read_sparse5_keypoints()
                    l2_measured[t] = cur_kp
                    ref_cur = ref_kp[t_next]

                    cur_pp, cur_pq = _cur_virtual_palms(cur_kp, hand_spec)
                    ref_pp, ref_pq = _ref_virtual_palms(ref_cur, hand_spec)
                    meas_palm_pos[t] = cur_pp.astype(np.float32)
                    nom_palm_pos[t] = ref_pp.astype(np.float32)

                    w_err_m = float(np.max(np.linalg.norm(cur_pp - ref_pp, axis=-1)))
                    world_palm_errs_m.append(float(np.mean(np.linalg.norm(cur_pp - ref_pp, axis=-1))))

                    ori_l = _quat_err_deg(cur_pq[0], ref_pq[0])
                    ori_r = _quat_err_deg(cur_pq[1], ref_pq[1])
                    wrist_ori_errs_deg.append(0.5 * (ori_l + ori_r))

                    # Anchor-relative palm error
                    pos_a, rot_a = _anchor_align_ref_kp(cur_kp, ref_cur)
                    ref_a = np.concatenate([pos_a, rot_a], axis=-1)
                    ref_pp_a, _ = _ref_virtual_palms(ref_a, hand_spec)
                    anchor_palm_errs_m.append(float(np.mean(np.linalg.norm(cur_pp - ref_pp_a, axis=-1))))

                    if t % 5 == 0:
                        aud = audit_hand_envelope_clearance(evaluator.model, evaluator.data, spec, hand_spec)
                        env_colls.append(1.0 if aud["collision"] else 0.0)

                    if t_next in eval_steps:
                        eval_world_pos_mm.append(w_err_m * 1000.0)
                        eval_world_ori_deg.append(max(ori_l, ori_r))

                    steps_done = t + 1

                completed = not failed and steps_done == n_trans
                # On-Time Arrival: MUST complete without fall/timeout AND hit EVERY scheduled timestamp within tol
                arrived_15mm = bool(
                    completed
                    and len(eval_world_pos_mm) == len(eval_steps)
                    and all(p <= 15.0 and o <= 8.0 for p, o in zip(eval_world_pos_mm, eval_world_ori_deg))
                )
                arrived_25mm = bool(
                    completed
                    and len(eval_world_pos_mm) == len(eval_steps)
                    and all(p <= 25.0 and o <= 10.0 for p, o in zip(eval_world_pos_mm, eval_world_ori_deg))
                )

                if trace_dir is not None:
                    tdir = Path(trace_dir) / cond_name
                    tdir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        tdir / f"{task['name']}.npz",
                        timestamps_s=(np.arange(steps_done, dtype=np.float32) + 1.0) / float(fps),
                        nominal_ref_kp=l1_nominal[:steps_done],
                        dispatched_cmd_kp=l2_dispatched[:steps_done],
                        measured_exec_kp=l2_measured[:steps_done],
                        nominal_palm_pos=nom_palm_pos[:steps_done],
                        measured_palm_pos=meas_palm_pos[:steps_done],
                        eval_steps=np.asarray(eval_steps, dtype=np.int32),
                        completed=np.array(completed),
                    )

                per_clip.append(
                    {
                        "name": task["name"],
                        **evaluator.stats.report(),
                        "completed": completed,
                        "arrived_15mm": arrived_15mm,
                        "arrived_25mm": arrived_25mm,
                        "eval_max_world_palm_err_mm": round(float(max(eval_world_pos_mm)), 2) if eval_world_pos_mm else None,
                        "eval_max_world_ori_deg": round(float(max(eval_world_ori_deg)), 2) if eval_world_ori_deg else None,
                        "world_palm_pos_err_mm": round(float(np.mean(world_palm_errs_m)) * 1000.0, 2) if world_palm_errs_m else None,
                        "anchor_palm_pos_err_mm": round(float(np.mean(anchor_palm_errs_m)) * 1000.0, 2) if anchor_palm_errs_m else None,
                        "anchor_palm_p95_mm": round(float(np.percentile(anchor_palm_errs_m, 95)) * 1000.0, 2) if anchor_palm_errs_m else None,
                        "wrist_ori_err_deg": round(float(np.mean(wrist_ori_errs_deg)), 2) if wrist_ori_errs_deg else None,
                        "torque_sat_pct": round(float(np.mean(sat_vals)) * 100.0, 3) if sat_vals else 0.0,
                        "self_coll_pct": round(float(np.mean(coll_vals)) * 100.0, 3) if coll_vals else 0.0,
                        "hand_envelope_coll_pct": round(float(np.mean(env_colls)) * 100.0, 3) if env_colls else 0.0,
                    }
                )

        n_clips = max(1, len(per_clip))
        cond_results[cond_name] = {
            "num_clips": len(per_clip),
            "object_payload_kg": float(payload_kg),
            "completion_pct": round(100.0 * sum(1 for c in per_clip if c["completed"]) / n_clips, 2),
            "on_time_arrival_15mm_pct": round(100.0 * sum(1 for c in per_clip if c["arrived_15mm"]) / n_clips, 2),
            "on_time_arrival_25mm_pct": round(100.0 * sum(1 for c in per_clip if c["arrived_25mm"]) / n_clips, 2),
            "mean_world_palm_err_mm": round(float(np.mean([c["world_palm_pos_err_mm"] for c in per_clip if c["world_palm_pos_err_mm"] is not None])), 2),
            "mean_anchor_palm_err_mm": round(float(np.mean([c["anchor_palm_pos_err_mm"] for c in per_clip if c["anchor_palm_pos_err_mm"] is not None])), 2),
            "mean_wrist_ori_err_deg": round(float(np.mean([c["wrist_ori_err_deg"] for c in per_clip if c["wrist_ori_err_deg"] is not None])), 2),
            "mean_torque_sat_pct": round(float(np.mean([c["torque_sat_pct"] for c in per_clip])), 3),
            "mean_self_coll_pct": round(float(np.mean([c["self_coll_pct"] for c in per_clip])), 3),
            "mean_hand_envelope_coll_pct": round(float(np.mean([c["hand_envelope_coll_pct"] for c in per_clip])), 3),
            "per_clip": per_clip,
        }

    bare_arr = float(cond_results["bare_wrist"]["on_time_arrival_25mm_pct"])
    hand_arr = float(cond_results["hand_empty"]["on_time_arrival_25mm_pct"])
    obj_arr = float(cond_results["hand_plus_obj"]["on_time_arrival_25mm_pct"])
    return {
        "conditions": cond_results,
        "paired_delta_hand_vs_bare_arrival_25mm_pp": round(hand_arr - bare_arr, 2),
        "paired_delta_obj_vs_bare_arrival_25mm_pp": round(obj_arr - bare_arr, 2),
    }


def evaluate_dex_gates(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate M1 Dex-Ready acceptance gates across BOTH ``hand_empty`` and ``hand_plus_obj``."""
    reach = report.get("scenario_a_reach_hold", {})
    he = reach.get("hand_empty", {})
    ho = reach.get("hand_plus_obj", {})
    wrench_all = report.get("scenario_c_wrench", {})
    wrench_he = wrench_all.get("hand_empty", {})
    wrench_ho = wrench_all.get("hand_plus_obj", {})
    paired = report.get("scenario_b_paired_arrival", {})
    conds = paired.get("conditions", {})
    bare_pair = conds.get("bare_wrist", {})
    he_pair = conds.get("hand_empty", {})
    ho_pair = conds.get("hand_plus_obj", {})

    def _finite(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def _ok_le(val: Any, thresh: float) -> bool:
        f = _finite(val)
        return f is not None and f <= thresh

    def _ok_ge(val: Any, thresh: float) -> bool:
        f = _finite(val)
        return f is not None and f >= thresh

    def _droop_metric(d: dict[str, Any]) -> float | None:
        # Prefer max(|left|, |right|) so opposite-hand +/- errors cannot cancel
        f = _finite(d.get("palm_z_droop_max_abs_mm"))
        if f is not None:
            return f
        fb = _finite(d.get("palm_z_droop_mm"))
        return abs(fb) if fb is not None else None

    bare_n = int(bare_pair.get("num_clips") or 0)
    he_n = int(he_pair.get("num_clips") or 0)
    ho_n = int(ho_pair.get("num_clips") or 0)
    bare_arr = _finite(bare_pair.get("on_time_arrival_25mm_pct"))
    he_arr = _finite(he_pair.get("on_time_arrival_25mm_pct"))
    ho_arr = _finite(ho_pair.get("on_time_arrival_25mm_pct"))
    delta_he = _finite(paired.get("paired_delta_hand_vs_bare_arrival_25mm_pp"))
    delta_ho = _finite(paired.get("paired_delta_obj_vs_bare_arrival_25mm_pp"))

    gates: dict[str, bool] = {
        # Scenario A: both hand_empty and hand_plus_obj
        "hand_empty_completed": bool(he.get("completed", False)),
        "hand_obj_completed": bool(ho.get("completed", False)),
        "hand_empty_z_droop_le_5mm": _ok_le(_droop_metric(he), 5.0),
        "hand_obj_z_droop_le_8mm": _ok_le(_droop_metric(ho), 8.0),
        "hand_empty_ori_le_1_5deg": _ok_le(he.get("wrist_ori_err_deg"), 1.5),
        "hand_empty_jitter_le_3mm": _ok_le(he.get("palm_jitter_p2p_mm"), 3.0),
        # Scenario B: non-empty valid runs + completion + non-zero finite arrival + bounded delta
        "paired_runs_valid_and_completed": bool(
            bare_n > 0
            and he_n == bare_n
            and ho_n == bare_n
            and _ok_ge(bare_pair.get("completion_pct"), 100.0)
            and _ok_ge(he_pair.get("completion_pct"), 100.0)
            and _ok_ge(ho_pair.get("completion_pct"), 100.0)
        ),
        "paired_arrival_hand_vs_bare_ok": bool(
            bare_arr is not None
            and he_arr is not None
            and bare_arr > 0.0
            and he_arr > 0.0
            and delta_he is not None
            and delta_he >= -5.0
        ),
        "paired_arrival_obj_vs_bare_ok": bool(
            bare_arr is not None
            and ho_arr is not None
            and bare_arr > 0.0
            and ho_arr > 0.0
            and delta_ho is not None
            and delta_ho >= -10.0
        ),
        # Scenario C: BOTH hand_empty and hand_plus_obj must pass wrench trials without dodging
        "wrench_hand_empty_100pct": _ok_ge(wrench_he.get("completion_pct"), 100.0),
        "wrench_hand_empty_recovery_le_10mm": _ok_le(wrench_he.get("mean_recovery_palm_err_mm"), 10.0),
        "wrench_hand_empty_slip_le_5mm": _ok_le(wrench_he.get("max_stance_foot_slip_mm"), 5.0),
        "wrench_hand_obj_100pct": _ok_ge(wrench_ho.get("completion_pct"), 100.0),
        "wrench_hand_obj_recovery_le_12mm": _ok_le(wrench_ho.get("mean_recovery_palm_err_mm"), 12.0),
        "wrench_hand_obj_slip_le_5mm": _ok_le(wrench_ho.get("max_stance_foot_slip_mm"), 5.0),
        # Offline hand-envelope clearance across Scenarios A, B, and C for BOTH mounted conditions
        "hand_envelope_self_coll_0pct": bool(
            _ok_le(he.get("hand_envelope_coll_pct"), 0.0)
            and _ok_le(ho.get("hand_envelope_coll_pct"), 0.0)
            and _ok_le(he_pair.get("mean_hand_envelope_coll_pct"), 0.0)
            and _ok_le(ho_pair.get("mean_hand_envelope_coll_pct"), 0.0)
            and _ok_le(wrench_he.get("mean_hand_envelope_coll_pct"), 0.0)
            and _ok_le(wrench_ho.get("mean_hand_envelope_coll_pct"), 0.0)
        ),
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_dex_baseline_suite(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None,
    spec: S0RobotSpec,
    hand_spec: HandSpec,
    *,
    object_payload_kg: float | None = None,
    clip_paths: Sequence[Path] | None = None,
    trace_dir: Path | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full M1 Mounted-Hand Baseline Suite (Scenarios A, B, C) and evaluate Dex Gates."""
    obj_kg = hand_spec.default_object_payload_kg if object_payload_kg is None else float(object_payload_kg)

    with _bare_base_context(evaluator):
        # Static nominal pose envelope clearance audit (especially important for A3 closed-chain)
        with mounted_hand_context(evaluator.model, evaluator.data, spec, hand_spec, object_payload_kg=0.0) as mount_info:
            evaluator.reset()
            nominal_clearance = audit_hand_envelope_clearance(evaluator.model, evaluator.data, spec, hand_spec)
            inertia_summary = mount_info["sides"] if mount_info and "sides" in mount_info else {}

        # Scenario A: Paired reach hold
        reach_hold = {
            "bare_wrist": run_loaded_reach_hold(
                evaluator, policy, spec, None, object_payload_kg=0.0, score_hand_spec=hand_spec
            ),
            "hand_empty": run_loaded_reach_hold(
                evaluator, policy, spec, hand_spec, object_payload_kg=0.0, score_hand_spec=hand_spec
            ),
            "hand_plus_obj": run_loaded_reach_hold(
                evaluator, policy, spec, hand_spec, object_payload_kg=obj_kg, score_hand_spec=hand_spec
            ),
        }

        # Scenario B: Paired On-Time Arrival + triple-track logging
        paired_arrival = run_paired_arrival_suite(
            evaluator,
            policy,
            spec,
            hand_spec,
            clip_paths=clip_paths,
            object_payload_kg=obj_kg,
            trace_dir=trace_dir,
        )

        # Scenario C: 3D Wrist Wrench Rejection
        wrench = {
            "hand_empty": run_wrist_3d_wrench_suite(
                evaluator, policy, spec, hand_spec, object_payload_kg=0.0
            ),
            "hand_plus_obj": run_wrist_3d_wrench_suite(
                evaluator, policy, spec, hand_spec, object_payload_kg=obj_kg
            ),
        }

    report: dict[str, Any] = {
        **evaluator.metadata(),
        "closed_chain": bool(evaluator.closed_chain),
        "policy": str(Path(policy_path).expanduser().resolve()) if policy_path is not None else None,
        "hand": {
            "name": hand_spec.name,
            "display_name": hand_spec.display_name,
            "mass_kg": hand_spec.mass_kg,
            "com_offset_m": list(hand_spec.com_offset_m),
            "palm_offset_m": list(hand_spec.palm_offset_m),
            "attach_mode": hand_spec.attach_mode,
            "spec_sha256": hand_spec.spec_sha256,
            "applied_inertia": inertia_summary,
        },
        "object_payload_kg": obj_kg,
        "nominal_standing_clearance": nominal_clearance,
        "scenario_a_reach_hold": reach_hold,
        "scenario_b_paired_arrival": paired_arrival,
        "scenario_c_wrench": wrench,
    }
    report["dex_gates"] = evaluate_dex_gates(report)
    return report


def format_dex_baseline_markdown(reports: Sequence[dict[str, Any]]) -> str:
    """Render a concise Markdown summary table across one or more M1 baseline reports."""
    lines = [
        "# M1 Mounted-Hand Baseline Report",
        "",
        "| Robot + Hand | Chain | Condition | Palm Err (mm) | Z-Droop (mm) | Wrist Ori (°) | Jitter P2P (mm) | On-Time @25mm / @15mm | Anchor Palm (mm) | Wrench Comp / Rec / Slip | Env Coll | DexGates |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for r in reports:
        robot_hand = f"**{r['robot']}** + `{r['hand']['name']}`"
        chain = "Closed" if r["closed_chain"] else "Open"
        dg = r.get("dex_gates", {})
        failed_g = [k for k, v in dg.items() if k != "all_passed" and not v]
        gate_str = "PASS" if dg.get("all_passed") else f"FAIL ({len(failed_g)})"
        for cond in ("bare_wrist", "hand_empty", "hand_plus_obj"):
            ra = r["scenario_a_reach_hold"][cond]
            rb = r["scenario_b_paired_arrival"]["conditions"][cond]
            rc = r["scenario_c_wrench"].get(cond)
            wrench_str = (
                f"{rc['completion_pct']:.0f}% / {rc['mean_recovery_palm_err_mm']}mm / {rc['max_stance_foot_slip_mm']}mm"
                if rc is not None
                else "—"
            )
            lines.append(
                f"| {robot_hand if cond == 'bare_wrist' else ''} | {chain if cond == 'bare_wrist' else ''} | `{cond}` "
                f"| {ra['palm_pos_err_mm']} | {ra['palm_z_droop_mm']} | {ra['wrist_ori_err_deg']} | {ra['palm_jitter_p2p_mm']} "
                f"| {rb['on_time_arrival_25mm_pct']:.1f}% / {rb['on_time_arrival_15mm_pct']:.1f}% "
                f"| {rb['mean_anchor_palm_err_mm']} "
                f"| {wrench_str} | {rb['mean_hand_envelope_coll_pct']:.1f}% | {gate_str if cond == 'hand_empty' else ''} |"
            )
    return "\n".join(lines) + "\n"


def _load_policy_config(policy_path: Path) -> Sparse5PolicyConfig:
    """Load ``Sparse5PolicyConfig`` from either a ``.yaml``/``.yml`` or a ``.onnx`` path."""
    p = Path(policy_path).expanduser().resolve()
    if p.suffix.lower() in (".yaml", ".yml"):
        return Sparse5PolicyConfig.from_yaml(p)
    if p.suffix.lower() == ".onnx":
        candidates = [p.with_suffix(".yaml"), p.with_suffix(".yml"), p.parent / "policy.yaml"]
        yaml_path = next((c for c in candidates if c.is_file()), None)
        if yaml_path is None:
            raise FileNotFoundError(
                f"Cannot find companion policy YAML for ONNX checkpoint {p}; looked for {[c.name for c in candidates]}"
            )
        cfg = Sparse5PolicyConfig.from_yaml(yaml_path)
        return dataclasses.replace(cfg, model_path=p)
    raise ValueError(f"Unsupported policy extension {p.suffix!r}: {p}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run M1 Mounted-Hand Sim2Sim Baseline Suite.")
    parser.add_argument("--robot", type=str, required=True)
    parser.add_argument("--hand", type=str, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="Exported policy YAML or ONNX bundle")
    add_control_args(parser)
    parser.add_argument("--closed-chain", action="store_true")
    parser.add_argument("--object-payload-kg", type=float, default=None)
    parser.add_argument("--clips-dir", type=Path, default=None, help="Optional directory of unseen agent_synth .npz clips")
    parser.add_argument("--trace-dir", type=Path, default=None, help="Optional output dir for triple-track L1/L2 .npz traces")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    spec = get_robot_spec(args.robot)
    hand_spec = get_hand_spec(spec.name, args.hand)
    evaluator = Sim2SimEvaluator(spec, closed_chain=args.closed_chain, **control_options(args))
    pcfg = _load_policy_config(args.policy)
    policy = Sparse5RuntimePolicy(pcfg, target_joint_names=spec.joint_names, intra_op_num_threads=1)

    clips: list[Path] | None = None
    if args.clips_dir is not None:
        if not args.clips_dir.exists():
            raise FileNotFoundError(f"--clips-dir does not exist: {args.clips_dir}")
        clips = resolve_heldout_clips(args.clips_dir)
        if not clips:
            raise ValueError(f"No held-out .npz clips found under --clips-dir {args.clips_dir}")

    report = run_dex_baseline_suite(
        evaluator,
        policy,
        spec,
        hand_spec,
        object_payload_kg=args.object_payload_kg,
        clip_paths=clips,
        trace_dir=args.trace_dir,
        policy_path=args.policy,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_dex_baseline_markdown([report])
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
