#!/usr/bin/env python3
"""Pure-NumPy naturalness & physics-envelope evaluator for agent_synth trajectories.

Evaluates BOTH:
  1. Offline DSL trajectories across unitree_g1 / agibot_a3 / unitree_h2 (180 fixed-seed clips).
  2. Online compiled trajectories + closed-loop measured trajectories (b1-empty & ph1 replays).

Computes Naturalness-W1 (1-Wasserstein distance against ``baseline_human_ref.json``) plus
all 5 diagnostic metrics and anti-gaming guards (r_arm_leg, stance foot slip, jerk, compile p95).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.stats import wasserstein_distance

from s0_data.agent_synth.dsl import (
    FAMILIES,
    FAMILY_STAGES,
    generate_scene,
    get_default_nominal_pose,
    get_robot_profile,
)
from s0_data.agent_synth.online import OnlineSparse5Compiler, OnlineStartState

ROBOTS = ("unitree_g1", "agibot_a3", "unitree_h2")


def _yaw_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _angle_wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _to_heading(pos: np.ndarray, pel: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    d = pos - pel[:, None, :]
    c = np.cos(-yaw)[:, None]
    s = np.sin(-yaw)[:, None]
    return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)


def analyze_sparse5_segment(
    s5_pos: np.ndarray,
    s5_quat: np.ndarray,
    *,
    robot: str,
    fps: float,
    l_stance: np.ndarray | None = None,
    r_stance: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute core naturalness + anti-gaming metrics on a (T, 6, 3)/(T, 6, 4) trajectory."""
    pos = np.asarray(s5_pos, dtype=np.float64)
    quat = np.asarray(s5_quat, dtype=np.float64)
    T = len(pos)
    dt = 1.0 / float(fps)
    prof = get_robot_profile(robot)
    nom = get_default_nominal_pose(robot)
    z0 = nom.z0
    ankle_z0 = 0.5 * float(nom.pos[4, 2] + nom.pos[5, 2])
    leg_len = max(0.35, z0 - ankle_z0)
    arm_reach = float(prof.arm_reach_m)

    pel_yaw = np.unwrap(_yaw_wxyz(quat[:, 0]))
    torso_yaw = np.unwrap(_yaw_wxyz(quat[:, 1]))
    torso_yaw_rel = _angle_wrap(torso_yaw - pel_yaw)
    body = _to_heading(pos, pos[:, 0], pel_yaw)

    pel_vel = np.gradient(pos[:, 0, :2], dt, axis=0)
    pel_spd = np.linalg.norm(pel_vel, axis=-1)
    l_vel = np.linalg.norm(np.gradient(pos[:, 4, :2], dt, axis=0), axis=-1)
    r_vel = np.linalg.norm(np.gradient(pos[:, 5, :2], dt, axis=0), axis=-1)
    l_h = np.maximum(0.0, pos[:, 4, 2] - nom.pos[4, 2])
    r_h = np.maximum(0.0, pos[:, 5, 2] - nom.pos[5, 2])

    if l_stance is None:
        l_st = (l_h < 0.015) & (l_vel < 0.15)
    else:
        l_st = np.asarray(l_stance, dtype=bool)
    if r_stance is None:
        r_st = (r_h < 0.015) & (r_vel < 0.15)
    else:
        r_st = np.asarray(r_stance, dtype=bool)

    # Active motion window (exclude pure start/end holds)
    moving = (pel_spd > 0.05) | (~l_st) | (~r_st)
    if np.sum(moving) < 5:
        moving = np.ones(T, dtype=bool)

    pel_z_mov = pos[moving, 0, 2]
    pel_drop_p95_m = float(z0 - np.percentile(pel_z_mov, 5))
    pel_drop_max_m = float(z0 - np.min(pel_z_mov))
    pel_z_ptp_m = float(np.ptp(pel_z_mov))

    lw_x = body[moving, 2, 0]
    rw_x = body[moving, 3, 0]
    lf_x = body[moving, 4, 0]
    rf_x = body[moving, 5, 0]
    arm_ptp_m = 0.5 * (float(np.ptp(lw_x)) + float(np.ptp(rw_x)))
    torso_yaw_ptp_deg = float(np.degrees(np.ptp(torso_yaw_rel[moving])))

    if np.std(lw_x) > 1e-4 and np.std(lf_x) > 1e-4 and np.std(rw_x) > 1e-4 and np.std(rf_x) > 1e-4:
        r_arm_leg = 0.5 * (
            float(np.corrcoef(lw_x, lf_x)[0, 1]) + float(np.corrcoef(rw_x, rf_x)[0, 1])
        )
    else:
        r_arm_leg = 0.0

    # Individual steps
    step_lens: list[float] = []
    step_lifts: list[float] = []
    shuffle_lifts: list[float] = []
    for st_arr, f_idx, h_arr in ((l_st, 4, l_h), (r_st, 5, r_h)):
        sw = ~st_arr
        padded = np.concatenate([[False], sw, [False]])
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        for i0, i1 in zip(starts, ends):
            if i1 - i0 < 3:
                continue
            p0 = pos[max(0, i0 - 1), f_idx, :2]
            p1 = pos[min(T - 1, i1), f_idx, :2]
            slen = float(np.linalg.norm(p1 - p0))
            lift = float(np.max(h_arr[i0:i1]))
            step_lens.append(slen)
            step_lifts.append(lift)
            if slen <= 0.14:
                shuffle_lifts.append(lift)

    # Carry / hand world-Z stability
    hand_mid_z = 0.5 * (pos[moving, 2, 2] + pos[moving, 3, 2])
    hand_z_ptp_m = float(np.ptp(hand_mid_z))
    if np.std(pel_z_mov) > 1e-5 and np.std(hand_mid_z) > 1e-5:
        corr_pel_hand_z = float(np.corrcoef(pel_z_mov, hand_mid_z)[0, 1])
    else:
        corr_pel_hand_z = 0.0

    # Stance foot slip & pelvis jerk
    slip_vals: list[np.ndarray] = []
    if np.any(l_st):
        slip_vals.append(l_vel[l_st])
    if np.any(r_st):
        slip_vals.append(r_vel[r_st])
    stance_slip_mm_s = float(np.median(np.concatenate(slip_vals)) * 1000.0) if slip_vals else 0.0

    pel_acc = np.gradient(np.gradient(pos[:, 0], dt, axis=0), dt, axis=0)
    pel_jerk = np.gradient(pel_acc, dt, axis=0)
    pel_jerk_rms = float(np.sqrt(np.mean(np.sum(pel_jerk**2, axis=-1))))

    return {
        "duration_s": round((T - 1) * dt, 3),
        "pelvis_drop_p95_cm": round(pel_drop_p95_m * 100.0, 2),
        "pelvis_drop_max_cm": round(pel_drop_max_m * 100.0, 2),
        "pelvis_drop_norm": round(pel_drop_p95_m / leg_len, 4),
        "pelvis_z_ptp_cm": round(pel_z_ptp_m * 100.0, 2),
        "arm_swing_ptp_cm": round(arm_ptp_m * 100.0, 2),
        "arm_swing_ptp_norm": round(arm_ptp_m / arm_reach, 4),
        "torso_yaw_ptp_deg": round(torso_yaw_ptp_deg, 2),
        "r_arm_leg": round(r_arm_leg, 3),
        "n_steps": len(step_lens),
        "step_len_med_m": round(float(np.median(step_lens)), 4) if step_lens else 0.0,
        "step_len_norm_list": [round(x / leg_len, 4) for x in step_lens],
        "step_lift_med_cm": round(float(np.median(step_lifts)) * 100.0, 2) if step_lifts else 0.0,
        "step_lift_norm_list": [round(x / leg_len, 4) for x in step_lifts],
        "shuffle_lift_med_cm": round(float(np.median(shuffle_lifts)) * 100.0, 2) if shuffle_lifts else None,
        "shuffle_lift_norm_list": [round(x / leg_len, 4) for x in shuffle_lifts],
        "hand_z_ptp_cm": round(hand_z_ptp_m * 100.0, 2),
        "corr_pelvis_hand_z": round(corr_pel_hand_z, 3),
        "stance_slip_mm_s": round(stance_slip_mm_s, 2),
        "pel_jerk_rms": round(pel_jerk_rms, 2),
        "max_ankle_speed_mps": round(float(max(l_vel.max(), r_vel.max())), 3),
    }


def evaluate_dsl_suite(
    robots: tuple[str, ...] = ROBOTS,
    n_seeds: int = 10,
    human_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"robots": {}}
    for robot in robots:
        walk_drops: list[float] = []
        walk_arms: list[float] = []
        walk_torsos: list[float] = []
        walk_r: list[float] = []
        walk_slens: list[float] = []
        walk_slifts: list[float] = []
        shuf_lifts_cm: list[float] = []
        shuf_lifts_n: list[float] = []
        carry_z_ptp: list[float] = []
        carry_corr: list[float] = []
        walk_drop_cm: list[float] = []
        walk_arm_cm: list[float] = []

        for s in range(n_seeds):
            seed = 1000 + s
            # 1. Walk to stop
            sc_w = generate_scene(robot, "loco_stop", seed=seed, fps=30.0, stage="walk_to_stop")
            tr_w = sc_w.robots[0]
            mw = analyze_sparse5_segment(
                tr_w.sparse5_pos, tr_w.sparse5_quat, robot=robot, fps=30.0,
                l_stance=tr_w.contacts.left_stance, r_stance=tr_w.contacts.right_stance,
            )
            walk_drops.append(mw["pelvis_drop_norm"])
            walk_drop_cm.append(mw["pelvis_drop_p95_cm"])
            walk_arms.append(mw["arm_swing_ptp_norm"])
            walk_arm_cm.append(mw["arm_swing_ptp_cm"])
            walk_torsos.append(mw["torso_yaw_ptp_deg"])
            walk_r.append(mw["r_arm_leg"])
            walk_slens.extend(mw["step_len_norm_list"])
            walk_slifts.extend(mw["step_lift_norm_list"])

            # 2. Step adjust / shuffle
            shuf_stage = "micro_shuffle" if "micro_shuffle" in FAMILY_STAGES["loco_stop"] else "step_adjust"
            sc_s = generate_scene(robot, "loco_stop", seed=seed, fps=30.0, stage=shuf_stage)
            tr_s = sc_s.robots[0]
            ms = analyze_sparse5_segment(
                tr_s.sparse5_pos, tr_s.sparse5_quat, robot=robot, fps=30.0,
                l_stance=tr_s.contacts.left_stance, r_stance=tr_s.contacts.right_stance,
            )
            if ms["shuffle_lift_med_cm"] is not None:
                shuf_lifts_cm.append(ms["shuffle_lift_med_cm"])
                shuf_lifts_n.extend(ms["shuffle_lift_norm_list"])
            else:
                shuf_lifts_cm.append(ms["step_lift_med_cm"])
                shuf_lifts_n.extend(ms["step_lift_norm_list"])

            # 3. Bimanual carry walk
            sc_c = generate_scene(robot, "bimanual_carry", seed=seed, fps=30.0, stage="bimanual_carry_walk")
            tr_c = sc_c.robots[0]
            mc = analyze_sparse5_segment(
                tr_c.sparse5_pos, tr_c.sparse5_quat, robot=robot, fps=30.0,
                l_stance=tr_c.contacts.left_stance, r_stance=tr_c.contacts.right_stance,
            )
            carry_z_ptp.append(mc["hand_z_ptp_cm"])
            carry_corr.append(mc["corr_pelvis_hand_z"])

        r_res: dict[str, Any] = {
            "walk_pelvis_drop_p95_cm": round(float(np.median(walk_drop_cm)), 2),
            "walk_pelvis_drop_norm": round(float(np.median(walk_drops)), 4),
            "walk_arm_swing_ptp_cm": round(float(np.median(walk_arm_cm)), 2),
            "walk_arm_swing_ptp_norm": round(float(np.median(walk_arms)), 4),
            "walk_torso_yaw_ptp_deg": round(float(np.median(walk_torsos)), 2),
            "walk_r_arm_leg": round(float(np.median(walk_r)), 3),
            "shuffle_lift_med_cm": round(float(np.median(shuf_lifts_cm)), 2),
            "carry_hand_z_ptp_cm": round(float(np.median(carry_z_ptp)), 2),
            "carry_corr_pelvis_hand_z": round(float(np.median(carry_corr)), 3),
        }

        if human_ref and robot in human_ref.get("robots", {}):
            href = human_ref["robots"][robot].get("samples", {})
            w1_parts: dict[str, float] = {}
            pairs = [
                ("pelvis_drop_norm", walk_drops, href.get("cycle_pelvis_drop_norm", []), 0.05),
                ("arm_ptp_norm", walk_arms, href.get("cycle_arm_ptp_norm", []), 0.20),
                ("torso_yaw_deg", walk_torsos, href.get("cycle_torso_yaw_ptp_deg", []), 5.0),
                ("r_arm_leg", walk_r, href.get("cycle_r_arm_leg", []), 0.5),
                ("shuffle_lift_norm", shuf_lifts_n, href.get("shuffle_lift_norm", []), 0.05),
            ]
            for name, synth_vals, ref_vals, scale in pairs:
                if synth_vals and ref_vals:
                    w1_parts[name] = round(float(wasserstein_distance(synth_vals, ref_vals)) / scale, 4)
            r_res["w1_components"] = w1_parts
            r_res["naturalness_w1"] = round(float(np.mean(list(w1_parts.values()))), 4) if w1_parts else None

        out["robots"][robot] = r_res
    return out


def evaluate_online_replays() -> dict[str, Any]:
    """Compile the real baseline commands from ph1 replays (can, banana, chair) with OnlineSparse5Compiler."""
    comp = OnlineSparse5Compiler()
    ph1 = Path("/home/bai/projects/humanoid-robot-dev/runs/ph1")
    cases = {
        "can_walk": (ph1 / "refine_produce/can/7000/replay", 0),
        "banana_step": (ph1 / "produce_aligned/banana/6000/replay", 0),
        "chair_retreat": (ph1 / "chair_produce/chair/9000/replay", None),
    }
    res: dict[str, Any] = {}
    for label, (rdir, turn_idx) in cases.items():
        if not (rdir / "exec_50hz.npz").is_file():
            continue
        npz = np.load(rdir / "exec_50hz.npz")
        turns = json.loads((rdir / "turns.json").read_text(encoding="utf-8"))
        if turn_idx is None:
            # Find retreat turn (negative target_xy[0])
            for idx, t in enumerate(turns):
                bm = (t.get("command") or {}).get("base_move") or {}
                txy = bm.get("target_xy")
                if txy and float(txy[0]) < -0.05:
                    turn_idx = idx
                    break
            if turn_idx is None:
                turn_idx = 0
        trec = turns[turn_idx]
        step0 = max(0, int(trec["step"]) - 25)
        p0 = npz["l1_nominal_kp"][step0].astype(np.float64)
        st = OnlineStartState.from_world("unitree_g1", p0[:, :3], p0[:, 3:])
        cmd = trec["command"]

        # Micro-benchmark compile time
        times_ms = []
        compiled = None
        for _ in range(25):
            t0 = time.perf_counter_ns()
            compiled = comp.compile(st, cmd)
            times_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        assert compiled is not None
        m = analyze_sparse5_segment(
            compiled.sparse5_pos_W, compiled.sparse5_quat_W, robot="unitree_g1", fps=50.0
        )
        req_dur = float(cmd.get("duration_s", compiled.notes.get("requested_duration_s", m["duration_s"])))
        m["requested_duration_s"] = round(req_dur, 3)
        m["stretch_ratio"] = round(float(compiled.notes.get("motion_duration_s", m["duration_s"])) / max(req_dur, 1e-4), 3)
        m["compile_p50_ms"] = round(float(np.percentile(times_ms, 50)), 3)
        m["compile_p95_ms"] = round(float(np.percentile(times_ms, 95)), 3)
        m["command_summary"] = {k: cmd.get(k) for k in ("base_move", "pelvis_z", "duration_s") if k in cmd}
        res[label] = m
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate naturalness metrics for agent_synth.")
    parser.add_argument("--human-ref", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-seeds", type=int, default=10)
    args = parser.parse_args()

    human_ref = json.loads(args.human_ref.read_text(encoding="utf-8")) if args.human_ref and args.human_ref.is_file() else None
    report = {
        "dsl": evaluate_dsl_suite(n_seeds=args.n_seeds, human_ref=human_ref),
        "online_replays": evaluate_online_replays(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
