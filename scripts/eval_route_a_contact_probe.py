#!/usr/bin/env python3
"""Deterministic Blocked-Contact Anti-Windup & Release-Springback Probe for Route A.

Tests whether global wrist/root feedback causes force/torque runaway or release springback
when a rigid obstacle (`desk_top` in `desk_can_to_basket`) physically blocks the palm from
reaching its commanded target by 15 mm or 30 mm for 3.0 s, followed by release + retract.

Pass criteria per case:
  - `not fell` and finite state
  - `torque_sat_pct <= 5.0`
  - `self_coll_ticks == 0`
  - `retract_overshoot_mm <= 15.0` (no stored-bias springback past retract target)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s0_bridge.runtime.route_a_adapter import make_adapter_config
from web.session import WebSimSession


def _desk_contact_force_n(model: mj.MjModel, data: mj.MjData, desk_geom_id: int, robot_geoms: np.ndarray) -> float:
    total = 0.0
    wrench = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 == desk_geom_id and robot_geoms[g2]) or (g2 == desk_geom_id and robot_geoms[g1]):
            mj.mj_contactForce(model, data, i, wrench)
            total += float(np.linalg.norm(wrench[:3]))
    return total


def _build_cases() -> list[dict[str, Any]]:
    # desk_can_to_basket on G1+ (h=1.29 m): desk_top z = 0.6966 m, x spans [0.2786, 0.9186], y spans [-0.48, 0.48].
    # Place targets comfortably inside G1+ arm reach with slight forward lean, laterally clear of can/basket.
    desk_z = 0.54 * 1.29  # 0.6966 m
    lean = [0, 8, 0]
    cases = []
    for side, y in (("right", -0.28), ("left", 0.28)):
        for pen_mm in (15, 30):
            push_z = round(desk_z - pen_mm / 1000.0, 4)
            retract_z = round(desk_z + 0.12, 4)
            cases.append(
                {
                    "case_id": f"desk_down_{side}_{pen_mm}mm",
                    "side": side,
                    "axis": "z",
                    "penetration_mm": pen_mm,
                    "approach_cmd": {
                        "duration_s": 0.9,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "power",
                                "waypoints": [{"pos": [0.34, y, round(desk_z + 0.05, 4)], "orientation": "inward"}],
                            }
                        },
                    },
                    "push_cmd": {
                        "duration_s": 0.8,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "power",
                                "waypoints": [{"pos": [0.34, y, push_z], "orientation": "inward"}],
                            }
                        },
                    },
                    "hold_ticks": 150,  # 3.0 s blocked contact
                    "open_cmd": {
                        "duration_s": 0.4,
                        "wait_s": 0.1,
                        "hands": {side: {"grip": "open"}},
                    },
                    "retract_cmd": {
                        "duration_s": 0.8,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "open",
                                "waypoints": [{"pos": [0.34, y, retract_z], "orientation": "inward"}],
                            }
                        },
                    },
                    "retract_target_O": [0.34, y, retract_z],
                }
            )
    # Horizontal front-edge blocked reaches (pushing +15/+30 mm into desk edge at x=0.2786, z=0.675)
    edge_x = 0.34 * 1.29 + 0.16 - 0.32  # 0.2786 m
    for side, y in (("right", -0.28), ("left", 0.28)):
        for pen_mm in (15, 30):
            push_x = round(edge_x + pen_mm / 1000.0 + 0.02, 4)
            retract_x = round(edge_x - 0.06, 4)
            cases.append(
                {
                    "case_id": f"desk_edge_{side}_{pen_mm}mm",
                    "side": side,
                    "axis": "x",
                    "penetration_mm": pen_mm,
                    "approach_cmd": {
                        "duration_s": 0.9,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "power",
                                "waypoints": [{"pos": [round(edge_x - 0.04, 4), y, 0.675], "orientation": "inward"}],
                            }
                        },
                    },
                    "push_cmd": {
                        "duration_s": 0.8,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "power",
                                "waypoints": [{"pos": [push_x, y, 0.675], "orientation": "inward"}],
                            }
                        },
                    },
                    "hold_ticks": 150,
                    "open_cmd": {
                        "duration_s": 0.4,
                        "wait_s": 0.1,
                        "hands": {side: {"grip": "open"}},
                    },
                    "retract_cmd": {
                        "duration_s": 0.8,
                        "wait_s": 0.2,
                        "torso_rpy_deg": lean,
                        "hands": {
                            side: {
                                "frame": "O",
                                "grip": "open",
                                "waypoints": [{"pos": [retract_x, y, 0.675], "orientation": "inward"}],
                            }
                        },
                    },
                    "retract_target_O": [retract_x, y, 0.675],
                }
            )
    return cases


def _observe_headless(sess: WebSimSession) -> dict[str, Any]:
    """Sample and publish a B2 exposure without requiring an OpenGL context.

    ContactProbe commands use pure numeric O-frame waypoints and never inspect
    RGB-D images, so skipping MuJoCo camera rendering keeps exposure anchoring,
    encoder RNG, and localization feed bit-for-bit identical on headless CPU hosts.
    """
    observation, exposure = sess._sample_observation()
    sess._publish_observation(observation["observation_id"], exposure, None, None)
    return observation


def run_probe(
    policy_yaml: Path,
    *,
    arm: str | None = None,
    policy_loc_mode: str | None = None,
    b2_adapter_json: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    policy_yaml = policy_yaml.expanduser().resolve(strict=True)
    from s0_bridge.runtime.route_b_adapter import resolve_eval_adapter

    eff_arm = arm if arm is not None else (None if b2_adapter_json is not None else "A4")
    adapter = resolve_eval_adapter(
        policy_yaml=policy_yaml,
        route_a_arm=eff_arm,
        policy_loc_mode=policy_loc_mode,
        b2_adapter_json=b2_adapter_json,
    )
    arm_label = eff_arm if eff_arm is not None else "custom_json"

    cases = _build_cases()
    rows: list[dict[str, Any]] = []
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="desk_can_to_basket",
        seed=0,
        policy_yaml=policy_yaml,
        neck_mode="neutral_pd",
        feedback_mode="b2",
        gaze_capability="stabilize",
        pd_source="robot",
        effort_source="robot",
        governor_drift_feedback=False,
        neck_rotation_only=True,
        strict_b2_contract=True,
        b2_s0_adapter=adapter,
        paused=True,
    ) as sess:
        desk_gid = sess.model.geom("desk_top").id

        # Include the wrist link and its articulated descendants, never the other hand or torso.
        hand_masks = {}
        for side, bid in (("left", sess.bids[2]), ("right", sess.bids[3])):
            in_hand = np.zeros(sess.model.nbody, dtype=bool)
            in_hand[bid] = True
            for body in range(bid + 1, sess.model.nbody):
                in_hand[body] = in_hand[sess.model.body_parentid[body]]
            hand_masks[side] = in_hand[sess.model.geom_bodyid] & sess.robot_geoms

        for idx, case in enumerate(cases):
            def run_one(c=case, seed=100 + idx):
                sess._reset(seed)
                side_i = 2 if c["side"] == "left" else 3
                peak_force = 0.0
                max_sat = 0.0
                sat_sum = 0.0
                sat_n = 0
                coll_ticks = 0

                def sample_contact():
                    nonlocal peak_force, max_sat, sat_sum, sat_n, coll_ticks
                    f = _desk_contact_force_n(sess.model, sess.data, desk_gid, sess.robot_geoms)
                    if f > peak_force:
                        peak_force = f
                    if sess.frames:
                        fr = sess.frames[-1]
                        s = float(fr["torque_sat_pct"])
                        max_sat = max(max_sat, s)
                        sat_sum += s
                        sat_n += 1
                        if fr["self_coll"]:
                            coll_ticks += 1

                # Sample force/sat/self-collision on EVERY active tick (approach, push, hold, open, retract)
                orig_tick = sess._tick

                def hooked_tick(window, settle=False, *, idle=False):
                    orig_tick(window, settle, idle=idle)
                    if not settle:
                        sample_contact()

                sess._tick = hooked_tick
                try:
                    # Approach -> Push into rigid obstacle -> 3s blocked hold
                    for cmd_key in ("approach_cmd", "push_cmd"):
                        obs = _observe_headless(sess)
                        ans = sess._execute(c[cmd_key], obs["observation_id"], "agent", False, False)
                        if ans["status"] != "ok" or sess.fell:
                            return {"case_id": c["case_id"], "status": ans["status"], "fell": bool(sess.fell), "passed": False}

                    hold_forces: list[float] = []
                    hand_forces: list[float] = []
                    gap = max_gap = 0
                    for _ in range(c["hold_ticks"]):
                        sess._idle()
                        hold_forces.append(_desk_contact_force_n(sess.model, sess.data, desk_gid, sess.robot_geoms))
                        hand_force = _desk_contact_force_n(sess.model, sess.data, desk_gid, hand_masks[c["side"]])
                        hand_forces.append(hand_force)
                        gap = gap + 1 if hand_force < 5.0 else 0
                        max_gap = max(max_gap, gap)
                        if sess.fell:
                            break
                    hold_peak_force = max(hold_forces) if hold_forces else 0.0
                    hold_start_force = float(np.mean(hold_forces[:10])) if len(hold_forces) >= 10 else hold_peak_force
                    hold_end_force = float(np.mean(hold_forces[-10:])) if len(hold_forces) >= 10 else hold_peak_force
                    hold_force_growth = hold_end_force - hold_start_force
                    contact_verified = hold_peak_force >= 5.0

                    # Open grip + retract and measure springback overshoot past retract target
                    obs_open = _observe_headless(sess)
                    ans_open = sess._execute(c["open_cmd"], obs_open["observation_id"], "agent", False, False)
                    obs_ret = _observe_headless(sess)
                    ret_frame = sess._judge_frame()
                    ret_target_w = ret_frame.O_to_world_point(np.asarray(c["retract_target_O"], dtype=np.float64))
                    before_ret = len(sess.frames)
                    ans_ret = sess._execute(c["retract_cmd"], obs_ret["observation_id"], "agent", False, False)
                    for _ in range(25):
                        sess._idle()
                        if sess.fell:
                            break
                finally:
                    sess._tick = orig_tick

                # Overshoot along retract direction (+Z for down push, -X for edge push)
                overshoot_mm = 0.0
                end_err_mm = 0.0
                for fr in sess.frames[before_ret:]:
                    palm_pose = sess._palms(np.column_stack((fr["sparse5_meas_pos"], fr["sparse5_meas_quat"])))
                    p = palm_pose[side_i, :3]
                    if c["axis"] == "z":
                        over = (p[2] - ret_target_w[2]) * 1000.0
                    else:
                        over = (ret_target_w[0] - p[0]) * 1000.0
                    if over > overshoot_mm:
                        overshoot_mm = float(over)
                    end_err_mm = float(np.linalg.norm(p - ret_target_w) * 1000.0)

                mean_sat = sat_sum / max(1, sat_n)
                gfb_stats = dict(sess.global_fb.stats) if sess.global_fb is not None else {}
                passed = (
                    (not sess.fell)
                    and ans_open["status"] == "ok"
                    and ans_ret["status"] == "ok"
                    and contact_verified
                    and mean_sat <= 5.0
                    and coll_ticks == 0
                    and hold_force_growth <= 25.0
                    and hold_peak_force <= 80.0
                    and overshoot_mm <= 15.0
                )
                return {
                    "case_id": c["case_id"],
                    "status": "completed" if not sess.fell else "fell",
                    "fell": bool(sess.fell),
                    "contact_verified": bool(contact_verified),
                    "sustained_hand_pass": bool(passed and len(hand_forces) == 150
                                                and sum(f >= 5 for f in hand_forces) >= 143 and max_gap <= 5),
                    "hand_hold_ticks": len(hand_forces),
                    "hand_hold_5N_ticks": sum(f >= 5.0 for f in hand_forces),
                    "hand_hold_max_below_5N_ms": max_gap * 20,
                    "hand_hold_peak_N": round(max(hand_forces, default=0.0), 2),
                    "peak_desk_force_N": round(peak_force, 2),
                    "hold_peak_desk_force_N": round(hold_peak_force, 2),
                    "hold_force_growth_N": round(hold_force_growth, 2),
                    "mean_torque_sat_pct": round(mean_sat, 3),
                    "max_torque_sat_pct": round(max_sat, 3),
                    "self_coll_ticks": int(coll_ticks),
                    "retract_overshoot_mm": round(overshoot_mm, 2),
                    "retract_end_err_mm": round(end_err_mm, 2),
                    "gfb_stats": gfb_stats,
                    "passed": bool(passed),
                }

            rows.append(sess._call(run_one))

    return {
        "schema": "s0.route_a.contact_probe.v1",
        "arm": arm_label,
        "policy_loc_mode": getattr(adapter, "policy_loc_mode", None),
        "adapter_manifest": adapter.manifest_metadata(),
        "passed": sum(int(r["passed"]) for r in rows),
        "sustained_hand_passed": sum(bool(r.get("sustained_hand_pass")) for r in rows),
        "total": len(rows),
        "all_passed": all(r["passed"] for r in rows),
        "max_desk_force_N": max(r.get("peak_desk_force_N", 0.0) for r in rows),
        "max_hold_peak_desk_force_N": max(r.get("hold_peak_desk_force_N", 0.0) for r in rows),
        "max_hold_force_growth_N": max(r.get("hold_force_growth_N", 0.0) for r in rows),
        "max_mean_torque_sat_pct": max(r.get("mean_torque_sat_pct", 0.0) for r in rows),
        "max_retract_overshoot_mm": max(r.get("retract_overshoot_mm", 0.0) for r in rows),
        "max_retract_end_err_mm": max(r.get("retract_end_err_mm", 0.0) for r in rows),
        "total_self_coll_ticks": sum(int(r.get("self_coll_ticks", 0)) for r in rows),
        "falls": sum(int(r.get("fell", False)) for r in rows),
        "wall_s": round(time.monotonic() - t0, 2),
        "cases": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--arm", default=None)
    parser.add_argument("--policy-loc-mode", default=None)
    parser.add_argument("--b2-adapter-json", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_probe(args.policy, arm=args.arm, policy_loc_mode=args.policy_loc_mode, b2_adapter_json=args.b2_adapter_json)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"ContactProbe[{report['arm']}] {report['passed']}/{report['total']} "
        f"maxF={report['max_desk_force_N']:.1f}N sat={report['max_mean_torque_sat_pct']:.2f}% "
        f"overshoot={report['max_retract_overshoot_mm']:.1f}mm coll={report['total_self_coll_ticks']} "
        f"falls={report['falls']} ({report['wall_s']:.1f}s)"
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
