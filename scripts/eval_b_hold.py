#!/usr/bin/env python3
"""Deterministic G1 hold, post-hold recovery and online compiler benchmarks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s0_data.agent_synth.online import (
    OnlineSparse5Compiler,
    OnlineStartState,
    quat_angle_rad,
    wrist_to_palm_pose,
)
from s0_dev.hold_metrics import HZ, TAIL, _GovernorProbe, _finite, _hold_metrics, _rms
from s0_bridge.sim2sim.control import add_control_args
from web.session import WebSimSession

PATHS = ("web_idle", "hw_timeout_hold")
CONDITIONS = ("none", "dex3_1", "dex3_1_load05kg")


@dataclass(frozen=True)
class Scenario:
    name: str
    ticks: int
    motion: dict | None
    resume: dict | None


def _hand(*points, grip="open", orientation="inward"):
    return {
        "frame": "O",
        "grip": grip,
        "waypoints": [{"pos": p, "orientation": orientation} for p in points],
    }


def scenarios(mode="fast"):
    wide = {
        "duration_s": 1.5,
        "wait_s": 0.2,
        "torso_rpy_deg": [0, 25, 0],
        "hands": {
            "left": _hand(
                [0.33, 0.19, 0.856],
                orientation={"normal": [-0.94, 0, -0.34], "fingers": [0.34, 0, -0.94]},
            ),
            "right": _hand([0.306, -0.26, 0.865], [0.469, -0.247, 0.851]),
        },
    }
    resume = {"duration_s": 0.8, "wait_s": 0.2}
    upright = {**resume, "torso_rpy_deg": [0, 5, 0]}
    cases = [
        Scenario("init_26s", 1300, None, None),
        Scenario(
            "t2_single_reach_15s",
            750,
            {"duration_s": 1.2, "wait_s": 0.2, "hands": {"right": _hand([0.40, -0.22, 0.86])}},
            {**resume, "hands": {"right": _hand([0.40, -0.22, 1.01])}},
        ),
        Scenario(
            "t3_lean25_biman_15s",
            750,
            {**wide, "pelvis_z": 0.76},
            {**upright, "hands": {"right": _hand([0.469, -0.247, 0.971])}},
        ),
        Scenario(
            "t4_full_t10_crouch_15s",
            750,
            {**wide, "pelvis_z": 0.70},
            {**upright, "pelvis_z": 0.76, "base_move": {"target_xy": [-0.15, 0.0], "turn_deg": 0.0}},
        ),
    ]
    if mode == "full":
        cases.append(
            Scenario(
                "long_60s_hold",
                3000,
                {
                    "duration_s": 1.2,
                    "wait_s": 0.2,
                    "hands": {"right": _hand([0.35, -0.20, 0.92], grip="closed")},
                },
                {**resume, "hands": {"right": _hand([0.35, -0.20, 1.07], grip="closed")}},
            )
        )
    return cases


def benchmark_online_latency(robot="unitree_g1", n=1000, enable_com_balance=False, *, feedback_mode="b0"):
    """Time compilation alone. Alternate deterministic variations of all seven command families."""
    if n < 1:
        raise ValueError("n must be positive")
    offset = [0.115, -0.047, 0] if robot == "unitree_g1_plus" else [0.11, -0.01, 0]
    start = OnlineStartState.from_nominal(robot, hand_spec={"palm_offset_m": offset})
    compiler = OnlineSparse5Compiler(enable_com_balance=enable_com_balance, g1_plus_motion=feedback_mode == "b2")
    commands = []
    wide = scenarios()[2].motion
    for i in range(20 + n):
        u = (i % 23) / 22
        command = (
            {"base_move": {"target_xy": [0.2 + 0.3 * u, 0.0], "turn_deg": 0}},
            {"base_move": {"target_xy": [0, 0], "turn_deg": 60 * u - 30}},
            {"pelvis_z": 0.58 + 0.15 * u},
            {"torso_rpy_deg": [0, 10 + 19 * u, 0]},
            {**wide, "pelvis_z": 0.64 + 0.12 * u},
            {"hands": {"right": _hand([0.3 + 0.12 * u, -0.22, 0.86])}},
            {"hands": {"left": {"home": True}, "right": {"home": True}}},
        )[i % 7]
        commands.append({"duration_s": 1.5, **command})
    times = []
    for command in commands:
        t0 = perf_counter_ns()
        trajectory = compiler.compile(start, command)
        if feedback_mode == "b2":
            trajectory.control_intervals()
        times.append((perf_counter_ns() - t0) * 1e-6)
    times = times[20:]
    p50, p95, p99 = map(float, np.percentile(times, [50, 95, 99]))
    return {
        "n": n,
        "mean_ms": float(np.mean(times)),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "passed_p95_lt_10ms": p95 < 10,
        "passed_p99_lt_20ms": p99 < 20,
    }


def _perturb(session, seed):
    """Seed zero is the nominal reset. Perturb other resets once, before any DSL commands."""
    if not seed:
        return
    rng = np.random.default_rng(seed)
    d, body = session.data, session.body
    d.qpos[:2] += rng.uniform(-0.01, 0.01, 2)
    yaw = Rotation.from_euler("z", rng.uniform(-2, 2), degrees=True)
    root = Rotation.from_quat(d.qpos[3:7], scalar_first=True)
    d.qpos[3:7] = (yaw * root).as_quat(scalar_first=True)
    limits = session.model.jnt_range[session.world.body_joint_ids]
    d.qpos[body.q] = np.clip(d.qpos[body.q] + np.radians(rng.uniform(-2, 2, len(body.q))), *limits.T)
    mj.mj_forward(session.model, d)
    session._update_measurements()
    session.sparse5_ref = session._control_pose.astype(np.float32)
    if session.feedback_mode == "b2":
        session._anchor_judge(session._start().obs_frame, session._judge_frame())
    session.governor.reset(session.sparse5_ref, now_s=d.time)


def _gates(row):
    init = row["scenario"] == "init_26s"
    crouch = row["scenario"] == "t4_full_t10_crouch_15s"
    long = row["scenario"] == "long_60s_hold"
    p2p = 2 if init else 5 if crouch else 3
    limits = {
        "tail5s_palm_p2p_mm": p2p,
        "tail5s_pelvis_p2p_mm": p2p,
        "tail5s_torso_p2p_deg": 1.5 if crouch else 1.0,
        "tail5s_qv_rms": 0.15 if crouch else 0.10,
        "drift_pelvis_mm": 10 if long else 2 if init else 5,
        "drift_palm_mm": 10 if long else 2 if init else 8,
        "drift_foot_mm": 10 if long else 2 if init else 3,
        "final_palm_pos_err_mm": 25,
        "final_palm_ori_err_deg": 5,
        "governor_clip_mm": 0,
    }
    gates = {key: row[key] is not None and row[key] <= limit for key, limit in limits.items()}
    gates.update(
        completed=row["completed"],
        accepted=not row["rejected"],
        upright=not row["fell"],
        finite=not row["non_finite"],
        stable=row["growing_oscillation"] is False,
        resume_1s_ok=row["resume_1s_ok"],
    )
    gates["all_passed"] = all(gates.values())
    return gates


def _resume(session, command, row):
    # Compiled paths include t=0 and may auto-stretch. Always measure at tick
    # 50 against the *endpoint*, even if the motion has yet to arrive.
    try:
        _, traj, _ = session._compile(command)
    except (TypeError, KeyError, ValueError) as exc:
        row.update(rejected=True, error=str(exc))
        return
    receipt = session._execute(command, None, "manual", False, False, max_steps=HZ)
    row["resume_ticks"] = receipt.get("steps_executed", 0)
    if receipt["status"] == "rejected":
        row.update(rejected=True, error=receipt["message"])
        return
    if session.fell or not _finite(session) or row["resume_ticks"] != HZ:
        return
    actual = session._palms(session.sparse5_meas)
    target = np.array([traj.palm_target_pos_W[side][-1] for side in ("left", "right")])
    pelvis_target = traj.sparse5_pos_W[-1, 0]
    if session.feedback_mode == "b2":
        # The same physical endpoint at tick 50, in the command's frozen frame.
        target = session._judge_transform.O_to_world_point(target)
        pelvis_target = session._judge_transform.O_to_world_point(pelvis_target)
    palm = float(np.linalg.norm(actual[2:4, :3] - target, axis=1).max() * 1000)
    pelvis = float(np.linalg.norm(actual[0, :3] - pelvis_target) * 1000)
    row.update(
        resume_1s_palm_err_mm=palm, resume_1s_pelvis_err_mm=pelvis, resume_1s_ok=palm <= 25 and pelvis <= 25
    )


def _run_case(session, scenario, path, condition, seed):
    """Run on the session owner. No wall-clock sleeps or background idling."""
    session._reset(seed)
    _perturb(session, seed)
    probe = _GovernorProbe(session.governor)
    session.governor = probe
    row = {
        "scenario": scenario.name,
        "hold_path": path,
        "condition": condition,
        "seed": seed,
        "hw_037m_clip_mm": None,
        "com_hip_shift_mm": None,
        "hold_ticks": 0,
        "completed": False,
        "rejected": False,
        "error": None,
        "resume_ticks": 0,
        "resume_1s_ok": scenario.resume is None,
        "resume_1s_palm_err_mm": None,
        "resume_1s_pelvis_err_mm": None,
        "final_palm_pos_err_mm": None,
        "final_palm_ori_err_deg": None,
        "z_droop_mm": None,
        "tail5s_palm_p2p_mm": None,
        "tail5s_pelvis_p2p_mm": None,
        "tail5s_torso_p2p_deg": None,
        "tail5s_qv_rms": None,
        "tail5s_peak_freq_hz": None,
        "growing_oscillation": None,
        "drift_pelvis_mm": None,
        "drift_palm_mm": None,
        "drift_foot_mm": None,
    }
    initial_xy = session.sparse5_meas[0, :2].copy()
    try:
        if scenario.motion:
            probe.phase = "approach"
            receipt = session._execute(scenario.motion, None, "manual", False, False)
            if receipt["status"] != "ok":
                row.update(rejected=receipt["status"] == "rejected", error=receipt.get("message"))
        if not row["rejected"] and not session.fell and _finite(session):
            # Every approach in this suite has a stationary base. Separate
            # the raw hold endpoint from transients during approach/resume.
            shift = np.linalg.norm(session.judge_reference(session.sparse5_ref)[0, :2] - initial_xy)
            row["com_hip_shift_mm"] = round(float(shift) * 1000, 4)
            wrists = session.sparse5_ref[2:4, :3] - session.sparse5_ref[1, :3]
            row["hw_037m_clip_mm"] = max(0.0, float(np.linalg.norm(wrists, axis=1).max()) - 0.37) * 1000
            probe.phase = "hold"
            _hold(session, probe, scenario, row)
        if row["completed"] and scenario.resume:
            probe.phase = "resume"
            _resume(session, scenario.resume, row)
    finally:
        probe.restore()
        session.governor = probe.governor
    row.update(
        fell=session.fell,
        non_finite=not _finite(session),
        timeout_tick=probe.timeout_tick,
        governor_clip_mm=probe.reach_clip_mm,
        governor_reach_clip_mm=probe.reach_clip_mm,
        governor_slew_mm=probe.slew_mm,
        governor_clip_by_phase=dict(probe.reach_clip_by_phase),
        governor_slew_by_phase=dict(probe.slew_by_phase),
        hw_037m_peak_clip_mm=probe.hw_peak_clip_mm,
    )
    row["gates"] = _gates(row)
    row["passed"] = row["gates"]["all_passed"]
    return row


def _hold(session, probe, scenario, row):
    # sparse5_ref is upstream of governor.step. Never substitute its clipped output.
    raw = session._palms(session.judge_reference(session.sparse5_ref))
    poses = np.empty((scenario.ticks + 1, 6, 7))
    poses[0] = session.sparse5_meas
    qv = np.empty((scenario.ticks, len(session.body.v)))
    probe.timeout_hold = row["hold_path"] == "hw_timeout_hold"
    force = session.data.xfrc_applied[session.model.body("right_wrist_yaw_link").id]
    if row["condition"] == "dex3_1_load05kg":
        force[2] = -0.5 * 9.81
    try:
        for i in range(scenario.ticks):
            if probe.timeout_hold:
                session._tick(session._hold())
            else:
                session._idle()
            row["hold_ticks"] += 1
            if session.fell or not _finite(session):
                return
            poses[i + 1] = session.sparse5_meas
            qv[i] = session.data.qvel[session.body.v]
        if probe.timeout_hold and probe.timeout_tick is None:
            raise RuntimeError("Governor never entered timeout hold")
    finally:
        force[2] = 0
        probe.timeout_hold = False
    for i, offset in enumerate(session._offsets, 2):
        poses[:, i, :3], poses[:, i, 3:] = wrist_to_palm_pose(poses[:, i, :3], poses[:, i, 3:], *offset)
    row.update(_hold_metrics(poses, qv, raw, init=scenario.motion is None), completed=True)


def _worst(rows):
    """Componentwise maxima and conjunction of gates. A failed seed cannot be averaged away."""
    metrics = [key for key in rows[0] if key.endswith(("_mm", "_deg", "_rms", "_hz"))]
    return {
        "scenario": rows[0]["scenario"],
        "condition": rows[0]["condition"],
        "hold_path": rows[0]["hold_path"],
        "failed_seeds": [r["seed"] for r in rows if not r["passed"]],
        **{k: max((r[k] for r in rows if r[k] is not None), default=None) for k in metrics},
        "gates": {key: all(r["gates"][key] for r in rows) for key in rows[0]["gates"]},
        "passed": all(r["passed"] for r in rows),
    }


def run_b_hold(policy_yaml, *, robot="unitree_g1", mode="fast", online_com_guard=False, skip_latency=False,
               pd_source="policy", effort_source="policy", neck_mode="neutral_pd", allow_cross_robot=False,
               feedback_mode="b0", reference_mode="baseline", route_a_arm=None, policy_loc_mode=None,
               b2_adapter_json=None, strict_b2=False):
    policy_yaml = Path(policy_yaml).expanduser().resolve(strict=True)
    cases = scenarios(mode)
    seeds = range(3 if mode == "full" else 1)
    conditions = CONDITIONS if mode == "full" else ("dex3_1",)
    adapter_cfg = None
    if policy_loc_mode is not None:
        from s0_bridge.agent_api.global_feedback import route_a_arm_config
        from s0_bridge.runtime.route_b_adapter import make_route_b_adapter

        gf = None
        if route_a_arm:
            gf_cfg = route_a_arm_config(route_a_arm)
            gf = None if gf_cfg is None else gf_cfg.to_dict()
        adapter_cfg = make_route_b_adapter(
            policy_loc_mode=policy_loc_mode,
            policy_yaml=policy_yaml,
            reference_mode=reference_mode,
            global_feedback=gf,
        )
    elif b2_adapter_json or route_a_arm or strict_b2 or reference_mode != "baseline":
        from s0_bridge.runtime.route_b_adapter import RouteBAdapterConfig
        from s0_bridge.runtime.route_a_adapter import make_adapter_config

        if b2_adapter_json:
            adapter_cfg = RouteBAdapterConfig.from_json(b2_adapter_json)
            if adapter_cfg.policy_yaml is None:
                from dataclasses import replace as _replace
                adapter_cfg = _replace(adapter_cfg, policy_yaml=str(policy_yaml))
        else:
            adapter_cfg = make_adapter_config(
                arm=route_a_arm,
                policy_yaml=policy_yaml,
                reference_mode=reference_mode,
            )
    report = {
        "suite": "B-Hold",
        "feedback_mode": feedback_mode,
        "reference_mode": adapter_cfg.reference_mode if adapter_cfg is not None else reference_mode,
        "route_a_arm": route_a_arm,
        "adapter_manifest": adapter_cfg.manifest_metadata() if adapter_cfg is not None else None,
        "git_sha": (
            (ROOT / ".git_sha").read_text().strip()
            if (ROOT / ".git_sha").is_file()
            else subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True
            ).stdout.strip()
            or "unknown"
        ),
        "policy_yaml": str(policy_yaml),
        "robot": robot,
        "mode": mode,
        "online_com_guard": online_com_guard,
        "cases": [],
        "worst_across_seeds": [],
        "scenarios": {s.name: vars(s) for s in cases},
    }
    for condition in conditions:
        hand = "none" if condition == "none" else "dex3_1"
        sess_kwargs = dict(
            robot=robot,
            policy_yaml=policy_yaml,
            hand_id=hand,
            paused=True,
            pd_source=pd_source,
            effort_source=effort_source,
            neck_mode=neck_mode,
            allow_cross_robot=allow_cross_robot,
            feedback_mode=feedback_mode,
        )
        if adapter_cfg is not None:
            if hand == "dex3_1":
                sess_kwargs.update(
                    strict_b2_contract=True,
                    governor_drift_feedback=False,
                    neck_rotation_only=True,
                    b2_s0_adapter=adapter_cfg,
                )
            else:
                # hand='none' cannot enable strict_b2_contract (requires articulated dex3_1),
                # so keep B2 odometry + optional global_fb without violating strict_b2 check.
                sess_kwargs.update(
                    strict_b2_contract=False,
                    governor_drift_feedback=False,
                    neck_rotation_only=True,
                )
        with WebSimSession(**sess_kwargs) as session:
            if adapter_cfg is not None and hand == "none" and getattr(adapter_cfg, "global_feedback", None) is not None:
                from s0_bridge.agent_api.global_feedback import build_global_feedback, build_localization_feed

                session.global_fb = build_global_feedback(
                    session.model,
                    session.bids,
                    session.body.q,
                    config=adapter_cfg.global_feedback,
                    palm_offsets=session._offsets,
                )
                session.loc_feed = build_localization_feed(adapter_cfg.global_feedback)
            if (
                adapter_cfg is not None
                and hand == "none"
                and hasattr(adapter_cfg, "policy_loc_mode")
                and session.policy is not None
                and getattr(session.policy, "expects_global_loc", False)
            ):
                from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator

                session.loc_estimator, session.policy_loc_feed = build_policy_loc_estimator(
                    session.model,
                    session.bids,
                    session.body.q,
                    policy_loc_mode=str(adapter_cfg.policy_loc_mode),
                    config=adapter_cfg.policy_loc_sensor_config,
                )
            if adapter_cfg is not None and hand == "none" and adapter_cfg.reference_mode != "baseline":
                from s0_bridge.runtime.b2_s0_adapter import build_g1_plus_preview

                session.reference_mode = adapter_cfg.reference_mode
                session.g1_plus_flow = adapter_cfg.resolved_g1_plus_flow
                session.compiler.g1_plus_flow = session.g1_plus_flow
                session.compiler.g1_plus_motion = False
                session.compiler.g1_plus_flow_diag_preserve = adapter_cfg.reference_mode == "flow_palm_v4"
                session.preview = build_g1_plus_preview(
                    session.model,
                    session.bids,
                    session.body.q,
                    reference_mode=adapter_cfg.reference_mode,
                    window=session.window,
                    palm_offsets=session._offsets,
                )
            report.update(session.body.metadata())
            if report.setdefault("policy_sha256", session.tracker_sha256) != session.tracker_sha256:
                raise RuntimeError("Tracker changed during benchmark")
            if report.setdefault("policy_yaml_sha256", session.yaml_sha256) != session.yaml_sha256:
                raise RuntimeError("Policy configuration changed during benchmark")
            session.compiler.enable_com_balance = online_com_guard
            for scenario, path in product(cases, PATHS):
                rows = []
                for seed in seeds:
                    row = session._call(partial(_run_case, session, scenario, path, condition, seed))
                    row.update(session.body.stats.report())
                    rows.append(row)
                    print(
                        condition, scenario.name, path, seed, "PASS" if row["passed"] else "FAIL", flush=True
                    )
                report["cases"].extend(rows)
                report["worst_across_seeds"].append(_worst(rows))
    latency = None if skip_latency else benchmark_online_latency(
        robot, enable_com_balance=online_com_guard, feedback_mode=feedback_mode
    )
    report["latency"] = latency
    report["latency_skipped"] = bool(skip_latency)
    report["passed_count"] = sum(r["passed"] for r in report["cases"])
    report["cases_all_passed"] = all(r["passed"] for r in report["cases"])
    latency_passed = latency is not None and bool(latency["passed_p95_lt_10ms"] and latency["passed_p99_lt_20ms"])
    report["all_passed"] = report["cases_all_passed"] and latency_passed
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--feedback-mode", choices=("b0", "b1", "b2"), default="b0")
    parser.add_argument(
        "--reference-mode",
        choices=("baseline", "flow", "flow_odom", "flow_palm", "flow_palm_v2", "flow_palm_v3", "flow_palm_v4"),
        default="baseline",
    )
    parser.add_argument("--route-a-arm", default=None)
    parser.add_argument("--policy-loc-mode", default=None)
    parser.add_argument("--b2-adapter-json", default=None)
    parser.add_argument("--strict-b2", action="store_true")
    add_control_args(parser)
    parser.add_argument("--robot", choices=("unitree_g1", "unitree_g1_plus"), default="unitree_g1")
    parser.add_argument("--online-com-guard", action="store_true")
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip online latency benchmark (diagnostic only; all_passed requires measured latency)",
    )
    args = parser.parse_args(argv)
    output = vars(args).pop("output")
    report = run_b_hold(**vars(args))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    status = "PASS" if report["all_passed"] else "FAIL"
    print(f"B-Hold {report['passed_count']}/{len(report['cases'])} {status}  {output}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
