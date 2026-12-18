"""Project development commands or recorded references into the empty G1 sandbox.

Fixed cases use mode=fixed_ref and a case-relative ref_npz. Optional eval_slices
give zero-based start_tick, exclusive end_tick, and following idle_ticks. Optional
grip_events give the absolute tick, side and grip to set before that sample.
"""

import hashlib
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .job import sha256


def validate(case, *, allow_heldout=False):
    splits = ("dev", "heldout") if allow_heldout else ("dev",)
    if not isinstance(case, dict) or case.get("schema") != "s0.motion_probe.v1" or case.get("split") not in splits:
        raise ValueError("Expected an s0.motion_probe.v1 development case")
    if case.get("robot") not in ("unitree_g1", "unitree_g1_plus") or case.get("hand") not in ("dex3_1", "none"):
        raise ValueError("Expected G1 or G1+ with dex3_1 or none")
    if case.get("control_hz") != 50 or case.get("clock") not in ("paused", "unpaused"):
        raise ValueError("Specify control_hz=50 and clock=paused or unpaused")
    lock = case.get("stack_lock")
    if not isinstance(lock, dict) or not isinstance(lock.get("stack_id"), str) or not lock["stack_id"].strip():
        raise ValueError("Missing source stack_id")
    for key in ("policy_yaml_sha256", "policy_onnx_sha256"):
        if not isinstance(lock.get(key), str) or not re.fullmatch("[0-9a-f]{64}", lock[key]):
            raise ValueError(f"Invalid {key}")

    def count(value):
        if type(value) is not int or value < 0:
            raise ValueError("Expected nonnegative integer seed and ticks")
        return value

    count(case.get("seed"))
    gap = count(case.get("initial_idle_ticks", 0))
    if case["clock"] == "paused" and gap:
        raise ValueError("Paused cases cannot have initial idle ticks")
    if case.get("mode") == "fixed_ref":
        if not isinstance(case.get("ref_npz"), str) or not case["ref_npz"].strip():
            raise ValueError("Expected ref_npz for fixed_ref replay")
        return
    if case.get("mode", "dsl") != "dsl" or not isinstance(case.get("steps"), list) or not case["steps"]:
        raise ValueError("Expected nonempty DSL steps")
    for step in case["steps"]:
        if not isinstance(step, dict) or not isinstance(step.get("command"), dict):
            raise ValueError("Missing DSL command")
        if count(step.get("observe_at", gap)) > gap:
            raise ValueError("observe_at exceeds the wait before this command")
        gap = count(step.get("idle_ticks"))
        if case["clock"] == "paused" and gap:
            raise ValueError("Paused cases cannot have idle ticks")


def tail_metrics(xyz):
    """Peak-to-peak over the last 3 s, with the dominant frequency of the largest palm axis."""
    tail = np.asarray(xyz[-150:]) * 1000
    if len(tail) != 150 or not np.isfinite(tail).all():
        raise ValueError("Incomplete or nonfinite hold")
    palms = tail[:, 2:4].reshape(150, 6)
    spans = np.ptp(palms, axis=0)
    signal = palms[:, spans.argmax()]
    power = abs(np.fft.rfft(signal - signal.mean()))[1:]
    return {
        "palm_p2p_mm": float(spans.max()),
        "pelvis_p2p_mm": float(np.ptp(tail[:, 0], axis=0).max()),
        "palm_peak_hz": float((power.argmax() + 1) / 3) if power.any() else None,
    }


def _fixed_plan(case, path):
    """Execute [start_tick, end_tick), then idle_ticks recorded holds, all zero-based."""
    with np.load(path, allow_pickle=False) as data:
        if not {"sparse5_ref_pos", "sparse5_ref_quat"} <= set(data.files):
            raise ValueError("Missing sparse5 references")
        pos, quat = data["sparse5_ref_pos"], data["sparse5_ref_quat"]
        if pos.ndim != 3 or pos.shape[1:] != (6, 3) or quat.shape != (*pos.shape[:2], 4) or not len(pos):
            raise ValueError("Expected nonempty sparse5 references of shape (ticks, 6, 3/4)")
        refs = np.concatenate((pos, quat), axis=-1)
        if not np.isfinite(refs).all() or (np.linalg.norm(quat, axis=-1) < 1e-8).any():
            raise ValueError("Invalid sparse5 references")
        # Web recordings increment idle_ticks only outside command execution.
        idle = np.diff(data["idle_ticks"], prepend=0) > 0 if "idle_ticks" in data else np.zeros(len(pos), bool)
    if idle.shape != (len(refs),):
        raise ValueError("Mismatched idle_ticks")
    edges = np.diff(np.r_[False, ~idle, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    # At idle each tick repeats its own k=0. In an explicit slice without telemetry,
    # unlabelled prefixes/gaps are idle, so they must not preview the next command.
    limits = np.arange(len(refs))
    steps = case.get("eval_slices")
    if steps is None:
        steps = [
            {"start_tick": int(a), "end_tick": int(b), "idle_ticks": int(c - b)}
            for a, b, c in zip(starts, ends, [*starts[1:], len(refs)])
        ] or [{"start_tick": 0, "end_tick": 0, "idle_ticks": len(refs)}]
    if idle.any():
        for a, b in zip(starts, ends):
            limits[a:b] = b - 1
    if not isinstance(steps, list) or not steps:
        raise ValueError("Expected nonempty eval_slices")
    cursor = 0
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Expected a fixed-reference slice")
        a, b, gap = step.get("start_tick"), step.get("end_tick"), step.get("idle_ticks", 0)
        if (
            any(type(t) is not int for t in (a, b, gap))
            or not cursor <= a <= b
            or gap < 0
            or not a < b + gap <= len(refs)
            or (gap and case["clock"] == "paused")
        ):
            raise ValueError("Invalid fixed-reference slice bounds")
        cursor = b + gap
        if idle.any():
            # Intersect explicit slice bounds with recorded command/idle telemetry.
            limits[a:b] = np.minimum(limits[a:b], b - 1)
        else:
            limits[a:b] = b - 1
        limits[b:cursor] = np.arange(b, cursor)
    events = {}
    grip_events = case.get("grip_events", [])
    if not isinstance(grip_events, list) or not all(isinstance(e, dict) for e in grip_events):
        raise ValueError("Expected a list of grip events")
    for event in grip_events:
        tick = event.get("tick")
        if (
            type(tick) is not int
            or not 0 <= tick < cursor
            or event.get("side") not in ("left", "right")
            or event.get("grip") not in ("open", "closed", "power", "pinch", "lateral")
        ):
            raise ValueError("Invalid grip event")
        events.setdefault(tick, {})[event["side"]] = event["grip"]

    def advance(session, tick):
        session.grip.update(events.get(tick, {}))
        session._tick(refs[np.minimum(tick + np.arange(session.window + 1), limits[tick])])

    return steps, advance


def _support_margin(com, feet_xyz):
    """Signed distance to grounded-ankle bounding-box support approximation (airborne ankles excluded)."""
    if feet_xyz.shape[1] >= 3:
        grounded = feet_xyz[:, 2] <= 0.08
        feet = feet_xyz[grounded, :2] if grounded.any() else feet_xyz[[int(np.argmin(feet_xyz[:, 2]))], :2]
    else:
        feet = feet_xyz
    half = np.array([0.08, 0.04])
    distances = np.minimum(com - feet.min(axis=0), feet.max(axis=0) - com) + half
    return float(distances.min() if distances.min() >= 0 else -np.linalg.norm(np.minimum(distances, 0)))


def _wait(session, gap, next_step, advance=None):
    # Capture the observation frame before inference latency can move the robot.
    observe_at = next_step.get("observe_at", gap) if next_step else None
    frame = judge = None
    for tick in range(gap + 1):
        if tick == observe_at:
            frame = session._start().obs_frame
            if session.feedback_mode == "b2":
                judge = session._judge_frame()
        if tick == gap:
            break
        if advance:
            advance(session, len(session.frames))
        else:
            session._idle()
        if session.fell:
            break
    return frame, judge


def _arrival(session, frame):
    measured = session._palms(session.sparse5_meas)
    raw = session._palms(session.judge_reference(session.sparse5_ref))
    delta = measured[:, :3] - raw[:, :3]
    parts = {"pelvis_pos": 0, "left_palm": 2, "right_palm": 3}
    xyz = {
        name: (1000 * (frame.world_to_O_vec(delta[i]) if frame else delta[i])).tolist() for name, i in parts.items()
    }
    norms = {name: 1000 * float(np.linalg.norm(delta[i])) for name, i in parts.items()}
    return {"arrival_mm": norms, "arrival_xyz_mm": xyz}


def _hold_report(session, before, initial):
    from .hold_metrics import TAIL, _hold_metrics

    frames = session.frames[before:]
    poses = np.empty((len(frames) + 1, 6, 7))
    poses[0] = session._palms(initial)
    for i, f in enumerate(frames, 1):
        poses[i] = session._palms(np.column_stack((f["sparse5_meas_pos"], f["sparse5_meas_quat"])))
    qv = np.array([f["qvel"][session.body.v] for f in frames])
    raw = session._palms(session.judge_reference(session.sparse5_ref))
    metrics = _hold_metrics(poses, qv, raw, tail_ticks=min(TAIL, len(frames)))
    return {
        "tail_3s": tail_metrics(poses[:, :, :3]),
        "hold_metrics": {k.replace("tail5s_", "tail_"): v for k, v in metrics.items()},
    }


def _play(session, case, *, fixed=None, condition="dex3_1"):
    from .hold_metrics import _GovernorProbe

    steps, advance = fixed if fixed else (case["steps"], None)
    rows = []
    ankles = [session.model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    force = session.data.xfrc_applied[session.model.body("right_wrist_yaw_link").id]
    tick = session._tick
    margins = []

    def sample(window):
        tick(window)
        margins.append(_support_margin(session.data.subtree_com[1, :2], session.data.xpos[ankles]))

    governor = _GovernorProbe(session.governor)
    session.governor = governor
    session._tick = sample
    try:
        if condition == "dex3_1_load05kg":
            force[2] = -0.5 * 9.81
        frame = judge = None
        if fixed and session.feedback_mode == "b2":
            # Fixed trajectories already specify their own evaluation coordinates.
            from s0_data.agent_synth.online import ObsFrameO

            session._judge_transform = ObsFrameO(np.zeros(3), 0.0)
        if not fixed:
            frame, judge = _wait(session, case.get("initial_idle_ticks", 0), steps[0])
        for i, step in enumerate(steps, 1):
            if fixed:
                _wait(session, step["start_tick"] - len(session.frames), None, advance)
            if session.fell:
                return "fell", rows
            start = len(session.frames)
            governor.reach_clip_mm = governor.slew_mm = 0.0
            margins.clear()
            if fixed:
                _wait(session, step["end_tick"] - start, None, advance)
                receipt = {"status": "fell" if session.fell else "ok"}
            else:
                source = "manual" if condition == "none" else "agent"
                receipt = session._execute(step["command"], None, source, False, False, frame=frame, judge_frame=judge)
            before = len(session.frames)
            row = {"step": i, "status": receipt["status"], "execute_ticks": before - start, "idle_ticks": 0}
            rows.append(row)
            if "planned_steps" in receipt:
                row["planned_ticks"] = receipt["planned_steps"]
            replan = (
                receipt["status"] == "paused_for_replan"
                and receipt.get("stop_reason") == "observe_at"
                and step["command"].get("pause_after_observe")
            )
            if receipt["status"] == "ok" or replan:
                initial = session.sparse5_meas.copy()
                if replan:
                    # A requested mid-command view ends this prefix, without
                    # reaching or scoring the original motion's endpoint.
                    row["reason"] = "observe_at"
                else:
                    row.update(_arrival(session, judge or frame))
                next_step = steps[i] if i < len(steps) and not fixed else None
                frame, judge = _wait(session, step.get("idle_ticks", 0), next_step, advance)
                row["idle_ticks"] = len(session.frames) - before
                if session.fell:
                    row["status"] = "fell"
                elif row["idle_ticks"] >= 150:
                    row.update(_hold_report(session, before, initial))
            else:
                row["reason"] = receipt.get("reason", receipt.get("stop_reason"))
                row["details"] = receipt.get("details", {})
            frames = session.frames[start:]
            row.update(
                torque_sat_pct=100 * sum(f["torque_sat"] for f in frames) / max(1, len(frames)),
                self_coll_pct=100 * sum(f["self_coll"] for f in frames) / max(1, len(frames)),
                governor_reach_clip_mm=governor.reach_clip_mm,
                governor_slew_mm=governor.slew_mm,
                com_support_margin_m=min(margins, default=None),
            )
            if replan and i < len(steps) and not session.fell:
                continue
            if row["status"] != "ok":
                return row["status"], rows
        return "completed", rows
    finally:
        force[2] = 0
        session._tick = tick
        governor.restore()
        session.governor = governor.governor


def _summary(rows):
    """Tick-weighted rates, minimum support margin and worst errors across steps."""
    ticks = [r["execute_ticks"] + r["idle_ticks"] for r in rows]
    total = sum(ticks)
    summary = {
        k: sum(n * r[k] for n, r in zip(ticks, rows)) / total if total else None
        for k in ("torque_sat_pct", "self_coll_pct")
    }
    for k in ("governor_reach_clip_mm", "governor_slew_mm", "com_support_margin_m"):
        reduce = min if k == "com_support_margin_m" else max
        summary[k] = reduce((r[k] for r in rows if r[k] is not None), default=None)
    arrivals = [r for r in rows if "arrival_mm" in r]
    if arrivals:
        worst = {part: max(arrivals, key=lambda r: r["arrival_mm"][part]) for part in arrivals[0]["arrival_mm"]}
        for field in ("arrival_mm", "arrival_xyz_mm"):
            summary[field] = {part: row[field][part] for part, row in worst.items()}
    holds = [r["hold_metrics"] for r in rows if "hold_metrics" in r]
    if holds:
        summary["hold_metrics"] = {k: max(h[k] for h in holds) for k in holds[0]}
        peak = max(holds, key=lambda h: h["tail_palm_p2p_mm"])
        summary["hold_metrics"]["tail_peak_freq_hz"] = peak["tail_peak_freq_hz"]
    return summary


def probe(
    case_path,
    policy,
    legacy_dex3=False,
    candidate=False,
    *,
    condition="dex3_1",
    no_drift_feedback=False,
    fixed_ref_npz=None,
    feedback_mode="b0",
    robot=None,
    pd_source="policy",
    effort_source="policy",
    neck_mode="neutral_pd",
    allow_cross_robot=False,
):
    import mujoco
    import onnxruntime

    from web.session import WebSimSession

    start = time.monotonic()
    raw = case_path.read_bytes()
    case = json.loads(raw)
    if fixed_ref_npz:
        case.update(mode="fixed_ref", ref_npz=str(fixed_ref_npz))
    validate(case)
    fixed = None
    if case.get("mode") == "fixed_ref":
        ref_path = fixed_ref_npz or case_path.parent / case["ref_npz"]
        fixed = _fixed_plan(case, ref_path)
    lock = case["stack_lock"]
    with WebSimSession(
        robot=robot or case["robot"], pd_source=pd_source, effort_source=effort_source,
        neck_mode=neck_mode, allow_cross_robot=allow_cross_robot,
        hand_id="none" if condition == "none" else "dex3_1",
        policy_yaml=policy,
        feedback_mode=feedback_mode,
        seed=case["seed"],
        legacy_dex3=legacy_dex3,
        paused=True,
    ) as session:
        bundle = {"policy_onnx_sha256": session.tracker_sha256, "policy_yaml_sha256": session.yaml_sha256}
        if not candidate and any(lock[k] != v for k, v in bundle.items()):
            raise ValueError("Source bundle mismatch. Use --candidate for a different policy.")
        if no_drift_feedback:
            session.governor.cfg = replace(session.governor.cfg, enable_drift_feedback=False)
        status, rows = session._call(lambda: _play(session, case, fixed=fixed, condition=condition))
    root = Path(__file__).resolve().parents[1]
    files = (
        "web/session.py",
        "web/composer.py",
        "s0_bridge/sim2sim/control.py",
        "web/hand_adapter.py",
        "s0_data/agent_synth/online.py",
        "harness/env_adapter.py",
        "s0_bridge/agent_api/governor.py",
        "s0_bridge/agent_api/odometry.py",
        "s0_bridge/agent_api/gaze.py",
        "s0_bridge/runtime/sparse5_policy.py",
        "s0_dev/probe.py",
        "s0_dev/hold_metrics.py",
    )
    return {
        **session.body.metadata(),
        **session.body.stats.report(),
        "source_robot": case["robot"],
        "case_sha256": hashlib.sha256(raw).hexdigest(),
        "source_stack_id": lock["stack_id"],
        "candidate": candidate,
        "scene": "empty_sandbox",
        "clock": case["clock"],
        "initial_idle_ticks": fixed[0][0]["start_tick"] if fixed else case.get("initial_idle_ticks", 0),
        "mode": case.get("mode", "dsl"),
        "condition": condition,
        "feedback_mode": feedback_mode,
        "no_drift_feedback": no_drift_feedback,
        "arrival_frame": "world" if fixed else "O",
        **({"ref_npz_sha256": sha256(ref_path)} if fixed else {}),
        "legacy_dex3": legacy_dex3,
        "seed": case["seed"],
        "hz": 50,
        "bundle": bundle,
        "files_sha256": {f: sha256(root / f) for f in files},
        "mujoco": mujoco.__version__,
        "onnxruntime": onnxruntime.__version__,
        "status": status,
        "planned_steps": len(fixed[0] if fixed else case["steps"]),
        "summary": _summary(rows),
        "steps": rows,
        "wall_s": time.monotonic() - start,
    }
