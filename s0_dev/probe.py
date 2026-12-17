"""Project development commands into the empty G1 sandbox, with explicit 50 Hz waits."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .job import sha256


def validate(case):
    if not isinstance(case, dict) or case.get("schema") != "s0.motion_probe.v1" or case.get("split") != "dev":
        raise ValueError("Expected an s0.motion_probe.v1 development case")
    if (case.get("robot"), case.get("hand")) != ("unitree_g1", "dex3_1"):
        raise ValueError("Only unitree_g1 with dex3_1 is supported")
    if case.get("control_hz") != 50 or case.get("clock") not in ("paused", "unpaused"):
        raise ValueError("Specify control_hz=50 and clock=paused or unpaused")
    lock = case.get("stack_lock")
    if (
        not isinstance(lock, dict)
        or not isinstance(lock.get("stack_id"), str)
        or not lock["stack_id"].strip()
    ):
        raise ValueError("Missing source stack_id")
    for key in ("policy_yaml_sha256", "policy_onnx_sha256"):
        if not isinstance(lock.get(key), str) or not re.fullmatch("[0-9a-f]{64}", lock[key]):
            raise ValueError(f"Invalid {key}")
    if not isinstance(case.get("steps"), list) or not case["steps"]:
        raise ValueError("Expected nonempty steps")

    def count(value):
        if type(value) is not int or value < 0:
            raise ValueError("Expected nonnegative integer seed and ticks")
        return value

    count(case.get("seed"))
    gap = count(case.get("initial_idle_ticks", 0))
    if case["clock"] == "paused" and gap:
        raise ValueError("Paused cases cannot have initial idle ticks")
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


def _wait(session, gap, next_step):
    # Capture the observation frame before inference latency can move the robot.
    observe_at = next_step.get("observe_at", gap) if next_step else None
    frame = None
    tail = []
    for tick in range(gap + 1):
        if tick == observe_at:
            frame = session._start().obs_frame
        if tick == gap:
            break
        session._idle()
        if session.fell:
            break
        if gap >= 150 and tick >= gap - 150:
            tail.append(session._palms(session.sparse5_meas)[:4, :3])
    return frame, tail


def _play(session, case):
    rows = []
    steps = case["steps"]
    frame, _ = _wait(session, case.get("initial_idle_ticks", 0), steps[0])
    if session.fell:
        return "fell", rows
    for i, step in enumerate(steps, 1):
        receipt = session._execute(step["command"], None, "agent", False, False, frame=frame)
        row = {
            "step": i,
            "status": receipt["status"],
            "idle_ticks": 0,
            "execute_ticks": receipt.get("steps_executed", 0),
        }
        rows.append(row)
        if receipt["status"] != "ok":
            row["reason"] = receipt.get("reason", receipt.get("stop_reason"))
            row["details"] = receipt.get("details", {})
            return receipt["status"], rows
        errors = receipt["cmd_vs_measured"]
        row["arrival_mm"] = {
            part: 1000 * errors[part + "_err_m"] for part in ("pelvis_pos", "left_palm", "right_palm")
        }
        before = session.idle_ticks
        frame, tail = _wait(session, step["idle_ticks"], steps[i] if i < len(steps) else None)
        row["idle_ticks"] = session.idle_ticks - before
        if session.fell:
            row["status"] = "fell"
            return "fell", rows
        if tail:
            row["tail_3s"] = tail_metrics(tail)
    return "completed", rows


def probe(case_path, policy, legacy_dex3=False, candidate=False):
    import mujoco
    import onnxruntime
    from web.session import WebSimSession

    start = time.monotonic()
    raw = case_path.read_bytes()
    case = json.loads(raw)
    validate(case)
    lock = case["stack_lock"]
    with WebSimSession(
        hand_id="dex3_1", policy_yaml=policy, seed=case["seed"], legacy_dex3=legacy_dex3, paused=True
    ) as session:
        bundle = {"policy_onnx_sha256": session.tracker_sha256, "policy_yaml_sha256": session.yaml_sha256}
        if not candidate and any(lock[k] != v for k, v in bundle.items()):
            raise ValueError("Source bundle mismatch. Use --candidate for a different policy.")
        status, rows = session._call(lambda: _play(session, case))
    root = Path(__file__).resolve().parents[1]
    files = (
        "web/session.py",
        "web/composer.py",
        "web/hand_adapter.py",
        "s0_data/agent_synth/online.py",
        "harness/env_adapter.py",
        "s0_bridge/agent_api/governor.py",
        "s0_bridge/runtime/sparse5_policy.py",
        "s0_dev/probe.py",
    )
    return {
        "case_sha256": hashlib.sha256(raw).hexdigest(),
        "source_stack_id": lock["stack_id"],
        "candidate": candidate,
        "scene": "empty_sandbox",
        "clock": case["clock"],
        "initial_idle_ticks": case.get("initial_idle_ticks", 0),
        "legacy_dex3": legacy_dex3,
        "seed": case["seed"],
        "hz": 50,
        "bundle": bundle,
        "files_sha256": {f: sha256(root / f) for f in files},
        "mujoco": mujoco.__version__,
        "onnxruntime": onnxruntime.__version__,
        "status": status,
        "planned_steps": len(case["steps"]),
        "steps": rows,
        "wall_s": time.monotonic() - start,
    }
