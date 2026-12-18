"""Frozen G1 Web runtime neighborhoods. Use dev for iteration and heldout for evaluation.

Arrival XYZ is measured minus commanded in the final command's observation frame.
Palm errors use the worse of the two palms, as in B-Hold. Hold metrics cover the
entire final idle period, including settling. Safety rates span all executed ticks.
"""

from __future__ import annotations

import argparse
import atexit
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

SLICES = ("cross_midline", "low_crouch", "crouch_resume", "long_sidestep")
LOADED = "dex3_1_load05kg"
SIDES = ("left", "right")

# One row per mirrored pair. Lengths are metres, angles degrees and times seconds.
# Crossing distance, yaw, pitch, pelvis height, palm X, palm Z.
_CROSS = {
    "dev": (
        (0.04, 16, 12, 0.760, 0.42, 0.90),
        (0.04, 24, 16, 0.786, 0.42, 0.95),
        (0.08, 16, 16, 0.786, 0.42, 0.90),
        (0.08, 20, 12, 0.760, 0.42, 0.95),
        (0.08, 28, 12, 0.786, 0.42, 0.90),
        (0.12, 20, 16, 0.760, 0.42, 0.90),
        (0.12, 24, 12, 0.786, 0.42, 0.95),
        (0.12, 28, 16, 0.760, 0.42, 0.95),
        (0.15, 24, 16, 0.786, 0.42, 0.90),
        (0.15, 28, 12, 0.760, 0.42, 0.95),
    ),
    "heldout": (
        (0.06, 18, 14, 0.750, 0.39, 0.87),
        (0.06, 22, 15, 0.775, 0.45, 0.93),
        (0.10, 18, 15, 0.775, 0.39, 0.93),
        (0.10, 26, 14, 0.750, 0.45, 0.87),
        (0.14, 22, 14, 0.775, 0.45, 0.93),
        (0.14, 26, 15, 0.750, 0.39, 0.87),
    ),
}
# Pelvis height, palm height, roll, pitch, palm X, absolute palm Y.
_LOW = {
    "dev": (
        (0.56, 0.36, 0, 28, 0.28, 0.26),
        (0.56, 0.39, 12, 24, 0.31, 0.30),
        (0.58, 0.36, 14, 28, 0.28, 0.30),
        (0.58, 0.39, 8, 24, 0.28, 0.26),
        (0.58, 0.42, 0, 28, 0.31, 0.30),
        (0.60, 0.39, 12, 28, 0.31, 0.26),
        (0.60, 0.42, 8, 24, 0.28, 0.30),
        (0.60, 0.46, 0, 24, 0.31, 0.26),
        (0.62, 0.42, 14, 28, 0.31, 0.26),
        (0.62, 0.46, 12, 24, 0.28, 0.30),
    ),
    "heldout": (
        (0.555, 0.355, 5, 27, 0.27, 0.24),
        (0.575, 0.355, 13, 23, 0.30, 0.29),
        (0.575, 0.375, 10, 27, 0.30, 0.24),
        (0.595, 0.405, 5, 23, 0.27, 0.29),
        (0.615, 0.405, 13, 27, 0.27, 0.24),
        (0.615, 0.445, 10, 23, 0.30, 0.29),
    ),
}
# Crouch height, step X, step Y.
_RESUME = {
    "dev": (
        (0.64, -0.12, 0.00),
        (0.64, -0.18, 0.04),
        (0.68, -0.15, -0.04),
        (0.68, -0.18, 0.00),
        (0.70, -0.15, 0.00),
        (0.70, -0.12, 0.04),
        (0.72, -0.18, -0.04),
        (0.72, -0.15, 0.04),
    ),
    "heldout": (
        (0.65, -0.14, -0.03),
        (0.65, -0.20, 0.06),
        (0.69, -0.17, 0.03),
        (0.69, -0.14, -0.06),
        (0.71, -0.20, -0.03),
        (0.71, -0.17, 0.06),
    ),
}
# Absolute step Y, duration.
_SIDESTEP = {
    "dev": ((0.65, 3.0), (0.85, 3.6), (1.00, 4.6), (1.10, 4.0)),
    "heldout": ((0.72, 3.4), (0.92, 3.2), (1.05, 4.4)),
}
_LOAD_SEEDS = {103, 104, 111, 112, 201, 206, 209}


@dataclass(frozen=True)
class Case:
    id: str
    slice: str
    split: str
    seed: int
    condition: str
    command: dict
    idle_ticks: int
    setup: dict | None = None
    setup_ticks: int = 0

    @property
    def active_sides(self):
        hands = self.command.get("hands", {})
        return tuple(side for side in SIDES if not hands.get(side, {}).get("home"))


def _hand(*points, grip="open", orientation="inward", frame="O"):
    return {
        "frame": frame,
        "grip": grip,
        "waypoints": [{"pos": pos, "orientation": orientation} for pos in points],
    }


def _single(sign, hand):
    active, other = ("right", "left") if sign > 0 else ("left", "right")
    return {active: hand, other: {"home": True}}


def _carry():
    return {
        side: _hand([0.38, y, 0.14], grip="power", frame="pelvis")
        for side, y in (("left", 0.13), ("right", -0.13))
    }


def build_cases(split: str) -> list[Case]:
    """Construct fresh DSL dictionaries so execution cannot mutate the frozen grid."""
    if split not in ("dev", "heldout"):
        raise ValueError(f"Unknown split {split!r}")
    cases = []

    def add(name, index, command, ticks, setup=None, setup_ticks=0):
        seed = len(cases) + 1 if split == "dev" else 100 * (SLICES.index(name) + 1) + index
        condition = LOADED if seed in _LOAD_SEEDS else "dex3_1"
        cases.append(
            Case(
                f"{split}_{name}_{index:02d}",
                name,
                split,
                seed,
                condition,
                command,
                ticks,
                setup,
                setup_ticks,
            )
        )

    for i, (y, yaw, pitch, height, x, z) in enumerate(_CROSS[split]):
        for j, sign in enumerate((1, -1)):
            hand = _hand([x, sign * y, z], grip="power")
            add(
                "cross_midline",
                2 * i + j + 1,
                {
                    "duration_s": 1.45,
                    "wait_s": 0.25,
                    "pelvis_z": height,
                    "torso_rpy_deg": [0, pitch, sign * yaw],
                    "hands": _single(sign, hand),
                },
                250,
            )

    for i, (height, z, roll, pitch, x, y) in enumerate(_LOW[split]):
        for j, sign in enumerate((1, -1)):
            fingers = [0.85, 0, -0.52] if i % 2 else [0.75, 0, -0.66]
            hand = _hand([x, -sign * y, z], orientation={"normal": [0, sign, 0], "fingers": fingers})
            add(
                "low_crouch",
                2 * i + j + 1,
                {
                    "duration_s": 1.5,
                    "wait_s": 0.25,
                    "pelvis_z": height,
                    "torso_rpy_deg": [sign * roll, pitch, 0],
                    "hands": _single(sign, hand),
                },
                250,
            )

    for i, (height, x, y) in enumerate(_RESUME[split], 1):
        # Freeze the B-Hold t4 approach here, independent of future scenario edits.
        crouch = {
            "duration_s": 1.5,
            "wait_s": 0.2,
            "pelvis_z": height,
            "torso_rpy_deg": [0, 25, 0],
            "hands": {
                "left": _hand(
                    [0.33, 0.19, 0.856],
                    orientation={
                        "normal": [-0.94, 0, -0.34],
                        "fingers": [0.34, 0, -0.94],
                    },
                ),
                "right": _hand([0.306, -0.26, 0.865], [0.469, -0.247, 0.851]),
            },
        }
        add(
            "crouch_resume",
            i,
            {
                "duration_s": 0.8,
                "wait_s": 0.2,
                "pelvis_z": 0.76,
                "torso_rpy_deg": [0, 5, 0],
                "base_move": {"target_xy": [x, y], "turn_deg": 0},
            },
            150,
            crouch,
            250,
        )

    for i, (y, duration) in enumerate(_SIDESTEP[split]):
        for j, sign in enumerate((1, -1)):
            # Establish the carry before walking so the palms travel with the pelvis throughout.
            setup = {"duration_s": 1.5, "wait_s": 0.25, "hands": _carry()}
            add(
                "long_sidestep",
                2 * i + j + 1,
                {
                    "duration_s": duration,
                    "wait_s": 0.25,
                    "hands": _carry(),
                    "base_move": {"target_xy": [0, sign * y], "turn_deg": 0},
                },
                150,
                setup,
            )
    return cases


_HOLD_FIELDS = (
    "tail_palm_p2p_mm",
    "tail_pelvis_p2p_mm",
    "tail_peak_freq_hz",
    "tail_qv_rms",
    "final_palm_pos_err_mm",
    "z_droop_mm",
    "growing_oscillation",
    "drift_pelvis_mm",
    "drift_palm_mm",
)


def _arrival(row, errors, case):
    def delta(part):
        return 1000 * (np.array(errors[part + "_meas_O"]) - errors[part + "_cmd_O"])

    pelvis = delta("pelvis")
    palms = {side: delta(side + "_palm") for side in SIDES}
    worst = max(SIDES, key=lambda s: np.linalg.norm(palms[s]))
    row.update(
        arrival_pelvis_mm=float(np.linalg.norm(pelvis)),
        arrival_pelvis_xyz_mm=pelvis.tolist(),
        arrival_palm_mm=float(np.linalg.norm(palms[worst])),
        arrival_palm_xyz_mm=palms[worst].tolist(),
        arrival_palm_side=worst,
    )
    if case.slice == "long_sidestep":
        y = case.command["base_move"]["target_xy"][1]
        row["pelvis_y_shortfall_mm"] = float(-np.sign(y) * pelvis[1])


def _clean_num(val):
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float, np.floating, np.integer)):
        f = float(val)
        return f if np.isfinite(f) else None
    if isinstance(val, list):
        return [_clean_num(x) for x in val]
    return val


def _failure(session, row, phase):
    from .hold_metrics import _finite

    if not _finite(session):
        row.update(status="non_finite", reason=f"Non-finite state or MuJoCo warning during {phase}")
    elif session.fell:
        row.update(status="fell", reason=f"Fell during {phase}")
    else:
        return False
    row["failure_tick"] = len(session.frames)
    return True


def _hold(session, case, row):
    from s0_data.agent_synth.online import wrist_to_palm_pose

    from .hold_metrics import _hold_metrics

    raw = session._palms(session.judge_reference(session.sparse5_ref))
    poses = np.empty((case.idle_ticks + 1, 6, 7))
    poses[0] = session.sparse5_meas
    qv = np.empty((case.idle_ticks, len(session.body.v)))
    if case.condition == LOADED:
        for side in case.active_sides:
            wrist = session.model.body(f"{side}_wrist_yaw_link").id
            session.data.xfrc_applied[wrist, 2] = -0.5 * 9.81
    for i in range(case.idle_ticks):
        session._idle()
        if _failure(session, row, "hold"):
            return
        poses[i + 1] = session.sparse5_meas
        qv[i] = session.data.qvel[session.body.v]
    for i, offset in enumerate(session._offsets, 2):
        poses[:, i, :3], poses[:, i, 3:] = wrist_to_palm_pose(poses[:, i, :3], poses[:, i, 3:], *offset)
    metrics = _hold_metrics(poses, qv, raw, tail_ticks=case.idle_ticks)
    row.update({key: _clean_num(metrics[key.replace("tail_", "tail5s_")]) for key in _HOLD_FIELDS})
    row["status"] = "completed"


def _run_case(session, case):
    """Run on the session owner thread. Never bypass the Web compiler or governor."""
    from .hold_metrics import _GovernorProbe

    row = asdict(case)
    row.update(dict.fromkeys(_HOLD_FIELDS))
    row.update(
        status=None,
        reason=None,
        arrival_palm_mm=None,
        arrival_pelvis_mm=None,
        arrival_palm_xyz_mm=None,
        arrival_pelvis_xyz_mm=None,
    )
    probe = None
    phase = "reset"
    try:
        session._reset(case.seed)
        probe = _GovernorProbe(session.governor)
        session.governor = probe
        if _failure(session, row, "reset"):
            return row
        for step_phase, command in (("setup", case.setup), ("command", case.command)):
            if command is None:
                continue
            phase = "resume" if step_phase == "command" and case.setup_ticks else "approach"
            probe.phase = phase
            receipt = session._execute(command, None, "manual", False, False)
            if _failure(session, row, step_phase):
                return row
            if receipt["status"] != "ok":
                row.update(
                    status="rejected",
                    reason=receipt.get("reason", receipt.get("stop_reason")),
                    message=receipt.get("message"),
                    details=receipt.get("details", {}),
                    phase=step_phase,
                )
                return row
            phase = "hold"
            probe.phase = phase
            if step_phase == "setup":
                for _ in range(case.setup_ticks):
                    session._idle()
                    if _failure(session, row, "setup hold"):
                        return row
            else:
                _arrival(row, receipt["cmd_vs_measured"], case)
                _hold(session, case, row)
        return row
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        # A failing physics tick (including during reset settling) can invalidate pose conversion.
        if not _failure(session, row, phase):
            raise
        row["message"] = f"{type(exc).__name__}: {exc}"
        return row
    finally:
        session.data.xfrc_applied.fill(0)
        if probe is not None:
            probe.restore()
            session.governor = probe.governor
            row.update(
                governor_reach_clip_mm=_clean_num(probe.reach_clip_mm),
                governor_slew_mm=_clean_num(probe.slew_mm),
            )
        else:
            row.update(governor_reach_clip_mm=None, governor_slew_mm=None)
        for key in ("torque_sat_pct", "self_coll_pct"):
            row[key] = _clean_num(float(np.mean([f[key] for f in session.frames]))) if session.frames else None
        for key in list(row):
            if key not in ("id", "slice", "split", "condition", "seed", "status", "reason", "message", "phase"):
                if isinstance(row[key], (float, np.floating, list)):
                    row[key] = _clean_num(row[key])


def _finite_values(rows, key):
    out = []
    for r in rows:
        v = _clean_num(r.get(key))
        if v is not None:
            out.append(v)
    return out


def _aggregate(rows):
    """Count every attempt. Compute distributions only where finite measurements exist."""
    palms = _finite_values(rows, "arrival_palm_mm")
    pelvis = _finite_values(rows, "arrival_pelvis_mm")
    tail = _finite_values(rows, "tail_palm_p2p_mm")
    return {
        "total": len(rows),
        **{s: sum(r["status"] == s for r in rows) for s in ("completed", "rejected", "fell", "non_finite")},
        "median_arrival_palm_mm": float(np.median(palms)) if palms else None,
        "p90_arrival_palm_mm": float(np.percentile(palms, 90)) if palms else None,
        "median_arrival_pelvis_mm": float(np.median(pelvis)) if pelvis else None,
        "median_tail_palm_p2p_mm": float(np.median(tail)) if tail else None,
        "max_tail_palm_p2p_mm": max(tail, default=None),
        "osc_gt_10mm_count": sum(p > 10 for p in tail),
        "osc_gt_5mm_count": sum(p > 5 for p in tail),
        "err_gt_25mm_count": sum(p > 25 for p in palms),
    }


def _session(policy_yaml, legacy_dex3, options):
    from web.session import WebSimSession

    # Both conditions use the same hand model. The load is a hold-only external force.
    return WebSimSession(
        **options, hand_id="dex3_1", policy_yaml=policy_yaml, legacy_dex3=legacy_dex3, paused=True
    )


def _init_worker(policy_yaml, legacy_dex3, options):
    global _worker_session
    _worker_session = _session(policy_yaml, legacy_dex3, options)
    atexit.register(_worker_session.close)


def _evaluate(case, session=None):
    if session is None:
        session = _worker_session
    row = session._call(partial(_run_case, session, case))
    row.update(session.body.stats.report())
    return session.tracker_sha256, session.yaml_sha256, row, session.body.metadata()


def run_explore(policy_yaml, *, split, workers=8, slices=None, legacy_dex3=False, robot="unitree_g1",
                pd_source="policy", effort_source="policy", neck_mode="neutral_pd", allow_cross_robot=False,
                feedback_mode="b0"):
    options = dict(robot=robot, pd_source=pd_source, effort_source=effort_source,
                   neck_mode=neck_mode, allow_cross_robot=allow_cross_robot, feedback_mode=feedback_mode)
    start = time.monotonic()
    selected = set(SLICES if slices is None else slices)
    if workers < 1 or not selected or not selected.issubset(SLICES):
        raise ValueError(f"Require positive workers and one or more slices from {SLICES}")
    policy_yaml = Path(policy_yaml).expanduser().resolve(strict=True)
    cases = [case for case in build_cases(split) if case.slice in selected]
    if workers == 1:
        with _session(policy_yaml, legacy_dex3, options) as session:
            results = [_evaluate(case, session) for case in cases]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(cases)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(policy_yaml, legacy_dex3, options),
        ) as pool:
            results = list(pool.map(_evaluate, cases))
    bundles = {(onnx, yaml) for onnx, yaml, _, _ in results}
    if len(bundles) != 1:
        raise RuntimeError("Workers loaded different policy bundles")
    onnx, yaml = bundles.pop()
    rows = [row for _, _, row, _ in results]
    return {
        **results[0][3],
        "schema": "s0.capability_explore.v1",
        "feedback_mode": feedback_mode,
        "split": split,
        "policy_yaml": str(policy_yaml),
        "policy_onnx_sha256": onnx,
        "policy_yaml_sha256": yaml,
        "legacy_dex3": legacy_dex3,
        "wall_s": time.monotonic() - start,
        "cases": rows,
        "summary": {
            "overall": _aggregate(rows),
            "per_slice": {
                s: _aggregate([r for r in rows if r["slice"] == s]) for s in SLICES if s in selected
            },
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from s0_bridge.sim2sim.control import add_control_args, control_options

    add_control_args(parser)
    parser.add_argument("--robot", choices=("unitree_g1", "unitree_g1_plus"), default="unitree_g1")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--feedback-mode", choices=("b0", "b1", "b2"), default="b0")
    parser.add_argument("--split", choices=("dev", "heldout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--slices", help="Comma-separated subset of " + ", ".join(SLICES))
    parser.add_argument("--legacy-dex3", action="store_true")
    args = parser.parse_args(argv)
    slices = None if args.slices is None else [s.strip() for s in args.slices.split(",")]
    report = run_explore(
        args.policy, split=args.split, workers=args.workers, slices=slices, legacy_dex3=args.legacy_dex3,
        robot=args.robot, feedback_mode=args.feedback_mode, **control_options(args)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{args.split} {len(report['cases'])} cases in {report['wall_s']:.2f}s  {args.out}")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
