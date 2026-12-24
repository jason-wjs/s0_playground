"""System 0 sequence evaluation in a paused WebSimSession. No task objects or planner."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import onnxruntime as ort

from s0_assets.hands import _quat_wxyz_to_mat, compose_rigid_bodies
from s0_data.agent_synth.online import CommandRejectedError, ObsFrameO, _yaw_from_quat_batch, quat_angle_rad
from s0_dev.precision_v2 import (
    HZ, SIDES, _Stopped, _arrival, _check, _execute, _idle, _measured, _nominal,
    _session, _target,
)
from s0_dev.stability_cases import SPLITS, build_manifest, digest
from s0_dev.stability_metrics import (
    ACCEPTANCE_SPLITS, PHYSICS_HZ, dynamics, failures, load_limits, longest, phase_metrics, slip_mm, tail_metrics,
)


@contextmanager
def _payload(session, kg):
    """Add inertia at the two Dex3 grasp pockets. No additional contact geometry."""
    m, d = session.model, session.data
    bids = session.bids[2:4]
    fields = (m.body_mass, m.body_ipos, m.body_inertia, m.body_iquat)
    saved = [field[bids].copy() for field in fields]
    unit = np.diag([.08**2+.045**2, .15**2+.045**2, .15**2+.08**2])/12
    try:
        for bid, load, (pos, quat) in zip(bids, kg, session._offsets, strict=True):
            if not load:
                continue
            rot = _quat_wxyz_to_mat(m.body_iquat[bid])
            inertia = rot @ np.diag(m.body_inertia[bid]) @ rot.T
            pocket = _quat_wxyz_to_mat(np.asarray(quat))
            combined = compose_rigid_bodies([
                (m.body_mass[bid], m.body_ipos[bid], inertia),
                (load, np.asarray(pos), load * (pocket @ unit @ pocket.T)),
            ])
            for field, value in zip(fields, combined, strict=True):
                field[bid] = value
        if any(kg):
            mj.mj_setConst(m, mj.MjData(m))
            mj.mj_forward(m, d)
        yield
    finally:
        if any(kg):
            for field, orig in zip(fields, saved, strict=True):
                field[bids] = orig
            mj.mj_setConst(m, mj.MjData(m))
            mj.mj_forward(m, d)


class _Recorder:
    """Intercept B2 at reset, too. Replay from the same seeded state, including warmup."""

    def __init__(self, s, replay, replay_shifts=None):
        self.s, self.replay, self.replay_shifts = s, replay, replay_shifts
        self.windows, self.shifts, self.transforms, self.actions, self.vel, self.sat, self.slip = [], [], [], [], [], [], []
        self._control, self._govern = s.body.step, s.governor.step
        b = s.body
        if b.chains or len(b.direct) != 29 or abs(s.model.opt.timestep*PHYSICS_HZ-1) > 1.e-8:
            raise ValueError("Expected the 29-motor G1+ at 500 Hz")
        self.motors = np.r_[b.direct, b.aux_direct]
        self.dofs = np.r_[b.v, b.aux_v]
        self.threshold = .99*np.minimum(np.r_[b.limits, b.aux_limits], s.model.actuator_ctrlrange[self.motors, 1])
        self.floor = s.model.geom_type == mj.mjtGeom.mjGEOM_PLANE
        self.feet = {bid: i for i, bid in enumerate(b.feet)}

    def govern(self, _xy, *, now_s):
        # Precision-Mini B2. Neither live tracking nor warmup sees simulator XY.
        if self.replay is None:
            win = self._govern(None, now_s=now_s)
            shift = np.zeros(2) if self.s.preview is None else np.asarray(self.s.preview.origin_shift, dtype=float).copy()
        else:
            idx = len(self.windows)
            win = self.replay[idx]
            shift = np.zeros(2) if self.replay_shifts is None else np.asarray(self.replay_shifts[idx], dtype=float).copy()
        self.windows.append(win.copy())
        self.shifts.append(shift)
        self.transforms.append(getattr(self.s, "_judge_transform", None))
        return win

    @contextmanager
    def record(self, seed):
        reset = self.s.body.reset

        def seeded_reset(d, seed):
            reset(d, seed)
            # Vary initial heading and the 17 non-leg motor angles before settling.
            rng = np.random.default_rng(seed)
            half = np.radians(rng.uniform(-20, 20)) / 2
            d.qpos[3:7] = [np.cos(half), 0, 0, np.sin(half)]
            d.qpos[self.s.body.q[12:]] += np.radians(rng.uniform(-1, 1, 17))
            mj.mj_forward(self.s.model, d)
            self.initial_sha256 = hashlib.sha256(d.qpos.tobytes()).hexdigest()

        with patch.object(self.s.governor, "step", self.govern):
            with patch.object(self.s.body, "reset", seeded_reset):
                self.s._reset(seed)
            self.warmup = len(self.windows)
            with patch.object(self.s.body, "step", self.step):
                yield

    def _substep(self, data):
        self.vel.append(data.qvel[self.dofs])
        self.sat.append(np.abs(data.ctrl[self.motors]) >= self.threshold)

    def step(self, data, target, grip, *, odometry=None):
        self.actions.append(target.copy())
        result = self._control(data, target, grip, odometry=odometry, on_substep=self._substep)
        # Force-weighted tangential velocity at the actual support points, including toe roll.
        m = self.s.model
        force = np.empty(6)
        w = np.zeros(2)
        v = np.zeros((2, 2))
        for i, c in enumerate(data.contact):
            g1, g2 = c.geom
            if c.efc_address < 0 or not (self.floor[g1] or self.floor[g2]):
                continue
            bid = m.geom_bodyid[g2 if self.floor[g1] else g1]
            if bid not in self.feet:
                continue
            mj.mj_contactForce(m, data, i, force)
            foot = self.feet[bid]
            w[foot] += force[0]
            # MuJoCo cvel uses the root subtree COM as origin.
            x, y, z = c.pos - data.subtree_com[m.body_rootid[bid]]
            a, b, c_z, dx, dy, _ = data.cvel[bid]
            v[foot, 0] += (dx + b*z - c_z*y)*force[0]
            v[foot, 1] += (dy + c_z*x - a*z)*force[0]
        self.slip.append(np.where(w[:, None] > 20., v / np.maximum(1, w[:, None]), np.nan))
        return result


def _prefix_ticks(stage, budget):
    if "pause_pct" in stage:
        return round(HZ * stage["command"]["duration_s"] * stage["pause_pct"] / 100)
    return budget // 2


def _score_stage(s, stage, meta):
    cmd, end, start = stage["command"], meta["end"], meta["start"]
    goal, origin = np.asarray(meta["target"]), np.asarray(meta["origin"])
    # The compiled trajectory includes the initial sample at t=0. It must
    # not grant another 20 ms to reach the target, even on a stretched path.
    requested = _nominal(cmd) - 1
    idle = stage.get("idle_ticks", 0)
    deadline = min(end, start + requested + idle)
    measured = _measured(s, deadline-1)
    active = [i for i, side in enumerate(SIDES, 2) if side in cmd.get("hands", {}) or cmd.get("recover")]
    score = _arrival(goal, measured, active or [2, 3])
    xy = goal[0, :2] - origin[:2]
    length = np.linalg.norm(xy)
    dz = goal[0, 2]-origin[2]
    yaw = cmd.get("base_move", {}).get("turn_deg", 0)
    progress = 1.
    if length > .01:
        progress = (measured[0, :2] - origin[:2]) @ xy / length**2
    elif abs(yaw) >= 1:
        qs = np.array([f["sparse5_meas_quat"][0] for f in s.frames[start:deadline]])
        heading = np.unwrap(np.r_[meta["yaw"], _yaw_from_quat_batch(qs)])
        progress = np.degrees(heading[-1]-heading[0]) / yaw
    elif abs(dz) >= .08:
        progress = (measured[0, 2]-origin[2]) / dz
    palm_wait_mm, palm_wait_deg = None, None
    wait_ticks = round(HZ * float(cmd.get("wait_s", 0.0)))
    if active and wait_ticks > 0:
        win_lo = max(start, deadline - min(HZ // 5, wait_ticks))
        wait_scores = [_arrival(goal, _measured(s, t), active) for t in range(win_lo, deadline)]
        if wait_scores:
            palm_wait_mm = max(ws["world_palm_err_mm"] for ws in wait_scores)
            palm_wait_deg = max(ws["world_palm_ori_deg"] for ws in wait_scores)
    out = dict(
        kind=stage["kind"], start=start, end=end, scored_at=deadline,
        requested_ticks=requested, duration_ratio=(end-start-idle)/requested, progress=float(progress),
        base_mm=score["world_pelvis_err_mm"], yaw_deg=score["world_pelvis_yaw_deg"],
        torso_deg=float(np.degrees(quat_angle_rad(goal[1, 3:], measured[1, 3:]))),
        has_palm_target=bool(active),
        palm_mm=score["world_palm_err_mm"] if active else None,
        palm_deg=score["world_palm_ori_deg"] if active else None,
        pelvis_local_palm_mm=score["pelvis_local_palm_err_mm"] if active else None,
        palm_wait_max_mm=palm_wait_mm,
        palm_wait_max_deg=palm_wait_deg,
    )
    if idle:
        out["interrupt_tick"] = start + _prefix_ticks(stage, meta["budget"])
        out["resume_tick"] = out["interrupt_tick"] + idle
    if "hold_ticks" in stage and stage["kind"] in {"back", "side", "home"}:
        samples = {"deadline": deadline, "completion": end}
        samples.update({f"post_{sec}s": end + sec*HZ for sec in (1, 2, 5) if sec*HZ <= stage["hold_ticks"]})
        out["timepoints"] = {
            k: dict(tick=t, **_arrival(goal, _measured(s, t-1), [2, 3])) for k, t in samples.items()
        }
        xyz = np.array([f["sparse5_meas_pos"][0] for f in s.frames[end-1:end + stage["hold_ticks"]]])
        out["hold_peak_mm"] = float(np.linalg.norm(xyz - xyz[0], axis=1).max() * 1000)
    if stage["kind"] == "recover":
        # Report physical recovery from the command start, even when the trajectory is still moving.
        def recovered(tick):
            at = _arrival(goal, _measured(s, tick-1), [2, 3])
            return (max(at["world_palm_err_mm"], at["world_pelvis_err_mm"]) <= 25
                    and max(at["world_palm_ori_deg"], at["world_pelvis_yaw_deg"]) <= 10)
        out["recover_final"] = recovered(end)
        for seconds in (1, 2):
            tick = start + HZ*seconds
            out[f"recover_{seconds}s"] = recovered(min(tick, end))
        actual = np.array([f["sparse5_meas_quat"][1] for f in s.frames[start:end]])
        out["torso_peak_deg"] = float(np.degrees(quat_angle_rad(actual, goal[1, 3:])).max())
    return out


def _route_drift(frames, stages, initial, scores):
    """Compose requested planar steps from a single origin, without re-anchoring on drift."""
    route = ObsFrameO(initial["origin"], initial["yaw"])
    for st, score in zip(stages, scores, strict=True):
        move = st["command"].get("base_move", {})
        xy = move.get("target_xy", [0., 0.])
        yaw = route.yaw_w + np.radians(move.get("turn_deg", 0.))
        route = ObsFrameO(route.O_to_world_point([*xy, 0.]), yaw)
        frame = frames[score["scored_at"] - 1]
        pos = frame["sparse5_meas_pos"][0, :2]
        heading = _yaw_from_quat_batch(frame["sparse5_meas_quat"][0])
        score["route_xy_mm"] = float(1000 * np.linalg.norm(pos - route.origin_w[:2]))
        score["route_yaw_deg"] = float(abs((np.degrees(heading - yaw) + 180.) % 360. - 180.))


def _issue(s, stage):
    cmd = stage["command"]
    frame, target = _target(s, cmd)
    origin = s.sparse5_meas[0, :3].copy()
    start, budget = len(s.frames), _nominal(cmd)
    if "idle_ticks" in stage:
        # Pause the stream without predicting the interruption. Resume the exact suffix,
        # keeping pelvis-frame carry, original timing and the issued endpoint intact.
        _, traj, _ = s._compile(cmd)
        poses = np.concatenate([traj.sparse5_pos_W, traj.sparse5_quat_W], axis=-1)
        prefix = _prefix_ticks(stage, budget)
        _execute(s, cmd, prefix)
        _idle(s, stage["idle_ticks"])
        for t in range(prefix, len(poses)):
            s._tick(poses[np.minimum(t + np.arange(s.window + 1), len(poses)-1)])
            _check(s)
    else:
        _execute(s, cmd)
    return dict(target=target.tolist(), origin=origin.tolist(), yaw=float(frame.yaw_w),
                start=start, end=len(s.frames), budget=budget)


def _reference_sha256(windows, compiled, meta, shifts=None):
    h = hashlib.sha256(windows.tobytes())
    h.update(compiled.tobytes())
    h.update(digest(meta).encode())
    if shifts is not None and np.any(shifts):
        h.update(np.asarray(shifts, dtype=np.float64).tobytes())
    return h.hexdigest()


def _episode(s, case, traces, fixed):
    row = {k: v for k, v in case.items() if k != "stages"}
    row.update(status="completed", stages=[], case_sha256=digest(case))
    geometry = digest({k: case[k] for k in ("seed", "family", "stages")})
    row["geometry_sha256"] = geometry
    replay, replay_shifts, meta = None, None, []
    if fixed:
        row["status"] = "missing_reference"
        path = fixed / (case["case_id"]+".npz")
        if not path.is_file():
            return row
        with np.load(path, allow_pickle=False) as tape:
            if (str(tape["case_sha256"]) != row["case_sha256"] or str(tape["geometry_sha256"]) != geometry
                    or str(tape["neck"]) != s.body.neck_mode):
                return row
            meta = json.loads(str(tape["meta"]))
            replay, warmup, compiled = tape["windows"], int(tape["warmup"]), tape["compiled"]
            replay_shifts = tape["origin_shifts"] if "origin_shifts" in tape else None
            initial = str(tape["initial_sha256"])
        if (len(meta) != len(case["stages"]) or compiled.shape != (meta[-1]["end"] + 2*HZ, 6, 7)
                or not np.isfinite(compiled).all()
                or replay.shape != (warmup + len(compiled), s.window+1, 6, 7) or not np.isfinite(replay).all()
                or (replay_shifts is not None and (replay_shifts.shape != (len(replay), 2) or not np.isfinite(replay_shifts).all()))):
            return row
        # Hash the entire input before rollout, even when the tested policy falls early.
        row["reference_sha256"] = _reference_sha256(replay, compiled, meta, replay_shifts)
        row["status"] = "completed"
    with _payload(s, case["kg"]):
        rec = _Recorder(s, replay, replay_shifts=replay_shifts)
        with rec.record(case["seed"]):
            try:
                _check(s)
                if replay is None:
                    for stage in case["stages"]:
                        meta.append(_issue(s, stage))
                        if stage.get("hold_ticks"):
                            _idle(s, stage["hold_ticks"])
                    _idle(s, 2*HZ)
                else:
                    if rec.initial_sha256 != initial or rec.warmup != warmup:
                        raise ValueError("Incompatible reset")
                    for pose in compiled:
                        s._tick(np.repeat(pose[None], s.window+1, axis=0))
                        _check(s)
            except CommandRejectedError as exc:
                row.update(status="rejected", detail=str(exc))
            except _Stopped as exc:
                row.update(status=str(exc))
        row["ticks"] = len(s.frames)
        row["initial_sha256"] = rec.initial_sha256
        row["mass_kg"] = float(s.model.body_mass.sum())
        if row["status"] == "completed":
            row["stages"] = [_score_stage(s, st, m) for st, m in zip(case["stages"], meta, strict=True)]
            _route_drift(s.frames, case["stages"], meta[0], row["stages"])
        if not s.frames or row["status"] == "non_finite":
            return row
        windows, shifts, actions, vel = map(np.asarray, (rec.windows, rec.shifts, rec.actions, rec.vel))
        measured = np.asarray([f["sparse5_meas_pos"] for f in s.frames])
        raw = np.asarray([np.column_stack((f["sparse5_ref_pos"], f["sparse5_ref_quat"])) for f in s.frames])
        # Reconcile rebased flow_palm governor outputs back into the command/world
        # frame before comparing against simulator-world raw/measured positions.
        governed_full = windows[rec.warmup:, 0, :, :].copy()
        if np.any(shifts):
            governed_full[:, :, :2] -= shifts[rec.warmup:, None, :]
        if s.feedback_mode == "b2":
            step_tr = rec.transforms[rec.warmup:]
            governed = np.empty_like(governed_full[:, :, :3])
            raw_world = np.empty_like(raw[:, :, :3])
            for t_i, tr in enumerate(step_tr):
                if tr is not None:
                    gp, _ = tr.O_to_world_pose(governed_full[t_i, :, :3], governed_full[t_i, :, 3:])
                    rp, _ = tr.O_to_world_pose(raw[t_i, :, :3], raw[t_i, :, 3:])
                    governed[t_i] = gp
                    raw_world[t_i] = rp
                else:
                    governed[t_i] = s.judge_reference(governed_full[t_i])[:, :3]
                    raw_world[t_i] = s.judge_reference(raw[t_i])[:, :3]
        else:
            governed = governed_full[:, :, :3]
            raw_world = raw[:, :, :3]
        if replay is None:
            row["reference_sha256"] = _reference_sha256(windows, raw, meta, shifts)
        collisions = np.array([f["self_coll"] for f in s.frames])
        row["collision_ms"] = 1000*longest(collisions[:, None])/HZ
        row["collision_pct"] = float(100*collisions.mean())
        row["slip_mm"] = slip_mm(np.asarray(rec.slip))
        row["governor_delta_mm"] = 1000*float(np.linalg.norm(governed-raw_world, axis=-1).max())
        row["tracking_rms_mm"] = 1000*float(np.mean(np.sum((measured-governed)**2, axis=-1))**.5)
        row["wrist_peak_mm"] = 1000*float(np.linalg.norm((measured-governed)[:, 2:4], axis=-1).max())
        if len(s.frames) >= 4:
            row.update(dynamics(actions, vel, np.asarray(rec.sat), s.body.names, stages=row["stages"]))
        if row["status"] == "completed":
            palms = np.asarray([_measured(s, i)[2:4] for i in range(len(s.frames)-HZ, len(s.frames))])
            row.update(tail_metrics(vel[:, :29], palms))
            row.update(phase_metrics(row["stages"], vel, measured))
        if traces:
            np.savez_compressed(
                traces / (case["case_id"]+".npz"), case_sha256=row["case_sha256"], meta=json.dumps(meta),
                geometry_sha256=geometry, neck=s.body.neck_mode, initial_sha256=rec.initial_sha256,
                windows=windows, origin_shifts=shifts, warmup=rec.warmup, actions=actions, vel=vel.astype("f"),
                compiled=raw, measured=measured, qpos=np.asarray([f["qpos"] for f in s.frames]),
                sat=rec.sat, slip=rec.slip,
            )
    if s.loc_estimator is not None:
        row.update(policy_loc_mode=s._effective_policy_loc_mode, loc_stats=dict(s.loc_estimator.stats))
    return row


def _start(options):
    global _worker
    opts = dict(options)
    gfb_cfg = opts.pop("global_feedback_config", None)
    flow_ref = opts.pop("non_strict_flow_ref", None)
    _worker = _session(opts)
    if opts.get("policy_loc_mode") and _worker._effective_policy_loc_mode != opts["policy_loc_mode"]:
        raise ValueError("Requested localization feed is inactive")
    if flow_ref is not None:
        from s0_bridge.runtime.b2_s0_adapter import build_g1_plus_preview

        _worker.reference_mode = flow_ref
        _worker.g1_plus_flow = True
        if hasattr(_worker.compiler, "g1_plus_motion"):
            _worker.compiler.g1_plus_motion = False
        if hasattr(_worker.compiler, "g1_plus_flow"):
            _worker.compiler.g1_plus_flow = True
        if flow_ref == "flow_palm_v4" and hasattr(_worker.compiler, "g1_plus_flow_diag_preserve"):
            _worker.compiler.g1_plus_flow_diag_preserve = True
        _worker.preview = build_g1_plus_preview(
            _worker.model,
            _worker.bids,
            _worker.body.q,
            reference_mode=flow_ref,
            window=_worker.window,
            palm_offsets=_worker._offsets,
        )
    if gfb_cfg is not None:
        from s0_bridge.agent_api.global_feedback import build_global_feedback, build_localization_feed

        _worker.global_fb = build_global_feedback(
            _worker.model,
            _worker.bids,
            _worker.body.q,
            config=gfb_cfg,
            palm_offsets=_worker._offsets,
        )
        _worker.loc_feed = build_localization_feed(gfb_cfg)
    atexit.register(_worker.close)


def _evaluate(case, traces, fixed):
    try:
        row = _worker._call(partial(_episode, _worker, case, traces, fixed))
        json.dumps(row, allow_nan=False)
    except Exception as exc:
        # A failed request stays in the denominator. Any evaluator error also blocks promotion.
        row = {k: v for k, v in case.items() if k != "stages"}
        row.update(status="error", detail=repr(exc), stages=[], case_sha256=digest(case))
    row.update(onnx=_worker.tracker_sha256, yaml=_worker.yaml_sha256)
    return row


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


SOURCE_PATTERNS = (
    "s0_dev/stability*.py", "s0_dev/precision_v2.py", "s0_dev/hold_metrics.py",
    "s0_data/agent_synth/online.py", "s0_data/agent_synth/core/*.py", "web/session.py",
    "web/composer.py", "s0_bridge/agent_api/governor.py", "s0_bridge/agent_api/motion_preview.py",
    "s0_bridge/agent_api/global_feedback.py", "s0_bridge/runtime/b2_s0_adapter.py",
    "s0_bridge/runtime/route_a_adapter.py", "s0_bridge/runtime/route_b_adapter.py",
    "s0_bridge/runtime/sparse5_policy.py", "s0_bridge/runtime/math_utils.py",
    "s0_data/agent_synth/dsl.py", "s0_assets/unitree_g1/motion_prior.json",
    "s0_assets/hands.py", "s0_assets/registry.py", "web/hand_adapter.py",
    "s0_assets/hands/dex3_1/**/*.yaml", "s0_assets/hands/dex3_1/**/*.xml",
    "s0_bridge/sim2sim/control.py", "s0_bridge/sim2sim/runner.py", "s0_bridge/sim2sim/suite_dex_baseline.py",
    "harness/task_suites.py", "harness/env_adapter.py", "s0_assets/unitree_g1_plus/*.yaml", "s0_assets/unitree_g1_plus/mjcf/*.xml",
)


def source_hashes(root: Path | None = None, extra_patterns: tuple[str, ...] = ()) -> dict[str, str]:
    base = Path(__file__).resolve().parents[1] if root is None else Path(root)
    return {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for pattern in (*SOURCE_PATTERNS, *extra_patterns)
        for p in sorted(base.glob(pattern))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--neck", choices=("neutral_pd", "sweep"), default="neutral_pd")
    parser.add_argument("--reference", choices=("baseline", "flow", "flow_odom", "flow_palm", "flow_palm_v4"), default="baseline")
    parser.add_argument("--route-a-arm", default=None, help="Route A arm preset (A0, A0+, A1, A2, A3, A4, ...)")
    parser.add_argument("--b2-adapter-json", default=None, help="Serialized B2S0AdapterConfig JSON")
    parser.add_argument("--policy-loc-mode", help="Localization feed for Route B policies")
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--fixed", type=Path, help="Directory of recorded post-governor NPZ windows")
    parser.add_argument("--limits", type=Path, help="Frozen event thresholds, required for final/transfer")
    parser.add_argument("--mass", type=float, choices=(.5, 1., 1.5), default=.5)
    args = parser.parse_args()
    if args.fixed and (args.reference != "baseline" or args.route_a_arm or args.b2_adapter_json or args.policy_loc_mode):
        parser.error("Fixed replay bypasses reference generation")
    if args.split in ACCEPTANCE_SPLITS and (not args.limits or args.mass != .5 or args.fixed):
        parser.error("Final/transfer require limits and standard closed-loop conditions")
    limits = load_limits(args.limits, split=args.split) if args.limits else None
    cases = build_manifest(args.split)
    if args.mass != .5:
        for case in cases:
            case["kg"] = [args.mass if kg else 0. for kg in case["kg"]]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    traces = out/"traces" if args.traces else None
    if traces:
        traces.mkdir()
    policy_path = args.policy.resolve(strict=True)
    adapter_cfg = None
    if args.route_a_arm or args.b2_adapter_json or args.policy_loc_mode:
        from s0_bridge.runtime.route_b_adapter import resolve_eval_adapter

        adapter_cfg = resolve_eval_adapter(
            route_a_arm=args.route_a_arm,
            policy_loc_mode=args.policy_loc_mode,
            policy_yaml=policy_path,
            reference_mode=args.reference,
            b2_adapter_json=args.b2_adapter_json,
        )
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig

    if adapter_cfg and Path(adapter_cfg.policy_yaml).resolve() != policy_path:
        parser.error("Adapter policy conflicts with --policy")
    if args.split in ACCEPTANCE_SPLITS:
        if getattr(adapter_cfg, "deployable_b2_loc", True) is not True:
            parser.error("Final/transfer require deployable localization")
        if Sparse5PolicyConfig.from_yaml(policy_path).global_err == "anchor" and not getattr(adapter_cfg, "policy_loc_mode", None):
            parser.error("Specify the global policy localization mode explicitly")
    eff_ref = adapter_cfg.reference_mode if adapter_cfg is not None else args.reference
    options = dict(
        policy_yaml=policy_path,
        robot="unitree_g1_plus",
        neck_mode=args.neck,
        reference_mode="baseline",
        feedback_mode="b2",
        governor_drift_feedback=False,
        neck_rotation_only=True,
        pd_source="robot",
        effort_source="robot",
    )
    if eff_ref != "baseline":
        options["non_strict_flow_ref"] = eff_ref
    if adapter_cfg is not None and getattr(adapter_cfg, "global_feedback", None) is not None:
        options["global_feedback_config"] = adapter_cfg.global_feedback
    if getattr(adapter_cfg, "policy_loc_mode", None) is not None:
        options.update(policy_loc_mode=adapter_cfg.policy_loc_mode,
                       policy_loc_sensor_config=adapter_cfg.policy_loc_sensor_config)
    source = source_hashes()
    header = dict(schema="s0.stability.v5", split=args.split, manifest_sha256=digest(cases),
                  mode="fixed" if args.fixed else "end_to_end", neck=args.neck, feedback="b2",
                  reference=eff_ref, release_mode="legacy",
                  strict_b2_contract=False, route_a_arm=args.route_a_arm,
                  adapter_manifest=adapter_cfg.manifest_metadata() if adapter_cfg is not None else None,
                  policy=str(args.policy), versions=[platform.python_version(), mj.__version__, ort.__version__,
                                                     np.__version__], sources=source, limits=limits)
    _save(out/"manifest.json", {**header, "cases": cases})
    start = time.monotonic()
    evaluate = partial(_evaluate, traces=traces, fixed=args.fixed)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start, initargs=(options,),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        with (out/"episodes.jsonl").open("x") as store:
            for row in pool.map(evaluate, cases):
                if limits is not None:
                    row["failed"] = failures(row, limits)
                print(json.dumps(row, allow_nan=False), file=store, flush=True)
                rows.append(row)
                if len(rows) % 16 == 0:
                    print(f"{len(rows)}/{len(cases)} in {time.monotonic()-start:.1f}s", flush=True)
    if len({(r["yaml"], r["onnx"]) for r in rows}) != 1:
        raise ValueError("Mixed policy identities")
    summary = dict(**header, onnx=rows[0]["onnx"], yaml=rows[0]["yaml"], wall_s=time.monotonic()-start,
                   episodes_sha256=digest(rows), n=len(rows), completed=sum(r["status"] == "completed" for r in rows),
                   passed=sum(not r["failed"] for r in rows) if limits is not None else None)
    _save(out/"result.json", summary)
    print(out, summary["completed"], summary["passed"], round(summary["wall_s"], 1))


if __name__ == "__main__":
    main()
