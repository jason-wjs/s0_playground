"""Precision-Mini, a frozen 50 Hz WebSimSession benchmark for G1+ and Dex3.

Only the command's original ground frame O defines success. Implicit hand
targets (free arms, including B-Hold resume) use the initial compilation.
All distances on disk are mm unless a field explicitly says otherwise.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from s0_data.agent_synth.online import (
    CommandRejectedError,
    ObsFrameO,
    quat_angle_rad,
    resolve_palm_orientation,
    yaw_from_quat_wxyz,
)
from s0_dev.hold_metrics import HZ, _finite, _GovernorProbe

PRECISION_FAMILIES = (
    "static_reach_low_high",
    "walk_stop_turn",
    "mirror_sidestep",
    "loaded_crouch_resume",
    "sustained_wrench_interact",
    "interrupt_wait_resume",
)
STATIC, WALK, MIRROR, RESUME, WRENCH, INTERRUPT = PRECISION_FAMILIES
P1_DYNAMIC_FAMILIES = (WALK, MIRROR, RESUME, INTERRUPT)
SIDES = ("left", "right")
LOADED = "dex3_1_load05kg"


@dataclass(frozen=True)
class PrecisionCase:
    case_id: str
    family: str
    split: str
    seed: int
    command: dict
    condition: str = "dex3_1"
    setup: dict | None = None
    setup_hold_ticks: int = 0
    pair_id: str | None = None
    wrench_xy_N: tuple[float, float] = (0.0, 0.0)
    wrench_ticks: int = 0
    interrupt_ticks: int = 0
    idle_ticks: int = 0
    post_ticks: int = 150
    variant: str | None = None

    @property
    def active(self):
        hands = self.command.get("hands")
        return [i for i, side in enumerate(SIDES, 2) if not hands or side in hands]


def _hand(pos, orientation="inward", frame="O"):
    return {
        "frame": frame,
        "grip": "power" if frame == "pelvis" else "open",
        "waypoints": [{"pos": pos, "orientation": orientation}],
    }


def _nominal(command):
    """Compiler includes t=0, so an unstretched command executes duration + wait + 1 ticks."""
    return round(HZ * command["duration_s"]) + round(HZ * command["wait_s"]) + 1


def build_cases(split: str) -> list[PrecisionCase]:
    """Sample independently per case, sharing only the mirror pair's geometry."""
    if split not in ("dev", "sealed", "sealed_v2"):
        raise ValueError(split)
    n, namespace = {"dev": (6, 10000), "sealed": (20, 20000), "sealed_v2": (20, 30000)}[split]
    cases = []
    for j, family in enumerate(PRECISION_FAMILIES):
        for i in range(n):
            seed = namespace + j * 100 + i
            rng = random.Random(seed - i % 2 if family == MIRROR else seed)

            def sample(lo, hi, rng=rng):
                return round(rng.uniform(lo, hi), 6)

            sign = 1 if i % 2 == 0 else -1
            side = SIDES[i % 2]
            options = {}
            if family in (STATIC, RESUME) and i % 2:
                options["condition"] = LOADED
            cmd = {"duration_s": 1.5, "wait_s": 0.2}
            if family == STATIC:
                side = SIDES[(i // 2) % 2]
                sign = 1 if side == "left" else -1
                low = i < n // 2
                height = sample(0.56, 0.63) if low else sample(0.76, 0.79)
                pitch = sample(25, 29) if low else sample(12, 22)
                if low:
                    pos = [sample(0.24, 0.29), sign * sample(0.21, 0.26), sample(0.36, 0.46)]
                    ori = {"normal": [0, -sign, 0], "fingers": [0.60, 0, -0.80]}
                else:
                    pos = [sample(0.36, 0.43), sign * sample(0.17, 0.24), sample(0.95, 1.10)]
                    ori = "inward"
                cmd.update(pelvis_z=height, torso_rpy_deg=[0, pitch, 0], hands={side: _hand(pos, ori)})
            elif family in (WALK, INTERRUPT):
                distance = sample(0.35, 0.85)
                angle = sample(-0.45, 0.45) if i % 3 else 0
                x, y = [round(distance * f(angle), 6) for f in (math.cos, math.sin)]
                turn = sample(-45, 45)
                cmd.update(duration_s=2.0, pelvis_z=0.76, base_move={"target_xy": [x, y], "turn_deg": turn})
                if family == INTERRUPT or i % 3:
                    cmd["hands"] = {
                        side: _hand([round(x + 0.26, 6), round(y + sign * 0.18, 6), sample(0.87, 0.97)])
                    }
                if family == INTERRUPT:
                    options.update(interrupt_ticks=_nominal(cmd) // 2, idle_ticks=250)
            elif family == MIRROR:
                y, x, width = sample(0.55, 1.05), sample(0.32, 0.38), sample(0.13, 0.17)
                carry = {s: _hand([x, w, 0.14], frame="pelvis") for s, w in zip(SIDES, (width, -width))}
                options.update(
                    setup={"duration_s": 1.5, "wait_s": 0.2, "hands": deepcopy(carry)},
                    pair_id=f"{split}_pair_{i // 2:02d}",
                )
                cmd.update(duration_s=2.5, hands=carry, base_move={"target_xy": [0, sign * y], "turn_deg": 0})
            elif family == RESUME:
                x, y, z = sample(0.34, 0.40), sample(0.17, 0.23), sample(0.81, 0.88)
                options.update(
                    setup={
                        "duration_s": 1.5,
                        "wait_s": 0.2,
                        "pelvis_z": sample(0.64, 0.72),
                        "torso_rpy_deg": [0, sample(22, 26), 0],
                        "hands": {"left": _hand([x, y, z]), "right": _hand([x, -y, z])},
                    },
                    setup_hold_ticks=200,
                )
                cmd.update(
                    duration_s=0.8,
                    pelvis_z=0.76,
                    torso_rpy_deg=[0, 5, 0],
                    base_move={"target_xy": [sample(-0.22, -0.12), sample(-0.05, 0.05)], "turn_deg": 0},
                )
            elif family == WRENCH:
                x, y, z = sample(0.32, 0.40), sample(0.17, 0.23), sample(0.82, 0.97)
                cmd["hands"] = {side: _hand([x, sign * y, z])}
                if i % 2:
                    cmd["hands"]["left"] = _hand([x, y, z])
                force = (5.0, 10.0, 15.0)[i % 3]
                options.update(
                    wrench_xy_N=(-force, 0.0) if i % 2 else (0.0, force), wrench_ticks=100, post_ticks=50
                )
            cases.append(PrecisionCase(f"{split}_{family}_{i:02d}", family, split, seed, cmd, **options))
    return cases


def manifest_sha256(cases):
    canonical = json.dumps(
        [asdict(case) for case in cases], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class _PrecisionGovernorWrapper(_GovernorProbe):
    """Reuse B-Hold's upstream slew / reach probe without changing the governor."""

    def __init__(self, governor, feedback="b0", record_traces=False):
        if feedback not in ("b0", "b2"):
            raise ValueError(feedback)
        super().__init__(governor)
        self.feedback = feedback
        self.record_traces = record_traces
        self.raw_ref_W = []
        self.governed_ref_W = []
        self.lookahead_xy_mm = []
        self._future_xy = None

    def reset(self, initial_keypoints, *, now_s=None):
        # WebSimSession resets the governor again after the 25 settling ticks.
        # Keep the selected feedback during those ticks, but exclude their telemetry.
        self.raw_ref_W.clear()
        self.governed_ref_W.clear()
        self.lookahead_xy_mm.clear()
        self._future_xy = None
        self.clip_mm = self.reach_clip_mm = self.slew_mm = self.hw_peak_clip_mm = 0.0
        for by_phase in (self.reach_clip_by_phase, self.slew_by_phase):
            by_phase.update(dict.fromkeys(by_phase, 0.0))
        self.ticks = 0
        self.timeout_tick = None
        return self.governor.reset(initial_keypoints, now_s=now_s)

    def ingest(self, frame, *, now_s):
        if self.record_traces:
            self.raw_ref_W.append(frame.keypoints.copy())
            window = frame.future_keypoints
            self._future_xy = None if window is None else window[-1, 0, :2].copy()
        super().ingest(frame, now_s=now_s)

    def step(self, sim_pelvis_xy, *, now_s):
        result = super().step(sim_pelvis_xy if self.feedback == "b0" else None, now_s=now_s)
        self.ticks += 1
        if self.governor.timed_out and self.timeout_tick is None:
            self.timeout_tick = self.ticks
        if self.record_traces:
            self.governed_ref_W.append(result[0].copy())
            if self._future_xy is not None:
                self.lookahead_xy_mm.append(float(np.linalg.norm(result[-1, 0, :2] - self._future_xy) * 1000))
        return result


def _mm(delta):
    return float(np.linalg.norm(delta, axis=-1).max() * 1000)


def _yaw(pose):
    return yaw_from_quat_wxyz(pose[0, 3:])


def _arrival(target, actual, active):
    """Both poses contain palms (not wrists) in the same fixed coordinate system."""
    translation = actual[0, :3] - target[0, :3]
    yaw_error = _yaw(actual) - _yaw(target)
    yaw_frame = ObsFrameO(np.zeros(3), yaw_error)
    rotated = yaw_frame.O_to_world_vec(target[active, :3] - target[0, :3])
    delta = actual[active, :3] - target[active, :3]
    return {
        "world_palm_err_mm": _mm(delta),
        "world_palm_ori_deg": float(np.degrees(quat_angle_rad(target[active, 3:], actual[active, 3:])).max()),
        "world_pelvis_err_mm": _mm(translation),
        "world_pelvis_yaw_deg": abs((math.degrees(yaw_error) + 180) % 360 - 180),
        "pelvis_trans_only_palm_err_mm": _mm(delta - translation),
        "pelvis_local_palm_err_mm": _mm(actual[active, :3] - actual[0, :3] - rotated),
    }


def _target_in_frame(session, command, frame, end_pose):
    pose = session._palms(end_pose)
    move = command.get("base_move", {})
    xy = move.get("target_xy", [0, 0])
    yaw = frame.yaw_w + math.radians(move.get("turn_deg", 0))
    pelvis = ObsFrameO(frame.O_to_world_point([*xy, 0]), yaw)
    pose[0, :3] = [*pelvis.origin_w[:2], command.get("pelvis_z", session.sparse5_meas[0, 2])]
    pose[0, 3:] = pelvis.quat_wxyz
    for i, side in enumerate(SIDES, 2):
        hand = command.get("hands", {}).get(side)
        if hand and hand.get("waypoints"):
            wp = hand["waypoints"][-1]
            ref = frame if hand["frame"] == "O" else pelvis
            pose[i, :3] = ref.O_to_world_point(wp["pos"])
            if ref is pelvis:
                pose[i, 2] += pose[0, 2]
            pose[i, 3:] = ref.O_to_world_quat(resolve_palm_orientation(wp["orientation"], side))
    return pose


def _target(session, command):
    """Resolve explicit DSL goals independently in TRUE world frame. Freeze implicit endpoints at issue."""
    frame_ctrl, traj, _ = session._compile(command)
    raw_end = np.column_stack((traj.sparse5_pos_W[-1], traj.sparse5_quat_W[-1]))
    if session.feedback_mode == "b2":
        frame = session._judge_frame()
        session._anchor_judge(frame_ctrl, frame)
        end_pose = session.judge_reference(raw_end)
        return frame, _target_in_frame(session, command, frame, end_pose)
    return frame_ctrl, _target_in_frame(session, command, frame_ctrl, raw_end)


def _control_target(session, command):
    """Permitted B2 control-frame target (never uses physical `_judge_frame()`)."""
    frame_ctrl, traj, _ = session._compile(command)
    raw_end = np.column_stack((traj.sparse5_pos_W[-1], traj.sparse5_quat_W[-1]))
    return frame_ctrl, _target_in_frame(session, command, frame_ctrl, raw_end)


def _completion(command, target, frame):
    """Re-express the original W goal in a fresh O to avoid stale observations."""
    cmd = deepcopy(command)
    cmd["base_move"] = {
        "target_xy": frame.world_to_O_point(target[0, :3])[:2].tolist(),
        "turn_deg": (math.degrees(_yaw(target) - frame.yaw_w) + 180) % 360 - 180,
    }
    for i, side in enumerate(SIDES, 2):
        if side in cmd.get("hands", {}):
            pos, quat = frame.world_to_O_pose(target[i, :3], target[i, 3:])
            cmd["hands"][side] = _hand(pos.tolist(), quat.tolist())
    return cmd


def _measured(session, index):
    f = session.frames[index]
    return session._palms(np.column_stack((f["sparse5_meas_pos"], f["sparse5_meas_quat"])))


def _drift(poses, active):
    xyz = np.asarray(poses)[:, :, :3]
    # Continuous stance-interval horizontal slip: reset anchor at each touchdown so airborne steps do not count.
    stance = xyz[:, 4:, 2] <= 0.12
    max_slip_m = 0.0
    for foot_idx in range(2):
        anchor_xy = None
        for t in range(len(xyz)):
            if stance[t, foot_idx]:
                xy = xyz[t, 4 + foot_idx, :2]
                if anchor_xy is None:
                    anchor_xy = xy
                else:
                    disp = float(np.linalg.norm(xy - anchor_xy))
                    if disp > max_slip_m:
                        max_slip_m = disp
            else:
                anchor_xy = None
    return {
        "drift_palm_mm": _mm(xyz[:, active] - xyz[0, active]),
        "drift_foot_mm": _mm(xyz[:, 4:] - xyz[0, 4:]),
        "stance_foot_slip_xy_mm": max_slip_m * 1000.0,
        "tail_palm_p2p_mm": float(np.ptp(xyz[-HZ:, active], axis=0).max() * 1000),
    }


def _pose_O(frame, pose):
    pos, quat = frame.world_to_O_pose(pose[:, :3], pose[:, 3:])
    return {
        name: [*pos[i].tolist(), *quat[i].tolist()]
        for i, name in ((0, "pelvis"), (2, "left_palm"), (3, "right_palm"))
    }


def _trace_O(frame, seq):
    """Per-tick pelvis/palm positions in the fixed issue frame O (metres, rounded to 0.1 mm)."""
    out = {"pelvis": [], "left_palm": [], "right_palm": []}
    for pose in seq:
        pos, _ = frame.world_to_O_pose(pose[:, :3], pose[:, 3:])
        for i, name in ((0, "pelvis"), (2, "left_palm"), (3, "right_palm")):
            out[name].append([round(float(x), 4) for x in pos[i]])
    return out


def _layers(session, probe, frame, target, active, start, end):
    """Poses are xyz metres + wxyz in the issue frame. Include k=W, where B0 acts."""
    compiled = np.array([session._palms(p) for p in probe.raw_ref_W[start:end]])
    governed = np.array([session._palms(p) for p in probe.governed_ref_W[start:end]])
    measured = np.array([_measured(session, i) for i in range(start, end)])

    def tracking(ref, obs):
        result = _arrival(ref[-1], obs[-1], active)
        for part, indices in (("palm", active), ("pelvis", [0])):
            error = np.linalg.norm(obs[:, indices, :3] - ref[:, indices, :3], axis=-1) * 1000
            result[f"{part}_rms_mm"] = float(np.sqrt(np.mean(error**2)))
            result[f"{part}_peak_mm"] = float(error.max())
        return result

    return {
        "requested": _pose_O(frame, target),
        "compiled": _pose_O(frame, compiled[-1]),
        "governed": _pose_O(frame, governed[-1]),
        "measured": _pose_O(frame, measured[-1]),
        "requested_vs_compiled": _arrival(target, compiled[-1], active),
        "compiled_vs_governed": tracking(compiled, governed),
        "governed_vs_measured": tracking(governed, measured),
        "requested_vs_measured": _arrival(target, measured[-1], active),
        "lookahead_pelvis_xy_peak_mm": max(probe.lookahead_xy_mm[start:end]),
        "per_tick": {
            "ticks": int(end - start),
            "compiled_O": _trace_O(frame, compiled),
            "governed_O": _trace_O(frame, governed),
            "measured_O": _trace_O(frame, measured),
            "lookahead_pelvis_xy_mm": [round(float(v), 3) for v in probe.lookahead_xy_mm[start:end]],
        },
    }


def _offline_ik_ref(session, raw_ref_W):
    """Solve a kinematically feasible G1+ body reference via DLS IK (aux neck locked at 0)."""
    import mujoco as mj

    m = session.model
    d = mj.MjData(m)
    b = session.body
    bids = session.bids
    n_body = len(b.q)
    # Free base (6) + body joints (29) only; auxiliary neck/finger DOFs stay untouched.
    dof_cols = np.concatenate((np.arange(6, dtype=int), np.asarray(b.v, dtype=int)))
    q_idx = np.asarray(b.q, dtype=int)
    lo = m.jnt_range[session.world.body_joint_ids, 0]
    hi = m.jnt_range[session.world.body_joint_ids, 1]
    q_def = np.asarray(session.spec.default_joint_pos_list(), dtype=float)
    d.qpos[:] = session.data.qpos
    d.qvel[:] = 0.0
    d.qpos[:7] = raw_ref_W[0, 0]
    d.qpos[q_idx] = q_def
    if len(b.aux_q):
        d.qpos[b.aux_q] = 0.0
    weights = np.array(
        [1.0, 1.0, 4.0, 0.3, 0.3, 0.3, 0.4, 0.4, 0.4, 1.5, 1.5, 1.5]
        + [4.0, 4.0, 4.0, 2.2, 2.2, 2.2] * 2
        + [7.0, 7.0, 7.0, 1.5, 1.5, 1.5] * 2
        + [1.0, 1.0, 0.0],
        dtype=float,
    )
    jac_full = np.zeros((39, m.nv))
    err = np.zeros(39)
    damp = np.eye(6 + n_body) * (0.03**2)
    ik_ref = np.empty_like(raw_ref_W, dtype=np.float32)
    peak_wrist_m = 0.0
    for t, tgt in enumerate(raw_ref_W.astype(float)):
        for _ in range(8):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for j, bid in enumerate(bids):
                k = j * 6
                mj.mj_jacBody(m, d, jac_full[k : k + 3], jac_full[k + 3 : k + 6], bid)
                err[k : k + 3] = tgt[j, :3] - d.xpos[bid]
                loc = err[k + 3 : k + 6]
                mj.mju_subQuat(loc, tgt[j, 3:], d.xquat[bid])
                loc[:] = d.xmat[bid].reshape(3, 3) @ loc
            mj.mj_jacSubtreeCom(m, d, jac_full[-3:], 1)
            err[-3:-1] = tgt[4:, :2].mean(0) - d.subtree_com[1, :2]
            jac_full[-1] = 0.0
            J = jac_full[:, dof_cols]
            A = weights[:, None] * J
            delta = np.linalg.solve(A.T @ A + damp, A.T @ (weights * err))
            full_delta = np.zeros(m.nv)
            full_delta[dof_cols] = delta
            mj.mj_integratePos(m, d.qpos, full_delta, min(1.0, 0.14 / max(1e-8, np.abs(delta).max())))
            d.qpos[q_idx] = np.clip(d.qpos[q_idx], lo, hi)
            if len(b.aux_q):
                d.qpos[b.aux_q] = 0.0
            if np.max(np.abs(delta)) < 1e-4:
                break
        mj.mj_kinematics(m, d)
        ik_ref[t, :, :3] = d.xpos[bids]
        ik_ref[t, :, 3:] = d.xquat[bids]
        peak_wrist_m = max(peak_wrist_m, float(np.linalg.norm(d.xpos[bids[2:4]] - tgt[2:4, :3], axis=-1).max()))
    return ik_ref, peak_wrist_m * 1000.0


def _run_offline_ik_comparison(session, case, raw_ref_W, target, feedback, segments=None):
    """Replay the frozen policy against the offline IK-projected reference from the exact same start.

    ``segments`` preserves command boundaries as half-open ``(lo, hi)`` slices relative to ``raw_ref_W``
    so lookahead never leaks future commands across sequential command boundaries (e.g. ``seq_rise_then_back``).
    """
    if not len(raw_ref_W):
        return None
    ik_ref, ik_wrist_res_mm = _offline_ik_ref(session, np.asarray(raw_ref_W, dtype=np.float32))
    seg_bounds = list(segments) if segments else [(0, len(ik_ref))]
    probe = _PrecisionGovernorWrapper(session.governor, feedback, False)
    session.governor = probe
    active = case.active
    wrists = [session.bids[i] for i in active]
    try:
        session._reset(case.seed)
        if case.condition == LOADED:
            session.data.xfrc_applied[wrists, 2] = -0.5 * 9.81 / len(wrists)
        if case.setup:
            _execute(session, case.setup)
            _idle(session, case.setup_hold_ticks)
        if case.interrupt_ticks:
            _execute(session, case.command, case.interrupt_ticks)
            _idle(session, case.idle_ticks)
        W = probe.governor.W
        for seg_lo, seg_hi in seg_bounds:
            for t in range(seg_lo, seg_hi):
                idx = np.minimum(np.arange(t, t + W + 1), seg_hi - 1)
                session._tick(ik_ref[idx])
                _check(session)
        arrived = session._palms(session.sparse5_meas)
        out = _arrival(target, arrived, active)
        out["ik_projection_wrist_residual_mm"] = round(float(ik_wrist_res_mm), 3)
        out["status"] = "completed"
        return out
    except (_Stopped, CommandRejectedError) as exc:
        return {"status": str(exc), "ik_projection_wrist_residual_mm": round(float(ik_wrist_res_mm), 3)}
    finally:
        session.data.xfrc_applied[:] = 0
        probe.restore()
        session.governor = probe.governor


class _Stopped(Exception):
    pass


def _check(session):
    if not _finite(session):
        raise _Stopped("non_finite")
    if session.fell:
        raise _Stopped("fell")


def _idle(session, ticks):
    for _ in range(ticks):
        session._idle()
        _check(session)


def _execute(session, command, limit=None):
    receipt = session._execute(command, None, "manual", False, False, max_steps=limit)
    _check(session)
    if receipt["status"] == "rejected":
        raise CommandRejectedError(receipt["reason"], receipt["message"])
    if limit is not None and receipt["status"] == "cancelled" and receipt["steps_executed"] == limit:
        return
    if receipt["status"] != "ok":
        raise RuntimeError(receipt)


def _trial(session, case, probe, row):
    active = case.active
    wrists = [session.bids[i] for i in active]
    force = session.data.xfrc_applied
    _check(session)
    if case.condition == LOADED:
        # Distribute the total 0.5 kg load evenly across active wrist(s).
        force[wrists, 2] = -0.5 * 9.81 / len(wrists)
    if case.setup:
        _execute(session, case.setup)
        probe.phase = "hold"
        _idle(session, case.setup_hold_ticks)
    probe.phase = "resume" if case.setup else "approach"
    cmd = case.command
    frame, target = _target(session, cmd)
    _, ctrl_target = _control_target(session, cmd) if session.feedback_mode == "b2" else (frame, target)
    row["frame_O"] = [frame.origin_w.tolist(), frame.yaw_w]
    row["target_O"] = _pose_O(frame, target)
    if case.interrupt_ticks:
        _execute(session, cmd, case.interrupt_ticks)
        _idle(session, case.idle_ticks)
        row.update(
            idle_ticks=session.idle_ticks,
            idle_palm_drift_mm=session.idle_palm_drift_m * 1000,
            idle_pelvis_drift_mm=session.idle_pelvis_drift_m * 1000,
            idle_grip_drop=session.idle_grip_drop,
        )
        # Replan strictly in the permitted B2 control frame (zero simulator truth leakage)
        cmd = _completion(cmd, ctrl_target, session._start().obs_frame)
        probe.phase = "resume"

    start = len(session.frames)
    segments = []
    try:
        if case.variant == "seq_rise_then_back":
            _execute(session, {k: v for k, v in cmd.items() if k != "base_move"})
            mid = len(session.frames)
            segments.append((0, mid - start))
            cmd = _completion(cmd, ctrl_target, session._start().obs_frame)
            _execute(session, cmd)
            segments.append((mid - start, len(session.frames) - start))
        else:
            _execute(session, cmd)
            segments.append((0, len(session.frames) - start))
    finally:
        end = len(session.frames)
        row["executed_ticks"] = end - start
        row["duration_stretch_ratio"] = (end - start) / row["nominal_ticks"]

    arrived = session._palms(session.sparse5_meas)
    row.update(_arrival(target, arrived, active))
    row["measured_O"] = _pose_O(frame, arrived)
    if probe.record_traces:
        row["layers"] = _layers(session, probe, frame, target, active, start, end)
    probe.phase = "hold"
    if case.wrench_ticks:
        # Distribute total horizontal wrench evenly across active wrist(s).
        force[wrists, :2] = np.asarray(case.wrench_xy_N, dtype=float) / len(wrists)
        _idle(session, case.wrench_ticks)
        force[wrists, :2] = 0
    _idle(session, case.post_ticks)
    # Score a fresh command (or the final restart) at its physical deadline.
    # Keep the legacy actual-arrival metrics above for direct comparison.
    requested = row["nominal_ticks"] - len(segments)
    row["requested_ticks"] = requested
    samples = {"deadline": min(start + requested, end) - 1}
    for seconds in (1, 2, 3):
        if seconds * HZ <= case.post_ticks:
            samples[f"post_{seconds}s"] = end + case.wrench_ticks + seconds * HZ - 1
    row["timepoints"] = {}
    for label, tick in samples.items():
        at = _arrival(target, _measured(session, tick), active)
        at["tick"] = tick + 1
        row["timepoints"][label] = at

    # Exact per-frame sustained-3s precision evaluation (Route B P1 primary metric)
    def _sustained_window_stats(t0: int, n_ticks: int, pos_mm_tol: float = 15.0, ori_deg_tol: float = 8.0):
        t0 = max(0, min(t0, len(session.frames) - 1))
        t1 = min(len(session.frames), t0 + n_ticks)
        if t1 <= t0:
            return {
                "ticks": 0,
                "start_ok": False,
                "in_tol_frac": 0.0,
                "max_consec_oob_ticks": n_ticks,
                "max_consec_oob_ms": float(n_ticks * 1000.0 / HZ),
                "ok": False,
            }
        in_tol = []
        for idx in range(t0, t1):
            at_f = _arrival(target, _measured(session, idx), active)
            in_tol.append(at_f["world_palm_err_mm"] <= pos_mm_tol and at_f["world_palm_ori_deg"] <= ori_deg_tol)
        max_oob = 0
        cur_oob = 0
        for ok_f in in_tol:
            if ok_f:
                cur_oob = 0
            else:
                cur_oob += 1
                if cur_oob > max_oob:
                    max_oob = cur_oob
        frac = float(sum(in_tol)) / float(len(in_tol))
        start_ok = bool(in_tol[0])
        full_window = len(in_tol) >= n_ticks
        passed_w = bool(full_window and start_ok and frac >= 0.95 and max_oob <= 5)
        return {
            "ticks": len(in_tol),
            "start_ok": start_ok,
            "in_tol_frac": round(frac, 6),
            "max_consec_oob_ticks": int(max_oob),
            "max_consec_oob_ms": round(float(max_oob * 1000.0 / HZ), 2),
            "ok": passed_w,
        }

    dl_at = row["timepoints"]["deadline"]
    row["deadline_palm_err_mm"] = dl_at["world_palm_err_mm"]
    row["deadline_palm_ori_deg"] = dl_at["world_palm_ori_deg"]
    row["deadline_pelvis_err_mm"] = dl_at["world_pelvis_err_mm"]
    win_ticks = min(3 * HZ, case.post_ticks)
    if case.wrench_ticks == 0 and win_ticks == 3 * HZ:
        dl_tick = min(start + requested, end) - 1
        arr_tick = end - 1
        dl_s = _sustained_window_stats(dl_tick, 3 * HZ)
        arr_s = _sustained_window_stats(arr_tick, 3 * HZ)
        row["sustained_3s_deadline_frac"] = dl_s["in_tol_frac"]
        row["sustained_3s_deadline_max_oob_ms"] = dl_s["max_consec_oob_ms"]
        row["sustained_3s_deadline_window_ok"] = dl_s["ok"]
        row["sustained_3s_arrival_frac"] = arr_s["in_tol_frac"]
        row["sustained_3s_arrival_max_oob_ms"] = arr_s["max_consec_oob_ms"]
        row["sustained_3s_arrival_window_ok"] = arr_s["ok"]
    else:
        row["sustained_3s_deadline_frac"] = None
        row["sustained_3s_deadline_max_oob_ms"] = None
        row["sustained_3s_deadline_window_ok"] = False
        row["sustained_3s_arrival_frac"] = None
        row["sustained_3s_arrival_max_oob_ms"] = None
        row["sustained_3s_arrival_window_ok"] = False
    if case.family == RESUME:
        # Count from the first recovery tick, including any automatic slow-down.
        # The historical 1 s criterion checks both palms and the pelvis in position only.
        for label, tick in (("1s", start + HZ - 1), ("2s", start + 2 * HZ - 1), ("final", -1)):
            if tick >= len(session.frames):
                continue  # A short diagnostic hold cannot establish recovery at a later time.
            at = _arrival(target, _measured(session, tick), active)
            palm, pelvis = at["world_palm_err_mm"], at["world_pelvis_err_mm"]
            row[f"resume_{label}_world_palm_mm"] = palm
            row[f"resume_{label}_world_pelvis_mm"] = pelvis
            row[f"resume_{label}_ok"] = max(palm, pelvis) <= 25
        frames = session.frames[start:end]
        actual = np.array([f["sparse5_meas_quat"][1] for f in frames])
        reference = np.array([f["sparse5_ref_quat"][1] for f in frames])
        row["resume_peak_torso_error_deg"] = float(np.degrees(quat_angle_rad(actual, reference)).max())
    poses = [arrived] + [_measured(session, i) for i in range(end, len(session.frames))]
    row.update(_drift(poses, active))
    for tick in (HZ, 3 * HZ):
        if tick <= case.post_ticks:
            at_tick = poses[case.wrench_ticks + tick]
            row[f"post_{tick // HZ}s_palm_mm"] = _mm(at_tick[active, :3] - target[active, :3])
    if case.wrench_ticks:
        loaded = np.asarray(poses[: case.wrench_ticks + 1])
        post_1s = poses[case.wrench_ticks + HZ]
        row.update(
            wrench_peak_displacement_mm=_mm(loaded[:, active, :3] - arrived[active, :3]),
            wrench_recovery_residual_mm=_mm(post_1s[active, :3] - arrived[active, :3]),
            post_release_recovery_mm=_mm(post_1s[active, :3] - arrived[active, :3]),
            wrench_post_release_target_err_mm=row["post_1s_palm_mm"],
            wrench_stance_foot_slip_xy_mm=row["stance_foot_slip_xy_mm"],
        )
    return frame, target, start, end, segments


def _passed(row, mm, deg):
    return (
        row["status"] == "completed" and row["world_palm_err_mm"] <= mm and row["world_palm_ori_deg"] <= deg
    )


@contextmanager
def _c1_refinement(session, row):
    """Intercept exactly the target-order policy call made by WebSimSession._tick."""
    from s0_bridge.runtime.local_arm_residual import LocalArmResidualController

    controller = LocalArmResidualController(session.robot, dt=1 / HZ)
    policy = session.policy
    original = policy.step
    had_override = "step" in vars(policy)
    gates = []
    row["c1_max_delta_rad"] = 0.0

    def refined(q, qd, root_quat_wxyz, root_angvel_b, ref_kp, **kwargs):
        inputs = q, qd, root_quat_wxyz, root_angvel_b, ref_kp
        target, action = original(*inputs, **kwargs)
        corrected, diagnostics = controller.step(*inputs, target)
        gates.append(diagnostics["alpha"])
        row["c1_max_delta_rad"] = max(row["c1_max_delta_rad"], diagnostics["max_delta_rad"])
        return corrected, action

    policy.step = refined
    try:
        yield
    finally:
        if had_override:
            policy.step = original
        else:
            del policy.step
        row["c1_mean_gate"] = float(np.mean(gates)) if gates else 0.0


def _run_case(session, case, feedback="b0", record_traces=False, include_offline_ik=False, c1_residual=False):
    """Run on the paused session's owner thread and restore all instrumentation."""
    probe = _PrecisionGovernorWrapper(session.governor, feedback, record_traces)
    session.governor = probe
    nominal = _nominal(case.command) * (2 if case.variant == "seq_rise_then_back" else 1)
    row = dict(
        **asdict(case), feedback=feedback, nominal_ticks=nominal, executed_ticks=0, duration_stretch_ratio=0.0
    )
    trial_ctx = None
    try:
        session._reset(case.seed)
        with _c1_refinement(session, row) if c1_residual else nullcontext():
            trial_ctx = _trial(session, case, probe, row)
        row["status"] = "completed"
    except CommandRejectedError as exc:
        row.update(status="rejected", error=str(exc))
    except _Stopped as exc:
        row["status"] = str(exc)
    finally:
        session.data.xfrc_applied[:] = 0
        probe.restore()
        session.governor = probe.governor
    metrics = session._metrics()
    if include_offline_ik and record_traces and row["status"] == "completed" and trial_ctx is not None:
        _, target, start, end, segments = trial_ctx
        row["offline_ik_comparison"] = _run_offline_ik_comparison(
            session, case, probe.raw_ref_W[start:end], target, feedback, segments=segments
        )
    row.update(
        arrived_15mm_8deg=_passed(row, 15, 8),
        arrived_25mm_10deg=_passed(row, 25, 10),
        total_ticks=metrics["total_ticks"],
        torque_sat_pct=float(metrics["torque_sat_pct"]),
        self_coll_pct=float(metrics["self_coll_pct"]),
        governor_reach_clip_mm=probe.reach_clip_mm,
        governor_slew_mm=probe.slew_mm,
        timeout_tick=probe.timeout_tick,
    )
    safe_ok = bool(row["status"] == "completed" and float(row["self_coll_pct"]) == 0.0)
    row["p1_deadline_sustained_3s_ok"] = bool(safe_ok and row.get("sustained_3s_deadline_window_ok", False))
    row["p1_arrival_sustained_3s_ok"] = bool(safe_ok and row.get("sustained_3s_arrival_window_ok", False))
    return row


_QUANTILES = {
    "world_palm_p50_mm": ("world_palm_err_mm", 50),
    "world_palm_p90_mm": ("world_palm_err_mm", 90),
    "pelvis_local_palm_p90_mm": ("pelvis_local_palm_err_mm", 90),
    "world_pelvis_p50_mm": ("world_pelvis_err_mm", 50),
    "tail_palm_p2p_p90_mm": ("tail_palm_p2p_mm", 90),
}
_COUNTS = ("total", "completed", "fell", "rejected", "non_finite")
_REQUIRED = (
    "world_palm_err_mm",
    "world_palm_ori_deg",
    "world_pelvis_err_mm",
    "world_pelvis_yaw_deg",
    "pelvis_local_palm_err_mm",
    "pelvis_trans_only_palm_err_mm",
    "tail_palm_p2p_mm",
    "drift_palm_mm",
    "drift_foot_mm",
    "stance_foot_slip_xy_mm",
    "torque_sat_pct",
    "self_coll_pct",
    "nominal_ticks",
    "executed_ticks",
    "duration_stretch_ratio",
    "post_1s_palm_mm",
)


def _validate(row):
    required = list(_REQUIRED)
    # Archived v2 rows predate the second clock. Validate both clocks when recorded.
    if "timepoints" in row or "requested_ticks" in row:
        required.append("requested_ticks")
        points = row.get("timepoints", {})
        for seconds in range(min(3, row["post_ticks"] // HZ) + 1):
            label = f"post_{seconds}s" if seconds else "deadline"
            point = points.get(label, {})
            for key in ("tick", "world_palm_err_mm", "world_palm_ori_deg", "world_pelvis_err_mm"):
                if point.get(key) is None or not math.isfinite(point[key]):
                    raise ValueError(f"Missing or non-finite {label}.{key} on completed {row['family']}")
        if row["family"] == RESUME:
            required.extend(("resume_final_world_palm_mm", "resume_final_world_pelvis_mm",
                             "resume_peak_torso_error_deg"))
            if row["executed_ticks"] + row["post_ticks"] >= 2 * HZ:
                required.extend(("resume_2s_world_palm_mm", "resume_2s_world_pelvis_mm"))
    if row["family"] != WRENCH:
        required.append("post_3s_palm_mm")
    if row["family"] == RESUME:
        required.extend(("resume_1s_world_palm_mm", "resume_1s_world_pelvis_mm"))
    if row["family"] == WRENCH:
        required.extend(
            (
                "wrench_peak_displacement_mm",
                "wrench_recovery_residual_mm",
                "post_release_recovery_mm",
                "wrench_post_release_target_err_mm",
                "wrench_stance_foot_slip_xy_mm",
            )
        )
    if row["family"] == INTERRUPT:
        required.extend(("idle_pelvis_drift_mm", "idle_palm_drift_mm", "idle_ticks"))
    for key in required:
        if row.get(key) is None or not math.isfinite(row[key]):
            raise ValueError(f"Missing or non-finite {key} on completed {row['family']}")


def _mirror(rows):
    """Reflect O-Y and swap hands for each exact pair before averaging max residuals."""
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair_id"], []).append(row)
    residuals = []
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        a, b = pair
        palms = ("left_palm", "right_palm")
        left = np.array([a["measured_O"][k][:3] for k in palms])
        right = np.array([b["measured_O"][k][:3] for k in reversed(palms)])
        delta = _mm(left - right * [1, -1, 1])
        if not math.isfinite(delta):
            raise ValueError("Non-finite mirror residual")
        for row in pair:
            row["mirror_asymmetry_mm"] = delta
        residuals.append(delta)
    return {
        "mirror_asymmetry_mm": float(np.mean(residuals)) if residuals else None,
        "completed_pairs": len(residuals),
    }


def _row_deadline_palm_mm(row):
    val = row.get("deadline_palm_err_mm")
    if val is not None:
        return val
    return row.get("timepoints", {}).get("deadline", {}).get("world_palm_err_mm")


def _family_summary(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    for row in completed:
        _validate(row)
    result = {s: sum(r["status"] == s for r in rows) for s in _COUNTS[1:]}
    result["total"] = len(rows)
    for mm, deg in ((15, 8), (25, 10)):
        result[f"arrived_{mm}mm_{deg}deg_pct"] = 100 * sum(_passed(r, mm, deg) for r in rows) / len(rows)
    has_p1 = [r for r in rows if "p1_deadline_sustained_3s_ok" in r]
    result["p1_sustained_coverage_n"] = len(has_p1)
    if len(has_p1) == len(rows):
        result["p1_deadline_sustained_3s_count"] = int(sum(bool(r["p1_deadline_sustained_3s_ok"]) for r in rows))
        result["p1_deadline_sustained_3s_pct"] = 100.0 * result["p1_deadline_sustained_3s_count"] / len(rows)
        result["p1_arrival_sustained_3s_count"] = int(sum(bool(r["p1_arrival_sustained_3s_ok"]) for r in rows))
        result["p1_arrival_sustained_3s_pct"] = 100.0 * result["p1_arrival_sustained_3s_count"] / len(rows)
    else:
        result["p1_deadline_sustained_3s_count"] = None
        result["p1_deadline_sustained_3s_pct"] = None
        result["p1_arrival_sustained_3s_count"] = None
        result["p1_arrival_sustained_3s_pct"] = None
    for key, (field, percentile) in _QUANTILES.items():
        result[key] = float(np.percentile([r[field] for r in completed], percentile)) if completed else None
    result["world_pelvis_p90_mm"] = (
        float(np.percentile([r["world_pelvis_err_mm"] for r in completed], 90)) if completed else None
    )
    dl_vals = [v for r in completed if (v := _row_deadline_palm_mm(r)) is not None]
    if dl_vals:
        result["deadline_palm_p90_mm"] = float(np.percentile(dl_vals, 90))
    p3_vals = [r["post_3s_palm_mm"] for r in completed if r.get("post_3s_palm_mm") is not None]
    if p3_vals:
        result["post_3s_palm_p90_mm"] = float(np.percentile(p3_vals, 90))
    if rows[0]["family"] == MIRROR:
        result.update(_mirror(completed))
    return result


def _group(families):
    """Pool counts, macro-average rates and quantiles. Never drop an empty family."""
    if not families:
        return None
    result = {k: sum(f[k] for f in families) for k in _COUNTS}
    for key in ("arrived_15mm_8deg_pct", "arrived_25mm_10deg_pct", *_QUANTILES):
        values = [f[key] for f in families]
        result[key] = None if None in values else float(np.mean(values))
    return result


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["family"], []).append(row)
    per_family = {k: _family_summary(v) for k, v in grouped.items()}
    p1_rows = [r for r in rows if r["family"] in P1_DYNAMIC_FAMILIES]
    p1_completed = [r for r in p1_rows if r["status"] == "completed"]
    p1_dynamic = None
    if p1_rows:
        n_p1 = len(p1_rows)
        has_p1 = [r for r in p1_rows if "p1_deadline_sustained_3s_ok" in r]
        dl_vals = [v for r in p1_completed if (v := _row_deadline_palm_mm(r)) is not None]
        p3_vals = [r["post_3s_palm_mm"] for r in p1_completed if r.get("post_3s_palm_mm") is not None]
        pel_vals = [r["world_pelvis_err_mm"] for r in p1_completed if r.get("world_pelvis_err_mm") is not None]
        full_cov = len(has_p1) == n_p1
        dl_cnt = int(sum(bool(r["p1_deadline_sustained_3s_ok"]) for r in p1_rows)) if full_cov else None
        arr_cnt = int(sum(bool(r["p1_arrival_sustained_3s_ok"]) for r in p1_rows)) if full_cov else None
        p1_dynamic = {
            "total": n_p1,
            "completed": len(p1_completed),
            "fell": int(sum(r["status"] == "fell" for r in p1_rows)),
            "rejected": int(sum(r["status"] == "rejected" for r in p1_rows)),
            "non_finite": int(sum(r["status"] == "non_finite" for r in p1_rows)),
            "p1_sustained_coverage_n": len(has_p1),
            "p1_deadline_sustained_3s_count": dl_cnt,
            "p1_deadline_sustained_3s_pct": round(100.0 * dl_cnt / n_p1, 3) if dl_cnt is not None else None,
            "p1_arrival_sustained_3s_count": arr_cnt,
            "p1_arrival_sustained_3s_pct": round(100.0 * arr_cnt / n_p1, 3) if arr_cnt is not None else None,
            "deadline_palm_p90_mm": float(np.percentile(dl_vals, 90)) if dl_vals else None,
            "post_3s_palm_p90_mm": float(np.percentile(p3_vals, 90)) if p3_vals else None,
            "world_pelvis_p90_mm": float(np.percentile(pel_vals, 90)) if pel_vals else None,
        }
    return {
        "per_family": per_family,
        "static_group": _group([per_family[STATIC]] if STATIC in per_family else []),
        "post_loco_contact_group": _group([v for k, v in per_family.items() if k != STATIC]),
        "p1_dynamic_80": p1_dynamic,
    }


def m1_cases(cases):
    """Use the same crouch, seed and step for every decomposition and both feedback modes."""
    crouch = next(c for c in cases if c.family == RESUME)
    suite = []
    for variant in ("rise_only", "step_back_only", "seq_rise_then_back", "simul_unload", "simul_load05kg"):
        command = deepcopy(crouch.command)
        if variant == "rise_only":
            del command["base_move"]
        elif variant == "step_back_only":
            del command["pelvis_z"], command["torso_rpy_deg"]
        suite.append(
            replace(
                crouch,
                case_id=f"m1_{crouch.split}_{variant}",
                variant=variant,
                command=command,
                condition=LOADED if variant == "simul_load05kg" else "dex3_1",
            )
        )
    suite.extend([c for c in cases if c.family == MIRROR][:2])
    suite.append(next(c for c in cases if c.family == STATIC))
    return suite


def _session(options):
    from web.session import WebSimSession

    return WebSimSession(hand_id="dex3_1", paused=True, **options)


def _init_worker(options):
    global _worker
    _worker = _session(options)
    atexit.register(_worker.close)


def _evaluate(job, session=None):
    if session is None:
        session = _worker
    row = session._call(partial(_run_case, session, *job))
    return session.tracker_sha256, session.yaml_sha256, session.body.metadata(), session._effective_policy_loc_mode, row


def run_precision(
    policy_yaml,
    *,
    split="dev",
    feedback="b0",
    robot="unitree_g1_plus",
    families=None,
    workers=1,
    diagnose_m1=False,
    c1_residual=False,
    **control,
):
    start = time.monotonic()
    path = Path(policy_yaml).expanduser().resolve(strict=True)
    options = dict(policy_yaml=path, robot=robot, feedback_mode=feedback, **control)
    adapter = control.get("b2_s0_adapter")
    reference = adapter.reference_mode if adapter is not None else control.get("reference_mode", "baseline")
    if (reference != "baseline" or adapter is not None) and (feedback != "b2" or diagnose_m1):
        raise ValueError("Flow/adapter uses B2 feedback. Use --feedback b2 without --diagnose-m1.")
    if feedback == "b2" and (reference != "baseline" or adapter is not None):
        options.setdefault("strict_b2_contract", True)
        options.setdefault("governor_drift_feedback", False)
        options.setdefault("neck_rotation_only", True)
    manifest = build_cases(split)
    cases = m1_cases(manifest) if diagnose_m1 else manifest
    selected = {c.family for c in cases} if families is None else set(families)
    if workers < 1 or not selected or not selected.issubset({c.family for c in cases}):
        raise ValueError("Expected positive workers and families in the selected suite")
    modes = ("b0", "b2") if diagnose_m1 else (feedback,)
    jobs = [
        (c, mode, diagnose_m1, diagnose_m1, c1_residual)
        for c in cases if c.family in selected for mode in modes
    ]
    if workers == 1:
        with _session(options) as session:
            results = [_evaluate(job, session) for job in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            initializer=_init_worker,
            initargs=(options,),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            results = list(pool.map(_evaluate, jobs))
    bundles = {(onnx, yaml) for onnx, yaml, _, _, _ in results}
    if len(bundles) != 1:
        raise RuntimeError("Inconsistent worker policy bundles")
    onnx, yaml = bundles.pop()
    eff_loc_mode = results[0][3]
    rows = [r[-1] for r in results]
    summary = {m: summarize([r for r in rows if r["feedback"] == m]) for m in modes}
    return {
        **results[0][2],
        "schema": "s0.precision_mini.v2",
        "reference_mode": reference,
        "effective_policy_loc_mode": eff_loc_mode,
        "adapter_manifest": adapter.manifest_metadata(policy_yaml_override=path) if adapter is not None else None,
        "split": split,
        "manifest_sha256": manifest_sha256(manifest),
        "suite_sha256": manifest_sha256([c for c in cases if c.family in selected]),
        "policy_yaml": str(path),
        "policy_onnx_sha256": onnx,
        "policy_yaml_sha256": yaml,
        "diagnose_m1": diagnose_m1,
        "feedback": list(modes) if diagnose_m1 else feedback,
        "cases": rows,
        "summary": summary if diagnose_m1 else summary[feedback],
        "wall_s": time.monotonic() - start,
    }
