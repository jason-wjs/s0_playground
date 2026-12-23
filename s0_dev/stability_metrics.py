"""Per-episode G1+ motion quality. Angles in degrees for poses, radians for joints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from s0_data.agent_synth.online import quat_angle_rad
from s0_dev.hold_metrics import HZ, _rms

PHYSICS_HZ = 500
HP = butter(4, 8, btype="highpass", fs=PHYSICS_HZ, output="sos")
MID = butter(4, (3, 8), btype="bandpass", fs=PHYSICS_HZ, output="sos")
# Unitree G1+ SDK order, plus two neck axes outside the action space.
GROUPS = {"leg": slice(0, 12), "waist": slice(12, 15), "arm": slice(15, 29), "neck": slice(29, 31)}
LIMITS = ({f"{key}_{group}" for key in ("hf200", "hf1s", "mid1s", "jump")
           for group in GROUPS if (key, group) != ("jump", "neck")}
          | {"tail_palm_p2p_mm", "tail_palm_deg", "tail_joint_rad_s", "wrist_peak_mm",
             "stance_end_rad_s", "move_end_rad_s", "pause_end_rad_s", "pause_drift_mm"})


ACCEPTANCE_SPLITS = frozenset({"final", "transfer", "final_v2", "transfer_v2"})


def check_limits(limits, split):
    if not limits or set(limits) != LIMITS or not all(
        type(v) in {float, int} and np.isfinite(v) and v > 0 for v in limits.values()
    ):
        raise ValueError("Expected the complete frozen G1+ event thresholds")
    if split in ACCEPTANCE_SPLITS:
        frozen = Path(__file__).resolve().parents[1] / "docs/development/stability_limits.json"
        if limits != json.loads(frozen.read_text())["thresholds"]:
            raise ValueError("Changed acceptance thresholds")


def load_limits(path, *, split=None):
    limits = json.loads(path.read_text())["thresholds"]
    check_limits(limits, split)
    return limits


def longest(mask):
    """Longest consecutive run in any one column, in samples."""
    run = np.zeros(mask.shape[1], dtype=int)
    # Lengths from run edges rather than mixing consecutive events across joints.
    for i, column in enumerate(mask.T):
        edges = np.flatnonzero(np.diff(np.r_[False, column, False]))
        if len(edges):
            run[i] = (edges[1::2] - edges[::2]).max()
    return int(run.max())


def _worst_window(x, length):
    length = min(length, len(x))
    energy = np.cumsum(np.vstack((np.zeros(x.shape[1]), x**2)), axis=0)
    rms = np.sqrt(np.maximum(0, energy[length:] - energy[:-length]) / length)
    i, j = np.unravel_index(rms.argmax(), rms.shape)
    return float(rms[i, j]), int(i), int(j)


def slip_mm(velocity):
    """Maximum net drift of a loaded support patch; bridge isolated contact gaps <100 ms."""
    worst = 0.
    for v in velocity.transpose(1, 0, 2):
        ids = np.flatnonzero(np.isfinite(v[:, 0]))
        if not len(ids):
            continue
        for support in np.split(ids, np.flatnonzero(np.diff(ids) > HZ//10)+1):
            drift = np.cumsum(v[support], axis=0) / HZ
            worst = max(worst, float(np.linalg.norm(drift, axis=1).max()))
    return 1000*worst


def dynamics(actions, qvel, saturated, joints, *, stages=()):
    """50 Hz policy target and 500 Hz measured joint velocities."""
    substeps = PHYSICS_HZ // HZ
    if len(qvel) != len(actions)*substeps or not np.isfinite(actions).all() or not np.isfinite(qvel).all():
        raise ValueError("Inconsistent control/physics samples")
    delta = np.diff(actions, axis=0)
    acceleration = np.diff(qvel, axis=0)*PHYSICS_HZ
    jerk = np.diff(acceleration, axis=0)*PHYSICS_HZ
    hp = sosfiltfilt(HP, qvel, axis=0)
    mid = sosfiltfilt(MID, qvel, axis=0)
    short, i, j = _worst_window(hp, PHYSICS_HZ//5)
    sustained, k, l = _worst_window(hp, PHYSICS_HZ)
    rate, ti, qi = _worst_window(delta*HZ, HZ//5)
    impact, tj, qj = _worst_window(acceleration, PHYSICS_HZ//5)
    a, b = np.unravel_index(np.abs(delta).argmax(), delta.shape)
    freq, power = welch(actions, fs=HZ, axis=0, nperseg=min(2*HZ, len(actions)), detrend="linear")
    result = {
        "action_rate_rms_rad_s": _rms(delta*HZ),
        "rate200_rad_s": rate, "rate200_joint": joints[qi], "rate200_s": ti/HZ,
        "acc200_rad_s2": impact, "acc200_joint": joints[qj], "acc200_s": tj/PHYSICS_HZ,
        "action_hf_pct": 100*float(power[freq > 8].sum() / max(1e-15, power.sum())),
        "jump_rad": float(abs(delta[a, b])), "jump_joint": joints[b], "jump_s": (int(a)+1)/HZ,
        "acc_peak_rad_s2": float(np.abs(acceleration).max()),
        "acc_p99_rad_s2": float(np.percentile(np.abs(acceleration), 99)),
        "jerk_p99_rad_s3": float(np.percentile(np.abs(jerk), 99)),
        "hf200_rad_s": short, "hf200_joint": joints[j], "hf200_s": i/PHYSICS_HZ,
        "hf1s_rad_s": sustained, "hf1s_joint": joints[l], "hf1s_s": k/PHYSICS_HZ,
        "sat_ms": 1000*longest(saturated)/PHYSICS_HZ,
        "sat_pct": float(saturated.mean()*100),
    }
    # The difference at boundary t is sample t minus sample t-1. Include it
    # once, even when a command starts on the preceding command's end tick.
    boundaries = {stage[key] for stage in stages for key in ("start", "end", "interrupt_tick", "resume_tick")
                  if key in stage and stage[key] > 0}
    result["boundary_peaks"] = []
    for t in sorted(boundaries):
        lo, hi = t-HZ//10, min(len(actions), t+HZ//10)
        jump = np.abs(delta[max(0, lo-1):hi-1])
        acc = np.abs(acceleration[max(0, lo*substeps-1):hi*substeps-1])
        arm_jump = jump[:, GROUPS["arm"]]
        arm_joints = joints[GROUPS["arm"]]
        result["boundary_peaks"].append(dict(
            tick=t, jump_rad=float(jump.max()), jump_joint=joints[jump.argmax() % jump.shape[1]],
            arm_jump_rad=float(arm_jump.max()), arm_jump_joint=arm_joints[arm_jump.argmax() % arm_jump.shape[1]],
            acc_rad_s2=float(acc.max()), acc_joint=joints[acc.argmax() % acc.shape[1]],
        ))
    for group, region in GROUPS.items():
        if group != "neck":
            result[f"jump_{group}"] = float(np.abs(delta[:, region]).max())
        result[f"hf200_{group}"] = _worst_window(hp[:, region], PHYSICS_HZ//5)[0]
        result[f"hf1s_{group}"] = _worst_window(hp[:, region], PHYSICS_HZ)[0]
        result[f"mid1s_{group}"] = _worst_window(mid[:, region], PHYSICS_HZ)[0]
    return result


def phase_metrics(stages, vel, xyz):
    """Per-joint 200 ms RMS at declared stops. Exclude the separately commanded neck sweep."""
    rest, move, pause, drift = 0., 0., 0., 0.

    def speed(end):
        j = end * (PHYSICS_HZ // HZ)
        return float(np.sqrt(np.mean(vel[j-PHYSICS_HZ//5:j, :29]**2, axis=0)).max())

    for stage in stages:
        value = speed(stage["end"])
        stage["end_rad_s"] = value
        if stage["kind"] in {"walk", "turn", "back", "side"}:
            move = max(move, value)
        else:
            rest = max(rest, value)
        if "interrupt_tick" in stage:
            start, end = stage["interrupt_tick"], stage["resume_tick"]
            pause = speed(end)
            delta = xyz[start:end, 0, :2] - xyz[start-1, 0, :2]
            drift = 1000*float(np.linalg.norm(delta, axis=-1).max())
    return dict(stance_end_rad_s=rest, move_end_rad_s=move, pause_end_rad_s=pause, pause_drift_mm=drift)


def tail_metrics(qvel, palms):
    """First 200 ms interval of rest sustained through the end of the two-second idle."""
    speed = np.mean(qvel[-2*PHYSICS_HZ:]**2, axis=1)
    rms = np.sqrt(np.convolve(speed, np.ones(100)/100, mode="valid"))
    noisy = np.flatnonzero(rms > .10)
    settled = int(noisy[-1]+1) if len(noisy) else 0
    prev, last = np.split(qvel[-PHYSICS_HZ:], 2)
    quat = palms[:, :, 3:]
    return {
        "settle_s": settled/PHYSICS_HZ if settled < len(rms) else None,
        "tail_palm_p2p_mm": float(np.ptp(palms[:, :, :3], axis=0).max()*1000),
        "tail_palm_deg": float(np.degrees(quat_angle_rad(quat[None], quat[:, None])).max()),
        "tail_speed_rad_s": _rms(last),
        "tail_joint_rad_s": _worst_window(qvel[-PHYSICS_HZ:], PHYSICS_HZ//5)[0],
        "growing": _rms(last) > max(.05, 1.35*_rms(prev)),
    }


def failures(row, limits):
    if row["status"] != "completed":
        return [row["status"]]
    failed = []
    for stage in row["stages"]:
        if stage["duration_ratio"] > 1.10:
            failed.append("timeout")
        if stage["progress"] < .90 or stage["base_mm"] > 50 or stage["yaw_deg"] > 15:
            failed.append("base")
        if stage["torso_deg"] > 15:
            failed.append("torso")
        if stage["has_palm_target"] and (stage["palm_mm"] > 50 or stage["palm_deg"] > 15):
            failed.append("reach")
    if row["collision_ms"] >= 60 or row["collision_pct"] >= 2:
        failed.append("collision")
    if row["sat_ms"] >= 100:
        failed.append("saturation")
    if row["slip_mm"] > 30:
        failed.append("slip")
    if row["settle_s"] is None or row["settle_s"] > 1.5 or row["growing"]:
        failed.append("unsettled")
    for key, limit in limits.items():
        if row[key] > limit:
            failed.append(key)
    return sorted(set(failed))
