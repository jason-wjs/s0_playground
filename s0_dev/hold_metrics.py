"""Shared hold-stability metrics and governor probing helpers for B-Hold and s0-dev."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s0_data.agent_synth.online import quat_angle_rad

HZ = 50
TAIL = 5 * HZ


def _finite(session):
    d = session.data
    return bool(
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and np.isfinite(session.sparse5_meas).all()
        and not any(
            d.warning.number[i]
            for i in (
                mj.mjtWarning.mjWARN_BADQPOS,
                mj.mjtWarning.mjWARN_BADQVEL,
                mj.mjtWarning.mjWARN_BADQACC,
                mj.mjtWarning.mjWARN_BADCTRL,
            )
        )
    )


class _GovernorProbe:
    """Adapter for WebSimSession._tick. Drop packets upstream of the actual governor during HW holds."""

    def __init__(self, governor):
        self.governor = governor
        self.timeout_hold = False
        self.phase = "approach"
        self.clip_mm = 0.0
        self.reach_clip_mm = 0.0
        self.slew_mm = 0.0
        self.reach_clip_by_phase = {"approach": 0.0, "hold": 0.0, "resume": 0.0}
        self.slew_by_phase = {"approach": 0.0, "hold": 0.0, "resume": 0.0}
        self.hw_peak_clip_mm = 0.0
        self.timeout_tick = None
        self.ticks = 0
        self._pre_clamp_k0 = None
        self._orig_clamp = governor._clamp_arm_reach
        governor._clamp_arm_reach = self._wrapped_clamp_arm_reach

    def restore(self):
        self.governor._clamp_arm_reach = self._orig_clamp

    def __getattr__(self, name):
        return getattr(self.governor, name)

    def _wrapped_clamp_arm_reach(self, win):
        before = win[:, 2:4, :3].copy()
        self._pre_clamp_k0 = before[0].copy()
        out = self._orig_clamp(win)
        delta = float(np.linalg.norm(out[:, 2:4, :3] - before, axis=-1).max())
        if delta > 1e-7:
            mm = delta * 1000.0
            self.reach_clip_mm = max(self.reach_clip_mm, mm)
            self.clip_mm = self.reach_clip_mm
            self.reach_clip_by_phase[self.phase] = max(self.reach_clip_by_phase[self.phase], mm)
        return out

    def ingest(self, frame, *, now_s):
        self.raw = frame.keypoints[:, :3]
        if not self.timeout_hold:
            self.governor.ingest(frame, now_s=now_s)

    def step(self, sim_pelvis_xy, *, now_s):
        self._pre_clamp_k0 = None
        if self.timeout_hold:
            governed = self.governor.step(None, now_s=now_s)
            self.ticks += 1
            if self.governor.timed_out and self.timeout_tick is None:
                self.timeout_tick = self.ticks
        else:
            governed = self.governor.step(sim_pelvis_xy, now_s=now_s)
        # Separate rate-limiting slew (pre-reach-clamp k=0 vs raw) from arm-reach clipping.
        if not self.timeout_hold and not self.governor.timed_out and hasattr(self, "raw"):
            pre_k0 = self._pre_clamp_k0 if self._pre_clamp_k0 is not None else governed[0, 2:4, :3]
            slew_delta = float(np.linalg.norm(pre_k0 - self.raw[2:4], axis=1).max())
            if slew_delta > 1e-7:
                slew_mm = slew_delta * 1000.0
                self.slew_mm = max(self.slew_mm, slew_mm)
                self.slew_by_phase[self.phase] = max(self.slew_by_phase[self.phase], slew_mm)
        reach = np.linalg.norm(self.raw[2:4] - self.raw[1], axis=1).max()
        self.hw_peak_clip_mm = max(self.hw_peak_clip_mm, (float(reach) - 0.37) * 1000)
        return governed


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _hold_metrics(poses, qv, raw, *, init=False, tail_ticks=TAIL):
    """World poses include the pre-hold sample. Init drift starts exactly at t=21 s."""
    tail = poses[-tail_ticks:]
    xyz = poses[-tail_ticks - 1 :, :, :3] if init else poses[:, :, :3]
    drift = np.linalg.norm(xyz - xyz[0], axis=2).max(axis=0) * 1000
    final = poses[-1, 2:4]
    error = raw[2:4, :3] - final[:, :3]
    orientation = quat_angle_rad(raw[2:4, 3:], final[:, 3:])
    torso = Rotation.from_quat(tail[:, 1, 3:], scalar_first=True)
    angles = (torso[0].inv() * torso).as_rotvec(degrees=True)
    qv = qv[-tail_ticks:]
    prev, last = np.array_split(qv, 2)
    # Sum spectral power across joints to avoid cancellation between limbs.
    spectrum = np.fft.rfft((qv - qv.mean(axis=0)) * np.hanning(tail_ticks)[:, None], axis=0)
    power = (abs(spectrum[1:]) ** 2).sum(axis=1)
    return {
        "final_palm_pos_err_mm": float(np.linalg.norm(error, axis=1).max() * 1000),
        "final_palm_ori_err_deg": float(np.degrees(orientation).max()),
        "z_droop_mm": float(max(0, error[:, 2].max()) * 1000),
        "tail5s_palm_p2p_mm": float(np.ptp(tail[:, 2:4, :3], axis=0).max() * 1000),
        "tail5s_pelvis_p2p_mm": float(np.ptp(tail[:, 0, :3], axis=0).max() * 1000),
        "tail5s_torso_p2p_deg": float(np.ptp(angles, axis=0).max()),
        "tail5s_qv_rms": _rms(qv),
        "tail5s_peak_freq_hz": float((power.argmax() + 1) * HZ / tail_ticks) if power.any() else 0.0,
        "drift_pelvis_mm": float(drift[0]),
        "drift_palm_mm": float(drift[2:4].max()),
        "drift_foot_mm": float(drift[4:].max()),
        "growing_oscillation": _rms(last) > max(0.05, 1.35 * _rms(prev)),
    }
