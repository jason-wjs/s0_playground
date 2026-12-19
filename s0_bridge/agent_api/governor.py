"""Safety governor for streaming Sparse5 commands between upstream Agent and System-0.

Implements:
1. SparseToBody Eq. (2) closed-loop horizontal drift feedback (leaves k=0 untouched, adjusts k>=1).
2. Spherical arm-reach clamping relative to torso/pelvis using ``spec.morphology.arm_reach_m``.
3. Per-step linear & angular velocity/rate limiting and safe hold-on-timeout when upstream Agent pauses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from s0_assets.registry import S0RobotSpec
from s0_bridge.runtime.math_utils import quat_angle_rad, quat_normalize, quat_slerp

from .schema import Sparse5Frame


@dataclass(frozen=True)
class GovernorConfig:
    control_dt: float = 0.02
    window_steps: int = 10
    drift_kp: float = 1.0
    drift_vmax: float = 0.4
    arm_reach_m: float = 0.45
    max_lin_vel_mps: float = 2.0
    max_ang_vel_radps: float = 6.0
    timeout_s: float = 0.25
    enable_drift_feedback: bool = True
    enable_reach_clamp: bool = True
    enable_rate_limit: bool = True
    walking_forward_kp: float | None = None


class AgentCommandGovernor:
    """Conditions raw Agent Sparse5 commands into a safe, drift-compensated ``(W+1, 6, 7)`` window."""

    def __init__(self, config: GovernorConfig) -> None:
        self.cfg = config
        self.W = int(config.window_steps)
        self._last_safe_frame: np.ndarray | None = None  # (6, 7)
        self._raw_window: np.ndarray | None = None  # (W+1, 6, 7)
        self._last_hold: float = 0.0
        self._last_q_hand: np.ndarray | None = None
        self._last_cmd_time_s: float | None = None
        self._walk_weight = 0.0
        self.timed_out: bool = False

    @classmethod
    def from_robot_spec(
        cls,
        spec: S0RobotSpec,
        *,
        window_steps: int = 10,
        drift_kp: float = 1.0,
        drift_vmax: float = 0.4,
        max_lin_vel_mps: float = 2.0,
        max_ang_vel_radps: float = 6.0,
        timeout_s: float = 0.25,
    ) -> AgentCommandGovernor:
        freq_hz = float(spec.sim2real.get("control_freq_hz", 50.0))
        return cls(
            GovernorConfig(
                control_dt=1.0 / freq_hz,
                window_steps=window_steps,
                drift_kp=drift_kp,
                drift_vmax=drift_vmax,
                arm_reach_m=float(spec.morphology.arm_reach_m),
                max_lin_vel_mps=max_lin_vel_mps,
                max_ang_vel_radps=max_ang_vel_radps,
                timeout_s=timeout_s,
            )
        )

    @property
    def last_hold(self) -> float:
        return self._last_hold

    @property
    def last_q_hand(self) -> np.ndarray | None:
        return None if self._last_q_hand is None else self._last_q_hand.copy()

    def reset(self, initial_keypoints: np.ndarray, *, now_s: float | None = None) -> None:
        self._walk_weight = 0.0
        kp = np.asarray(initial_keypoints, dtype=np.float32).reshape(6, 7).copy()
        kp[:, 3:7] = quat_normalize(kp[:, 3:7])
        self._last_safe_frame = kp
        self._raw_window = np.repeat(kp[None, :, :], self.W + 1, axis=0)
        self._last_hold = 0.0
        self._last_q_hand = None
        self._last_cmd_time_s = time.monotonic() if now_s is None else float(now_s)
        self.timed_out = False

    def ingest(self, frame: Sparse5Frame, *, now_s: float | None = None) -> None:
        """Accept a new streaming command frame (single frame or full lookahead window)."""
        now = time.monotonic() if now_s is None else float(now_s)
        if frame.future_keypoints is not None:
            fk = frame.future_keypoints
            if fk.shape[0] >= self.W + 1:
                win = fk[: self.W + 1].copy()
            else:
                pad = np.repeat(fk[-1:], self.W + 1 - fk.shape[0], axis=0)
                win = np.concatenate([fk, pad], axis=0)
        else:
            win = np.repeat(frame.keypoints[None, :, :], self.W + 1, axis=0)

        if not np.all(np.isfinite(win)):
            return
        win[:, :, 3:7] = quat_normalize(win[:, :, 3:7])
        self._raw_window = win
        self._last_hold = float(np.clip(frame.hold, 0.0, 1.0))
        self._last_q_hand = None if frame.q_hand is None else frame.q_hand.copy()
        self._last_cmd_time_s = now
        self.timed_out = False

    def _rate_limit_pair(self, prev_frame: np.ndarray, next_frame: np.ndarray, dt: float) -> np.ndarray:
        out = next_frame.copy()
        max_dp = self.cfg.max_lin_vel_mps * dt
        dp = out[:, :3] - prev_frame[:, :3]
        dist = np.linalg.norm(dp, axis=-1, keepdims=True)
        scale = np.where(dist > max_dp, max_dp / np.maximum(dist, 1e-8), 1.0)
        out[:, :3] = prev_frame[:, :3] + dp * scale

        max_da = self.cfg.max_ang_vel_radps * dt
        q0, q1 = prev_frame[:, 3:7], out[:, 3:7]
        if self.cfg.walking_forward_kp is None:
            ang = quat_angle_rad(q0, q1)
        else:
            # Both endpoints are unit quaternions. Near the slew boundary
            # acos(dot) can underestimate the angle in float32. Use the
            # shorter chord so q and -q still describe the same rotation.
            chord = np.minimum(np.linalg.norm(q0 - q1, axis=-1), np.linalg.norm(q0 + q1, axis=-1))
            ang = 4.0 * np.arcsin(0.5 * chord)
        alpha = np.where(ang > max_da, max_da / np.maximum(ang, 1e-8), 1.0)
        out[:, 3:7] = quat_slerp(q0, q1, alpha)
        return out

    def _clamp_arm_reach(self, win: np.ndarray) -> np.ndarray:
        """Spherical arm-reach clamping on left/right wrists (indices 2, 3) relative to torso (index 1)."""
        r_max = float(self.cfg.arm_reach_m)
        if r_max <= 0.0:
            return win
        anchor = win[:, 1, :3]  # torso world xyz
        for wrist_idx in (2, 3):
            delta = win[:, wrist_idx, :3] - anchor
            dist = np.linalg.norm(delta, axis=-1, keepdims=True)
            scale = np.where(dist > r_max, r_max / np.maximum(dist, 1e-8), 1.0)
            win[:, wrist_idx, :3] = anchor + delta * scale
        return win

    def _apply_drift_feedback(self, win: np.ndarray, sim_pelvis_xy: np.ndarray) -> np.ndarray:
        """SparseToBody Eq. (2) closed-loop horizontal drift feedback.

        Leaves frame k=0 untouched, and adjusts future frames k >= 1 via:
            p_hat_xy[t+k] = p_xy[t+k] + clip(kp * (p_ref_xy[t] - p_sim_xy[t]), -vmax, vmax) * k * dt
        With walking feedback, each increment also respects the slew budget.
        """
        p_ref_xy = win[0, 0, :2]
        p_sim_xy = np.asarray(sim_pelvis_xy, dtype=np.float32).reshape(2)
        error = p_ref_xy - p_sim_xy
        velocity = self.cfg.drift_kp * error
        if self.cfg.walking_forward_kp is not None:
            # Use planned foot travel, not the lateral pelvis sway. Fade the
            # longitudinal correction back to the hold gain after touchdown.
            step = win[-1, 4:, :2] - win[0, 4:, :2]
            if (step ** 2).sum(axis=1).max() > 0.0005 ** 2:
                self._walk_weight = 1.0
            else:
                self._walk_weight = max(0.0, self._walk_weight - self.cfg.control_dt / 0.3)
            if self._walk_weight:
                w, x, y, z = win[0, 0, 3:]
                yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                forward = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
                gain = self.cfg.walking_forward_kp - self.cfg.drift_kp
                velocity += self._walk_weight * (gain * (error @ forward) * forward)
        corr_vel = np.clip(velocity, -self.cfg.drift_vmax, self.cfg.drift_vmax).astype(np.float32)
        k_steps = np.arange(1, self.W + 1, dtype=np.float32)
        win[1:, :, :2] += corr_vel * (k_steps[:, None, None] * self.cfg.control_dt)
        if self.cfg.walking_forward_kp is not None and self.cfg.enable_rate_limit:
            # A swing foot can run out of speed before the other sites. Keep
            # its lift and the other targets intact. Project XY onto the disc
            # left by dz, always measuring from the last *corrected* point.
            limit = self.cfg.max_lin_vel_mps * self.cfg.control_dt
            delta = np.diff(win[:, :, :3], axis=0)
            over = np.einsum("ijk,ijk->ij", delta, delta) > limit ** 2
            for site in np.flatnonzero(over.any(axis=0)):
                pos = win[:, site, :3]
                for k in range(1 + int(over[:, site].argmax()), len(pos)):
                    step = pos[k] - pos[k - 1]
                    room = limit ** 2 - float(step[2]) ** 2
                    xy2 = step[:2] @ step[:2]
                    if room <= 0:
                        pos[k, :2] = pos[k - 1, :2]
                        pos[k, 2] = pos[k - 1, 2] + np.copysign(limit, step[2])
                    elif xy2 > room:
                        pos[k, :2] = pos[k - 1, :2] + step[:2] * np.sqrt(room / xy2)
        return win

    def step(
        self,
        sim_pelvis_xy: np.ndarray | None = None,
        *,
        now_s: float | None = None,
    ) -> np.ndarray:
        """Produce governed ``ref_kp`` window of shape ``(W+1, 6, 7)`` for the current control tick.

        If ``sim_pelvis_xy`` is ``None`` (e.g. hardware without world-frame odometry) or the
        command stream has timed out, Eq. (2) horizontal drift feedback is bypassed so the
        robot holds safely instead of walking toward a fictitious origin.
        """
        now = time.monotonic() if now_s is None else float(now_s)
        if self._last_safe_frame is None:
            raise RuntimeError("AgentCommandGovernor.reset() must be called before step()")

        if self._last_cmd_time_s is None or (now - self._last_cmd_time_s) > self.cfg.timeout_s:
            # Safe hold-on-timeout: freeze at last safe pose
            self.timed_out = True
            self._walk_weight = 0.0
            win = np.repeat(self._last_safe_frame[None, :, :], self.W + 1, axis=0)
        else:
            self.timed_out = False
            assert self._raw_window is not None
            win = self._raw_window.copy()
            if self.cfg.enable_rate_limit:
                win[0] = self._rate_limit_pair(self._last_safe_frame, win[0], self.cfg.control_dt)
                constant = self.W > 1 and np.all(win[2:] == win[1])
                for k in range(1, self.W + 1):
                    win[k] = self._rate_limit_pair(win[k - 1], win[k], self.cfg.control_dt)
                    # During a hold, an identical input and identical previous
                    # output imply the same result for all remaining pairs.
                    if constant and np.array_equal(win[k], win[k - 1]):
                        win[k + 1:] = win[k]
                        break

        if self.cfg.enable_reach_clamp:
            win = self._clamp_arm_reach(win)

        self._last_safe_frame = win[0].copy()

        if (
            self.cfg.enable_drift_feedback
            and not self.timed_out
            and sim_pelvis_xy is not None
            and np.all(np.isfinite(sim_pelvis_xy))
        ):
            win = self._apply_drift_feedback(win, sim_pelvis_xy)

        return win.astype(np.float32)
