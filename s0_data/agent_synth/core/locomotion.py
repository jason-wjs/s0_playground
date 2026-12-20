"""Continuous sparse5 gait shared by the scene generator and command compiler."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.interpolate import BPoly

from .geometry import (
    min_jerk,
    quat_from_yaw,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    rot_z_2d,
)
from .prior import (
    compute_gait_timing,
    compute_swing_lift_m,
    eval_pelvis_wave,
    eval_swing_pitch_curve,
    eval_swing_z_curve,
    eval_upper_body_walk,
    load_motion_prior,
)
from .upper_body import clear_free_wrist


class Locomotion(NamedTuple):
    sparse5_pos: np.ndarray
    sparse5_quat: np.ndarray
    left_stance: np.ndarray
    right_stance: np.ndarray
    yaw: np.ndarray
    foot_yaw: np.ndarray
    mode: str
    min_duration_s: float


def quintic_hermite(knots, points, velocities):
    """Vector-valued C² interpolant with zero acceleration at each knot."""
    # In Bernstein form the first control edge is v * dt / 5. Repeating
    # that edge gives zero acceleration. Construct all segments at once.
    dt = np.diff(knots)[:, None]
    left, right = points[:-1], points[1:]
    a = left + velocities[:-1] / 5 * dt
    b = right - velocities[1:] / 5 * dt
    return BPoly(np.stack((left, a, 2 * a - left, 2 * b - right, b, right)), knots)


def _support_guard(xy, feet, stance):
    """Project only violations onto the stance side of the feet's bisector."""
    single = stance[:, 0] != stance[:, 1]
    axis = (feet[:, 0] - feet[:, 1]) * np.where(stance[:, :1], 1.0, -1.0)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.0e-9)
    margin = np.sum((xy - feet.mean(axis=1)) * axis, axis=1)
    xy += axis * np.where(single, np.maximum(0.0005 - margin, 0.0), 0.0)[:, None]


def synthesize_locomotion(
    state, prof, nom, fps, steps, *, hold_after_s=0.0, duration_s=None, step_period_s=None,
    swing_scale=1.0, retreat_transfer=False,
    swing_pitch_scale=1.0, retreat_rise=0.0, carry_release=None, side_step=False,
):
    """Sample a continuous center path through double-support foot midpoints.

    The path has zero velocity and acceleration at both ends. Each foot is
    independently stationary outside its own swing, including repeated sides.
    """
    prior = load_motion_prior(prof.name)
    leg = nom.z0 - np.mean(nom.pos[4:, 2])
    n = len(steps)
    feet = np.empty((n + 1, 2, 3))
    feet[0] = [(*state.lfoot_xy, state.lfoot_yaw), (*state.rfoot_xy, state.rfoot_yaw)]
    sides = np.array([int(side == "right") for side, _, _ in steps])
    for i, (_, target, angle) in enumerate(steps):
        feet[i + 1] = feet[i]
        feet[i + 1, sides[i]] = (*target, angle)
    feet[:, :, 2] = np.unwrap(feet[:, :, 2], axis=0)
    delta = np.diff(feet, axis=0)[np.arange(n), sides]
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    path = feet.mean(axis=1)
    path[:, :2] -= rot_z_2d(path[:, 2], nom.pos[4:, :2].mean(axis=0))
    path[0] = (*state.pelvis_xy, state.yaw)
    dx, dy = rot_z_2d(-state.yaw, path[-1, :2] - path[0, :2])
    turn = path[-1, 2] - state.yaw
    if abs(turn) > 0.2 and math.hypot(dx, dy) < 0.35 * leg * abs(turn):
        mode = "turn"
    elif carry_release is not None and dx < -0.11 and dx < -abs(dy):
        # A short rising carry still needs swing clearance while the support knee extends.
        mode = "retreat"
    elif lengths.max() <= 0.14:
        mode = "shuffle"
        retreat_rise = 0.0  # Keep the minimum transfer time and phase of a short shuffle.
    elif dx < -abs(dy):
        mode = "retreat"
    else:
        mode = "walk"

    timing = compute_gait_timing(
        prior, lengths.max(), leg, lengths.sum() / (2 * duration_s) if duration_s else None
    )
    froude_t = math.sqrt(leg / 0.72)
    turning_heavy = mode == "turn" or abs(turn) > 0.40
    period = step_period_s or timing.period_s
    ds = timing.ds_ratio
    if turning_heavy:
        period = max(period, 0.92 * froude_t)
        ds = max(ds, 0.24)
    elif mode == "retreat":
        period = max(period, 0.74 * froude_t)
        ds = max(ds, 0.28)
    start_hold = 0.25 if hold_after_s else 0.0
    duration = duration_s or (start_hold + n * period + hold_after_s)
    times = np.linspace(0.0, duration, max(2, round(duration * fps) + 1))
    # Step coordinate 0..n, with swing centered on each half-integer.
    u = np.clip((times - start_hold) * n / (duration - start_hold - hold_after_s), 0.0, n)
    if retreat_rise:
        # Load the support leg before rising. On a sub-second retreat, release
        # most of this delay during transfer so the closing foot can brake.
        elapsed = u / n
        transfer = np.clip((elapsed - 0.18) / 0.65, 0.0, 1.0)
        release = 0.45 * (carry_release or 0.0)
        delay = retreat_rise * (0.56 - release * min_jerk(transfer))
        u -= delay * elapsed * (1.0 - elapsed)
        # Differentiate the same phase for upper-body yaw compensation.
        slope = retreat_rise * release * 30.0 * (transfer * (1.0 - transfer)) ** 2 / 0.65
        phase_rate = 1.0 + (slope * elapsed * (1.0 - elapsed) - delay * (1.0 - 2.0 * elapsed)) / n
    idx = np.minimum(u.astype(int), n - 1)
    tau = np.clip((u - idx - 0.5 * ds) / (1 - ds), 0.0, 1.0)
    side = sides[idx]
    row = np.arange(len(u))
    stance = np.ones((len(u), 2), dtype=bool)
    stance[row, side] = (tau <= 0.0) | (tau >= 1.0)
    foot = feet[idx].copy()
    foot[row, side] += min_jerk(tau)[:, None] * delta[idx]
    lift = compute_swing_lift_m(prior, lengths, timing.froude, leg)
    if mode == "shuffle":
        lift = np.minimum(lift, 0.04)
    elif turning_heavy:
        lift = np.maximum(lift, 0.055 * (leg / 0.72))
    elif mode == "retreat":
        lift = np.maximum(lift, 0.060 * (leg / 0.72))
        if carry_release is not None:
            # The closing foot can scrape while the support knee extends.
            depth = min_jerk((nom.z0 - state.pelvis_z - 0.04) / 0.05)
            lift[-1] += 0.03 * min(1.0, 2.0 * retreat_rise) * depth
    if side_step:
        # The last foot can drag when braking shortens its lateral swing.
        # At a fast cadence the extra lift can shake the waist.
        pace = min_jerk((duration / n - 0.32) / 0.06)
        lift[-1] += 0.038 * pace * min_jerk((0.175 - lengths[-1]) / 0.065)
    height = lift[idx] * eval_swing_z_curve(prior, tau)
    pitch = swing_pitch_scale * eval_swing_pitch_curve(prior, tau) * np.minimum(0.55, lengths[idx] / leg)
    # Avoid pointing the toe through the support plane on low-clearance swings.
    pitch = np.clip(pitch, -height / (0.08 * prof.height_m), height / (0.13 * prof.height_m))

    # Interpolate foot-midpoint knots with overshoot-free C^2 quintic Hermite
    # (zero vel & acc at endpoints, monotone tangents prevent Runge overshoot).
    knots_p = path
    tangents = np.zeros_like(knots_p)
    for k in range(1, n):
        vp = knots_p[k] - knots_p[k - 1]
        vn = knots_p[k + 1] - knots_p[k]
        # Component-wise monotone tangent (zero whenever segment direction reverses)
        same = (vp * vn) > 0.0
        avg = 0.5 * (vp + vn)
        lim = np.minimum(np.abs(vp), np.abs(vn))
        tangents[k] = np.where(same, np.sign(avg) * np.minimum(np.abs(avg), lim), 0.0)
    grid_k = np.arange(n + 1, dtype=np.float64)
    poly = quintic_hermite(grid_k, knots_p, tangents)
    center = poly(u)
    turn_rate = poly.derivative()(u)
    xy, yaw = center[:, :2], center[:, 2]
    env = min_jerk(np.minimum(u, n - u) / min(0.8, n / 2))
    # Weight transfer must reach full amplitude by the first liftoff and persist
    # through the final touchdown (unlike arm swing which fades over 0.8 step).
    sway_env = min_jerk(np.minimum(u, n - u) / max(0.5 * ds, 0.12))
    phase = np.pi * (u - 0.5 * ds + sides[0])
    # Center lateral weight transfer on double support, compensating for
    # the fitted phase lag between ankle liftoff and peak lateral sway.
    yfit = prior["pelvis"]["y_sway_norm"]
    shift = math.atan2(yfit["c1"], -yfit["s1"])
    sway, _ = eval_pelvis_wave(prior, np.pi * (u + sides[0]) + shift, sway_env, leg, nom.half_stance_y)
    _, dz = eval_pelvis_wave(prior, np.pi * (u + sides[0]) + shift, env, leg, nom.half_stance_y)
    # Short steps, turns, and retreats need deeper stance-foot CoM transfer for
    # crisp weight unloading without tracking lag.
    amplitude = max(1.0e-6, math.hypot(yfit["c1"], yfit["s1"]))
    support = min_jerk((0.7 - lengths.max() / leg) / 0.25)
    retreat_sway = 0.68
    if retreat_transfer and dx < -abs(dy):
        # A backing foot can drag, but after a mid-step stop the pelvis may
        # already be over the support foot. Scale the extra sway by the
        # remaining distance to that ankle to avoid tipping past the foot.
        support_xy = feet[0, 1 - sides[0], :2]
        span = rot_z_2d(-state.yaw, support_xy - path[0, :2])[1]
        retreat_sway *= min(1.0, (span if sides[0] else -span) / nom.half_stance_y)
    if mode == "retreat":
        sway *= max(1.0, retreat_sway / amplitude)
    elif turning_heavy:
        sway *= max(1.0, 0.55 / amplitude)
    elif retreat_transfer and mode == "shuffle" and dx < -abs(dy):
        backing = min_jerk((-dx - abs(dy)) / (0.5 * nom.half_stance_y))
        sway *= 1.0 + backing * max(0.0, retreat_sway / amplitude - 1.0)
    elif mode == "walk":
        sway *= 1.0 + (0.72 / amplitude - 1.0) * support
    if mode in ("turn", "shuffle"):
        dz *= 0.3
    # Explicit plans can repeat a side (e.g. pull then push). Mirror the
    # support bias for that step, changing sides at zero lateral displacement.
    sway *= np.where((idx + sides[0]) % 2 == side, 1.0, -1.0)
    xy[:, 0] -= np.sin(yaw) * sway
    xy[:, 1] += np.cos(yaw) * sway
    _support_guard(xy, foot[:, :, :2], stance)

    pos = np.empty((len(u), 6, 3))
    pos[:, 4:, :2] = foot[:, :, :2]
    pos[:, 4:, 2] = nom.pos[4:, 2]
    pos[row, 4 + side, 2] += height
    pos[:, 0, :2] = xy
    pos[:, 0, 2] = nom.z0 + dz
    # Per-robot kinematic leg reserve from MJCF standing knee angle (A3 stands
    # nearly straight-leg so reserve is ~1.005 vs G1's bent-knee ~1.06).
    reserve = {"unitree_g1": 1.06, "unitree_g1_plus": 1.06, "agibot_a3": 1.005, "unitree_h2": 1.018}.get(prof.name, 1.02)
    neutral = np.linalg.norm(nom.pos[4:] - nom.pos[0], axis=1)
    leg_max = neutral * reserve
    planar_sq = np.sum((xy[:, None] - foot[:, :, :2]) ** 2, axis=2)
    ceiling = pos[:, 4:, 2] + np.sqrt(np.maximum(0.0, (0.975 * leg_max) ** 2 - planar_sq))
    pos[:, 0, 2] = np.minimum(pos[:, 0, 2], ceiling.min(axis=1))

    scale = {"shuffle": 0.12, "turn": 0.32, "retreat": -0.55, "walk": 1.0}[mode]
    turn_rate *= n / (duration - start_hold - hold_after_s)
    if retreat_rise:
        turn_rate *= phase_rate[:, None]
    arm_x, arm_z, arm_pitch, counter = eval_upper_body_walk(
        prior, phase, env, prof.arm_reach_m, turn_rate[:, 2]
    )
    rel = np.broadcast_to(nom.pos[1:4] - nom.pos[0], (len(u), 3, 3)).copy()
    sign = np.array([1.0, -1.0]) * scale * swing_scale
    rel[:, 1:, 0] += arm_x[:, None] * sign
    rel[:, 1:, 2] += arm_z[:, None] * sign
    pos[:, 1:4] = pos[:, :1] + rot_z_2d(yaw[:, None], rel)

    heading = np.broadcast_to(yaw[:, None], (len(u), 6)).copy()
    heading[:, 1] += counter * abs(scale)
    heading[:, 4:] = foot[:, :, 2]
    angles = np.zeros_like(heading)
    angles[:, 2:4] = arm_pitch[:, None] * sign
    angles[row, 4 + side] = pitch
    q_pitch = np.zeros((*angles.shape, 4))
    q_pitch[..., 0], q_pitch[..., 2] = np.cos(0.5 * angles), np.sin(0.5 * angles)
    quat = quat_mul_wxyz(quat_from_yaw(heading), quat_mul_wxyz(q_pitch, quat_normalize_wxyz(nom.quat)))
    # Keep the measured neutral endpoints. Guard the swinging hand even
    # when the wrist pitches down and the palm sweeps behind the hip.
    for idx, hand in enumerate(("left", "right"), 2):
        clear_free_wrist(prof, hand, pos[:, 0], yaw, pos[:, idx], quat[:, idx], env)
    # An automatic rising carry needs time to transfer onto each foot.
    minimum = n * 0.34 if mode == "retreat" and carry_release is not None else 0.0
    if mode == "shuffle":
        # Below the shortest fitted stride, taper the transfer time for micro adjustments.
        short_stride = prior["gait"]["step_len_norm_min"] * leg
        minimum = n * period * min(1.0, math.sqrt(lengths.max() / short_stride))
    return Locomotion(pos, quat, stance[:, 0], stance[:, 1], yaw, foot[-1, :, 2], mode, minimum)
