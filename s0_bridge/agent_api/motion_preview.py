"""Opt-in G1+ reference conditioning for a 50 Hz, 10-tick Sparse5 preview on level ground."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from s0_bridge.runtime.math_utils import quat_conj, quat_mul, quat_to_mat, yaw_mat


def _rotvec_to_quat(rv):
    angle = float(np.linalg.norm(rv))
    if angle < 1.e-8:
        return np.array([1., 0., 0., 0.])
    half = .5 * angle
    s = np.sin(half) / angle
    return np.array([np.cos(half), rv[0] * s, rv[1] * s, rv[2] * s])


def _quat_to_rotvec(q):
    q = np.asarray(q, dtype=float)
    if q[0] < 0.:
        q = -q
    v = q[1:]
    n = float(np.linalg.norm(v))
    if n < 1.e-8:
        return np.zeros(3)
    return (2. * np.arctan2(n, float(q[0])) / n) * v


def _sole_points(model, foot):
    """Sole contact primitives in the ankle frame, including Full40 spheres."""
    shape = model.geom_type
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    supported = (shape == mj.mjtGeom.mjGEOM_CAPSULE) | (shape == mj.mjtGeom.mjGEOM_SPHERE)
    ids = np.flatnonzero((model.geom_bodyid == foot) & collides & supported)
    if not len(ids):
        raise ValueError("G1+ odometry requires capsule or sphere soles")
    capsules = ids[shape[ids] == mj.mjtGeom.mjGEOM_CAPSULE]
    spheres = ids[shape[ids] == mj.mjtGeom.mjGEOM_SPHERE]
    axis = np.empty((len(capsules), 3))
    for v, quat in zip(axis, model.geom_quat[capsules]):
        mj.mju_rotVecQuat(v, [0., 0., 1.], quat)
    delta = axis * model.geom_size[capsules, 1:2]
    centers = model.geom_pos[capsules]
    points = np.vstack((centers + delta, centers - delta, model.geom_pos[spheres]))
    return points, model.geom_size[np.concatenate((capsules, capsules, spheres)), 0]


class _StanceOdometry:
    """Short-horizon sole odometry from encoders and the tracker's pelvis attitude.

    Uses the support-point geometry of G1Odometry (harness branch 6a1cc4d).
    This cannot observe common-mode foot slip. Never use it to score travel.
    """

    def __init__(self, model, bodies, encoders):
        self.model = model
        self.fk = mj.MjData(model)
        self.encoders = np.asarray(encoders)
        self.pelvis = int(bodies[0])
        self.feet = np.array(bodies[-2:])
        root = model.body_rootid[bodies[0]]
        self.free = model.jnt_qposadr[model.body_jntadr[root]]
        soles, radii = zip(*(_sole_points(model, foot) for foot in self.feet))
        self.soles = np.stack(soles)
        self.radii = np.stack(radii)
        self.reset()

    def reset(self):
        self.position = np.zeros(3)
        self.previous = None

    def update(self, joints, attitude):
        fk = self.fk
        fk.qpos[self.free:self.free + 3] = 0
        fk.qpos[self.free + 3:self.free + 7] = attitude
        fk.qpos[self.encoders] = joints
        mj.mj_kinematics(self.model, fk)
        # Mounted hierarchies (e.g. RoboSuite/LML mobilebase0_support offset
        # between free joint and physical pelvis) place fk.xpos[pelvis] away
        # from the origin. Re-center the free root so all scratch-FK body
        # positions (soles, feet, wrists) are measured from the physical pelvis.
        pelvis_offset = fk.xpos[self.pelvis].copy()
        if np.any(pelvis_offset):
            fk.qpos[self.free:self.free + 3] = -pelvis_offset
            mj.mj_kinematics(self.model, fk)
        rotations = fk.xmat[self.feet].reshape(2, 3, 3)
        centers = fk.xpos[self.feet, None] + self.soles @ rotations.transpose(0, 2, 1)
        heights = centers[:, :, 2] - self.radii
        self.position[2] = -heights.min()
        gap = heights + self.position[2]
        if self.previous is not None:
            prev, prev_gap, up = self.previous
            # Weight points near the ground in both samples. Remove toe roll.
            separation = np.maximum(gap, prev_gap)
            weights = np.exp((separation.min() - separation) / .00025)
            roll = (rotations @ up[:, :, None])[:, None, :2, 0]
            delta = centers[:, :, :2] - prev[:, :, :2] - self.radii[:, :, None] * roll
            self.position[:2] -= np.einsum("ij,ijk->k", weights, delta) / weights.sum()
        self.previous = centers, gap, rotations[:, 2, :]
        return self.position


def _blend(previous, current, weight):
    """Interpolate overlapping poses with hemisphere-aligned unit quaternions."""
    current[..., :3] = previous[..., :3] + weight * (current[..., :3] - previous[..., :3])
    q, a = current[..., 3:], previous[..., 3:]
    sign = np.where((a * q).sum(axis=-1, keepdims=True) < 0, -1., 1.)
    q[:] = a + (q * sign - a) * weight
    q /= np.linalg.norm(q, axis=-1, keepdims=True)


def _inward_reach(hand):
    """Only compensate a single level, inward-facing palm goal in O."""
    if not isinstance(hand, dict) or hand.get("frame", "O") != "O":
        return False
    points = hand.get("waypoints") or []
    if len(points) != 1:
        return False
    preset = points[0].get("orientation", points[0].get("palm"))
    return isinstance(preset, str) and preset == "inward"


def _inward_reach_z(hand):
    points = hand.get("waypoints") or []
    pos = points[0].get("pos") if points and isinstance(points[0], dict) else None
    if isinstance(pos, (list, tuple, np.ndarray)) and len(pos) >= 3:
        try:
            val = float(pos[2])
        except (TypeError, ValueError):
            return None
        return val if np.isfinite(val) else None
    return None


def _is_pure_close_command(command):
    """True iff command only requests closing grip(s) with no body/waypoint/home/recover motion."""
    if not isinstance(command, dict):
        return False
    if (
        command.get("base_move") is not None
        or command.get("ankles") is not None
        or command.get("pelvis_z") is not None
        or command.get("torso_rpy_deg") is not None
        or command.get("recover", False)
        or command.get("arm_mode") == "recover"
    ):
        return False
    hands = command.get("hands")
    if not isinstance(hands, dict) or not hands:
        return False
    for h in hands.values():
        if not isinstance(h, dict):
            return False
        if h.get("waypoints") or h.get("home"):
            return False
        if h.get("grip") not in ("closed", "power", "pinch", "lateral"):
            return False
    return True


def _bleed_norm(vec, limit, max_drop):
    """Rate-limit radial decay of a correction vector down to ``limit``."""
    norm = float(np.linalg.norm(vec))
    if norm <= limit:
        return vec
    target = max(limit, norm - max_drop)
    return vec * (target / norm) if target > 0. else np.zeros_like(vec)


class G1PlusPreview:
    """Causal command handoff and optional drift correction upstream of the safety governor."""

    def __init__(
        self,
        model,
        bodies,
        encoders,
        *,
        odometry,
        palm_feedback=False,
        palm_offsets=None,
        palm_v2=False,
        palm_v3=False,
        palm_v4=False,
    ):
        if sum((bool(palm_v2), bool(palm_v3), bool(palm_v4))) > 1:
            raise ValueError("palm_v2, palm_v3, and palm_v4 are mutually exclusive")
        self.odom = _StanceOdometry(model, bodies, encoders) if odometry else None
        self.wrists = None if bodies is None else np.asarray(bodies[2:4], dtype=int)
        self.palm_feedback = bool(palm_feedback and odometry)
        self.palm_v2 = bool(palm_v2 and self.palm_feedback)
        self.palm_v3 = bool(palm_v3 and self.palm_feedback)
        self.palm_v4 = bool(palm_v4 and self.palm_feedback)
        self.palm_offsets = None
        if palm_offsets is not None:
            self.set_palm_offsets(palm_offsets)
        self.weights = np.linspace(.08, 1., 11)[:-1, None, None]
        self.future_s = np.arange(1, 11)[:, None, None] / 50
        self.reset()

    def set_palm_offsets(self, offsets):
        self.palm_offsets = np.asarray([p for p, _ in offsets], dtype=float).reshape(2, 3)

    def reset(self):
        if self.odom is not None:
            self.odom.reset()
        self.previous = self.landing = None
        self.velocity = np.zeros(2)
        self.stance = np.zeros((2, 2))
        self.balance = np.zeros(2)
        self.palm_corr = np.zeros((2, 3))
        self.palm_rot_corr = np.zeros((2, 3))
        self.palm_active = np.zeros(2, dtype=bool)
        self.palm_still = np.zeros(2, dtype=int)
        self.deep_low = False
        self.paired_inward = False
        self.prev_est_palm_local = None
        self.prev_palm_vel_local = None
        self.osc_ema = np.zeros(2)
        self._pure_close_hold = False
        self.z_floor = .542
        self.wrist_z_follow = np.full(2, .45)
        self.was_idle = False
        self.origin_shift = np.zeros(2)
        self.prev_odom_xy = None
        self.prev_ref_pelvis_xy = None
        self.height = 0.
        self.height_int = 0.
        self.reach_pitch = 0.
        self.wrist_pitch = 0.
        self.begin({})

    def begin(
        self,
        command,
        *,
        retreat_rise=0.,
        carry_release=None,
        side_carry=False,
        yaw=0.,
        preserve_palm_corr=True,
    ):
        self.landing = None
        self.start_xy = None
        self.was_idle = False
        self.move = command.get("base_move") or {}
        z = command.get("pelvis_z")
        step = command.get("base_move") is not None or command.get("ankles") is not None
        standing_prev = bool(
            self.previous is not None
            and np.isfinite(self.previous[0, 0, 2])
            and float(self.previous[0, 0, 2]) >= .70
        )
        pure_close = (
            (self.palm_v2 or (self.palm_v4 and standing_prev))
            and preserve_palm_corr
            and self.previous is not None
            and _is_pure_close_command(command)
        )
        self._pure_close_hold = bool(pure_close)
        if pure_close:
            # Hold established palm/posture compensation steady across a pure
            # closing grasp (no waypoints/body motion) so the palm does not sag
            # off the object as fingers close, while pausing new integration.
            self.stationary = True
            self.balance_goal = self.balance.copy()
            self.rise_z = None
            self.rise_bias = 0.
            self.foot_gain = .42
            self.palm_active.fill(False)
            self.palm_still.fill(0)
            self.retreat_rise = 0.
            self.side = None
            return
        self.stationary = not step and (
            bool(command.get("hands")) or z is not None or command.get("torso_rpy_deg") is not None
            or command.get("recover", False) or command.get("arm_mode") == "recover"
        )
        # Fresh trajectories already start at the measured pelvis. Splice from
        # the corrected preview once. A pure wait or gaze reuses the old pose.
        if step or self.stationary:
            if self.previous is not None:
                self.previous[:, :2, :2] += self.balance
                self.previous[:, 4:, :2] += self.stance
                if self.palm_feedback and self.palm_offsets is not None:
                    for idx in (0, 1):
                        b = 2 + idx
                        dq = _rotvec_to_quat(self.palm_rot_corr[idx])
                        old_q = self.previous[:, b, 3:].copy()
                        new_q = quat_mul(dq[None], old_q)
                        p_off = self.palm_offsets[idx]
                        pivot = (quat_to_mat(old_q) - quat_to_mat(new_q)) @ p_off
                        self.previous[:, b, :3] += pivot + self.palm_corr[idx]
                        self.previous[:, b, 3:] = new_q
            self.balance.fill(0.)
            self.stance.fill(0.)
            self.palm_corr.fill(0.)
            self.palm_rot_corr.fill(0.)
            self.palm_still.fill(0)
            self.height_int = 0.
            if self.palm_v2 or self.palm_v3 or self.palm_v4:
                self.osc_ema.fill(0.)
                self.prev_est_palm_local = None
                self.prev_palm_vel_local = None
        self.balance_goal = self.balance.copy()
        # Only an implicit two-hand carry may follow a paired crouch this way.
        # A pure wait keeps the compensation reached by the preceding command.
        self.rise_z = None
        self.foot_gain = .42
        if step or self.stationary or self.previous is None:
            hands = command.get("hands") or {}
            self.rise_bias = 0.
            if carry_release is not None and self.paired_reach:
                self.rise_z = z
                self.foot_gain += .30 * carry_release
            dual_inward = (
                self.stationary and len(hands) == 2 and all(_inward_reach(h) for h in hands.values())
            )
            self.paired_reach = bool(dual_inward and z is not None and z < .74)
            if self.palm_v2:
                self.paired_inward = bool(dual_inward)
            elif self.palm_v3 or self.palm_v4:
                # Standing tabletop dual-hand inward clamp (e.g. put_bowl_sink T14/T15,
                # pos.z >= 0.65 m with standing pelvis): prevent rigid-object integral
                # windup while leaving crouched floor-level dual-inward reaches
                # (e.g. floor_box T10..T12, pos.z < 0.65 m) bit-exact to flow_palm.
                self.paired_inward = bool(
                    dual_inward
                    and (z is None or float(z) >= .74)
                    and all(
                        (wz is not None and wz >= .65)
                        for wz in (_inward_reach_z(h) for h in hands.values())
                    )
                )
            else:
                self.paired_inward = False
            if self.palm_feedback and not self.paired_inward:
                self.palm_active = np.array([
                    isinstance(hands.get(side), dict)
                    and hands[side].get("frame", "O") == "O"
                    and bool(hands[side].get("waypoints"))
                    for side in ("left", "right")
                ], dtype=bool)
                zf = None if z is None else float(z)
                self.deep_low = bool(
                    self.stationary and not self.paired_reach and zf is not None and zf < .65
                    and any(
                        self.palm_active[idx]
                        and isinstance(hands[side]["waypoints"][-1], dict)
                        and isinstance(hands[side]["waypoints"][-1].get("pos"), (list, tuple, np.ndarray))
                        and len(hands[side]["waypoints"][-1]["pos"]) >= 3
                        and float(hands[side]["waypoints"][-1]["pos"][2]) < zf + .02
                        for idx, side in enumerate(("left", "right"))
                    )
                )
            else:
                self.palm_active.fill(False)
                self.deep_low = False
        self.low = None if z is None else z < .70
        self.retreat_rise = retreat_rise
        self.side = None
        if retreat_rise or side_carry:
            c, s = np.cos(yaw), np.sin(yaw)
            delta = np.array([[c, -s], [s, c]]) @ self.move["target_xy"]
            distance = np.linalg.norm(delta)
            if side_carry:
                self.side = delta / distance, distance
            if retreat_rise:
                self.forward = np.array([c, s])
                self.retreat_xy = delta
                self.lead_limit = .07 / distance
                self.retreat_tick = 0

    def _brake_side(self, window, result, error):
        """Ease the last lateral weight transfer only when the body is on pace."""
        direction, distance = self.side
        travel = (window[:, 0, :2] - self.start_xy) @ direction
        lag = error @ direction
        if distance <= .56 or travel[0] <= .6 * distance or lag >= .045:
            return
        # Follow the original path up to the destination. Bound the remaining
        # sway at 25 mm, fading out as the estimated lag grows from 20 to 45 mm.
        excess = np.maximum(0., travel - distance)
        u = min(1., (.045 - lag) / .025)
        trim = (excess - .025 * np.tanh(excess / .025)) * u * u * (3. - 2.*u)
        result[:, :4, :2] -= trim[:, None, None] * direction

    def _lead_retreat(self, window, result, idle):
        """Lead the closing foot and the pelvis through a rapid backward weight transfer."""
        if idle:
            # An interrupted transfer lands the feet from the last received
            # preview. Do not inject a new push into the landing or its suffix.
            self.retreat_rise = 0.
            return
        if np.array_equal(window[:-1, :, :2], window[1:, :, :2]):
            return
        x = self.move["target_xy"][0]
        progress = np.clip((window[:, 0, :2] - self.start_xy) @ self.forward / x, 0., 1.)
        # A planted foot has no advance, even with a split stance or a turn.
        swing = (window[:, 4:, :2] - window[:1, 4:, :2]) @ self.forward / x
        # Temper the upper-body lead while support transfers between staggered
        # feet. Project along the current heading to remove the stance width.
        forward = quat_to_mat(window[0, 0, 3:])[:2, 0]
        stagger = abs((window[0, 4, :2] - window[0, 5, :2]) @ forward / x)
        ticks = np.arange(len(window))
        u = np.clip((ticks + self.retreat_tick) / 20., 0., 1.)
        ramp = u*u*(3. - 2.*u)
        lead = np.empty(window.shape[:2])
        transfer = .22 * min(1., stagger) * (1. - np.exp(-ticks / 3.))
        lead[:, :4] = (progress * ramp - progress[0] * ramp[0] - transfer)[:, None] * (.42 * self.retreat_rise)
        # On a paired carry the torso is still straightening. Advance the
        # swinging foot a little further, keeping the planted foot fixed.
        lead[:, 4:] = np.maximum(swing, 0.) * ramp[:, None] * (self.foot_gain * self.retreat_rise)
        amount = np.clip(lead, -self.lead_limit, self.lead_limit)
        result[:, :, :2] += amount[..., None] * self.retreat_xy
        self.retreat_tick += 1

    def _pause(self, window):
        if self.landing is not None and self.resume_step:
            self.landing = None  # A second interruption needs a fresh plan.
        if self.landing is None:
            if self.previous is None or np.max(np.abs(self.previous[0, :, :3] - self.previous[-1, :, :3])) <= 1.e-4:
                return window
            # Use the last received sample plus all ten future ticks. The
            # foot lands level at the end of that 200 ms preview.
            plan = self.previous.copy()
            floor = plan[-1, 4:, 2].min()
            moving = plan[:, 4:, 2].max(axis=0) > floor + .008
            ramp = np.linspace(0., 1., len(plan)) ** 2
            # The preview may include future liftoff while both feet are still planted.
            plan[:, 4:, 2] = np.maximum(floor, plan[:, 4:, 2] - ramp[:, None] * (plan[-1, 4:, 2] - floor))
            for foot in (4, 5):
                if not moving[foot - 4]:
                    continue
                rot = quat_to_mat(plan[-1, foot, 3:])
                half_yaw = .5 * np.arctan2(rot[1, 0], rot[0, 0])
                level = np.array([np.cos(half_yaw), 0., 0., np.sin(half_yaw)])
                q = plan[:, foot, 3:]
                sign = np.where(q @ level < 0., -1., 1.)
                q += (sign[:, None] * level - q) * ramp[:, None]
                q /= np.linalg.norm(q, axis=1, keepdims=True)
            self.landing = plan
            self.idle_step = self.resume_step = 0
        self.idle_step += 1
        return self.landing[np.minimum(self.idle_step + np.arange(11), len(self.landing) - 1)]

    def _splice(self, window, idle):
        if idle:
            window = self._pause(window)
        elif self.landing is not None:
            # Resume the same stream. A new command calls begin() and discards
            # the landing instead. Do not step back through the consumed preview.
            elapsed = min(self.idle_step, len(self.landing) - 1)
            t = self.resume_step + np.arange(11)
            fade = max(1., 2. * elapsed / 3.)
            # A short suffix can reach a padded endpoint within the preview.
            # Never substitute a landing for that endpoint.
            changed = np.any(window[1:] != window[:-1], axis=(1, 2))
            if not changed[-1]:
                endpoint = int(np.flatnonzero(changed)[-1] + 1) if changed.any() else 0
                fade = min(fade, (self.resume_step + endpoint) * .5)
            if fade > 0:
                a = np.clip(t / fade - 1., 0., 1.)
                window = window.copy()
                _blend(self.landing[elapsed], window, (a * a * (3 - 2 * a))[:, None, None])
            self.resume_step += 1
            if self.resume_step >= 2. * fade:
                self.landing = None
        if self.previous is not None:
            prev = self.previous[1:]
            if not np.array_equal(prev, window[:-1]):
                window = window.copy()
                weights = self.weights
                if (self.rise_z is not None and self.retreat_rise and self.retreat_tick < 2
                        and self.height < -.05 and not idle):
                    # The new command starts at the measured pelvis. When it
                    # is well above the compensated crouch, ease the body
                    # through that gap without delaying the hands or feet.
                    prior_z = max(.542, self.previous[0, 0, 2] + self.height)
                    u = np.clip((window[0, 0, 2] - prior_z - .08) / .02, 0., 1.)
                    if u > 0.:
                        gain = 1. - .58 * u * u * (3. - 2. * u)
                        weights = np.broadcast_to(weights, prev.shape[:2] + (1,)).copy()
                        weights[:, :2] *= gain
                        _blend(prev[-1:, :2], window[-1:, :2], gain)
                _blend(prev, window[:-1], weights)
        self.previous = window.copy()
        return window

    def condition(self, window, joints, attitude, *, idle):
        if self.odom is None:
            return self._splice(window, idle)
        position = self.odom.update(joints, attitude)
        first = self.start_xy is None
        if self.palm_feedback:
            if first:
                if (self.previous is not None and self.prev_odom_xy is not None
                        and self.prev_ref_pelvis_xy is not None):
                    # Rebase the incoming command into the continuous odometric
                    # frame so simulator world-XY reanchoring across commands
                    # cannot leak into spliced futures, governor, or policy.
                    self.origin_shift = (
                        self.prev_ref_pelvis_xy + (position[:2] - self.prev_odom_xy)
                    ) - window[0, 0, :2]
                else:
                    self.origin_shift = np.zeros(2)
            if np.any(self.origin_shift):
                window = window.copy()
                window[:, :, :2] += self.origin_shift
        if first:
            # The local origin belongs to the incoming command, before smoothing.
            self.start_xy = window[0, 0, :2].copy()
            self.start_odometry = position[:2].copy()
            if self.rise_z is not None:
                # With both wrists held at a fixed height, the tracker can keep
                # the knees bent as the requested pelvis rises up to the hands.
                z = window[0, 0, 2]
                wrists = window[0, 2:4, 2]
                rise = np.clip((self.rise_z - z - .035) / .045, 0., 1.)
                low = np.clip((self.rise_z + .085 - wrists.mean()) / .065, 0., 1.)
                self.rise_bias = rise * low
            if self.low is None:  # An omitted height keeps the current pose, including a crouch.
                self.low = window[0, 0, 2] < .70
            # Repeated reaches re-anchor the next command at the measured
            # pelvis. Do not accumulate a backward lean behind planted feet.
            feet = self.odom.fk.xpos[self.odom.feet]
            if self.stationary and not self._pure_close_hold and abs(feet[0, 2] - feet[1, 2]) <= .03:
                heading = yaw_mat(quat_to_mat(attitude))[:2, :2]
                ahead, side = feet[:, :2].mean(axis=0) @ heading
                # A long one-handed reach can unload one leg. Re-centre
                # laterally only while easing out of a rearward lean.
                dx = np.clip(ahead - .020, 0., .015)
                limit = min(.010, 2. * dx)
                dy = np.clip(side - np.clip(side, -.015, .015), -limit, limit)
                goal = heading @ [dx, dy]
                self.balance_goal = goal * (.015 / max(.015, np.linalg.norm(goal)))
        # _splice may consume a one-frame suffix and clear landing immediately.
        resuming = not idle and self.landing is not None and self.resume_step == 0
        palm_resuming = (not idle) and (resuming or self.was_idle)
        raw_window = window
        window = self._splice(window, idle)

        # Only condition the copy. The next splice must never feed back a
        # correction from the previous preview.
        result = window.copy()
        velocity = np.zeros(2)
        if self.move and not idle:
            xy = self.move.get("target_xy")
            x, y = (0., 0.) if xy is None else xy
            gain = 3.
            if x > .08 and x > 2 * abs(y):
                gain = .6
            elif x < -.08 and -x > 2 * abs(y):
                gain = 5.
            elif abs(y) > 2 * abs(x):
                gain = 3.5
            travel = window[0, 0, :2] - self.start_xy
            if max(abs(x), abs(y)) > .08:
                progress = np.linalg.norm(travel) / max(.3, np.hypot(x, y))
                gain += 3. * np.clip((progress - .55) / .40, 0., 1.)
            error = travel - (position[:2] - self.start_odometry)
            velocity = np.clip(gain * error, -.22, .22)
            if self.side is not None:
                self._brake_side(window, result, error)
        self.velocity += .14 * (velocity - self.velocity)
        # Apply odometry feedback only to future horizontal samples.
        result[1:, :, :2] += self.future_s * self.velocity
        # Freeze the offset across a stream pause, its first resumed sample,
        # or a v2 pure-close hold. Never move the palms or ankles with the torso.
        if not (first or idle or resuming or self._pure_close_hold):
            delta = self.balance_goal - self.balance
            self.balance += min(.1, .00085 / max(1.e-6, np.linalg.norm(delta))) * delta
        result[:, :2, :2] += self.balance
        if self.retreat_rise:
            self._lead_retreat(window, result, idle)
        # Once the preview is consumed, a persistent error in the separation of
        # the planted feet can make the knees oscillate. Match the measured
        # separation gradually without moving the stance midpoint or the goal.
        correction = 0. if self.move else self.stance
        auto_move = bool(self.move) and self.move.get("footsteps") is None
        landed = self.landing is None or self.idle_step >= len(self.landing)
        # During a rising retreat the requested wait can already be part of
        # the active stream. Begin settling once the complete preview is still.
        at_rest = (self.retreat_rise and self.retreat_tick
                   and np.ptp(window[:, :, :3], axis=0).max() < 1.e-4)
        if (idle or at_rest) and auto_move and landed:
            feet = self.odom.fk.xpos[self.odom.feet, :2]
            delta = feet - (window[0, 4:, :2] - window[0, 0, :2])
            delta -= delta.mean(axis=0)
            correction = .85 * np.clip(delta, -.05, .05)
        # Do not change stance, height, or pitch compensations on the first
        # resumed sample or during a v2 pure-close hold.
        if not resuming and not self._pure_close_hold:
            self.stance += np.clip(.12 * (correction - self.stance), -.002, .002)
            # Two high wrists can keep the knees extended in a crouch. Use
            # encoder height feedback for depth, but schedule pitch solely
            # from the reference. Feeding height error into both can oscillate.
            z = window[0, 0, 2]
            raised = np.clip((window[0, 2:4, 2].min() - z) / .08, 0., 1.) if self.paired_reach else 0.
            target = 0.
            if self.low or raised:
                if self.palm_feedback and self.deep_low and not self.paired_reach:
                    ez = z - position[2]
                    if not (first or idle):
                        eff_z = ez - np.sign(ez) * .003 if abs(ez) > .003 else 0.
                        z_step = .0004 if self.palm_still.max() > 4 else .001
                        self.height_int = float(np.clip(
                            self.height_int + np.clip(.12 * eff_z - .005 * self.height_int, -z_step, z_step),
                            -.032, .015,
                        ))
                    target = np.clip(4.5 * ez + self.height_int, -.072, .045)
                else:
                    target = np.clip((2.5 + 5.5 * raised) * (z - position[2]), -.045 * (1 + raised), .045)
            self.height += np.clip(.14 * (target - self.height), -.0024, .0024)
            pitch = raised * np.clip((.75 - z) / .08, 0., 1.) if raised else 0.
            if self.rise_bias:
                pitch = -self.rise_bias * np.clip((window[-1, 0, 2] - .66) / .08, 0., 1.)
            # High palms need more wrist pitch, without further torso lean.
            wrist = pitch
            if pitch > 0.:
                u = np.clip((window[0, 2:4, 2].min() - z - .18) / .06, 0., 1.)
                wrist *= 1. + .5 * u * u * (3. - 2. * u)
            self.wrist_pitch = max(0., self.wrist_pitch + np.clip(.28 * (wrist - self.wrist_pitch), -.044, .044))
            self.reach_pitch += np.clip(.28 * (pitch - self.reach_pitch), -.044, .044)
        if abs(self.reach_pitch) > 1.e-5:
            half = np.deg2rad(-3. * self.reach_pitch)
            # Counter lean on the rise without rotating the carried palms.
            result[:, 1, 3:] = quat_mul(result[:, 1, 3:], [np.cos(half), 0., np.sin(half), 0.])
            if self.reach_pitch < 0.:
                result[:, 2:4, 2] -= .018 * self.reach_pitch
        if self.wrist_pitch > 1.e-5:
            half = np.deg2rad(-3. * self.wrist_pitch)
            result[:, 2:4, 3:] = quat_mul(result[:, 2:4, 3:], [np.cos(half), 0., np.sin(half), 0.])
        result[:, 4:, :2] += self.stance
        z = window[:, 0, 2]
        if self.palm_feedback:
            if not palm_resuming and not self._pure_close_hold:
                target_floor = .505 if (self.deep_low and not self.paired_reach) else .542
                self.z_floor += float(np.clip(target_floor - self.z_floor, -.0024, .0024))
                for idx in (0, 1):
                    b = 2 + idx
                    low_active = (
                        not self.paired_reach
                        and self.palm_active[idx]
                        and raw_window[0, b, 2] < raw_window[0, 0, 2] + .02
                    )
                    target_follow = 0. if low_active else .45
                    self.wrist_z_follow[idx] += float(np.clip(target_follow - self.wrist_z_follow[idx], -.03, .03))
            z_floor = self.z_floor
        else:
            z_floor = .542
        dz = np.clip(self.height, min(0., z_floor - z.min()), max(0., .838 - z.max()))
        result[:, :2, 2] += dz
        palm_v3_plus = self.palm_v3 or self.palm_v4
        palm_damped = self.palm_v2 or palm_v3_plus
        palm_suppressed = self.paired_reach or (palm_damped and self.paired_inward)
        if palm_damped and self.palm_offsets is not None:
            # Pure proprioceptive (encoder + attitude scratch-FK) pelvis-body-frame
            # palm oscillation monitor. Transforming into the pelvis body frame
            # removes both foot-odometry micro-steps and rigid-body pelvis rotation,
            # and gating on active/compensated hands prevents cross-command bleed.
            R_pel_T = quat_to_mat(attitude).T
            R_ref0_T = quat_to_mat(window[0, 0, 3:]).T
            R_ref1_T = quat_to_mat(window[1, 0, 3:]).T
            est_palms_local = np.empty((2, 3), dtype=float)
            vel_local = np.zeros((2, 3), dtype=float)
            g_v2 = np.ones(2, dtype=float)
            hz_hi = .35 if palm_v3_plus else .38
            hz_span = .06 if palm_v3_plus else .08
            for idx in (0, 1):
                bid = int(self.wrists[idx])
                b = 2 + idx
                p_off = self.palm_offsets[idx]
                z_rel = float(window[0, b, 2] - window[0, 0, 2])
                est_palms_local[idx] = R_pel_T @ (
                    self.odom.fk.xpos[bid] + self.odom.fk.xmat[bid].reshape(3, 3) @ p_off
                )
                hand_monitored = (
                    not palm_suppressed
                    and not self._pure_close_hold
                    and (not palm_v3_plus or z_rel > .25)
                    and (self.palm_active[idx] or np.any(self.palm_corr[idx]) or np.any(self.palm_rot_corr[idx]))
                )
                if self.prev_est_palm_local is not None:
                    v_cur = (est_palms_local[idx] - self.prev_est_palm_local[idx]) / .02
                    vel_local[idx] = v_cur
                    if hand_monitored:
                        meas_vel = float(np.linalg.norm(v_cur))
                        rp0 = R_ref0_T @ (
                            (window[0, b, :3] - window[0, 0, :3]) + quat_to_mat(window[0, b, 3:]) @ p_off
                        )
                        rp1 = R_ref1_T @ (
                            (window[1, b, :3] - window[1, 0, :3]) + quat_to_mat(window[1, b, 3:]) @ p_off
                        )
                        ref_vel = float(np.linalg.norm(rp1 - rp0)) / .02
                        reversing = False
                        if self.prev_palm_vel_local is not None:
                            v_prev = self.prev_palm_vel_local[idx]
                            pv_norm = float(np.linalg.norm(v_prev))
                            # True velocity direction reversal (> 90 deg) above noise floor
                            if pv_norm > .10 and meas_vel > .10 and float(np.dot(v_cur, v_prev)) < 0.:
                                reversing = True
                        still_hold = ref_vel < .04 and (idle or self.palm_still[idx] > 2)
                        if reversing or still_hold:
                            excess_v = max(0., meas_vel - max(ref_vel, .05) - .08)
                        else:
                            excess_v = 0.
                        self.osc_ema[idx] = .75 * self.osc_ema[idx] + .25 * excess_v
                    else:
                        self.osc_ema[idx] = 0.
                # Smooth high-Z workspace taper: v2 [0.30, 0.38] m; v3 [0.29, 0.35] m
                # (100% gain at shelf grasp z_rel <= 0.29 m, 0.0 by high carry z_rel >= 0.35 m).
                u_hz = float(np.clip((hz_hi - z_rel) / hz_span, 0., 1.))
                g_high = u_hz * u_hz * (3. - 2. * u_hz)
                u_osc = float(np.clip((.18 - self.osc_ema[idx]) / .10, 0., 1.))
                g_osc = u_osc * u_osc * (3. - 2. * u_osc)
                g_v2[idx] = min(g_high, g_osc)
            if self.prev_est_palm_local is not None:
                self.prev_palm_vel_local = vel_local
            self.prev_est_palm_local = est_palms_local
        else:
            g_v2 = np.ones(2, dtype=float)

        if self.palm_feedback and self.palm_offsets is not None and not palm_suppressed:
            for idx in (0, 1):
                result[:, 2 + idx, 2] += self.wrist_z_follow[idx] * dz
            if not (first or idle or palm_resuming) and self.palm_active.any():
                # Compute palm residual strictly in the command-relative frame
                # (unblended raw_window minus start_xy vs odometry delta) so
                # cross-command simulator XY reanchoring cannot leak into feedback.
                rel_pelvis = np.array([
                    position[0] - self.start_odometry[0],
                    position[1] - self.start_odometry[1],
                    position[2],
                ])
                if self.move:
                    base_speed = float(np.linalg.norm(raw_window[-1, 0, :2] - raw_window[0, 0, :2])) / .20
                    u_b = float(np.clip((.30 - base_speed) / .22, 0., 1.))
                    g_base = u_b * u_b * (3. - 2. * u_b)
                else:
                    g_base = 1.
                for idx in (0, 1):
                    if not self.palm_active[idx]:
                        continue
                    b = 2 + idx
                    hand_speed = float(np.linalg.norm(raw_window[-1, b, :3] - raw_window[0, b, :3])) / .20
                    if self.move:
                        self.palm_still[idx] = 0
                        u_h = float(np.clip((.38 - hand_speed) / .30, 0., 1.))
                        gate = g_base * (.25 + .75 * u_h * u_h * (3. - 2. * u_h))
                        kp_pos, max_step = .16, .0018
                        kp_rot, max_step_r = .14, .0055
                    else:
                        self.palm_still[idx] = int(self.palm_still[idx]) + 1 if hand_speed < .015 else 0
                        if self.palm_still[idx] > 0:
                            s = min(1., self.palm_still[idx] / 6.)
                            calm = s * s * (3. - 2. * s)
                            gate = 1.
                            kp_pos = .14 * (1. - calm) + .08 * calm
                            max_step = .0012 * (1. - calm) + .00030 * calm
                            kp_rot = .13 * (1. - calm) + .07 * calm
                            max_step_r = .0040 * (1. - calm) + .0014 * calm
                        else:
                            u_h = float(np.clip((.50 - hand_speed) / .42, 0., 1.))
                            gate = .60 + .40 * u_h * u_h * (3. - 2. * u_h)
                            kp_pos, max_step = .14, .0014
                            kp_rot, max_step_r = .13, .0045
                    gv = float(g_v2[idx]) if palm_damped else 1.
                    if palm_damped and gv <= 1.e-6:
                        continue
                    bid = int(self.wrists[idx])
                    p_off = self.palm_offsets[idx]
                    max_pc = .036 * gv if palm_damped else .036
                    if not (palm_damped and float(np.linalg.norm(self.palm_corr[idx])) > max_pc):
                        est_palm = rel_pelvis + self.odom.fk.xpos[bid] + self.odom.fk.xmat[bid].reshape(3, 3) @ p_off
                        ref_wrist_rel = raw_window[0, b, :3].copy()
                        ref_wrist_rel[:2] -= self.start_xy
                        ref_palm = ref_wrist_rel + quat_to_mat(raw_window[0, b, 3:]) @ p_off
                        err = ref_palm - est_palm
                        norm = float(np.linalg.norm(err))
                        eff = err * ((norm - .0020) / norm) if norm > .0020 else np.zeros(3)
                        step_vec = gate * gv * kp_pos * eff - .005 * self.palm_corr[idx]
                        step_norm = float(np.linalg.norm(step_vec))
                        if step_norm > max_step:
                            step_vec *= max_step / step_norm
                        cand = self.palm_corr[idx] + step_vec
                        cand_norm = float(np.linalg.norm(cand))
                        if cand_norm > max_pc:
                            cand *= max_pc / cand_norm
                        self.palm_corr[idx] = cand
                    # Bounded SO(3) palm orientation residual, applied around the palm center.
                    max_rc = .14 * gv if palm_damped else .14
                    if not (palm_damped and float(np.linalg.norm(self.palm_rot_corr[idx])) > max_rc):
                        q_err = quat_mul(raw_window[0, b, 3:], quat_conj(self.odom.fk.xquat[bid]))
                        rv = _quat_to_rotvec(q_err)
                        rn = float(np.linalg.norm(rv))
                        eff_r = rv * ((rn - .026) / rn) if rn > .026 else np.zeros(3)
                        step_r = gate * gv * kp_rot * eff_r - .005 * self.palm_rot_corr[idx]
                        srn = float(np.linalg.norm(step_r))
                        if srn > max_step_r:
                            step_r *= max_step_r / srn
                        cand_r = self.palm_rot_corr[idx] + step_r
                        crn = float(np.linalg.norm(cand_r))
                        if crn > max_rc:
                            cand_r *= max_rc / crn
                        self.palm_rot_corr[idx] = cand_r
            if palm_damped and not self._pure_close_hold:
                # Single per-tick rate-limited bleed applied uniformly on both
                # active and idle ticks whenever high-Z or oscillation damping
                # lowers the allowable envelope below the entry correction.
                for idx in (0, 1):
                    gv = float(g_v2[idx])
                    self.palm_corr[idx] = _bleed_norm(self.palm_corr[idx], .036 * gv, .0008)
                    self.palm_rot_corr[idx] = _bleed_norm(self.palm_rot_corr[idx], .14 * gv, .003)
            for idx in (0, 1):
                b = 2 + idx
                if np.any(self.palm_rot_corr[idx]):
                    dq = _rotvec_to_quat(self.palm_rot_corr[idx])
                    old_q = result[:, b, 3:].copy()
                    new_q = quat_mul(dq[None], old_q)
                    pivot = (quat_to_mat(old_q) - quat_to_mat(new_q)) @ self.palm_offsets[idx]
                    result[:, b, :3] += pivot
                    result[:, b, 3:] = new_q
                result[:, b, :3] += self.palm_corr[idx]
        elif self.palm_feedback:
            for idx in (0, 1):
                result[:, 2 + idx, 2] += self.wrist_z_follow[idx] * dz
        else:
            result[:, 2:4, 2] += .45 * dz
        self.was_idle = bool(idle)
        self.prev_odom_xy = position[:2].copy()
        self.prev_ref_pelvis_xy = self.previous[0, 0, :2].copy() if self.previous is not None else None
        return result
