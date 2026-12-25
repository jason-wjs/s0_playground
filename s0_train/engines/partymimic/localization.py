"""Causal, batched counterpart to SimulatedLocalizationFeed + GlobalLocEstimator.

Only the first nine floats of each row are sensor outputs. The rest is simulator
state, carried through replay and then advanced on imagined states. One clip
episode corresponds to one continuous command in the training world frame.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from s0_bridge.agent_api.motion_preview import _sole_points

from .rotations import mv3


class TemporalLocalization:
    def __init__(self, robot, kin, drop_prob, *, registered_origin_xy=False, fake_drift_prob=0.0):
        self.kin = kin
        self.drop_prob = float(drop_prob)
        self.registered_origin_xy = registered_origin_xy
        self.fake_drift_prob = float(fake_drift_prob)
        if not (0.0 <= self.drop_prob <= 1.0):
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")
        if not (0.0 <= self.fake_drift_prob <= 1.0):
            raise ValueError(f"fake_drift_prob must be in [0, 1], got {fake_drift_prob}")
        if self.fake_drift_prob > 0.0 and (self.drop_prob + self.fake_drift_prob >= 1.0):
            raise ValueError(
                f"drop_prob ({self.drop_prob}) + fake_drift_prob ({self.fake_drift_prob}) must be < 1.0"
            )
        feet = ("left_ankle_roll_link", "right_ankle_roll_link")
        self.feet = [robot.tracked_bodies.index(b) for b in feet]
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        points, radii = zip(*(_sole_points(m, m.body(b).id) for b in feet))
        self.soles = torch.tensor(np.stack(points), dtype=torch.float32, device=kin.device)
        self.radii = torch.tensor(np.stack(radii), dtype=torch.float32, device=kin.device)
        # measurement, tick, profile, bias, sensor origin, reference origin,
        # OU, packet FIFO, leg position, fused XY, neck yaw, foot up, contact points.
        self.widths = (9, 1, 1, 3, 2, 2, 4, 16, 3, 2, 1, 6, self.soles.numel())
        self.dim = sum(self.widths)
        # Nominal, stress, blackout, relocalization, oracle, unavailable, slow_fake_drift.
        constants = []
        for k in range(7):
            stress = k == 1
            fake_drift = k == 6
            decay = math.exp(-.02 / (12 if stress else 15))
            scale = math.sqrt(1 - decay**2)
            sigma = [.006, .006, .0035] if stress else ([.002, .002, .001] if fake_drift else [.0035, .0035, .0018])
            sigma.append(math.radians(.12))
            bias_xy = .016 if fake_drift else (.015 if stress else .007)
            constants.append([decay, *(v * scale for v in sigma), bias_xy,
                              math.radians(1 if stress else .5), math.radians(.30 if stress else .15)])
        self.params = torch.tensor(constants, dtype=torch.float32, device=kin.device)

    def _stance(self, R, q, prev, prev_up, leg, first):
        """Same contact weighting and toe-roll cancellation as _StanceOdometry."""
        p, rot = self.kin.pose(R, q, self.feet)
        centers = p[:, :, None] + mv3(rot[:, :, None], self.soles)
        height = centers[..., 2] - self.radii
        z = -height.amin(dim=(1, 2))[:, None]
        feet = torch.cat((centers[..., :2], (height + z[:, :, None])[..., None]), -1)
        prev = prev.view_as(feet)
        gap = torch.maximum(feet[..., 2], prev[..., 2])
        w = torch.exp((gap.amin(dim=(1, 2), keepdim=True) - gap) / .00025)
        roll = mv3(rot, prev_up.view(-1, 2, 3))[:, :, None, :2]
        delta = feet[..., :2] - prev[..., :2] - self.radii[..., None] * roll
        dxy = -(w[..., None] * delta).sum(dim=(1, 2)) / w.sum(dim=(1, 2))[:, None]
        dxy = torch.where(first, 0., dxy)
        leg_next = torch.cat((leg[:, :2] + dxy, z), -1)
        return leg_next, rot[:, :, 2].flatten(1), feet.flatten(1)

    @torch.no_grad()
    def step(self, state, p, R, q, *, reset=None, ref_xy=None, neck=None, uniform=None, normal=None):
        """q is the encoder reading (including calibration error), p drives only the simulated sensor."""
        if reset is not None:
            state = torch.where(reset[:, None], 0., state)
        (obs, tick, profile, bias, origin, ref, ou, fifo, leg, fused, yaw_neck, up, contact) = state.split(self.widths, -1)
        first = tick == 0
        if reset is not None:
            # With 10% complete outage, optionally carve out fake_drift_prob for slow 10-18mm fake-drift ramp episodes.
            u = torch.rand_like(p) if uniform is None else uniform
            avail = max(1. - self.drop_prob, 1e-6)
            fd_cut = max(avail - self.fake_drift_prob, 1e-6)
            bucket = (u[:, :1] * 9 / fd_cut).floor()
            k = torch.where(u[:, :1] >= avail, 5., torch.where(u[:, :1] >= fd_cut, 6., (bucket - 4).clamp(0, 4)))
            profile = torch.where(first, k, profile)
            angle = u[:, 1:2] * (2 * math.pi)
            direction = torch.cat((angle.cos(), angle.sin(), torch.where(u[:, 2:3] < .5, -1., 1.)), -1)
            bias = torch.where(first, direction, bias)
            origin = torch.where(first, p[:, :2], origin)
            # Diagnostic only. Give the simulated map a perfect initial XY
            # registration once per reset. All later packet errors, delays,
            # velocity estimates and frame changes follow the common path.
            ref = torch.where(first, p[:, :2] if self.registered_origin_xy else ref_xy, ref)
            yaw_neck = neck  # In imagination, hold the last measured auxiliary yaw.
        params = self.params[profile[:, 0].long()]
        stress, clean = profile == 1, profile == 4
        tick = tick + 1
        leg1, up, contact = self._stance(R, q, contact, up, leg, first)
        dleg = torch.where(first, 0., leg1 - leg)
        noise = torch.randn_like(ou) if normal is None else normal
        ou = params[:, :1] * ou + params[:, 1:5] * noise
        ramp = torch.where(profile == 6, (tick / 100).clamp_max(1), (tick / 50).clamp_max(1))
        jump = (profile == 3) & (tick >= 120)
        xy = p[:, :2] - origin
        z = p[:, 2:3]
        sensor_xy = xy + bias[:, :2] * params[:, 5:6] * ramp + ou[:, :2]
        sensor_xy = sensor_xy + torch.cat((jump * .04, jump * .03), -1)
        yaw = bias[:, 2:3] * params[:, 6:7] * ramp + params[:, 7:8] * yaw_neck + ou[:, 3:4]
        yaw = yaw + jump * math.radians(3)
        # Store XY relative to stance odometry at exposure, so compensation
        # at delivery requires only the current stance and a delayed packet.
        packet = torch.cat((sensor_xy - leg1[:, :2], z + ou[:, 2:3], yaw), -1)
        delayed = torch.where(stress, fifo[:, 12:16], fifo[:, 4:8])
        fifo = torch.cat((packet, fifo[:, :12]), -1)
        phase = tick % 300
        blackout = (profile == 2) & (phase >= 90) & (phase < 140)
        age = torch.where(stress, 4 + (tick - 5) % 3, 2.)
        ready = (tick > torch.where(stress, 4., 2.)) & ~blackout & (profile != 5)
        fresh = (ready & (age <= 5)) | clean
        # Accurate packets bypass the FIFO entirely, including its rebase
        # side effect when a genuine displacement exceeds the jump threshold.
        publish = ready & ~clean & (~stress | (age == 4))
        predicted = fused + dleg[:, :2]
        err = (delayed[:, :2] + leg1[:, :2]) - predicted
        dist = err.norm(dim=1, keepdim=True)
        rebase = publish & (obs[:, 4:5] > .5) & (dist > .03)
        step = err * (.004 / dist.clamp_min(1e-8)).clamp_max(.35)
        fused1 = predicted + torch.where(publish, torch.where(rebase, err, step), 0.)
        ref = ref - torch.where(rebase, err, 0.)
        oz = leg1[:, 2:3]
        oz = oz + torch.where(publish & ~rebase, (.25 * (delayed[:, 2:3] - oz)).clamp(-.002, .002), 0.)
        last_yaw = obs[:, 3:4]
        dyaw = (.25 * (delayed[:, 3:4] - last_yaw)).clamp(-.015, .015)
        yaw1 = torch.where(fresh, last_yaw + torch.where(publish, dyaw, 0.), .96 * last_yaw)
        velocity = .5 * obs[:, 6:9] + .5 * (dleg * 50.).clamp(-3., 3.)
        # Accurate-packet episodes still anchor at the first command and
        # derive velocities from successive packets, as in oracle_sim.
        dtrue = torch.cat((xy - fused, z - obs[:, 2:3]), -1)
        velocity = torch.where(clean, torch.where(first, 0., (dtrue * 50.).clamp(-3., 3.)), velocity)
        fused1 = torch.where(clean, xy, fused1)
        age = torch.where(clean, 0., torch.where(fresh, age * .2, 1.))
        obs = torch.cat((ref + fused1, torch.where(clean, z, oz), torch.where(clean, 0., yaw1),
                         fresh.float(), age, velocity), -1)
        return torch.cat((obs, tick, profile, bias, origin, ref, ou, fifo, leg1, fused1, yaw_neck, up, contact), -1)
