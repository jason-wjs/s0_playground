"""Training-only wrist loads at 50 Hz, replayable without storing future observations."""

from __future__ import annotations

import torch

from .rotations import yaw_mat


class WristLoad:
    """A 4 s pulse library indexed by the reset frame, environment and cycle.

    The two channels per wrist are heading-relative lateral and world vertical
    force (N). Only the world model and critic see them. Physics and imagination
    use the same episode clock, including across a pulse boundary.
    """

    PERIOD = 200
    PAYLOAD_CAP_KG = 1.5

    def __init__(self, limit: float, seed: int, device: str):
        # Isolate the pulse draws from the training and reset random streams.
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(9, 4096, 1, generator=gen)
        tick = torch.arange(self.PERIOD)
        start = 5 + (u[0] * 46).floor()
        stop = start + 35 + (u[1] * 95).floor()
        # Half instantaneous, half uniform 5..19 control ticks (100..380 ms).
        rise, fall = torch.where(u[2:4] < .5, 1., 5. + (30 * (u[2:4] - .5)).floor()).unbind()
        envelope = torch.minimum((tick - start + 1) / rise, (stop - tick) / fall).clamp(0., 1.)
        # Left, right, both, or an unloaded control cycle. Some cycles
        # include a sideways pull with a corresponding reduction in Fz.
        side = torch.where(u[4] < .25, (u[5] - .5) * 1.2, 0.)
        direction = torch.cat((side, -(1 - side.square()).sqrt()), -1)
        left = ((u[6] < .3) | ((u[6] >= .6) & (u[6] < .9))) * u[7].sqrt()
        right = ((u[6] >= .3) & (u[6] < .9)) * u[8].sqrt()
        magnitude = torch.cat((left, right), -1) * limit
        self.pulses = (envelope[..., None] * magnitude[:, None, :]).to(device)
        self.direction = direction.to(device)

    def sample(self, env, first_frame, step, payload):
        """Return (..., 4) forces. Do not stack an 8 N step onto a full 1.5 kg wrist."""
        key = (env * 137 + first_frame * 53 + (step // self.PERIOD) * 947) % len(self.pulses)
        magnitude = self.pulses[key, step % self.PERIOD]
        if payload is not None:
            magnitude = torch.minimum(magnitude, (self.PAYLOAD_CAP_KG - payload).clamp_min(0.) * 9.81)
        return (magnitude.unsqueeze(-1) * self.direction[key].unsqueeze(-2)).flatten(-2)

    def rollout(self, env, frame, step, payload, horizon):
        ticks = step + torch.arange(horizon + 1, device=step.device)[:, None]
        return self.sample(env, frame - step, ticks, payload)

    @staticmethod
    def wrench(force, rotation):
        """World-frame force at each wrist COM, zero extra torque. Hold for one control interval."""
        lateral, vertical = force.unflatten(-1, (2, 2)).unbind(-1)
        xy = yaw_mat(rotation)[..., None, :2, 1] * lateral.unsqueeze(-1)
        xyz = torch.cat((xy, vertical.unsqueeze(-1)), -1)
        return torch.cat((xyz, torch.zeros_like(xyz)), -1)
