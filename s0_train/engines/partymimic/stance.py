"""Opt-in PartyMimic stance training. No new inference channels or changes to task rewards."""

from __future__ import annotations

import torch

from .mdp import unflatten_state
from .motion import CONTROL_DT


class FixedStance:
    """Exact base/torso/ankle holds in the compact dual reference. Wrists may change."""

    def __init__(self, motion):
        self.motion = motion
        pos, quat = motion._r_task_pos_sparse, motion._r_task_quat_sparse
        if pos is None or quat is None or not len(pos):
            raise ValueError("stance training requires dual references")
        self.same = torch.zeros(len(pos), device=pos.device, dtype=torch.bool)
        bodies = torch.tensor([0, 1, 4, 5], device=pos.device)
        for start in range(1, len(pos), 262144):
            end = min(start + 262144, len(pos))
            valid = self.same[start:end]
            valid.fill_(True)
            for data in (pos, quat):
                x = data[start - 1:end].index_select(1, bodies)
                valid.logical_and_((x[1:] == x[:-1]).all(dim=(1, 2)))

    def __call__(self, f):
        m = self.motion
        cid = m.clip_id[f.long()].long()
        offset = m._clip_task_offset[cid].long()
        i = f.long() - m.clip_start[cid]
        valid = (offset >= 0) & (i > 0)
        return valid & self.same[torch.where(valid, offset + i, 0)]


# The raw localization state remains the first part of the replayed state.
# Append the previous ten XY samples and a quiet counter (-1 for disabled episodes).
PRIOR_DIM = 21


@torch.no_grad()
def advance_prior(prev, packet, fixed, gyro, qd, *, reset=None, enable=None):
    """C4d velocity branch only. Sample enable at reset, never from future motion."""
    old = prev[:, :9]
    ticks = prev[:, -1:]
    if reset is not None:
        if enable is None:
            enable = torch.rand_like(ticks) < .5
        ticks = torch.where(reset[:, None], torch.where(enable, 0., -1.), ticks)
        fixed = fixed & ~reset
    history = prev[:, -PRIOR_DIM:-1].reshape(-1, 10, 2)
    xy = packet[:, :2]
    quiet = (
        fixed[:, None] & (packet[:, 4:5] == 1) & (old[:, 4:5] == 1)
        & ((xy - old[:, :2]).square().sum(-1, True) <= .006**2)
        & ((xy - history[:, 0]).square().sum(-1, True) <= .006**2)
        & (packet[:, 6:9].square().sum(-1, True) <= .04**2)
        & (gyro.square().sum(-1, True) <= .20**2)
        & (qd.square().mean(-1, True) <= .4**2)
    )
    shifted = torch.cat((history[:, 1:], xy[:, None]), 1)
    hist = torch.where(quiet.unsqueeze(-1), shifted, xy[:, None])
    ticks = torch.where(ticks < 0, -1., torch.where(quiet, (ticks + 1).clamp_max(10), 0.))
    return torch.cat((packet, hist.flatten(1), ticks), -1)


def apply_prior(o, ticks):
    """Apply after observation noise. Preserve every other actor input, including vertical velocity."""
    return torch.cat((o[..., :-17], torch.where(ticks >= 10, 0., o[..., -17:-15]), o[..., -15:]), -1)


LAG = 49  # Predicted tick +1 is exactly 50 ticks after the real ankle anchor.


def drift_penalty(mdp, fixed, buffer, s, states, frames, survival, gamma):
    """Actor-only auxiliary on imagined ankle XY drift. Never read future replay transitions."""
    horizon, batch = survival.shape
    age, env, f = s["age"], s["env"], s["f"].long()
    m = fixed.motion
    feet = mdp.feet
    with torch.no_grad():
        lag = torch.arange(LAG, -1, -1, device=f.device)[:, None]
        rows = buffer._row((age - lag).clamp_min(0))
        history = buffer.data["s"][rows, env]
        past = buffer.data["f"][rows, env].long()
        start = (age >= LAG) & (buffer.data["ep_step"][rows[-1], env] >= LAG)
        start &= ~buffer.data["cut"][rows[:-1], env].any(0)
        start &= (past == f - lag).all(0) & fixed(past[1:]).all(0)
        start &= (m.ref_contact[past].amin(dim=(0, 2)) > .5)
        target = m.task_lookup(f)[1][:, 0, :2]
        start &= ((history[..., :2] - target).square().sum(-1) <= .020**2).all(0)
        start &= (history[..., 7:10].square().sum(-1) <= .05**2).all(0)
        p, R, _, gyro, q, qd = unflatten_state(history)
        start &= (gyro.square().sum(-1) <= .20**2).all(0) & (qd.square().mean(-1) <= .40**2).all(0)
        # Use the same ankle-height proxy as the contact term of the task reward.
        # A single lifted foot anywhere in the history invalidates its old anchor.
        real = mdp.kin.pose(R, q, feet)[0] + p.unsqueeze(-2)
        start &= (real[..., 2] <= m.ref_floor[past] + m.ref_margin).all(dim=(0, 2))
        anchor = real[0]
    ankles = mdp.kin.pose(states[1], states[4], feet)[0] + states[0].unsqueeze(-2)
    with torch.no_grad():
        valid = fixed(frames) & (m.ref_contact[frames] > .5).all(-1)
        valid &= (ankles[..., 2] <= m.ref_floor[frames] + m.ref_margin).all(-1)
        valid &= (states[2].square().sum(-1) <= .05**2)
        valid &= (states[3].square().sum(-1) <= .20**2) & (states[5].square().mean(-1) <= .40**2)
        valid = valid.view(horizon, batch)
        valid &= ((states[0][:, :2].view(horizon, batch, 2) - target).square().sum(-1) <= .020**2)
        # Stay off after the first motion, disturbance or command change.
        valid = start & ((~valid).int().cumsum(0) == 0)
        disc = gamma ** torch.arange(horizon, device=f.device, dtype=torch.float32)[:, None]
    delta = ankles[..., :2].reshape(horizon, batch, 2, 2) - anchor[..., :2]
    d2 = delta.square().sum(-1)
    cost = (d2 / (d2 + .002**2)).mean(-1)
    loss = (valid * disc * survival.detach() * cost).sum(0).mean() * CONTROL_DT
    return loss, valid.float().mean(), start.float().mean()
