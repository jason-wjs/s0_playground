"""V5 start-time sampling is opt-in, with no extra clip or family mass."""
from types import SimpleNamespace

import pytest
import torch

from s0_train.engines.partymimic.env import _route_d_bins
from s0_train.engines.partymimic.motion import MotionLib


def test_hidden_cancel_onset_reset():
    lengths = torch.tensor([50, 110, 200, 310, 401])
    start = lengths.cumsum(0) - lengths
    bins = (lengths + 49) // 50
    clip = torch.arange(len(lengths)).repeat_interleave(bins)
    first = bins.cumsum(0) - bins
    motion = SimpleNamespace(
        names=["other", "dual_rd_stop", "dual_rd_long_crouch_rise",
               "one_rd_v5_cancel_step", "two_rd_v5_cancel_step"],
        clip_len=lengths, clip_start=start, bin_clip=clip,
        bin_start=start[clip] + 50 * (torch.arange(len(clip)) - first[clip]),
    )
    synth = clip > 0
    old = _route_d_bins(motion, synth)
    new = _route_d_bins(motion, synth, cancel_onset_reset=True)
    torch.testing.assert_close(old[clip < 3], new[clip < 3])
    for i in (3, 4):
        assert new[clip == i].sum().item() == pytest.approx(.25)
        assert new[first[i]].item() == pytest.approx(.125 + .125 / bins[i].item())
        tail = (clip == i) & (motion.bin_start > start[i])
        torch.testing.assert_close(new[tail], .5 * old[tail])
    assert new.sum().item() == pytest.approx(1.)
    synth[first[4]] = False
    with pytest.raises(ValueError, match="first bin"):
        _route_d_bins(motion, synth, cancel_onset_reset=True)
    motion.names[-2:] = ["one_rd_other", "two_rd_other"]
    with pytest.raises(ValueError, match="first bin"):
        _route_d_bins(motion, synth, cancel_onset_reset=True)


def test_joint_aux_masks_only_unannounced_windows():
    m = MotionLib.__new__(MotionLib)
    m.clip_start = torch.tensor([0, 80])
    m.clip_end = torch.tensor([79, 159])
    m.clip_id = torch.arange(2).repeat_interleave(80)
    m.q = torch.arange(320, dtype=torch.float).reshape(160, 2)
    q0 = torch.tensor([10., -5.])
    # First clip has no interruptions. Second clip stops at 20 and restarts at 50.
    f = torch.tensor([18, 79, 90, 91, 99, 100, 120, 121, 129, 130, 158])
    expected = (m.q[m.future_frames(f, 10)] - q0).flatten(1)
    pred = (expected + torch.arange(1, 12)[:, None]).requires_grad_()
    mse = (pred - expected).square()
    torch.testing.assert_close(m.joint_aux_loss(f, 10, pred, q0), mse.mean(), atol=0, rtol=0)
    m._cancel_table = torch.tensor([[-1, -1, -1], [20, 50, 0]])
    hidden = torch.tensor([False, False, False, True, True, False, False, True, True, False, False])
    loss = m.joint_aux_loss(f, 10, pred, q0)
    torch.testing.assert_close(loss, mse[~hidden].mean())
    loss.backward()
    assert (pred.grad.abs().sum(-1) == 0).equal(hidden)
    p = pred[hidden].detach().requires_grad_()
    empty = m.joint_aux_loss(f[hidden], 10, p, q0)
    empty.backward()
    assert empty.item() == 0. and p.grad.count_nonzero().item() == 0
