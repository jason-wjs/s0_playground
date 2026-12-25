"""Unit tests for Route D stop/yaw fine tracking and stillness v4 reward terms."""
from __future__ import annotations

import torch

from s0_train.engines.partymimic.mdp import MDP, RewardCfg
from s0_train.engines.partymimic.rotations import yaw_mat


class _DummyKin:
    def __init__(self, J: int = 4):
        self.q_lo = torch.full((J,), -1.0)
        self.q_hi = torch.full((J,), 1.0)
        self.tracked_idx = [0, 1, 2, 3]
        self.body_names = ["pelvis", "torso", "left_wrist_yaw_link", "right_wrist_yaw_link"]
        self.joint_names = ["left_hip_pitch", "waist_yaw", "left_shoulder_pitch", "right_shoulder_pitch"]

    def forward(self, p, R, v, w, q, qd):
        B = p.shape[0]
        # 4 tracked bodies placed at root + small fixed offsets
        offs = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.2, 0.2], [0.0, -0.2, 0.2]])
        bp = p[:, None, :] + offs[None, :, :]
        bR = R[:, None, :, :].expand(B, 4, 3, 3).clone()
        bv = v[:, None, :].expand(B, 4, 3).clone()
        bw = w[:, None, :].expand(B, 4, 3).clone()
        return bp, bR, bv, bw


class _DummyMotion:
    def __init__(self, B: int = 2, J: int = 4):
        self.interface = "sparse5"
        self.obs_err = "none"
        self.global_err = "anchor"
        self.dual_ref = False
        self.kp = [0, 1, 2, 3]
        self.joint_names = ["left_hip_pitch", "waist_yaw", "left_shoulder_pitch", "right_shoulder_pitch"]
        self.root_p = torch.zeros(B, 3)
        self.root_p[:, 2] = 0.8
        self.root_R = torch.eye(3).expand(B, 3, 3).clone()
        self.root_v = torch.zeros(B, 3)
        self.qd = torch.zeros(B, J)
        offs = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.2, 0.2], [0.0, -0.2, 0.2]])
        self._bp = self.root_p[:, None, :] + offs[None, :, :]
        self._bR = self.root_R[:, None, :, :].expand(B, 4, 3, 3).clone()
        self._bv = torch.zeros(B, 4, 3)
        self._bw = torch.zeros(B, 4, 3)

    def bodies(self, f):
        return self._bp[f], self._bR[f], self._bv[f], self._bw[f]


def _rot_z(angle: float) -> torch.Tensor:
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_v4_gates_pelvis_damping_when_off_target():
    kin, motion = _DummyKin(), _DummyMotion(B=2)
    q0 = torch.zeros(4)
    # Env 0 is on target (0 mm), Env 1 is 40 mm off target in XY; both moving pelvis at 0.2 m/s
    p = torch.tensor([[0.0, 0.0, 0.8], [0.04, 0.0, 0.8]])
    R = torch.eye(3).expand(2, 3, 3).clone()
    v_still = torch.zeros(2, 3)
    v_move = torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]])
    w = torch.zeros(2, 3)
    q = torch.zeros(2, 4)
    qd = torch.zeros(2, 4)
    a = torch.zeros(2, 4)
    f = torch.tensor([0, 1])

    cfg_v3 = RewardCfg(w_stillness=0.85, stillness_mode="v3", stillness_floor=0.0,
                       stillness_world_w=0.5, stillness_root_gate_m=0.015, stillness_gate_m=0.02,
                       w_root_xy_fine=2.0, w_wrist_world=3.0)
    cfg_v4 = RewardCfg(w_stillness=0.85, stillness_mode="v4", stillness_floor=0.0,
                       stillness_world_w=0.5, stillness_root_gate_m=0.015, stillness_gate_m=0.02,
                       w_root_xy_fine=2.0, w_wrist_world=3.0)
    mdp_v3 = MDP(kin, motion, q0, xi_dim=4, cfg=cfg_v3)
    mdp_v4 = MDP(kin, motion, q0, xi_dim=4, cfg=cfg_v4)

    # Difference between moving and still pelvis for off-target env (index 1)
    # In v3, quiet_ref * pelvis_damp is ungated -> large penalty even at 40mm error.
    # In v4, pelvis_damp is gated by err_gate (~0 at 40mm error) -> negligible damping penalty!
    r3_s = mdp_v3.reward((p, R, v_still, w, q, qd), f, a, a)
    r3_m = mdp_v3.reward((p, R, v_move, w, q, qd), f, a, a)
    r4_s = mdp_v4.reward((p, R, v_still, w, q, qd), f, a, a)
    r4_m = mdp_v4.reward((p, R, v_move, w, q, qd), f, a, a)

    pen_v3_off = float(r3_s[1] - r3_m[1])
    pen_v4_off = float(r4_s[1] - r4_m[1])
    pen_v4_on = float(r4_s[0] - r4_m[0])
    assert pen_v4_on > pen_v4_off + 0.003, f"v4 should damp on-target more than off-target: {pen_v4_on} vs {pen_v4_off}"
    assert pen_v3_off > pen_v4_off + 0.003, f"v3 ungated penalty should exceed v4 off-target penalty: {pen_v3_off} vs {pen_v4_off}"


def test_root_yaw_fine_and_stop_boost():
    kin, motion = _DummyKin(), _DummyMotion(B=2)
    q0 = torch.zeros(4)
    p = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    R = torch.stack([_rot_z(0.0), _rot_z(0.25)], dim=0)  # Env 0 aligned, Env 1 14 deg yaw error
    v = w = torch.zeros(2, 3)
    q = qd = a = torch.zeros(2, 4)
    f = torch.tensor([0, 1])

    cfg = RewardCfg(w_root_xy_fine=2.0, w_root_yaw_fine=1.0, root_yaw_fine_std=0.05,
                    w_stop_boost=0.6, w_wrist_world=3.0)
    mdp = MDP(kin, motion, q0, xi_dim=4, cfg=cfg)
    r = mdp.reward((p, R, v, w, q, qd), f, a, a)
    assert float(r[0]) > float(r[1]) + 0.025, f"yaw fine + stop boost should reward aligned yaw: {r}"
    # max_step_reward should bound the quiet-ref boosted tracking reward
    assert float(r[0]) <= mdp.max_step_reward() + 1e-6


def test_route_d_bins_early_hold_bias():
    from s0_train.engines.partymimic.env import _route_d_bins

    class _MockMotion:
        names = ["other_clip", "dual_000001_rd_turn_stop_reach", "dual_000002_rd_long_crouch_rise"]
        # clip 0: 2 bins, clip 1: 4 bins, clip 2: 10 bins (each 50 frames)
        bin_clip = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=torch.long)
        clip_start = torch.tensor([0, 100, 300], dtype=torch.long)
        clip_len = torch.tensor([100, 200, 500], dtype=torch.long)
        bin_start = torch.tensor([0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750], dtype=torch.long)

    synth_bins = torch.ones(16, dtype=torch.bool)
    p = _route_d_bins(_MockMotion(), synth_bins)
    assert abs(float(p.sum()) - 1.0) < 1e-5
    assert float(p[:2].sum()) == 0.0  # non-rd clip gets 0
    # Per-clip total weight should be equal between rd_turn_stop_reach (clip 1) and rd_long_crouch_rise (clip 2)
    assert abs(float(p[2:6].sum()) - float(p[6:].sum())) < 1e-5
    # Early bins (first 60% = rel_pos <= 0.6) of rd_long_crouch_rise get 3x weight vs late bins
    assert float(p[6]) > 2.5 * float(p[-1])


def test_root_ori_fine_penalizes_pitch_tilt():
    kin, motion = _DummyKin(), _DummyMotion(B=2)
    q0 = torch.zeros(4)
    p = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    # Env 0: upright; Env 1: +12 deg pitch tilt around Y
    th = torch.tensor(0.21)
    c, s = torch.cos(th), torch.sin(th)
    R_pitch = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    R = torch.stack([torch.eye(3), R_pitch], dim=0)
    v = w = torch.zeros(2, 3)
    q = qd = a = torch.zeros(2, 4)
    f = torch.tensor([0, 1])

    cfg_off = RewardCfg(w_root_xy_fine=2.0, w_root_ori_fine=0.0, w_stop_boost=0.5, w_wrist_world=3.0)
    cfg_on = RewardCfg(w_root_xy_fine=2.0, w_root_ori_fine=1.5, root_ori_fine_std=0.08, w_stop_boost=0.5, w_wrist_world=3.0)
    r_off = MDP(kin, motion, q0, xi_dim=4, cfg=cfg_off).reward((p, R, v, w, q, qd), f, a, a)
    mdp_on = MDP(kin, motion, q0, xi_dim=4, cfg=cfg_on)
    r_on = mdp_on.reward((p, R, v, w, q, qd), f, a, a)
    gap_off = float(r_off[0] - r_off[1])
    gap_on = float(r_on[0] - r_on[1])
    assert gap_on > gap_off + 0.035, f"w_root_ori_fine should strongly penalize 12 deg pitch error: {gap_on} vs {gap_off}"
    assert float(r_on[0]) <= mdp_on.max_step_reward() + 1e-6


def test_scale_upper_body_pd_and_export_yaml():
    from pathlib import Path

    from s0_assets.registry import get_robot_spec, scale_upper_body_pd
    from s0_bridge.export_onnx import build_deploy_yaml
    from s0_train.engines.partymimic.robot import get_robot

    base = get_robot_spec("unitree_g1_plus")
    assert scale_upper_body_pd(base, arm_pd_scale=1.0, waist_pd_scale=1.0) is base

    scaled = scale_upper_body_pd(base, arm_pd_scale=0.45, waist_pd_scale=0.50)
    assert scaled.action_scale_list() == base.action_scale_list()
    assert scaled.effort_limit_list() == base.effort_limit_list()
    assert scaled.auxiliary_kp_list() == base.auxiliary_kp_list()

    base_kp = dict(zip(base.joint_names, base.kp_list()))
    scaled_kp = dict(zip(scaled.joint_names, scaled.kp_list()))
    base_kd = dict(zip(base.joint_names, base.kd_list()))
    scaled_kd = dict(zip(scaled.joint_names, scaled.kd_list()))

    for jn in base.joint_names:
        if any(k in jn for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")):
            assert abs(scaled_kp[jn] - 0.45 * base_kp[jn]) < 1e-6, jn
            assert abs(scaled_kd[jn] - 0.45 * base_kd[jn]) < 1e-6, jn
        elif jn in ("waist_roll_joint", "waist_pitch_joint"):
            assert abs(scaled_kp[jn] - 0.50 * base_kp[jn]) < 1e-6, jn
            assert abs(scaled_kd[jn] - 0.50 * base_kd[jn]) < 1e-6, jn
        else:
            assert scaled_kp[jn] == base_kp[jn], jn
            assert scaled_kd[jn] == base_kd[jn], jn

    rob = get_robot("unitree_g1_plus", arm_pd_scale=0.45, waist_pd_scale=0.50)
    cfg = rob.robot_cfg()
    by_pat = {a.target_names_expr[0]: (a.stiffness, a.damping) for a in cfg.articulation.actuators}
    assert abs(by_pat[".*_shoulder_pitch_joint"][0] - 22.5) < 1e-6
    assert abs(by_pat[".*_(shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint"][0] - 15.75) < 1e-6
    assert abs(by_pat["waist_(roll|pitch)_joint"][0] - 37.5) < 1e-6
    assert abs(by_pat[".*_wrist_(pitch|yaw)_joint"][0] - 20.0) < 1e-6
    assert abs(by_pat[".*_(hip_pitch|hip_roll|knee)_joint"][0] - 110.0) < 1e-6

    yml = build_deploy_yaml(
        out_onnx=Path("policy_s2.onnx"),
        spec=scaled,
        interface="sparse5",
        H=10,
        K=10,
        input_shapes={"proprio": [1]},
        output_shapes={"action": [29]},
        global_err="anchor",
        arm_pd_scale=0.45,
        waist_pd_scale=0.50,
    )
    assert yml["joint_kp"] == [round(float(v), 6) for v in scaled.kp_list()]
    assert yml["joint_kd"] == [round(float(v), 6) for v in scaled.kd_list()]
    assert yml["action_scale"] == [round(float(v), 6) for v in base.action_scale_list()]
    assert yml["arm_pd_scale"] == 0.45 and yml["waist_pd_scale"] == 0.50


def test_scale_upper_body_pd_rejects_uncovered_or_missing_targets():
    from dataclasses import replace
    import pytest

    from s0_assets.registry import get_robot_spec, scale_upper_body_pd

    base = get_robot_spec("unitree_g1_plus")
    # Dropping an actuator group must fail coverage check
    dropped = replace(base, actuators=base.actuators[:-2])
    with pytest.raises(ValueError, match="coverage mismatch"):
        scale_upper_body_pd(dropped, arm_pd_scale=0.5)
    # Duplicating an actuator group must fail coverage check
    duped = replace(base, actuators=base.actuators + (base.actuators[0],))
    with pytest.raises(ValueError, match="coverage mismatch"):
        scale_upper_body_pd(duped, arm_pd_scale=0.5)


def test_temporal_loc_rejects_overflow_fake_drift_prob():
    import pytest
    from s0_train.engines.partymimic.localization import TemporalLocalization

    with pytest.raises(ValueError, match="must be < 1.0"):
        TemporalLocalization(robot=None, kin=None, drop_prob=0.6, fake_drift_prob=0.45)


def test_route_d_v4_procedural_families_compile_cleanly():
    import numpy as np
    from scripts.build_g1_hold_dataset import (
        CO_TILT_FAMILIES,
        FAMILY_SETS,
        ROUTE_D_V4_FAMILIES,
        SEED_BASES,
        compile_task,
        sample_commands,
        solve,
    )

    assert set(FAMILY_SETS["route_d_wbp_v4"]) == set(ROUTE_D_V4_FAMILIES)
    assert SEED_BASES["route_d_wbp_v4"] == (1 << 46)
    assert len(set(SEED_BASES.values())) == len(SEED_BASES)
    for fam in ROUTE_D_V4_FAMILIES:
        accepted = False
        for attempt in range(12):
            rng = np.random.default_rng(SEED_BASES["route_d_wbp_v4"] + attempt * 17)
            cmds = sample_commands(fam, rng)
            try:
                task, hold = compile_task(fam, cmds, rng)
                q, v, _ = solve(task, crouch_blend=True, co_tilt=(fam in CO_TILT_FAMILIES))
            except Exception:
                continue
            assert np.isfinite(task).all() and np.isfinite(q).all() and np.isfinite(v).all()
            norms = np.linalg.norm(task[:, :, 3:7], axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-4)
            assert hold >= 100
            accepted = True
            break
        assert accepted, f"v4 family {fam} failed to produce a valid IK trajectory in 12 attempts"


def test_stance_brake_is_selective_bounded_and_differentiable():
    from s0_train.engines.partymimic.mdp import CONTROL_DT

    n = 7
    kin, motion = _DummyKin(), _DummyMotion(B=n)
    # Use the first two synthetic bodies as foot probes. Their velocities
    # equal root velocity. Cases 4, 5 and 6 remove contact, arrival or quiet.
    motion.ref_contact = torch.ones(n, 2)
    motion.ref_contact[2, 0] = 0
    motion.ref_contact[4] = 0
    motion.root_v[6, 0] = 2
    f = torch.arange(n)
    p = motion.root_p.clone()
    p[5, 0] = .2
    v = torch.zeros(n, 3)
    v[:, 0] = torch.tensor([0., .04, .04, 2., .04, .04, .04])
    v.requires_grad_(True)
    q = torch.zeros(n, 4)
    state = (p, motion.root_R, v, torch.zeros(n, 3), q, q)
    for mode in ("v3", "v4"):
        for standard in (0., 5.):
            def reward(weight):
                cfg = RewardCfg(stillness_mode=mode, w_stillness=1., stillness_floor=1.,
                                w_foot_slip=standard, w_stance_brake=weight)
                mdp = MDP(kin, motion, torch.zeros(4), xi_dim=4, cfg=cfg)
                mdp.feet = [0, 1]
                return mdp.reward(state, f, q, q)
            delta = (reward(0.) - reward(.35)) / (.35 * CONTROL_DT)
            expected = torch.tensor([0., .5, .25, 4 / (4 + .04**2), 0., 0., 0.])
            torch.testing.assert_close(delta, expected, rtol=2e-5, atol=2e-5)
            grad = torch.autograd.grad(delta.sum(), v)[0]
            assert torch.isfinite(grad).all() and grad[1, 0] > 0
            torch.testing.assert_close(grad[[0, 4, 5, 6]], torch.zeros(4, 3), atol=1e-5, rtol=0.)


def test_stance_brake_invalid_settings():
    import pytest

    for cfg in (RewardCfg(w_stance_brake=-1.), RewardCfg(w_stance_brake=float("nan")),
                RewardCfg(w_stance_brake=1., stillness_mode="v4", w_stillness=float("inf")),
                RewardCfg(w_stance_brake=1.), RewardCfg(w_stance_brake=1., stillness_mode="v2", w_stillness=1.)):
        with pytest.raises(ValueError, match="w_stance_brake"):
            MDP(_DummyKin(), _DummyMotion(), torch.zeros(4), xi_dim=4, cfg=cfg)


def test_stance_brake_world_gate_detached_and_swing_foot_ignored():
    import pytest
    from s0_train.engines.partymimic.mdp import CONTROL_DT

    class FootProbe(_DummyKin):
        def forward(self, p, R, v, w, q, qd):
            bp, bR, bv, bw = super().forward(p, R, v, w, q, qd)
            bv[:, :2, 0] = qd[:, :2]
            return bp, bR, bv, bw

    m = _DummyMotion()
    m.ref_contact = torch.tensor([[1., 0.], [1., 0.]])
    f = torch.arange(2)
    q = torch.zeros(2, 4)
    qd = torch.tensor([[.04, .20, 0., 0.], [.04, .20, 0., 0.]], requires_grad=True)
    p = m.root_p.clone()
    p[1, 0] = .02
    p.requires_grad_(True)
    state = (p, m.root_R, m.root_v, m.root_v, q, qd)

    def reward(weight, world=1., feet=True):
        cfg = RewardCfg(stillness_mode="v4", w_stillness=1., w_stance_brake=weight,
                        w_wrist_world=world, stillness_gate_m=.02)
        mdp = MDP(FootProbe(), m, torch.zeros(4), xi_dim=4, cfg=cfg)
        if feet:
            mdp.feet = [0, 1]
        return mdp.reward(state, f, q, q)

    with pytest.raises(ValueError, match="requires tracked feet"):
        reward(.35, feet=False)
    delta = (reward(0.) - reward(.35)) / (.35 * CONTROL_DT)
    no_world = (reward(0., 0.) - reward(.35, 0.)) / (.35 * CONTROL_DT)
    torch.testing.assert_close(delta, no_world * torch.exp(torch.tensor([0., -1.])), rtol=1e-4, atol=1e-5)
    dp, dv = torch.autograd.grad(delta.sum(), (p, qd))
    torch.testing.assert_close(dp, torch.zeros_like(dp), atol=1e-5, rtol=0.)
    assert (dv[:, 0] > 0).all()
    torch.testing.assert_close(dv[:, 1:], torch.zeros_like(dv[:, 1:]), atol=1e-5, rtol=0.)
