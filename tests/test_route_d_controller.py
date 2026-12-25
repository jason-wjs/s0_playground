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


def test_cancel_target_matches_session_and_respects_b2_slew():
    from types import SimpleNamespace
    import numpy as np
    from scripts.build_g1_hold_dataset import _cancel_target, _cancel_settle
    from web.session import WebSimSession

    pose = np.zeros((6, 7))
    pose[:, 3] = 1.0
    pose[4, :3] = [0.16, 0.12, 0.11]
    pose[5, :3] = [-0.02, -0.12, 0.035]
    pose[4, 3:] = [-np.cos(0.2), -np.sin(0.2), 0.0, 0.0]
    before = pose.copy()
    cmd = {"hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.3, 0.2, 0.8]}]},
                     "right": {"frame": "pelvis", "waypoints": [{"pos": [0.3, -0.2, 0.1]}]}}}
    session = SimpleNamespace(sparse5_ref=pose.copy())
    WebSimSession._hold_cancelled_step(session, cmd)
    target = _cancel_target(pose, cmd)
    np.testing.assert_allclose(target, session.sparse5_ref)
    held = _cancel_settle(pose, target, 100)
    np.testing.assert_array_equal(pose, before)
    seq = np.concatenate((pose[None], held))
    assert np.linalg.norm(np.diff(seq[:, :, :3], axis=0), axis=-1).max() <= 0.05 + 1e-7
    dots = np.sum(seq[1:, :, 3:] * seq[:-1, :, 3:], axis=-1)
    assert dots.min() >= np.cos(0.08) - 1e-7
    np.testing.assert_allclose(held[-1, :, :3], target[:, :3])
    np.testing.assert_allclose(abs((held[-1, :, 3:] * target[:, 3:]).sum(-1)), 1.0)
    assert held[-1, 4, 2] == held[-1, 5, 2]


def test_cancel_curriculum_preserves_active_prefix_and_pauses_before_resume(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from scripts.build_g1_hold_dataset import build_one, FPS

    args = SimpleNamespace(seed=15100, family_set="route_d_cancel_v5", hand_profile="web_pocket", out_dir=tmp_path)
    rec, _ = build_one((args, 0, None))
    assert rec and rec["family"] == "rd_v5_cancel_step"
    with np.load(rec["path"]) as f:
        task = f["r_task_sparse5"]
        assert len(task) == len(f["qpos"]) == len(f["qvel"])
    cut = rec["cancel"]["cut_frame"]
    dwell = rec["cancel"]["idle_frames"]
    assert 2 * FPS <= dwell <= 6 * FPS
    assert np.linalg.norm(task[cut, 0, :2] - task[cut-1, 0, :2]) * FPS >= 0.2 - 1e-5
    assert np.all(task[cut + 10:cut + dwell + 1] == task[cut + dwell])
    assert np.linalg.norm(task[-1, 0, :2] - task[cut + dwell, 0, :2]) > 0.1


def test_unannounced_goals_hide_interruption_and_restart_until_issued(tmp_path):
    import json
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from scripts.build_g1_hold_dataset import build_cancel_preview, build_one
    from s0_train.engines.partymimic.motion import MotionLib
    from s0_train.engines.partymimic.rotations import quat_to_mat

    args = SimpleNamespace(seed=15101, family_set="route_d_cancel_v5", hand_profile="web_pocket", out_dir=tmp_path)
    rec, _ = build_one((args, 0, None))
    manifest, preview = tmp_path / "train.json", tmp_path / "plan.npz"
    manifest.write_text(json.dumps({"split": "heldout", "clips": [dict(rec, path="must-not-read")]}))
    with pytest.raises(ValueError, match="training manifest"):
        build_cancel_preview(manifest, preview)
    manifest.write_text(json.dumps({"split": "train", "clips": [rec]}))
    build_cancel_preview(manifest, preview)
    with np.load(rec["path"]) as data, np.load(preview) as sidecar:
        task = torch.from_numpy(data["r_task_sparse5"])
        cont = torch.from_numpy(sidecar["plans"][0])
    # Prefix a non-interrupted clip without a task sidecar so global and sparse indices differ.
    n, m = 23, MotionLib.__new__(MotionLib)
    m.names, m.device, m.lazy_fk, m.interface, m.dual_ref = ["other", rec["name"]], "cpu", False, "sparse5", True
    m.clip_id = torch.tensor([0] * n + [1] * len(task))
    m.clip_len = torch.tensor([n, len(task)])
    m.clip_start, m.clip_end = torch.tensor([0, n]), m.clip_len.cumsum(0) - 1
    m._clip_task_offset = torch.tensor([-1, 1])
    m._r_task_pos_sparse = torch.cat((task[:1], task))[..., :3]
    m._r_task_quat_sparse = torch.cat((task[:1], task))[..., 3:]
    m.compact, m.kp = False, list(range(6))
    m._kp_p = torch.zeros(n + len(task), 6, 3)
    m._kp_R = torch.eye(3).expand(n + len(task), 6, 3, 3)
    m.root_p, m._root_R = m.kp_p[:, 0], m.kp_R[:, 0]
    cut = n + rec["cancel"]["cut_frame"]
    restart = cut + rec["cancel"]["idle_frames"]
    f = torch.tensor([n - 1, cut - 10, cut - 1, cut, restart - 1, restart, len(m.clip_id) - 1])
    before = m.goal(f, 10)
    teacher = m.goal(f, 10, teacher=True)
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="manifest mismatch"):
        m.enable_cancel_preview(preview, empty, 10)
    altered = tmp_path / "altered.npz"
    with np.load(preview) as sidecar:
        bad = dict(sidecar)
    bad["pauses"] += 1
    np.savez(altered, **bad)
    with pytest.raises(ValueError, match="boundaries differ"):
        m.enable_cancel_preview(altered, manifest, 10)
    m._r_task_pos_sparse[restart - n + 1, 0, 0] += 1.
    with pytest.raises(ValueError, match="stationary final"):
        m.enable_cancel_preview(preview, manifest, 10)
    m._r_task_pos_sparse[restart - n + 1] = task[restart-n, :, :3]
    m.enable_cancel_preview(preview, manifest, 10)
    with pytest.raises(ValueError, match="10 future"):
        m.goal(f, 11)
    after = m.goal(f, 10)
    assert after.shape == (7, 510)
    assert (before != after).any(1).tolist() == [False, False, True, False, True, False, False]
    torch.testing.assert_close(m.goal(f, 10, teacher=True), teacher)
    future = m.future_frames(f, 10)
    p, r = m.keypoints(future, preview_origin=f)
    torch.testing.assert_close(p[2, 1:], cont[:9, :, :3])
    torch.testing.assert_close(r[2, 1:], quat_to_mat(cont[:9, :, 3:]))
    torch.testing.assert_close(p[4], task[restart-n, :, :3].expand_as(p[4]))
    # The actual reward reference is independent from what the actor knew.
    torch.testing.assert_close(m.keypoints(future)[0][2], task[cut-n:cut-n+10, :, :3])
    torch.testing.assert_close(m.keypoints(future)[0][3], p[3])
    m.future_pad_prob = 1.
    padded = m.goal(f, 10, train_aug=True).view(7, 10, 51)
    torch.testing.assert_close(padded, padded[:, :1].expand_as(padded))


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


def test_training_stance_velocity_gate_matches_c4d_and_keeps_sensor_history():
    import numpy as np
    from s0_bridge.runtime.sparse5_policy import _StanceXYFilter
    from s0_train.engines.partymimic import stance
    from s0_train.engines.partymimic.buffer import ReplayBuffer

    prior = _StanceXYFilter("innovation_zero_vxy")
    state = torch.zeros(2, 9 + stance.PRIOR_DIM)
    buf = ReplayBuffer(24, 2, "cpu", 4, 1, loc_dim=state.shape[-1], stance_zero_vxy=True)
    buf.use_device_ptr(device_size=True)
    last_ref = None
    enabled = []
    for t in range(54):
        ref = np.zeros((6, 7))
        ref[2, 1] = .001 * t
        ref[4, 0] = float(t >= 38)
        gyro, qd = np.zeros(3), np.zeros(29)
        if t == 12:
            gyro[0] = .21
        if t == 25:
            qd.fill(.50)
        packet = np.array([.0001 * t, .001, .79, .001, .002, .003, 0., float(t != 26), .4])
        fixed = last_ref is not None and np.array_equal(last_ref[[0, 1, 4, 5]], ref[[0, 1, 4, 5]])
        if t in (0, 52):
            prior.reset()
        out = prior.step(packet, ref, gyro, qd)
        last_ref = ref
        raw = torch.tensor(packet[[0, 1, 2, 6, 7, 8, 3, 4, 5]], dtype=torch.float32).expand(2, 9)
        state = stance.advance_prior(
            state, raw, torch.full((2,), fixed), torch.Tensor(gyro).expand(2, -1), torch.Tensor(qd).expand(2, -1),
            reset=torch.full((2,), t in (0, 52)), enable=torch.tensor([[True], [False]]))
        assert torch.equal(state[:, :9], raw)
        o = torch.ones(2, 100)
        got = stance.apply_prior(o, state[:, -1:])
        if out[3] == out[4] == 0.:
            o[0, -17:-15] = 0.
            enabled.append(t)
        assert torch.equal(got, o)
        buf.data["loc_state"][t % buf.T].copy_(state)
        buf.data["ep_step"][t % buf.T].fill_(t if t < 52 else t - 52)
        buf.ptr_t.fill_((t + 1) % buf.T)
        buf.size_t.fill_(min(t + 1, buf.T))
        if t == 51:
            _, h = buf.starts_at(torch.tensor([23, 23]), torch.tensor([0, 1]), 10)
            assert torch.equal(h["loc_pert"][:, -1], raw)
            assert (h["stance_ticks"] >= 10).sum() == 4
            assert torch.equal(stance.apply_prior(torch.ones(2, 10, 100), h["stance_ticks"])[:, -1], got)
    assert enabled == [10, 11, 22, 23, 24, 37, 48, 49, 50, 51]


def test_foot_drift_window_is_causal_gated_and_differentiable():
    from types import SimpleNamespace
    from s0_train.engines.partymimic import stance
    from s0_train.engines.partymimic.buffer import ReplayBuffer

    class Motion:
        clip_id = torch.tensor([0] * 80 + [1] * 80 + [2] * 80)
        clip_start = torch.tensor([0, 80, 160])
        _clip_task_offset = torch.tensor([0, 80, -1])
        _r_task_pos_sparse = torch.zeros(160, 6, 3)
        _r_task_quat_sparse = torch.zeros(160, 6, 4)
        ref_contact = torch.ones(240, 2)
        ref_floor = torch.zeros(240, 2)
        ref_margin = .015

        def task_lookup(self, f):
            return None, self._r_task_pos_sparse[f], None

    m = Motion()
    m._r_task_pos_sparse[15:, 2, 0] = .1  # wrist moves do not release the stance prior
    m._r_task_quat_sparse[145:, 1, 0] = .1
    fixed = stance.FixedStance(m)
    assert fixed(torch.tensor([0, 15, 80, 144, 145, 162])).tolist() == [False, True, False, True, False, False]
    def ankle_pose(R, q, feet):
        z = q[..., :2]
        return torch.stack((z * 0, z * 0, z), -1), None

    mdp = SimpleNamespace(kin=SimpleNamespace(pose=ankle_pose), feet=[0, 1])
    buf = ReplayBuffer(64, 1, "cpu", 4, 1)
    buf.use_device_ptr(device_size=True)
    buf.ptr_t.fill_(26)
    buf.size_t.fill_(64)
    rows = buf._row(torch.arange(64))
    buf.data["f"][rows, 0] = torch.arange(64)
    buf.data["ep_step"][rows, 0] = torch.arange(64, dtype=torch.int32)
    buf.data["s"][:, 0, 3] = 1.
    buf.data["s"][rows[1], 0, 0] = .001
    buf.data["s"][rows[51:], 0, 0] = 1.  # must never read future replay feet
    s, _ = buf.starts_at(torch.tensor([50]), torch.tensor([0]), 10)
    x = torch.tensor([[.003, 0., 0.], [.003, 0., 0.]], requires_grad=True)
    survival = torch.ones(2, 1, requires_grad=True)
    states = (x, None, torch.zeros_like(x), torch.zeros_like(x), torch.zeros(2, 4), torch.zeros(2, 4))

    def run(frames=torch.tensor([51, 52])):
        return stance.drift_penalty(mdp, fixed, buf, s, states, frames, survival, .9)

    loss, fraction, starts = run()
    assert starts == 1
    assert fraction == 1. and abs(float(loss.detach()) - .019) < 1.e-7
    loss.backward()
    assert (x.grad[:, 0] > 0).all() and torch.equal(x.grad[:, 1:], torch.zeros(2, 2))
    assert survival.grad is None
    for field, age, val in (("cut", 1, True), ("cut", 49, True), ("ep_step", 50, 48), ("f", 25, 26)):
        old = buf.data[field][rows[age], 0].item()
        buf.data[field][rows[age], 0] = val
        assert run()[1] == 0
        buf.data[field][rows[age], 0] = old
    buf.data["s"][rows[20], 0, 8] = .1
    assert run()[1] == 0
    buf.data["s"][rows[20], 0, 8] = 0.
    for i, col in ((23, 13), (50, 14), (17, 10), (29, 17)):
        buf.data["s"][rows[i], 0, col] = 1.
        assert run()[1] == 0
        buf.data["s"][rows[i], 0, col] = 0.
    for idx in (3, 4, 5):
        states[idx][0, 1] = 1.
        assert run()[1] == 0
        states[idx][0, 1] = 0.
    m.ref_contact[52, 1] = 0.
    assert run()[1] == .5
    m.ref_contact[52, 1] = 1.
    states[2][0, 0] = .1
    assert run()[1] == 0
    states[2][0, 0] = 0.
    s["age"].fill_(48)
    assert run()[1] == 0


def test_sparse5_clean_ankles_preserves_other_targets_and_rng():
    from s0_train.engines.partymimic.motion import sample_sparse5_edits
    from s0_train.engines.partymimic.rotations import so3_exp

    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202)
        state = torch.get_rng_state()
        pos = torch.randn(7, 4, 3) * 0.012
        rot = so3_exp(torch.randn(7, 5, 3) * 0.04)
        expected_state = torch.get_rng_state()
        for mode in ("none", "position", "orientation", "both"):
            torch.set_rng_state(state)
            dp, dR = sample_sparse5_edits(7, device, 0.012, 0.04, mode)
            want_pos, want_rot = pos.clone(), rot.clone()
            if mode in ("position", "both"):
                want_pos[:, 2:] = 0.
            if mode in ("orientation", "both"):
                want_rot[:, 3:] = torch.eye(3)
            assert torch.equal(dp, want_pos) and torch.equal(dR, want_rot)
            assert torch.equal(torch.get_rng_state(), expected_state)
        assert sample_sparse5_edits(7, device, 0., 0., "none") == (None, None)
        assert sample_sparse5_edits(7, device, 0.012, 0., "position")[1] is None
        assert sample_sparse5_edits(7, device, 0., 0.04, "orientation")[0] is None


def test_sole_level_requires_fixed_shared_contact_and_is_yaw_invariant():
    from s0_train.engines.partymimic.mdp import CONTROL_DT

    # Independent 3-frame clips, center samples. The first clip's torso and arm
    # move while both feet stay fixed. The next two change heading or stay level.
    class FootProbe(_DummyKin):
        def forward(self, p, R, v, w, q, qd):
            bp, bR, bv, bw = super().forward(p, R, v, w, q, qd)
            bv[16, 1, 2] = .3
            bv[17, 0, 1] = .08
            bw[18, 1, 0] = .8
            bw[19, 1, 2] = .8
            bv[20, 0, 2] = .04
            return bp, bR, bv, bw

    n = 22
    m = _DummyMotion(B=3 * n)
    m.dual_ref = True
    m.clip_start = torch.arange(0, n * 3, 3)
    m.clip_end = m.clip_start + 2
    m.clip_id = torch.arange(n).repeat_interleave(3)
    f = m.clip_start + 1
    f[3], f[4] = m.clip_start[3], m.clip_end[4]
    has = torch.ones(3 * n, dtype=torch.bool)
    has[15:18] = False
    pos = m.root_p[:, None].expand(-1, 6, -1).clone()
    quat = torch.zeros(3 * n, 6, 4)
    quat[..., 0] = 1.
    pos[0, 1:4, 1] = .1
    pos[f[15] - 1, 0, 0], pos[f[15] + 1, 0, 0] = -.008, .008
    pos[f[19] - 1, 0, 2], pos[f[19] + 1, 0, 2] = .81, .79
    pos[f[6] + 1, 5, 1] = .01
    quat[f[7] - 1, 4] = torch.tensor([0., 0., 0., 1.])
    quat[24:27, 5] = torch.tensor([.995, .09987492, 0., 0.])
    m.task_lookup = lambda i: (has[i], pos[i], quat[i])
    m.task_root = lambda i: (m.root_p[i], m.root_R[i])
    m.ref_contact = torch.ones(3 * n, 2)
    m.ref_contact[f[9], 1] = 0.
    m._bv[f[10], 0, 1] = .04
    m._bw[f[11], 1, 0] = .21
    m.ref_margin = .015
    m.ref_floor = m._bp[:, :2, 2].clone()
    m.ref_floor[f[12], 0] -= .02
    m.ref_floor[f[21], :] -= .0125
    p = m.root_p[f].clone()
    p[13, 0] += .04
    v = m.root_v[f].clone()
    v[14, 1] = .25
    angle = torch.full((n,), .05)
    angle[2] = 0.
    angle.requires_grad_(True)
    z = torch.zeros_like(angle)
    s, c = angle.sin(), angle.cos()
    R = torch.stack((c, z, s, z, z + 1., z, -s, z, c), -1).view(n, 3, 3)
    yaw = m.root_R[f].clone()
    yaw[1] = _rot_z(.93)
    q = torch.zeros(n, 4)
    state = (p, yaw @ R, v, m.root_v[f], q, q)

    def reward(weight):
        mdp = MDP(FootProbe(), m, torch.zeros(4), xi_dim=4, cfg=RewardCfg(w_sole_level=weight))
        mdp.feet = [0, 1]
        return mdp.reward(state, f, q, q)

    delta = (reward(0.) - reward(.24)) / (.24 * CONTROL_DT)
    assert 0.4 < delta[0] < .5
    torch.testing.assert_close(delta[0], delta[1], atol=2.e-6, rtol=0.)
    torch.testing.assert_close(delta[19], delta[0], atol=2.e-6, rtol=0.)
    torch.testing.assert_close(delta[[12, 21]], .5 * delta[0].expand(2), atol=6.e-6, rtol=0.)
    off = [i for i in range(n) if i not in (0, 1, 12, 19, 21)]
    torch.testing.assert_close(delta[off], torch.zeros(len(off)))
    grad = torch.autograd.grad(delta.sum(), angle)[0]
    assert torch.isfinite(grad).all() and (grad[[0, 1, 12, 19, 21]] > 0).all()
    torch.testing.assert_close(grad[off], torch.zeros(len(off)), atol=1.e-5, rtol=0.)


def test_sole_level_invalid_settings():
    import pytest
    for weight in (-1., float("nan"), float("inf"), .24):
        with pytest.raises(ValueError, match="w_sole_level"):
            MDP(_DummyKin(), _DummyMotion(), torch.zeros(4), xi_dim=4, cfg=RewardCfg(w_sole_level=weight))


def test_support_margin_com_and_footprint_agree_with_mujoco():
    import mujoco
    import numpy as np
    from s0_bridge.agent_api.motion_preview import _sole_points
    from s0_train.engines.partymimic.kinematics import Kinematics, SupportMargin
    from s0_train.engines.partymimic.robot import get_robot

    robot = get_robot("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    support = SupportMargin(kin)
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    d = mujoco.MjData(model)
    ids = [model.joint(name).qposadr[0] for name in robot.joint_names]
    feet = [model.body(k + "_ankle_roll_link").id for k in ("left", "right")]
    sole = [_sole_points(model, i)[0] for i in feet]
    rng = np.random.default_rng(217)

    def t(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32).unsqueeze(0)

    for _ in range(5):
        d.qpos[:3] = rng.normal(size=3)
        d.qpos[3:7] = rng.normal(size=4)
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qpos[ids] = rng.normal(0., .30, len(ids))
        mujoco.mj_forward(model, d)
        p = t(d.qpos[:3])
        rot = t(d.xmat[model.body(kin.body_names[0]).id].reshape(3, 3))
        q = t(d.qpos[ids]).requires_grad_()
        bp, bR, *_ = kin.forward(p, rot, p*0, p*0, q, q*0, all_bodies=True)
        com = support.com_relative(bp-p[:, None], bR) + p
        np.testing.assert_allclose(com.detach().numpy()[0], d.subtree_com[0], atol=2e-6, rtol=0.)
        h = yaw_mat(rot)
        margin = support.margin(h, bp, bR)
        pts = np.concatenate([a @ d.xmat[i].reshape(3, 3).T + d.xpos[i] for a, i in zip(sole, feet)])
        uv = ((pts-d.subtree_com[0]) @ h[0].numpy())[:, :2]
        expected = (uv @ support.axes.numpy().T).max(0).min()
        np.testing.assert_allclose(margin.item(), expected, atol=2e-6, rtol=0.)
        grad, = torch.autograd.grad(margin.sum(), q)
        assert grad.isfinite().all() and grad.abs().max() > 1.e-5
        # Heading and origin are arbitrary. Global frame changes must not affect this shape cost.
        a = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        off = torch.tensor([2., -3., .4])
        moved = support.margin(a @ h, bp @ a.T + off, a @ bR)
        torch.testing.assert_close(margin, moved, atol=2e-6, rtol=0.)


def test_support_margin_rejects_incompatible_motion_and_nonfinite_costs():
    import pytest
    for w in (-1., float("nan"), float("inf"), .24):
        with pytest.raises(ValueError, match="w_support_margin"):
            MDP(_DummyKin(), _DummyMotion(), torch.zeros(4), xi_dim=4, cfg=RewardCfg(w_support_margin=w))


def test_fixed_feet_forward_lean_has_correct_gradient_and_rejects_a_suspended_foot():
    from s0_train.engines.partymimic.kinematics import Kinematics
    from s0_train.engines.partymimic.robot import get_robot

    robot = get_robot("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    feet = [robot.tracked_bodies.index(side+"_ankle_roll_link") for side in ("left", "right")]
    q0 = torch.tensor(robot.default_joint_pos_list())
    theta = torch.tensor([.1199, .1200, .1201, .12, .12, .12], requires_grad=True)
    n = len(theta)
    q = q0.repeat(n, 1)
    for side in ("left", "right"):
        q[:, robot.joint_names.index(side + "_ankle_pitch_joint")] += .006 - theta
    # Fold the right leg of row 3, leaving the foot level but several centimetres above the floor.
    for joint, delta in zip(("hip_pitch", "knee", "ankle_pitch"), (-.2, .4, -.2)):
        q[3, robot.joint_names.index("right_" + joint + "_joint")] += delta
    z = torch.zeros_like(theta)
    sine, c = theta.sin(), theta.cos()
    R = torch.stack((c,z,sine,z,z+1,z,-sine,z,c), -1).view(n,3,3)
    v = torch.zeros(n, 3)
    qd = torch.zeros_like(q)
    bp, bR, bv, bw = kin.forward(v, R, v, v, q, qd)
    p = torch.tensor([0.,0.,.035]) - bp[:, feet[0]]
    bp = bp + p[:,None]
    assert bp[3,feet[1],2] > .075
    torch.testing.assert_close(bp[:3, feet], bp[1:2, feet].expand(3,-1,-1), atol=1e-6, rtol=0.)
    m = _DummyMotion(n*3,len(q0))
    m.dual_ref = True
    m.clip_start = torch.arange(0,n*3,3)
    m.clip_id = torch.arange(n).repeat_interleave(3)
    m.clip_end = m.clip_start+2
    f = m.clip_start+1
    def rep(x):
        return x.detach().repeat_interleave(3,0)
    m.root_p, m.root_R = rep(p), rep(R)
    m._bp,m._bR,m._bv,m._bw = map(rep,(bp,bR,bv,bw))
    pos = m.root_p[:,None].expand(-1,6,-1).clone()
    pos[:,4:] = m._bp[:,feet]
    # Row 4 has unsupported reference motion and row 5 an unsupported sparse command.
    m._bp[12:15,feet[1],2] += .05
    pos[15:18,5,2] += .05
    quat = torch.zeros(n*3,6,4)
    quat[...,0] = 1.
    m.task_lookup = lambda i:(torch.ones_like(i,dtype=torch.bool),pos[i],quat[i])
    m.task_root = lambda i:(m.root_p[i],m.root_R[i])
    m.ref_contact = torch.ones(n*3,2)
    m.ref_floor = m._bp[:,feet,2].clone()
    m.ref_margin = .015
    mdp = MDP(kin,m,q0,xi_dim=4,cfg=RewardCfg(w_support_margin=.24))
    mdp.feet = feet
    _, terms = mdp.reward((p,R,v,v,q,qd), f, qd, qd, terms=True)
    assert terms["support_gate"].tolist()==[1.,1.,1.,0.,0.,0.]
    cost = terms["support_cost"]
    assert 0 < cost[0] < cost[1] < cost[2] and not cost[3:].any()
    grad, = torch.autograd.grad(cost[1],theta)
    fd = (cost[2]-cost[0])/(theta[2]-theta[0])
    assert fd > 1.
    torch.testing.assert_close(grad[1],fd,rtol=.005,atol=.01)
    # Feet in the raw plan are level, but the actual policy command may be edited.
    dp = torch.zeros(n, 4, 3)
    dp[0,3,2] = .052
    dR = torch.eye(3).repeat(n,5,1,1)
    dR[1,3] = torch.tensor([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
    _, edited = mdp.reward((p,R,v,v,q,qd), f, qd, qd, terms=True, kp_dp=dp, kp_dR=dR)
    assert edited["support_gate"].tolist() == [0.,0.,1.,0.,0.,0.]


def test_support_heading_cannot_reverse_fixed_foot_com_gradient():
    from s0_train.engines.partymimic.kinematics import Kinematics, SupportMargin
    from s0_train.engines.partymimic.robot import get_robot

    support = SupportMargin(Kinematics(get_robot("unitree_g1_plus"), "cpu"))
    # Keep both shoes planted. The rest of the mass has a lateral offset and
    # moves slightly backwards as yaw increases. The nearest edge is the toe.
    theta = torch.tensor(0., requires_grad=True)
    c, s, z = theta.cos(), theta.sin(), theta*0
    h = torch.stack((c,-s,z,s,c,z,z,z,z+1)).view(1,3,3)
    n = len(support.mass)
    bp = torch.stack((.105 - theta*.010, z+.04, z+.4)).repeat(1,n,1)
    bp[0, support.feet] = torch.tensor([[0.,.1,.035],[0.,-.1,.035]])
    R = torch.eye(3).repeat(1,n,1,1)
    value = support.margin(h, bp, R)
    grad, = torch.autograd.grad(value.sum(), theta)
    # Exact normal of a fixed transverse toe edge is +x, independent of pelvis heading.
    expected = .010 * (1 - support.mass[support.foot_ids].sum())
    assert grad > 0
    torch.testing.assert_close(grad, expected, atol=1e-6, rtol=0.)
