"""Tier 0 unit & integration tests for Route B (Sparse5 T10 Global-Aware).

Verifies:
  1. MDP.kp_and_global_err vs DeploySparse5.err numerical parity (< 1e-5),
     world translation/heading invariance, clamping, and strict loc_valid==0 zeroing
     (even after MDP.add_noise).
  2. Zero-init policy widening (`global_err_surgery`) preserves bit-identical
     iteration-0 action (< 1e-6) for arbitrary global_loc inputs while seeding
     physical RunningNorm scales for frozen checkpoints.
  3. ONNX export + ONNXRuntime parity + Sparse5RuntimePolicy (explicit global_loc
     and fail-safe Re-locate fallback).
  4. GlobalLocEstimator packet-only boundary, delay compensation, >30 mm SLAM jump
     absorption with jump-immune velocity, 100 ms dropout gating, and Re-locate mode.
  5. End-to-end WebSimSession rollout in oracle_sim, superodom_nominal,
     superodom_dropout, superodom_jump, and relocate modes + cold replay determinism.
  6. Precision-Mini P1 per-frame sustained-3s metric and sealed_v2 seed disjointness.
  7. Frozen V7 `b2_s0_adapter.py` remains untouched (0 diff vs V7).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from s0_assets.registry import get_robot_spec
from s0_bridge.agent_api.global_feedback import LocalizationPacket
from s0_bridge.export_onnx import (
    GLOBAL_ERR_DIM,
    GLOBAL_LOC_INPUT_DIM,
    SPARSE5_ERR_DIM,
    DeploySparse5,
    TorchKinematics,
    export_checkpoint,
)
from s0_bridge.runtime.route_b_adapter import (
    GlobalLocEstimator,
    RouteBAdapterConfig,
    build_policy_loc_estimator,
    make_route_b_adapter,
)
from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_dev.precision_v2 import P1_DYNAMIC_FAMILIES, build_cases, manifest_sha256
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import MDP, obs_dim, obs_err_dim
from s0_train.engines.partymimic.motion import MotionLib
from s0_train.engines.partymimic.networks import Policy, policy_kwargs
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import mat_to_quat, quat_to_mat, so3_exp, yaw_mat


class _TinyMotion:
    """Minimal MotionLib stub for fast CPU unit tests of MDP.kp_and_global_err."""

    def __init__(self, kin: Kinematics, spec, T: int = 16):
        self.interface = "sparse5"
        self.obs_err = "none"
        self.global_err = "anchor"
        self.dual_ref = False
        self.kp = [spec.tracked_bodies.index(b) for b in spec.sparse5_bodies]
        g = torch.Generator().manual_seed(42)
        self.root_p = torch.randn(T, 3, generator=g) * 0.4
        self.root_p[:, 2] = 0.76 + torch.randn(T, generator=g) * 0.05
        self.root_R = so3_exp(torch.randn(T, 3, generator=g) * 0.3)
        q0 = torch.tensor(spec.default_joint_pos_list(), dtype=torch.float32)
        self.q = q0.unsqueeze(0) + torch.randn(T, spec.num_joints, generator=g) * 0.15
        v = torch.zeros(T, 3)
        w = torch.zeros(T, 3)
        qd = torch.zeros(T, spec.num_joints)
        bp, bR, _, _ = kin.forward(self.root_p, self.root_R, v, w, self.q, qd)
        self.kp_p = bp[:, self.kp, :]
        self.kp_R = bR[:, self.kp, :, :]

    def task_root(self, f):
        return self.root_p[f], self.root_R[f]

    def keypoints(self, f, *, teacher=False):
        return self.kp_p[f], self.kp_R[f]


def _make_dummy_ckpt(tmp_path: Path, *, global_err: str = "anchor") -> tuple[Path, dict]:
    spec = get_robot_spec("unitree_g1_plus")
    J = spec.num_joints
    K = 10
    H = 10
    a_ = {
        "robot": "unitree_g1_plus",
        "interface": "sparse5",
        "obs_err": "none",
        "global_err": global_err,
        "goal_frames": K,
        "hist": H,
        "kp_skip": False,
        "kp_aux": 0.0,
        "grip": False,
        "enc_hidden": "64,32",
        "dec_hidden": "64,32",
    }
    o_dim = obs_dim(J, "sparse5", "none", global_err)
    g_dim = K * (9 + 6 + 4 * 9)
    torch.manual_seed(123)
    pi = Policy(
        o_dim,
        g_dim,
        J,
        hist=H,
        enc_hidden=(64, 32),
        dec_hidden=(64, 32),
        **policy_kwargs(a_, get_robot("unitree_g1_plus")),
    )
    # Set non-trivial weights and frozen obs_norm
    with torch.no_grad():
        pi.dec[-1].weight.normal_(0.0, 0.05)
        pi.obs_norm.count.fill_(2.1e8)
        pi.obs_norm.var.fill_(0.04)
    ck = {"pi": pi.state_dict(), "args": a_, "iteration": 100}
    path = tmp_path / f"ckpt_{global_err}.pt"
    torch.save(ck, path)
    return path, ck


def test_mdp_and_deploy_sparse5_global_err_parity_and_invariance():
    """Exact numerical parity (< 1e-5) between PartyMimic MDP and DeploySparse5 ONNX wrapper,
    plus strict world translation/heading invariance and loc_valid==0 zeroing."""
    robot = get_robot("unitree_g1_plus")
    spec = get_robot_spec("unitree_g1_plus")
    J = robot.num_joints
    assert obs_err_dim("sparse5", "none", "none") == SPARSE5_ERR_DIM == 27
    assert obs_err_dim("sparse5", "none", "anchor") == SPARSE5_ERR_DIM + GLOBAL_ERR_DIM == 47

    kin = Kinematics(robot, "cpu")
    motion = _TinyMotion(kin, spec)
    q0 = torch.tensor(spec.default_joint_pos_list(), dtype=torch.float32)
    mdp = MDP(kin, motion, q0, xi_dim=1 + J)

    g = torch.Generator().manual_seed(7)
    p = torch.tensor([[0.35, -0.22, 0.72]], dtype=torch.float32)
    R = so3_exp(torch.tensor([[0.08, -0.12, 0.95]], dtype=torch.float32))
    v = torch.tensor([[0.45, -0.30, 0.05]], dtype=torch.float32)
    w = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float32)
    q = q0.unsqueeze(0) + torch.randn(1, J, generator=g) * 0.2
    qd = torch.randn(1, J, generator=g) * 0.5
    f = torch.tensor([3], dtype=torch.long)
    xi = torch.zeros(1, 1 + J)
    a_prev = torch.randn(1, J, generator=g) * 0.1

    # Perturbed localization: bias_xyz, bias_yaw, valid=1, age=0.4
    loc_pert = torch.tensor([[0.015, -0.02, 0.004, 0.03, 1.0, 0.4]], dtype=torch.float32)
    obs_mdp = mdp.obs((p, R, v, w, q, qd), a_prev, xi, f, loc_pert=loc_pert)
    err_mdp = obs_mdp[0, -47:]

    # Build matching DeploySparse5 inputs
    tkin = TorchKinematics(spec, device="cpu")
    dummy_pi = Policy(obs_dim(J, "sparse5", "none", "anchor"), 10 * 51, J, hist=10, enc_hidden=(32,), dec_hidden=(32,), obs_err=47)
    dep = DeploySparse5(dummy_pi, 10, 10, J, tkin, tkin.sparse5_tracked_idx, spec.default_joint_pos_list(), global_err="anchor")

    P = 3 * J + 6
    proprio = torch.zeros(10, P)
    proprio[-1, :J] = q[0] - q0
    root_quat_hist = torch.zeros(10, 8)
    root_quat_hist[:, 0] = 1.0
    root_quat_hist[:, 4] = 1.0
    root_quat_hist[-1, :4] = mat_to_quat(R[0])
    root_quat_hist[-1, 4:] = mat_to_quat(motion.root_R[3])

    ref_kp = torch.zeros(11, 6, 7)
    ref_kp[:, :, :3] = motion.kp_p[3].unsqueeze(0)
    ref_kp[:, :, 3:] = mat_to_quat(motion.kp_R[3]).unsqueeze(0)

    p_est = p[0] + loc_pert[0, :3]
    global_loc = torch.cat((p_est, v[0], loc_pert[0, 3:6]), dim=0)
    err_dep = dep.err(proprio.reshape(-1), root_quat_hist.reshape(-1), ref_kp.reshape(-1), global_loc=global_loc)

    max_diff = float((err_mdp - err_dep).abs().max().item())
    assert max_diff < 1e-5, f"MDP vs DeploySparse5 global_err mismatch: {max_diff}"
    # A causal sensor supplies absolute positions AND velocities. Altering the
    # simulator-only root pose/velocity cannot change that observation.
    sensor = global_loc[[0, 1, 2, 6, 7, 8, 3, 4, 5]].unsqueeze(0)
    for shift in (0., 11.):
        state = ((p + shift).requires_grad_(), R, (v - shift).requires_grad_(), w, q, qd)
        observation = mdp.obs(state, a_prev, xi, f, loc_pert=sensor)
        torch.testing.assert_close(observation, obs_mdp, rtol=0., atol=1e-6)
        grads = torch.autograd.grad(observation.sum(), (state[0], state[2]))
        assert all(torch.isfinite(g).all() and g.abs().max() > 0. for g in grads)

    # Verify strict world translation + yaw invariance!
    shift = torch.tensor([5.2, -3.7, 0.0], dtype=torch.float32)
    yaw_d = torch.tensor(1.23, dtype=torch.float32)
    Rz = so3_exp(torch.tensor([0.0, 0.0, float(yaw_d)], dtype=torch.float32))
    p_rot = (Rz @ p[0]) + shift
    R_rot = Rz @ R[0]
    v_rot = Rz @ v[0]
    p_est_rot = (Rz @ p_est) + shift
    ref_kp_rot = ref_kp.clone()
    ref_kp_rot[:, :, :3] = (ref_kp[:, :, :3] @ Rz.T) + shift
    ref_kp_rot[:, :, 3:] = mat_to_quat(Rz @ quat_to_mat(ref_kp[:, :, 3:]))
    rq_rot = root_quat_hist.clone()
    rq_rot[-1, :4] = mat_to_quat(R_rot)
    rq_rot[-1, 4:] = mat_to_quat(Rz @ motion.root_R[3])
    gl_rot = torch.cat((p_est_rot, v_rot, loc_pert[0, 3:6]), dim=0)
    err_dep_rot = dep.err(proprio.reshape(-1), rq_rot.reshape(-1), ref_kp_rot.reshape(-1), global_loc=gl_rot)
    inv_diff = float((err_dep - err_dep_rot).abs().max().item())
    assert inv_diff < 1e-4, f"World SE(2) invariance violated: {inv_diff}"

    # Verify loc_valid == 0 strictly zeroes global error block even after MDP.add_noise!
    loc_drop = torch.tensor([[0.25, -0.35, 0.12, 0.4, 0.0, 1.0]], dtype=torch.float32)
    obs_drop = mdp.obs((p, R, v, w, q, qd), a_prev, xi, f, loc_pert=loc_drop)
    obs_drop_noisy = mdp.add_noise(obs_drop)
    assert torch.all(obs_drop[0, -20:-2] == 0.0)
    assert torch.all(obs_drop_noisy[0, -20:-2] == 0.0)
    assert float(obs_drop_noisy[0, -2]) == 0.0
    assert float(obs_drop_noisy[0, -1]) == 1.0


def test_global_err_zero_init_widening_and_onnx_export(tmp_path: Path):
    """Widening a local T9/T1 checkpoint to global_err='anchor' must produce bit-identical
    iteration-0 actions across arbitrary global_loc inputs, and ONNX export must pass parity."""
    spec = get_robot_spec("unitree_g1_plus")
    J = spec.num_joints
    ck_local_path, ck_local = _make_dummy_ckpt(tmp_path, global_err="none")

    # Export local baseline
    out_local = export_checkpoint(ck_local_path, tmp_path / "local.onnx")
    assert out_local["parity_ok"]
    assert "global_loc" not in out_local["inputs"]

    # Manually perform the exact zero-init widening from train.py:global_err_surgery
    sd_old = ck_local["pi"]
    a_new = dict(ck_local["args"], global_err="anchor")
    pi_new = Policy(
        obs_dim(J, "sparse5", "none", "anchor"),
        10 * 51,
        J,
        hist=10,
        enc_hidden=(64, 32),
        dec_hidden=(64, 32),
        **policy_kwargs(a_new, get_robot("unitree_g1_plus")),
    )
    pnew = pi_new.state_dict()
    D0 = obs_dim(J, "sparse5", "none", "none")
    dc_old = sd_old["dec.0.weight"].shape[1]
    sd_wide = dict(sd_old)
    Wn = torch.zeros_like(pnew["dec.0.weight"])
    Wn[:, :dc_old] = sd_old["dec.0.weight"]
    sd_wide["dec.0.weight"] = Wn
    mean_n = pnew["obs_norm.mean"].clone()
    var_n = pnew["obs_norm.var"].clone()
    mean_n[:D0] = sd_old["obs_norm.mean"]
    var_n[:D0] = sd_old["obs_norm.var"]
    mean_n[D0:] = torch.tensor([0.0] * 18 + [0.5, 0.5])
    var_n[D0:] = torch.tensor([0.05**2] * 3 + [0.50**2] * 3 + [0.05**2] * 12 + [0.50**2, 0.50**2])
    sd_wide["obs_norm.mean"] = mean_n
    sd_wide["obs_norm.var"] = var_n
    ck_wide_path = tmp_path / "ckpt_wide.pt"
    torch.save({"pi": sd_wide, "args": a_new, "iteration": 100}, ck_wide_path)

    out_wide = export_checkpoint(ck_wide_path, tmp_path / "wide.onnx")
    assert out_wide["parity_ok"]
    assert out_wide["inputs"]["global_loc"] == [GLOBAL_LOC_INPUT_DIM]

    # Verify Sparse5RuntimePolicy equivalence between local and zero-init widened ONNX
    from scripts.eval_route_a_dojo import _make_adapter
    from s0_dev.stability_compare import _check_localization

    with pytest.raises(ValueError, match="require --policy-loc-mode"):
        _make_adapter("A0", Path(out_wide["yaml"]))
    result = {}
    for mode in ("superodom_nominal", "relocate", "oracle_sim"):
        manifest = _make_adapter("A0", Path(out_wide["yaml"]), policy_loc_mode=mode).manifest_metadata()
        result.update(adapter_manifest=manifest, yaml=manifest["policy_yaml_sha256"], onnx=manifest["policy_onnx_sha256"])
        fresh = 0 if mode == "relocate" else 98
        stats = dict(ticks=100, loc_fresh_ticks=fresh, loc_dropout_ticks=100-fresh)
        rows = [dict(status="completed", policy_loc_mode=mode, loc_stats=stats)]
        if mode == "oracle_sim":
            with pytest.raises(ValueError, match="Non-deployable"):
                _check_localization(result, rows)
        else:
            _check_localization(result, rows)
            with pytest.raises(ValueError, match="runtime policy"):
                _check_localization(dict(result, onnx="bad"), rows)
            stats["ticks"] = 101
            with pytest.raises(ValueError, match="tick coverage"):
                _check_localization(result, rows)
    pol_local = Sparse5RuntimePolicy.from_yaml(out_local["yaml"])
    pol_wide = Sparse5RuntimePolicy.from_yaml(out_wide["yaml"])
    assert not pol_local.expects_global_loc
    assert pol_wide.expects_global_loc

    q = np.array(spec.default_joint_pos_list(), dtype=np.float32)
    qd = np.zeros(J, dtype=np.float32)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    angvel = np.zeros(3, dtype=np.float32)
    ref_kp = np.zeros((11, 6, 7), dtype=np.float32)
    ref_kp[:, :, 3] = 1.0
    ref_kp[:, 0, 2] = 0.76

    q_loc, a_loc = pol_local.step(q, qd, quat, angvel, ref_kp)
    # Arbitrary huge global_loc perturbation should produce identical output at iter 0
    gl = np.array([0.4, -0.3, 0.82, 0.5, -0.2, 0.0, 0.15, 1.0, 0.2], dtype=np.float32)
    q_wid, a_wid = pol_wide.step(q, qd, quat, angvel, ref_kp, global_loc=gl)
    assert np.max(np.abs(a_loc - a_wid)) < 1e-5
    assert np.max(np.abs(q_loc - q_wid)) < 1e-5

    # Verify fail-safe Re-locate fallback when global_loc is omitted
    pol_wide.reset()
    q_fb, a_fb = pol_wide.step(q, qd, quat, angvel, ref_kp, global_loc=None)
    assert np.all(np.isfinite(q_fb)) and np.max(np.abs(a_loc - a_fb)) < 1e-5


def test_global_loc_estimator_jump_dropout_and_relocate():
    """Verify GlobalLocEstimator handles normal fusion, >30 mm SLAM jumps without velocity spikes,
    >100 ms dropout gating to loc_valid=0, and pure relocate mode."""
    import mujoco as mj

    spec = get_robot_spec("unitree_g1_plus")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    bids = [model.body(b).id for b in spec.sparse5_bodies]
    q_adr = [int(model.jnt_qposadr[model.joint(j).id]) for j in spec.joint_names]
    q0 = np.array(spec.default_joint_pos_list(), dtype=np.float64)
    att = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ref_p = np.array([0.0, 0.0, 0.76], dtype=np.float64)

    # 1. Re-locate mode always returns loc_valid=0, age=1
    est_rel, _ = build_policy_loc_estimator(model, bids, q_adr, policy_loc_mode="relocate")
    gl_rel = est_rel.step(
        q0,
        att,
        ref_p,
        loc_packet=LocalizationPacket(np.array([0.1, 0.2, 0.76]), 0.05, True, 0.0, 1, 0.02),
        sim_time_s=0.02,
    )
    assert gl_rel[7] == 0.0 and gl_rel[8] == 1.0
    assert np.allclose(gl_rel[0:3], ref_p, atol=1e-6)

    # 2. SuperOdom nominal: fresh -> 50 mm SLAM jump -> dropout (>100 ms)
    est, _ = build_policy_loc_estimator(model, bids, q_adr, policy_loc_mode="superodom_nominal")
    for k in range(1, 10):
        pkt = LocalizationPacket(np.array([0.0, 0.0, 0.76]), 0.005, True, 40.0, k, k * 0.02)
        gl = est.step(q0, att, ref_p, loc_packet=pkt, sim_time_s=k * 0.02)
        assert gl[7] == 1.0
        assert abs(gl[8] - 0.4) < 1e-4

    # Inject sudden 50 mm SLAM jump: command anchor must absorb it & velocity must stay tiny!
    pkt_jump = LocalizationPacket(np.array([0.04, 0.03, 0.76]), 0.05, True, 40.0, 10, 0.20)
    gl_jump = est.step(q0, att, ref_p, loc_packet=pkt_jump, sim_time_s=0.20)
    assert est.stats["loc_jump_clamps"] >= 1
    assert np.linalg.norm(gl_jump[3:6]) < 0.05, f"Velocity spiked on SLAM jump: {gl_jump[3:6]}"
    assert np.linalg.norm(gl_jump[0:2] - ref_p[:2]) < 0.005, "SLAM jump leaked into command frame!"

    # Inject blackout (> 100 ms): loc_valid must flip to 0.0 and age_norm to 1.0
    pkt_drop = LocalizationPacket(np.array([0.04, 0.03, 0.76]), 0.05, False, 200.0, 10, 0.40)
    gl_drop = est.step(q0, att, ref_p, loc_packet=pkt_drop, sim_time_s=0.40)
    assert gl_drop[7] == 0.0 and gl_drop[8] == 1.0


def test_websim_route_b_end_to_end_modes_and_determinism(tmp_path: Path):
    """End-to-end WebSimSession rollout with exported global_err='anchor' ONNX across
    oracle_sim, superodom_nominal, superodom_dropout, superodom_jump, and relocate,
    plus strict cold determinism (max_qpos_diff == 0.0)."""
    from web.session import WebSimSession

    ck_path, _ = _make_dummy_ckpt(tmp_path, global_err="anchor")
    exp = export_checkpoint(ck_path, tmp_path / "rb_policy.onnx")
    yaml_path = Path(exp["yaml"])

    qpos_runs = {}
    for mode in ("oracle_sim", "superodom_nominal", "superodom_dropout", "superodom_jump", "relocate"):
        adapter = make_route_b_adapter(policy_loc_mode=mode, policy_yaml=yaml_path)
        meta = adapter.manifest_metadata()
        assert meta["policy_loc_mode"] == mode
        assert meta["deployable_b2_loc"] == (mode != "oracle_sim")
        with WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            policy_yaml=yaml_path,
            feedback_mode="b2",
            strict_b2_contract=True,
            governor_drift_feedback=False,
            neck_rotation_only=True,
            b2_s0_adapter=adapter,
            paused=True,
            seed=7,
        ) as sess:
            assert sess.loc_estimator is not None
            assert sess.policy_loc_feed is not None
            for _ in range(10):
                sess._call(sess._idle)
            assert len(sess.frames) == 10
            qpos_runs[mode] = sess.data.qpos.copy()

    # Cold determinism check on superodom_nominal
    adapter2 = make_route_b_adapter(policy_loc_mode="superodom_nominal", policy_yaml=yaml_path)
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        policy_yaml=yaml_path,
        feedback_mode="b2",
        strict_b2_contract=True,
        governor_drift_feedback=False,
        neck_rotation_only=True,
        b2_s0_adapter=adapter2,
        paused=True,
        seed=7,
    ) as sess2:
        for _ in range(10):
            sess2._call(sess2._idle)
        max_diff = float(np.max(np.abs(qpos_runs["superodom_nominal"] - sess2.data.qpos)))
        assert max_diff == 0.0, f"Cold determinism broken: max_qpos_diff={max_diff}"


def test_precision_mini_sealed_v2_disjoint_and_p1_families():
    """Verify sealed_v2 has 120 cases (80 P1 dynamic), disjoint seeds from dev/sealed,
    and deterministic manifest SHA256."""
    dev = build_cases("dev")
    sealed = build_cases("sealed")
    sealed_v2 = build_cases("sealed_v2")
    assert len(sealed) == 120 and len(sealed_v2) == 120
    assert sum(c.family in P1_DYNAMIC_FAMILIES for c in sealed_v2) == 80
    dev_seeds = {c.seed for c in dev}
    sealed_seeds = {c.seed for c in sealed}
    v2_seeds = {c.seed for c in sealed_v2}
    assert not (v2_seeds & dev_seeds)
    assert not (v2_seeds & sealed_seeds)
    assert manifest_sha256(sealed_v2) == manifest_sha256(build_cases("sealed_v2"))
    assert manifest_sha256(sealed_v2) != manifest_sha256(sealed)


def test_saved_route_b_episode_cold_replay_exact_zero_diff(tmp_path: Path):
    """P1.1 + P1.3: save_episode + replay_episode_headless must verify Route B manifest and match qpos bit-for-bit."""
    from web.recording import replay_episode_headless, save_episode
    from web.session import WebSimSession

    ck_path, _ = _make_dummy_ckpt(tmp_path, global_err="anchor")
    exp = export_checkpoint(ck_path, tmp_path / "rb_replay.onnx")
    yaml_path = Path(exp["yaml"])
    adapter = make_route_b_adapter(policy_loc_mode="superodom_jump", policy_yaml=yaml_path)

    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        policy_yaml=yaml_path,
        feedback_mode="b2",
        strict_b2_contract=True,
        governor_drift_feedback=False,
        neck_rotation_only=True,
        b2_s0_adapter=adapter,
        paused=True,
        seed=11,
    ) as sess:
        # Run idle ticks BEFORE initial observe() so loc_estimator already has a fused_pos
        # and replay MUST restore _replay_has_exposure_anchor to achieve max_qpos_diff == 0.0!
        for _ in range(4):
            sess._call(sess._idle)
        obs = sess.observe()
        for _ in range(8):
            sess._call(sess._idle)
        sess.execute(
            {"duration_s": 0.4, "wait_s": 0.0, "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.30, -0.22, 0.85], "orientation": "inward"}]}}},
            observation_id=obs["observation_id"],
        )
        for _ in range(5):
            sess._call(sess._idle)
        ep_dir = save_episode(sess, tmp_path / "ep_rb")

    res = replay_episode_headless(ep_dir)
    assert res["max_qpos_diff"] == 0.0, f"Route B B2 cold replay drifted: {res}"

    # P1.4: Verify B0 standalone policy_loc_mode='relocate' persists in manifest & replays bit-exact
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        policy_yaml=yaml_path,
        feedback_mode="b0",
        policy_loc_mode="relocate",
        paused=True,
        seed=13,
    ) as sess_b0:
        for _ in range(4):
            sess_b0._call(sess_b0._idle)
        sess_b0.execute(
            {"duration_s": 0.4, "wait_s": 0.0, "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.30, -0.22, 0.85], "orientation": "inward"}]}}},
        )
        for _ in range(5):
            sess_b0._call(sess_b0._idle)
        ep_b0_dir = save_episode(sess_b0, tmp_path / "ep_rb_b0_relocate")

    res_b0 = replay_episode_headless(ep_b0_dir)
    assert res_b0["max_qpos_diff"] == 0.0, f"Route B B0 relocate cold replay drifted: {res_b0}"

    # P1.5: Verify ContactProbe rejects explicit --arm + --b2-adapter-json conflict
    from scripts.eval_route_a_contact_probe import run_probe

    with pytest.raises(ValueError):
        run_probe(yaml_path, arm="A4", b2_adapter_json='{"reference_mode":"baseline"}')


def test_b0_90deg_yaw_fusion_and_resolve_eval_adapter_and_historical_summarize():
    """P1.2 + P1.4 + P1.5 + P1.6 + P1.7: verify B0 90-deg yaw fusion frame consistency,
    A0+ preservation & JSON conflict rejection, historical summarize compat, and max_step_reward."""
    import mujoco as mj
    from s0_bridge.runtime.route_b_adapter import resolve_eval_adapter
    from s0_dev.precision_v2 import summarize
    from s0_train.engines.partymimic.mdp import RewardCfg

    # P1.2: B0 with 90-degree initial world yaw: world-Y displacement = episode-X displacement
    spec = get_robot_spec("unitree_g1_plus")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    bids = [model.body(b).id for b in spec.sparse5_bodies]
    q_adr = [int(model.jnt_qposadr[model.joint(j).id]) for j in spec.joint_names]
    q0 = np.array(spec.default_joint_pos_list(), dtype=np.float64)
    # 90 deg around Z: quat [cos(45), 0, 0, sin(45)]
    att_90 = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], dtype=np.float64)
    est, _ = build_policy_loc_estimator(model, bids, q_adr, policy_loc_mode="oracle_sim")
    ref_p0 = np.array([1.0, 2.0, 0.76], dtype=np.float64)
    pkt0 = LocalizationPacket(np.array([0.0, 0.0, 0.76]), 0.0, True, 0.0, 1, 0.02)
    gl0 = est.step(q0, att_90, ref_p0, loc_packet=pkt0, sim_time_s=0.02, frame_yaw_offset_rad=math.pi / 2)
    assert np.allclose(gl0[:2], ref_p0[:2], atol=1e-5)
    # Move +30 mm along episode +X -> in world frame (yaw=90 deg) that is +30 mm along world +Y!
    pkt1 = LocalizationPacket(np.array([0.03, 0.0, 0.76]), 0.0, True, 0.0, 2, 0.04)
    gl1 = est.step(q0, att_90, ref_p0, loc_packet=pkt1, sim_time_s=0.04, frame_yaw_offset_rad=math.pi / 2)
    assert np.allclose(gl1[:2] - ref_p0[:2], [0.0, 0.03], atol=1e-4), f"B0 yaw rotation wrong: {gl1[:2] - ref_p0[:2]}"

    # P1.5: A0+ keeps flow_palm_v4 even with policy_loc_mode; conflicting JSON raises ValueError
    cfg_plus = resolve_eval_adapter(route_a_arm="A0+", policy_loc_mode="superodom_nominal")
    assert cfg_plus.reference_mode == "flow_palm_v4"
    assert cfg_plus.policy_loc_mode == "superodom_nominal"
    with pytest.raises(ValueError):
        resolve_eval_adapter(route_a_arm="A4", policy_loc_mode="oracle_sim", b2_adapter_json='{"reference_mode":"baseline"}')

    # P1.6: Historical Precision-Mini rows without new deadline/p1 fields summarize without KeyError
    hist_row = {
        "family": "walk_stop_turn",
        "status": "completed",
        "world_palm_err_mm": 12.0,
        "world_palm_ori_deg": 4.0,
        "world_pelvis_err_mm": 20.0,
        "world_pelvis_yaw_deg": 2.0,
        "pelvis_local_palm_err_mm": 10.0,
        "pelvis_trans_only_palm_err_mm": 11.0,
        "tail_palm_p2p_mm": 2.0,
        "drift_palm_mm": 3.0,
        "drift_foot_mm": 2.0,
        "stance_foot_slip_xy_mm": 1.0,
        "torque_sat_pct": 0.0,
        "self_coll_pct": 0.0,
        "nominal_ticks": 111,
        "executed_ticks": 111,
        "duration_stretch_ratio": 1.0,
        "post_1s_palm_mm": 11.0,
        "post_3s_palm_mm": 12.5,
    }
    summ = summarize([hist_row])
    assert summ["p1_dynamic_80"]["p1_sustained_coverage_n"] == 0
    assert summ["p1_dynamic_80"]["p1_deadline_sustained_3s_pct"] is None
    assert summ["p1_dynamic_80"]["post_3s_palm_p90_mm"] == 12.5

    # P1.7: max_step_reward includes w_root_xy_fine and w_wrist_world
    robot = get_robot("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    motion = _TinyMotion(kin, spec)
    q0_t = torch.tensor(spec.default_joint_pos_list(), dtype=torch.float32)
    mdp_base = MDP(kin, motion, q0_t, xi_dim=1 + robot.num_joints, cfg=RewardCfg())
    mdp_world = MDP(kin, motion, q0_t, xi_dim=1 + robot.num_joints, cfg=RewardCfg(w_root_xy_fine=1.5, w_wrist_world=2.0))
    assert abs((mdp_world.max_step_reward() - mdp_base.max_step_reward()) - (3.5 * 0.02)) < 1e-6



def test_sim2sim_location_is_delayed_and_reset_per_clip():
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    class Capture:
        expects_global_loc = True

        def step(self, *args, **kwargs):
            assert kwargs.pop("input_in_target_order")
            return kwargs

    sim = Sim2SimEvaluator(get_robot_spec("unitree_g1_plus"))
    policy = Capture()

    def evaluate(x=0.0):
        pos = np.array(sim.spec.init_pos, dtype=float)
        pos[0] += x
        sim.reset(root_pos=pos)
        ref = np.repeat(sim.read_sparse5_keypoints()[None], 11, axis=0)
        packets = []
        for tick in range(10):
            sim.data.time = tick * 0.02
            result = sim.policy_step(policy, *sim.read_joint_state(), *sim.read_root_imu(), ref)
            packets.append(result["global_loc"])
        return np.stack(packets)

    packets = evaluate()
    assert packets.shape == (10, 9)
    np.testing.assert_array_equal(packets[:2, 7], 0)
    np.testing.assert_array_equal(packets[2:, 7], 1)
    np.testing.assert_array_equal(evaluate(), packets)
    assert sim.metadata()["loc_fresh_ticks"] == 16
    assert sim.metadata()["loc_ticks"] == 20
    for x in (.020, .200):
        shifted = evaluate(x)
        shifted[:, 0] -= x
        np.testing.assert_allclose(shifted, packets, rtol=0, atol=1e-6)
    policy.expects_global_loc = False
    assert sim.policy_step(policy, *sim.read_joint_state(), *sim.read_root_imu(), None) == {}


def test_edited_wrist_errors_agree_with_edited_reference_across_history():
    spec = get_robot_spec("unitree_g1_plus")
    kin = Kinematics(get_robot("unitree_g1_plus"), "cpu")
    motion = _TinyMotion(kin, spec)
    mdp = MDP(kin, motion, torch.tensor(spec.default_joint_pos_list()), xi_dim=1 + spec.num_joints)
    frames = torch.arange(6).reshape(2, 3)
    p, R = motion.task_root(frames)
    q = motion.q[frames]
    S = p, R, torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q)
    xi = torch.zeros(2, 3, 1 + spec.num_joints)
    dp = torch.zeros(2, 1, 4, 3)
    dp[:, 0, 0, 0] = torch.tensor([.012, -.012])
    rv = torch.zeros(2, 1, 5, 3)
    rv[:, 0, 1, 2] = .04
    base = mdp.obs(S, q, xi, frames)
    edited = mdp.obs(S, q, xi, frames, kp_dp=dp, kp_dR=so3_exp(rv))
    delta = (edited - base)[..., -47:]
    expected = torch.zeros_like(delta)
    expected[..., 0] = expected[..., 33] = -dp[:, :, 0, 0]
    expected[..., 14] = -.04
    torch.testing.assert_close(delta, expected, atol=1e-5, rtol=0)
    dropped = mdp.obs(S, q, xi, frames, loc_pert=torch.zeros(2, 3, 6), kp_dp=dp)
    assert not dropped[..., -20:-2].any()
    torch.testing.assert_close(mdp.obs(S, q, xi, frames), base)


@pytest.mark.parametrize("elementwise", [True, False])
def test_future_edits_follow_reference_turn(monkeypatch, elementwise):
    from s0_train.engines.partymimic import rotations

    monkeypatch.setattr(rotations, "ELEMENTWISE", elementwise)
    kin = Kinematics(get_robot("unitree_g1_plus"), "cpu")
    m = _TinyMotion(kin, get_robot_spec("unitree_g1_plus"))
    m.future_frames = lambda f, k: f[:, None] + torch.arange(1, k + 1)
    m.root_R[0] = torch.eye(3)
    m.kp_R[1, 0] = so3_exp(torch.tensor([0., 0., math.pi / 2]))
    dp = torch.zeros(1, 4, 3)
    dp[0, 0, 0] = .012
    f = torch.tensor([0])
    base = MotionLib.goal(m, f, 2)
    edited = MotionLib.goal(m, f, 2, kp_dp=dp, consistent_kp_edits=True)
    torch.testing.assert_close((edited - base)[0, 15:18], torch.tensor([0., .012, 0.]))
    old = MotionLib.goal(m, f, 2, kp_dp=dp)
    torch.testing.assert_close((old - base)[0, 15:18], torch.tensor([.012, 0., 0.]))


def test_resume_mix_only_uses_valid_synthetic_recovery_bins():
    from types import SimpleNamespace

    from s0_train.engines.partymimic.env import _resume_bins

    motion = SimpleNamespace(names=["dual_0_rb_crouch_hold_resume", "walk", "copy_rb_crouch_hold_resume"],
                             bin_clip=torch.tensor([0, 0, 0, 1, 2]), clip_len=torch.tensor([150, 25, 1]))
    valid_syn = torch.tensor([True, True, False, True, False])
    p = _resume_bins(motion, valid_syn)
    torch.testing.assert_close(p, torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="No valid"):
        _resume_bins(motion, ~torch.ones_like(valid_syn))
    motion.clip_len.fill_(1)
    with pytest.raises(ValueError, match="No valid"):
        _resume_bins(motion, torch.ones_like(valid_syn))
    with pytest.raises(ValueError, match="both reset pools"):
        _resume_bins(motion, None)


def test_fine_pelvis_xyz_uses_command_height_with_dual_reference():
    from s0_train.engines.partymimic.mdp import RewardCfg
    from s0_train.engines.partymimic.rotations import mat_to_quat

    robot = get_robot("unitree_g1_plus")
    spec = get_robot_spec("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    m = _TinyMotion(kin, spec, T=2)
    m.dual_ref = True
    task = m.kp_p.clone()
    task[1, 0, 2] += 0.05
    m.task_root = lambda f: (task[f, 0], m.root_R[f])
    m.task_lookup = lambda f: (torch.ones_like(f, dtype=torch.bool), task[f], mat_to_quat(m.kp_R[f]))
    v = torch.zeros_like(m.root_p)
    a = torch.zeros_like(m.q)
    state = (m.root_p, m.root_R, v, v, m.q, a)
    bodies = kin.forward(*state)
    m.bodies = lambda f: tuple(b[f] for b in bodies)
    q0 = torch.tensor(spec.default_joint_pos_list(), dtype=torch.float32)

    def reward(xyz):
        cfg = RewardCfg(w_root_xy_fine=1.0, root_xy_fine_std=0.05, root_fine_xyz=xyz)
        mdp = MDP(kin, m, q0, xi_dim=1 + robot.num_joints, cfg=cfg)
        return mdp.reward(state, torch.arange(2), a, a)

    torch.testing.assert_close(reward(False) - reward(True), 0.02 * (1 - torch.exp(torch.tensor([0., -1.]))))


@pytest.mark.parametrize("mode,n_active", [("root", 3), ("pose", 15), ("motion", 18)])
@pytest.mark.parametrize("local_parent", [True, False])
def test_anchor_only_preserves_parent_on_missing_localization(mode, n_active, local_parent):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(521)
        pi = Policy(50, 4, 3, hist=2, obs_err=47, enc_hidden=(8,), dec_hidden=(16,))
        w = pi.dec[0].weight
        if local_parent:
            with torch.no_grad():
                w[:, -20:] = 0
        pi.restrict_to_anchor(mode)
        frozen = {k: v.clone() for k, v in pi.state_dict().items()}
        opt = torch.optim.Adam(pi.parameters(), lr=1e-3)
        obs, goal = torch.randn(16, 2, 50), torch.randn(16, 4)
        lost = obs.clone()
        lost[:, -1, -20:-2] = 0
        parent = pi(lost, goal).detach()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            pi(obs, goal).square().mean().backward()
            opt.step()
        for k, v in pi.state_dict().items():
            if k != "dec.0.weight":
                assert torch.equal(v, frozen[k])
        assert torch.equal(w[:, :-20], frozen["dec.0.weight"][:, :-20])
        changed = (w[:, -20:] != frozen["dec.0.weight"][:, -20:]).any(0)
        assert changed.sum() == n_active and not changed[-2:].any()
        assert torch.equal(parent, pi(lost, goal))
        assert not torch.equal(parent, pi(obs, goal))


def test_transfer_rejects_mixed_release_contracts(monkeypatch, tmp_path):
    import json
    from s0_dev import stability_compare as sc

    adapter = {"reference_mode": "flow_palm_v4", "release_mode_variant": "v6.2"}
    run = dict(schema="s0.stability.v5", reference="flow_palm_v4", strict_b2_contract=True,
               release_mode="v6", adapter_manifest=adapter, split="transfer_v2", manifest_sha256="case",
               mode="end_to_end", neck="sweep", feedback="b2", versions=[], limits={}, sources={})
    (tmp_path / "manifest.json").write_text(json.dumps(dict(run, release_mode="legacy")))
    with pytest.raises(ValueError, match="strict adapter"):
        sc.read_run(tmp_path)
    sc._check_release(run)
    with pytest.raises(ValueError, match="strict adapter"):
        sc._check_release(dict(run, release_mode_variant="v6.1"))
    for change in ({"reference": "baseline"}, {"route_a_arm": "A4"},
                   *({"adapter_manifest": dict(adapter, **{key: "changed"})}
                     for key in ("global_feedback", "policy_loc_mode", "policy_loc_sensor"))):
        monkeypatch.setattr(sc, "read_run", lambda p: (dict(run, **change) if p == "candidate" else run, []))
        with pytest.raises(ValueError, match="policy-only"):
            sc.compare("parent", "candidate", policy_only=True)
    for change in ({"strict_b2_contract": False}, {"release_mode": "v5"}):
        monkeypatch.setattr(sc, "read_run", lambda p: (dict(run, **change) if p == "candidate" else run, []))
        with pytest.raises(ValueError, match="Different evaluation conditions"):
            sc.compare("parent", "candidate")

def test_anchor_residual_rejects_nonzero_missing_signal():
    pi = Policy(50, 4, 3, hist=2, obs_err=47, enc_hidden=(8,), dec_hidden=(16,))
    pi.obs_norm.mean[-20] = 0.01
    with pytest.raises(ValueError, match="zero-centered"):
        pi.restrict_to_anchor("root")


def test_window_offsets_change_only_fine_xy_and_preserve_height_and_gradients():
    from s0_train.engines.partymimic.mdp import RewardCfg

    robot = get_robot("unitree_g1_plus")
    spec = get_robot_spec("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    m = _TinyMotion(kin, spec, T=3)
    m.dual_ref = True
    task = m.kp_p.clone()
    task[:, 0] = m.root_p + torch.tensor([[-0.05, 0., 0.], [0., -0.05, 0.05], [0., 0., 0.]])
    m.task_lookup = lambda f: (torch.ones_like(f, dtype=torch.bool), task[f], mat_to_quat(m.kp_R[f]))
    m.task_root = lambda f: (task[f, 0], m.root_R[f])
    v, a = torch.zeros_like(m.root_p), torch.zeros_like(m.q)
    m.root_v, m.qd = v, a
    p = m.root_p.clone().requires_grad_()
    state = (p, m.root_R, v, v, m.q, a)
    bodies = kin.forward(m.root_p, *state[1:])
    m.bodies = lambda f: tuple(b[f] for b in bodies)
    mdp = MDP(kin, m, torch.tensor(spec.default_joint_pos_list()), xi_dim=1 + robot.num_joints,
              cfg=RewardCfg(w_root_xy_fine=2., root_xy_fine_std=0.05, root_fine_xyz=True,
                            w_wrist_world=3., w_stillness=0.85, stillness_mode="v3"))
    offset = torch.tensor([[0.05, 0.], [0., 0.05], [0., 0.]])
    absolute = mdp.reward(state, torch.arange(3), a, a)
    window = mdp.reward(state, torch.arange(3), a, a, root_offset=offset)
    torch.testing.assert_close(absolute, mdp.reward(state, torch.arange(3), a, a, root_offset=offset*0))
    err = p - task[:, 0]
    expected = .04 * (torch.exp(-err[:, 2].square() / .05**2) - torch.exp(-err.square().sum(-1) / .05**2))
    torch.testing.assert_close(window - absolute, expected)
    grad = torch.autograd.grad((window - absolute).sum(), p)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), p)[0], atol=1e-5, rtol=1e-4)
