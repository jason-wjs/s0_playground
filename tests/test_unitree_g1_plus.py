"""G1+ contracts across MuJoCo, Web, motion synthesis and PartyMimic."""

from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch

from s0_assets.registry import get_robot_spec
from s0_train.engines.partymimic.dr import XiLayout
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.robot import get_robot


def _dr_robot(name):
    robot = get_robot(name)
    gains = ((tuple(range(len(robot.robot_cfg().articulation.actuators))), (0.8, 1.2), (0.8, 1.2)),)
    return replace(robot, dr=replace(robot.dr, static=True, pd_gain_scale=gains,
                                     armature_range=(0.8, 1.2), damping_range=(0.8, 1.2)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="local CUDA required for Warp graph capture")
def test_auxiliary_cuda_graph(tmp_path, monkeypatch):
    import warp as wp
    from mjlab.sim.sim_data import TorchArray
    from s0_train.engines.partymimic.env import TrackingSim, make_sim
    from s0_train.engines.partymimic.mdp import MDP
    from s0_train.engines.partymimic.motion import MotionLib

    robot = _dr_robot("g1p")
    dev = "cuda:0"
    kin = Kinematics(robot, dev)
    q = torch.tensor(robot.default_joint_pos_list(), device=dev)
    np.savez(tmp_path / "standing.npz", fps=[50.0], root_pos=np.tile([0, 0, 0.76], (120, 1)),
             root_quat=np.tile([1, 0, 0, 0], (120, 1)), joint_pos=np.tile(q.cpu().numpy(), (120, 1)))
    motion = MotionLib.from_dir(str(tmp_path), robot, kin, dev)
    motion.set_interface("sparse5", robot.tracked_bodies, "none", explicit_sparse5=robot.sparse5_bodies)
    mdp = MDP(kin, motion, q, XiLayout(robot, dev).dim)
    env = TrackingSim(make_sim(robot), 2, robot, motion, mdp, dev, aux_dr=True, reset_noise=False)
    assert env.robot.num_joints == env.sim.mj_model.nu == 31
    assert env.randomizer.dof_ids.numel() == 29
    assert (env.xi[:, env.layout.slices["kp"]] != 1).any()
    for actuator in env.robot.actuators:
        if set(actuator.target_names).intersection(robot.auxiliary_joint_names):
            ids = actuator.global_ctrl_ids
            gains = env.sim.model.actuator_gainprm[:, ids, 0]
            default = env.sim.get_default_field("actuator_gainprm")[ids, 0]
            torch.testing.assert_close(gains, default.expand_as(gains))
    env.set_act_lag(0, 2)
    mask = torch.tensor([True, False], device=dev)
    action = torch.zeros(2, 29, device=dev)
    frames = torch.zeros(2, dtype=torch.long, device=dev)
    env.reset(torch.arange(2, device=dev), frames)

    def step():
        env.step_core(action)
        env.reset_masked(mask, frames)

    for _ in range(3):
        step()
    # Same stream ownership as train.collect_graphed_step.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    env.sim.use_cuda_graph = False
    monkeypatch.setattr(TorchArray, "__setitem__", lambda self, idx, value: self._tensor.__setitem__(idx, value))
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        stream = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.capture_begin(stream=stream, external=True)
            try:
                step()
            finally:
                wp_graph = wp.capture_end(stream=stream)
    before = env.aux_target.clone()
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    assert wp_graph is not None
    assert env.state()[-1].shape == (2, 29)
    assert torch.isfinite(env.robot.data.joint_pos).all()
    assert (env.aux_target[0] == 0).all()
    assert (env.aux_target - before).abs().max() <= 0.12001
    assert ((env.aux_target >= env.aux_lo) & (env.aux_target <= env.aux_hi)).all()
    assert env.robot.data.joint_pos[1, env.aux_idx].abs().max() > 0


def test_asset_and_dex3_mapping():
    from s0_assets.validate import validate_robot
    from web.composer import BodyControl, compose_world

    spec = get_robot_spec("g1_pl")
    assert spec.joint_names == get_robot_spec("g1").joint_names
    assert spec.num_joints == len(spec.action_scale) == 29
    assert spec.hardware_joint_names == spec.all_joint_names == spec.joint_names + ("neck_pitch_joint", "neck_yaw_joint")
    m = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    assert [m.actuator(i).name for i in range(m.nu)] == list(spec.all_joint_names)
    assert m.body_mass.sum() == pytest.approx(35.312054)
    roto = mj.MjModel.from_xml_path(str(spec.mjcf_path.with_name("roto.xml")))
    for name in spec.all_joint_names:
        group = spec.actuator_for_joint(name)
        assert roto.numeric(f"velocity_limit/{name}").data[0] == group.velocity_limit
        assert m.actuator(name).ctrlrange[1] == group.effort_limit
        assert m.dof_armature[m.joint(name).dofadr[0]] == group.armature
    d = mj.MjData(m)
    d.qpos[:3] = spec.init_pos
    d.qpos[7:] = spec.default_joint_pos_list() + spec.default_auxiliary_joint_pos_list()
    mj.mj_forward(m, d)
    # Named FK fixture from Unitree unitree_ros 4005a1b0c3 g1_pl.xml, before the subtree move.
    assert d.ncon == 0
    for body, xyz in {
        "pelvis": [0, 0, 0.76],
        "torso_link": [-0.0039635, 0, 0.804],
        "left_ankle_roll_link": [-0.00141752, 0.11850645, 0.03830197],
        "right_ankle_roll_link": [-0.00141752, -0.11850645, 0.03830197],
        "left_wrist_yaw_link": [0.10081298, 0.22212804, 0.74571598],
        "right_wrist_yaw_link": [0.10081298, -0.22212804, 0.74571598],
        "head_link": [0.0095965, -0.000002, 1.18106],
    }.items():
        np.testing.assert_allclose(d.body(body).xpos, xyz, atol=1e-8)
    camera = d.site("camera_left_reference")
    np.testing.assert_allclose(camera.xpos, [0.0595185, 0.028717, 1.253573])
    np.testing.assert_allclose(camera.xmat[::4], [0.70339475, 1, 0.70339475])
    assert validate_robot(spec.name, 50)["hands"]["dex3_1"]["nominal_clearance"]["min_clearance_mm"] > 0

    world = compose_world(spec.name, "dex3_1")
    m, body = world.model, BodyControl(world)
    assert len(body.direct) == 29 and len(body.aux_direct) == 2
    assert m.nu == m.njnt - 1 == 45
    assert sorted(m.actuator_trnid[:, 0]) == list(range(1, 46))
    assert world.audit_info["palm_pos_err_mm"] < 1e-5
    assert world.audit_info["mass_err_pct"] < 1e-3
    d = mj.MjData(m)
    body.reset(d, 0)
    d.qpos[body.aux_q] = [0.2, -0.2]
    body.step(d, body.default, {})
    assert np.all(abs(d.ctrl[body.aux_direct]) > 0)


@pytest.fixture(scope="module")
def policy():
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy

    path = Path(__file__).resolve().parents[1] / "outputs/deploy/unitree_g1_s2_v6/policy_s2.yaml"
    if not path.exists():
        pytest.skip("G1 v6 deployment bundle unavailable")
    return Sparse5RuntimePolicy(Sparse5PolicyConfig.from_yaml(path), intra_op_num_threads=1)


@pytest.mark.parametrize("mode,pd,effort", [
    ("locked", "robot", "policy"),
    ("neutral_pd", "policy", "policy"),
    ("sweep", "policy", "robot"),
    ("step", "robot", "robot"),
])
def test_cross_robot_rollout(policy, mode, pd, effort):
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    spec = get_robot_spec("g1p")
    ev = Sim2SimEvaluator(spec, allow_cross_robot=True, neck_mode=mode, pd_source=pd, effort_source=effort)
    result = ev.eval_trajectory(np.tile(ev.get_standing_keypoints(), (50, 1, 1)), policy=policy)
    assert result["completed_steps"] == 50 and np.isfinite(ev.data.qpos).all()
    assert result["cross_robot_eval"] and result["neck_mode"] == mode
    assert (result["pd_source"], result["effort_source"]) == (pd, effort)
    np.testing.assert_allclose(result["kp"], policy.cfg.joint_kp if pd == "policy" else spec.kp_list())
    np.testing.assert_allclose(result["kd"], policy.cfg.joint_kd if pd == "policy" else spec.kd_list())
    limits = policy.cfg.effort_limit if effort == "policy" else spec.effort_limit_list()
    np.testing.assert_allclose(result["effort_limit"], limits)
    np.testing.assert_allclose(ev.model.actuator_ctrlrange[ev.j_act_id, 1], limits)
    np.testing.assert_allclose(ev.model.jnt_actfrcrange[ev.body_ids, 1], limits)
    np.testing.assert_allclose(result["action_scale"], policy.cfg.action_scale)
    for key in ("torque_saturation_pct", "velocity_saturation_pct"):
        assert list(result[key]) == list(ev.names)
        assert all(0 <= x <= 100 for x in result[key].values())
    if mode == "locked":
        assert ev.model.nu == 29 and ev.model.njnt == 30
        assert ev.model.body_mass.sum() == pytest.approx(35.312054)
        assert ev.model.body("head_link").weldid == ev.model.body("torso_link").id
        assert ev.model.site("camera_left_reference").bodyid == ev.model.body("head_link").id
    elif mode == "neutral_pd":
        assert result["neck_tracking"]["static_err_deg"] < 2
    else:
        assert np.all(np.abs(ev.data.qpos[ev.aux_q]) > 0.1)


def test_cross_robot_requires_opt_in_and_order(policy, monkeypatch):
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    ev = Sim2SimEvaluator(get_robot_spec("g1_plus"))
    with pytest.raises(ValueError, match="allow-cross-robot"):
        ev.configure(policy)
    ev.allow_cross_robot = True
    monkeypatch.setattr(policy, "cfg", replace(policy.cfg, joint_names=policy.cfg.joint_names[::-1]))
    with pytest.raises(ValueError, match="order"):
        ev.configure(policy)


def test_policy_layout_and_synthesis():
    from s0_data.agent_synth.core.palm import load_palm_envelope
    from s0_data.agent_synth.core.prior import load_motion_prior
    from s0_data.agent_synth.dsl import generate_scene, get_robot_profile
    from s0_data.agent_synth.online import OnlineStartState, compile_command

    g1, plus = _dr_robot("g1"), _dr_robot("g1p")
    kin = Kinematics(plus, "cpu")
    assert kin.num_bodies == 30 and "head_link" not in kin.body_names
    assert kin.body_names == Kinematics(g1, "cpu").body_names
    a, b = XiLayout(g1, "cpu"), XiLayout(plus, "cpu")
    assert a.dim == b.dim and a.slices == b.slices
    assert get_robot_profile("g1_pl").name == plus.name
    assert load_motion_prior(plus.name)["source"] == load_motion_prior(g1.name)["source"]
    palm = load_palm_envelope(plus.name)
    np.testing.assert_allclose(palm.transform("right")[0], [0.115, 0.047, 0])
    offline = generate_scene("g1_plus", "loco_stop", stage="walk_to_stop").robots[0]
    online = compile_command(OnlineStartState.from_nominal("g1p"), {"base_move": {"target_xy": [0.3, 0]}})
    for pos in (offline.sparse5_pos, online.sparse5_pos_O):
        assert pos.shape[1:] == (6, 3) and np.isfinite(pos).all()


@pytest.mark.parametrize("full", [True, False])
def test_init_reset_wm(full):
    from s0_train.engines.partymimic.networks import Policy, init_policy_only

    def actor():
        return Policy(8, 10, 29, enc_hidden=(8,), dec_hidden=(8,))

    source, pi, learner = actor(), actor(), actor()
    source.obs_norm.mean.fill_(2)
    source.goal_norm.mean.fill_(3)
    ck = {"pi": source.state_dict()}
    if full:
        ck.update(pi_live=actor().state_dict(), wm={}, critic={}, opt_pi={}, opt_wm={}, opt_v={})
    ema = torch.optim.swa_utils.AveragedModel(learner)
    init_policy_only(ck, pi, learner, ema)
    for model in (pi, learner, ema.module):
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, ck["pi"][key])


def test_g1_plus_freejoint_and_ground_friction_parity():
    import mujoco
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    g1 = Sim2SimEvaluator(get_robot_spec("unitree_g1"))
    g1p = Sim2SimEvaluator(get_robot_spec("unitree_g1_plus"))
    for ev in (g1, g1p):
        ev.reset()
        for _ in range(40):
            mujoco.mj_step(ev.model, ev.data)
        np.testing.assert_allclose(ev.model.dof_damping[:6], 0.0)
        np.testing.assert_allclose(ev.model.dof_frictionloss[:6], 0.0)
    g1_fric = [tuple(np.round(g1.data.contact[i].friction[:5], 6)) for i in range(g1.data.ncon)]
    g1p_fric = [tuple(np.round(g1p.data.contact[i].friction[:5], 6)) for i in range(g1p.data.ncon)]
    assert g1_fric and g1p_fric
    assert set(g1p_fric) == set(g1_fric) == {(1.0, 1.0, 0.005, 0.0001, 0.0001)}


def test_compare_rejects_confounded_control_conditions():
    from s0_dev.compare import _control_identity
    from types import SimpleNamespace

    spec = get_robot_spec("unitree_g1_plus")
    job_p = SimpleNamespace(robot="unitree_g1_plus")
    a = _control_identity(
        job_p,
        {
            "pd_source": "policy",
            "effort_source": "robot",
            "neck_mode": "locked",
            "auxiliary_joint_names": [],
            "effort_limit": spec.effort_limit_list(),
        },
    )
    b = _control_identity(
        job_p,
        {
            "pd_source": "policy",
            "effort_source": "robot",
            "neck_mode": "sweep",
            "auxiliary_joint_names": ["neck_pitch_joint", "neck_yaw_joint"],
            "effort_limit": spec.effort_limit_list(),
        },
    )
    assert a != b
    with pytest.raises(ValueError, match="Missing control metadata"):
        _control_identity(job_p, {})
    with pytest.raises(ValueError, match="Missing auxiliary_joint_names"):
        _control_identity(job_p, {"pd_source": "policy", "effort_source": "policy", "neck_mode": "locked"})
    with pytest.raises(ValueError, match="Missing kp/kd"):
        _control_identity(job_p, {"pd_source": "robot", "effort_source": "policy", "neck_mode": "locked", "auxiliary_joint_names": []})
    with pytest.raises(ValueError, match="Missing effort_limit"):
        _control_identity(job_p, {"pd_source": "policy", "effort_source": "robot", "neck_mode": "locked", "auxiliary_joint_names": []})
    with pytest.raises(ValueError, match="Inconsistent auxiliary_joint_names"):
        _control_identity(job_p, {"pd_source": "policy", "effort_source": "policy", "neck_mode": "locked", "auxiliary_joint_names": ["neck_pitch_joint", "neck_yaw_joint"]})


def test_eval_benchmark_pt_rejects_robot_mismatch(tmp_path):
    from scripts.eval_benchmark import evaluate_pt_checkpoint

    ck_path = tmp_path / "g1_dummy.pt"
    torch.save({"args": {"robot": "unitree_g1"}}, ck_path)
    with pytest.raises(ValueError, match="does not match requested --robot"):
        evaluate_pt_checkpoint(ck_path, entries=[], robot_name="unitree_g1_plus", device="cpu")


def test_web_recording_persists_control_options(tmp_path):
    from web.recording import replay_episode_headless
    from web.session import WebSimSession

    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="none",
        scene="empty_sandbox",
        seed=0,
        paused=True,
        neck_mode="locked",
        pd_source="robot",
        effort_source="robot",
        allow_cross_robot=True,
    ) as session:
        session.execute({"base_move": {"target_xy": [0.0, 0.0]}, "duration_s": 0.2})
        ep_dir = session.save_episode(tmp_path / "ep_locked")
    replay = replay_episode_headless(ep_dir)
    assert replay["max_qpos_diff"] < 1e-6


def test_neck_tracking_separates_static_and_tail_error(policy):
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    spec = get_robot_spec("g1p")
    ev_sweep = Sim2SimEvaluator(spec, allow_cross_robot=True, neck_mode="sweep")
    res_sweep = ev_sweep.eval_trajectory(np.tile(ev_sweep.get_standing_keypoints(), (40, 1, 1)), policy=policy)
    assert res_sweep["neck_tracking"]["static_err_deg"] is None
    assert res_sweep["neck_tracking"]["tail_max_err_deg"] >= 0.0
    ev_neutral = Sim2SimEvaluator(spec, allow_cross_robot=True, neck_mode="neutral_pd")
    res_neutral = ev_neutral.eval_trajectory(np.tile(ev_neutral.get_standing_keypoints(), (40, 1, 1)), policy=policy)
    assert res_neutral["neck_tracking"]["static_err_deg"] is not None
    assert res_neutral["neck_tracking"]["static_err_deg"] < 2.0


def test_export_onnx_torch_kinematics_matches_partymimic():
    import torch
    from s0_bridge.export_onnx import TorchKinematics
    from s0_train.engines.partymimic.kinematics import Kinematics
    from s0_train.engines.partymimic.robot import get_robot

    spec = get_robot_spec("unitree_g1_plus")
    pm_kin = Kinematics(get_robot("unitree_g1_plus"), device="cpu")
    exp_kin = TorchKinematics(spec, device="cpu")
    assert exp_kin.body_names == pm_kin.body_names
    assert exp_kin.tracked_idx == pm_kin.tracked_idx

    g = torch.Generator().manual_seed(7)
    R = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
    q = torch.randn(4, spec.num_joints, generator=g) * 0.25
    p_pm, r_pm = pm_kin.pose(R, q, exp_kin.sparse5_tracked_idx)
    p_exp, r_exp = exp_kin.pose(R, q, exp_kin.sparse5_tracked_idx)
    assert torch.allclose(p_pm, p_exp, atol=1e-6)
    assert torch.allclose(r_pm, r_exp, atol=1e-6)
