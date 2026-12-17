"""Stage-2 actor/teacher separation, mixed caches, hold kinematics and damping."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import CONTROL_DT, MDP, RewardCfg
from s0_train.engines.partymimic.motion import MotionLib
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import mat_to_quat, so3_exp


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    q = np.asarray(robot.default_joint_pos_list(), np.float32)
    src = {
        "root_pos": np.tile([0.0, 0.0, 0.76], (8, 1)).astype("f"),
        "root_quat": np.tile([1, 0, 0, 0], (8, 1)).astype("f"),
        "joint_pos": np.tile(q, (8, 1)),
        "joint_names": robot.joint_names,
        "fps": 50,
    }
    np.savez(tmp_path / "a.npz", **src)

    def load(**kwargs):
        motion = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu", **kwargs)
        motion.set_interface("sparse5", robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
        return motion

    def mdp(motion, **kwargs):
        obj = MDP(kin, motion, torch.from_numpy(q), 1, cfg=RewardCfg(**kwargs))
        obj.feet = motion.kp[4:]
        return obj

    return src, load, mdp


def test_legacy_and_v2(setup):
    _, load, make = setup
    m = load(dual_ref=True)
    assert m.has_r_task is m.r_task_pos is m.r_task_quat is None
    f = torch.zeros(3, dtype=torch.long)
    S = list(m.ref_state(f))
    a = torch.zeros_like(S[4])
    a[0, :12], a[1, 12:15], a[2, 15:] = 1, 1, 1
    S[5] = a.clone()
    prev = torch.zeros_like(a)
    base = make(m).reward(S, f, a, prev)
    legacy = make(m, w_stillness=1)
    expected = base - (S[5].square().mean(-1) + a.square().sum(-1) / 29) * CONTROL_DT
    assert torch.equal(legacy.reward(S, f, a, prev), expected)
    v2 = make(m, w_stillness=1, stillness_mode="v2", stillness_world_w=0)
    weights = torch.tensor([1.0, 1.5, 0.5]) / 3
    torch.testing.assert_close(base - v2.reward(S, f, a, prev), 2 * weights * CONTROL_DT)

    m.joint_names = ("unknown",) * a.shape[-1]
    uniform = make(m, w_stillness=1, stillness_mode="v2", stillness_world_w=0)
    torch.testing.assert_close(uniform.reward(S, f, a, prev), expected)

    # Large tracking errors retain the floor and never backpropagate through the gate.
    S[4] = (S[4] + 0.7).requires_grad_()
    diff = make(m).reward(S, f, a, prev) - v2.reward(S, f, a, prev)
    torch.testing.assert_close(diff, 2 * weights * 0.2 * CONTROL_DT)
    torch.testing.assert_close(torch.autograd.grad(diff.sum(), S[4])[0], torch.zeros_like(a), atol=1e-7, rtol=0)

    S = list(m.ref_state(f))
    S[2][:, 0] = torch.tensor([0.0, 0.1, 10.0])
    base = make(m).reward(S, f, prev, prev)
    v2.cfg = replace(v2.cfg, stillness_world_w=0.5)
    damp = base - v2.reward(S, f, prev, prev)
    # At zero EE tracking error and stationary reference (quiet_ref=1, gate=1), pelvis_damp + ee_damp = 2 * tanh(v^2 / 0.04).
    torch.testing.assert_close(damp, 0.5 * CONTROL_DT * 2.0 * torch.tanh(S[2][:, 0].square() / 0.04))

    # Active standing-base arm reach (root_v == 0, arm moving in reference) must NOT trigger stillness v2 drag!
    import tempfile
    from pathlib import Path

    robot = get_robot("unitree_g1")
    src_reach = dict(setup[0])
    q_reach = src_reach["joint_pos"].copy()
    arm_idx = next(i for i, n in enumerate(robot.joint_names) if "right_shoulder_pitch" in n)
    q_reach[:, arm_idx] += np.arange(8, dtype=np.float32) * 0.05  # 2.5 rad/s arm reach -> wrist > 0.4 m/s
    with tempfile.TemporaryDirectory() as td:
        np.savez(Path(td) / "reach.npz", **{**src_reach, "joint_pos": q_reach})
        kin = Kinematics(robot, "cpu")
        m_reach = MotionLib.from_dir(td, robot, kin, "cpu")
        m_reach.set_interface("sparse5", robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
        f_r = torch.tensor([3])
        S_r = list(m_reach.ref_state(f_r))
        S_r[5] = torch.ones_like(S_r[5])
        prev_r = torch.zeros_like(S_r[4])
        r_base = make(m_reach).reward(S_r, f_r, prev_r, prev_r)
        r_v2 = make(m_reach, w_stillness=1.0, stillness_mode="v2", stillness_world_w=0.5).reward(S_r, f_r, prev_r, prev_r)
        torch.testing.assert_close(r_v2, r_base, atol=1e-5, rtol=0)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("frame", ["pelvis", "world"])
def test_mixed_sidecar_edit_and_teacher_parity(setup, tmp_path, monkeypatch, compact, frame):
    monkeypatch.setenv("PM_COMPACT_MOTION", str(int(compact)))
    monkeypatch.delenv("PM_LAZY_FK", raising=False)
    src, load, make = setup
    m = load()
    pos, rot = m.keypoints(torch.arange(8))
    dp = torch.tensor([0.09, -0.02, 0.01])
    dr = so3_exp(torch.tensor([0.0, 0.35, 0.0]))
    pos += torch.tensor([2.0, 3.0, 0.0])  # task has its own pelvis anchor
    pos[:, 2:] += dp
    rot[:, 2:] = rot[:, 2:] @ dr
    task = torch.cat((pos, mat_to_quat(rot)), -1).numpy()
    np.savez(tmp_path / "b.npz", **src, r_task_sparse5=task)
    opts = {"cache_path": tmp_path / "cache"} if compact else {}
    body, dual = load(**opts), load(dual_ref=True, **opts)
    if compact:
        assert (dual.cache_gen_dir / "r_task.f32").stat().st_size == task.nbytes
    f = torch.tensor([0, 8])
    assert dual.has_r_task[f].tolist() == [False, True]
    S = body.ref_state(f)
    for actual, expected in zip(dual.ref_state(f), S):
        assert torch.equal(actual, expected)
    cfg = {"w_wrist": 1, "w_wrist_ori": 1, "w_ankle": 1, "w_ankle_ori": 1, "wrist_frame": frame}
    b, d = make(body, **cfg), make(dual, **cfg)
    xi = torch.zeros(2, 1)
    assert torch.equal(b.critic_features(S, f, xi), d.critic_features(S, f, xi))
    assert torch.equal(body.goal(f, 10), dual.goal(f, 10, teacher=True))
    g = dual.goal(f, 10).reshape(2, 10, 51)
    torch.testing.assert_close(g[1, :, 15:18] - g[0, :, 15:18], dp.expand(10, 3))
    err = d.kp_err(S[1], S[4], f)
    assert err.shape == (2, 27)
    torch.testing.assert_close(err[1, :12], -dp.repeat(4))
    torch.testing.assert_close(err[1, 12:24], torch.tensor([0.0, -0.35, 0.0]).repeat(4))
    a = torch.zeros_like(S[4])
    rb, rd = b.reward(S, f, a, a), d.reward(S, f, a, a)
    assert rb[0] == rd[0] and rb[1] > rd[1]
    assert torch.equal(make(body).reward(S, f, a, a), make(dual).reward(S, f, a, a))
    # Edits compose on the command reference, so inverse edits recover the teacher.
    edits = {"kp_dp": -dp.expand(1, 4, 3), "kp_dR": dr.T.expand(1, 5, 3, 3).clone()}
    edits["kp_dR"][:, 0] = torch.eye(3)
    torch.testing.assert_close(dual.goal(f[1:], 10, **edits), body.goal(f[1:], 10))
    torch.testing.assert_close(d.reward(dual.ref_state(f[1:]), f[1:], a[1:], a[1:], **edits), rb[1:])


def test_sidecar_resampling_and_validation(setup, tmp_path):
    src, load, _ = setup
    task = np.zeros((8, 6, 7), dtype="f")
    task[..., 0] = np.arange(8)[:, None]
    task[..., 3] = 1
    task[1::2, :, 3] = -1
    src["fps"] = 25
    np.savez(tmp_path / "a.npz", **src, r_task_sparse5=task)
    m = load(dual_ref=True)
    torch.testing.assert_close(m.r_task_pos[:, 0, 0], torch.arange(15) / 2)
    assert torch.all(m.r_task_quat[..., 0].abs() == 1)
    np.savez(tmp_path / "a.npz", **src, r_task_sparse5=task[:-1])
    with pytest.raises(ValueError, match="r_task_sparse5"):
        load(dual_ref=True)


def test_builders(setup, tmp_path):
    from argparse import Namespace

    from scripts.build_g1_hold_dataset import build_one

    src, _, _ = setup
    args = Namespace(out_dir=tmp_path, seed=10000, tail_min_s=3, tail_max_s=3)
    src["root_pos"][:, 0] = np.arange(8) * 0.001
    path = tmp_path / "moving.npz"
    np.savez(path, **src, metadata="keep", custom=np.arange(8))
    original = path.read_bytes()
    entry = {"path": str(path), "subset": "test", "format": "auto", "weight": 1.0}
    row, _ = build_one((args, 0, entry))
    assert path.read_bytes() == original
    assert row["ramp_frames"] == 15 and row["hold_frames"] == 150
    with np.load(row["path"]) as data:
        assert data["metadata"] == "keep" and data["custom"].shape == (173,)
        assert np.all(data["qvel"][-151:] == 0)
        assert np.all(data["body_lin_vel_w"][-151:] == 0)
        np.testing.assert_array_equal(data["root_pos"][:8], src["root_pos"])
        assert np.all(np.diff(data["root_v"][7:23, 0]) < 0)
    src["root_pos"][-1, 2] += 0.3
    np.savez(tmp_path / "unstable.npz", **src)
    entry["path"] = str(tmp_path / "unstable.npz")
    skipped, reasons = build_one((args, 1, entry))
    assert skipped is None and reasons["unstable endpoint"] == 1
    row, _ = build_one((args, 6, None))
    assert row["family"] == "resume" and row["max_wrist_m"] <= 0.045 and row["max_ankle_m"] <= 0.025
    with np.load(row["path"]) as data:
        task = data["r_task_sparse5"]
        assert task.shape == (row["frames"], 6, 7)
        assert np.all(task[-101:] == task[-1]) and np.all(data["qvel"][-101:] == 0)
        assert np.all(data["body_ang_vel_w"][-101:] == 0)
        # Resume has a full three-second stationary interval before the second reach.
        still = np.all(task[1:-101] == task[:-102], axis=(1, 2))
        assert np.convolve(still.astype(int), np.ones(150, dtype=int), mode="valid").max() == 150


def test_actor_obs_uses_task_pelvis_while_critic_uses_teacher(setup, tmp_path):
    from s0_train.engines.partymimic.rotations import mat_to_6d, mm3
    from s0_train.engines.partymimic.sensing import ObsPipeline

    src, load, make = setup
    robot = get_robot("unitree_g1")
    m_base = load()
    pos, rot = m_base.keypoints(torch.arange(8))
    # Rotate ONLY the command pelvis orientation by +15 deg pitch while teacher root stays upright.
    d_pelvis = so3_exp(torch.tensor([0.0, float(np.deg2rad(15.0)), 0.0], dtype=torch.float32))
    rot[:, 0] = rot[:, 0] @ d_pelvis
    task = torch.cat((pos, mat_to_quat(rot)), -1).numpy()
    np.savez(tmp_path / "b.npz", **src, r_task_sparse5=task)

    body = load()
    dual = load(dual_ref=True)
    f = torch.tensor([0, 8])
    S = dual.ref_state(f)
    a = torch.zeros_like(S[4])
    xi_dim = 1 + S[4].shape[-1]
    xi = torch.zeros(2, xi_dim)

    b_mdp = make(body)
    d_mdp = make(dual)
    o_b = b_mdp.obs(S, a, xi, f)
    o_d = d_mdp.obs(S, a, xi, f)
    # Clip 0 has no sidecar -> identical; Clip 1 has rotated command pelvis -> rel 6D matches task_root_R.
    torch.testing.assert_close(o_d[0], o_b[0])
    J = S[4].shape[-1]
    rel_slice = slice(J + J + 3 + 3 + J, J + J + 3 + 3 + J + 6)
    expected_rel = mat_to_6d(mm3(S[1][1].transpose(-1, -2), dual.task_root(f)[1][1]))
    torch.testing.assert_close(o_d[1, rel_slice], expected_rel)
    assert not torch.allclose(o_d[1, rel_slice], o_b[1, rel_slice], atol=1e-3)

    # ObsPipeline.raw_obs must match mdp.obs (both actor paths use task pelvis).
    class _Layout:
        def get(self, x, name):
            assert name == "joint_offset"
            return x[..., 1 : 1 + J]

    op = ObsPipeline(robot, d_mdp, _Layout(), "cpu", 0.005)
    raw_o = op.raw_obs({}, S, a, xi, f)
    torch.testing.assert_close(raw_o, o_d)

    # Critic stays strictly on teacher reference.
    torch.testing.assert_close(b_mdp.critic_features(S, f, torch.zeros(2, 1)), d_mdp.critic_features(S, f, torch.zeros(2, 1)))


def test_dual_ref_gated_and_sparse_storage(setup, tmp_path):
    src, load, make = setup
    # Malformed sidecar must NOT break dual_ref=False loading or allocate sidecar tensors.
    np.savez(tmp_path / "bad.npz", **src, r_task_sparse5=np.zeros((2, 6, 7), dtype="f"))
    body = load(dual_ref=False)
    assert not body.dual_ref
    assert body.has_r_task is body.r_task_pos is body.r_task_quat is None
    assert body._r_task_pos_sparse is None and body._clip_task_offset is None
    (tmp_path / "bad.npz").unlink()

    # Mixed library: 4 plain clips + 1 sidecar clip -> sparse storage allocates ONLY sidecar frames + 1 dummy row.
    m0 = load()
    pos, rot = m0.keypoints(torch.arange(8))
    task = torch.cat((pos, mat_to_quat(rot)), -1).numpy()
    for k in range(3):
        np.savez(tmp_path / f"plain_{k}.npz", **src)
    np.savez(tmp_path / "z_task.npz", **src, r_task_sparse5=task)
    dual = load(dual_ref=True)
    assert dual.num_frames == 5 * 8
    assert dual._r_task_pos_sparse.shape == (8 + 1, 6, 3)
    assert dual._r_task_quat_sparse.shape == (8 + 1, 6, 4)
    assert dual._clip_task_offset.shape == (5,)

    # Reject nonpositive or nonfinite stillness_gate_m unconditionally (even at default w_stillness=0).
    for bad_gate in (0.0, -0.02, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="stillness_gate_m"):
            make(dual, stillness_gate_m=bad_gate)
        with pytest.raises(ValueError, match="stillness_gate_m"):
            make(dual, w_stillness=0.3, stillness_gate_m=bad_gate)

    # Corrupt/delete cached r_task.f32 -> dual_ref=False still reuses healthy teacher cache without rebuild!
    cache_dir = tmp_path / "cache_corrupt_sidecar"
    c_dual = load(dual_ref=True, cache_path=cache_dir)
    gen_dir = c_dual.cache_gen_dir
    assert (gen_dir / "r_task.f32").exists()
    root_mtime_ns = (gen_dir / "root_p.f32").stat().st_mtime_ns
    (gen_dir / "r_task.f32").write_bytes(b"corrupt")
    c_body = load(dual_ref=False, cache_path=cache_dir)
    assert c_body.cache_gen_dir == gen_dir
    assert (gen_dir / "root_p.f32").stat().st_mtime_ns == root_mtime_ns
    assert not c_body.dual_ref and c_body._r_task_pos_sparse is None


def test_append_tail_preserves_ancestry_and_cli_flags(setup, tmp_path):
    import json
    import subprocess
    import sys
    from argparse import Namespace

    from s0_train.engines.partymimic.motion import parse_manifest
    from scripts.build_g1_hold_dataset import build_one

    src, _, _ = setup
    clip = tmp_path / "walk.npz"
    np.savez(clip, **src)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "split": "train",
                "clips": [
                    {
                        "path": str(clip),
                        "subset": "lafan1",
                        "source_motion": "lafan1/walk1_subject1.bvh",
                        "source_capture": "walk1_subject1",
                        "capture_id": "cap_42",
                        "source_group": "grp_a",
                    }
                ],
            }
        )
    )
    entries = parse_manifest(manifest, split="train")
    assert entries[0]["source_motion"] == "lafan1/walk1_subject1.bvh"
    assert entries[0]["source_capture"] == "walk1_subject1"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    args = Namespace(out_dir=out_dir, seed=10000, tail_min_s=3, tail_max_s=3)
    row, _ = build_one((args, 0, entries[0]))
    assert row["source_motion"] == "lafan1/walk1_subject1.bvh"
    assert row["source_capture"] == "walk1_subject1"
    assert row["capture_id"] == "cap_42"
    assert row["source_group"] == "grp_a"
    assert row["tail_source_clip"] == str(clip)

    # Verify --no-pipeline is accepted and --stillness_gate_m 0 is rejected by train.py CLI.
    res_bad = subprocess.run(
        [sys.executable, "-m", "s0_train.engines.partymimic.train", "--no-pipeline", "--stillness_gate_m", "0"],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode != 0
    assert "stillness_gate_m" in res_bad.stderr
    assert "unrecognized arguments: --no-pipeline" not in res_bad.stderr


def test_torso_ori_w_root_pos_and_active_reach_stillness(setup, tmp_path):
    from s0_train.engines.partymimic.motion import CONTROL_DT
    from s0_train.engines.partymimic.rotations import mat_to_quat, so3_exp

    src, load, make = setup
    # Create a standing-base active-arm-reach clip: root stationary, right shoulder moving quickly.
    moving_arm = dict(src)
    q_arm = np.repeat(src["joint_pos"][:1], 8, axis=0)
    robot = get_robot("unitree_g1")
    r_sh = robot.joint_names.index("right_shoulder_pitch_joint")
    q_arm[:, r_sh] = np.linspace(0.0, -0.7, 8, dtype=np.float32)
    moving_arm["joint_pos"] = q_arm
    np.savez(tmp_path / "arm_reach.npz", **moving_arm)

    # Create a dual-ref clip with rotated command torso orientation.
    m0 = load()
    pos, rot = m0.keypoints(torch.arange(8))
    d_torso = so3_exp(torch.tensor([0.0, float(np.deg2rad(20.0)), 0.0], dtype=torch.float32))
    rot[:, 1] = rot[:, 1] @ d_torso
    task = torch.cat((pos, mat_to_quat(rot)), -1).numpy()
    np.savez(tmp_path / "torso_dual.npz", **src, r_task_sparse5=task)

    dual = load(dual_ref=True)
    # Unconditional validation of torso_ori_std and w_root_pos.
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="torso_ori_std"):
            make(dual, torso_ori_std=bad)
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="w_root_pos"):
            make(dual, w_root_pos=bad)

    # w_torso_ori rewards matching task torso orientation on dual-ref clips.
    clip_dual_idx = dual.names.index("torso_dual")
    f_dual = torch.tensor([clip_dual_idx * 8])
    S_dual = dual.ref_state(f_dual)
    a0 = torch.zeros_like(S_dual[4])
    r_no_torso = make(dual, w_torso_ori=0.0).reward(S_dual, f_dual, a0, a0)
    r_with_torso = make(dual, w_torso_ori=1.0, torso_ori_std=0.15).reward(S_dual, f_dual, a0, a0)
    # Teacher torso differs from rotated task torso by 20 deg (~0.349 rad), so exp(-0.349^2 / 0.15^2) << 1.
    delta_t = float((r_with_torso - r_no_torso).item()) / CONTROL_DT
    assert 0.0 < delta_t < 0.02

    # w_root_pos scales root position reward cleanly (default 0.5).
    r_rp05 = make(dual, w_root_pos=0.5).reward(S_dual, f_dual, a0, a0)
    r_rp15 = make(dual, w_root_pos=1.5).reward(S_dual, f_dual, a0, a0)
    assert float((r_rp15 - r_rp05).item()) / CONTROL_DT == pytest.approx(1.0, abs=1e-4)

    # Active standing-base arm reach must NOT be heavily damped as quiet in stillness_mode='v2'.
    clip_reach_idx = dual.names.index("arm_reach")
    f_reach = torch.tensor([clip_reach_idx * 8 + 3])
    S_reach = dual.ref_state(f_reach)
    a_move = torch.full_like(S_reach[4], 0.2)
    r_base = make(dual, w_stillness=0.0).reward(S_reach, f_reach, a_move, a0)
    r_v2 = make(dual, w_stillness=0.5, stillness_mode="v2", stillness_world_w=0.5).reward(
        S_reach, f_reach, a_move, a0
    )
    # Because ref_ee_sq is large during fast arm swing, quiet_ref ~ 0 -> penalty is negligible.
    assert float((r_base - r_v2).item()) / CONTROL_DT < 0.02


def test_max_step_reward_and_w_torso_ori_validation(setup, tmp_path):
    import subprocess
    import sys

    _, load, make = setup
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    q = torch.from_numpy(np.asarray(robot.default_joint_pos_list(), np.float32))
    sparse = load()

    # max_step_reward matches exact zero-error tracking reward for arbitrary w_root_pos and w_torso_ori.
    f0 = torch.tensor([0])
    S0 = sparse.ref_state(f0)
    a0 = torch.zeros_like(S0[4])
    for w_rp in (0.0, 0.5, 0.8, 1.5):
        obj = make(sparse, w_body_scale=0.75, w_root_pos=w_rp, w_torso_ori=1.2)
        expected = (4.0 * 0.75 + w_rp + 0.5 + 1.2) * CONTROL_DT
        assert obj.max_step_reward() == pytest.approx(expected, abs=1e-9)
        actual = float(obj.reward(S0, f0, a0, a0).item())
        assert actual <= obj.max_step_reward() + 1e-6
        assert actual == pytest.approx(obj.max_step_reward(), abs=1e-5)

    # w_torso_ori rejects negative / nonfinite values.
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="w_torso_ori"):
            make(sparse, w_torso_ori=bad)

    # Default joint interface (no keypoint indices) allows w_torso_ori=0 and rejects w_torso_ori > 0.
    joint_m = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu")
    assert joint_m.kp is None
    MDP(kin, joint_m, q, 1, cfg=RewardCfg(w_torso_ori=0.0))
    with pytest.raises(ValueError, match="w_torso_ori"):
        MDP(kin, joint_m, q, 1, cfg=RewardCfg(w_torso_ori=0.5))

    # Joint interface with obs_err='kp' supplies keypoint indices, so w_torso_ori > 0 is accepted.
    joint_m.set_interface("joint", robot.tracked_bodies, obs_err="kp", explicit_sparse5=robot.sparse5_bodies)
    MDP(kin, joint_m, q, 1, cfg=RewardCfg(w_torso_ori=0.5))

    # CLI rejects invalid w_torso_ori and unsupported default joint interface, and accepts obs_err='kp'.
    for cli_args in (
        ["--w_torso_ori", "inf"],
        ["--w_torso_ori", "-0.1"],
        ["--interface", "joint", "--w_torso_ori", "1.0"],
    ):
        res = subprocess.run(
            [sys.executable, "-m", "s0_train.engines.partymimic.train", *cli_args],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0 and "w_torso_ori" in res.stderr, (cli_args, res.stderr)
    res_ok = subprocess.run(
        [sys.executable, "-m", "s0_train.engines.partymimic.train", "--interface", "joint", "--obs_err", "kp", "--w_torso_ori", "1.0", "--w_root_pos", "-1"],
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode != 0 and "w_root_pos" in res_ok.stderr
