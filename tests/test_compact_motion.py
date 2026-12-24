"""Unit tests for lossless pure-fp32 compact MotionLib, ECHO G1 / roto loaders, manifests, cache, and eval_benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest
import torch

from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import MDP, RewardCfg
from s0_train.engines.partymimic.motion import (
    ECHO_G1_ISAACLAB_JOINTS,
    MotionLib,
    load_clip_arrays,
    parse_manifest,
)
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import so3_exp


def _make_smooth_clip(rng: np.random.Generator, T: int, J: int, fps: float = 50.0) -> dict[str, np.ndarray]:
    """Generate a smooth synthetic motion clip with realistic root trajectory & joint waves."""
    t = np.linspace(0.0, (T - 1) / fps, T, dtype=np.float32)
    root_p = np.stack(
        [
            0.4 * np.sin(1.2 * t + rng.uniform(0, 3)),
            0.3 * np.cos(0.9 * t + rng.uniform(0, 3)),
            0.78 + 0.05 * np.sin(2.0 * t),
        ],
        axis=-1,
    ).astype(np.float32)

    # Smooth unit wxyz quaternions via axis-angle integration
    angles = np.stack(
        [
            0.12 * np.sin(1.5 * t),
            0.15 * np.cos(1.1 * t),
            0.6 * np.sin(0.7 * t),
        ],
        axis=-1,
    ).astype(np.float32)
    theta = np.linalg.norm(angles, axis=-1, keepdims=True)
    axis = angles / np.maximum(theta, 1e-8)
    half = 0.5 * theta
    root_quat = np.concatenate([np.cos(half), axis * np.sin(half)], axis=-1).astype(np.float32)

    freqs = rng.uniform(0.5, 2.5, size=(1, J)).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(1, J)).astype(np.float32)
    amps = rng.uniform(0.05, 0.35, size=(1, J)).astype(np.float32)
    joint_pos = (amps * np.sin(freqs * t[:, None] + phases)).astype(np.float32)
    return {
        "fps": np.array([fps], dtype=np.float32),
        "root_pos": root_p,
        "root_quat": root_quat,
        "joint_pos": joint_pos,
    }


def test_compact_motion_numerical_parity_and_footprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = get_robot("unitree_g1")
    device = "cpu"
    kin = Kinematics(robot, device)
    rng = np.random.default_rng(42)

    # Mix of 50 Hz and 30 Hz clips with varying lengths (including short clip)
    clip_specs = [
        ("clip_a.npz", 120, 50.0),
        ("clip_b.npz", 75, 30.0),
        ("clip_c.npz", 18, 50.0),
    ]
    for fname, T, fps in clip_specs:
        payload = _make_smooth_clip(rng, T, robot.num_joints, fps=fps)
        payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
        np.savez_compressed(tmp_path / fname, **payload)

    feet = [robot.tracked_bodies.index(b) for b in (robot.foot_bodies or ())]

    # Eager (PM_COMPACT_MOTION=0, PM_LAZY_FK=0)
    monkeypatch.setenv("PM_COMPACT_MOTION", "0")
    monkeypatch.setenv("PM_LAZY_FK", "0")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    lib_eager = MotionLib.from_dir(str(tmp_path), robot, kin, device)
    lib_eager.set_ref_contact(feet)

    # Compact (PM_COMPACT_MOTION=1)
    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.delenv("PM_LAZY_FK", raising=False)
    lib_compact = MotionLib.from_dir(str(tmp_path), robot, kin, device)
    lib_compact.set_ref_contact(feet)

    assert lib_eager.compact is False
    assert lib_compact.compact is True
    assert lib_compact.lazy_fk is True
    assert lib_compact.num_frames == lib_eager.num_frames

    # Verify compact storage dtypes & pure-float32 primary states + compact footprint
    assert lib_compact.root_p.dtype == torch.float32
    assert lib_compact.root_quat.dtype == torch.float32
    assert lib_compact.q.dtype == torch.float32
    assert lib_compact.clip_id.dtype == torch.int32
    assert lib_compact.frame_bin.dtype == torch.int32
    assert lib_compact._ref_contact_u8 is not None and lib_compact._ref_contact_u8.dtype == torch.uint8
    assert lib_compact._ref_floor_clip is not None
    assert lib_compact._ref_floor_clip.shape == (len(clip_specs), len(feet))
    assert lib_compact._root_R is None and lib_compact._root_v is None and lib_compact._qd is None
    assert lib_compact.memory_bytes() < lib_eager.memory_bytes()

    # Check ALL frames (including every clip start, interior, and clip end!)
    all_f = torch.arange(lib_eager.num_frames, dtype=torch.long)
    for attr in ("root_p", "root_R", "root_v", "root_w", "q", "qd", "root_v_local", "root_w_local", "root_gz", "ref_contact", "ref_floor"):
        v_e = getattr(lib_eager, attr)[all_f]
        v_c = getattr(lib_compact, attr)[all_f]
        err = (v_e - v_c).abs().max().item()
        assert err < 1e-5, f"Parity mismatch on {attr}: max_abs_err={err}"

    # Check slicing, int indexing, and tuple indexing on _CompactView
    assert (lib_eager.root_v[:, :2] - lib_compact.root_v[:, :2]).abs().max().item() < 1e-5
    assert (lib_eager.root_w[0] - lib_compact.root_w[0]).abs().max().item() < 1e-5
    assert (lib_eager.root_R[5:20] - lib_compact.root_R[5:20]).abs().max().item() < 1e-5

    # Check bodies() & body_p/R/v/w views
    b_e = lib_eager.bodies(all_f)
    b_c = lib_compact.bodies(all_f)
    for k, name in enumerate(("body_p", "body_R", "body_v", "body_w")):
        err = (b_e[k] - b_c[k]).abs().max().item()
        assert err < 1e-5, f"Parity mismatch on bodies()[{k}] ({name}): max_abs_err={err}"

    # Check bin_features()
    bf_err = (lib_eager.bin_features() - lib_compact.bin_features()).abs().max().item()
    assert bf_err < 1e-5, f"Parity mismatch on bin_features(): max_abs_err={bf_err}"

    # Check goal() for BOTH "joint" and "sparse5" interfaces (including clip boundary frames & perturbations)
    K = 10
    test_f = torch.tensor(
        [
            0,
            1,
            int(lib_eager.clip_end[0].item()) - 2,
            int(lib_eager.clip_end[0].item()),
            int(lib_eager.clip_start[1].item()),
            int(lib_eager.clip_end[1].item()),
            int(lib_eager.clip_start[2].item()),
            int(lib_eager.clip_end[2].item()),
        ],
        dtype=torch.long,
    )

    for iface in ("joint", "sparse5"):
        lib_eager.set_interface(iface, robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
        lib_compact.set_interface(iface, robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
        g_e = lib_eager.goal(test_f, K)
        g_c = lib_compact.goal(test_f, K)
        err = (g_e - g_c).abs().max().item()
        assert err < 1e-5, f"Parity mismatch on goal(interface={iface}): max_abs_err={err}"

        if iface == "sparse5":
            B = len(test_f)
            kp_dp = torch.randn(B, 4, 3) * 0.02
            kp_dR = so3_exp(torch.randn(B, 5, 3) * 0.05)
            g_ep = lib_eager.goal(test_f, K, kp_dp=kp_dp, kp_dR=kp_dR)
            g_cp = lib_compact.goal(test_f, K, kp_dp=kp_dp, kp_dR=kp_dR)
            assert (g_ep - g_cp).abs().max().item() < 1e-5

    # Check MDP end-to-end parity (obs, reward with contact_floor/stillness/rate_ref/foot, termination, critic_features)
    rcfg = RewardCfg(contact_floor=True, w_stillness=0.5, w_rate_ref=-0.1, w_foot=0.2, w_foot_slip=0.3)
    default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
    xi_dim = 1 + robot.num_joints + 3
    mdp_e = MDP(kin, lib_eager, default_q, xi_dim, robot.sensing, rcfg)
    mdp_c = MDP(kin, lib_compact, default_q, xi_dim, robot.sensing, rcfg)
    for m_obj in (mdp_e, mdp_c):
        m_obj.feet = feet
        m_obj.alpha = torch.tensor(robot.action_scale_list(), device=device)
        m_obj.legs = [j for j, n in enumerate(robot.joint_names) if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))]

    S = lib_eager.ref_state(test_f)
    B = len(test_f)
    a = torch.randn(B, robot.num_joints) * 0.1
    a_prev = torch.randn(B, robot.num_joints) * 0.1
    xi = torch.zeros(B, xi_dim)

    assert (mdp_e.obs(S, a_prev, xi, test_f) - mdp_c.obs(S, a_prev, xi, test_f)).abs().max().item() < 1e-5
    r_e = mdp_e.reward(S, test_f, a, a_prev, w_contact=0.25)
    r_c = mdp_c.reward(S, test_f, a, a_prev, w_contact=0.25)
    assert (r_e - r_c).abs().max().item() < 1e-5
    assert torch.equal(mdp_e.termination(S, test_f), mdp_c.termination(S, test_f))
    assert (mdp_e.soft_termination(S, test_f) - mdp_c.soft_termination(S, test_f)).abs().max().item() < 1e-5
    assert (mdp_e.critic_features(S, test_f, xi) - mdp_c.critic_features(S, test_f, xi)).abs().max().item() < 1e-5


def test_compact_motion_single_frame_clip_edge_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    np.savez_compressed(
        tmp_path / "one_frame.npz",
        fps=np.array([50.0], dtype=np.float32),
        root_pos=np.array([[0.0, 0.0, 0.78]], dtype=np.float32),
        root_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        joint_pos=np.zeros((1, robot.num_joints), dtype=np.float32),
        joint_names=np.asarray(robot.joint_names, dtype=str),
    )
    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    lib = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu")
    f = torch.tensor([0], dtype=torch.long)
    assert torch.allclose(lib.root_v[f], torch.zeros(1, 3))
    assert torch.allclose(lib.root_w[f], torch.zeros(1, 3))
    assert torch.allclose(lib.qd[f], torch.zeros(1, robot.num_joints))


def _g1_fk_body_states(
    robot,
    root_p: np.ndarray,
    root_quat: np.ndarray,
    joint_pos_dfs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact MuJoCo G1 FK ``(body_pos_w, body_quat_w)`` for all 30 bodies in DFS order."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
    data = mujoco.MjData(m)
    adrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in robot.joint_names]
    T = int(root_p.shape[0])
    nb = m.nbody - 1
    bp = np.zeros((T, nb, 3), dtype=np.float32)
    bq = np.zeros((T, nb, 4), dtype=np.float32)
    for t in range(T):
        data.qpos[0:3] = root_p[t]
        data.qpos[3:7] = root_quat[t]
        for ji, adr in enumerate(adrs):
            data.qpos[adr] = float(joint_pos_dfs[t, ji])
        mujoco.mj_kinematics(m, data)
        bp[t] = data.xpos[1:]
        bq[t] = data.xquat[1:]
    return bp, bq


def test_echo_g1_bfs_to_dfs_remapping_and_manifest_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    T = 40

    # Assign each joint in IsaacLab BFS order a distinct non-trivial value (idx + 1) * 0.02 + frame ramp
    bfs_vals = np.zeros((T, 29), dtype=np.float32)
    for bfs_i in range(29):
        bfs_vals[:, bfs_i] = (bfs_i + 1) * 0.02 + np.linspace(0.0, 0.01, T, dtype=np.float32)

    # Expected DFS mapping
    bfs_index = {n: i for i, n in enumerate(ECHO_G1_ISAACLAB_JOINTS)}
    expected_dfs = np.stack([bfs_vals[:, bfs_index[n]] for n in robot.joint_names], axis=-1)

    root_p = np.zeros((T, 3), dtype=np.float32)
    root_p[:, 2] = 0.79
    root_q = np.zeros((T, 4), dtype=np.float32)
    root_q[:, 0] = 1.0
    body_pos_w_bfs, body_quat_w_bfs = _g1_fk_body_states(robot, root_p, root_q, expected_dfs)

    # 1. ECHO G1 clip WITHOUT joint_names (auto-detected via FK verification & explicit format="echo_g1")
    echo_path = tmp_path / "echo_clip.npz"
    np.savez_compressed(
        echo_path,
        fps=np.array([50], dtype=np.int64),
        body_pos_w=body_pos_w_bfs,
        body_quat_w=body_quat_w_bfs,
        joint_pos=bfs_vals,
    )

    # Auto-detect via load_clip_arrays (verified BFS against stored body_pos_w)
    p_a, q_a, j_a, fps_a = load_clip_arrays(str(echo_path), robot_joint_names=robot.joint_names, robot_name=robot.name)
    assert fps_a == 50.0
    assert np.allclose(p_a, body_pos_w_bfs[:, 0], atol=1e-6)
    assert np.allclose(q_a, body_quat_w_bfs[:, 0], atol=1e-6)
    assert np.allclose(j_a, expected_dfs, atol=1e-6)

    # Verify specific known BFS -> DFS slot translations:
    # BFS idx 9 = left_knee_joint -> DFS idx 3; BFS idx 1 = right_hip_pitch_joint -> DFS idx 6
    assert robot.joint_names[3] == "left_knee_joint"
    assert abs(float(j_a[0, 3]) - 10 * 0.02) < 1e-6
    assert robot.joint_names[6] == "right_hip_pitch_joint"
    assert abs(float(j_a[0, 6]) - 2 * 0.02) < 1e-6

    # 1b. Legacy unnamed G1 DFS clip (body_pos_w matches DFS directly): auto-detection MUST NOT permute it!
    legacy_dfs_bp, legacy_dfs_bq = _g1_fk_body_states(robot, root_p, root_q, bfs_vals)
    legacy_dfs_path = tmp_path / "legacy_dfs_clip.npz"
    np.savez_compressed(
        legacy_dfs_path,
        fps=np.array([50], dtype=np.int64),
        body_pos_w=legacy_dfs_bp,
        body_quat_w=legacy_dfs_bq,
        joint_pos=bfs_vals,  # stored in DFS order matching legacy_dfs_bp!
    )
    _, _, j_legacy, _ = load_clip_arrays(str(legacy_dfs_path), robot_joint_names=robot.joint_names, robot_name=robot.name)
    assert np.allclose(j_legacy, bfs_vals, atol=1e-6), "Legacy unnamed DFS clip must NOT be permuted!"

    # 1c. Unverified dummy body_pos_w (all zeros): auto-detection must NOT silently permute, explicit echo_g1 must remap
    dummy_bp = np.zeros_like(body_pos_w_bfs)
    dummy_bp[:, 0, 2] = 0.79
    dummy_path = tmp_path / "dummy_bp.npz"
    np.savez_compressed(
        dummy_path,
        fps=np.array([50], dtype=np.int64),
        body_pos_w=dummy_bp,
        body_quat_w=body_quat_w_bfs,
        joint_pos=bfs_vals,
    )
    _, _, j_dummy_auto, _ = load_clip_arrays(str(dummy_path), robot_joint_names=robot.joint_names, robot_name=robot.name)
    assert np.allclose(j_dummy_auto, bfs_vals, atol=1e-6)
    _, _, j_dummy_exp, _ = load_clip_arrays(
        str(dummy_path), robot_joint_names=robot.joint_names, robot_name=robot.name, fmt="echo_g1"
    )
    assert np.allclose(j_dummy_exp, expected_dfs, atol=1e-6)

    # 2. ECHO G1 clip WITH explicit joint_names in reversed order
    rev_names = list(reversed(robot.joint_names))
    rev_j = expected_dfs[:, ::-1].copy()
    echo_named = tmp_path / "echo_named.npz"
    np.savez_compressed(
        echo_named,
        fps=np.array([50], dtype=np.int64),
        body_pos_w=body_pos_w_bfs,
        body_quat_w=body_quat_w_bfs,
        joint_pos=rev_j,
        joint_names=np.asarray(rev_names, dtype=str),
    )

    # 3. Manifest + atomic fingerprint-addressed binary cache build & reload parity
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path),
                "clips": [
                    {"path": "echo_clip.npz", "format": "echo_g1", "subset": "lafan1", "weight": 1.0},
                    {"path": "echo_named.npz", "format": "echo_g1", "subset": "100style", "weight": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "mcache"
    monkeypatch.setenv("PM_COMPACT_MOTION", "1")

    lib1 = MotionLib.from_manifest(manifest_path, robot, kin, "cpu", cache_path=cache_dir)
    assert lib1.cache_gen_dir is not None
    assert lib1.cache_gen_dir.parent == cache_dir.resolve()
    assert (lib1.cache_gen_dir / "meta.json").exists()
    assert (lib1.cache_gen_dir / "root_p.f32").exists()
    assert lib1.subsets == ["lafan1", "100style"]
    assert lib1.clip_weights is not None
    assert torch.allclose(lib1.q[:T], torch.from_numpy(expected_dfs), atol=1e-6)
    assert torch.allclose(lib1.q[T:], torch.from_numpy(expected_dfs), atol=1e-6)

    # Second load reads directly from the same fingerprint-addressed binary cache subdir
    lib2 = MotionLib.from_manifest(manifest_path, robot, kin, "cpu", cache_path=cache_dir)
    assert lib2.cache_gen_dir == lib1.cache_gen_dir
    assert torch.equal(lib1.root_p, lib2.root_p)
    assert torch.equal(lib1.root_quat, lib2.root_quat)
    assert torch.equal(lib1.q, lib2.q)

    # Optional sanity check on real ECHO sample if present in repo
    sample_lafan = Path(__file__).resolve().parents[1] / ".tmp_echo_samples" / "sample_lafan.npz"
    if sample_lafan.exists():
        _, _, j_real, fps_real = load_clip_arrays(
            str(sample_lafan), robot_joint_names=robot.joint_names, robot_name=robot.name
        )
        assert fps_real == 50.0
        assert j_real.shape[1] == 29
        # DFS index 3 is left_knee_joint, which bends positively in locomotion
        assert float(j_real[:, 3].min()) > 0.0 and float(j_real[:, 3].max()) > 1.0


def test_roto_31_to_29_agibot_a3_loading_and_split_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = get_robot("agibot_a3")
    assert robot.num_joints == 29
    kin = Kinematics(robot, "cpu")
    T = 30

    # Build raw roto 31-hinge clip (29 A3 body joints + 2 neck joints, with free_joint leading in joint_names)
    roto_hinges = list(reversed(robot.joint_names)) + ["head_yaw_joint", "head_pitch_joint"]
    assert len(roto_hinges) == 31
    roto_joint_names = ["floating_base_joint"] + roto_hinges

    qpos = np.zeros((T, 7 + 31), dtype=np.float32)
    qpos[:, 2] = 1.07
    qpos[:, 3] = 1.0  # wxyz identity
    for idx in range(31):
        qpos[:, 7 + idx] = (idx + 1) * 0.005

    roto_dir = tmp_path / "roto_a3"
    roto_dir.mkdir()
    roto_path = roto_dir / "a3_clip.npz"
    np.savez_compressed(
        roto_path,
        fps=np.array([30.0], dtype=np.float32),
        qpos=qpos,
        joint_names=np.asarray(roto_joint_names, dtype=str),
    )

    extra_dir = tmp_path / "agent_synth"
    extra_dir.mkdir()
    np.savez_compressed(
        extra_dir / "synth_hold.npz",
        fps=np.array([50.0], dtype=np.float32),
        root_pos=np.tile(np.array([[0.0, 0.0, 1.07]], dtype=np.float32), (25, 1)),
        root_quat=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (25, 1)),
        joint_pos=np.zeros((25, 29), dtype=np.float32),
        joint_names=np.asarray(robot.joint_names, dtype=str),
    )

    # Split JSON with data_root + extra_dirs
    split_json = tmp_path / "split.json"
    split_json.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path),
                "train": [{"path": "roto_a3/a3_clip.npz", "format": "roto_npz", "subset": "soma"}],
                "eval": [{"path": "roto_a3/a3_clip.npz", "format": "roto_npz", "subset": "soma"}],
                "extra_dirs": ["agent_synth"],
            }
        ),
        encoding="utf-8",
    )

    parsed_train = parse_manifest(split_json, split="train")
    assert len(parsed_train) == 2
    assert parsed_train[0]["subset"] == "soma"
    assert parsed_train[1]["subset"] == "agent_synth"

    # Also verify splits.py-style train.json/heldout.json schema (clip key = "motion" + external data_root)
    splits_style = tmp_path / "heldout.json"
    splits_style.write_text(
        json.dumps(
            {
                "version": 1,
                "seed": 42,
                "split": "heldout",
                "clips": [
                    {"motion": "roto_a3/a3_clip.npz", "subset": "soma", "source_group": "a3_clip", "fps": 30.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    parsed_splits = parse_manifest(splits_style, split="eval", data_root=tmp_path)
    assert len(parsed_splits) == 1
    assert parsed_splits[0]["path"] == str(roto_path.resolve())
    assert parsed_splits[0]["subset"] == "soma"

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    lib = MotionLib.from_manifest(split_json, robot, kin, "cpu", split="train")
    assert lib.q.shape[1] == 29

    # Verify every A3 joint got the exact value from its reversed slot in roto_hinges (excluding neck joints)
    roto_idx = {n: i for i, n in enumerate(roto_hinges)}
    expected_q0 = np.array([(roto_idx[n] + 1) * 0.005 for n in robot.joint_names], dtype=np.float32)
    assert np.allclose(lib.q[0].numpy(), expected_q0, atol=1e-6)


def test_eval_benchmark_table_and_png_generation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    from scripts.eval_benchmark import resolve_wall_clock_min, write_benchmark_outputs

    # Verify wall-clock parsing from metrics.jsonl
    run_dir = tmp_path / "run_g1"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"iter": 1000, "wall_clock_s": 900.0}),
                json.dumps({"iter": 2000, "wall_clock_s": 1800.0}),
                json.dumps({"iter": 4000, "wall_clock_s": 3600.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert resolve_wall_clock_min(run_dir / "ckpt_002000.pt") == 30.0
    assert resolve_wall_clock_min(run_dir / "last.pt") == 60.0

    # Synthetic multi-checkpoint, multi-subset benchmark report
    synthetic_report = {
        "robot": "unitree_g1",
        "manifest": str(tmp_path / "held_out.json"),
        "closed_chain": False,
        "subsets": ["lafan1", "100style", "qingtong"],
        "checkpoints": [
            {
                "label": "ckpt_002000",
                "checkpoint": str(run_dir / "ckpt_002000.pt"),
                "backend": "partymimic_gpu",
                "iter": 2000,
                "wall_clock_min": 30.0,
                "mean_body_pos_err_mm": 54.2,
                "mean_completion_pct": 88.5,
                "kp_pos_err_mm": 45.1,
                "kp_ori_err_deg": 9.4,
                "tier1_stillness_slip_mm_s": 6.2,
                "per_subset": {
                    "lafan1": {"num_clips": 20, "body_pos_err_mm": 48.0, "completion_pct": 92.0, "kp_pos_err_mm": 40.0, "kp_ori_err_deg": 8.1},
                    "100style": {"num_clips": 20, "body_pos_err_mm": 52.6, "completion_pct": 90.0, "kp_pos_err_mm": 44.3, "kp_ori_err_deg": 9.0},
                    "qingtong": {"num_clips": 20, "body_pos_err_mm": 62.0, "completion_pct": 83.5, "kp_pos_err_mm": 51.0, "kp_ori_err_deg": 11.1},
                },
            },
            {
                "label": "ckpt_008000",
                "checkpoint": str(run_dir / "ckpt_008000.pt"),
                "backend": "partymimic_gpu",
                "iter": 8000,
                "wall_clock_min": 120.0,
                "mean_body_pos_err_mm": 31.4,
                "mean_completion_pct": 97.3,
                "kp_pos_err_mm": 25.8,
                "kp_ori_err_deg": 5.2,
                "tier1_stillness_slip_mm_s": 2.4,
                "per_subset": {
                    "lafan1": {"num_clips": 20, "body_pos_err_mm": 27.5, "completion_pct": 100.0, "kp_pos_err_mm": 22.1, "kp_ori_err_deg": 4.5},
                    "100style": {"num_clips": 20, "body_pos_err_mm": 30.2, "completion_pct": 98.0, "kp_pos_err_mm": 24.9, "kp_ori_err_deg": 5.0},
                    "qingtong": {"num_clips": 20, "body_pos_err_mm": 36.5, "completion_pct": 94.0, "kp_pos_err_mm": 30.4, "kp_ori_err_deg": 6.1},
                },
            },
        ],
    }

    in_json = tmp_path / "synthetic_input.json"
    in_json.write_text(json.dumps(synthetic_report, indent=2), encoding="utf-8")

    # Test both Python API and CLI --from-json
    out_dir = tmp_path / "bench_out"
    paths = write_benchmark_outputs(synthetic_report, out_dir)
    assert paths["json"].exists()
    assert paths["markdown"].exists()
    assert paths["plot"].exists()

    md_text = paths["markdown"].read_text(encoding="utf-8")
    assert "ckpt_002000" in md_text and "ckpt_008000" in md_text
    assert "lafan1 (mm / %)" in md_text and "100style (mm / %)" in md_text and "qingtong (mm / %)" in md_text
    assert "Still Slip (mm/s)" in md_text
    assert "31.4" in md_text

    png_bytes = paths["plot"].read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 5000

    # Also exercise CLI --from-json end-to-end
    cli_out = tmp_path / "cli_out"
    subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "eval_benchmark.py"), "--from-json", str(in_json), "--out-dir", str(cli_out)],
        check=True,
    )
    assert (cli_out / "benchmark.json").exists()
    assert (cli_out / "benchmark_table.md").exists()
    assert (cli_out / "wall_clock_vs_error.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def test_p1_1_spot_clip_features_compact_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """[P1 #1] Chunked clip_features() under PM_COMPACT_MOTION=1 matches PM_COMPACT_MOTION=0 (< 1e-5)."""
    from s0_train.engines.partymimic.spot import clip_features

    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, device)
    rng = np.random.default_rng(123)
    for fname, T, fps in (("c0.npz", 95, 50.0), ("c1.npz", 60, 30.0), ("c2.npz", 12, 50.0)):
        payload = _make_smooth_clip(rng, T, robot.num_joints, fps=fps)
        payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
        np.savez_compressed(tmp_path / fname, **payload)

    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    monkeypatch.setenv("PM_COMPACT_MOTION", "0")
    monkeypatch.setenv("PM_LAZY_FK", "1")
    lib_eager = MotionLib.from_dir(str(tmp_path), robot, kin, device)

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.delenv("PM_LAZY_FK", raising=False)
    lib_compact = MotionLib.from_dir(str(tmp_path), robot, kin, device)

    f_eager = clip_features(lib_eager, chunk_frames=37)
    f_compact = clip_features(lib_compact, chunk_frames=37)
    assert f_compact.shape == (3, 9)
    assert torch.isfinite(f_compact).all()
    max_err = (f_eager - f_compact).abs().max().item()
    assert max_err < 1e-5, f"clip_features parity mismatch on {device}: max_abs_err={max_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TrackingSim requires CUDA")
def test_p1_2_and_3_tracking_sim_explicit_reset_and_singleton_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1 #2 & #3] Explicit-frame reset dtype cast & singleton (1-frame) clip safety under PM_COMPACT_MOTION=1."""
    from s0_train.engines.partymimic.dr import XiLayout
    from s0_train.engines.partymimic.env import TrackingSim, make_sim

    device = "cuda:0"
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, device)
    rng = np.random.default_rng(7)

    # Mix: clip 0 = 1-frame singleton, clip 1 = 40 frames, clip 2 = 1-frame singleton
    p_single = np.array([[0.0, 0.0, 0.78]], dtype=np.float32)
    q_single = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    j_single = np.asarray(robot.default_joint_pos_list(), dtype=np.float32)[None, :]
    np.savez_compressed(
        tmp_path / "00_single.npz",
        fps=np.array([50.0], dtype=np.float32),
        root_pos=p_single,
        root_quat=q_single,
        joint_pos=j_single,
        joint_names=np.asarray(robot.joint_names, dtype=str),
    )
    multi = _make_smooth_clip(rng, 40, robot.num_joints, fps=50.0)
    multi["joint_names"] = np.asarray(robot.joint_names, dtype=str)
    np.savez_compressed(tmp_path / "01_multi.npz", **multi)
    np.savez_compressed(
        tmp_path / "02_single.npz",
        fps=np.array([50.0], dtype=np.float32),
        root_pos=p_single,
        root_quat=q_single,
        joint_pos=j_single,
        joint_names=np.asarray(robot.joint_names, dtype=str),
    )

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    motion = MotionLib.from_dir(str(tmp_path), robot, kin, device)
    assert motion.compact is True
    assert motion.frame_bin.dtype == torch.int32
    assert motion.clip_id.dtype == torch.int32
    assert motion.clip_len.tolist() == [1, 40, 1]

    default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
    mdp = MDP(kin, motion, default_q, XiLayout(robot, device).dim, robot.sensing)
    sim_cfg = make_sim(robot)
    env = TrackingSim(sim_cfg, 4, robot, motion, mdp, device, eval_mode=False, fail_reset=0.3, div_k=2)

    # 1. sample_frames must exclude 1-frame clips and stay within clip 1 [1, 39]
    sf, sb = env.sample_frames(256)
    assert int(sf.min().item()) >= int(motion.clip_start[1].item())
    assert int(sf.max().item()) <= int(motion.clip_end[1].item()) - 1
    assert torch.all(motion.clip_id[sf].long() == 1)

    # 2. Explicit-frame reset onto singleton clips (frame 0 and last frame 41) + interior frame without dtype error
    ids = torch.arange(4, device=device, dtype=torch.long)
    explicit_f = torch.tensor([0, 1, 20, 41], device=device, dtype=torch.long)
    env.reset(ids, frames=explicit_f)
    assert torch.equal(env.f, explicit_f)
    assert env.start_bin.dtype == torch.long
    assert torch.equal(env.start_bin, motion.frame_bin[explicit_f].long())

    # 3. Stepping on singleton clips must NEVER cross clip boundary or go OOB, and must mark done=True
    a = torch.zeros(4, robot.num_joints, device=device)
    out = env.step_core(a)
    assert bool(out["done"][0].item()) is True
    assert bool(out["done"][3].item()) is True
    assert int(env.f[0].item()) == 0  # clamped to clip 0 end (never crosses into clip 1!)
    assert int(env.f[3].item()) == 41  # clamped to clip 2 end (never OOB 42!)
    env.step_tail(out)  # exercises fail_reset frame_bin.long() index_add_

    # 4. Explicit-frame reset_masked under compact mode
    mask = torch.tensor([True, False, True, False], device=device)
    env.reset_masked(mask, frames=explicit_f)
    assert env.start_bin.dtype == torch.long

    # Command-relative resets must use the same XY in eager and graph collection.
    # Use a nonzero task offset to distinguish the commanded from the teacher root.
    env.align_reset_xy = True
    teacher = motion.root_p[explicit_f].clone()
    commands = motion.root_p + torch.tensor([.047, -.032, 0.], device=device)
    monkeypatch.setattr(motion, "task_root", lambda f: (commands[f], motion.root_R[f]))
    before = env.state()[0].clone()
    env.reset_masked(mask, frames=explicit_f)
    after = env.state()[0]
    torch.testing.assert_close(after[~mask], before[~mask], atol=0, rtol=0)
    torch.testing.assert_close(after[mask, :2], commands[explicit_f[mask], :2], atol=1e-5, rtol=0)
    env.reset(ids, frames=explicit_f)
    torch.testing.assert_close(env.state()[0][:, :2], commands[explicit_f, :2], atol=1e-5, rtol=0)
    torch.testing.assert_close(motion.root_p[explicit_f], teacher, atol=0, rtol=0)


def test_p1_4_atomic_cache_invalidates_on_middle_clip_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[P1 #4] Modifying the middle clip of a 3-clip library invalidates the atomic cache and loads new values."""
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    rng = np.random.default_rng(99)

    paths = []
    for idx in range(3):
        p = tmp_path / f"clip_{idx}.npz"
        payload = _make_smooth_clip(rng, 25, robot.num_joints, fps=50.0)
        payload["root_pos"][:, 2] = 0.70 + 0.05 * idx
        payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
        np.savez_compressed(p, **payload)
        paths.append(p)

    manifest = tmp_path / "three_clips.json"
    manifest.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path),
                "clips": [{"path": f"clip_{i}.npz", "subset": "s"} for i in range(3)],
            }
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PM_COMPACT_MOTION", "1")

    lib1 = MotionLib.from_manifest(manifest, robot, kin, "cpu", cache_path=cache_dir)
    gen1 = lib1.cache_gen_dir
    assert gen1 is not None and (gen1 / "meta.json").exists()
    assert abs(float(lib1.root_p[25, 2].item()) - 0.75) < 1e-5

    # Modify ONLY the middle clip (clip_1.npz) with new height 1.23 m and ensure distinct mtime_ns
    mid_payload = _make_smooth_clip(rng, 25, robot.num_joints, fps=50.0)
    mid_payload["root_pos"][:, 2] = 1.23
    mid_payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
    st_before = os.stat(paths[1])
    np.savez_compressed(paths[1], **mid_payload)
    os.utime(paths[1], ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 1_000_000))

    lib2 = MotionLib.from_manifest(manifest, robot, kin, "cpu", cache_path=cache_dir)
    gen2 = lib2.cache_gen_dir
    assert gen2 is not None and gen2 != gen1, "Cache must publish a new fingerprint generation directory"
    assert (gen1 / "meta.json").exists() and (gen2 / "meta.json").exists()
    assert abs(float(lib2.root_p[25, 2].item()) - 1.23) < 1e-5, "Middle clip update must be loaded!"


def test_p1_7_parse_manifest_strict_split_and_extra_dirs_scoping(tmp_path: Path) -> None:
    """[P1 #7] Manifest split mismatch raises ValueError; train extra_dirs never leak into eval/heldout."""
    clip_a = tmp_path / "a.npz"
    clip_a.write_bytes(b"")
    synth_dir = tmp_path / "synth_train"
    synth_dir.mkdir()
    (synth_dir / "s1.npz").write_bytes(b"")
    eval_extra = tmp_path / "eval_bonus"
    eval_extra.mkdir()
    (eval_extra / "e1.npz").write_bytes(b"")

    # 1. Explicit split="train" manifest MUST raise ValueError when asked for eval / heldout
    train_only = tmp_path / "train.json"
    train_only.write_text(
        json.dumps({"split": "train", "data_root": str(tmp_path), "clips": [{"motion": "a.npz", "subset": "soma"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        parse_manifest(train_only, split="eval")
    with pytest.raises(ValueError, match="split"):
        parse_manifest(train_only, split="heldout")
    assert len(parse_manifest(train_only, split="train")) == 1

    # 2. Multi-split manifest: top-level extra_dirs applies ONLY to train, NEVER leaks into eval
    multi = tmp_path / "splits.json"
    multi.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path),
                "train": [{"path": "a.npz", "subset": "soma"}],
                "eval": [{"path": "a.npz", "subset": "soma"}],
                "extra_dirs": ["synth_train"],
            }
        ),
        encoding="utf-8",
    )
    tr_entries = parse_manifest(multi, split="train")
    ev_entries = parse_manifest(multi, split="eval")
    assert {e["subset"] for e in tr_entries} == {"soma", "synth_train"}
    assert {e["subset"] for e in ev_entries} == {"soma"}

    # 3. Explicit eval_extra_dirs is honored for eval without leaking train extra_dirs
    multi2 = tmp_path / "splits2.json"
    multi2.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path),
                "train": [{"path": "a.npz", "subset": "soma"}],
                "eval": [{"path": "a.npz", "subset": "soma"}],
                "extra_dirs": ["synth_train"],
                "eval_extra_dirs": ["eval_bonus"],
            }
        ),
        encoding="utf-8",
    )
    assert {e["subset"] for e in parse_manifest(multi2, split="eval")} == {"soma", "eval_bonus"}
    assert {e["subset"] for e in parse_manifest(multi2, split="train")} == {"soma", "synth_train"}


def test_p2_compact_enforces_lazy_fk_and_chunked_bin_clusters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[P2] compact=True enforces lazy_fk=True (even if PM_LAZY_FK=0) and chunked bin_clusters matches unchunked."""
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    rng = np.random.default_rng(11)
    for idx in range(4):
        payload = _make_smooth_clip(rng, 120, robot.num_joints, fps=50.0)
        payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
        np.savez_compressed(tmp_path / f"c{idx}.npz", **payload)

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_LAZY_FK", "0")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    with pytest.warns(RuntimeWarning, match="lazy_fk=True"):
        lib = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu")
    assert lib.compact is True
    assert lib.lazy_fk is True

    lab_chunked = lib.bin_clusters(k=4, iters=20, seed=0, chunk_bins=3)
    lab_full = lib.bin_clusters(k=4, iters=20, seed=0, chunk_bins=10000)
    assert torch.equal(lab_chunked, lab_full)


def test_p1_5_and_6_eval_benchmark_protocol_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[P1 #5 & #6] Exact ONNX binding, orientation zero-floor, wall-clock precedence/omission, backend column."""
    import scripts.eval_benchmark as eb
    from s0_assets.registry import get_robot_spec
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig
    from s0_train.engines.partymimic.rotations import axis_angle_to_mat

    # 1. Exact orientation angle formula: 0.0 deg at identity (no 0.082 deg floor) & GPU/NumPy parity
    eye = torch.eye(3).unsqueeze(0)
    assert float(eb._rot_angle_deg_torch(eye, eye).item()) == 0.0
    assert eb._rot_angle_deg_np(np.eye(3), np.eye(3)) == 0.0

    for deg in (0.01, 0.5, 15.0, 90.0, 179.5):
        axis = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        ang = torch.tensor([deg * np.pi / 180.0], dtype=torch.float32)
        R = axis_angle_to_mat(axis, ang)
        t_deg = float(eb._rot_angle_deg_torch(eye, R).item())
        n_deg = eb._rot_angle_deg_np(np.eye(3), R[0].numpy().astype(np.float64))
        assert abs(t_deg - deg) < 1e-2 and abs(n_deg - deg) < 1e-4 and abs(t_deg - n_deg) < 1e-2

    # 2. Wall-clock resolution prefers embedded ckpt_wall_s over metrics.jsonl
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(json.dumps({"iter": 1000, "wall_clock_s": 9999.0}) + "\n", encoding="utf-8")
    assert eb.resolve_wall_clock_min(run_dir / "ckpt_001000.pt", iteration=1000, ckpt_wall_s=600.0) == 10.0
    assert eb.resolve_wall_clock_min(run_dir / "ckpt_001000.pt", iteration=1000, ckpt_wall_s=None) == round(9999.0 / 60.0, 3)

    # 3. Markdown displays per-row Backend (GPU-Warp, MuJoCo-Open, MuJoCo-Closed) and plot omits unknown wall_clock_min
    report = {
        "robot": "agibot_a3",
        "manifest": str(tmp_path / "eval.json"),
        "closed_chain": True,
        "subsets": ["soma"],
        "checkpoints": [
            {
                "label": "pt_ckpt",
                "robot": "agibot_a3",
                "backend": "partymimic_gpu",
                "wall_clock_min": 45.0,
                "mean_body_pos_err_mm": 35.0,
                "mean_completion_pct": 95.0,
                "kp_pos_err_mm": 30.0,
                "kp_ori_err_deg": 4.0,
                "per_subset": {"soma": {"body_pos_err_mm": 35.0, "completion_pct": 95.0}},
            },
            {
                "label": "onnx_closed",
                "robot": "agibot_a3",
                "backend": "mujoco_sim2sim_closed_chain",
                "wall_clock_min": None,
                "mean_body_pos_err_mm": 38.0,
                "mean_completion_pct": 92.0,
                "kp_pos_err_mm": 32.0,
                "kp_ori_err_deg": 4.5,
                "per_subset": {"soma": {"body_pos_err_mm": 38.0, "completion_pct": 92.0}},
            },
        ],
    }
    md = eb.format_benchmark_markdown(report)
    assert "GPU-Warp" in md and "MuJoCo-Closed" in md
    assert "Main-Loop Wall (min)" in md
    assert "Physics: MuJoCo Closed-Chain" not in md

    # Verify plotting omits the None-time checkpoint instead of plotting index=1.0 as minutes
    import matplotlib.axes

    plotted_xs: list[list[float]] = []
    orig_plot = matplotlib.axes.Axes.plot

    def _spy_plot(self, *args, **kwargs):
        if len(args) >= 2:
            plotted_xs.append(list(args[0]))
        return orig_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", _spy_plot)
    eb.plot_wall_clock_vs_error(report, tmp_path / "plot.png")
    assert all(xs == [45.0] for xs in plotted_xs), f"Unknown-time checkpoint leaked into time plot: {plotted_xs}"

    # 4. Exact ONNX binding: two .onnx files beside one policy.yaml load their own distinct model_path
    import yaml

    spec_g1 = get_robot_spec("unitree_g1")
    pol_dir = tmp_path / "deploy"
    pol_dir.mkdir()
    onnx_a = pol_dir / "model_a.onnx"
    onnx_b = pol_dir / "model_b.onnx"
    onnx_a.write_bytes(b"a")
    onnx_b.write_bytes(b"b")
    pol_yaml = pol_dir / "policy.yaml"
    pol_yaml.write_text(
        yaml.safe_dump(
            {
                "robot": spec_g1.name,
                "interface": "sparse5",
                "model_path": "model_a.onnx",
                "control_freq_hz": 50.0,
                "history_steps": 2,
                "future_steps": 2,
                "joint_names": list(spec_g1.joint_names),
                "sparse5_bodies": list(spec_g1.sparse5_bodies),
                "default_joint_pos": spec_g1.default_joint_pos_list(),
                "action_scale": spec_g1.action_scale_list(),
                "joint_kp": spec_g1.kp_list(),
                "joint_kd": spec_g1.kd_list(),
                "effort_limit": spec_g1.effort_limit_list(),
            }
        ),
        encoding="utf-8",
    )
    # Create a 1-frame clip to also verify MuJoCo 1-frame clip safety & velocity init
    one_clip = tmp_path / "one.npz"
    np.savez_compressed(
        one_clip,
        fps=np.array([50.0], dtype=np.float32),
        root_pos=np.array([spec_g1.init_pos], dtype=np.float32),
        root_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        joint_pos=np.array([spec_g1.default_joint_pos_list()], dtype=np.float32),
        joint_names=np.asarray(spec_g1.joint_names, dtype=str),
    )

    loaded_model_paths: list[Path] = []

    class _FakeONNXModule:
        def __init__(self, model_path, **_kw):
            loaded_model_paths.append(Path(model_path).resolve())
            self.input_names = ["proprio", "root_quat_hist", "ref_kp"]
            self.output_names = ["action"]
            self.input_shapes = {"proprio": [2 * (3 * 29 + 6)], "root_quat_hist": [2 * 8], "ref_kp": [3 * 42]}
            self.output_shapes = {"action": [29]}

        def __call__(self, _feed):
            return {"action": np.zeros(29, dtype=np.float32)}

    import s0_bridge.runtime.sparse5_policy as sp_mod

    monkeypatch.setattr(sp_mod, "ONNXModule", _FakeONNXModule)
    entries = [{"path": str(one_clip), "format": "s0_npz", "subset": "s", "name": "one"}]
    res_a = eb.evaluate_sim2sim_checkpoint(onnx_a, entries)
    res_b = eb.evaluate_sim2sim_checkpoint(onnx_b, entries)
    assert loaded_model_paths == [onnx_a.resolve(), onnx_b.resolve()]
    assert res_a["robot"] == "unitree_g1" and res_b["robot"] == "unitree_g1"
    assert res_a["mean_completion_pct"] == 100.0
    assert res_a["per_clip"][0]["progress"] == 1.0

    # Verify _init_ref_velocities_np returns exact zero for 1-frame clip and non-zero for 2-frame clip
    v0, w0, qd0 = eb._init_ref_velocities_np(
        np.array([[0.0, 0.0, 0.78]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.zeros((1, 29), dtype=np.float32),
    )
    assert np.allclose(v0, 0.0) and np.allclose(w0, 0.0) and np.allclose(qd0, 0.0)
    v1, _, qd1 = eb._init_ref_velocities_np(
        np.array([[0.0, 0.0, 0.78], [0.02, 0.0, 0.78]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.vstack([np.zeros((1, 29), dtype=np.float32), np.full((1, 29), 0.04, dtype=np.float32)]),
    )
    assert np.allclose(v1, [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(qd1, 2.0, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def test_cluster_sgs_frontier_weighting_and_state_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Cluster-SGS Beta-frontier weighting, unseen non-starvation, capping, CUDA safety, and state_dict round-trip."""
    from s0_train.engines.partymimic.mdp import MAX_STEP_REWARD
    from s0_train.engines.partymimic.spot import ClusterSGS

    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, device)
    rng = np.random.default_rng(2026)

    # Four motion clips with strongly separated heights & velocities so k-means forms 4 distinct clusters
    specs = [
        ("clip_frontier.npz", 100, 0.45, 0.2),
        ("clip_mastered.npz", 100, 0.78, 1.0),
        ("clip_unlearnable.npz", 100, 1.15, 2.5),
        ("clip_unseen.npz", 100, 1.55, 0.05),
    ]
    for fname, T, height, speed in specs:
        payload = _make_smooth_clip(rng, T, robot.num_joints, fps=50.0)
        t = np.linspace(0.0, (T - 1) / 50.0, T, dtype=np.float32)
        payload["root_pos"][:, 0] = speed * t
        payload["root_pos"][:, 1] = 0.0
        payload["root_pos"][:, 2] = height
        payload["joint_pos"] *= speed
        payload["joint_names"] = np.asarray(robot.joint_names, dtype=str)
        np.savez_compressed(tmp_path / fname, **payload)

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    lib = MotionLib.from_dir(str(tmp_path), robot, kin, device)
    assert lib.compact is True

    # Test with tiny U where cap * U < 1.0 (default cap=0.15, U=4 -> 0.6 < 1.0: skips cap, normalizes cleanly)
    sgs = ClusterSGS(
        lib,
        device,
        lib.names,
        target=0.66,
        kappa=2.0,
        temp=1.0,
        eps=0.05,
        cap=0.15,
        period=100,
        start=0,
        alpha_ep=0.05,
        min_ep=4.0,
        n_clusters=4,
        seed=0,
        r_max=MAX_STEP_REWARD,
    )
    assert sgs.U == 4
    clip_to_u = {name: int(sgs.clip_unit[i].item()) for i, name in enumerate(lib.names)}
    assert len(set(clip_to_u.values())) == 4
    u_frontier = clip_to_u["clip_frontier"]
    u_mastered = clip_to_u["clip_mastered"]
    u_unlearn = clip_to_u["clip_unlearnable"]
    u_unseen = clip_to_u["clip_unseen"]

    def _clip_frames(clip_name: str, count: int) -> torch.Tensor:
        ci = lib.names.index(clip_name)
        s0 = int(lib.clip_start[ci].item())
        s1 = int(lib.clip_end[ci].item())
        return torch.linspace(s0, s1, count, device=device).long()

    # Feed observations with done/term signals (zero host sync path)
    # 1. Frontier: step_q=0.80, ep_surv=0.80 (8/10 survived) -> p_u = 0.64 (~ target 0.66)
    f_fr = _clip_frames("clip_frontier", 10)
    r_fr = torch.full((10,), 0.80 * MAX_STEP_REWARD, device=device)
    done_fr = torch.ones(10, dtype=torch.bool, device=device)
    term_fr = torch.tensor([False] * 8 + [True] * 2, dtype=torch.bool, device=device)
    sgs.observe(f_fr, r_fr, term_fr, done=done_fr)

    # 2. Mastered: step_q=0.98, ep_surv=1.0 (10/10 survived) -> p_u = 0.98
    f_ma = _clip_frames("clip_mastered", 10)
    r_ma = torch.full((10,), 0.98 * MAX_STEP_REWARD, device=device)
    done_ma = torch.ones(10, dtype=torch.bool, device=device)
    term_ma = torch.zeros(10, dtype=torch.bool, device=device)
    sgs.observe(f_ma, r_ma, term_ma, done=done_ma)

    # 3. Unlearnable: step_q=0.10, ep_surv=0.20 (2/10 survived) -> p_u = 0.02
    f_un = _clip_frames("clip_unlearnable", 10)
    r_un = torch.full((10,), 0.10 * MAX_STEP_REWARD, device=device)
    done_un = torch.ones(10, dtype=torch.bool, device=device)
    term_un = torch.tensor([False] * 2 + [True] * 8, dtype=torch.bool, device=device)
    sgs.observe(f_un, r_un, term_un, done=done_un)

    # 4. Unseen: intentionally zero calls to observe()

    # Non-period tick must be a no-op for SGS share update
    sgs.tick(50)
    assert float(sgs.share.sum().item()) == 0.0

    # Period tick updates competence, share, and group target
    sgs.tick(100)
    assert torch.isfinite(sgs.unit_comp).all()
    assert abs(float(sgs.unit_comp[u_frontier].item()) - 0.64) < 1e-3
    assert abs(float(sgs.unit_comp[u_mastered].item()) - 0.98) < 1e-3
    assert abs(float(sgs.unit_comp[u_unlearn].item()) - 0.02) < 1e-3
    assert abs(float(sgs.unit_comp[u_unseen].item()) - 0.66) < 1e-5

    assert torch.isfinite(sgs.share).all()
    assert abs(float(sgs.share.sum().item()) - 1.0) < 1e-5
    sh_fr = float(sgs.share[u_frontier].item())
    sh_ma = float(sgs.share[u_mastered].item())
    sh_un = float(sgs.share[u_unlearn].item())
    sh_us = float(sgs.share[u_unseen].item())
    assert sh_fr > sh_ma and sh_fr > sh_un, f"Frontier share {sh_fr} must exceed mastered {sh_ma} and unlearnable {sh_un}"
    assert sh_us > 0.0 and sh_us > sh_ma and sh_us > sh_un, "Unseen cluster must start at frontier (no starvation)"

    # bin_probs(), record_mixed(), start_weight(), and diag()
    bp = sgs.bin_probs()
    assert bp.device == torch.device(device)
    assert torch.isfinite(bp).all() and (bp >= 0.0).all()
    assert abs(float(bp.sum().item()) - 1.0) < 1e-5
    sgs.record_mixed(bp)
    sample_f = torch.cat([f_fr[:2], f_ma[:2], f_un[:2]])
    sw = sgs.start_weight(sample_f)
    assert sw.shape == sample_f.shape and sw.device == torch.device(device)
    assert torch.isfinite(sw).all() and (sw > 0.0).all()

    diag = sgs.diag()
    for key in ("ent", "top1", "n_learn", "n_stuck", "noise", "comp_mean", "comp_min", "comp_max"):
        assert key in diag and np.isfinite(float(diag[key])), f"Bad diag[{key}]={diag.get(key)}"
    assert diag["comp_min"] < diag["comp_mean"] < diag["comp_max"]
    assert diag["n_stuck"] == 1
    assert diag["n_mastered"] == 1

    # state_dict() / load_state_dict() round-trip & dump()
    sd = sgs.state_dict()
    sgs2 = ClusterSGS(
        lib,
        device,
        lib.names,
        target=0.66,
        kappa=2.0,
        temp=1.0,
        eps=0.05,
        cap=0.15,
        period=100,
        start=0,
        alpha_ep=0.05,
        min_ep=4.0,
        n_clusters=4,
        seed=0,
        r_max=MAX_STEP_REWARD,
    )
    sgs2.load_state_dict(sd)
    for attr in ("ep_n", "ep_surv", "step_q", "unit_comp", "share", "target", "mixed"):
        assert torch.allclose(getattr(sgs, attr), getattr(sgs2, attr), atol=1e-6), f"state_dict mismatch on {attr}"
    assert torch.allclose(sgs.bin_probs(), sgs2.bin_probs(), atol=1e-6)

    dump_path = tmp_path / "sgs_dump.pt"
    sgs.dump(str(dump_path), lib.names)
    dumped = torch.load(dump_path, weights_only=False)
    for k in ("ep_n", "ep_surv", "step_q", "unit_comp", "share"):
        assert k in dumped

    # Cap redistribution when cap * U >= 1.0 (cap=0.30, U=4 -> cap*U = 1.20 >= 1.0)
    sgs_cap = ClusterSGS(
        lib,
        device,
        lib.names,
        target=0.66,
        kappa=2.0,
        temp=1.0,
        eps=0.05,
        cap=0.30,
        period=100,
        start=0,
        alpha_ep=0.05,
        min_ep=4.0,
        n_clusters=4,
        seed=0,
        r_max=MAX_STEP_REWARD,
    )
    sgs_cap.load_state_dict(sd)
    sgs_cap.tick(200)
    assert torch.isfinite(sgs_cap.share).all()
    assert abs(float(sgs_cap.share.sum().item()) - 1.0) < 1e-5
    assert float(sgs_cap.share.max().item()) <= 0.30 + 1e-5
    bp_cap = sgs_cap.bin_probs()
    assert torch.isfinite(bp_cap).all() and abs(float(bp_cap.sum().item()) - 1.0) < 1e-5

    # Verify train.py CLI rejects conflicting --reset_alloc lp --start_alloc sgs immediately with ValueError
    if device == "cpu":
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "s0_train.engines.partymimic.train",
                "--reset_alloc",
                "lp",
                "--start_alloc",
                "sgs",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "ValueError" in proc.stderr and "Conflicting allocators" in proc.stderr


def test_roto_31_to_29_unitree_h2_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unitree H2 (29-DoF locked-neck) loads a 31-DoF roto .npz (with head_pitch/head_yaw) cleanly into 29 joints."""
    robot = get_robot("unitree_h2")
    assert robot.num_joints == 29
    kin = Kinematics(robot, "cpu")
    T = 30

    roto_hinges = list(reversed(robot.joint_names)) + ["head_pitch_joint", "head_yaw_joint"]
    assert len(roto_hinges) == 31
    roto_joint_names = ["floating_base_joint"] + roto_hinges

    qpos = np.zeros((T, 7 + 31), dtype=np.float32)
    qpos[:, 2] = 1.036
    qpos[:, 3] = 1.0  # wxyz identity
    for idx in range(31):
        qpos[:, 7 + idx] = (idx + 1) * 0.004

    roto_path = tmp_path / "h2_clip.npz"
    np.savez_compressed(
        roto_path,
        fps=np.array([50.0], dtype=np.float32),
        qpos=qpos,
        joint_names=np.asarray(roto_joint_names, dtype=str),
    )

    monkeypatch.setenv("PM_COMPACT_MOTION", "1")
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    lib = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu")
    assert lib.q.shape == (T, 29)

    roto_idx = {n: i for i, n in enumerate(roto_hinges)}
    expected_q0 = np.array([(roto_idx[n] + 1) * 0.004 for n in robot.joint_names], dtype=np.float32)
    assert np.allclose(lib.q[0].numpy(), expected_q0, atol=1e-6)


def test_wrist_payload_morphology_and_preset_propagation() -> None:
    """Verify morphology wrist_payload_kg (1.5 / 2.0 / 3.0) loading, build_train_argv propagation, and CLI override."""
    import argparse
    from s0_assets.registry import get_robot_spec
    from s0_train.curricula.presets import build_train_argv

    expected = {"unitree_g1": 1.5, "agibot_a3": 2.0, "unitree_h2": 3.0}
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrist_payload", type=float, default=2.0)

    for rname, exp_kg in expected.items():
        spec = get_robot_spec(rname)
        assert spec.morphology.wrist_payload_kg == pytest.approx(exp_kg)

        argv_s1 = build_train_argv(
            robot=rname,
            interface="sparse5",
            stage=1,
            motion_dir="/tmp/m",
            log_dir="/tmp/l",
        )
        ns_s1, _ = parser.parse_known_args(argv_s1)
        assert ns_s1.wrist_payload == pytest.approx(exp_kg)

        argv_s2 = build_train_argv(
            robot=rname,
            interface="sparse5",
            stage=2,
            motion_dir="/tmp/m",
            log_dir="/tmp/l",
            init_ckpt="/tmp/s1.pt",
        )
        ns_s2, _ = parser.parse_known_args(argv_s2)
        assert ns_s2.wrist_payload == pytest.approx(exp_kg)

        # CLI override via extra_args must win over the spec default
        argv_override = build_train_argv(
            robot=rname,
            interface="sparse5",
            stage=1,
            motion_dir="/tmp/m",
            log_dir="/tmp/l",
            extra_args=["--wrist_payload", "4.5"],
        )
        ns_ov, _ = parser.parse_known_args(argv_override)
        assert ns_ov.wrist_payload == pytest.approx(4.5)


def test_eval_benchmark_5d_telemetry_and_contact_sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 5D evaluator telemetry, latency delay queue, disturbance test, hard gates, --fast-proxy, failure tags, and contact sheet."""
    import yaml

    import scripts.eval_benchmark as eb
    from s0_assets.registry import get_robot_spec
    import s0_bridge.runtime.sparse5_policy as sp_mod
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator

    # 1. --fast-proxy deterministic balanced screening slice
    synth_entries: list[dict[str, object]] = []
    for sub in ("100style", "bones_seed", "lafan1", "motion_decode"):
        for i in range(12):
            synth_entries.append({"path": f"/fake/{sub}_{i}.npz", "format": "s0_npz", "subset": sub, "name": f"{sub}_{i}"})
    prox1 = eb._select_fast_proxy_entries(synth_entries)
    prox2 = eb._select_fast_proxy_entries(synth_entries)
    assert prox1 == prox2
    counts = {sub: sum(1 for e in prox1 if e["subset"] == sub) for sub in ("100style", "bones_seed", "lafan1", "motion_decode")}
    assert counts == {"100style": 6, "bones_seed": 6, "lafan1": 8, "motion_decode": 6}
    assert len(prox1) == 26

    # 2. FFT HF action energy (> 8 Hz at 50 Hz sampling, incl. exact Parseval 2 Hz + 25 Hz Nyquist == 50.0%)
    t_arr = np.arange(100, dtype=np.float64) * 0.02
    const_q = np.ones((100, 4), dtype=np.float64) * 0.5
    low_q = np.sin(2.0 * np.pi * 1.5 * t_arr)[:, None] * np.ones((1, 4))
    high_q = ((-1.0) ** np.arange(100))[:, None] * np.ones((1, 4))
    # Equal-RMS 2 Hz cosine (RMS = 1/sqrt(2)) + 25 Hz Nyquist alternating wave (RMS = 1/sqrt(2)) -> exact 50.0%
    mix_2_25 = (np.cos(2.0 * np.pi * 2.0 * t_arr) + (1.0 / np.sqrt(2.0)) * ((-1.0) ** np.arange(100)))[:, None]
    assert eb._compute_hf_action_energy_pct(const_q, 0.02) == 0.0
    assert eb._compute_hf_action_energy_pct(low_q, 0.02) < 5.0
    assert eb._compute_hf_action_energy_pct(high_q, 0.02) > 95.0
    assert eb._compute_hf_action_energy_pct(mix_2_25, 0.02) == pytest.approx(50.0, abs=1e-6)

    # 2b. Latency quantization rejects nonzero ms mapping to 0 substeps
    assert eb._quantize_latency_ms(0.0, 500.0) == (0, 0.0)
    assert eb._quantize_latency_ms(10.0, 500.0) == (5, 10.0)
    assert eb._quantize_latency_ms(20.0, 500.0) == (10, 20.0)
    with pytest.raises(ValueError, match="quantizes to 0 substeps"):
        eb._quantize_latency_ms(0.5, 500.0)

    # 3. Exact 500 Hz substep action delay queue & BADQVEL blowup detection in Sim2SimEvaluator
    spec_g1 = get_robot_spec("unitree_g1")
    ev_delay = Sim2SimEvaluator(spec_g1)
    ev_delay.reset()
    q_zero = np.asarray(spec_g1.default_joint_pos_list(), dtype=np.float32)
    q_step = q_zero + 0.25
    # With delay=10 substeps (20 ms = 1 control tick), first call must hold initial pose for all 10 substeps
    ev_delay._apply_pd_and_step(q_step, ev_delay.kp, ev_delay.kd, ev_delay.effort_limit, action_delay_substeps=10)
    assert len(ev_delay._action_queue) == 10
    assert np.allclose(ev_delay._action_queue[0], q_step, atol=1e-6)
    assert ev_delay.last_step_blowup is False
    # Injecting huge velocity triggers MuJoCo mjWARN_BADQVEL -> last_step_blowup=True
    ev_delay.data.qvel[0] = 1e12
    ev_delay._apply_pd_and_step(q_zero, ev_delay.kp, ev_delay.kd, ev_delay.effort_limit)
    assert ev_delay.last_step_blowup is True
    ev_delay.reset()
    assert len(ev_delay._action_queue) == 0
    assert ev_delay.last_step_blowup is False

    # 4. Hard-gate evaluator: complete metrics pass; ANY missing/incomplete mandatory metric MUST fail
    good_res = {
        "mean_completion_pct": 96.5,
        "mean_body_pos_err_mm": 22.1,
        "tier1_stillness_slip_mm_s": 1.8,
        "tier1_stillness_completed": True,
        "tier1_stillness_contact_steps": 150,
        "torque_sat_pct": 2.4,
        "self_collision_pct": 0.2,
        "per_subset": {"lafan1": {"completion_pct": 87.5}},
        "latency_sweep": {"20ms": {"completion_pct": 87.5}},
    }
    hg_pass = eb.evaluate_hard_gates(good_res)
    assert hg_pass["all_passed"] is True
    assert all(hg_pass.values())

    # Incomplete metrics (e.g. missing latency_sweep, missing stillness, missing torque_sat, or 0 contact steps) cannot pass
    for drop_key in ("latency_sweep", "tier1_stillness_slip_mm_s", "torque_sat_pct", "self_collision_pct"):
        partial = {k: v for k, v in good_res.items() if k != drop_key}
        assert eb.evaluate_hard_gates(partial)["all_passed"] is False, f"Partial metrics missing {drop_key} must fail"
    assert eb.evaluate_hard_gates({**good_res, "tier1_stillness_completed": False})["all_passed"] is False
    assert eb.evaluate_hard_gates({**good_res, "tier1_stillness_contact_steps": 0})["all_passed"] is False

    bad_res = dict(good_res, torque_sat_pct=7.5, latency_sweep={"20ms": {"completion_pct": 62.5}})
    hg_fail = eb.evaluate_hard_gates(bad_res)
    assert hg_fail["all_passed"] is False
    assert hg_fail["torque_sat_pct"] is False
    assert hg_fail["latency_20ms_completion_pct"] is False

    # 5. End-to-end 5D Sim2Sim evaluation + synth_dir + failure tagging + contact sheet with synthetic fake ONNX
    pol_dir = tmp_path / "deploy_5d"
    pol_dir.mkdir()
    onnx_path = pol_dir / "policy.onnx"
    onnx_path.write_bytes(b"fake_onnx")
    pol_yaml = pol_dir / "policy.yaml"
    pol_yaml.write_text(
        yaml.safe_dump(
            {
                "robot": spec_g1.name,
                "interface": "sparse5",
                "model_path": "policy.onnx",
                "control_freq_hz": 50.0,
                "history_steps": 2,
                "future_steps": 2,
                "joint_names": list(spec_g1.joint_names),
                "sparse5_bodies": list(spec_g1.sparse5_bodies),
                "default_joint_pos": spec_g1.default_joint_pos_list(),
                "action_scale": spec_g1.action_scale_list(),
                "joint_kp": spec_g1.kp_list(),
                "joint_kd": spec_g1.kd_list(),
                "effort_limit": spec_g1.effort_limit_list(),
            }
        ),
        encoding="utf-8",
    )

    T_long = 55  # long enough for full 10-step push + >=25 post-push recovery steps (and survives PD standing on G1)
    T_short = 25
    q_def = np.asarray(spec_g1.default_joint_pos_list(), dtype=np.float32)
    rp_stand = np.tile(np.asarray(spec_g1.init_pos, dtype=np.float32)[None, :], (T_long, 1))
    rq_stand = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T_long, 1))
    jq_stand = np.tile(q_def[None, :], (T_long, 1))

    # Clip 1: nominal standing long clip (survives cleanly & eligible for disturbance recovery)
    clip_ok = tmp_path / "stand_ok.npz"
    np.savez_compressed(
        clip_ok,
        fps=np.array([50.0], dtype=np.float32),
        root_pos=rp_stand,
        root_quat=rq_stand,
        joint_pos=jq_stand,
        joint_names=np.asarray(spec_g1.joint_names, dtype=str),
    )

    # Clip 2: short clip where reference pelvis jumps upward by +0.6 m after frame 5 -> FALL_Z & skipped by disturbance filter
    rp_fall = rp_stand[:T_short].copy()
    rp_fall[5:, 2] += 0.60
    clip_fail = tmp_path / "jump_fail.npz"
    np.savez_compressed(
        clip_fail,
        fps=np.array([50.0], dtype=np.float32),
        root_pos=rp_fall,
        root_quat=rq_stand[:T_short],
        joint_pos=jq_stand[:T_short],
        joint_names=np.asarray(spec_g1.joint_names, dtype=str),
    )

    # Synth dir with 1 procedural standing clip
    synth_dir = tmp_path / "agent_synth"
    synth_dir.mkdir()
    np.savez_compressed(
        synth_dir / "static_hold_00.npz",
        fps=np.array([50.0], dtype=np.float32),
        root_pos=rp_stand[:15],
        root_quat=rq_stand[:15],
        joint_pos=jq_stand[:15],
        joint_names=np.asarray(spec_g1.joint_names, dtype=str),
    )

    class _OscFakeONNX:
        def __init__(self, _model_path, **_kw):
            self.input_names = ["proprio", "root_quat_hist", "ref_kp"]
            self.output_names = ["action"]
            self.input_shapes = {"proprio": [2 * (3 * 29 + 6)], "root_quat_hist": [2 * 8], "ref_kp": [3 * 42]}
            self.output_shapes = {"action": [29]}
            self._step = 0

        def __call__(self, _feed):
            self._step += 1
            # Tiny wrist oscillation (keeps leg PD standing stable for 3s while yielding non-zero action_rate_rms)
            act = np.zeros(29, dtype=np.float32)
            act[-6:] = np.float32(0.01 * math.sin(0.5 * self._step))
            return {"action": act}

    import math

    monkeypatch.setattr(sp_mod, "ONNXModule", _OscFakeONNX)
    entries = [
        {"path": str(clip_ok), "format": "s0_npz", "subset": "100style", "name": "stand_ok"},
        {"path": str(clip_fail), "format": "s0_npz", "subset": "lafan1", "name": "jump_fail"},
    ]
    sheet_png = tmp_path / "g1_5d_failures.png"
    res = eb.evaluate_sim2sim_checkpoint(
        pol_yaml,
        entries,
        eval_5d=True,
        synth_dir=synth_dir,
        latency_ms=(0.0, 10.0, 20.0),
        contact_sheet_path=sheet_png,
        label="g1_5d",
    )

    # Verify all 5 dimensions + hard gates + failure tagging
    assert res["mean_body_pos_err_pct_height"] is not None and res["mean_body_pos_err_pct_height"] >= 0.0
    # Open-loop dummy PD tips over before 3.0 s stillness hold -> completed=False, slip=None (fails stillness gate)
    assert res["tier1_stillness_completed"] is False
    assert res["tier1_stillness_slip_mm_s"] is None
    assert res["hard_gates"]["stillness_slip_mm_s"] is False
    for k in ("torque_sat_pct", "action_rate_rms", "hf_action_energy_pct", "self_collision_pct", "stance_foot_yaw_rate_deg_s"):
        assert k in res and np.isfinite(float(res[k])), f"Missing/non-finite 5D telemetry {k}: {res.get(k)}"
    assert res["action_rate_rms"] > 0.0

    # Also verify passing stillness path (when policy stays upright through horizon -> completed=True, contact_steps>0)
    with monkeypatch.context() as mp_still:
        mp_still.setattr(eb, "TIER1_STILLNESS_STEPS", 20)
        res_still_ok = eb.evaluate_sim2sim_checkpoint(pol_yaml, [entries[0]], run_tier1=True)
    assert res_still_ok["tier1_stillness_completed"] is True
    assert res_still_ok["tier1_stillness_contact_steps"] > 0
    assert res_still_ok["tier1_stillness_slip_mm_s"] is not None and res_still_ok["tier1_stillness_slip_mm_s"] >= 0.0

    # Dimension 3: agent_synth
    assert res["agent_synth"]["n_clips"] == 1
    assert res["agent_synth"]["completion_pct"] == 100.0
    assert res["agent_synth"]["mean_body_pos_err_mm"] is not None

    # Dimension 4: latency_sweep + morphology-normalized disturbance_test
    assert set(res["latency_sweep"].keys()) == {"0ms", "10ms", "20ms"}
    for lat_k, lat_v in res["latency_sweep"].items():
        assert 0.0 <= lat_v["completion_pct"] <= 100.0
        assert lat_v["body_err_mm"] is not None
        assert "requested_ms" in lat_v and "substeps" in lat_v and "effective_ms" in lat_v
    assert res["latency_sweep"]["10ms"]["substeps"] == 5 and res["latency_sweep"]["10ms"]["effective_ms"] == 10.0
    assert res["latency_sweep"]["20ms"]["substeps"] == 10 and res["latency_sweep"]["20ms"]["effective_ms"] == 20.0
    assert res["disturbance_test"]["payload_per_hand_kg"] == pytest.approx(round(0.75 * spec_g1.morphology.wrist_payload_kg, 3))
    assert res["disturbance_test"]["impulse_dv_ms"] == pytest.approx(0.25)
    # Standing hold + clip_ok (95 frames >= 85); clip_fail (25 frames < 40) is filtered out
    assert res["disturbance_test"]["n_trials"] == 2
    assert res["disturbance_test"]["n_recovery_trials"] >= 1
    assert 0.0 <= res["disturbance_test"]["completion_pct"] <= 100.0

    # Failure tagging, clip_id, & failed_clips retention
    fail_rec = next(r for r in res["per_clip"] if r["name"] == "jump_fail")
    assert fail_rec["clip_id"] == str(clip_fail)
    assert fail_rec["completed"] is False
    assert fail_rec["failure_code"] in {"FALL_Z", "FALL_TILT", "SELF_COLL_FAIL", "TORQUE_SAT_FAIL", "BLOWUP"}
    assert fail_rec["t_fail"] is not None and fail_rec["t_fail"] >= 4
    assert fail_rec["t_fail_s"] == pytest.approx(fail_rec["t_fail"] * 0.02, abs=1e-3)
    assert sum(res["failure_summary"].values()) >= 1
    assert len(res["failed_clips"]) == 1 and res["failed_clips"][0]["clip_id"] == str(clip_fail)

    # Hard gates
    assert "hard_gates" in res and isinstance(res["hard_gates"]["all_passed"], bool)
    assert "latency_20ms_completion_pct" in res["hard_gates"]
    assert "torque_sat_pct" in res["hard_gates"]
    assert "self_collision_pct" in res["hard_gates"]

    # Contact sheet PNG generated via headless MuJoCo EGL
    assert res.get("failure_contact_sheet") == str(sheet_png)
    assert sheet_png.exists() and sheet_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert sheet_png.stat().st_size > 2000

    # Markdown formatter includes 5D telemetry & hard-gate summary
    md = eb.format_benchmark_markdown({"robot": spec_g1.name, "subsets": ["100style", "lafan1"], "checkpoints": [{"label": "g1_5d", **res}]})
    assert "## 5D Telemetry & Hard-Gate Verdict" in md
    assert "HardGates=" in md

    # POLICY_ERR failure tagging with NaN-emitting fake ONNX:
    # must NOT abort stillness or contact sheet, preserves clip diagnostics, fails stillness gate, renders placeholder PNG
    class _NaNFakeONNX(_OscFakeONNX):
        def __call__(self, _feed):
            return {"action": np.full(29, np.nan, dtype=np.float32)}

    monkeypatch.setattr(sp_mod, "ONNXModule", _NaNFakeONNX)
    nan_sheet = tmp_path / "nan_failures.png"
    res_nan = eb.evaluate_sim2sim_checkpoint(
        pol_yaml,
        [entries[0]],
        run_tier1=True,
        contact_sheet_path=nan_sheet,
        label="nan_test",
    )
    assert res_nan["per_clip"][0]["completed"] is False
    assert res_nan["per_clip"][0]["failure_code"] == "POLICY_ERR"
    assert res_nan["per_clip"][0]["t_fail"] == 0
    assert res_nan["per_clip"][0]["t_fail_s"] == 0.0
    assert res_nan["tier1_stillness_slip_mm_s"] is None
    assert res_nan["tier1_stillness_completed"] is False
    assert res_nan["hard_gates"]["stillness_slip_mm_s"] is False
    assert res_nan["hard_gates"]["all_passed"] is False
    assert nan_sheet.exists() and nan_sheet.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # BADQVEL warning inside Sim2Sim rollout triggers BLOWUP failure code
    orig_apply = Sim2SimEvaluator._apply_pd_and_step

    def _inject_badqvel(self, *args, **kwargs):
        self.data.qvel[0] = 1e12
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(sp_mod, "ONNXModule", _OscFakeONNX)
    monkeypatch.setattr(Sim2SimEvaluator, "_apply_pd_and_step", _inject_badqvel)
    res_blowup = eb.evaluate_sim2sim_checkpoint(pol_yaml, [entries[0]])
    assert res_blowup["per_clip"][0]["completed"] is False
    assert res_blowup["per_clip"][0]["failure_code"] == "BLOWUP"


def test_sgs_review_regressions_and_h2_sim2sim_joint_map(tmp_path: Path):
    """Verify Cluster-SGS edge cases (kappa underflow, singleton cap, start-only target,
    LearnerStartWeights, Cover->SGS checkpoint switch, mdp.max_step_reward) and H2 31->29
    joint-name mapping in sim2sim load_sparse5_motion_npz."""
    from s0_assets.registry import get_robot_spec
    from s0_bridge.sim2sim.runner import load_sparse5_motion_npz
    from s0_train.engines.partymimic.alloc import LearnerStartWeights
    from s0_train.engines.partymimic.kinematics import Kinematics
    from s0_train.engines.partymimic.mdp import CONTROL_DT, MDP, RewardCfg
    from s0_train.engines.partymimic.motion import MotionLib
    from s0_train.engines.partymimic.robot import get_robot
    from s0_train.engines.partymimic.spot import ClusterSGS

    # 1. H2 31-joint named clip maps by joint_names (changing neck angle must NOT move left wrist)
    h2_spec = get_robot_spec("unitree_h2")
    j31_names = list(h2_spec.joint_names[:15]) + ["head_pitch_joint", "head_yaw_joint"] + list(h2_spec.joint_names[15:])
    q0_29 = np.asarray(h2_spec.default_joint_pos_list(), dtype=np.float32)
    q_a = np.zeros((10, 31), dtype=np.float32)
    for idx_29, jn in enumerate(h2_spec.joint_names):
        q_a[:, j31_names.index(jn)] = q0_29[idx_29]
    q_b = q_a.copy()
    q_b[:, j31_names.index("head_pitch_joint")] = 0.7
    rp = np.tile(np.asarray(h2_spec.init_pos, dtype=np.float32)[None, :], (10, 1))
    rq = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
    p_a, p_b, p_bad = tmp_path / "h2_a.npz", tmp_path / "h2_b.npz", tmp_path / "h2_unnamed.npz"
    np.savez_compressed(p_a, fps=np.array([50.0]), root_pos=rp, root_quat=rq, joint_pos=q_a, joint_names=np.asarray(j31_names))
    np.savez_compressed(p_b, fps=np.array([50.0]), root_pos=rp, root_quat=rq, joint_pos=q_b, joint_names=np.asarray(j31_names))
    np.savez_compressed(p_bad, fps=np.array([50.0]), root_pos=rp, root_quat=rq, joint_pos=q_a)
    kp_a = load_sparse5_motion_npz(p_a, h2_spec)
    kp_b = load_sparse5_motion_npz(p_b, h2_spec)
    assert np.allclose(kp_a, kp_b, atol=1e-6)
    with pytest.raises(ValueError, match="Ambiguous unnamed joint_pos width"):
        load_sparse5_motion_npz(p_bad, h2_spec)

    # 1b. Byte-string joint_names (dtype='S') decode cleanly; duplicate required joint_names raise ValueError
    p_bytes = tmp_path / "h2_bytes.npz"
    np.savez_compressed(p_bytes, fps=np.array([50.0]), root_pos=rp, root_quat=rq, joint_pos=q_a, joint_names=np.asarray(j31_names, dtype="S"))
    assert np.allclose(load_sparse5_motion_npz(p_bytes, h2_spec), kp_a, atol=1e-6)
    p_dup = tmp_path / "h2_dup.npz"
    dup_names = list(j31_names)
    dup_names[15] = h2_spec.joint_names[0]  # replace extra neck joint with duplicate required joint
    np.savez_compressed(p_dup, fps=np.array([50.0]), root_pos=rp, root_quat=rq, joint_pos=q_a, joint_names=np.asarray(dup_names))
    with pytest.raises(ValueError, match="Duplicate required joint_names"):
        load_sparse5_motion_npz(p_dup, h2_spec)

    # 2. mdp.max_step_reward accounts for Stage-1 wrist kernels
    robot = get_robot("unitree_g1")
    kin = Kinematics(robot, "cpu")
    mdir = tmp_path / "sgs_clips"
    mdir.mkdir()
    # 3 multi-frame clips (distinct speeds -> 3 clusters) + 1 singleton clip (4th cluster)
    for i, amp in enumerate([0.0, 0.4, 0.9]):
        T = 60
        t = np.linspace(0.0, 2.0 * np.pi, T, dtype=np.float32)
        jp = np.zeros((T, robot.num_joints), dtype=np.float32)
        jp[:, 0] = amp * np.sin(t)
        np.savez_compressed(
            mdir / f"c{i}.npz",
            fps=np.array([50.0]),
            root_pos=np.column_stack([amp * np.linspace(0, 1, T), np.zeros(T), np.full(T, 0.76)]).astype(np.float32),
            root_quat=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1)),
            joint_pos=jp,
            joint_names=np.asarray(robot.joint_names, dtype=str),
        )
    np.savez_compressed(
        mdir / "c3_single.npz",
        fps=np.array([50.0]),
        root_pos=np.array([[0.0, 0.0, 0.76]], dtype=np.float32),
        root_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        joint_pos=np.zeros((1, robot.num_joints), dtype=np.float32),
        joint_names=np.asarray(robot.joint_names, dtype=str),
    )
    motion = MotionLib.from_dir(str(mdir), robot, kin, "cpu")
    mdp_s1 = MDP(kin, motion, torch.zeros(robot.num_joints), 1, cfg=RewardCfg(w_wrist=0.5, w_wrist_ori=0.5))
    assert mdp_s1.max_step_reward() == pytest.approx(6.0 * CONTROL_DT)

    # 3. Large kappa=100 log-space frontier must NOT collapse to uniform; singleton cluster gets 0 mass & cap<=0.40 holds
    sgs = ClusterSGS(motion, "cpu", motion.names, target=0.66, kappa=100.0, temp=1.0, cap=0.40, period=1, n_clusters=4, r_max=mdp_s1.max_step_reward())
    # Force distinct per-group tracking quality on multi-frame clips
    for g in range(sgs.G):
        cid = int(sgs.group_clip[g])
        if cid < 3:
            f_start = int(motion.clip_start[cid])
            r_val = [0.05, 0.66, 0.98][cid] * sgs.r_max
            sgs.observe(torch.tensor([f_start]), torch.tensor([r_val]), torch.tensor([False]), done=torch.tensor([False]))
    sgs.tick(1)
    assert float(sgs.share.max()) <= 0.40 + 1e-6
    assert float(sgs.share[~sgs.elig_unit].sum()) == pytest.approx(0.0, abs=1e-7)
    # Non-uniform across eligible clusters even at kappa=100
    elig_shares = sgs.share[sgs.elig_unit]
    assert float(elig_shares.max() - elig_shares.min()) > 0.05

    # 3b. Extreme kappa=10000 cap redistribution must stay finite, respect cap<=0.40, and not collapse to uniform
    sgs_k10k = ClusterSGS(motion, "cpu", motion.names, target=0.66, kappa=10000.0, temp=1.0, cap=0.40, period=1, n_clusters=4, r_max=mdp_s1.max_step_reward())
    for g in range(sgs_k10k.G):
        cid = int(sgs_k10k.group_clip[g])
        if cid < 3:
            f_start = int(motion.clip_start[cid])
            r_val = [0.05, 0.66, 0.98][cid] * sgs_k10k.r_max
            sgs_k10k.observe(torch.tensor([f_start]), torch.tensor([r_val]), torch.tensor([False]), done=torch.tensor([False]))
    sgs_k10k.tick(1)
    assert torch.isfinite(sgs_k10k.share).all()
    assert abs(float(sgs_k10k.share.sum()) - 1.0) < 1e-5
    assert float(sgs_k10k.share.max()) <= 0.40 + 1e-6
    assert float(sgs_k10k.share[~sgs_k10k.elig_unit].sum()) == pytest.approx(0.0, abs=1e-7)
    elig_k10k = sgs_k10k.share[sgs_k10k.elig_unit]
    assert float(elig_k10k.max() - elig_k10k.min()) > 0.15

    # 4. Start-only mode uses target (not mixed) + LearnerStartWeights parity
    sgs.use_target_for_starts = True
    sgs.mixed.fill_(1.0 / sgs.G)
    sgs.v.fill_(1.0 / sgs.G)
    f_probe = torch.tensor([int(motion.clip_start[0]), int(motion.clip_start[1])])
    w_sgs = sgs.start_weight(f_probe)
    lw = LearnerStartWeights(sgs.frame_group.clone(), sgs.start_numerator().clone(), sgs.v.clone())
    assert torch.allclose(w_sgs, lw.start_weight(f_probe))
    assert float((w_sgs[1] - w_sgs[0]).abs()) > 0.1  # competence difference affects starts

    # 5. Incompatible legacy Cover state_dict skips cleanly without AttributeError
    legacy_cover_sd = {"peak": torch.zeros(4), "fast": torch.zeros(sgs.G)}
    sgs.load_state_dict(legacy_cover_sd)  # must not crash


def test_synth_ratio_exact_subset_and_extra_dirs_split_isolation(tmp_path: Path):
    """Verify --synth_ratio exact subset matching (no 'nonsynth' false positive, works on
    work/synth/<robot> layout) and extra_dirs never leaks heldout synth clips into train."""
    from s0_train.engines.partymimic.motion import parse_manifest

    # Simulate work/synth/unitree_h2 with separate train/heldout manifests & subdirs
    synth_root = tmp_path / "synth" / "unitree_h2"
    (synth_root / "train" / "loco_stop").mkdir(parents=True)
    (synth_root / "heldout" / "loco_stop").mkdir(parents=True)
    tr_clip = synth_root / "train" / "loco_stop" / "clip_0000.npz"
    ho_clip = synth_root / "heldout" / "loco_stop" / "clip_0001.npz"
    tr_clip.write_bytes(b"tr")
    ho_clip.write_bytes(b"ho")
    (synth_root / "train_synth_manifest.json").write_text(
        json.dumps({"version": 1, "split": "train", "clips": [{"path": str(tr_clip), "subset": "agent_synth", "format": "roto_npz"}]}),
        encoding="utf-8",
    )
    (synth_root / "heldout_synth_manifest.json").write_text(
        json.dumps({"version": 1, "split": "eval", "clips": [{"path": str(ho_clip), "subset": "agent_synth", "format": "roto_npz"}]}),
        encoding="utf-8",
    )

    # Base MoCap clip in a "nonsynth" subset (must NOT be misclassified as synth)
    base_clip = tmp_path / "nonsynth" / "base.npz"
    base_clip.parent.mkdir(parents=True)
    base_clip.write_bytes(b"base")
    man = tmp_path / "train_s2.json"
    man.write_text(
        json.dumps({
            "version": 1,
            "split": "train",
            "clips": [{"path": str(base_clip), "subset": "nonsynth", "format": "roto_npz"}],
            "extra_dirs": [str(synth_root)],
        }),
        encoding="utf-8",
    )

    entries = parse_manifest(man, split="train")
    paths = [e["path"] for e in entries]
    assert str(tr_clip) in paths
    assert str(ho_clip) not in paths, "Heldout synth clip leaked into train via extra_dirs!"
    sub_by_path = {e["path"]: e["subset"] for e in entries}
    assert sub_by_path[str(tr_clip)] == "agent_synth"
    assert sub_by_path[str(base_clip)] == "nonsynth"

    # Exact subset matching predicate used in TrackingSim.__init__
    is_syn = [str(e["subset"]).strip().lower() in ("agent_synth", "synth") for e in entries]
    assert is_syn == [False, True]
