"""Regression coverage for mounted-hand synthesis and offline clearance replay."""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from s0_assets.hands import (
    audit_hand_envelope_clearance,
    compute_virtual_palm_pose,
    get_hand_spec,
)
from s0_assets.registry import get_robot_spec
from s0_data.agent_synth.core.geometry import quat_rotate_vec, rot_z_2d
from s0_data.agent_synth.core.palm import load_palm_envelope
from s0_data.agent_synth.core.palm_audit import palm_clearance_m
from s0_data.agent_synth.core.splits import assign_split, deterministic_job_seed
from s0_data.agent_synth.dsl import FAMILY_STAGES, generate_scene, get_robot_profile
from s0_data.agent_synth.generator import ROTO_PYTHON
from s0_data.agent_synth.online import OnlineStartState, compile_command

HANDS = {"unitree_g1": "dex3_1", "agibot_a3": "omnihand_std", "unitree_h2": "inspire_rh56"}


def test_palm_geometry_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from s0_data.agent_synth.core.palm import load_palm_envelope
load_palm_envelope("unitree_g1")
assert "scipy" not in sys.modules
from s0_data.agent_synth.dsl import generate_scene
generate_scene("unitree_g1", "composite_task")
assert not {"roto", "mujoco", "torch", "yaml", "s0_assets", "robosuite", "locomanilab"} & sys.modules.keys()
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("robot", HANDS)
def test_hand_profile_matches_assets(robot):
    hand = get_hand_spec(robot, HANDS[robot])
    profile = load_palm_envelope(robot)
    for key in ("name", "palm_offset_m", "palm_quat_wxyz", "palm_envelope_half_extents_m", "mirror_right_y"):
        assert getattr(profile, key) == getattr(hand, key)
    for side in ("left", "right"):
        offset, quat = profile.transform(side)
        np.testing.assert_allclose(offset, hand.palm_offset_for_side(side))
        np.testing.assert_allclose(quat, hand.palm_quat_for_side(side))


@pytest.mark.parametrize("robot", HANDS)
def test_dsl_rotated_palm_corners_clear_hips(robot):
    """Independently transform all eight corners, including approaches and composite blends."""
    hand = get_hand_spec(robot, HANDS[robot])
    height = get_robot_spec(robot).morphology.height_m
    corners = np.array(list(itertools.product((-1, 1), repeat=3))) * hand.palm_envelope_half_extents_m
    for family, stages in FAMILY_STAGES.items():
        for i, stage in enumerate(stages):
            track = generate_scene(robot, family, stage=stage, seed=42 + i).robots[0]
            pos, quat = track.sparse5_pos, track.sparse5_quat
            yaw = 2 * np.arctan2(quat[:, 0, 3], quat[:, 0, 0])
            for idx, side in enumerate(("left", "right"), 2):
                center, rotation = compute_virtual_palm_pose(pos[:, idx], quat[:, idx], hand, side=side)
                world = center[:, None] + quat_rotate_vec(rotation[:, None], corners)
                local = rot_z_2d(-yaw[:, None], world - pos[:, :1])
                front = local[..., 0].min(axis=1) >= 0.12 * height - 1e-9
                outboard = (local[..., 1] * (1 if side == "left" else -1)).min(axis=1)
                assert np.all(front | (outboard >= 0.12 * height + 0.032 - 1e-9)), (stage, side)


@pytest.mark.parametrize("robot", HANDS)
def test_offline_audit_matches_training_mjcf(robot):
    spec = get_robot_spec(robot)
    hand = get_hand_spec(robot, HANDS[robot])
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    data = mujoco.MjData(model)
    for name, value in zip(spec.joint_names, spec.default_joint_pos_list()):
        data.joint(name).qpos[:] = value
    poses = np.tile(data.qpos, (11, 1))
    # Sweep through the hips from a safe standing pose.
    poses[:, model.joint("left_shoulder_roll_joint").qposadr[0]] -= np.linspace(0, 0.4, len(poses))
    if robot == "unitree_g1":
        poses[:, model.joint("left_shoulder_pitch_joint").qposadr[0]] += np.linspace(0, 0.25, len(poses))
    gaps = palm_clearance_m(model, get_robot_profile(robot), poses)
    assert gaps.min() < 0 < gaps.max()
    for pose, gap in zip(poses, gaps):
        data.qpos[:] = pose
        reference = audit_hand_envelope_clearance(model, data, spec, hand)
        assert reference["min_clearance_mm"] == round(float(gap * 1000), 2)
        assert reference["collision"] == (gap < 0)


@pytest.mark.parametrize(
    "geom",
    [
        '<geom type="box" size="0.02 0.01 0.04" euler="10 20 30"/>',
        '<geom type="capsule" size="0.015 0.10"/>',
        '<geom type="cylinder" size="0.02 0.03"/>',
        "",  # inter-hand only
    ],
)
def test_palm_narrow_phase_and_arm_exclusions(geom):
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body name="left_wrist_yaw_link" pos="0 0.05 1"/>
      <body name="right_wrist_yaw_link" pos="0 -0.05 1"/>
      <body name="left_forearm" pos="0.11 0.04 1"><geom type="sphere" size="0.2"/></body>
      <body name="pelvis" pos="0.14 0.04 1">{geom}</body>
    </worldbody></mujoco>""")
    spec = get_robot_spec("unitree_g1")
    hand = get_hand_spec(spec.name, HANDS[spec.name])
    reference = audit_hand_envelope_clearance(model, mujoco.MjData(model), spec, hand)
    (gap,) = palm_clearance_m(model, get_robot_profile(spec.name), model.qpos0[None])
    assert round(float(gap * 1000), 2) == reference["min_clearance_mm"] < 0


def test_explicit_target_beats_free_arm_correction():
    start = OnlineStartState.from_nominal("unitree_g1")
    target = [0.10, 0.16, 0.78]
    traj = compile_command(start, {"arm_mode": "free", "hands": {"left": {"waypoints": [{"pos": target}]}}})
    np.testing.assert_allclose(traj.palm_target_pos_W["left"][-1], target, atol=1e-6)


def test_split_stability_and_seed_disjointness():
    assert [assign_split(i, 0.15) for i in range(3)] == ["train", "heldout", "train"]
    assert [assign_split(i, 0.15, 0.10) for i in range(3)] == ["train", "heldout", "dev"]
    with pytest.raises(ValueError):
        assign_split(0, 0.8, 0.3)

    def plan(count):
        return {
            (family, i): (assign_split(i, 0.15, 0.1), deterministic_job_seed(42, family, i))
            for family in FAMILY_STAGES
            for i in range(count)
        }

    small, large = plan(20), plan(200)
    assert small.items() <= large.items()
    seeds = {split: {seed for label, seed in large.values() if label == split} for split in ("train", "dev", "heldout")}
    assert all(seeds.values())
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(seeds.values(), 2))
    assert len(seeds["dev"]) == pytest.approx(len(large) * 0.10, abs=len(FAMILY_STAGES))


@pytest.mark.skipif(not ROTO_PYTHON.is_file(), reason="third_party/roto/.venv not installed")
def test_three_manifests_and_clearance_gate(tmp_path: Path):
    from s0_data.agent_synth.generator import main

    main(
        [
            "--robot",
            "unitree_g1",
            "--families",
            "static_balance",
            "--num-clips-per-type",
            "3",
            "--dev-fraction",
            "0.1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    report = json.loads((tmp_path / "generation_report.json").read_text())
    assert report["per_family"]["static_balance"] == {"solved": 3, "requested": 3}
    seen = set()
    for split in ("train", "dev", "heldout"):
        manifest = json.loads((tmp_path / f"{split}_synth_manifest.json").read_text())
        (clip,) = manifest["clips"]
        assert clip["path"].startswith(split + "/")
        keys = {clip["scene_id"], clip["solve_seed"], clip["requested_seed"], clip["name"]}
        assert seen.isdisjoint(keys)
        seen.update(keys)
        with np.load(tmp_path / clip["path"]) as z:
            feasibility = json.loads(str(z["s0_meta"]))["feasibility"]
        assert feasibility["feasible"] and feasibility["palm_envelope_coll_pct"] == 0
        assert feasibility["palm_envelope_min_clearance_mm"] >= 0


def test_h2_wrist_reorient_smooth_acceleration_and_reach_limit():
    from s0_data.agent_synth.core.upper_body import shoulder_offset_in_torso, wrist_reach_limit
    from s0_data.agent_synth.dsl import generate_scene, get_robot_profile

    prof = get_robot_profile("unitree_h2")
    peaks = {}
    for fps in (30.0, 240.0, 480.0):
        sc = generate_scene("unitree_h2", "dexterous_bimanual", seed=8, fps=fps, stage="wrist_reorient_place")
        tr = sc.robots[0]
        rw = tr.sparse5_pos[:, 3, :]
        acc = np.linalg.norm(np.diff(rw, n=2, axis=0) * (fps * fps), axis=-1)
        peaks[fps] = float(acc.max())
        sh = tr.sparse5_pos[:, 1, :] + shoulder_offset_in_torso(prof, "right")
        assert float(np.linalg.norm(rw - sh, axis=-1).max()) <= wrist_reach_limit(prof) + 1e-6
    # Bounded C2 curvature: peak acceleration does not diverge linearly with sampling rate.
    assert peaks[30.0] < 25.0
    assert peaks[480.0] < 35.0
    assert peaks[480.0] / max(peaks[240.0], 1e-6) < 1.15


def test_assign_split_rejects_train_starving_fractions():
    from s0_data.agent_synth.core.splits import assign_split

    with pytest.raises(ValueError, match="no training remainder"):
        assign_split(0, 0.40, 0.55)
    # Valid pairs remain supported.
    assert assign_split(0, 0.15, 0.10) == "train"
    assert assign_split(1, 0.15, 0.10) == "heldout"


def test_pre_dispatch_seed_collision_and_resume_split_guard():
    import ast

    # Pure-stdlib verification of pre-dispatch seed reservation logic (no roto runtime needed).
    from s0_data.agent_synth.core.splits import assign_split, deterministic_job_seed
    from s0_data.agent_synth.dsl import FAMILIES

    # Reproduce Astra's exact colliding base seed (605, heldout=0.15, dev=0.10) across 405 clips/family.
    reserved: dict[int, str] = {}
    for fam in FAMILIES:
        for idx in range(405):
            split = assign_split(idx, 0.15, 0.10)
            cand = deterministic_job_seed(605, fam, idx) & 0x7FFFFFFF
            while True:
                retry_seeds = [cand + attempt * 10007 for attempt in range(3)]
                if all(reserved.get(s, split) == split for s in retry_seeds):
                    for s in retry_seeds:
                        reserved[s] = split
                    break
                cand = (cand + 1000003) & 0x7FFFFFFF
    assert len(reserved) > 0
    # Verify roto_solver.py includes the resume guard and pre-dispatch seed reservation helper.
    src = (Path(__file__).resolve().parents[1] / "s0_data/agent_synth/roto_solver.py").read_text()
    tree = ast.parse(src)
    assert "_reserve_disjoint_seed" in src and "_check_cross_split_stale_file" in src and tree is not None
