"""G1 dual-reference sampling, IK and saved compiler targets."""

import json
import subprocess
import sys
from argparse import Namespace
from collections import Counter
from itertools import groupby
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST
from s0_data.agent_synth.online import OnlineStartState
from scripts import build_g1_hold_dataset as builder


@pytest.mark.parametrize(("side", "sign"), [("left", 1), ("right", -1)])
def test_web_pocket_matches_web_session(side, sign):
    def transform(profile):
        start = OnlineStartState.from_nominal(builder.ROBOT, hand_spec=builder.hand_spec(profile))
        return start.palm_offset_for_side(side)

    pos, quat = transform("web_pocket")
    np.testing.assert_array_equal(pos, [0.115, -sign * 0.047, 0])
    np.testing.assert_array_equal(pos, DEX3_GRASP_POCKET_IN_WRIST[side]["pos"])
    np.testing.assert_array_equal(quat, DEX3_GRASP_POCKET_IN_WRIST[side]["quat"])
    virtual_pos, _ = transform("virtual_palm")
    np.testing.assert_array_equal(virtual_pos, [0.110, -sign * 0.010, 0])


@pytest.mark.parametrize(("roll", "lower", "higher"), [(14, "right", "left"), (-14, "left", "right")])
def test_roll_lowers_reaching_shoulder(roll, lower, higher):
    model, _, spec = builder.model()
    data = mj.MjData(model)
    data.qpos[7:] = spec.default_joint_pos_list()

    def shoulder_z(side):
        return data.body(f"{side}_shoulder_pitch_link").xpos[2]

    mj.mj_kinematics(model, data)
    neutral = shoulder_z(lower)
    data.joint("waist_roll_joint").qpos[0] = np.deg2rad(roll)
    mj.mj_kinematics(model, data)
    assert shoulder_z(lower) < neutral < shoulder_z(higher)


@pytest.mark.parametrize("family", builder.TARGETED_FAMILIES)
def test_targeted_compile_solve_and_hold(tmp_path, family):
    args = Namespace(out_dir=tmp_path, seed=10013, family_set="v6_targeted", hand_profile="web_pocket")
    row, rejected = builder.build_one((args, builder.TARGETED_FAMILIES.index(family), None))
    assert row is not None and sum(rejected.values()) < 24, rejected
    assert row["family"] == family and row["hand_profile"] == "web_pocket"
    assert row["max_wrist_m"] <= 0.045 and row["max_ankle_m"] <= 0.025

    # Replay the compiler alone to detect any projection of raw targets onto IK.
    rng = np.random.default_rng(row["seed"])
    commands = builder.sample_commands(family, rng)
    assert commands == row["commands"]
    task, hold = builder.compile_task(family, commands, rng, "web_pocket")
    assert hold == row["hold_frames"]
    with np.load(row["path"]) as clip:
        raw = clip["r_task_sparse5"]
        np.testing.assert_array_equal(raw[:-hold], task)
        assert np.all(raw[-hold:] == task[-1]) and np.all(clip["qvel"][-hold:] == 0)
        assert not np.array_equal(raw[:, :, :3], clip["sparse5_pos_w"])

    fps = builder.FPS
    if family == "crouch_resume_fast":
        still = np.all(task[1:] == task[:-1], axis=(1, 2))
        pause = max(sum(1 for _ in run) for frozen, run in groupby(still) if frozen)
        assert 4 * fps <= pause <= 6 * fps
        assert 0.70 <= commands[1]["duration_s"] <= 0.95
        assert 2 * fps <= hold <= 3 * fps
        with np.load(row["path"]) as clip:
            assert np.all(clip["qvel"][1 : len(task)][still] == 0)
    elif family == "long_sidestep":
        assert 0.50 <= abs(commands[0]["base_move"]["target_xy"][1]) <= 1.15
        assert all(h["frame"] == "pelvis" for h in commands[0]["hands"].values())
        assert 2 * fps <= hold <= 4 * fps
    else:
        assert 3 * fps <= hold <= 6 * fps
        cmd = commands[-1]
        side, hand = next((s, h) for s, h in cmd["hands"].items() if "waypoints" in h)
        sign = 1 if side == "left" else -1
        _, y, z = hand["waypoints"][0]["pos"]
        roll, _, yaw = cmd["torso_rpy_deg"]
        if family == "floor_crouch_roll":
            assert z < 0.45 and -sign * roll > 5 and sign * y > 0
        else:
            assert sign * y < 0 and 12 <= -sign * yaw <= 32


def test_coverage_counts_actual_crossings_once_per_clip():
    def command(side, y, frame="O"):
        return {"hands": {side: {"frame": frame, "waypoints": [{"pos": [0.4, y, 0.9]}]}}}

    stats = builder.coverage_stats(
        [
            {"commands": [command("left", -0.1), command("left", -0.15)]},
            {"commands": [command("right", 0.1)]},
            {"commands": [command("right", -0.02), command("left", 0.0), command("right", 0.2, "pelvis")]},
        ]
    )
    assert stats["cross_midline_clips"] == 2


def test_v6_full_smoke(tmp_path):
    manifest = tmp_path / "manifest.json"
    subprocess.run(
        [
            sys.executable,
            builder.__file__,
            "build-dual-ref",
            "--num-clips",
            "26",
            "--family-set",
            "v6_full",
            "--hand-profile",
            "web_pocket",
            "--workers",
            "4",
            "--out-dir",
            str(tmp_path / "clips"),
            "--out-manifest",
            str(manifest),
        ],
        check=True,
    )
    data = json.loads(manifest.read_text())
    summary = json.loads(manifest.with_suffix(".summary.json").read_text())
    assert data["robot"] == builder.ROBOT and data["split"] == "train" and data["version"] == 1
    clips = data["clips"]
    assert summary["requested"] == summary["accepted"] == len(clips) == 26
    assert summary["family_set"] == "v6_full" and summary["hand_profile"] == "web_pocket"
    assert summary["families"] == Counter(c["family"] for c in clips)
    assert set(summary["families"]) == set(builder.FAMILIES + builder.TARGETED_FAMILIES)
    assert sum(summary["families"][f] for f in builder.TARGETED_FAMILIES) == 12
    assert summary["frames"] == sum(c["frames"] for c in clips)
    assert len({c["path"] for c in clips}) == 26
    for clip in clips:
        assert clip["hand_profile"] == "web_pocket" and Path(clip["path"]).is_file()
        with np.load(clip["path"]) as arrays:
            assert arrays["r_task_sparse5"].shape == (clip["frames"], 6, 7)

    commands = [cmd for c in clips for cmd in c["commands"]]
    poses = [cmd["torso_rpy_deg"] for cmd in commands if "torso_rpy_deg" in cmd]
    steps = [cmd["base_move"]["target_xy"][1] for cmd in commands if "base_move" in cmd]
    heights = [
        wp["pos"][2]
        for cmd in commands
        for hand in cmd.get("hands", {}).values()
        if hand.get("frame") == "O"
        for wp in hand["waypoints"]
    ]
    assert summary["min_O_frame_hand_z_m"] == min(heights) < 0.45
    assert summary["max_abs_explicit_torso_roll_deg"] == max(abs(p[0]) for p in poses) > 5
    assert summary["max_abs_explicit_torso_yaw_deg"] == max(abs(p[2]) for p in poses) >= 12
    assert summary["max_abs_step_y_m"] == max(map(abs, steps)) > 0.55
    assert 0 < summary["cross_midline_clips"] <= summary["families"]["cross_midline"]


def test_seed_namespaces_disjoint_across_family_sets(tmp_path):
    seeds = {}
    for fset in builder.FAMILY_SETS:
        d = tmp_path / fset
        d.mkdir()
        args = Namespace(out_dir=d, seed=10000, family_set=fset, hand_profile="virtual_palm")
        row, _ = builder.build_one((args, 0, None))
        assert row is not None
        seeds[fset] = row["seed"]
    assert len(set(seeds.values())) == len(builder.FAMILY_SETS)
    assert seeds["v5"] == (1 << 40) + 10000 * 32


def test_legacy_v5_solve_preserves_default_behavior():
    rng = np.random.default_rng(1099511947874)
    commands = builder.sample_commands("crouch", rng)
    task, _ = builder.compile_task("crouch", commands, rng, "virtual_palm")
    q_default, _, _ = builder.solve(task)
    q_legacy, _, _ = builder.solve(task, crouch_blend=False)
    q_blend, _, _ = builder.solve(task, crouch_blend=True)
    np.testing.assert_array_equal(q_default, q_legacy)
    assert not np.allclose(q_legacy, q_blend)
