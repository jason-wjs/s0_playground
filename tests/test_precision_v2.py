"""Fast, single-session Precision-Mini checks. No renders or sealed rollouts."""

import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig
from s0_bridge.agent_api.schema import Sparse5Frame
from s0_data.agent_synth.online import ObsFrameO, OnlineStartState
from s0_dev import precision_v2 as p
from web.session import WebSimSession

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
HASHES = {
    "dev": "148884dd3d52abfe1ba8214b0e13e6090a82208a42e0a17d8c1ce2252733f742",
    "sealed": "884fc6070eb039414521391548da430250e2c4d3a002f47f47af7a49b6fda9f8",
}


def test_frozen_manifest():
    dev, sealed = (p.build_cases(s) for s in HASHES)
    for cases, n in ((dev, 6), (sealed, 20)):
        split = cases[0].split
        assert Counter(c.family for c in cases) == dict.fromkeys(p.PRECISION_FAMILIES, n)
        assert p.manifest_sha256(cases) == p.manifest_sha256(p.build_cases(split)) == HASHES[split]
        for family in (p.STATIC, p.RESUME):
            assert sum(c.family == family and c.condition == p.LOADED for c in cases) == n // 2
        mirrors = [c for c in cases if c.family == p.MIRROR]
        for a, b in zip(mirrors[::2], mirrors[1::2]):
            assert a.pair_id == b.pair_id and a.setup == b.setup
            assert a.command["hands"] == b.command["hands"] == a.setup["hands"]
            assert a.command["base_move"]["target_xy"][1] == -b.command["base_move"]["target_xy"][1]
    assert len({c.case_id for c in dev + sealed}) == len({c.seed for c in dev + sealed}) == 156
    assert len({json.dumps(c.command, sort_keys=True) for c in dev + sealed}) == 156


def test_all_commands_compile_with_web_pocket():
    with WebSimSession(robot="unitree_g1_plus", hand_id="dex3_1", paused=True) as s:
        assert s.dex3_pocket
        nominal = OnlineStartState.from_nominal(s.robot, hand_spec=s.hand_spec)

        def check():
            for split in HASHES:
                cases = p.build_cases(split)
                for case in cases + p.m1_cases(cases):
                    for cmd in (case.setup, case.command):
                        if cmd:
                            s.compiler.compile(nominal, cmd)
                            _, traj, _ = s._compile(cmd)
                            assert np.isfinite(traj.sparse5_pos_W).all(), case.case_id

        s._call(check)


@pytest.mark.parametrize("feedback", ("b0", "b2"))
def test_feedback_is_local_to_probe(feedback):
    source = ROOT / "web/session.py"
    before = hashlib.sha256(source.read_bytes()).digest()
    governor = AgentCommandGovernor(GovernorConfig())
    pose = np.zeros((6, 7), dtype=np.float32)
    pose[:, 3] = 1
    governor.reset(pose, now_s=0)
    governor.step = Mock(wraps=governor.step)
    probe = p._PrecisionGovernorWrapper(governor, feedback, True)
    xy = np.array([0.1, 0])
    try:
        window = np.repeat(pose[None], governor.W + 1, axis=0)
        probe.ingest(Sparse5Frame(pose, 0, 1, future_keypoints=window), now_s=0)
        result = probe.step(xy, now_s=0.02)
        assert governor.step.call_args.args[0] is (xy if feedback == "b0" else None)
        assert governor.step.call_args.kwargs == {"now_s": 0.02}
        np.testing.assert_array_equal(probe.raw_ref_W[0], pose)
        np.testing.assert_array_equal(probe.governed_ref_W[0], result[0])
        assert (probe.lookahead_xy_mm[0] > 0) == (feedback == "b0")
        probe.step(xy, now_s=10)
        assert probe.timeout_tick == 2
        probe.reset(pose, now_s=11)
        assert probe.raw_ref_W == [] and probe.governed_ref_W == [] and probe.timeout_tick is None
    finally:
        probe.restore()
    assert hashlib.sha256(source.read_bytes()).digest() == before


def test_fixed_frame_translation_and_yaw():
    target = np.zeros((6, 7))
    target[:, 3] = 1
    target[2:4, 1] = [0.2, -0.2]
    actual = target.copy()
    actual[:, 0] += 0.06
    r = p._arrival(target, actual, [2, 3])
    assert r["world_palm_err_mm"] == pytest.approx(60)
    assert r["pelvis_local_palm_err_mm"] == pytest.approx(0)
    assert r["pelvis_trans_only_palm_err_mm"] == pytest.approx(0)
    frame = ObsFrameO(np.array([0.06, 0, 0]), np.pi / 2)
    actual[:, :3], actual[:, 3:] = frame.O_to_world_pose(target[:, :3], target[:, 3:])
    r = p._arrival(target, actual, [2, 3])
    assert r["world_palm_ori_deg"] == pytest.approx(90)
    assert r["world_pelvis_yaw_deg"] == pytest.approx(90)
    assert r["pelvis_trans_only_palm_err_mm"] > 200
    assert r["pelvis_local_palm_err_mm"] == pytest.approx(0)
    case = next(c for c in p.build_cases("dev") if c.family == p.INTERRUPT)
    cmd = p._completion(case.command, target, frame)
    wp = cmd["hands"]["left"]["waypoints"][0]
    np.testing.assert_allclose(frame.O_to_world_point(wp["pos"]), target[2, :3], atol=1e-9)
    np.testing.assert_allclose(frame.O_to_world_quat(wp["orientation"]), target[2, 3:], atol=1e-9)


def test_denominators_missing_and_mirror():
    ok = dict.fromkeys(p._REQUIRED, 1.0)
    ok.update(
        family=p.WALK, status="completed", world_palm_err_mm=15.0, world_palm_ori_deg=8.0, post_3s_palm_mm=2.0
    )
    failed = [
        {"family": p.WALK, "status": s, "arrived_15mm_8deg": True} for s in ("rejected", "fell", "non_finite")
    ]
    left = dict(
        ok, family=p.MIRROR, pair_id="a", measured_O={"left_palm": [0, 0.7, 1], "right_palm": [0, 0.4, 1]}
    )
    right = dict(left, measured_O={"left_palm": [0, -0.4, 1], "right_palm": [0.03, -0.7, 1]})
    summary = p.summarize([ok, *failed, left, right])
    walk = summary["per_family"][p.WALK]
    assert (
        walk["total"] == 4
        and walk["completed"] == walk["rejected"] == walk["fell"] == walk["non_finite"] == 1
    )
    assert walk["arrived_15mm_8deg_pct"] == walk["arrived_25mm_10deg_pct"] == 25
    assert summary["per_family"][p.MIRROR]["mirror_asymmetry_mm"] == pytest.approx(30)
    assert summary["post_loco_contact_group"]["arrived_15mm_8deg_pct"] == 62.5
    assert p.summarize(failed)["per_family"][p.WALK]["world_palm_p50_mm"] is None
    for key, value in (("world_palm_err_mm", np.nan), ("drift_foot_mm", None)):
        with pytest.raises(ValueError, match=key):
            p.summarize([{**ok, key: value}])


def test_m1_variants():
    suite = p.m1_cases(p.build_cases("dev"))
    assert len(suite) == 8
    assert [c.variant for c in suite[:5]] == [
        "rise_only",
        "step_back_only",
        "seq_rise_then_back",
        "simul_unload",
        "simul_load05kg",
    ]
    assert "base_move" not in suite[0].command and "pelvis_z" not in suite[1].command
    assert suite[2].command == suite[3].command == suite[4].command
    assert suite[3].seed == suite[4].seed and suite[4].condition == p.LOADED


def test_stance_slip_ignores_airborne_repositioning():
    # Foot starts grounded at x=0, lifts to z=0.20m, translates 200mm in air, lands stationary at x=0.20m,
    # then slides 7mm while grounded -> continuous stance slip must equal 7mm, NOT 207mm.
    poses = np.zeros((60, 6, 7), dtype=float)
    poses[:, :, 3] = 1.0
    poses[:, 4:6, 2] = 0.05  # both feet grounded initially
    # Right foot lifts (ticks 5..14), moves +0.20m in air, lands at tick 15..59, slides +0.007m at tick 25..59
    poses[5:15, 5, 2] = 0.20
    poses[10:15, 5, 0] = 0.20
    poses[15:, 5, 0] = 0.20
    poses[25:, 5, 0] = 0.207
    d = p._drift(poses, [2, 3])
    assert d["stance_foot_slip_xy_mm"] == pytest.approx(7.0, abs=1e-6)
    assert d["drift_foot_mm"] >= 200.0


@pytest.mark.skipif(not POLICY.exists(), reason="local G1+ ONNX bundle required")
def test_policy_smoke(monkeypatch):
    cases = p.build_cases("dev")
    with WebSimSession(robot="unitree_g1_plus", hand_id="dex3_1", policy_yaml=POLICY, paused=True) as s:
        tick = s._tick
        forces = []
        step = s.governor.step
        received_xy = []

        def observed_step(sim_pelvis_xy=None, *, now_s=None):
            received_xy.append(sim_pelvis_xy is not None)
            return step(sim_pelvis_xy, now_s=now_s)

        def observed_tick(window, settle=False):
            if not settle:
                forces.append(s.data.xfrc_applied[s.bids[2:4], :3].copy())
            tick(window, settle=settle)

        monkeypatch.setattr(s, "_tick", observed_tick)
        monkeypatch.setattr(s.governor, "step", observed_step)
        for mode in ("b0", "b2"):
            rows = []
            for family in p.PRECISION_FAMILIES:
                selected = [
                    next(
                        c
                        for c in cases
                        if c.family == family and (family not in (p.STATIC, p.RESUME) or c.condition == p.LOADED)
                    )
                ]
                if family == p.WRENCH:
                    # Also verify a bimanual wrench case splits total force evenly without doubling.
                    selected.append(next(c for c in cases if c.family == p.WRENCH and len(c.active) == 2))
                for case in selected:
                    forces.clear()
                    received_xy.clear()
                    row = s._call(partial(p._run_case, s, case, mode, True))
                    assert row["status"] == "completed", row
                    assert received_xy == [mode == "b0"] * (25 + row["total_ticks"])
                    assert {"requested", "compiled", "governed", "measured", "per_tick"} <= row["layers"].keys()
                    assert row["layers"]["per_tick"]["ticks"] == row["executed_ticks"]
                    assert row["executed_ticks"] / row["nominal_ticks"] == row["duration_stretch_ratio"]
                    start = row["total_ticks"] - case.post_ticks - case.wrench_ticks - row["executed_ticks"]
                    at = row["timepoints"]
                    assert row["requested_ticks"] == row["nominal_ticks"] - 1
                    assert at["deadline"]["tick"] == start + min(row["requested_ticks"], row["executed_ticks"])
                    assert at["post_1s"]["world_palm_err_mm"] == pytest.approx(row["post_1s_palm_mm"])
                    if family != p.WRENCH:
                        assert at["post_2s"]["tick"] == row["total_ticks"] - 50
                        assert at["post_3s"]["tick"] == row["total_ticks"]
                    assert not s.data.xfrc_applied.any()
                    if case.condition == p.LOADED:
                        # Total vertical load across active wrists must equal exactly 0.5 kg (-4.905 N).
                        total_z = np.array(forces)[:, np.array(case.active) - 2, 2].sum(axis=1)
                        np.testing.assert_allclose(total_z, -0.5 * 9.81, atol=1e-5)
                    if family == p.RESUME:
                        frame = ObsFrameO(*row["frame_O"])
                        palms = np.array([row["target_O"][k][:3] for k in ("left_palm", "right_palm")])
                        for label, index in (("1s", start + 49), ("2s", start + 99), ("final", row["total_ticks"] - 1)):
                            pose = p._measured(s, index)
                            err = p._mm(frame.world_to_O_point(pose[2:4, :3]) - palms)
                            pelvis = np.linalg.norm(frame.world_to_O_point(pose[0, :3]) - row["target_O"]["pelvis"][:3]) * 1000
                            assert row[f"resume_{label}_world_palm_mm"] == pytest.approx(err)
                            assert row[f"resume_{label}_world_pelvis_mm"] == pytest.approx(pelvis)
                            assert row[f"resume_{label}_ok"] == (max(err, pelvis) <= 25)
                        assert 0 <= row["resume_peak_torso_error_deg"] <= 180
                        p._validate(row)
                        with pytest.raises(ValueError, match="resume_2s_world_palm_mm"):
                            p._validate({**row, "resume_2s_world_palm_mm": np.nan})
                        with pytest.raises(ValueError, match="deadline.world_palm_err_mm"):
                            p._validate({**row, "timepoints": {**at, "deadline": {"tick": 1}}})
                    if family == p.WRENCH:
                        f_arr = np.array(forces)[:, :, :2].sum(axis=1)
                        active_mask = np.linalg.norm(f_arr, axis=1) > 1e-6
                        assert int(active_mask.sum()) == case.wrench_ticks
                        np.testing.assert_allclose(
                            f_arr[active_mask],
                            np.broadcast_to(case.wrench_xy_N, (case.wrench_ticks, 2)),
                            atol=1e-5,
                        )
                        assert not np.any(forces[-50:])
                        assert row["wrench_recovery_residual_mm"] == row["post_release_recovery_mm"]
                        assert row["wrench_stance_foot_slip_xy_mm"] >= 0.0
                    if family == p.INTERRUPT:
                        assert row["idle_ticks"] == 250
                        assert s.commands[0]["steps_executed"] == case.interrupt_ticks
                        assert row["target_O"]["pelvis"][:2] == pytest.approx(
                            case.command["base_move"]["target_xy"]
                        )
                    rows.append(row)
            json.dumps([rows, p.summarize(rows)], allow_nan=False)
        # Verify M1 offline IK reference comparison end-to-end on a crouch-resume case.
        m1_resume = next(c for c in p.m1_cases(cases) if c.variant == "simul_load05kg")
        received_xy.clear()
        m1_row = s._call(partial(p._run_case, s, m1_resume, "b2", True, True))
        assert received_xy and not any(received_xy)
        assert m1_row["status"] == "completed"
        assert m1_row["duration_stretch_ratio"] == pytest.approx(1.0)
        assert m1_row["offline_ik_comparison"]["status"] == "completed"
        assert m1_row["offline_ik_comparison"]["ik_projection_wrist_residual_mm"] >= 0.0
