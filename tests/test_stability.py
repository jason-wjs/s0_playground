"""Counterexamples for G1+ motion stability scoring and the MuJoCo recording path."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from s0_dev.precision_v2 import _session, run_precision
from s0_dev.stability import _episode, _payload, _prefix_ticks, _route_drift
from s0_dev.stability_cases import FAMILIES, TRANSFER, build_manifest
from s0_dev.stability_metrics import (
    dynamics, failures, load_limits, phase_metrics, slip_mm, tail_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
LIMITS = load_limits(ROOT / "docs/development/stability_limits.json")


def test_precision_does_not_label_flow_as_simulator_xy_feedback():
    for feedback, diagnose in (("b0", False), ("b2", True)):
        with pytest.raises(ValueError, match="B2"):
            run_precision(__file__, reference_mode="flow_odom", feedback=feedback, diagnose_m1=diagnose)


def test_geometry_pairing_and_no_shared_mutation():
    seeds = set()
    for name, count in (("smoke", 32), ("dev", 256), ("final", 960), ("transfer", 240),
                        ("final_v2", 960), ("transfer_v2", 240)):
        cases = build_manifest(name)
        assert len(cases) == len({r["case_id"] for r in cases}) == count
        current = {r["seed"] for r in cases}
        assert seeds.isdisjoint(current)
        seeds.update(current)
        for family in TRANSFER if name in {"transfer", "transfer_v2"} else FAMILIES:
            group = [r for r in cases if r["family"] == family]
            assert {r["load"] for r in group} == set(range(4))
            assert group[0]["stages"] == group[1]["stages"]
            assert group[0]["stages"][0] is not group[1]["stages"][0]
    onset = build_manifest("onset")
    assert len(onset) == len({r["case_id"] for r in onset}) == 256
    assert seeds.isdisjoint(r["seed"] for r in onset)
    trial = [r["stages"][0] for r in onset if r["seed"] == onset[0]["seed"]]
    assert len(trial) == 16 and all(t["command"] == trial[0]["command"] for t in trial)
    assert [t["pause_pct"] for t in trial[::4]] == [15, 35, 65, 85]
    assert _prefix_ticks(trial[0], 120) == round(50 * trial[0]["command"]["duration_s"] * .15)
    assert _prefix_ticks({}, 121) == 60
    handoff = build_manifest("handoff")
    assert len(handoff) == len({r["case_id"] for r in handoff}) == 96
    assert seeds.isdisjoint(r["seed"] for r in handoff)
    for immediate, delayed in zip(handoff[::8], handoff[4::8], strict=True):
        a, b = immediate["stages"], delayed["stages"]
        assert immediate["source_case"] == delayed["source_case"]
        assert immediate["seed"] == delayed["seed"] and a[0] == b[0] and a[2] == b[2]
        assert a[1]["hold_ticks"] == 0 and dict(a[1], hold_ticks=250) == b[1]
    returns = build_manifest("return")
    assert len(returns) == 48 and seeds.isdisjoint(r["seed"] for r in returns)
    assert all(r["stages"][-2]["hold_ticks"] == 250 and r["stages"][-1]["kind"] == "walk" for r in returns)


def test_route_drift_accumulates_in_the_original_frame():
    # Turn 90 degrees from north and walk one metre west. Neither a short
    # turn nor a subsequent stationary reach can reset the requested path.
    stages = [dict(command={"base_move": m}) for m in ({"turn_deg": 90}, {"target_xy": [1., 0.]})]
    stages.append(dict(command={"pelvis_z": .65}))
    frames = []
    for x, yaw in [(2., 170.), (1., -179.), (1.03, 180.), (1., 180.)]:
        a = np.radians(yaw) / 2.
        frames.append(dict(sparse5_meas_pos=np.array([[x, 3., .7]]),
                           sparse5_meas_quat=np.array([[np.cos(a), 0., 0., np.sin(a)]])))
    scores = [dict(scored_at=t) for t in (1, 2, 3)]
    _route_drift(frames, stages, dict(origin=[2., 3., .76], yaw=np.pi/2), scores)
    assert [s["route_xy_mm"] for s in scores] == pytest.approx([0., 0., 30.])
    assert [s["route_yaw_deg"] for s in scores] == pytest.approx([10., 1., 0.])


def test_duration_progress_and_invalid_thresholds(tmp_path):
    stage = dict(duration_ratio=1., progress=.92, base_mm=42., yaw_deg=2., torso_deg=2.,
                 has_palm_target=True, palm_mm=25., palm_deg=8.)
    row = dict.fromkeys(LIMITS, 0.)
    row.update(status="completed", stages=[stage], growing=False, collision_ms=0., collision_pct=0.,
               slip_mm=0., settle_s=.12, sat_ms=0.)
    assert not failures(row, LIMITS)
    assert failures({**row, "status":"rejected"}, LIMITS) == ["rejected"]
    assert failures({**row, "status":"missing_reference"}, LIMITS) == ["missing_reference"]
    for key, value, label in (("progress", .89, "base"), ("duration_ratio", 1.4, "timeout"),
                              ("torso_deg", 16, "torso"), ("base_mm", 51, "base"), ("palm_mm", 51, "reach")):
        assert failures({**row, "stages":[{**stage, key:value}]}, LIMITS) == [label]
    for key, value in (("collision_pct", 2.), ("sat_ms", 100.), ("slip_mm", 31.), ("settle_s", None)):
        assert failures({**row, key:value}, LIMITS)
    for limits in ({}, {**LIMITS, "jump_arm":float("inf")}, {**LIMITS, "jump_arm":0}):
        path = tmp_path / "limits.json"
        path.write_text(json.dumps({"thresholds":limits}))
        with pytest.raises(ValueError):
            load_limits(path)
    # Matching limits on both sides alone cannot certify a relaxed final comparison.
    path.write_text(json.dumps({"thresholds": {**LIMITS, "wrist_peak_mm": 250}}))
    assert load_limits(path, split="dev")["wrist_peak_mm"] == 250
    for split in ("final", "transfer", "final_v2", "transfer_v2"):
        with pytest.raises(ValueError, match="Changed acceptance thresholds"):
            load_limits(path, split=split)


def test_local_spike_sustained_oscillation_and_hold():
    t = np.arange(2500)/500
    qvel = np.zeros((len(t), 31))
    target = np.zeros((250, 29))
    sat = np.zeros_like(qvel, dtype=bool)

    def measure():
        return dynamics(target, qvel, sat, [str(i) for i in range(31)])

    qvel[:, 1] = 2*np.sin(2*np.pi*1.2*t)
    assert all(v <= LIMITS[k] for k, v in measure().items() if k in LIMITS)
    target[121, 16] = .65
    qvel[1200:1300, 16] = 2*np.sin(2*np.pi*13*t[1200:1300])
    qvel[:, 3] = 2.5*np.sin(2*np.pi*5*t)
    qvel[:, 30] = .25*np.sin(2*np.pi*14*t)
    sat[200:250, 5] = True
    sat[250:300, 6] = True
    stages = [dict(start=0, end=160, interrupt_tick=121, resume_tick=145), dict(start=160, end=200)]
    row = dynamics(target, qvel, sat, [str(i) for i in range(31)], stages=stages)
    assert row["rate200_joint"] == row["acc200_joint"] == "16"
    assert row["rate200_rad_s"] == pytest.approx(.65*50*np.sqrt(2/10))
    assert row["acc200_rad_s2"] > 100
    peaks = row["boundary_peaks"]
    assert [p["tick"] for p in peaks] == [121, 145, 160, 200]
    assert peaks[0]["jump_rad"] == .65 and peaks[0]["acc_joint"] == "16"
    assert peaks[1]["jump_rad"] == 0.
    assert row["sat_ms"] == 100.
    assert row["jump_arm"] > LIMITS["jump_arm"]
    assert row["hf200_arm"] > LIMITS["hf200_arm"]
    assert row["hf1s_neck"] > LIMITS["hf1s_neck"]
    assert row["mid1s_leg"] > LIMITS["mid1s_leg"]
    assert row["hf200_joint"] == "16" and abs(row["hf200_s"]-2.4) < .03
    qvel.fill(0.)
    qvel[:, 22] = .35*np.sin(2*np.pi*6*t)
    palms = np.zeros((50, 2, 7))
    palms[:, :, 3] = 1
    hold = tail_metrics(qvel[:, :29], palms)
    assert hold["tail_joint_rad_s"] > LIMITS["tail_joint_rad_s"]
    stages = [dict(kind="walk", end=240, interrupt_tick=65, resume_tick=115)]
    xyz = np.zeros((250, 6, 3))
    xyz[70:, 0, 0] = .25
    assert phase_metrics(stages, qvel, xyz)["pause_drift_mm"] == 250.


def test_short_liftoff_cannot_erase_slip():
    v = np.full((15, 2, 2), np.nan)
    v[:5, 0] = [.2, 0]
    v[7:12, 0] = [.2, 0]
    assert slip_mm(v) == pytest.approx(40.)


@pytest.fixture(scope="module")
def session():
    yaml = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
    if not yaml.is_file():
        pytest.skip("Needs the G1+ deployment bundle")
    with _session(dict(policy_yaml=yaml, robot="unitree_g1_plus", neck_mode="neutral_pd")) as s:
        yield s


def test_grasp_pocket_inertia_and_rollback(session):
    def probe():
        m, d = session.model, session.data
        bids = session.bids[2:4]
        qpos = d.qpos.copy()
        mass, first = m.body_mass.copy(), m.body_ipos.copy()
        inertia = m.body_inertia.copy()
        with pytest.raises(RuntimeError):
            with _payload(session, (.5, .5)):
                assert m.body_mass.sum() == pytest.approx(mass.sum()+1)
                for sign, bid in zip((-1, 1), bids, strict=True):
                    added = m.body_mass[bid]*m.body_ipos[bid] - mass[bid]*first[bid]
                    np.testing.assert_allclose(added, .5*np.array([.115, sign*.047, 0.]), atol=1e-9)
                    assert m.body_inertia[bid].sum() > inertia[bid].sum()
                assert np.isfinite(d.qacc).all()
                raise RuntimeError
        mj.mj_forward(m, d)
        for actual, expected in ((d.qpos, qpos), (m.body_mass, mass), (m.body_ipos, first), (m.body_inertia, inertia)):
            np.testing.assert_array_equal(actual, expected)
    session._call(probe)


def test_full_replay_and_no_ground_truth_xy(session, tmp_path, monkeypatch):
    seen = []
    step = session.governor.step

    def check(xy, *, now_s):
        seen.append(xy)
        return step(xy, now_s=now_s)

    monkeypatch.setattr(session.governor, "step", check)
    case = next(c for c in build_manifest("smoke") if c["family"] == "interrupt" and c["load"] == 1)
    original = session._call(lambda: _episode(session, case, tmp_path, None))
    assert original["status"] == "completed" and len(seen) > original["ticks"]
    assert all(x is None for x in seen)
    stage = original["stages"][0]
    walk = case["stages"][0]
    ticks = round(50 * walk["command"]["duration_s"]) + round(50 * walk["command"]["wait_s"])
    assert stage["requested_ticks"] == ticks
    assert stage["scored_at"] == ticks + walk["idle_ticks"] == stage["end"] - 1
    assert stage["duration_ratio"] == (ticks + 1) / ticks
    assert session._call(lambda: _episode(session, case, None, tmp_path)) == original
    assert session.governor.step is check
    heavy = {**case, "kg": [0., 1.]}
    assert session._call(lambda: _episode(session, heavy, None, tmp_path))["status"] == "missing_reference"
    case["stages"][0]["idle_ticks"] += 1
    missing = session._call(lambda: _episode(session, case, None, tmp_path))
    assert missing["status"] == "missing_reference"


@pytest.mark.parametrize(("passes", "rate", "gain"), [((7, 7, 7), .70, .10), ((8, 10, 10, 8), .90, .03)])
def test_family_mean_at_gain_boundary(passes, rate, gain):
    from s0_dev.stability_compare import meaningful, summarize

    # Vary family sizes to distinguish the equal-weight rate from the pooled rate.
    rows = [
        dict(family=family, load=0, status="completed", failed=[] if i % 10 < hits else ["base"])
        for family, hits in enumerate(passes)
        for i in range(20 if family == 1 else 10)
    ]
    smcr = summarize(rows)["smcr"]
    assert smcr == rate
    assert meaningful(smcr, gain, .01)["supported"]
    assert not meaningful(smcr, gain - .001, .01)["supported"]


def test_paired_interval_resamples_whole_geometry_and_checks_identity():
    from s0_dev.stability_compare import meaningful, paired

    a = [{"case_id": i, "case_sha256": str(i), "family": "reach", "seed": i//4, "failed": ["base"]}
         for i in range(8)]
    b = [{**r, "failed": []} for r in a[:4]] + a[4:]
    diff = paired(a, b)
    assert diff["geometries"] == 2 and diff["delta"] == .5 and diff["ci95"] == [0., 1.]
    assert not meaningful(.5, .5, 0)["supported"]
    assert meaningful(.68, .15, .04)["supported"]
    assert meaningful(.86, .06, .01)["supported"]
    assert not meaningful(.9, .029, .01)["supported"]
    with pytest.raises(ValueError, match="Unpaired"):
        paired(a, b[::-1])
    onset = [{**c, "case_sha256": c["case_id"], "failed": ["rejected"]} for c in build_manifest("onset")]
    ok = [{**c, "failed": [] if c["load"] == 0 else ["rejected"]} for c in onset]
    diff = paired(onset, ok)
    assert diff["geometries"] == 16 and diff["ci95"] == [.25, .25]


@pytest.mark.parametrize("split", ["final", "transfer", "final_v2", "transfer_v2"])
def test_acceptance_reader_rejects_fixed_inputs(tmp_path, split):
    from s0_dev.stability_cases import digest
    from s0_dev.stability_compare import read_run

    header = dict(schema="s0.stability.v5", reference="baseline", split=split,
                  manifest_sha256=digest([]), mode="fixed", feedback="b2")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(header, cases=[])))
    (tmp_path / "result.json").write_text(json.dumps(header))
    with pytest.raises(ValueError, match="end-to-end"):
        read_run(tmp_path)


def test_invalid_gain_and_fixed_tapes_after_early_exit(monkeypatch):
    from s0_dev import stability_compare as sc

    header = dict(schema="test", manifest_sha256="same", split="dev", mode="fixed", neck="neutral_pd",
                  feedback="b2", versions=[], limits=LIMITS, sources={}, onnx="policy", reference="baseline")
    a = dict(case_id="a", case_sha256="x", family="walk_stop", seed=1, load=0, status="error", failed=["error"])
    b = dict(a, status="completed", failed=[], reference_sha256="whole")
    monkeypatch.setattr(sc, "read_run", lambda path: (header, [a if path == "parent" else b]))
    result = sc.compare("parent", "candidate")
    assert result["paired"]["ci95"][0] == 1.
    assert not result["valid"] and not result["gain"]["supported"]
    stats = sc.summarize([a, b, dict(b, failed=["base"]), dict(b, failed=["jump_leg"]),
                          dict(b, failed=["reach", "slip"])])
    assert stats["completed"] == 4 and stats["passed"] == 1
    assert stats["dynamics_passed"] == stats["motion_passed"] == 2
    a.update(status="fell", failed=["fell"], reference_sha256="truncated")
    with pytest.raises(ValueError, match="fixed inputs"):
        sc.compare("parent", "candidate")
    a.update(reference_sha256="whole")
    assert sc.compare("parent", "candidate")["valid"]


def test_stationary_balance_is_bounded_and_preserves_targets(session):
    from s0_bridge.agent_api.motion_preview import G1PlusPreview
    from s0_data.agent_synth.online import quat_from_euler_xyz

    def probe():
        p = G1PlusPreview(session.model, session.bids, session.body.q, odometry=True)
        joints = session.data.qpos[session.body.q].copy()
        # The reference stays upright. Only encoder FK and the tilted IMU
        # attitude put the feet ahead of the pelvis along world +Y.
        attitude = quat_from_euler_xyz([0., -.16, np.pi/2])
        poses = np.repeat(session.sparse5_meas[None], 11, axis=0)
        initial = poses.copy()
        p.begin({"hands": {"left": {"home": True}}, "base_move": None, "ankles": None})
        first = p.condition(poses, joints, attitude, idle=False)
        np.testing.assert_array_equal(first, poses)
        np.testing.assert_allclose(p.balance_goal, [0., .015], atol=1.e-7)
        for _ in range(80):
            out = p.condition(poses, joints, attitude, idle=False)
        np.testing.assert_array_equal(poses, initial)
        np.testing.assert_allclose(out[:, 2:], poses[:, 2:], atol=1.e-6)
        np.testing.assert_allclose(out[:, :2, 1] - poses[:, :2, 1], .015, atol=2.e-5)
        np.testing.assert_allclose(out[:, :2, 0], poses[:, :2, 0], atol=1.e-6)
        held = p.condition(poses, joints, attitude, idle=True)
        np.testing.assert_allclose(held, out, atol=1.e-6)
        for wait in ({"gaze": {"yaw_deg": 10.}}, {"wait_s": .5, "torso_rpy_deg": None}):
            p.begin(wait)
            for _ in range(15):
                out = p.condition(poses, joints, attitude, idle=False)
            np.testing.assert_allclose(out, held, atol=1.e-6)
        # A fresh trajectory starts at the corrected pose. Check all future
        # samples to catch a second application across the command boundary.
        p.begin({"ankles": {"left": [{"pos": [.08, .12, .08]}]}, "recover": True})
        for _ in range(15):
            out = p.condition(held, joints, attitude, idle=False)
            np.testing.assert_allclose(out, held, atol=1.e-6)
        assert not p.balance_goal.any() and not p.balance.any()
        p.begin({"recover": True})
        for _ in range(60):
            out = p.condition(held, joints, attitude, idle=False)
        p.begin({"base_move": {"target_xy": [.5, 0.]}})
        start = p.condition(out, joints, attitude, idle=False)
        np.testing.assert_allclose(start, out, atol=1.e-6)
        assert np.linalg.norm(p.velocity) < 1.e-6
        p.reset()
        assert not p.balance_goal.any() and not p.balance.any()
        # In the same rotated heading the one-sided lean should also
        # centre laterally, within the same vector length and rate limits.
        attitude = quat_from_euler_xyz([.08, -.11, np.pi/2])
        p.begin({"recover": True})
        p.condition(poses, joints, attitude, idle=False)
        assert -.0101 < p.balance_goal[0] < -.004 and p.balance_goal[1] > .010
        assert np.linalg.norm(p.balance_goal) <= .0150001
        p.condition(poses, joints, attitude, idle=False)
        assert np.linalg.norm(p.balance) <= .0008501

    session._call(probe)


def test_paired_reach_pitch_uses_the_reference_and_leaves_the_feet_level(session):
    from s0_bridge.agent_api.motion_preview import G1PlusPreview
    from s0_bridge.runtime.math_utils import quat_mul

    def probe():
        p = G1PlusPreview(session.model, session.bids, session.body.q, odometry=True)
        joints = session.data.qpos[session.body.q].copy()
        window = np.repeat(session.sparse5_meas[None], 11, axis=0)
        attitude = window[0, 0, 3:]
        window[:, 0, 2] = .64
        window[:, 2:4, 2] = .82
        initial = window.copy()
        hands = {side: {"waypoints": [{"pos": [.36, y, .82], "orientation": "inward"}]}
                 for side, y in (("left", .2), ("right", -.2))}
        cmd = {"pelvis_z": .64, "hands": hands}
        p.begin(cmd)
        for _ in range(80):
            out = p.condition(window, joints, attitude, idle=False)
        np.testing.assert_array_equal(initial, window)
        np.testing.assert_array_equal(out[:, 4:], initial[:, 4:])
        assert .55 - 1.e-6 <= out[0, 0, 2] < .595
        half = np.deg2rad(-3.)
        expected = quat_mul(initial[:, 1:4, 3:], [np.cos(half), 0., np.sin(half), 0.])
        np.testing.assert_allclose(out[:, 1:4, 3:], expected, atol=1.e-6)
        p.begin({"wait_s": 1.})
        held = p.condition(window, joints, attitude, idle=True)
        np.testing.assert_allclose(held[:, 1:4, 3:], expected, atol=1.e-6)
        # During the retreat, low carried wrists must not keep the knees bent.
        # Keep the palms level and retain the correction across a pure wait.
        back = {"pelvis_z": .76, "base_move": {"target_xy": [-.2, 0.]}}
        p.begin(back, retreat_rise=.75, carry_release=1.)
        assert p.foot_gain == pytest.approx(.72)
        rise = window.copy()
        rise[:, 2:4, 2] = .76
        p.condition(rise, joints, attitude, idle=False)
        rise[:, 0, 2] = .76
        for _ in range(80):
            raised = p.condition(rise, joints, attitude, idle=False)
        np.testing.assert_allclose(raised[:, 2:4, 3:], rise[:, 2:4, 3:], atol=1.e-6)
        np.testing.assert_allclose(raised[:, 2:4, 2], .778, atol=1.e-5)
        p.begin({"wait_s": .5})
        np.testing.assert_allclose(p.condition(rise, joints, attitude, idle=True), raised, atol=1.e-5)
        p.begin(cmd)
        p.begin(dict(back, hands=hands), retreat_rise=.75)
        assert p.rise_z is None and p.rise_bias == 0. and p.foot_gain == .42
        tilted = {"waypoints": [{"pos": [.36, .2, .82], "orientation": "down"}]}
        for other in (dict(cmd, hands={"left": hands["left"]}), dict(cmd, hands=dict(hands, left=tilted)),
                      dict(cmd, ankles={"right": [{"pos": [.04, -.12, .08]}]})):
            p.reset()
            p.begin(other)
            assert not p.paired_reach and p.reach_pitch == 0.
        p.begin(cmd)
        window[:, 2, 2] = .45
        bypass = p.condition(window, joints, attitude, idle=False)
        np.testing.assert_array_equal(bypass[:, :, 3:], initial[:, :, 3:])
        p.reset()
        p.begin(cmd)
        window[:, 2:4, 2] = .90
        for _ in range(80):
            before = p.wrist_pitch
            high = p.condition(window, joints, attitude, idle=False)
            assert abs(p.wrist_pitch - before) <= .044 + 1.e-9
        np.testing.assert_allclose(high[:, 1, 3:], expected[:, 0], atol=1.e-6)
        half = np.deg2rad(-4.5)
        wrist = quat_mul(window[:, 2:4, 3:], [np.cos(half), 0., np.sin(half), 0.])
        np.testing.assert_allclose(high[:, 2:4, 3:], wrist, atol=1.e-6)
        p.reset()
        assert p.wrist_pitch == 0.
    session._call(probe)


def test_rising_carry_eases_only_the_body_across_a_large_crouch_gap():
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    p = G1PlusPreview(None, None, None, odometry=False)
    prev = np.zeros((11, 6, 7))
    prev[..., 3] = 1.
    prev[:, :2, 2] = .64
    window = prev.copy()
    window[:, :, 0] = -.05
    window[:, :2, 2] += .03
    p.begin({"pelvis_z": .64, "hands": {s: {"waypoints": [{"orientation": "inward"}]}
                                         for s in ("left", "right")}})
    p.previous = prev.copy()
    p.begin({"pelvis_z": .76, "base_move": {"target_xy": [-.15, 0.]}}, retreat_rise=.8, carry_release=1.)
    p.height = -.09
    eased = p._splice(window, False)
    p.previous = prev.copy()
    p.retreat_tick = 2
    normal = p._splice(window, False)
    np.testing.assert_array_equal(eased[:, 2:], normal[:, 2:])
    np.testing.assert_allclose(eased[:, :2, 0], .42 * normal[:, :2, 0])
    np.testing.assert_array_equal(window[-1], normal[-1])
    p.previous = prev.copy()
    p.retreat_tick, p.height = 0, -.04
    np.testing.assert_array_equal(p._splice(window, False), normal)


def test_idle_walk_settles_stance_without_overriding_explicit_feet(session):
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    def probe():
        p = G1PlusPreview(session.model, session.bids, session.body.q, odometry=True)
        joints = session.data.qpos[session.body.q].copy()
        attitude = session.sparse5_meas[0, 3:].copy()
        poses = np.repeat(session.sparse5_meas[None], 11, axis=0)
        poses[:, 4, 0] += .02
        poses[:, 5, 0] -= .02
        p.begin({"base_move": {"target_xy": [.46, -.03]}})
        p.condition(poses, joints, attitude, idle=False)
        for _ in range(60):
            out = p.condition(poses, joints, attitude, idle=True)
        assert p.landing is None and -.018 < p.stance[0, 0] < -.016
        np.testing.assert_allclose(p.stance.sum(axis=0), 0., atol=1.e-7)
        np.testing.assert_allclose(out[:, :4], poses[:, :4], atol=1.e-6)
        p.begin({"gaze": {"yaw_deg": 5.}})
        for _ in range(15):
            np.testing.assert_allclose(p.condition(poses, joints, attitude, idle=False), out, atol=1.e-6)
        p.begin({"base_move": {"footsteps": [{"side": "right", "xy": [.1, -.1]}]}})
        assert not p.stance.any()
        np.testing.assert_allclose(p.previous, out, atol=1.e-6)
        for _ in range(30):
            p.condition(out, joints, attitude, idle=True)
        assert not p.stance.any()
        # An interrupted explicit swing is still an explicit foot placement.
        swing = poses.copy()
        swing[:, 5, 0] += np.linspace(0., .12, 11)
        p.condition(swing, joints, attitude, idle=False)
        for _ in range(30):
            p.condition(poses, joints, attitude, idle=True)
        assert p.landing is not None and not p.stance.any()

        # A pure turn has an implicit zero translation and uses automatic steps.
        p.reset()
        p.begin({"base_move": {"turn_deg": 90.}})
        p.condition(poses, joints, attitude, idle=False)
        for _ in range(60):
            p.condition(poses, joints, attitude, idle=True)
        assert -.018 < p.stance[0, 0] < -.016

    session._call(probe)


def test_flow_landing_uses_received_preview_and_reset_clears_corrections(session):
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    def probe():
        controller = G1PlusPreview(session.model, session.bids, session.body.q, odometry=True)
        joints = session.data.qpos[session.body.q].copy()
        attitude = session.sparse5_meas[0, 3:].copy()
        poses = np.repeat(session.sparse5_meas[None], 11, axis=0)
        poses[:, 4, 2] = poses[0, 5, 2] + .06
        poses[:, 4, 0] += np.linspace(0., .13, 11)
        initial = poses.copy()
        controller.begin({"base_move": {"target_xy": [.5, 0.]}})
        controller.condition(poses, joints, attitude, idle=False)
        hold = np.repeat(poses[:1], 11, axis=0)
        for _ in range(25):
            out = controller.condition(hold, joints, attitude, idle=True)
        np.testing.assert_array_equal(poses, initial)
        np.testing.assert_array_equal(controller.landing[:, 4, :2], initial[:, 4, :2])
        assert out[0, 4, 2] == pytest.approx(out[0, 5, 2])
        assert poses[0, 4, 0] < out[0, 4, 0] <= poses[-1, 4, 0]
        # During a pause, correct the distance between the planted feet without
        # translating the stance or feeding the correction back into the landing.
        assert np.linalg.norm(controller.stance) > .001
        np.testing.assert_allclose(controller.stance.sum(axis=0), 0., atol=1.e-7)
        np.testing.assert_allclose(out[0, 4:, :2].mean(axis=0), controller.previous[0, 4:, :2].mean(axis=0), atol=1.e-6)
        np.testing.assert_allclose(np.linalg.norm(out[..., 3:], axis=-1), 1., atol=1e-6)
        # Only one unpadded frame is left. Splicing consumes the suffix on
        # this tick, but must not decay stance before the next one.
        short = poses.copy()
        short[1:] = short[-1]
        suffix = controller.condition(short, joints, attitude, idle=False)
        np.testing.assert_allclose(suffix[0], out[0], atol=1.e-6)
        assert controller.landing is None
        np.testing.assert_allclose(controller.previous[-1], short[-1], rtol=0, atol=1.e-12)
        controller.begin({"recover": True})
        assert controller.landing is None
        incoming = initial.copy()
        incoming[:, :, 0] -= .03
        controller.begin({"base_move": {"target_xy": [0., 0.], "turn_deg": 90}})
        controller.condition(incoming, joints, attitude, idle=False)
        np.testing.assert_array_equal(controller.start_xy, incoming[0, 0, :2])
        controller.velocity[:] = [.2, -.1]
        for _ in range(50):
            controller.condition(hold, joints, attitude, idle=True)
        assert np.linalg.norm(controller.velocity) < .0002
        hold[:, 0, 2] = .58
        controller.begin({"wait_s": .5})
        controller.condition(hold, joints, attitude, idle=False)
        assert controller.low
        controller.reset()
        assert controller.previous is None and controller.odom.previous is None
        assert not controller.velocity.any() and not controller.stance.any() and controller.height == 0.
    session._call(probe)


def test_flow_turn_eases_sway_in_heading_frame_and_preserves_endpoints(session):
    from s0_data.agent_synth.online import _yaw_from_quat_batch, compile_command

    start = session._call(session._start)
    cmd = {"base_move": {"target_xy": [.42, .06], "turn_deg": 18}, "duration_s": 2.6}
    original = compile_command(start, cmd)
    flow = compile_command(start, cmd, g1_plus_flow=True)
    np.testing.assert_allclose(flow.sparse5_pos_O[[0, -1]], original.sparse5_pos_O[[0, -1]], atol=1.e-6)
    delta = flow.sparse5_pos_O[:, 0, :2] - original.sparse5_pos_O[:, 0, :2]
    yaw = _yaw_from_quat_batch(original.sparse5_quat_O[:, 0])
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    assert np.abs(delta[:, 0]).max() > .001
    np.testing.assert_allclose((delta * forward).sum(axis=1), 0., atol=1.e-6)
    # A pitched toe has nonzero quaternion x/y even while yawing.
    def pitch(trajectory):
        return np.linalg.norm(trajectory.sparse5_quat_O[:, 4:, 1:3], axis=2).max()
    assert 0. < pitch(flow) < pitch(original)


def test_forward_support_keeps_short_staggered_and_tightly_timed_steps(session):
    from s0_data.agent_synth.online import compile_command

    start = session._call(session._start)
    cmd = {"base_move": {"target_xy": [.76, -.09], "turn_deg": -11}, "duration_s": 2.6}

    def first_leg(motion):
        z = motion.sparse5_pos_O[:, 4:6, 2]
        return np.argmin((z - z[0] > .02).argmax(axis=0))

    ref = compile_command(start, cmd)
    flow = compile_command(start, cmd, g1_plus_flow=True)
    assert first_leg(ref) == 1 and first_leg(flow) == 0
    assert flow.notes["num_footsteps"] == ref.notes["num_footsteps"] and not flow.notes["stretched"]
    np.testing.assert_allclose(flow.sparse5_pos_O[[0, -1]], ref.sparse5_pos_O[[0, -1]], atol=1.e-6)
    feet = flow.sparse5_pos_O[:, 4:6, :2]
    assert np.min(np.linalg.norm(feet[:, 0] - feet[:, 1], axis=1)) > .16
    short = dict(cmd, base_move={"target_xy": [.48, -.08]})
    assert first_leg(compile_command(start, short, g1_plus_flow=True)) == 1
    assert first_leg(compile_command(start, cmd, g1_plus_flow=True, auto_slow=False)) == 1
    assert first_leg(compile_command(start, cmd, g1_plus_flow=True, max_ankle_speed_mps=1.5)) == 1
    start.sparse5_pos_O[4, 0] += .07
    assert first_leg(compile_command(start, cmd, g1_plus_flow=True)) == 1


def test_forward_walk_shares_large_trailing_swing_only_with_time_to_stop():
    from s0_data.agent_synth.online import OnlineStartState, compile_command

    start = OnlineStartState.from_nominal("unitree_g1_plus")
    cmd = {"base_move": {"target_xy": [.55, .01], "turn_deg": -20}, "duration_s": 2.4}
    original = compile_command(start, cmd)
    planned = compile_command(start, cmd, g1_plus_flow=True)
    assert original.notes["num_footsteps"] == 3 and planned.notes["num_footsteps"] == 4
    assert len(planned.sparse5_pos_O) == len(original.sparse5_pos_O)
    np.testing.assert_allclose(planned.sparse5_pos_O[[0, -1]], original.sparse5_pos_O[[0, -1]], atol=1.e-6)
    np.testing.assert_allclose(planned.sparse5_quat_O[-1], original.sparse5_quat_O[-1], atol=1.e-6)
    for turn, steps in ((0, 3), (-20, 4), (20, 4)):
        for x in (.44, .48):
            arc = dict(cmd, base_move={"target_xy": [x, 0.], "turn_deg": turn})
            out = compile_command(start, arc, g1_plus_flow=True)
            assert out.notes["num_footsteps"] == steps and not out.notes["stretched"]
            np.testing.assert_allclose(out.sparse5_pos_O[-1, 0, :2], [x, 0.], atol=1.e-6)
    # Leftward travel leads with the left foot, shortening the right swing on a right turn.
    arc = dict(cmd, base_move={"target_xy": [.48, .08], "turn_deg": -20})
    assert compile_command(start, arc, g1_plus_flow=True).notes["num_footsteps"] == 3
    # The inside foot needs enough transfer time before adding a fourth step.
    inside = dict(cmd, base_move={"target_xy": [.51, .05], "turn_deg": -13})
    for duration, count in ((2.2, 3), (2.6, 4)):
        plan = compile_command(start, dict(inside, duration_s=duration), g1_plus_flow=True)
        assert plan.notes["num_footsteps"] == count and not plan.notes["stretched"]
    for command, options in ((dict(cmd, duration_s=1.9), {}), (cmd, {"auto_slow": False}),
                             (cmd, {"max_ankle_speed_mps": 2.5})):
        assert compile_command(start, command, g1_plus_flow=True, **options).notes["num_footsteps"] == 3
    start.sparse5_pos_O[4, 0] += .04  # Left foot already forward on a right turn.
    arc = dict(cmd, base_move={"target_xy": [.48, 0.], "turn_deg": -20})
    assert compile_command(start, arc, g1_plus_flow=True).notes["num_footsteps"] == 3


def test_timed_sidesteps_close_on_the_original_goal(session):
    from s0_data.agent_synth.online import compile_command

    start = session._call(session._start)
    for y, duration, count in [(.75, 2.5, 6), (-.75, 3.6, 10), (.384, 2.78, 6), (-.488, 3.05, 6)]:
        command = {"base_move": {"target_xy": [.025, y]}, "duration_s": duration}
        flow = compile_command(start, command, g1_plus_flow=True)
        assert flow.notes["num_footsteps"] == count and not flow.notes["stretched"]
        np.testing.assert_allclose(flow.sparse5_pos_O[-1, 0, :2], [.025, y], atol=1.e-6)
        feet = flow.sparse5_pos_O[:, 4:6]
        assert np.all(feet[:, 0, 1] > feet[:, 1, 1])
        lift = (feet[:, :, 2] - feet[0, :, 2] > .02).argmax(axis=0)
        assert np.argmin(lift) == int(y < 0)
        if abs(y) < .50:
            # In the last pair only the closing foot gets the extra lift.
            closing = int(y > 0)
            heights = feet[-(len(feet) // 3):, :, 2].max(axis=0) - feet[-1, :, 2]
            assert heights[closing] > .065 and heights[1 - closing] < .05
            assert flow.notes["max_ankle_speed_mps"] <= 3.201
    # The original planner is independent of the requested duration.
    assert compile_command(start, command).notes["num_footsteps"] == 4
    # Reserve 375 ms per swing before adding a third pair on short shifts.
    for y in (-.42, .42):
        quick = {"base_move": {"target_xy": [0., y]}, "duration_s": 1.9}
        flow = compile_command(start, quick, g1_plus_flow=True)
        assert flow.notes["num_footsteps"] == 4 and not flow.notes["stretched"]
        np.testing.assert_allclose(flow.sparse5_pos_O[-1, 0, :2], [0., y], atol=1.e-6)
    # Longer shifts still need the middle pair to avoid dragging the support foot.
    for y, duration, count in ((.5, 2.2, 4), (.5, 2.3, 6), (.5, 2.4, 6), (.59, 2.2, 6)):
        move = {"base_move": {"target_xy": [0., y]}, "duration_s": duration}
        out = compile_command(start, move, g1_plus_flow=True)
        assert out.notes["num_footsteps"] == count and not out.notes["stretched"]
    # At less than 320 ms per step there is no time for a higher closing swing.
    quick = {"base_move": {"target_xy": [0., .62]}, "duration_s": 1.9}
    flow = compile_command(start, quick, g1_plus_flow=True)
    assert flow.notes["num_footsteps"] == 6 and not flow.notes["stretched"]
    last = flow.sparse5_pos_O[-30:, 4:, 2]
    assert (last.max(axis=0) - last[-1]).max() < .05


def test_timed_two_hand_side_carry_preserves_wait_and_respects_explicit_timing(session):
    from s0_data.agent_synth.online import compile_command
    from s0_dev.precision_v2 import _hand

    start = session._call(session._start)
    hands = {s: _hand([.32, y, .14], frame="pelvis") for s, y in (("left", .17), ("right", -.17))}
    cmd = dict(base_move={"target_xy": [0., .98]}, hands=hands, duration_s=2.4, wait_s=.2)
    out = compile_command(start, cmd, g1_plus_flow=True)
    assert out.notes["side_carry"] and out.notes["stretched"]
    assert out.notes["motion_duration_s"] >= .98 / .40
    assert out.notes["requested_duration_s"] == 2.4 and out.notes["wait_s"] == .2
    np.testing.assert_allclose(out.sparse5_pos_O[-1, 0, :2], [0., .98], atol=1.e-6)
    assert "side_carry" not in compile_command(start, cmd).notes
    assert "side_carry" not in compile_command(start, dict(cmd, hands={"left": hands["left"]}), g1_plus_flow=True).notes
    slow = dict(cmd, duration_s=3.2)
    assert "side_carry" not in compile_command(start, slow, g1_plus_flow=True, auto_slow=False).notes
    hands["left"]["waypoints"][0]["t_frac"] = 1.
    assert "side_carry" not in compile_command(start, cmd, g1_plus_flow=True).notes


def test_side_carry_brakes_only_sway_past_the_goal_in_the_issued_heading():
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    p = G1PlusPreview(None, None, None, odometry=False)
    for sign in (1, -1):
        p.begin({"base_move": {"target_xy": [0., sign]}}, side_carry=True, yaw=np.pi / 2)
        p.start_xy = np.array([.4, -.7])
        window = np.zeros((11, 6, 7))
        window[:, :, :2] = p.start_xy
        travel = np.array([.9, .95, .99, 1., 1.03, 1.06, 1.04, 1.01, 1., 1., 1.])
        window[:, :4, 0] -= sign * travel[:, None]
        result = window.copy()
        p._brake_side(window, result, np.zeros(2))
        assert 1. < sign * (p.start_xy[0] - result[5, 0, 0]) <= 1.025
        np.testing.assert_allclose(result[travel <= 1.], window[travel <= 1.])
        np.testing.assert_allclose(result[:, 4:], window[:, 4:])
        np.testing.assert_allclose(result[:, :4], np.repeat(result[:, :1], 4, axis=1))
        late = window.copy()
        p._brake_side(window, late, np.array([-.05 * sign, 0.]))
        np.testing.assert_array_equal(late, window)
        # Leave enough weight transfer for the closing foot on short shifts.
        p.begin({"base_move": {"target_xy": [0., .5 * sign]}}, side_carry=True, yaw=np.pi / 2)
        p.start_xy = np.array([.4, -.7])
        short = window.copy()
        short[:, :4, 0] += .5 * sign
        kept = short.copy()
        p._brake_side(short, kept, np.zeros(2))
        np.testing.assert_array_equal(kept, short)
        p.begin({"wait_s": .2})
        assert p.side is None


def test_timed_sidesteps_keep_speed_limits_and_fixed_hand_paths(session):
    from s0_data.agent_synth.online import CommandRejectedError, Sparse5Command, compile_command
    from s0_dev.precision_v2 import _hand

    start = session._call(session._start)
    command = {"base_move": {"target_xy": [0., .75]}, "duration_s": 2.5, "wait_s": 1.5}
    assert compile_command(start, command, g1_plus_flow=True).notes["num_footsteps"] == 6
    strict = compile_command(start, dict(command, duration_s=1.85), g1_plus_flow=True, auto_slow=False)
    assert strict.notes["num_footsteps"] == 8 and not strict.notes["stretched"]
    # Advancing the intermediate steps used to put the right wrist out of reach.
    world = {"right": {"frame": "O", "waypoints": [{"pos": [.435, .60, .88], "orientation": "inward"}]}}
    fixed = {"base_move": {"target_xy": [0., .90]}, "duration_s": 2.6, "hands": world}
    assert compile_command(start, fixed, g1_plus_flow=True).notes["num_footsteps"] == 10
    # Grip only does not impose a world-frame path.
    grip = dict(command, hands={"left": {"grip": "power"}})
    assert compile_command(start, grip, g1_plus_flow=True).notes["num_footsteps"] == 6
    # A tight wrist speed limit stretches the motion, so recompute the step count.
    reach = dict(command, hands={"left": _hand([.32, .17, .14], frame="pelvis")})
    slow = compile_command(start, reach, g1_plus_flow=True, max_wrist_speed_mps=.80)
    assert slow.notes["stretched"] and slow.notes["num_footsteps"] == 8
    assert slow.notes["max_wrist_speed_mps"] <= .80
    np.testing.assert_allclose(slow.sparse5_pos_O[-1, 0, :2], [0., .75], atol=1.e-6)
    # With a tight base limit, adding steps after each stretch can exhaust the time budget.
    long = {"base_move": {"target_xy": [0., 1.8]}, "duration_s": 7.6}
    limited = compile_command(start, long, g1_plus_flow=True, max_base_speed_mps=.8)
    assert limited.notes["max_base_speed_mps"] <= .8 and not limited.notes["stretched"]
    np.testing.assert_allclose(limited.sparse5_pos_O[-1, 0, :2], [0., 1.8], atol=1.e-6)
    slow_feet = dict(command, duration_s=5.98, wait_s=4.)
    limited = compile_command(start, slow_feet, g1_plus_flow=True, max_ankle_speed_mps=.701)
    assert limited.notes["max_ankle_speed_mps"] <= .701 and not limited.notes["stretched"]
    np.testing.assert_allclose(limited.sparse5_pos_O[-1, 0, :2], [0., .75], atol=1.e-6)
    for duration in (0., float("inf"), float("nan")):
        with pytest.raises(CommandRejectedError, match="duration_s"):
            compile_command(start, Sparse5Command(duration_s=duration), g1_plus_flow=True)


def test_deep_reach_shares_pitch_without_moving_the_requested_poses(session):
    from s0_data.agent_synth.online import OnlineStartState, compile_command
    from s0_dev.stability_cases import _sequence

    start = session._call(session._start)
    cmd = dict(_sequence("crouch", 320201)[0]["command"], pelvis_z=.56, torso_rpy_deg=[0, 26, 0])
    plain = compile_command(start, cmd)
    flow = compile_command(start, cmd, g1_plus_flow=True)
    np.testing.assert_allclose(flow.sparse5_pos_O, plain.sparse5_pos_O, atol=1.e-6)
    np.testing.assert_allclose(flow.sparse5_quat_O[:, 1:], plain.sparse5_quat_O[:, 1:], atol=1.e-6)
    np.testing.assert_allclose(flow.sparse5_quat_O[0, 0], plain.sparse5_quat_O[0, 0], atol=1.e-6)
    assert np.isclose(flow.sparse5_quat_O[-1, 0, 2], np.sin(np.deg2rad(6.)), atol=1.e-6)
    low = OnlineStartState.from_world(
        session.robot, flow.sparse5_pos_W[-1], flow.sparse5_quat_W[-1], hand_spec=session.hand_spec
    )
    for recover in ({"recover": True}, {"arm_mode": "recover"}):
        up = compile_command(low, recover, g1_plus_flow=True)
        np.testing.assert_allclose(up.sparse5_quat_O[-1, :2, 1:3], 0., atol=1.e-6)
    # Two extended hands change the balance during the hold.
    both = {"left": _sequence("crouch", 320200)[0]["command"]["hands"]["left"], **cmd["hands"]}
    ankle = {"right": [{"pos": [.08, -.12, .08]}]}
    for keep in (dict(cmd, hands=both), dict(cmd, pelvis_z=.65), dict(cmd, ankles=ankle)):
        np.testing.assert_allclose(compile_command(start, keep, g1_plus_flow=True).sparse5_quat_O,
                                   compile_command(start, keep).sparse5_quat_O, atol=1.e-6)
    start.sparse5_pos_O[2, 0] += .35
    extended = compile_command(start, cmd, g1_plus_flow=True)
    np.testing.assert_allclose(extended.sparse5_quat_O[:, 0], plain.sparse5_quat_O[:, 0], atol=1.e-6)


def test_stationary_home_settles_implicit_feet_without_a_step(session):
    from s0_data.agent_synth.online import _yaw_from_quat_batch, compile_command, quat_from_euler_xyz

    start = session._call(session._start)
    feet = quat_from_euler_xyz(np.radians([[2., 4., 15.], [-1., -3., -10.]]))
    start.sparse5_quat_O[4:] = feet
    cmd = {"duration_s": 1.4, "hands": {"left": {"home": True, "grip": "open"}}}
    plain = compile_command(start, cmd)
    flow = compile_command(start, cmd, g1_plus_flow=True)
    np.testing.assert_allclose(flow.sparse5_pos_O, plain.sparse5_pos_O)
    np.testing.assert_allclose(flow.sparse5_quat_O[:, :4], plain.sparse5_quat_O[:, :4])
    np.testing.assert_allclose(plain.sparse5_quat_O[-1, 4:], feet, atol=1.e-6)
    np.testing.assert_allclose(flow.sparse5_quat_O[0, 4:], feet, atol=1.e-6)
    end = flow.sparse5_quat_O[-1, 4:]
    np.testing.assert_allclose(end[:, 1:3], 0., atol=1.e-6)
    np.testing.assert_allclose(_yaw_from_quat_batch(end), _yaw_from_quat_batch(feet), atol=1.e-6)
    hold = compile_command(start, {"wait_s": .5}, g1_plus_flow=True)
    np.testing.assert_allclose(hold.sparse5_quat_O[-1, 4:], feet, atol=1.e-6)
    start.sparse5_pos_O[4, 2] += .08
    raised = compile_command(start, cmd, g1_plus_flow=True)
    np.testing.assert_allclose(raised.sparse5_quat_O[-1, 4], feet[0], atol=1.e-6)


def test_high_carry_crouch_brakes_early_without_buying_time(session):
    from s0_data.agent_synth.online import compile_command

    start = session._call(session._start)
    hands = {s: {"waypoints": [{"pos": [.36, y, .84], "orientation": "inward"}]}
             for s, y in (("left", .2), ("right", -.2))}
    cmd = dict(pelvis_z=.65, torso_rpy_deg=[0, 24, 0], hands=hands, duration_s=1.5, wait_s=.2)
    original = compile_command(start, cmd, g1_plus_flow=True, auto_slow=False)
    early = compile_command(start, cmd, g1_plus_flow=True)
    assert early.sparse5_pos_O[37, 0, 2] < original.sparse5_pos_O[37, 0, 2] - .01
    assert len(early.sparse5_pos_O) == len(original.sparse5_pos_O) == 86
    for field in ("sparse5_pos_O", "sparse5_quat_O"):
        np.testing.assert_allclose(getattr(early, field)[[0, 75, -1]], getattr(original, field)[[0, 75, -1]], atol=1.e-6)
    # An advance must not force a stretch or override explicit timing.
    limit = original.notes["max_base_speed_mps"] * 1.001
    assert early.notes["max_base_speed_mps"] > limit
    limited = compile_command(start, cmd, g1_plus_flow=True, max_base_speed_mps=limit)
    longer = compile_command(start, {**cmd, "wait_s": .4}, g1_plus_flow=True)
    np.testing.assert_array_equal(longer.sparse5_pos_O[:76], original.sparse5_pos_O[:76])
    hands["left"]["waypoints"][0]["t_frac"] = 1.
    timed = compile_command(start, cmd, g1_plus_flow=True)
    for same in (limited, timed):
        np.testing.assert_array_equal(same.sparse5_pos_O, original.sparse5_pos_O)


def test_rising_retreat_respects_goals_and_explicit_steps(session):
    from s0_data.agent_synth.online import OnlineStartState, compile_command

    level = compile_command(session._call(session._start), {"torso_rpy_deg": [0, 3, 0], "duration_s": 1.})
    upright = OnlineStartState.from_world(
        session.robot, level.sparse5_pos_W[-1], level.sparse5_quat_W[-1], hand_spec=session.hand_spec
    )
    setup = compile_command(upright, {"pelvis_z": .67, "torso_rpy_deg": [0, 25, 0], "duration_s": 1.5})
    low = OnlineStartState.from_world(
        upright.robot, setup.sparse5_pos_W[-1], setup.sparse5_quat_W[-1], hand_spec=session.hand_spec
    )
    cmd = dict(duration_s=.8, pelvis_z=.76, torso_rpy_deg=[0, 5, 0], base_move={"target_xy": [-.21, .02]})
    ref = compile_command(low, cmd)
    motion = compile_command(low, cmd, g1_plus_flow=True)
    assert motion.notes["retreat_rise"] > .9 and motion.notes["num_footsteps"] == 2
    assert "retreat_rise" not in ref.notes
    np.testing.assert_allclose(motion.sparse5_pos_W[[0, -1]], ref.sparse5_pos_W[[0, -1]], atol=1.e-6)
    assert "retreat_rise" not in compile_command(upright, cmd, g1_plus_flow=True).notes
    shallow_lean = compile_command(upright, {"pelvis_z": .64, "torso_rpy_deg": [0, 11, 0], "duration_s": 1.5})
    crouch = OnlineStartState.from_world(
        upright.robot, shallow_lean.sparse5_pos_W[-1], shallow_lean.sparse5_quat_W[-1], hand_spec=session.hand_spec
    )
    crouch.sparse5_pos_O[2:4, 2] = .80
    crouch.sparse5_pos_W, crouch.sparse5_quat_W = crouch.obs_frame.O_to_world_pose(
        crouch.sparse5_pos_O, crouch.sparse5_quat_O
    )
    carry = dict(cmd, duration_s=1.1)
    retreat = compile_command(crouch, carry, g1_plus_flow=True)
    assert retreat.notes["retreat_rise"] == pytest.approx(.75)
    assert retreat.notes["carry_release"] == 0.
    assert retreat.notes["num_footsteps"] == 2
    quick = compile_command(crouch, dict(carry, duration_s=.8), g1_plus_flow=True)
    assert quick.notes["carry_release"] == pytest.approx(1.)
    short = dict(carry, duration_s=.9, base_move={"target_xy": [-.12, 0.]})
    lifted = compile_command(crouch, short, g1_plus_flow=True)
    original = compile_command(crouch, short)
    assert lifted.notes["carry_release"] == pytest.approx(.5)
    assert lifted.notes["max_ankle_speed_mps"] <= 3.201
    assert np.ptp(lifted.sparse5_pos_O[:, 4:, 2], axis=0).min() > .05
    np.testing.assert_allclose(lifted.sparse5_pos_O[[0, -1]], original.sparse5_pos_O[[0, -1]], atol=1.e-6)
    assert not lifted.notes["stretched"]
    fast = compile_command(crouch, dict(short, duration_s=.52), g1_plus_flow=True)
    assert fast.notes["stretched"] and fast.notes["motion_duration_s"] >= .68
    assert fast.notes["max_ankle_speed_mps"] <= 3.201
    np.testing.assert_allclose(fast.sparse5_pos_O[-1], lifted.sparse5_pos_O[-1], atol=1.e-6)
    tiny = dict(short, base_move={"target_xy": [-.09, 0.]})
    assert "carry_release" not in compile_command(crouch, tiny, g1_plus_flow=True).notes
    strict = compile_command(crouch, carry, g1_plus_flow=True, auto_slow=False)
    limited = compile_command(crouch, carry, g1_plus_flow=True, max_ankle_speed_mps=2.5)
    assert strict.notes.get("retreat_rise", 0.) < .5
    assert "carry_release" not in strict.notes and "carry_release" not in limited.notes
    np.testing.assert_array_equal(limited.sparse5_pos_O, strict.sparse5_pos_O)
    lean_back = dict(cmd, torso_rpy_deg=[0, -12, 0])
    assert "retreat_rise" not in compile_command(upright, lean_back, g1_plus_flow=True).notes
    for move in ({"target_xy": [-.18, -.05]}, {"target_xy": [-.18, 0.], "turn_deg": -9.}):
        diagonal = compile_command(low, dict(cmd, base_move=move), g1_plus_flow=True)
        assert diagonal.sparse5_pos_O[10, 5, 2] > diagonal.sparse5_pos_O[10, 4, 2]
    # Force a stretch beyond the rapid transfer interval and check the speed guard.
    slow = compile_command(low, cmd, g1_plus_flow=True, max_ankle_speed_mps=.60)
    assert slow.notes["stretched"] and slow.notes["motion_duration_s"] >= 1.35
    assert "retreat_rise" not in slow.notes and slow.notes["max_ankle_speed_mps"] <= .601
    explicit = dict(cmd, base_move={"footsteps": [{"side": "right", "xy": [-.15, -.12]}]})
    direct = compile_command(low, explicit, g1_plus_flow=True)
    assert "retreat_rise" not in direct.notes
    np.testing.assert_array_equal(direct.sparse5_pos_O, compile_command(low, explicit).sparse5_pos_O)


def test_retreat_lead_is_local_to_future_samples():
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    p = G1PlusPreview(None, None, None, odometry=False)
    p.begin({"base_move": {"target_xy": [-.20, .0]}}, retreat_rise=1., yaw=np.pi/2)
    p.start_xy = np.array([1., 2.])
    p.retreat_tick = 20
    w = np.zeros((11, 6, 7))
    w[..., 3] = w[..., 6] = np.sqrt(.5)
    w[:, :, :2] = p.start_xy
    w[:, :, 1] -= np.linspace(.035, .15, 11)[:, None]
    w[:, 4, 1] -= .06
    out = w.copy()
    p._lead_retreat(w, out, False)
    np.testing.assert_array_equal(w[0], out[0])
    np.testing.assert_allclose(out[..., 0], w[..., 0])
    np.testing.assert_allclose(out[:, 2:4] - out[:, :1], w[:, 2:4] - w[:, :1])
    assert out[-1, 0, 1] < w[-1, 0, 1]
    assert np.max(np.abs(out - w)) <= .070001
    # One foot at its goal, the other foot closing from a split stance.
    w[:, 4, 1] = 1.8
    w[:, 5, 1] = np.linspace(2., 1.8, 11)
    out = w.copy()
    p._lead_retreat(w, out, False)
    np.testing.assert_array_equal(w[:, 4], out[:, 4])
    assert (out[:, 5, 1] <= w[:, 5, 1]).all() and out[5, 5, 1] < w[5, 5, 1]
    # A moving landing plan must not receive a new push during a pause.
    out = w.copy()
    p._lead_retreat(w, out, True)
    np.testing.assert_array_equal(out, w)
    assert p.retreat_tick == 22 and not p.retreat_rise
    p.begin({"base_move": {"target_xy": [-.2, .02]}}, retreat_rise=1., yaw=np.pi/4)
    p.retreat_tick = 20
    p.start_xy = np.array([1., 2.])
    w[..., :2] = p.start_xy + np.linspace(0., 1., 11)[:, None, None] * p.retreat_xy
    out = w.copy()
    p._lead_retreat(w, out, False)
    assert np.max(np.linalg.norm(out[..., :2] - w[..., :2], axis=2)) == pytest.approx(.07)
    np.testing.assert_allclose(out[-1, 0, :2] - w[-1, 0, :2], p.retreat_xy * p.lead_limit)
    p.begin({})
    assert not p.retreat_rise


def test_pause_just_before_liftoff_and_short_repeated_interrupts():
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    preview = G1PlusPreview(None, None, None, odometry=False)
    window = np.zeros((11, 6, 7))
    window[:, :, 3] = 1.
    window[:, 4, 0] = np.linspace(0, .25, 11)
    window[6:, 4, 2] = np.linspace(.001, .06, 5)
    window[1:, 4, 3:] = [np.cos(.14), 0., np.sin(.14), 0.]
    window[2::2, 4, 3:] *= -1
    hold = np.repeat(window[:1], 11, axis=0)
    preview.condition(window, None, None, idle=False)
    preview.condition(hold, None, None, idle=True)
    first = preview.landing
    assert first[:, 4:, 2].min() >= 0.
    assert first[-1, 4, 2] == 0 and abs(first[-1, 4, 3]) == pytest.approx(1.)
    resumed = preview.condition(window, None, None, idle=False)
    assert resumed[0, 4, 0] < .08
    assert np.isfinite(resumed).all()
    preview.condition(hold, None, None, idle=True)
    assert preview.landing is not first
    for _ in range(14):
        out = preview.condition(hold, None, None, idle=True)
    np.testing.assert_allclose(out[0, 4, 2], 0., atol=1.e-6)
    preview.begin({"wait_s": .5})
    assert preview.landing is None


def test_flow_replay_and_governor_without_world_position(tmp_path, monkeypatch):
    yaml = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
    if not yaml.is_file():
        pytest.skip("Needs the G1+ deployment bundle")
    case = next(c for c in build_manifest("smoke") if c["family"] == "interrupt" and c["load"] == 0)
    options = dict(policy_yaml=yaml, robot="unitree_g1_plus", neck_mode="neutral_pd")
    with _session(dict(**options, reference_mode="flow_odom")) as s:
        step = s.governor.step
        calls = []

        def check(xy, *, now_s):
            calls.append(xy)
            win = step(xy, now_s=now_s)
            assert np.linalg.norm(np.diff(win[:, :, :3], axis=0), axis=-1).max() < .05001
            return win

        monkeypatch.setattr(s.governor, "step", check)
        original = s._call(lambda: _episode(s, case, tmp_path, None))
        assert original["status"] == "completed"
        assert s.compiler.g1_plus_flow and len(calls) == original["ticks"] + 25
        assert all(x is None for x in calls)
    with _session(options) as baseline:
        assert not baseline.compiler.g1_plus_flow and baseline.preview is None
        replay = baseline._call(lambda: _episode(baseline, case, None, tmp_path))
        assert replay == original


def test_palm_feedback_is_bounded_phase_gated_and_freezes_on_idle(session):
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    def probe():
        p = G1PlusPreview(
            session.model, session.bids, session.body.q,
            odometry=True, palm_feedback=True, palm_offsets=session._offsets,
        )
        joints = session.data.qpos[session.body.q].copy()
        poses = np.repeat(session.sparse5_meas[None], 11, axis=0)
        attitude = poses[0, 0, 3:].copy()
        # Shift left wrist reference +40 mm forward to create a persistent palm residual.
        shifted = poses.copy()
        shifted[:, 2, 0] += 0.04
        cmd = {"hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.35, 0.2, 0.85]}]}}}
        p.begin(cmd)
        first = p.condition(shifted, joints, attitude, idle=False)
        np.testing.assert_allclose(p.palm_corr, 0.0, atol=1e-9)
        prev_corr = p.palm_corr.copy()
        for _ in range(80):
            out = p.condition(shifted, joints, attitude, idle=False)
            step = np.linalg.norm(p.palm_corr[0] - prev_corr[0])
            assert step <= 0.0018 + 1e-9
            prev_corr = p.palm_corr.copy()
        # Bounded at 36 mm, right inactive hand stays untouched, and idle freezes correction.
        assert 0.025 < np.linalg.norm(p.palm_corr[0]) <= 0.036 + 1e-9
        assert np.linalg.norm(p.palm_rot_corr[0]) <= 0.14 + 1e-9
        np.testing.assert_allclose(p.palm_corr[1], 0.0, atol=1e-9)
        np.testing.assert_allclose(out[:, 3, :3], shifted[:, 3, :3], atol=1e-6)
        frozen = p.palm_corr.copy()
        frozen_rot = p.palm_rot_corr.copy()
        for _ in range(20):
            p.condition(shifted, joints, attitude, idle=True)
        np.testing.assert_allclose(p.palm_corr, frozen, atol=1e-9)
        np.testing.assert_allclose(p.palm_rot_corr, frozen_rot, atol=1e-9)
        # During a fast walk, base speed phase gate suppresses palm feedback.
        p.reset()
        p.begin({"base_move": {"target_xy": [0.6, 0.0]}, **cmd})
        for step_i in range(11):
            moving = shifted.copy()
            moving[:, 0, 0] += 0.01 * step_i + np.linspace(0.0, 0.10, 11)  # 0.5 m/s > 0.30 m/s
            p.condition(moving, joints, attitude, idle=False)
        np.testing.assert_allclose(p.palm_corr, 0.0, atol=1e-9)
        np.testing.assert_allclose(p.palm_rot_corr, 0.0, atol=1e-9)
        # deep_low activates only on stationary crouch + low active palm, never on forward lean or paired_reach.
        p.begin({"pelvis_z": 0.58, "hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.28, 0.20, 0.45]}]}}})
        assert p.deep_low is True
        p.begin({"pelvis_z": 0.68, "hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.32, 0.20, 0.60]}]}}})
        assert p.deep_low is False
        p.begin({
            "pelvis_z": 0.60,
            "hands": {
                "left": {"frame": "O", "waypoints": [{"pos": [0.30, 0.20, 0.55], "orientation": "inward"}]},
                "right": {"frame": "O", "waypoints": [{"pos": [0.30, -0.20, 0.55], "orientation": "inward"}]},
            },
        })
        assert p.paired_reach is True and p.deep_low is False

    session._call(probe)


def test_op_smcr15_sustained_window_and_failed_low_denominator():
    from s0_dev.stability_compare import summarize_op

    # Case 0: passes deadline <= 15mm but spikes to 19mm inside wait window -> must fail sustained Op-SMCR@15.
    # Case 1: passes both deadline and wait window -> passes.
    # Case 2: fell before finishing a low stage -> its low stage must remain in denominator as failed.
    cases = [
        {"case_id": "a0", "stages": [{"kind": "low"}]},
        {"case_id": "a1", "stages": [{"kind": "low"}]},
        {"case_id": "a2", "stages": [{"kind": "low"}]},
    ]
    rows = [
        {
            "case_id": "a0", "family": "low_reach", "status": "completed", "failed": [],
            "stages": [{
                "kind": "low", "has_palm_target": True, "progress": 0.98,
                "base_mm": 12.0, "yaw_deg": 2.0, "torso_deg": 3.0,
                "palm_mm": 11.0, "palm_deg": 3.0,
                "palm_wait_max_mm": 19.0, "palm_wait_max_deg": 4.0,
            }],
        },
        {
            "case_id": "a1", "family": "low_reach", "status": "completed", "failed": [],
            "stages": [{
                "kind": "low", "has_palm_target": True, "progress": 0.99,
                "base_mm": 10.0, "yaw_deg": 1.0, "torso_deg": 2.0,
                "palm_mm": 10.0, "palm_deg": 3.0,
                "palm_wait_max_mm": 12.0, "palm_wait_max_deg": 4.0,
            }],
        },
        {"case_id": "a2", "family": "low_reach", "status": "fell", "failed": ["fell"], "stages": []},
    ]
    op = summarize_op(rows, cases)
    assert op["sustained_available"] is True
    assert op["op_smcr15_deadline_passed"] == 2
    assert op["op_smcr15_passed"] == 1
    assert op["low_stages"] == 3 and op["low_failed"] == 2

    # P1-2: Missing wait fields must NEVER pass sustained Op-SMCR@15.
    legacy_row = {
        "family": "low_reach", "status": "completed", "failed": [],
        "stages": [{
            "kind": "low", "has_palm_target": True, "progress": 0.99,
            "base_mm": 10.0, "yaw_deg": 1.0, "torso_deg": 2.0,
            "palm_mm": 8.0, "palm_deg": 2.0, "duration_ratio": 1.0,
        }],
    }
    leg_op = summarize_op([legacy_row], [{"stages": [{"kind": "low"}]}])
    assert leg_op["sustained_available"] is False
    assert leg_op["op_smcr15_deadline_passed"] == 1
    assert leg_op["op_smcr15_passed"] == 0

    # P2-5: Low stage exceeding duration_ratio > 1.10 counts as low failure, and incomplete rows require cases.
    slow_row = {
        "family": "low_reach", "status": "completed", "failed": ["timeout"],
        "stages": [{
            "kind": "low", "has_palm_target": True, "progress": 0.99,
            "base_mm": 8.0, "yaw_deg": 1.0, "torso_deg": 1.0,
            "palm_mm": 8.0, "palm_deg": 2.0,
            "palm_wait_max_mm": 9.0, "palm_wait_max_deg": 2.0,
            "duration_ratio": 1.21,
        }],
    }
    assert summarize_op([slow_row], [{"stages": [{"kind": "low"}]}])["low_failed"] == 1
    incomp_op = summarize_op([rows[2]], None)
    assert incomp_op["low_stages"] is None and incomp_op["low_failed"] is None and incomp_op["low_fail_rate"] is None

    # P2-4: Simultaneous larger hip jump must not hide arm boundary jump; legacy peak without arm_jump_rad -> None.
    arm_row = {
        "family": "low_reach", "status": "completed", "failed": [],
        "stages": [],
        "boundary_peaks": [{"tick": 50, "jump_rad": 0.15, "jump_joint": "left_hip_pitch_joint",
                            "arm_jump_rad": 0.14, "arm_jump_joint": "left_shoulder_pitch_joint"}],
    }
    assert summarize_op([arm_row])["boundary_arm_jump_max"] == pytest.approx(0.14)
    legacy_peak_row = {
        "family": "low_reach", "status": "completed", "failed": [],
        "stages": [],
        "boundary_peaks": [{"tick": 50, "jump_rad": 0.15, "jump_joint": "left_hip_pitch_joint"}],
    }
    assert summarize_op([legacy_peak_row])["boundary_arm_jump_max"] is None
    # P2-1: No eligible reach stages (e.g. handoff/return) -> sustained_available must be False.
    assert summarize_op([arm_row])["sustained_available"] is False
    # P2-2: Equal-length reversed cases must fail row-to-case identity matching -> low metrics unavailable.
    c0 = {"case_id": "c0", "stages": [{"kind": "low"}]}
    c1 = {"case_id": "c1", "stages": [{"kind": "walk"}]}
    r0 = {"case_id": "c0", "family": "low_reach", "status": "fell", "failed": ["fell"], "stages": []}
    r1 = {"case_id": "c1", "family": "walk_stop", "status": "completed", "failed": [], "stages": [{"kind": "walk"}]}
    assert summarize_op([r0, r1], [c0, c1])["low_failed"] == 1
    rev_op = summarize_op([r0, r1], [c1, c0])
    assert rev_op["low_stages"] is None and rev_op["low_failed"] is None
    # Missing case_id with conflicting digest OR completely unverifiable incomplete rows -> None.
    no_id_case = {"stages": [{"kind": "low"}]}
    r_bad_sha = {"case_sha256": "deadbeef", "family": "low_reach", "status": "fell", "failed": ["fell"], "stages": []}
    assert summarize_op([r_bad_sha], [no_id_case])["low_failed"] is None
    r_unverifiable = {"family": "low_reach", "status": "fell", "failed": ["fell"], "stages": []}
    assert summarize_op([r_unverifiable], [no_id_case])["low_failed"] is None


def _standalone_g1_plus_preview(palm_feedback=True):
    from s0_assets.registry import get_robot_spec
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    spec = get_robot_spec("unitree_g1_plus")
    mjcf = (spec.root_dir / spec.mjcf_source).resolve()
    model = mj.MjModel.from_xml_path(str(mjcf))
    data = mj.MjData(model)
    q_idx = np.array([model.jnt_qposadr[model.joint(n).id] for n in spec.joint_names], dtype=int)
    data.qpos[:3] = spec.init_pos
    data.qpos[3:7] = [1., 0., 0., 0.]
    data.qpos[q_idx] = spec.default_joint_pos_list()
    mj.mj_forward(model, data)
    bids = np.array([model.body(n).id for n in spec.sparse5_bodies], dtype=int)
    poses = np.column_stack((data.xpos[bids], data.xquat[bids]))
    offsets = [(np.array([0.115, 0.047, 0.0]), np.array([1., 0., 0., 0.])),
               (np.array([0.115, -0.047, 0.0]), np.array([1., 0., 0., 0.]))]
    p = G1PlusPreview(model, bids, q_idx, odometry=True, palm_feedback=palm_feedback, palm_offsets=offsets)
    return p, np.repeat(poses[None], 11, axis=0), data.qpos[q_idx].copy(), poses[0, 3:].copy()


def test_palm_feedback_translation_invariance_handoff_resume_and_so3():
    from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig, Sparse5Frame
    from s0_bridge.runtime.math_utils import quat_mul, quat_to_mat
    from s0_data.agent_synth.online import quat_from_euler_xyz

    # P1-1: Cross-command 50 mm world-XY translation must NOT leak into palm feedback,
    # spliced preview, OR post-governor policy window.
    p1, poses, joints, att = _standalone_g1_plus_preview(palm_feedback=True)
    p2, _, _, _ = _standalone_g1_plus_preview(palm_feedback=True)
    cmd = {"hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.35, 0.20, 0.85]}]}}}
    outs, govs = [], []
    for p, shift in ((p1, 0.0), (p2, 0.05)):
        gov = AgentCommandGovernor(GovernorConfig(window_steps=10, control_dt=0.02))
        gov.reset(poses[0], now_s=0.0)
        t = 0.02
        p.begin(cmd)
        for _ in range(3):
            w = p.condition(poses, joints, att, idle=False)
            gov.ingest(Sparse5Frame(keypoints=w[0], future_keypoints=w), now_s=t)
            gov.step(None, now_s=t)
            t += 0.02
        shifted = poses.copy()
        shifted[:, :, 0] += shift
        p.begin(cmd)
        for _ in range(3):
            w = p.condition(shifted, joints, att, idle=False)
            gov.ingest(Sparse5Frame(keypoints=w[0], future_keypoints=w), now_s=t)
            g = gov.step(None, now_s=t)
            t += 0.02
        outs.append(w)
        govs.append(g)
    np.testing.assert_allclose(p1.palm_corr, p2.palm_corr, atol=1e-12)
    np.testing.assert_allclose(p1.palm_rot_corr, p2.palm_rot_corr, atol=1e-12)
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-12)
    np.testing.assert_allclose(govs[0], govs[1], atol=1e-6)
    rel0 = govs[0][:, :, :3] - govs[0][:1, :1, :3]
    rel1 = govs[1][:, :, :3] - govs[1][:1, :1, :3]
    np.testing.assert_allclose(rel0, rel1, atol=1e-6)

    # P1 (frame reconciliation): 6 successive 40 mm command shifts accumulate 200 mm origin_shift,
    # yet governed[:, :, :2] - origin_shift matches simulator-world wrist positions to 0 mm.
    p_seq, poses_seq, joints_seq, att_seq = _standalone_g1_plus_preview(palm_feedback=True)
    gov_seq = AgentCommandGovernor(GovernorConfig(window_steps=10, control_dt=0.02))
    gov_seq.reset(poses_seq[0], now_s=0.0)
    t_seq = 0.02
    for step_idx in range(6):
        shifted_seq = poses_seq.copy()
        shifted_seq[:, :, 0] += 0.04 * step_idx
        p_seq.begin(cmd)
        w_seq = p_seq.condition(shifted_seq, joints_seq, att_seq, idle=False)
        gov_seq.ingest(Sparse5Frame(keypoints=w_seq[0], future_keypoints=w_seq), now_s=t_seq)
        g_seq = gov_seq.step(None, now_s=t_seq)
        t_seq += 0.02
    assert abs(p_seq.origin_shift[0] + 0.20) < 1e-9
    reconciled = g_seq[0, :, :3].copy()
    reconciled[:, :2] -= p_seq.origin_shift
    np.testing.assert_allclose(reconciled[2:4], shifted_seq[0, 2:4, :3], atol=1e-5)

    # P1-3: deep_low -> recovery handoff must smoothly slew wrist height (no 24.7 mm jump).
    p, poses, joints, att = _standalone_g1_plus_preview(palm_feedback=True)
    low_poses = poses.copy()
    low_poses[:, :2, 2] -= 0.18
    low_poses[:, 2, 2] = low_poses[:, 0, 2] - 0.10
    p.begin({"pelvis_z": 0.58, "hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.28, 0.20, 0.48]}]}}})
    assert p.deep_low is True
    for _ in range(30):
        out_low = p.condition(low_poses, joints, att, idle=False)
    p.height = -0.055
    p.z_floor = 0.505
    p.wrist_z_follow[0] = 0.0
    out_prev = p.condition(low_poses, joints, att, idle=False)
    p.begin({"pelvis_z": 0.76, "recover": True})
    out_rec = p.condition(low_poses, joints, att, idle=False)
    assert abs(out_rec[0, 2, 2] - out_prev[0, 2, 2]) < 0.005

    # P2-6: Stationary pause (no landing plan) must still freeze palm feedback on first resumed tick.
    p, poses, joints, att = _standalone_g1_plus_preview(palm_feedback=True)
    shifted = poses.copy()
    shifted[:, 2, 0] += 0.03
    p.begin(cmd)
    for _ in range(15):
        p.condition(shifted, joints, att, idle=False)
    p.condition(shifted, joints, att, idle=True)
    assert p.landing is None and p.was_idle is True
    frozen_pos, frozen_rot = p.palm_corr.copy(), p.palm_rot_corr.copy()
    p.condition(shifted, joints, att, idle=False)
    np.testing.assert_allclose(p.palm_corr, frozen_pos, atol=1e-12)
    np.testing.assert_allclose(p.palm_rot_corr, frozen_rot, atol=1e-12)

    # P3-10: Non-commuting SO(3) orientation error updates palm_rot_corr and pivots around palm center.
    p, poses, joints, att = _standalone_g1_plus_preview(palm_feedback=True)
    rot_err = quat_from_euler_xyz([0.12, -0.18, 0.09])
    rot_poses = poses.copy()
    rot_poses[:, 2, 3:] = quat_mul(rot_err[None], poses[:, 2, 3:])
    p.begin(cmd)
    for _ in range(40):
        out = p.condition(rot_poses, joints, att, idle=False)
    rn = float(np.linalg.norm(p.palm_rot_corr[0]))
    assert 0.02 < rn <= 0.14 + 1e-9
    # Verify palm position is invariant under pure rotation pivot (modulo palm_corr translation).
    p_off = p.palm_offsets[0]
    palm_before = rot_poses[0, 2, :3] + quat_to_mat(rot_poses[0, 2, 3:]) @ p_off
    palm_after = out[0, 2, :3] - p.palm_corr[0] + quat_to_mat(out[0, 2, 3:]) @ p_off
    np.testing.assert_allclose(palm_after, palm_before, atol=1e-6)

    # P3-9: Legacy flow_odom ignores numeric-string waypoints cleanly without raising.
    p_legacy, _, _, _ = _standalone_g1_plus_preview(palm_feedback=False)
    p_legacy.begin({"pelvis_z": 0.58, "hands": {"left": {"frame": "O", "waypoints": [{"pos": ["0.3", "0.2", "0.45"]}]}}})
    assert p_legacy.deep_low is False and not p_legacy.palm_active.any()


def test_v14_manip_sampling_deterministic_and_delay_transport():
    import importlib.util
    from scripts.build_g1_hold_dataset import FAMILY_SETS, SEED_BASES, sample_commands

    assert "v14_g1plus_manip" in FAMILY_SETS and len(set(SEED_BASES.values())) == len(SEED_BASES)
    for fam in FAMILY_SETS["v14_g1plus_manip"]:
        c1 = sample_commands(fam, np.random.default_rng(12345))
        c2 = sample_commands(fam, np.random.default_rng(12345))
        assert c1 == c2 and len(c1) >= 1

    # Verify FixedDelayRecorder 5-substep (10 ms) transport delay schedule without running full MuJoCo.
    spec = importlib.util.spec_from_file_location("eval_delay10", ROOT / "scripts/eval_delay10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    applied_targets = []

    class DummyRec(mod.FixedDelayRecorder):
        def __init__(self):
            self._direct = self._fake_direct
            self._control = self._deliver
            self._last = np.zeros(29)
            self._chosen = -1
            self._transit = []
            self._applied = []
            self._issued_count = 0

        def _fake_direct(self, data, buf, grip, *, on_substep):
            for _ in range(10):
                applied_targets.append(float(buf[0]))
                on_substep(None)

    rec = DummyRec()
    rec._deliver(None, np.full(29, 1.0), None, on_substep=lambda d: None)
    rec._deliver(None, np.full(29, 2.0), None, on_substep=lambda d: None)
    assert applied_targets == [0.0] * 5 + [1.0] * 10 + [2.0] * 5
    assert rec._applied == [-1] * 5 + [0] * 10 + [1] * 5


def test_delay_reader_rejects_incomplete_acceptance_manifest(tmp_path):
    import importlib.util
    from s0_dev.stability_cases import digest

    spec = importlib.util.spec_from_file_location("eval_delay10", ROOT / "scripts/eval_delay10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    limits = json.loads((ROOT / "docs/development/stability_limits.json").read_text())["thresholds"]
    case = {"case_id": "fake_0", "family": "walk_stop", "seed": 1, "load": 0, "kg": [0., 0.], "stages": [{"kind": "walk"}]}
    row = {
        "case_id": "fake_0", "case_sha256": digest(case), "family": "walk_stop", "seed": 1, "load": 0,
        "kg": [0., 0.], "status": "completed", "stages": [], "failed": [], "onnx": "x", "yaml": "y",
    }
    header = dict(
        schema="s0.stability.delay.v1", delay_ms=10, split="final_v2", manifest_sha256=digest([case]),
        mode="end_to_end_delayed", neck="neutral_pd", feedback="b2", reference="flow_palm",
        policy="p", versions=[], sources={}, limits=limits,
    )
    (tmp_path / "manifest.json").write_text(json.dumps({**header, "cases": [case]}))
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "result.json").write_text(json.dumps({
        **header, "onnx": "x", "yaml": "y", "episodes_sha256": digest([row]), "n": 1, "completed": 1, "passed": 1,
    }))
    with pytest.raises(ValueError, match="Changed delayed acceptance cases"):
        mod.read_delay_run(tmp_path)



