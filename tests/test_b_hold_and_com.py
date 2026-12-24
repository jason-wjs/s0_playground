"""G1 COM calibration, hold metrics and candidate selection regressions."""

import json

import mujoco as mj
import numpy as np
import pytest

from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig
from s0_bridge.agent_api.schema import Sparse5Frame
from s0_data.agent_synth.online import (
    OnlineSparse5Compiler,
    OnlineStartState,
    _g1_com_x,
    compile_command,
)
from scripts.eval_b_hold import (
    _gates,
    _GovernorProbe,
    _hold_metrics,
    _run_case,
    _worst,
    benchmark_online_latency,
    scenarios,
)
from web.cli import main
from web.composer import BodyControl, compose_world
from web.recording import digest
from web.registry import ROOT
from web.scenes.oracles import run_b2_scene_solvability_benchmark
from web.session import WebSimSession

POLICY = ROOT / "outputs/deploy/unitree_g1_s2_v3/policy_s2.yaml"


@pytest.mark.parametrize("hand", ["none", "dex3_1"])
def test_g1_com_against_mujoco(hand):
    world = compose_world("unitree_g1", hand, "empty_sandbox", 0)
    model = world.model
    data = mj.MjData(model)
    control = BodyControl(world)
    bids = [model.body(name).id for name in world.robot_spec.sparse5_bodies]
    for knee, pitch, reach in [(0, 0, 0), (0.2, 15, -0.4), (0.45, 25, -0.6)]:
        control.reset(data, 0)
        data.joint("waist_pitch_joint").qpos[0] = np.radians(pitch)
        for side in ("left", "right"):
            data.joint(side + "_hip_pitch_joint").qpos[0] -= knee / 2
            data.joint(side + "_knee_joint").qpos[0] += knee
            data.joint(side + "_ankle_pitch_joint").qpos[0] -= knee / 2
            data.joint(side + "_shoulder_pitch_joint").qpos[0] += reach
        mj.mj_forward(model, data)
        data.qpos[2] += 0.035 - data.xpos[bids[4], 2]
        mj.mj_forward(model, data)
        estimate = _g1_com_x(data.xpos[bids][None], data.xquat[bids[1]][None])
        assert estimate[0] == pytest.approx(data.subtree_com[bids[0], 0], abs=0.01)


def test_hip_back_preserves_world_targets_and_continuity():
    start = OnlineStartState.from_nominal("unitree_g1", pelvis_xy_w=[1, 2], yaw_w=0.7)
    command = {**scenarios()[2].motion, "pelvis_z": 0.60}
    raw = compile_command(start, command)
    guarded = OnlineSparse5Compiler(enable_com_balance=True).compile(start, command)
    np.testing.assert_array_equal(
        raw.sparse5_pos_W, compile_command(start, command, enable_com_balance=False).sparse5_pos_W
    )
    dx = guarded.sparse5_pos_O[:, 0, 0] - raw.sparse5_pos_O[:, 0, 0]
    assert dx[0] == 0 and -0.06 <= dx[-1] < 0 and np.all(np.diff(dx) <= 0)
    np.testing.assert_allclose(guarded.sparse5_pos_O[:, 1, 0] - raw.sparse5_pos_O[:, 1, 0], dx, atol=1e-7)
    np.testing.assert_array_equal(guarded.sparse5_pos_W[0], raw.sparse5_pos_W[0])
    np.testing.assert_array_equal(guarded.sparse5_pos_W[:, 2:], raw.sparse5_pos_W[:, 2:])
    for side in ("left", "right"):
        np.testing.assert_array_equal(guarded.palm_target_pos_W[side], raw.palm_target_pos_W[side])


def test_g1_plus_bilateral_balance_spends_only_available_reach():
    from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST

    pocket = DEX3_GRASP_POCKET_IN_WRIST["left"]
    start = OnlineStartState.from_nominal(
        "unitree_g1_plus", yaw_w=0.6, hand_spec={"palm_offset_m": pocket["pos"], "palm_quat_wxyz": pocket["quat"]}
    )
    shifts = []
    for x in (.44, .52, .59):
        cmd = {
            "duration_s": 1.5, "pelvis_z": .62, "torso_rpy_deg": [0, 25, 0],
            "hands": {
                side: {"frame": "O", "waypoints": [{"pos": [x, y, .792], "orientation": "inward"}]}
                for side, y in (("left", .2), ("right", -.2))
            },
        }
        raw = compile_command(start, cmd, g1_plus_motion=True)
        balanced = compile_command(start, cmd, g1_plus_motion=True, enable_com_balance=True)
        np.testing.assert_array_equal(raw.sparse5_pos_W[:, 2:], balanced.sparse5_pos_W[:, 2:])
        np.testing.assert_array_equal(raw.sparse5_quat_W, balanced.sparse5_quat_W)
        shifts.append(balanced.sparse5_pos_O[-1, 0, 0])
    assert shifts[0] < 0 and shifts[1] < 0 and shifts[2] == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"base_move": {"target_xy": [0.2, 0.0], "turn_deg": 0}},
        {"ankles": {"right": [{"pos": [0.08, -0.12, 0.08]}]}},
    ],
)
def test_guard_skips_moving_feet(extra):
    start = OnlineStartState.from_nominal("unitree_g1")
    cmd = {"pelvis_z": 0.55, "torso_rpy_deg": [0, 30, 0], **extra}
    raw = compile_command(start, cmd)
    guarded = compile_command(start, cmd, enable_com_balance=True)
    np.testing.assert_array_equal(raw.sparse5_pos_W, guarded.sparse5_pos_W)


def test_timeout_discards_ingest_and_world_feedback():
    governor = AgentCommandGovernor(GovernorConfig(arm_reach_m=0.72))
    kp = np.zeros((6, 7), dtype=np.float32)
    kp[:, 3] = 1
    kp[2, 0] = 0.5
    governor.reset(kp, now_s=0)
    probe = _GovernorProbe(governor)
    try:
        probe.timeout_hold = True
        for i in range(1, 16):
            probe.ingest(Sparse5Frame(kp, i / 50, i), now_s=i / 50)
            win = probe.step(np.ones(2), now_s=i / 50)
            np.testing.assert_allclose(win, np.broadcast_to(kp, win.shape))
        assert governor.timed_out and probe.timeout_tick == 13
        assert probe.clip_mm == 0 and probe.reach_clip_mm == 0 and probe.hw_peak_clip_mm == pytest.approx(130)
    finally:
        probe.restore()


def test_probe_separates_slew_limit_from_reach_clip():
    governor = AgentCommandGovernor(GovernorConfig(arm_reach_m=0.72, max_lin_vel_mps=2.5))
    kp0 = np.zeros((6, 7), dtype=np.float32)
    kp0[:, 3] = 1
    kp0[2, 0] = 0.30
    governor.reset(kp0, now_s=0.0)
    probe = _GovernorProbe(governor)
    try:
        # 60 mm jump in 1 tick (50 mm slew limit -> 10 mm slew), well inside 0.72 m reach -> 0 reach clip!
        kp1 = kp0.copy()
        kp1[2, 0] = 0.36
        probe.phase = "approach"
        probe.ingest(Sparse5Frame(kp1, 0.02, 1), now_s=0.02)
        probe.step(np.zeros(2), now_s=0.02)
        assert probe.reach_clip_mm == 0.0 and probe.clip_mm == 0.0
        assert probe.slew_mm == pytest.approx(10.0, abs=0.2)
        assert probe.slew_by_phase["approach"] == pytest.approx(10.0, abs=0.2)

        # Jump outside 0.72 m reach -> actual reach clip > 0.
        kp2 = kp0.copy()
        kp2[2, 0] = 0.80
        probe.phase = "resume"
        governor.reset(kp2, now_s=0.04)
        probe.ingest(Sparse5Frame(kp2, 0.06, 2), now_s=0.06)
        probe.step(np.zeros(2), now_s=0.06)
        assert probe.reach_clip_mm == pytest.approx(80.0, abs=0.5)
        assert probe.reach_clip_by_phase["resume"] == pytest.approx(80.0, abs=0.5)
        assert probe.reach_clip_by_phase["approach"] == 0.0
    finally:
        probe.restore()


def test_metrics_windows_thresholds_and_worst_case():
    poses = np.zeros((1301, 6, 7))
    poses[:, :, 3] = 1
    poses[:1050, :, 0] = 2  # exclude initial transient
    qv = np.zeros((1300, 29))
    qv[-125:] = 0.12 * np.sin(np.arange(125)[:, None] * 2 * np.pi * 4 / 50)
    raw = poses[-1].copy()
    raw[3, 2] = 0.025
    metrics = _hold_metrics(poses, qv, raw, init=True)
    assert metrics["drift_palm_mm"] == 0
    assert metrics["tail5s_peak_freq_hz"] == pytest.approx(4)
    assert metrics["growing_oscillation"]
    assert metrics["z_droop_mm"] == metrics["final_palm_pos_err_mm"] == 25
    row = dict(
        metrics,
        scenario="t2_single_reach_15s",
        condition="none",
        hold_path="web_idle",
        seed=0,
        completed=True,
        rejected=False,
        fell=False,
        non_finite=False,
        governor_clip_mm=0,
        resume_1s_ok=True,
        growing_oscillation=False,
        tail5s_qv_rms=0.1,
        drift_foot_mm=3,
    )
    bad = dict(row, seed=1, drift_foot_mm=3.001)
    for r in (row, bad):
        r["gates"] = _gates(r)
        r["passed"] = r["gates"]["all_passed"]
    assert row["passed"] and not bad["passed"]
    worst = _worst([row, bad])
    assert worst["failed_seeds"] == [1] and worst["drift_foot_mm"] == 3.001


def test_scenario_matrix_and_latency():
    assert [c.ticks for c in scenarios()] == [1300, 750, 750, 750]
    assert scenarios("full")[-1].ticks == 3000
    latency = benchmark_online_latency(n=14, enable_com_balance=True)
    assert latency["n"] == 14 and 0 < latency["p50_ms"] <= latency["p95_ms"] <= latency["p99_ms"]


def test_b2_candidate_and_idle_after_last_command(tmp_path):
    if not POLICY.exists():
        pytest.skip("G1 v3 unavailable")
    out = tmp_path / "b2.json"
    main(
        [
            "--headless-scenes",
            "--policy-yaml",
            str(POLICY),
            "--scenes",
            "empty_sandbox",
            "--unpaused-idle-ticks",
            "3",
            "--output",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["suite"] == "B-Web-2 (subset)"
    assert report["subset_only"] is True
    assert report["release_ready"] is False
    assert report["tracker_sha256"] == digest(POLICY.with_suffix(".onnx"))
    assert list(report["scenes"]) == ["empty_sandbox"]
    row = report["scenes"]["empty_sandbox"]
    assert row["policy_yaml"] == report["policy_yaml"] == str(POLICY.resolve())
    assert row["tracker_sha256"] == digest(POLICY.with_suffix(".onnx"))
    assert row["idle_ticks"] == 3 and row["worst_idle_qv_rms"] > 0
    assert row["negative"]["passed"]
    with pytest.raises(ValueError):
        run_b2_scene_solvability_benchmark(scenes=[])
    with pytest.raises(FileNotFoundError):
        run_b2_scene_solvability_benchmark(tmp_path / "missing.yaml", scenes=["empty_sandbox"])


def test_loaded_timeout_and_resume():
    if not POLICY.exists():
        pytest.skip("G1 v3 unavailable")
    with WebSimSession(hand_id="dex3_1", policy_yaml=POLICY) as session:
        result = session._call(
            lambda: _run_case(session, scenarios()[1], "hw_timeout_hold", "dex3_1_load05kg", 1)
        )
        assert result["completed"] and result["hold_ticks"] == 750
        assert result["hold_self_coll_ticks"] == sum(bool(f["self_coll"]) for f in session.frames[-800:-50])
        assert result["timeout_tick"] == 13
        assert result["resume_ticks"] == 50 and result["resume_1s_palm_err_mm"] is not None
        assert not np.any(session.data.xfrc_applied)
        json.dumps(result, allow_nan=False)


def test_run_b_hold_skip_latency_cannot_claim_all_passed(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    import scripts.eval_b_hold as eb

    policy = tmp_path / "policy_s2.yaml"
    policy.write_text("model_path: policy_s2.onnx\n")
    out = tmp_path / "b_hold.json"

    class _FakeSession:
        def __init__(self, **kwargs):
            self.tracker_sha256 = "a" * 64
            self.yaml_sha256 = "b" * 64
            self.compiler = SimpleNamespace(enable_com_balance=False)
            self.body = SimpleNamespace(metadata=dict, stats=SimpleNamespace(report=dict))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _call(self, fn):
            return fn()

    def _fake_case(session, scenario, path, condition, seed):
        return {
            "scenario": scenario.name,
            "condition": condition,
            "hold_path": path,
            "seed": seed,
            "drift_palm_mm": 0.0,
            "gates": {"all_passed": True},
            "passed": True,
        }

    lat_state = {"passed_p95_lt_10ms": True, "passed_p99_lt_20ms": True}
    monkeypatch.setattr(eb, "WebSimSession", _FakeSession)
    monkeypatch.setattr(eb, "_run_case", _fake_case)
    monkeypatch.setattr(eb, "benchmark_online_latency", lambda *a, **kw: dict(lat_state))

    rc = eb.main(["--policy-yaml", str(policy), "--output", str(out), "--mode", "full", "--skip-latency"])
    rep_skip = json.loads(out.read_text())
    assert rc == 1
    assert "B-Hold 90/90 FAIL" in capsys.readouterr().out
    assert rep_skip["cases_all_passed"] is True
    assert rep_skip["latency"] is None
    assert rep_skip["latency_skipped"] is True
    assert rep_skip["all_passed"] is False

    assert eb.main(["--policy-yaml", str(policy), "--output", str(out), "--mode", "full"]) == 0
    assert "B-Hold 90/90 PASS" in capsys.readouterr().out
    rep_ok = json.loads(out.read_text())
    assert rep_ok["cases_all_passed"] is True
    assert rep_ok["latency_skipped"] is False
    assert rep_ok["all_passed"] is True

    lat_state["passed_p99_lt_20ms"] = False
    rep_slow = eb.run_b_hold(policy, mode="fast", skip_latency=False)
    assert rep_slow["cases_all_passed"] is True
    assert rep_slow["all_passed"] is False
