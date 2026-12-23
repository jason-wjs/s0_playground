"""Tier 0 unit, contract, and cold-replay tests for Route A global feedback (V3.0)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import pytest

from s0_bridge.agent_api.global_feedback import (
    GlobalFeedbackConfig,
    GlobalFeedbackController,
    LocalizationPacket,
    SimulatedLocalizationFeed,
    _is_pure_open_command,
    route_a_arm_config,
)
from s0_bridge.runtime.b2_s0_adapter import B2S0AdapterConfig
from s0_bridge.runtime.route_a_adapter import (
    RouteAAdapterConfig,
    make_adapter_config,
    verify_route_a_manifest,
)
from web.composer import compose_world
from web.recording import replay_episode_headless
from web.session import WebSimSession

DEFAULT_T9 = Path(
    os.environ.get("T9", "/home/bai/projects/hrd_h15_workspace/t9_policy/policy_s2.yaml")
)


def test_frozen_v7_golden_fingerprints_and_provenance():
    """A0 & A0+ must preserve byte-identical frozen V7 adapter manifests & golden fingerprints."""
    pol = str(DEFAULT_T9) if DEFAULT_T9.is_file() else None
    a0 = make_adapter_config(arm="A0", policy_yaml=pol)
    a0_plus = make_adapter_config(arm="A0+", policy_yaml=pol)
    assert type(a0) is B2S0AdapterConfig
    assert type(a0_plus) is B2S0AdapterConfig
    m0 = a0.manifest_metadata()
    m0p = a0_plus.manifest_metadata()
    assert "global_feedback" not in m0
    assert "global_feedback" not in m0p
    if pol is not None:
        # Exact frozen V7 commit 12185df golden s0_fingerprint prefixes
        assert m0["s0_fingerprint"].startswith("649f64e1")
        assert m0p["s0_fingerprint"].startswith("cbf0ba49")

    # Oracle vs deployable B2-Loc separation + exact-zero override audit
    a3 = make_adapter_config(arm="A3", policy_yaml=pol)
    a4 = make_adapter_config(arm="A4", policy_yaml=pol)
    assert isinstance(a3, RouteAAdapterConfig) and isinstance(a4, RouteAAdapterConfig)
    m3 = a3.manifest_metadata()
    m4 = a4.manifest_metadata()
    assert m3["deployable_b2_loc"] is False
    assert m4["deployable_b2_loc"] is True
    assert m3["s0_fingerprint"] != m4["s0_fingerprint"]
    verify_route_a_manifest(m4, m4)
    with pytest.raises(ValueError):
        verify_route_a_manifest(m3, m4)

    # Zero-noise + zero-delay override must NOT be labeled deployable_b2_loc
    oracle_override = GlobalFeedbackConfig(
        localization_mode="superodom_nominal",
        loc_xy_scale_override_m=0.0,
        loc_delay_ticks_override=0,
    )
    assert oracle_override.deployable_b2_loc is False
    # Fractional or boolean delay overrides must be rejected
    with pytest.raises(ValueError):
        GlobalFeedbackConfig(localization_mode="superodom_nominal", loc_delay_ticks_override=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GlobalFeedbackConfig(localization_mode="superodom_nominal", loc_delay_ticks_override=False)  # type: ignore[arg-type]


def test_pure_open_mixed_command_predicate():
    assert _is_pure_open_command({"hands": {"left": {"grip": "open"}}}) is True
    assert _is_pure_open_command({"hands": {"left": {"grip": "open"}, "right": {"grip": "open"}}}) is True
    # Mixed open/close must NOT be treated as pure release
    assert _is_pure_open_command({"hands": {"left": {"grip": "open"}, "right": {"grip": "power"}}}) is False


def test_simulated_localization_feed_fifo_dropout_jump_and_freshness():
    # Strict FIFO startup: nominal (delay=2 ticks) returns invalid on ticks 1..2, valid on tick 3+
    feed_nom = SimulatedLocalizationFeed(route_a_arm_config("A4"))
    feed_nom.reset(seed=7)
    p0 = np.array([0.0, 0.0, 0.78])
    pkts = [feed_nom.step(p0 + np.array([0.01 * i, 0.0, 0.0]), sim_time_s=i * 0.02) for i in range(6)]
    assert pkts[0].valid is False and pkts[1].valid is False
    assert pkts[2].valid is True and pkts[2].seq == 1
    assert abs(pkts[2].age_ms - 40.0) < 1e-6

    # Dropout profile triggers exact 1.0 s blackout at ticks 90..139
    feed_do = SimulatedLocalizationFeed(route_a_arm_config("A4_dropout"))
    feed_do.reset(seed=3)
    invalids = [
        t for t in range(1, 160)
        if not feed_do.step(p0, sim_time_s=t * 0.02).valid
    ]
    assert 90 in invalids and 139 in invalids and 145 not in invalids

    # Stress freshness rounding stability: age == 100.0 ms (5 ticks) passes consistently
    feed_st = SimulatedLocalizationFeed(route_a_arm_config("A4_stress"))
    feed_st.reset(seed=11)
    from s0_bridge.agent_api.global_feedback import _packet_is_valid_fresh

    ages_100 = []
    for t in range(1, 160):
        pkt = feed_st.step(p0, sim_time_s=t * 0.02)
        if pkt.valid and abs(pkt.age_ms - 100.0) < 1e-4:
            ages_100.append(_packet_is_valid_fresh(pkt, 100.0))
    assert len(ages_100) >= 20 and all(ages_100)


def test_packet_only_boundary_anti_windup_delay_fusion_and_jump_reanchor():
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, neck_mode="neutral_pd")
    model = world.model
    bids = [model.body(b).id for b in world.robot_spec.sparse5_bodies]
    encoders = [int(model.jnt_qposadr[j]) for j in world.body_joint_ids]
    offsets = [
        (np.array([0.115, -0.047, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.115, 0.047, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]
    q0 = np.asarray(world.robot_spec.default_joint_pos_list(), dtype=np.float64)
    att = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    base_frame = np.zeros((6, 7), dtype=np.float32)
    base_frame[:, 3] = 1.0
    base_frame[0, 2] = 0.78
    win = np.repeat(base_frame[None], 11, axis=0)

    # 1. Packet-only boundary: controller rejects raw `true_pelvis_pos_O`
    ctrl_r = GlobalFeedbackController(model, bids, encoders, config=route_a_arm_config("A1"), palm_offsets=offsets)
    with pytest.raises(TypeError):
        ctrl_r.condition(win, q0, att, idle=True, true_pelvis_pos_O=np.zeros(3))  # type: ignore[call-arg]

    # 2. Root feedback shifts future lookahead k>=1 without perturbing k=0
    ctrl_r.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, 1, 0.0), sim_time_s=0.0)
    out = ctrl_r.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.05, 0.0, 0.78]), 0.0, True, 0.0, 2, 0.02), sim_time_s=0.02)
    assert np.allclose(out[0, :, :2], win[0, :, :2])
    assert out[-1, 0, 0] < -1e-4

    # 3. Proprioceptive anti-windup halts & bleeds wrist correction on arm joint stall
    ctrl_aw = GlobalFeedbackController(model, bids, encoders, config=route_a_arm_config("A3"), palm_offsets=offsets)
    ctrl_aw.begin({"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.35, -0.20, 0.85]}]}}})
    win_reach = win.copy()
    win_reach[:, 3, :3] = np.array([0.35, -0.20, 0.85], dtype=np.float32)
    for i in range(1, 16):
        pkt = LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, i, i * 0.02)
        ctrl_aw.condition(win_reach, q0, att, idle=False, loc_packet=pkt, sim_time_s=i * 0.02, q_des_prev=q0)
    corr_before = float(np.linalg.norm(ctrl_aw._wrist_pos_corr[1]))
    assert corr_before > 0.002
    q_blocked = q0.copy()
    q_blocked[22:29] += 0.20
    for i in range(16, 36):
        pkt = LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, i, i * 0.02)
        ctrl_aw.condition(win_reach, q0, att, idle=False, loc_packet=pkt, sim_time_s=i * 0.02, q_des_prev=q_blocked)
    assert ctrl_aw.stats["anti_windup_ticks"] > 0
    assert ctrl_aw.stats["anti_windup_ticks"] <= ctrl_aw.stats["ticks"]
    assert float(np.linalg.norm(ctrl_aw._wrist_pos_corr[1])) < corr_before

    # Pure-open / v6.2 pure-grip smoothing resets wrist bias via preserve_wrist_corr=False
    ctrl_aw._wrist_pos_corr[1] = np.array([0.012, -0.005, 0.004])
    ctrl_aw.begin({"hands": {"right": {"grip": "open"}}}, preserve_wrist_corr=False)
    assert float(np.linalg.norm(ctrl_aw._wrist_pos_corr)) == 0.0

    # Pure-gaze command preserves prior pure_open / pure_close grip phase flags
    ctrl_aw.begin({"hands": {"right": {"grip": "power"}}}, preserve_wrist_corr=True)
    assert ctrl_aw._is_pure_close is True
    ctrl_aw.begin({"gaze": {"yaw_deg": 20.0, "pitch_deg": 10.0}})
    assert ctrl_aw._is_pure_close is True

    # Inactive hand bleeds bias smoothly even while stepping
    ctrl_aw.begin({"base_move": {"target_xy": [0.3, 0.0]}, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.35, -0.20, 0.85]}]}}})
    ctrl_aw._wrist_pos_corr[0] = np.array([0.010, 0.0, 0.0])
    win_step = win.copy()
    win_step[-1, 4, 0] += 0.05  # triggers is_stepping=True
    ctrl_aw.condition(win_step, q0, att, idle=False, loc_packet=LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, 50, 1.0), sim_time_s=1.0)
    assert float(np.linalg.norm(ctrl_aw._wrist_pos_corr[0])) < 0.010

    # HRD path (nominal_window=None): 1-tick dropout mid-stepping must NOT transfer anchor,
    # and a 60 mm anchor at true touchdown transfers bumplessly with 0 mm discontinuity.
    ctrl_td = GlobalFeedbackController(model, bids, encoders, config=route_a_arm_config("A3"), palm_offsets=offsets)
    ctrl_td.begin({"base_move": {"target_xy": [0.3, 0.0]}, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.35, -0.20, 0.85]}]}}})
    ctrl_td._base_anchor_xy = np.array([0.060, 0.0])
    ctrl_td._was_stepping = True
    # Mid-step 1-tick dropout: wrist_pos_corr[1] must stay 0 (no premature transfer!)
    ctrl_td.condition(win_step, q0, att, idle=False, loc_packet=LocalizationPacket(np.zeros(3), 0.0, False, float("inf"), 1, 0.02), sim_time_s=0.02)
    assert float(np.linalg.norm(ctrl_td._wrist_pos_corr[1])) == 0.0
    # True stepping -> stationary touchdown with 60 mm anchor (> 42 mm limit): total offset preserved (0 mm jump!)
    ctrl_td._base_anchor_xy = np.array([0.060, 0.0])
    ctrl_td._wrist_pos_corr[1] = np.zeros(3)
    ctrl_td._was_stepping = True
    ctrl_td.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, 2, 0.04), sim_time_s=0.04)
    total_x = float(ctrl_td._wrist_pos_corr[1, 0] + ctrl_td._base_anchor_xy[0])
    assert abs(total_x - 0.060) < 0.0025  # within 1 hold integration step (~1 mm), zero 18 mm cliff!
    cfg_j = route_a_arm_config("A4_jump")
    ctrl_j = GlobalFeedbackController(model, bids, encoders, config=cfg_j, palm_offsets=offsets)
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, 1, 0.0), sim_time_s=0.0)
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.02, 0.0, 0.78]), 0.01, True, 0.0, 2, 0.02), sim_time_s=0.02)
    assert ctrl_j.stats["loc_jump_clamps"] >= 1
    assert ctrl_j._fused_pos[0] <= cfg_j.loc_max_jump_step_m + 1e-4

    delta_before = (ctrl_j._fused_pos[:2] - ctrl_j._cmd_loc_origin_xy).copy()
    yaw_before = ctrl_j._fused_yaw_err
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=LocalizationPacket(np.array([0.055, 0.0, 0.78]), 0.10, True, 0.0, 3, 0.04), sim_time_s=0.04)
    delta_after = ctrl_j._fused_pos[:2] - ctrl_j._cmd_loc_origin_xy
    assert np.linalg.norm(delta_after - delta_before) < 1e-4
    # Yaw must still obey configured per-tick slew limit even on severe jump
    assert abs(ctrl_j._fused_yaw_err - yaw_before) <= cfg_j.loc_max_yaw_step_rad + 1e-6


@pytest.mark.skipif(not DEFAULT_T9.is_file(), reason="T9 policy not present")
def test_web_save_and_cold_replay_exact_zero_diff_with_a4_and_idle():
    """Full end-to-end `save_episode` + `replay_episode_headless` with A4, 20 deg turn, observe, idle, reach."""
    ad_a4 = make_adapter_config(arm="A4", policy_yaml=DEFAULT_T9)
    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "ep_a4"
        with WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=17,
            policy_yaml=DEFAULT_T9,
            neck_mode="neutral_pd",
            feedback_mode="b2",
            gaze_capability="stabilize",
            pd_source="robot",
            effort_source="robot",
            governor_drift_feedback=False,
            neck_rotation_only=True,
            strict_b2_contract=True,
            b2_s0_adapter=ad_a4,
            paused=True,
        ) as s:
            def run_seq():
                o1 = s._observe()
                r1 = s._execute(
                    {"duration_s": 1.2, "wait_s": 0.2, "base_move": {"target_xy": [0.24, 0.0], "turn_deg": 20.0}},
                    o1["observation_id"],
                    "agent",
                    False,
                    False,
                )
                assert r1["status"] == "ok"
                o2 = s._observe()
                for _ in range(20):
                    s._idle()
                r2 = s._execute(
                    {
                        "duration_s": 1.0,
                        "wait_s": 0.2,
                        "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.34, -0.22, 0.90], "orientation": "inward"}]}},
                    },
                    o2["observation_id"],
                    "agent",
                    False,
                    False,
                )
                assert r2["status"] == "ok"

            s._call(run_seq)
            s.save_episode(ep_dir)

        rep = replay_episode_headless(ep_dir, policy_yaml=DEFAULT_T9)
        assert rep["max_qpos_diff"] == 0.0

    # Edge case 2: reused observation across two reaches + idle gaps (live consumes anchor once)
    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "ep_a4_reuse"
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=19,
            policy_yaml=DEFAULT_T9, neck_mode="neutral_pd", feedback_mode="b2",
            gaze_capability="stabilize", pd_source="robot", effort_source="robot",
            governor_drift_feedback=False, neck_rotation_only=True,
            strict_b2_contract=True, b2_s0_adapter=ad_a4, paused=True,
        ) as s:
            def run_reuse():
                o1 = s._observe()
                for _ in range(30):
                    s._idle()
                r1 = s._execute(
                    {"duration_s": 0.9, "wait_s": 0.1, "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.34, -0.22, 0.90], "orientation": "inward"}]}}},
                    o1["observation_id"], "agent", False, False,
                )
                assert r1["status"] == "ok"
                for _ in range(35):
                    s._idle()
                r2 = s._execute(
                    {"duration_s": 0.9, "wait_s": 0.1, "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.35, -0.20, 0.92], "orientation": "inward"}]}}},
                    o1["observation_id"], "agent", False, False,
                )
                assert r2["status"] == "ok"

            s._call(run_reuse)
            s.save_episode(ep_dir)
        rep = replay_episode_headless(ep_dir, policy_yaml=DEFAULT_T9)
        assert rep["max_qpos_diff"] == 0.0

    # Edge case 3: A4_jump fires mid-idle between observe and execute (tick 120 jump)
    ad_jump = make_adapter_config(arm="A4_jump", policy_yaml=DEFAULT_T9)
    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "ep_a4_jump"
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=23,
            policy_yaml=DEFAULT_T9, neck_mode="neutral_pd", feedback_mode="b2",
            gaze_capability="stabilize", pd_source="robot", effort_source="robot",
            governor_drift_feedback=False, neck_rotation_only=True,
            strict_b2_contract=True, b2_s0_adapter=ad_jump, paused=True,
        ) as s:
            def run_jump():
                for _ in range(95):
                    s._idle()
                o1 = s._observe()
                for _ in range(35):
                    s._idle()
                r1 = s._execute(
                    {"duration_s": 0.9, "wait_s": 0.1, "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.34, -0.22, 0.90], "orientation": "inward"}]}}},
                    o1["observation_id"], "agent", False, False,
                )
                assert r1["status"] == "ok"

            s._call(run_jump)
            s.save_episode(ep_dir)
        rep = replay_episode_headless(ep_dir, policy_yaml=DEFAULT_T9)
        assert rep["max_qpos_diff"] == 0.0
