"""Unit, contract, fault-injection, anti-windup, and cold-replay tests for Route A global feedback."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from s0_bridge.agent_api.global_feedback import (
    GlobalFeedbackConfig,
    GlobalFeedbackController,
    LOCALIZATION_MODES,
    LocalizationPacket,
    SimulatedLocalizationFeed,
    route_a_arm_config,
)
from s0_bridge.runtime.b2_s0_adapter import (
    B2S0AdapterConfig,
    compute_s0_fingerprint,
    verify_adapter_manifest,
)
from web.composer import compose_world
from web.session import WebSimSession

T9_YAML_CANDIDATES = (
    os.environ.get("T9", "").strip(),
    "/home/bai/projects/hrd_h15_workspace/t9_policy/policy_s2.yaml",
    "/data_sjy/sjy/s0_playground/runs/g1_plus_campaign/deploy/T9_curriculum_stillness_polish_6k/policy_s2.yaml",
)


def _t9_yaml() -> Path:
    for cand in T9_YAML_CANDIDATES:
        if cand and Path(cand).is_file():
            return Path(cand).resolve()
    pytest.skip("T9 policy_s2.yaml not available on this host")


def test_route_a_presets_and_deployable_flag():
    assert route_a_arm_config("A0") is None
    assert route_a_arm_config("A0+") is None
    for arm, exp_root, exp_wrist, exp_dep in (
        ("A1", True, False, False),
        ("A2", False, True, False),
        ("A3", True, True, False),
        ("A4", True, True, True),
        ("A4_stress", True, True, True),
        ("A4_dropout", True, True, True),
        ("A4_jump", True, True, True),
    ):
        cfg = route_a_arm_config(arm)
        assert cfg is not None
        assert cfg.enable_root_feedback is exp_root
        assert cfg.enable_wrist_feedback is exp_wrist
        assert cfg.deployable_b2_loc is exp_dep
        roundtrip = GlobalFeedbackConfig.from_dict(cfg.to_dict())
        assert roundtrip == cfg


def test_b2_adapter_backward_compat_and_route_a_fingerprint():
    t9 = _t9_yaml()
    base = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="baseline", policy_yaml=str(t9))
    m_base = base.manifest_metadata()
    assert "global_feedback" not in m_base
    assert "deployable_b2_loc" not in m_base

    a3 = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="baseline",
        policy_yaml=str(t9),
        global_feedback=route_a_arm_config("A3").to_dict(),
    )
    a4 = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="baseline",
        policy_yaml=str(t9),
        global_feedback=route_a_arm_config("A4").to_dict(),
    )
    m_a3 = a3.manifest_metadata()
    m_a4 = a4.manifest_metadata()
    assert m_a3["deployable_b2_loc"] is False
    assert m_a4["deployable_b2_loc"] is True
    assert m_a3["localization_mode"] == "oracle_sim"
    assert m_a4["localization_mode"] == "superodom_nominal"
    assert len({m_base["s0_fingerprint"], m_a3["s0_fingerprint"], m_a4["s0_fingerprint"]}) == 3

    # Verify manifest verification accepts matching and rejects tampering
    verify_adapter_manifest(m_a4, m_a4)
    tampered = dict(m_a4)
    tampered["deployable_b2_loc"] = False
    with pytest.raises(ValueError):
        verify_adapter_manifest(tampered, m_a4)


def test_simulated_localization_feed_determinism_dropout_and_jump():
    true_p = np.array([0.2, -0.1, 0.78], dtype=np.float64)
    for mode in LOCALIZATION_MODES:
        if mode == "none":
            continue
        cfg = GlobalFeedbackConfig(localization_mode=mode)
        f1 = SimulatedLocalizationFeed(cfg)
        f2 = SimulatedLocalizationFeed(cfg)
        f1.reset(seed=42)
        f2.reset(seed=42)
        pkts1 = [f1.step(true_p, neck_yaw_rad=0.2, sim_time_s=i * 0.02) for i in range(160)]
        pkts2 = [f2.step(true_p, neck_yaw_rad=0.2, sim_time_s=i * 0.02) for i in range(160)]
        for p1, p2 in zip(pkts1, pkts2, strict=True):
            assert p1.valid == p2.valid
            assert np.allclose(p1.pos_O, p2.pos_O)
            assert p1.yaw_err_rad == p2.yaw_err_rad
        if mode == "superodom_dropout":
            # Blackout during ticks 90..139
            assert any((not p.valid) and p.age_ms > 100.0 for p in pkts1[95:138])
            assert pkts1[145].valid and pkts1[145].age_ms <= 100.0
        if mode == "superodom_jump":
            before = pkts1[110].pos_O[:2]
            after = pkts1[130].pos_O[:2]
            assert np.linalg.norm(after - before) > 0.035


def test_controller_root_wrist_sensitivity_anti_windup_and_jump_clamp():
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, neck_mode="neutral_pd")
    model = world.model
    bids = [model.body(b).id for b in world.robot_spec.sparse5_bodies]
    encoders = [int(model.jnt_qposadr[j]) for j in world.body_joint_ids]
    offsets = [
        (np.array([0.115, -0.047, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.115, 0.047, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]

    # 1. Global root drift creates non-zero future lookahead k>=1 while leaving k=0 intact
    cfg_root = route_a_arm_config("A1")
    ctrl = GlobalFeedbackController(model, bids, encoders, config=cfg_root, palm_offsets=offsets)
    ctrl.reset(seed=0)
    q0 = np.asarray(world.robot_spec.default_joint_pos_list(), dtype=np.float64)
    att = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    base_frame = np.zeros((6, 7), dtype=np.float32)
    base_frame[:, 3] = 1.0
    base_frame[0, 2] = 0.78
    win = np.repeat(base_frame[None], 11, axis=0)
    # First tick binds anchor at [0, 0]
    _ = ctrl.condition(win, q0, att, idle=True, true_pelvis_pos_O=np.array([0.0, 0.0, 0.78]), sim_time_s=0.0)
    # Drift pelvis +50 mm in X -> controller must pull k=1..10 in -X
    out = ctrl.condition(win, q0, att, idle=True, true_pelvis_pos_O=np.array([0.05, 0.0, 0.78]), sim_time_s=0.02)
    assert np.allclose(out[0, :, :2], win[0, :, :2])
    assert out[-1, 0, 0] < -1e-4

    # 2. Proprioceptive anti-windup halts & bleeds wrist correction on arm joint stall
    cfg_aw = route_a_arm_config("A3")
    ctrl_aw = GlobalFeedbackController(model, bids, encoders, config=cfg_aw, palm_offsets=offsets)
    ctrl_aw.reset(seed=0)
    ctrl_aw.begin({"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.35, -0.20, 0.85]}]}}})
    win_reach = win.copy()
    win_reach[:, 3, :3] = np.array([0.35, -0.20, 0.85], dtype=np.float32)
    # Free motion builds positive correction first
    for i in range(15):
        ctrl_aw.condition(
            win_reach, q0, att, idle=False, true_pelvis_pos_O=np.array([0.0, 0.0, 0.78]),
            sim_time_s=i * 0.02, q_des_prev=q0,
        )
    corr_before = float(np.linalg.norm(ctrl_aw._wrist_pos_corr[1]))
    assert corr_before > 0.002
    # Now inject stalled right-arm joint error (blocked against rigid obstacle)
    q_blocked = q0.copy()
    q_blocked[22:29] += 0.20
    for i in range(15, 35):
        ctrl_aw.condition(
            win_reach, q0, att, idle=False, true_pelvis_pos_O=np.array([0.0, 0.0, 0.78]),
            sim_time_s=i * 0.02, q_des_prev=q_blocked,
        )
    corr_after = float(np.linalg.norm(ctrl_aw._wrist_pos_corr[1]))
    assert ctrl_aw.stats["anti_windup_ticks"] > 0
    assert corr_after < corr_before

    # 3a. Moderate 20 mm innovation is slew-clamped to <= loc_max_jump_step_m per tick
    cfg_jump = route_a_arm_config("A4_jump")
    ctrl_j = GlobalFeedbackController(model, bids, encoders, config=cfg_jump, palm_offsets=offsets)
    ctrl_j.reset(seed=0)
    pkt0 = LocalizationPacket(np.array([0.0, 0.0, 0.78]), 0.0, True, 0.0, 1)
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=pkt0)
    pkt_mod = LocalizationPacket(np.array([0.02, 0.0, 0.78]), 0.01, True, 0.0, 2)
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=pkt_mod)
    assert ctrl_j.stats["loc_jump_clamps"] >= 1
    assert ctrl_j._fused_pos[0] <= cfg_jump.loc_max_jump_step_m + 1e-4

    # 3b. Severe 50 mm SLAM relocalization discontinuity re-anchors smoothly without lurching loc_delta_xy
    delta_before = (ctrl_j._fused_pos[:2] - ctrl_j._cmd_loc_origin_xy).copy()
    pkt_jump = LocalizationPacket(np.array([0.055, 0.0, 0.78]), 0.05, True, 0.0, 3)
    ctrl_j.condition(win, q0, att, idle=True, loc_packet=pkt_jump)
    delta_after = ctrl_j._fused_pos[:2] - ctrl_j._cmd_loc_origin_xy
    assert np.linalg.norm(delta_after - delta_before) < 1e-4


def test_websim_route_a_a4_end_to_end_and_bit_exact_determinism():
    t9 = _t9_yaml()
    adapter = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="baseline",
        policy_yaml=str(t9),
        global_feedback=route_a_arm_config("A4").to_dict(),
    )
    cmd = {
        "duration_s": 0.8,
        "wait_s": 0.2,
        "hands": {"right": {"frame": "O", "grip": "open", "waypoints": [{"pos": [0.36, -0.22, 0.88], "orientation": "inward"}]}},
    }
    finals = []
    for _ in range(2):
        with WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=7,
            policy_yaml=t9,
            neck_mode="neutral_pd",
            feedback_mode="b2",
            gaze_capability="stabilize",
            pd_source="robot",
            effort_source="robot",
            governor_drift_feedback=False,
            neck_rotation_only=True,
            strict_b2_contract=True,
            b2_s0_adapter=adapter,
            paused=True,
        ) as sess:
            def run():
                obs = sess._observe()
                assert "global_feedback" not in obs
                assert "deployable_b2_loc" not in obs
                ans = sess._execute(cmd, obs["observation_id"], "agent", False, False)
                assert ans["status"] == "ok"
                for _ in range(25):
                    sess._idle()
                assert not sess.fell
                assert sess.global_fb.stats["ticks"] > 0
                assert sess.global_fb.stats["loc_fresh_ticks"] > 0
                return sess.data.qpos.copy()

            finals.append(sess._call(run))
    assert float(np.max(np.abs(finals[0] - finals[1]))) == 0.0
