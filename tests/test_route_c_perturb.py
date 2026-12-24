"""Unit and contract tests for scripts/eval_route_c_perturb.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_route_c_perturb as rcp
from s0_bridge.agent_api.global_feedback import GlobalFeedbackConfig, SimulatedLocalizationFeed


def _make_pose_seq(n_ticks: int, *, root_xy: np.ndarray | None = None, wrist_xyz: np.ndarray | None = None,
                   foot_xy: np.ndarray | None = None, foot_z: float = 0.05) -> np.ndarray:
    """Build synthetic (N, 6, 7) sparse5 trajectory in episode frame O."""
    seq = np.zeros((n_ticks, 6, 7), dtype=np.float64)
    seq[:, :, 3] = 1.0  # identity quaternion wxyz
    seq[:, 0, 2] = 0.76
    seq[:, 1, 2] = 1.05
    seq[:, 2, :3] = [0.10, 0.22, 0.75]
    seq[:, 3, :3] = [0.40, -0.22, 0.86]
    seq[:, 4, :3] = [0.0, 0.10, foot_z]
    seq[:, 5, :3] = [0.0, -0.10, foot_z]
    if root_xy is not None:
        seq[:, 0, :2] = root_xy
    if wrist_xyz is not None:
        seq[:, 3, :3] = wrist_xyz
    if foot_xy is not None:
        seq[:, 4, :2] = foot_xy + np.array([0.0, 0.10])
        seq[:, 5, :2] = foot_xy + np.array([0.0, -0.10])
    return seq


def test_fake_loc_offset_schedule():
    d = np.array([0.0, 1.0])
    assert np.allclose(rcp.fake_loc_offset_xy_m(-1, ramp_ticks=50, offset_mm=10.0, direction_xy=d), [0.0, 0.0])
    assert np.allclose(rcp.fake_loc_offset_xy_m(0, ramp_ticks=50, offset_mm=10.0, direction_xy=d), [0.0, 0.0002])
    assert np.allclose(rcp.fake_loc_offset_xy_m(24, ramp_ticks=50, offset_mm=10.0, direction_xy=d), [0.0, 0.005])
    assert np.allclose(rcp.fake_loc_offset_xy_m(49, ramp_ticks=50, offset_mm=10.0, direction_xy=d), [0.0, 0.010])
    assert np.allclose(rcp.fake_loc_offset_xy_m(200, ramp_ticks=50, offset_mm=10.0, direction_xy=d), [0.0, 0.010])

    # Negative direction
    d_neg = np.array([0.0, -1.0])
    assert np.allclose(rcp.fake_loc_offset_xy_m(49, ramp_ticks=50, offset_mm=10.0, direction_xy=d_neg), [0.0, -0.010])


def test_simulator_loc_feed_injector_preserves_rng_stream():
    """Injecting slow 10mm XY bias on simulator side keeps superodom_nominal RNG bit-exact."""
    cfg = GlobalFeedbackConfig(localization_mode="superodom_nominal", enable_root_feedback=False, enable_wrist_feedback=False)
    feed_clean = SimulatedLocalizationFeed(cfg)
    feed_biased = SimulatedLocalizationFeed(cfg)
    feed_clean.reset(seed=7)
    feed_biased.reset(seed=7)

    tick_box = {"t": 0}

    def bias_fn():
        return rcp.fake_loc_offset_xy_m(
            tick_box["t"] - 100, ramp_ticks=50, offset_mm=10.0, direction_xy=np.array([0.0, 1.0])
        )

    inj = rcp._SimulatorLocFeedInjector(feed_biased, bias_fn)
    true_pos = np.array([0.0, 0.0, 0.76])

    for t in range(220):
        tick_box["t"] = t
        p_clean = feed_clean.step(true_pos, sim_time_s=t * rcp.DT)
        p_bias = inj.step(true_pos, sim_time_s=t * rcp.DT)
        assert p_clean.valid == p_bias.valid
        assert p_clean.seq == p_bias.seq
        assert p_clean.yaw_err_rad == pytest.approx(p_bias.yaw_err_rad, abs=1e-12)
        if p_clean.valid:
            # Delay is 2 ticks in superodom_nominal
            expected = rcp.fake_loc_offset_xy_m(
                (t - 2) - 100, ramp_ticks=50, offset_mm=10.0, direction_xy=np.array([0.0, 1.0])
            )
            np.testing.assert_allclose(p_bias.pos_O[:2] - p_clean.pos_O[:2], expected, atol=1e-12)
            assert p_bias.pos_O[2] == pytest.approx(p_clean.pos_O[2], abs=1e-12)


def test_compute_trial_metrics_pass_and_exact_values():
    t_pre_len = 100
    t_push = 10
    t_post = 200
    n = t_pre_len + t_push + t_post  # 310
    t_start = t_pre_len
    t_rel = t_pre_len + t_push

    root_xy = np.zeros((n, 2), dtype=np.float64)
    # Initial offset = 3mm in +X before perturbation
    root_xy[:, 0] = 0.003
    # Push displaces +45mm in +Y at t_start+5, then settles to +8mm in +Y by t_rel+99 (2s)
    root_xy[t_start : t_rel + 20, 1] = np.linspace(0.0, 0.045, t_push + 20)
    root_xy[t_rel + 20 : t_rel + 99, 1] = np.linspace(0.045, 0.008, 79)
    root_xy[t_rel + 99 :, 1] = 0.008

    foot_xy = np.zeros((n, 2), dtype=np.float64)
    foot_xy[t_start:, 1] = 0.004  # 4mm foot drift

    meas = _make_pose_seq(n, root_xy=root_xy, foot_xy=foot_xy)
    target = _make_pose_seq(1)[0]
    qv = np.zeros((n, 29), dtype=np.float64)

    m = rcp.compute_trial_metrics(
        meas_O=meas,
        palms_O=meas,
        qv=qv,
        target_wrist_O=target,
        target_palm_O=target,
        active_hand_indices=(3,),
        direction_xy=np.array([0.0, 1.0]),
        t_perturb_start=t_start,
        t_release=t_rel,
        threshold_mm=15.0,
        completed=True,
        fell=False,
        rejected=False,
        non_finite=False,
        self_coll_ticks=0,
    )

    assert m["init_root_xy_err_mm"] == pytest.approx(3.0, abs=1e-3)
    assert m["peak_disp_root_xy_mm"] == pytest.approx(45.0, abs=1e-3)
    assert m["peak_disp_root_dir_mm"] == pytest.approx(45.0, abs=1e-3)
    assert m["residual_2s_root_xy_mm"] == pytest.approx(8.0, abs=1e-3)
    assert m["abs_2s_root_xy_err_mm"] == pytest.approx(math.hypot(3.0, 8.0), abs=1e-2)
    assert m["foot_drift_max_xy_mm"] == pytest.approx(4.0, abs=1e-3)
    assert m["stance_foot_slip_xy_mm"] == pytest.approx(4.0, abs=1e-3)
    assert m["step_detected"] is False
    assert m["hold_p2p_root_3d_mm"] == pytest.approx(0.0, abs=1e-3)
    assert m["gates"]["residual_2s_both_le_15mm"] is True
    assert m["gates"]["abs_2s_both_le_15mm"] is True
    assert m["gates"]["all_2s_le_15mm"] is True


def test_compute_trial_metrics_fails_on_self_coll_or_threshold():
    n = 310
    root_xy = np.zeros((n, 2), dtype=np.float64)
    root_xy[100:, 1] = 0.018  # 18mm > 15mm
    meas = _make_pose_seq(n, root_xy=root_xy)
    target = _make_pose_seq(1)[0]
    qv = np.zeros((n, 29), dtype=np.float64)

    # Exceeds 15mm threshold
    m_over = rcp.compute_trial_metrics(
        meas_O=meas,
        palms_O=meas,
        qv=qv,
        target_wrist_O=target,
        target_palm_O=target,
        active_hand_indices=(3,),
        direction_xy=np.array([0.0, 1.0]),
        t_perturb_start=100,
        t_release=110,
        threshold_mm=15.0,
        completed=True,
        fell=False,
        rejected=False,
        non_finite=False,
        self_coll_ticks=0,
    )
    assert m_over["gates"]["residual_2s_root_le_15mm"] is False
    assert m_over["gates"]["abs_2s_both_le_15mm"] is False
    assert m_over["gates"]["all_2s_le_15mm"] is False

    # Zero error, but self-collision occurred -> gates MUST fail!
    zero_meas = _make_pose_seq(n)
    m_coll = rcp.compute_trial_metrics(
        meas_O=zero_meas,
        palms_O=zero_meas,
        qv=qv,
        target_wrist_O=target,
        target_palm_O=target,
        active_hand_indices=(3,),
        direction_xy=np.array([0.0, 1.0]),
        t_perturb_start=100,
        t_release=110,
        threshold_mm=15.0,
        completed=True,
        fell=False,
        rejected=False,
        non_finite=False,
        self_coll_ticks=1,
    )
    assert m_coll["gates"]["safe_completed"] is False
    assert m_coll["gates"]["all_2s_le_15mm"] is False


def test_paired_deltas_and_summary_retains_failures():
    clean_trace = np.zeros((350, 2), dtype=np.float64)
    fake_trace = np.zeros((350, 2), dtype=np.float64)
    fake_trace[100:, 1] = -9.5  # 9.5mm opposite chase
    w_clean = np.zeros((350, 1, 3), dtype=np.float64)
    w_fake = np.zeros((350, 1, 3), dtype=np.float64)
    w_fake[100:, 0, 1] = -9.0

    rows = [
        {
            "case_id": "standing__clean_hold__none__seed0",
            "posture": "standing",
            "condition": "clean_hold",
            "noise_seed": 0,
            "completed": True,
            "fell": False,
            "rejected": False,
            "non_finite": False,
            "has_self_coll": False,
            "peak_disp_root_xy_mm": 0.5,
            "residual_2s_root_xy_mm": 0.4,
            "abs_2s_root_xy_err_mm": 1.0,
            "gates": {
                "safe_completed": True,
                "residual_2s_both_le_15mm": True,
                "abs_2s_both_le_15mm": True,
                "tail2s_mean_abs_both_le_15mm": True,
                "all_2s_le_15mm": True,
            },
            "_root_xy_trace_mm": clean_trace.tolist(),
            "_active_wrist_xyz_trace_mm": w_clean.tolist(),
            "_t_perturb_start": 100,
            "_t_release": 110,
        },
        {
            "case_id": "standing__fake_loc_10mm__+y__seed0",
            "posture": "standing",
            "condition": "fake_loc_10mm",
            "noise_seed": 0,
            "completed": True,
            "fell": False,
            "rejected": False,
            "non_finite": False,
            "has_self_coll": False,
            "peak_disp_root_xy_mm": 9.5,
            "residual_2s_root_xy_mm": 9.5,
            "abs_2s_root_xy_err_mm": 9.5,
            "gates": {
                "safe_completed": True,
                "residual_2s_both_le_15mm": True,
                "abs_2s_both_le_15mm": True,
                "tail2s_mean_abs_both_le_15mm": True,
                "all_2s_le_15mm": True,
            },
            "_root_xy_trace_mm": fake_trace.tolist(),
            "_active_wrist_xyz_trace_mm": w_fake.tolist(),
            "_t_perturb_start": 100,
            "_t_release": 150,
        },
        {
            "case_id": "standing__push_main_nominal__+y__seed0",
            "posture": "standing",
            "condition": "push_main_nominal",
            "noise_seed": 0,
            "completed": False,
            "fell": True,
            "rejected": False,
            "non_finite": False,
            "has_self_coll": True,
            "gates": {
                "safe_completed": False,
                "residual_2s_both_le_15mm": False,
                "abs_2s_both_le_15mm": False,
                "tail2s_mean_abs_both_le_15mm": False,
                "all_2s_le_15mm": False,
            },
        },
        {
            "case_id": "single_arm__push_main_nominal__-y__seed0",
            "posture": "single_arm",
            "condition": "push_main_nominal",
            "noise_seed": 0,
            "completed": False,
            "fell": False,
            "rejected": True,
            "non_finite": False,
            "has_self_coll": False,
            "gates": {
                "safe_completed": False,
                "residual_2s_both_le_15mm": False,
                "abs_2s_both_le_15mm": False,
                "tail2s_mean_abs_both_le_15mm": False,
                "all_2s_le_15mm": False,
            },
        },
    ]

    for r in rows:
        r.update(loc_mode="superodom_nominal", init_qpos_sha256="q0", init_qvel_sha256="v0",
                 ref_sha256="r", pre_qpos_sha256="q", pre_qvel_sha256="v")
    rcp.attach_paired_clean_deltas(rows)
    assert rows[1]["paired_vs_clean_peak_root_xy_mm"] == pytest.approx(9.5, abs=1e-3)
    assert rows[1]["paired_vs_clean_2s_root_xy_mm"] == pytest.approx(9.5, abs=1e-3)
    assert rows[1]["paired_vs_clean_2s_active_wrist_mm"] == pytest.approx(9.0, abs=1e-3)
    assert "_root_xy_trace_mm" not in rows[0]

    summary = rcp.summarize_rows(rows)
    ov = summary["overall"]
    assert ov["total"] == 4
    assert ov["completed"] == 2
    assert ov["failed"] == 2
    assert ov["fell"] == 1
    assert ov["rejected"] == 1
    assert ov["self_coll_cases"] == 1
    assert len(ov["failed_case_ids"]) == 2
    assert ov["gates"]["all_2s_le_15mm"]["passed"] == 2
    assert ov["gates"]["all_2s_le_15mm"]["total"] == 4
    assert ov["gates"]["all_2s_le_15mm"]["pct"] == pytest.approx(50.0, abs=1e-3)
    # JSON serializable without NaN
    json.dumps(summary, allow_nan=False)


def test_protocol_and_no_qpos_teleport():
    proto = rcp.PerturbProtocol()
    d = proto.to_dict()
    assert proto.push_body == "pelvis"
    assert proto.main_force_n == pytest.approx(109.0)
    assert proto.small_force_n == pytest.approx(32.0)
    assert proto.push_duration_s == pytest.approx(0.12)
    assert d["push_ticks"] == 6
    assert d["main_impulse_ns"] == pytest.approx(13.08, abs=1e-4)
    assert d["small_impulse_ns"] == pytest.approx(3.84, abs=1e-4)

    src = (ROOT / "scripts" / "eval_route_c_perturb.py").read_text(encoding="utf-8")
    assert "xfrc_applied" in src
    assert "data.qpos[" not in src
    assert "data.qpos[:2]" not in src


def test_slow_10mm_fake_loc_does_not_trigger_jump_clamp_on_real_g1_plus_estimator():
    """Verify GlobalLocEstimator tracks the 10mm/1.0s ramp smoothly without false SLAM jump clamping."""
    import mujoco as mj
    from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator
    from web.composer import compose_world

    world = compose_world("unitree_g1_plus", hand_id="dex3_1")
    model = world.model
    data = mj.MjData(model)
    mj.mj_resetData(model, data)
    bids = [model.body(b).id for b in world.robot_spec.sparse5_bodies]
    q_idx = np.array([model.jnt_qposadr[j] for j in world.body_joint_ids], dtype=int)
    q_def = np.asarray(world.robot_spec.default_joint_pos_list(), dtype=np.float64)
    data.qpos[:3] = world.robot_spec.init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[q_idx] = q_def
    mj.mj_forward(model, data)

    est, feed = build_policy_loc_estimator(model, bids, q_idx, policy_loc_mode="superodom_nominal")
    est.reset(seed=0)
    feed.reset(seed=0)
    obs = rcp._LocEstimatorObserver(est)
    tick_box = {"t": 0}
    inj = rcp._SimulatorLocFeedInjector(
        feed,
        lambda: rcp.fake_loc_offset_xy_m(
            tick_box["t"] - 100, ramp_ticks=50, offset_mm=10.0, direction_xy=np.array([0.0, 1.0])
        ),
    )

    ref_p = np.array([0.0, 0.0, 0.76], dtype=np.float64)
    att = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for t in range(250):
        tick_box["t"] = t
        pkt = inj.step(ref_p, sim_time_s=t * rcp.DT)
        obs.step(q_def, att, ref_p, loc_packet=pkt, sim_time_s=t * rcp.DT)

    assert est.stats["loc_jump_clamps"] == 0
    assert est.stats["loc_fresh_ticks"] >= 245
    assert len(obs.global_loc_log) == 250
    # After 10mm +Y ramp settles, fused global_loc Y should shift ~+10mm relative to pre-onset.
    delta_y_mm = (obs.global_loc_log[200][1] - obs.global_loc_log[99][1]) * 1000.0
    assert 6.0 <= delta_y_mm <= 14.0


def test_cli_rejects_settle_policy_with_policy_pd(tmp_path):
    dummy = tmp_path / "p.yaml"
    dummy.write_text("robot: unitree_g1_plus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="settle-policy-yaml"):
        rcp.run_route_c_perturb(
            dummy,
            settle_policy_yaml=dummy,
            pd_source="policy",
            effort_source="robot",
        )


@pytest.mark.parametrize("body", [0, 2, 3])
def test_deadline_requires_3d_root_and_both_wrists(body):
    pos = _make_pose_seq(306)
    target = pos[0].copy()
    pos[205, body, 2] += 0.020
    metrics = rcp.compute_trial_metrics(
        meas_O=pos, palms_O=pos, qv=np.zeros((len(pos), 29)),
        target_wrist_O=target, target_palm_O=target, active_hand_indices=(3,),
        direction_xy=np.array([0., 1.]), t_perturb_start=100, t_release=106,
        threshold_mm=15., completed=True, fell=False, rejected=False,
        non_finite=False, self_coll_ticks=0,
    )
    assert not metrics["gates"]["abs_2s_both_le_15mm"]


def test_oracle_pair_requires_same_localization_and_prestate():
    def fake(condition, offset, pre):
        tr = np.zeros((350, 2))
        tr[100:, 1] = offset
        return dict(
            case_id=condition, condition=condition, posture="standing", noise_seed=0,
            completed=True, pre_qpos_sha256=pre, pre_qvel_sha256="v",
            init_qpos_sha256="q", init_qvel_sha256="v", ref_sha256="ref",
            loc_mode=rcp.CONDITION_SPECS[condition].loc_mode,
            _root_xy_trace_mm=tr, _active_wrist_xyz_trace_mm=np.zeros((350, 2, 3)),
            _t_perturb_start=100, _t_release=106,
        )

    rows = [fake("clean_hold", 9., "n"), fake("clean_hold_gt", 0., "o"),
            fake("push_main_gt", 2., "o"), fake("push_small_nominal", 1., "bad")]
    rcp.attach_paired_clean_deltas(rows)
    assert rows[2]["paired_vs_clean_peak_root_xy_mm"] == 2.
    assert rows[3]["paired_vs_clean_peak_root_xy_mm"] is None
    assert rows[3]["pair_status"] == "prestate_mismatch"
