"""Unit and physics regression tests for M1 dexterous hand specs and mounted-hand baseline eval."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from s0_assets.hands import (
    _quat_wxyz_to_mat,
    apply_hand_inertia,
    audit_hand_envelope_clearance,
    box_diag_inertia,
    compose_rigid_bodies,
    compute_virtual_palm_pose,
    get_hand_spec,
    list_hands,
    mounted_hand_context,
)
from s0_assets.registry import get_robot_spec
from s0_bridge.sim2sim.runner import Sim2SimEvaluator
from s0_bridge.sim2sim.suite_dex_baseline import (
    _extract_grasp_onset_steps,
    _load_policy_config,
    evaluate_dex_gates,
    format_dex_baseline_markdown,
    resolve_heldout_clips,
    run_dex_baseline_suite,
    run_paired_arrival_suite,
)


def test_hand_registry_loads_all_three_robots_deterministically() -> None:
    expected = {
        ("unitree_g1", "dex3_1"): (0.680, "replace_distal"),
        ("agibot_a3", "omnihand_std"): (0.530, "replace_body"),
        ("unitree_h2", "inspire_rh56"): (0.580, "replace_distal"),
    }
    all_hands = list_hands()
    for (robot, hand), (exp_mass, exp_mode) in expected.items():
        assert f"{robot}/{hand}" in all_hands
        h1 = get_hand_spec(robot, hand)
        h2 = get_hand_spec(robot, hand)
        assert h1 == h2
        assert h1.mass_kg == pytest.approx(exp_mass, abs=1e-6)
        assert h1.attach_mode == exp_mode
        assert len(h1.spec_sha256) == 16
        assert h1.default_object_payload_kg == pytest.approx(0.5, abs=1e-6)
        # Right hand Y-offset mirrors left hand Y-offset when mirror_right_y=True
        np.testing.assert_allclose(h1.palm_offset_for_side("right")[1], -h1.palm_offset_for_side("left")[1])

    with pytest.raises(KeyError):
        get_hand_spec("unitree_g1", "nonexistent_hand")


def test_compose_rigid_bodies_exact_3d_parallel_axis_theorem() -> None:
    m1 = 0.25
    c1 = np.array([0.02, -0.01, 0.005], dtype=np.float64)
    I1 = np.diag([0.0002, 0.0003, 0.0004])

    m2 = 0.68
    c2 = np.array([0.09, 0.015, -0.01], dtype=np.float64)
    I2 = np.diag(box_diag_inertia(m2, (0.175, 0.088, 0.077)))

    m3 = 0.50
    c3 = np.array([0.12, -0.005, 0.002], dtype=np.float64)
    I3 = np.diag(box_diag_inertia(m3, (0.06, 0.06, 0.06)))

    m_tot, c_tot, diag_tot, iquat = compose_rigid_bodies([(m1, c1, I1), (m2, c2, I2), (m3, c3, I3)])

    # Exact analytical mass & COM
    assert m_tot == pytest.approx(m1 + m2 + m3, abs=1e-12)
    exp_com = (m1 * c1 + m2 * c2 + m3 * c3) / (m1 + m2 + m3)
    np.testing.assert_allclose(c_tot, exp_com, atol=1e-12)

    # Exact analytical 3x3 Steiner inertia tensor about combined COM
    eye3 = np.eye(3)
    I_ref = np.zeros((3, 3))
    for m, c, I in ((m1, c1, I1), (m2, c2, I2), (m3, c3, I3)):
        d = c - exp_com
        I_ref += I + m * (float(np.dot(d, d)) * eye3 - np.outer(d, d))

    Q = _quat_wxyz_to_mat(iquat)
    assert np.linalg.det(Q) == pytest.approx(1.0, abs=1e-9)
    assert np.all(diag_tot > 0.0)
    I_recon = Q @ np.diag(diag_tot) @ Q.T
    np.testing.assert_allclose(I_recon, I_ref, atol=1e-12)


@pytest.mark.parametrize(
    ("robot", "hand", "closed_chain", "exp_target_mass_empty"),
    [
        ("unitree_g1", "dex3_1", False, 0.085 + 0.680),
        ("agibot_a3", "omnihand_std", False, 0.530),
        ("agibot_a3", "omnihand_std", True, 0.530),
        ("unitree_h2", "inspire_rh56", False, 0.180 + 0.580),
    ],
)
def test_mounted_hand_inertia_apply_restore_and_zero_geom_mutation(
    robot: str,
    hand: str,
    closed_chain: bool,
    exp_target_mass_empty: float,
) -> None:
    spec = get_robot_spec(robot)
    hspec = get_hand_spec(robot, hand)
    ev = Sim2SimEvaluator(spec, closed_chain=closed_chain)
    ev.reset()

    orig_mass = ev.model.body_mass.copy()
    orig_ipos = ev.model.body_ipos.copy()
    orig_inertia = ev.model.body_inertia.copy()
    orig_iquat = ev.model.body_iquat.copy()
    orig_contype = ev.model.geom_contype.copy()
    orig_conaff = ev.model.geom_conaffinity.copy()
    orig_gsize = ev.model.geom_size.copy()

    with mounted_hand_context(ev.model, ev.data, spec, hspec, object_payload_kg=0.5) as info:
        assert info is not None
        for side, bname in zip(("left", "right"), hspec.target_bodies):
            bid = mujoco.mj_name2id(ev.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            assert ev.model.body_mass[bid] == pytest.approx(exp_target_mass_empty + 0.5, abs=1e-6)
            assert np.all(ev.model.body_inertia[bid] > 0.0)
            assert ev.model.body_ipos[bid, 0] > 0.06  # distal positive X COM shift

        # Zero collision geometry mutations
        np.testing.assert_array_equal(ev.model.geom_contype, orig_contype)
        np.testing.assert_array_equal(ev.model.geom_conaffinity, orig_conaff)
        np.testing.assert_array_equal(ev.model.geom_size, orig_gsize)

        # Offline envelope clearance on nominal standing pose must be collision-free
        ev.reset()
        clr = audit_hand_envelope_clearance(ev.model, ev.data, spec, hspec)
        assert clr["collision"] is False
        assert clr["inter_hand_clearance_mm"] > 50.0

    # Exact restoration after context exit
    np.testing.assert_allclose(ev.model.body_mass, orig_mass, atol=1e-12)
    np.testing.assert_allclose(ev.model.body_ipos, orig_ipos, atol=1e-12)
    np.testing.assert_allclose(ev.model.body_inertia, orig_inertia, atol=1e-12)
    np.testing.assert_allclose(ev.model.body_iquat, orig_iquat, atol=1e-12)


def test_virtual_palm_pose_amplifies_wrist_orientation_droop() -> None:
    """Counterexample test: zero wrist origin error + 3 deg pitch droop still yields ~6 mm palm Z droop."""
    hspec = get_hand_spec("unitree_g1", "dex3_1")
    wrist_pos = np.array([0.30, 0.20, 0.90], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Pitch down by 3 deg around +Y axis (moves +X tip toward -Z)
    ang = math.radians(3.0)
    q_droop = np.array([math.cos(0.5 * ang), 0.0, math.sin(0.5 * ang), 0.0], dtype=np.float64)

    p_ref, _ = compute_virtual_palm_pose(wrist_pos, q_id, hspec, side="left")
    p_cur, _ = compute_virtual_palm_pose(wrist_pos, q_droop, hspec, side="left")

    # Wrist origin error is identically 0.0 mm, yet palm Z drops by palm_offset_x * sin(3 deg)
    expected_dz = hspec.palm_offset_m[0] * math.sin(ang)
    assert float(p_ref[2] - p_cur[2]) == pytest.approx(expected_dz, abs=1e-9)
    assert float(p_ref[2] - p_cur[2]) * 1000.0 > 5.5  # > 5.5 mm droop at 11 cm palm lever arm


def test_dex_baseline_suite_smoke_and_triple_track_logging(tmp_path: Path) -> None:
    spec = get_robot_spec("unitree_g1")
    hspec = get_hand_spec("unitree_g1", "dex3_1")
    # Initialize evaluator WITH hand mounted to verify bare_wrist pairing still cleanly restores bare base!
    ev = Sim2SimEvaluator(spec, closed_chain=False, hand_spec=hspec)
    mounted_mass = ev.model.body_mass.copy()

    report = run_dex_baseline_suite(
        ev,
        policy=None,  # PD standing baseline smoke check
        spec=spec,
        hand_spec=hspec,
        object_payload_kg=0.5,
        clip_paths=None,  # uses built-in 3 deterministic tasks
        trace_dir=tmp_path / "traces",
    )

    # Evaluator's mounted mass must be preserved after suite returns
    np.testing.assert_allclose(ev.model.body_mass, mounted_mass, atol=1e-12)

    assert report["robot"] == "unitree_g1"
    assert report["hand"]["name"] == "dex3_1"
    assert set(report["scenario_a_reach_hold"].keys()) == {"bare_wrist", "hand_empty", "hand_plus_obj"}
    assert set(report["scenario_b_paired_arrival"]["conditions"].keys()) == {"bare_wrist", "hand_empty", "hand_plus_obj"}
    assert set(report["scenario_c_wrench"].keys()) == {"hand_empty", "hand_plus_obj"}
    assert "all_passed" in report["dex_gates"]

    # Verify triple-track (L1 nominal, L2 dispatched, L2 measured) files exist and align
    trace_file = tmp_path / "traces" / "hand_empty" / "builtin_forward_reach.npz"
    assert trace_file.exists()
    tr = np.load(trace_file)
    for k in ("timestamps_s", "nominal_ref_kp", "dispatched_cmd_kp", "measured_exec_kp", "nominal_palm_pos", "measured_palm_pos"):
        assert k in tr
    assert tr["nominal_ref_kp"].shape == tr["dispatched_cmd_kp"].shape == tr["measured_exec_kp"].shape
    np.testing.assert_allclose(tr["nominal_ref_kp"], tr["dispatched_cmd_kp"])  # passthrough invariant

    md = format_dex_baseline_markdown([report])
    assert "unitree_g1" in md and "dex3_1" in md


def test_evaluate_dex_gates_catches_every_failure_mode() -> None:
    good = {
        "scenario_a_reach_hold": {
            "hand_empty": {
                "completed": True,
                "palm_z_droop_mm": 3.0,
                "palm_z_droop_left_mm": 3.0,
                "palm_z_droop_right_mm": 3.0,
                "palm_z_droop_max_abs_mm": 3.0,
                "wrist_ori_err_deg": 1.1,
                "palm_jitter_p2p_mm": 1.5,
                "hand_envelope_coll_pct": 0.0,
            },
            "hand_plus_obj": {
                "completed": True,
                "palm_z_droop_mm": 6.5,
                "palm_z_droop_max_abs_mm": 6.5,
                "hand_envelope_coll_pct": 0.0,
            },
        },
        "scenario_b_paired_arrival": {
            "conditions": {
                "bare_wrist": {"num_clips": 3, "completion_pct": 100.0, "on_time_arrival_25mm_pct": 100.0},
                "hand_empty": {
                    "num_clips": 3,
                    "completion_pct": 100.0,
                    "on_time_arrival_25mm_pct": 98.0,
                    "mean_hand_envelope_coll_pct": 0.0,
                },
                "hand_plus_obj": {
                    "num_clips": 3,
                    "completion_pct": 100.0,
                    "on_time_arrival_25mm_pct": 95.0,
                    "mean_hand_envelope_coll_pct": 0.0,
                },
            },
            "paired_delta_hand_vs_bare_arrival_25mm_pp": -2.0,
            "paired_delta_obj_vs_bare_arrival_25mm_pp": -5.0,
        },
        "scenario_c_wrench": {
            "hand_empty": {
                "completion_pct": 100.0,
                "mean_recovery_palm_err_mm": 7.5,
                "max_stance_foot_slip_mm": 3.2,
                "mean_hand_envelope_coll_pct": 0.0,
            },
            "hand_plus_obj": {
                "completion_pct": 100.0,
                "mean_recovery_palm_err_mm": 9.5,
                "max_stance_foot_slip_mm": 4.1,
                "mean_hand_envelope_coll_pct": 0.0,
            },
        },
    }
    assert evaluate_dex_gates(good)["all_passed"] is True

    # Anti-dodge stance slip failure
    bad_slip = {
        **good,
        "scenario_c_wrench": {
            **good["scenario_c_wrench"],
            "hand_empty": {**good["scenario_c_wrench"]["hand_empty"], "max_stance_foot_slip_mm": 8.1},
        },
    }
    g_slip = evaluate_dex_gates(bad_slip)
    assert g_slip["wrench_hand_empty_slip_le_5mm"] is False
    assert g_slip["all_passed"] is False

    # Failed payload wrench MUST fail DexGates (Review P1 #4)
    bad_payload_wrench = {
        **good,
        "scenario_c_wrench": {
            **good["scenario_c_wrench"],
            "hand_plus_obj": {"completion_pct": 0.0, "mean_recovery_palm_err_mm": None, "max_stance_foot_slip_mm": None},
        },
    }
    g_pw = evaluate_dex_gates(bad_payload_wrench)
    assert g_pw["wrench_hand_obj_100pct"] is False
    assert g_pw["all_passed"] is False

    # Zero arrival / +inf delta MUST fail DexGates (Review P1 #5)
    bad_zero = {
        **good,
        "scenario_b_paired_arrival": {
            "conditions": {
                "bare_wrist": {"num_clips": 3, "completion_pct": 0.0, "on_time_arrival_25mm_pct": 0.0},
                "hand_empty": {"num_clips": 3, "completion_pct": 0.0, "on_time_arrival_25mm_pct": 0.0, "mean_hand_envelope_coll_pct": 0.0},
                "hand_plus_obj": {"num_clips": 3, "completion_pct": 0.0, "on_time_arrival_25mm_pct": 0.0, "mean_hand_envelope_coll_pct": 0.0},
            },
            "paired_delta_hand_vs_bare_arrival_25mm_pp": float("inf"),
            "paired_delta_obj_vs_bare_arrival_25mm_pp": 0.0,
        },
    }
    g_zero = evaluate_dex_gates(bad_zero)
    assert g_zero["paired_runs_valid_and_completed"] is False
    assert g_zero["paired_arrival_hand_vs_bare_ok"] is False
    assert g_zero["all_passed"] is False

    # Opposite-hand canceling droop (+20mm / -20mm => mean 0mm, max_abs 20mm) MUST fail (Review P2 #6)
    bad_cancel = {
        **good,
        "scenario_a_reach_hold": {
            **good["scenario_a_reach_hold"],
            "hand_empty": {
                **good["scenario_a_reach_hold"]["hand_empty"],
                "palm_z_droop_mm": 0.0,
                "palm_z_droop_left_mm": 20.0,
                "palm_z_droop_right_mm": -20.0,
                "palm_z_droop_max_abs_mm": 20.0,
            },
        },
    }
    assert evaluate_dex_gates(bad_cancel)["hand_empty_z_droop_le_5mm"] is False

    # High-frequency jitter failure
    bad_jit = {
        **good,
        "scenario_a_reach_hold": {
            **good["scenario_a_reach_hold"],
            "hand_empty": {**good["scenario_a_reach_hold"]["hand_empty"], "palm_jitter_p2p_mm": 4.2},
        },
    }
    g_jit = evaluate_dex_gates(bad_jit)
    assert g_jit["hand_empty_jitter_le_3mm"] is False
    assert g_jit["all_passed"] is False

    # Scenario C hand-envelope collision MUST fail DexGates (Review Round-2 P1)
    bad_wrench_coll = {
        **good,
        "scenario_c_wrench": {
            **good["scenario_c_wrench"],
            "hand_plus_obj": {**good["scenario_c_wrench"]["hand_plus_obj"], "mean_hand_envelope_coll_pct": 25.0},
        },
    }
    assert evaluate_dex_gates(bad_wrench_coll)["hand_envelope_self_coll_0pct"] is False
    assert evaluate_dex_gates(bad_wrench_coll)["all_passed"] is False


def test_empty_clip_paths_raises_and_onnx_companion_yaml_loads(tmp_path: Path) -> None:
    """Review Round-2 P2s: explicit empty clip_paths rejected; .onnx resolves companion YAML."""
    spec = get_robot_spec("unitree_g1")
    hspec = get_hand_spec("unitree_g1", "dex3_1")
    ev = Sim2SimEvaluator(spec, closed_chain=False)
    with pytest.raises(ValueError, match="no held-out clips"):
        run_paired_arrival_suite(ev, None, spec, hspec, clip_paths=[])

    # Companion YAML + explicit .onnx path binding
    onnx_a = tmp_path / "alt_weights.onnx"
    onnx_a.write_bytes(b"fake-onnx")
    yaml_p = tmp_path / "policy.yaml"
    yaml_p.write_text(
        "robot: unitree_g1\n"
        "model_path: other.onnx\n"
        "history_steps: 1\n"
        "future_steps: 10\n"
        "joint_names: [left_hip_pitch_joint]\n"
        "sparse5_bodies: [pelvis, torso_link, left_wrist_yaw_link, right_wrist_yaw_link, left_ankle_roll_link, right_ankle_roll_link]\n"
        "default_joint_pos: [0.0]\n"
        "action_scale: [0.25]\n"
        "joint_kp: [100.0]\n"
        "joint_kd: [2.5]\n"
        "effort_limit: [88.0]\n",
        encoding="utf-8",
    )
    cfg = _load_policy_config(onnx_a)
    assert cfg.model_path == onnx_a.resolve()


def test_mounted_hand_context_preserves_live_qpos_and_qvel() -> None:
    """Review P2 #5: mounted_hand_context must NOT overwrite live data.qpos via mj_setConst."""
    spec = get_robot_spec("unitree_g1")
    hspec = get_hand_spec("unitree_g1", "dex3_1")
    ev = Sim2SimEvaluator(spec, closed_chain=False)
    ev.reset()
    # Perturb live qpos away from model.qpos0
    ev.data.qpos[ev.j_qposadr[0]] += 0.35
    ev.data.qvel[ev.j_dofadr[0]] = 0.25
    mujoco.mj_forward(ev.model, ev.data)
    qpos_before = ev.data.qpos.copy()
    qvel_before = ev.data.qvel.copy()

    with mounted_hand_context(ev.model, ev.data, spec, hspec, object_payload_kg=0.5):
        np.testing.assert_allclose(ev.data.qpos, qpos_before, atol=1e-12)
        np.testing.assert_allclose(ev.data.qvel, qvel_before, atol=1e-12)

    np.testing.assert_allclose(ev.data.qpos, qpos_before, atol=1e-12)
    np.testing.assert_allclose(ev.data.qvel, qvel_before, atol=1e-12)


def test_obb_clearance_catches_inside_sphere_and_intersecting_capsule() -> None:
    """Review P1 #3: exact orientation-aware OBB clearance catches longitudinal intersections."""
    spec = get_robot_spec("unitree_g1")
    hspec = get_hand_spec("unitree_g1", "dex3_1")
    # Build minimal MuJoCo model with left_wrist_yaw_link, right_wrist_yaw_link, and probe sphere + capsule
    xml = """
    <mujoco>
      <worldbody>
        <body name="left_wrist_yaw_link" pos="0 0.3 1.0"/>
        <body name="right_wrist_yaw_link" pos="0 -0.3 1.0"/>
        <body name="probe_torso_sphere" pos="0.18 0.29 1.0">
          <geom name="s1" type="sphere" size="0.01" contype="1" conaffinity="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # Left palm center is at [0.11, 0.29, 1.0] with half_x = 0.088 -> spans x in [0.022, 0.198]
    # Sphere at x=0.18 is INSIDE the longitudinal palm box!
    aud = audit_hand_envelope_clearance(m, d, spec, hspec)
    assert aud["collision"] is True
    assert aud["min_clearance_mm"] < 0.0

    # Now test an intersecting vertical capsule piercing the longitudinal tip at x=0.19
    xml_cap = """
    <mujoco>
      <worldbody>
        <body name="left_wrist_yaw_link" pos="0 0.3 1.0"/>
        <body name="right_wrist_yaw_link" pos="0 -0.3 1.0"/>
        <body name="probe_thigh_capsule" pos="0.19 0.29 1.0">
          <geom name="c1" type="capsule" size="0.015 0.10" contype="1" conaffinity="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m2 = mujoco.MjModel.from_xml_string(xml_cap)
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    aud2 = audit_hand_envelope_clearance(m2, d2, spec, hspec)
    assert aud2["collision"] is True
    assert aud2["min_clearance_mm"] < 0.0


def test_per_hand_grasp_onsets_and_heldout_clip_resolution(tmp_path: Path) -> None:
    """Review P2 #3 and P2 #4: overlapping L/R grasp onsets preserved; train/ clips excluded."""
    ga = np.array(
        [
            [0, 0],
            [0, 0],
            [1, 0],  # left onset at frame 2
            [1, 0],
            [1, 1],  # right onset at frame 4 while left remains active!
            [1, 1],
        ],
        dtype=bool,
    )
    steps = _extract_grasp_onset_steps(ga, fps_src=50.0, target_fps=50.0, T_target=6)
    assert steps == [2, 4]

    # Heldout-only clip resolution must never include train/
    (tmp_path / "train").mkdir()
    (tmp_path / "heldout").mkdir()
    (tmp_path / "train" / "a.npz").write_bytes(b"x")
    (tmp_path / "heldout" / "b.npz").write_bytes(b"y")
    resolved = resolve_heldout_clips(tmp_path)
    assert [p.name for p in resolved] == ["b.npz"]

