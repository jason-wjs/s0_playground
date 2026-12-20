"""Comprehensive test suite for agent_synth 2.0 (Object-Centric DSL + roto 6D-slot SQP)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from s0_assets.registry import get_robot_spec
from s0_data.agent_synth import generator as synth_gen
from s0_data.agent_synth.dsl import (
    FAMILIES,
    FAMILY_STAGES,
    ContactSchedule,
    GraspConstraint,
    ObjectTrack,
    RobotTaskTrack,
    SceneSpec,
    c2_excursion_with_plateaus,
    generate_multi_robot_coop_scene,
    generate_scene,
    get_default_nominal_pose,
    get_robot_profile,
    profile_from_s0_spec,
    quat_mul_wxyz,
    quat_rotate_vec,
)
from s0_train.engines.partymimic.motion import load_clip_arrays, parse_manifest
from scripts.eval_benchmark import _resolve_synth_eval_entries

REPO_ROOT = Path(__file__).resolve().parents[1]
ROTO_PYTHON = REPO_ROOT / "third_party" / "roto" / ".venv" / "bin" / "python"
ROBOTS = ("unitree_g1", "agibot_a3", "unitree_h2")


# ---------------------------------------------------------------------------
# 1. Pure-NumPy DSL isolation, morphology scaling, all 8 families & multi-robot
# ---------------------------------------------------------------------------


def test_dsl_zero_roto_mink_imports() -> None:
    """Package __init__.py must stay lazy (no numpy/scipy before BLAS pinning) and dsl.py has no roto/mink."""
    code_init = (
        "import sys; "
        "import s0_data.agent_synth; "
        "assert 'numpy' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "assert 'roto' not in sys.modules; "
        "assert 'mink' not in sys.modules"
    )
    res0 = subprocess.run([sys.executable, "-c", code_init], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res0.returncode == 0, f"stderr:\n{res0.stderr}"

    code = (
        "import sys; "
        "import s0_data.agent_synth.dsl as dsl; "
        "assert 'roto' not in sys.modules; "
        "assert 'mink' not in sys.modules; "
        "assert 'mujoco' not in sys.modules; "
        "assert len(dsl.FAMILIES) == 8"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"


@pytest.mark.parametrize("q_shape,v_shape", [((), ()), ((9,), ()), ((), (9,)), ((2, 1), (7,))])
def test_quat_rotate_vec_preserves_cross_product_result(q_shape, v_shape):
    rng = np.random.default_rng(18)
    raw = rng.normal(size=(*q_shape, 4))
    v = rng.normal(size=(*v_shape, 6)).astype(np.float32)[..., ::2]
    q = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    t = 2.0 * np.cross(q[..., 1:], v)
    expected = v + q[..., :1] * t + np.cross(q[..., 1:], t)
    np.testing.assert_array_equal(quat_rotate_vec(raw, v), expected, strict=True)


@pytest.mark.parametrize("robot", ROBOTS)
def test_morphology_profile_matches_s0_registry(robot: str) -> None:
    spec = get_robot_spec(robot)
    prof = get_robot_profile(robot)
    from_spec = profile_from_s0_spec(spec)
    assert prof.name == spec.name == from_spec.name
    assert pytest.approx(prof.height_m, abs=1e-4) == spec.morphology.height_m
    assert pytest.approx(prof.standing_pelvis_z_m, abs=1e-4) == spec.morphology.standing_pelvis_z_m
    assert pytest.approx(prof.arm_reach_m, abs=1e-4) == spec.morphology.arm_reach_m
    assert pytest.approx(prof.ankle_pitch_rest_offset_deg, abs=1e-4) == spec.morphology.ankle_pitch_rest_offset_deg
    assert prof.sparse5_bodies == spec.sparse5_bodies
    assert prof.foot_bodies == spec.foot_bodies
    assert prof.wrist_bodies == spec.wrist_bodies


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("family", FAMILIES)
def test_dsl_all_families_and_stages(robot: str, family: str) -> None:
    nom = get_default_nominal_pose(robot)
    z0 = nom.z0
    sole_l, sole_r = nom.sole_z_offset

    for idx, stage in enumerate(FAMILY_STAGES[family]):
        scene = generate_scene(robot, family, seed=100 + idx, fps=30.0, stage=stage)
        assert isinstance(scene, SceneSpec)
        assert len(scene.robots) == 1
        track = scene.robots[0]
        assert isinstance(track, RobotTaskTrack)
        assert isinstance(track.contacts, ContactSchedule)
        assert track.robot == robot
        assert track.family == family
        assert len(track.stages) >= 1

        pos = track.sparse5_pos
        quat = track.sparse5_quat
        t_len = len(pos)
        assert pos.shape == (t_len, 6, 3)
        assert quat.shape == (t_len, 6, 4)
        assert np.isfinite(pos).all(), f"{robot}/{family}/{stage}: non-finite sparse5_pos"
        assert np.isfinite(quat).all(), f"{robot}/{family}/{stage}: non-finite sparse5_quat"

        # Unit quaternions + temporal sign continuity
        q_norms = np.linalg.norm(quat, axis=-1)
        assert np.allclose(q_norms, 1.0, atol=1e-6)
        if t_len > 1:
            dots = np.sum(quat[:-1] * quat[1:], axis=-1)
            assert float(dots.min()) >= -1e-6

        # Foot soles must stay >= 0 (within 1 mm numeric tol)
        assert float(pos[:, 4, 2].min()) >= sole_l - 1e-3
        assert float(pos[:, 5, 2].min()) >= sole_r - 1e-3

        # Pelvis height stays in physically valid standing/crouch envelope
        assert float(pos[:, 0, 2].min()) >= 0.58 * z0
        assert float(pos[:, 0, 2].max()) <= 1.12 * z0

        # Composite tasks chain 3-4 stages into ~10-18s multi-phase sequences
        if family == "composite_task":
            dur = (t_len - 1) / 30.0
            assert 3 <= len(track.stages) <= 4
            assert 9.5 <= dur <= 18.0, f"{robot}/{stage}: dur={dur:.2f}s"

        # Verify objects & grasp constraints if present
        _assert_rigid_grasps(scene)
        obj_map = {o.name: o for o in scene.objects}
        for obj in scene.objects:
            assert isinstance(obj, ObjectTrack)
            assert obj.pos_w.shape == (t_len, 3)
            assert np.isfinite(obj.pos_w).all()
        for gr in track.grasps:
            assert isinstance(gr, GraspConstraint)
            assert gr.obj_name in obj_map
            assert gr.active.shape == (t_len,)


def test_dsl_deterministic_and_morphology_scaling() -> None:
    s1 = generate_scene("unitree_g1", "loco_stop", seed=123, stage="walk_to_stop")
    s2 = generate_scene("unitree_g1", "loco_stop", seed=123, stage="walk_to_stop")
    assert np.array_equal(s1.robots[0].sparse5_pos, s2.robots[0].sparse5_pos)
    assert np.array_equal(s1.robots[0].sparse5_quat, s2.robots[0].sparse5_quat)

    # Taller H2 (1.83m) should walk farther and stand higher than G1 (1.29m) with same seed
    g1_walk = generate_scene("unitree_g1", "loco_stop", seed=42, stage="walk_to_stop").robots[0]
    h2_walk = generate_scene("unitree_h2", "loco_stop", seed=42, stage="walk_to_stop").robots[0]
    assert float(h2_walk.sparse5_pos[0, 0, 2]) > float(g1_walk.sparse5_pos[0, 0, 2]) + 0.20
    g1_dist = float(np.linalg.norm(g1_walk.sparse5_pos[-1, 0, :2] - g1_walk.sparse5_pos[0, 0, :2]))
    h2_dist = float(np.linalg.norm(h2_walk.sparse5_pos[-1, 0, :2] - h2_walk.sparse5_pos[0, 0, :2]))
    assert h2_dist > g1_dist


def _assert_rigid_grasps(scene: SceneSpec, pos_tol: float = 1e-6, ori_tol_rad: float = 1e-5) -> None:
    obj_map = {o.name: o for o in scene.objects}
    for track in scene.robots:
        for gr in track.grasps:
            obj = obj_map[gr.obj_name]
            act = gr.active
            if not np.any(act):
                continue
            w_idx = 2 if gr.hand == "left" else 3
            exp_p = obj.pos_w[act] + quat_rotate_vec(obj.quat_w[act], np.broadcast_to(gr.local_pos, (int(act.sum()), 3)))
            exp_q = quat_mul_wxyz(obj.quat_w[act], np.broadcast_to(gr.local_quat, (int(act.sum()), 4)))
            pos_err = float(np.linalg.norm(track.sparse5_pos[act, w_idx] - exp_p, axis=-1).max())
            dots = np.clip(np.abs(np.sum(track.sparse5_quat[act, w_idx] * exp_q, axis=-1)), 0.0, 1.0)
            ori_err = float((2.0 * np.arccos(dots)).max())
            assert pos_err < pos_tol, f"{scene.scene_id}/{gr.hand}/{gr.obj_name}: pos_err={pos_err}"
            assert ori_err < ori_tol_rad, f"{scene.scene_id}/{gr.hand}/{gr.obj_name}: ori_err={ori_err} rad"


def test_rigid_grasp_consistency_and_composite_blend_preservation() -> None:
    # 1. Multi-robot cooperative carry
    coop = generate_multi_robot_coop_scene(["unitree_g1", "agibot_a3"], seed=99, fps=30.0)
    assert len(coop.objects) == 1
    assert coop.objects[0].name == "shared_beam"
    assert len(coop.robots) == 2
    assert {r.robot for r in coop.robots} == {"unitree_g1", "agibot_a3"}
    _assert_rigid_grasps(coop)

    # 2. Articulated hinge door opening (exact rigid wrist orientation along circular arc)
    for robot in ROBOTS:
        door_scene = generate_scene(robot, "articulated_interact", seed=42, fps=30.0, stage="hinge_arc_open")
        assert len(door_scene.robots[0].grasps) == 1
        assert np.any(door_scene.robots[0].grasps[0].active)
        _assert_rigid_grasps(door_scene)

    # 3. Composite pick -> carry transition preserves continuous active grasp across blend frames
    comp = generate_scene("unitree_g1", "composite_task", seed=42, fps=30.0, stage="walk_adjust_pick_carry")
    track = comp.robots[0]
    assert len(track.grasps) == 2
    for gr in track.grasps:
        idx_on = np.flatnonzero(gr.active)
        assert len(idx_on) > 0
        # Single contiguous active interval (no dropped False gap during pick->carry blend!)
        assert np.array_equal(idx_on, np.arange(idx_on[0], idx_on[-1] + 1))
    _assert_rigid_grasps(comp)


def test_c2_excursion_acceleration_continuity_at_hold_joins() -> None:
    """Verify exact C^2 (zero velocity & zero acceleration) continuity at both hold joins."""
    dt = 1e-4
    times = np.arange(0.0, 4.0 + dt, dt)
    rest = np.array([0.1, 0.2, 0.7], dtype=np.float64)
    wp = [np.array([0.25, 0.30, 0.85]), np.array([0.20, 0.15, 0.65])]
    traj = c2_excursion_with_plateaus(times, rest, [(1.0, 3.0, wp)])

    vel = np.diff(traj, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    # Check right across both hold boundaries t=1.0 (idx 10000) and t=3.0 (idx 30000)
    for boundary_idx in (10000, 30000):
        # 2nd derivative jump across the join vanishes (O(dt) discretization error only, vs O(1) for C^1 CubicSpline)
        acc_jump = float(np.linalg.norm(acc[boundary_idx + 1] - acc[boundary_idx - 2]))
        vel_at_join = float(np.linalg.norm(vel[boundary_idx]))
        assert vel_at_join < 1e-4, f"Non-zero velocity at hold join {boundary_idx}: {vel_at_join}"
        assert acc_jump < 2e-2, f"Discontinuous acceleration at hold join {boundary_idx}: {acc_jump}"


def test_walking_single_support_pelvis_balance() -> None:
    """During single support, pelvis XY stays anchored over the stance foot support region."""
    sc = generate_scene("unitree_g1", "loco_stop", seed=42, fps=30.0, stage="walk_to_stop")
    tr = sc.robots[0]
    pel = tr.sparse5_pos[:, 0, :2]
    lf = tr.sparse5_pos[:, 4, :2]
    rf = tr.sparse5_pos[:, 5, :2]
    ls = tr.contacts.left_stance
    rs = tr.contacts.right_stance

    only_left = ls & (~rs)
    only_right = rs & (~ls)
    assert np.any(only_left) and np.any(only_right)
    # Pelvis stays closer to the stance foot than to the swing foot throughout single support
    assert (np.linalg.norm(pel[only_left] - lf[only_left], axis=-1) < np.linalg.norm(pel[only_left] - rf[only_left], axis=-1)).all()
    assert (np.linalg.norm(pel[only_right] - rf[only_right], axis=-1) < np.linalg.norm(pel[only_right] - lf[only_right], axis=-1)).all()


# ---------------------------------------------------------------------------
# 2. End-to-End roto SQP Solver + MotionLib Compatibility Across All 3 Robots
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ROTO_PYTHON.is_file(), reason="third_party/roto/.venv not installed")
def test_roto_solver_rejects_unconverged_max_iter(tmp_path: Path) -> None:
    """An unconverged SQP (max_iter=1) must be rejected (feasible=False) and NOT saved."""
    out_npz = tmp_path / "unconverged.npz"
    out_json = tmp_path / "res.json"
    driver = f"""
import json
from pathlib import Path
from roto.retarget.config import SqpConfig
from s0_data.agent_synth.roto_solver import build_robot_context, default_sqp_config, solve_and_save_clip

ctx = build_robot_context("unitree_g1")
cfg = SqpConfig(**{{**default_sqp_config().__dict__, "max_iter": 1}})
rec = solve_and_save_clip(
    "unitree_g1", "loco_stop", seed=42, out_path=Path({str(out_npz)!r}),
    fps=30.0, stage="walk_to_stop", ctx=ctx, cfg=cfg, max_retries=0,
)
Path({str(out_json)!r}).write_text(json.dumps(rec), encoding="utf-8")
"""
    proc = subprocess.run([str(ROTO_PYTHON), "-c", driver], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec["status"] == "rejected"
    assert rec["reason"] == "max_iter"
    assert rec["feasibility"]["stationary"] is False
    assert rec["feasibility"]["feasible"] is False
    assert not out_npz.exists()


@pytest.mark.skipif(not ROTO_PYTHON.is_file(), reason="third_party/roto/.venv not installed")
def test_roto_solver_end_to_end_all_three_robots(tmp_path: Path) -> None:
    """Solve walk_to_stop, bimanual_carry_walk, and composite_task across G1, A3, H2 in roto venv
    and verify stationarity, physical feasibility, and MotionLib load_clip_arrays compatibility."""
    cases = [
        ("unitree_g1", "loco_stop", "walk_to_stop", 42),
        ("agibot_a3", "bimanual_carry", "bimanual_carry_walk", 42),
        ("unitree_h2", "composite_task", "walk_adjust_pick_carry", 42),
    ]
    out_json = tmp_path / "results.json"
    driver = f"""
import json
from pathlib import Path
from s0_data.agent_synth.roto_solver import build_robot_context, solve_and_save_clip

cases = {cases!r}
out_dir = Path({str(tmp_path)!r})
recs = []
for robot, family, stage, seed in cases:
    ctx = build_robot_context(robot)
    out_npz = out_dir / f"{{robot}}_{{family}}_{{stage}}.npz"
    rec = solve_and_save_clip(robot, family, seed=seed, out_path=out_npz, fps=30.0, stage=stage, ctx=ctx, max_retries=0)
    recs.append(rec)
Path({str(out_json)!r}).write_text(json.dumps(recs), encoding="utf-8")
"""
    proc = subprocess.run([str(ROTO_PYTHON), "-c", driver], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"roto driver failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    recs = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(recs) == len(cases)

    for (robot, family, stage, _), rec in zip(cases, recs):
        assert rec["status"] == "ok", f"{robot}/{family}/{stage}: {rec}"
        assert rec["reason"] == "stationary", f"{robot}/{family}/{stage}: reason={rec['reason']}"
        feas = rec["feasibility"]
        assert feas["feasible"] is True
        assert feas["stationary"] is True
        assert feas["self_collision_mm"] < 1.0, f"{robot}: self_collision_mm={feas['self_collision_mm']}"
        assert feas["floor_penetration_mm"] < 2.0, f"{robot}: floor_penetration_mm={feas['floor_penetration_mm']}"

        clip_path = Path(rec["path"])
        assert clip_path.is_file()

        # Verify s0_meta fields inside saved .npz
        with np.load(clip_path, allow_pickle=False) as z:
            for req_key in ("fps", "qpos", "joint_names", "joint_pos", "root_pos", "root_quat", "s0_meta"):
                assert req_key in z.files
            meta = json.loads(str(np.asarray(z["s0_meta"]).item()))
            assert meta["subset"] == "agent_synth"
            assert meta["family"] == family
            assert meta["robot"] == robot
            assert isinstance(meta["stages"], list) and len(meta["stages"]) >= 1
            assert "qa" in meta and "feasibility" in meta

        # Verify MotionLib load_clip_arrays loads cleanly for 29-DoF training spec under BOTH roto_npz and auto!
        spec = get_robot_spec(robot)
        for fmt in ("roto_npz", "auto"):
            rp, rq, jp, fps = load_clip_arrays(
                str(clip_path),
                robot_joint_names=spec.joint_names,
                robot_name=spec.name,
                fmt=fmt,
            )
            assert pytest.approx(fps, abs=1e-3) == 30.0
            assert rp.ndim == 2 and rp.shape[1] == 3 and np.isfinite(rp).all()
            assert rq.ndim == 2 and rq.shape == (len(rp), 4) and np.isfinite(rq).all()
            assert jp.ndim == 2 and jp.shape == (len(rp), 29) and np.isfinite(jp).all()
            assert np.allclose(np.linalg.norm(rq, axis=-1), 1.0, atol=1e-4)


@pytest.mark.skipif(not ROTO_PYTHON.is_file(), reason="third_party/roto/.venv not installed")
def test_s0_synth_cli_splits_stability_resume_and_legacy_stage(tmp_path: Path) -> None:
    """Verify disjoint train/heldout dirs, split stability when growing N=2->3, heldout-only
    eval_benchmark loading, strict resume invalidation on seed/fps change, and legacy --clip-types."""
    out_dir = tmp_path / "synth_out"
    argv_2 = [
        "--robot",
        "unitree_g1",
        "--output-dir",
        str(out_dir),
        "--families",
        "static_balance",
        "static_balance",  # intentional duplicate to verify deduplication
        "--num-clips-per-type",
        "2",
        "--workers",
        "2",
        "--seed",
        "7",
    ]
    synth_gen.main(argv_2)

    train_m = out_dir / "train_synth_manifest.json"
    heldout_m = out_dir / "heldout_synth_manifest.json"
    summary_p = out_dir / "synth_summary.json"
    assert train_m.is_file()
    assert heldout_m.is_file()
    assert summary_p.is_file()

    train_entries_2 = parse_manifest(train_m, split="train")
    eval_entries_2 = parse_manifest(heldout_m, split="eval")
    assert len(train_entries_2) == 1
    assert len(eval_entries_2) == 1
    train_paths_2 = {e["path"] for e in train_entries_2}
    eval_paths_2 = {e["path"] for e in eval_entries_2}
    assert train_paths_2.isdisjoint(eval_paths_2)
    assert all("/train/" in p for p in train_paths_2)
    assert all("/heldout/" in p for p in eval_paths_2)
    assert train_entries_2[0]["subset"] == "agent_synth"
    assert eval_entries_2[0]["subset"] == "agent_synth"

    # eval_benchmark --synth-dir MUST load ONLY heldout clips (never train clips!)
    resolved_eval = _resolve_synth_eval_entries(out_dir)
    assert {e["path"] for e in resolved_eval} == eval_paths_2

    # Grow num_clips_per_type from 2 -> 3: existing train & heldout clips MUST stay in same split & resume!
    argv_3 = [
        "--robot",
        "unitree_g1",
        "--output-dir",
        str(out_dir),
        "--families",
        "static_balance",
        "--num-clips-per-type",
        "3",
        "--workers",
        "2",
        "--seed",
        "7",
    ]
    synth_gen.main(argv_3)
    train_entries_3 = parse_manifest(train_m, split="train")
    eval_entries_3 = parse_manifest(heldout_m, split="eval")
    train_paths_3 = {e["path"] for e in train_entries_3}
    eval_paths_3 = {e["path"] for e in eval_entries_3}
    assert train_paths_3.isdisjoint(eval_paths_3)
    assert train_paths_2.issubset(train_paths_3)
    assert eval_paths_2 == eval_paths_3  # idx 1 stays heldout; idx 2 goes to train!
    summary_3 = json.loads(summary_p.read_text(encoding="utf-8"))
    resumed_by_stem = {r["stem"]: bool(r.get("resumed")) for r in summary_3["records"]}
    assert resumed_by_stem["synth_unitree_g1_static_balance_0000"] is True
    assert resumed_by_stem["synth_unitree_g1_static_balance_0001"] is True
    assert resumed_by_stem["synth_unitree_g1_static_balance_0002"] is False

    # A seed change must fail closed until an explicit overwrite, then re-solve.
    argv_seed_change = [
        "--robot",
        "unitree_g1",
        "--output-dir",
        str(out_dir),
        "--families",
        "static_balance",
        "--num-clips-per-type",
        "1",
        "--workers",
        "1",
        "--seed",
        "999",
    ]
    with pytest.raises(subprocess.CalledProcessError):
        synth_gen.main(argv_seed_change)
    synth_gen.main([*argv_seed_change, "--overwrite"])
    summary_seed = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary_seed["ok"] == 1
    assert summary_seed["records"][0].get("resumed") is not True

    # Strict resume invalidation: changing fps MUST re-solve (not return resumed=True)!
    argv_fps_change = [
        "--robot",
        "unitree_g1",
        "--output-dir",
        str(out_dir),
        "--families",
        "static_balance",
        "--num-clips-per-type",
        "1",
        "--workers",
        "1",
        "--seed",
        "999",
        "--fps",
        "25.0",
    ]
    synth_gen.main(argv_fps_change)
    summary_fps = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary_fps["ok"] == 1
    assert summary_fps["records"][0].get("resumed") is not True
    assert pytest.approx(summary_fps["records"][0]["fps"], abs=1e-3) == 25.0

    # Legacy --clip-types single_leg --num-clips-per-type 1 MUST generate exact stage single_leg_balance!
    legacy_dir = tmp_path / "legacy_single_leg"
    synth_gen.main(
        [
            "--robot",
            "unitree_g1",
            "--output-dir",
            str(legacy_dir),
            "--clip-types",
            "single_leg",
            "--num-clips-per-type",
            "1",
            "--workers",
            "1",
            "--seed",
            "11",
        ]
    )
    leg_summary = json.loads((legacy_dir / "synth_summary.json").read_text(encoding="utf-8"))
    assert leg_summary["ok"] == 1
    assert leg_summary["records"][0]["family"] == "static_balance"
    assert leg_summary["records"][0]["stage"] == "single_leg_balance"
    assert leg_summary["records"][0]["stages"] == ["single_leg_balance"]

    # Strict resume invalidation: changing stage for the same output path MUST re-solve!
    proc_stg = subprocess.run(
        [
            str(ROTO_PYTHON),
            str(REPO_ROOT / "s0_data" / "agent_synth" / "roto_solver.py"),
            "--robot",
            "unitree_g1",
            "--output-dir",
            str(legacy_dir),
            "--stage-specs",
            "static_balance:narrow_stance_reach:single_leg",
            "--num-clips-per-type",
            "1",
            "--seed",
            "11",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_stg.returncode == 0, f"stderr:\n{proc_stg.stderr}"
    stg_summary = json.loads((legacy_dir / "synth_summary.json").read_text(encoding="utf-8"))
    assert stg_summary["ok"] == 1
    assert stg_summary["records"][0].get("resumed") is not True
    assert stg_summary["records"][0]["stage"] == "narrow_stance_reach"
