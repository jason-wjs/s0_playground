"""Strict contract, B2-compliance, idle-transition, and cold-replay tests for B2+S0 adapter."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from s0_bridge.runtime.b2_s0_adapter import (
    ADAPTER_ID,
    ENV_ADAPTER_SPEC,
    REFERENCE_MODES,
    RELEASE_MODE_VARIANTS,
    RELEASE_PROFILES,
    B2S0AdapterConfig,
    activate_hrd_b2_s0_adapter,
    build_g1_plus_preview,
    compute_s0_fingerprint,
    eval_v6_open_ramp,
    get_hrd_adapter_stats,
    get_session_adapter_manifest,
    is_pure_grip_command,
    load_and_lock_hrd_replay_config,
    monotonic_open_target_public,
    reset_hrd_adapter_stats,
    resolve_release_variant,
    run_hrd_cold_replay_verified,
    smooth_pure_grip_trajectory,
    verify_adapter_manifest,
    verify_import_provenance,
)
from s0_bridge.agent_api.motion_preview import _StanceOdometry
from s0_data.agent_synth.online import (
    CommandRejectedError,
    OnlineSparse5Compiler,
    OnlineStartState,
    se2_from_pelvis,
)
from s0_dev.b2_audit import audit_exposure_fk, audit_hrd_iter8_b2, decompose_supersonic_errors
from web.composer import compose_world
from web.recording import replay_episode_headless
from web.registry import discover_trackers
from web.session import WebSimSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_t9_yaml() -> Path:
    env_t9 = os.environ.get("T9", "").strip()
    if env_t9 and Path(env_t9).is_file():
        return Path(env_t9).resolve()
    default_p = REPO_ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
    if default_p.is_file():
        return default_p.resolve()
    trackers = discover_trackers("unitree_g1_plus")
    if trackers:
        return Path(trackers[0]["yaml_path"]).resolve()
    if os.environ.get("S0_GATE_A_STRICT", "0") == "1" or os.environ.get("S0_V6_REQUIRE_STRICT", "0") == "1":
        pytest.fail("T9 G1+ policy required in strict mode (set T9=/path/to/policy_s2.yaml)")
    pytest.skip("T9 G1+ policy unavailable")


def _optional_m2_yaml() -> Path | None:
    env_p = os.environ.get("S0_TEST_M2_YAML", "").strip()
    candidates = [
        Path(env_p) if env_p else None,
        Path("/tmp/s0v7_bai_1221/weights/M2_MB4_50/M2_MB4_50.yaml"),
        Path("/home/bai/projects/s0_harness_workspace/v7_results/weights/M2_MB4_50/M2_MB4_50.yaml"),
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# 1. Config, variant resolution, and cryptographic fingerprinting
# ---------------------------------------------------------------------------


def test_release_variant_resolution_and_conflicts():
    assert resolve_release_variant(None, None, strict_b2_contract=False) == ("legacy", "legacy")
    assert resolve_release_variant(None, None, strict_b2_contract=True) == ("v6", "v6.2")
    assert resolve_release_variant("v6", None) == ("v6", "v6.2")
    assert resolve_release_variant("legacy", None) == ("legacy", "legacy")
    for var in RELEASE_MODE_VARIANTS:
        mode, out_var = resolve_release_variant(None, var)
        assert out_var == var
        assert mode == ("legacy" if var == "legacy" else "v6")

    with pytest.raises(ValueError, match="Conflicting"):
        resolve_release_variant("legacy", "v6.2")
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_release_variant("v6", "legacy")
    with pytest.raises(ValueError, match="Unknown release_mode_variant"):
        resolve_release_variant(None, "v99")


def test_adapter_config_serialization_and_fingerprint(tmp_path):
    t9 = _default_t9_yaml()
    cfg_a = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="flow_palm",
        policy_yaml=str(t9),
    )
    assert cfg_a.resolved_g1_plus_flow is True
    assert cfg_a.release_mode == "v6"
    rt = B2S0AdapterConfig.from_json(cfg_a.to_json())
    assert rt == cfg_a

    spec_file = tmp_path / "adapter.json"
    spec_file.write_text(cfg_a.to_json(), encoding="utf-8")
    with patch.dict(os.environ, {ENV_ADAPTER_SPEC: f"@{spec_file}"}):
        assert B2S0AdapterConfig.from_env() == cfg_a

    # Distinct fingerprints across variant, reference_mode, g1_plus_flow, and tracker
    m_v62_fp = cfg_a.manifest_metadata()
    m_v61_fp = compute_s0_fingerprint(policy_yaml=t9, release_mode_variant="v6.1", reference_mode="flow_palm")
    m_v62_base = compute_s0_fingerprint(policy_yaml=t9, release_mode_variant="v6.2", reference_mode="baseline")
    m_v62_odom = compute_s0_fingerprint(policy_yaml=t9, release_mode_variant="v6.2", reference_mode="flow_odom")

    for meta in (m_v62_fp, m_v61_fp, m_v62_base, m_v62_odom):
        assert meta["adapter_id"] == ADAPTER_ID
        assert len(meta["policy_yaml_sha256"]) == 64
        assert len(meta["policy_onnx_sha256"]) == 64
        assert len(meta["preview_code_sha256"]) == 64
        assert len(meta["adapter_code_sha256"]) == 64
        assert len(meta["compiler_code_sha256"]) == 64
        assert len(meta["locomotion_code_sha256"]) == 64
        assert len(meta["s0_fingerprint"]) == 64

    # expected_s0_fingerprint enforcement (pass + fail-closed mismatch)
    cfg_checked = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="flow_palm",
        policy_yaml=str(t9),
        expected_s0_fingerprint=m_v62_fp["s0_fingerprint"],
    )
    assert cfg_checked.manifest_metadata()["s0_fingerprint"] == m_v62_fp["s0_fingerprint"]
    cfg_bad_fp = B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode="flow_palm",
        policy_yaml=str(t9),
        expected_s0_fingerprint="f" * 64,
    )
    with pytest.raises(ValueError, match="Expected s0_fingerprint mismatch"):
        cfg_bad_fp.manifest_metadata()

    fps = {m["s0_fingerprint"] for m in (m_v62_fp, m_v61_fp, m_v62_base, m_v62_odom)}
    assert len(fps) == 4

    # Fail closed on policy_yaml lock mismatch
    other_yaml = tmp_path / "other.yaml"
    other_yaml.write_text("dummy: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="policy_yaml lock mismatch"):
        cfg_a.manifest_metadata(policy_yaml_override=other_yaml)

    m2 = _optional_m2_yaml()
    if m2 is not None:
        m_m2 = compute_s0_fingerprint(policy_yaml=m2, release_mode_variant="v6.2", reference_mode="flow_palm")
        assert m_m2["policy_onnx_sha256"] != m_v62_fp["policy_onnx_sha256"]
        assert m_m2["s0_fingerprint"] != m_v62_fp["s0_fingerprint"]


# ---------------------------------------------------------------------------
# 2. Compiler g1_plus_flow gating across both "unitree_g1" (HRD) and "unitree_g1_plus"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robot_name", ["unitree_g1", "unitree_g1_plus"])
def test_compiler_g1_plus_flow_supports_hrd_and_web_robot_names(robot_name):
    start = OnlineStartState.from_nominal(robot_name)
    c_base = OnlineSparse5Compiler(g1_plus_flow=False)
    c_flow = OnlineSparse5Compiler(g1_plus_flow=True)

    # Lateral carry move triggers side_carry note under g1_plus_flow=True only
    cmd_side = {
        "base_move": {"target_xy": [0.0, 0.45]},
        "hands": {
            "left": {"frame": "pelvis", "waypoints": [{"pos": [0.28, 0.16, 0.05]}]},
            "right": {"frame": "pelvis", "waypoints": [{"pos": [0.28, -0.16, 0.05]}]},
        },
        "duration_s": 2.4,
    }
    t_base = c_base.compile(start, cmd_side)
    t_flow = c_flow.compile(start, cmd_side)
    assert "side_carry" not in t_base.notes
    assert t_flow.notes.get("side_carry") is True
    assert np.all(np.isfinite(t_flow.sparse5_pos_W))
    assert np.all(np.isfinite(t_flow.sparse5_quat_W))

    # Explicit O-frame target preservation: final palm target matches commanded target
    target_pos = [0.35, -0.18, 0.88]
    cmd_reach = {
        "hands": {"right": {"frame": "O", "waypoints": [{"pos": target_pos, "orientation": "inward"}]}},
        "duration_s": 1.0,
    }
    tr = c_flow.compile(start, cmd_reach)
    final_palm = tr.palm_target_pos_W["right"][-1]
    assert float(np.linalg.norm(final_palm - np.array(target_pos))) < 1e-3

    # P0 #3 regression: fine translations during turns MUST be preserved under g1_plus_flow=True
    for xy, turn in (([0.036, 0.0], 25.0), ([-0.03, 0.02], -40.0), ([0.0, 0.001], 75.0)):
        cmd_short_turn = {"base_move": {"target_xy": xy, "turn_deg": turn}, "duration_s": 1.4}
        tr_turn = c_flow.compile(start, cmd_short_turn)
        delta_pelvis_xy = tr_turn.sparse5_pos_O[-1, 0, :2] - tr_turn.sparse5_pos_O[0, 0, :2]
        np.testing.assert_allclose(delta_pelvis_xy, xy, atol=1e-5)

    # P0 #3 regression: loaded-foot restart & sole-spacing guards remain active under g1_plus_flow=True
    for direction in (1, -1):
        st_restart = OnlineStartState.from_nominal(robot_name)
        moving, stance = (4, 5) if direction == 1 else (5, 4)
        for pose in (st_restart.sparse5_pos_O, st_restart.sparse5_pos_W):
            pose[moving, 1] = 0.25 * direction
            pose[stance, 1] = -0.09 * direction
        tr_r = c_flow.compile(
            st_restart, {"base_move": {"turn_deg": -20.0 * direction}, "duration_s": 1.4, "auto_slow": False}
        )
        pos_r = tr_r.sparse5_pos_O
        assert pos_r[:30, moving, 2].max() > 0.05
        np.testing.assert_allclose(pos_r[:30, stance, 2], pos_r[0, stance, 2], atol=1e-6)

        st_walk = OnlineStartState.from_nominal(robot_name)
        target_w = [0.84, 0.03 * direction]
        turn_w = -69.0 * direction
        tr_w = c_flow.compile(
            st_walk, {"duration_s": 3.6, "auto_slow": False, "base_move": {"target_xy": target_w, "turn_deg": turn_w}}
        )
        assert np.linalg.norm(tr_w.sparse5_pos_O[:, 4, :2] - tr_w.sparse5_pos_O[:, 5, :2], axis=1).min() > 0.18
        np.testing.assert_allclose(tr_w.sparse5_pos_O[-1, 0, :2], target_w, atol=1e-5)

    # P0-B regression: forward-flow heuristic MUST NOT override loaded-foot restart guard with auto_slow=True
    for direction in (1, -1):
        st_asym = OnlineStartState.from_nominal(robot_name)
        loaded_idx, unloaded_idx = (4, 5) if direction == 1 else (5, 4)
        for pose in (st_asym.sparse5_pos_O, st_asym.sparse5_pos_W):
            pose[loaded_idx, 0] = 0.0
            pose[loaded_idx, 1] = 0.07 * direction
            pose[unloaded_idx, 0] = 0.0
            pose[unloaded_idx, 1] = -0.20 * direction
        tr_asym = c_flow.compile(
            st_asym,
            {"duration_s": 3.0, "auto_slow": True, "base_move": {"target_xy": [0.80, 0.0]}},
        )
        feet_z = tr_asym.sparse5_pos_O[:, 4:, 2]
        first_lift = int(np.flatnonzero((feet_z > feet_z[0] + 0.01).any(axis=1))[0])
        assert feet_z[first_lift, unloaded_idx - 4] > feet_z[first_lift, loaded_idx - 4] + 0.005

    # P0-A regression: explicit pelvis-frame grip rises with pelvis under g1_plus_flow=True
    crouch = c_flow.compile(
        start,
        {
            "duration_s": 1.5,
            "pelvis_z": 0.62,
            "hands": {
                side: {"frame": "pelvis", "waypoints": [{"pos": [0.30, y, 0.10], "orientation": "inward"}]}
                for side, y in (("left", 0.16), ("right", -0.16))
            },
        },
    )
    st_crouch = OnlineStartState.from_world(robot_name, crouch.sparse5_pos_W[-1], crouch.sparse5_quat_W[-1])
    hands_carry = {"left": {"frame": "pelvis", "grip": "power"}, "right": {"grip": "pinch"}}
    cmd_carry = {"duration_s": 1.4, "pelvis_z": 0.75, "hands": hands_carry}
    tr_carry_orig = c_base.compile(st_crouch, cmd_carry)
    tr_carry_flow = c_flow.compile(st_crouch, cmd_carry)
    left_off = st_crouch.palm_pose_O("left")[0] - st_crouch.sparse5_pos_O[0]
    explicit_carry = {**hands_carry, "left": {**hands_carry["left"], "waypoints": [{"pos": left_off.tolist()}]}}
    tr_carry_ref = c_flow.compile(st_crouch, {**cmd_carry, "hands": explicit_carry})
    np.testing.assert_array_equal(tr_carry_flow.sparse5_pos_W, tr_carry_ref.sparse5_pos_W)
    np.testing.assert_array_equal(tr_carry_flow.sparse5_quat_W, tr_carry_ref.sparse5_quat_W)
    assert tr_carry_flow.finger_schedule == tr_carry_orig.finger_schedule == tr_carry_ref.finger_schedule
    assert tr_carry_flow.palm_target_pos_W["left"][-1, 2] - tr_carry_orig.palm_target_pos_W["left"][-1, 2] == pytest.approx(0.13)
    np.testing.assert_array_equal(tr_carry_flow.palm_target_pos_W["right"], tr_carry_orig.palm_target_pos_W["right"])


def test_compiler_positional_constructor_compatibility():
    """Appending g1_plus_flow after waypoint_release preserves positional constructor semantics."""
    c_pos = OnlineSparse5Compiler(50.0, 1.2, 4.0, 1.4, 2.0, 3.2, 10.0, True, None, False, False, True)
    assert c_pos.waypoint_release is True
    assert c_pos.g1_plus_flow is False


def test_stance_odometry_mounted_lml_hierarchy_parity():
    """P0 #1 regression: mounted free-joint root (e.g. LML mobilebase0_support pos='0 0 0.793') must
    yield identical pelvis height, odometry, and relative foot/wrist FK to an unmounted model."""
    from web.registry import robot_spec
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig
    from scipy.spatial.transform import Rotation

    t9 = _default_t9_yaml()
    cfg_policy = Sparse5PolicyConfig.from_yaml(t9)
    spec = robot_spec("unitree_g1_plus")

    # Unmounted G1+ model
    m_base = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    bids_base = [m_base.body(name).id for name in cfg_policy.sparse5_bodies]
    q_base = np.array([m_base.jnt_qposadr[m_base.joint(name).id] for name in cfg_policy.joint_names], dtype=int)

    # Mounted LML-like model: freejoint root -> mobilebase0_support(pos="0 0 0.793") -> physical pelvis
    parent_spec = mj.MjSpec()
    root_b = parent_spec.worldbody.add_body(name="robot0_pelvis", pos=[0.0, 0.0, 0.0])
    root_b.add_freejoint(name="robot0_floating_base_joint")
    support_b = root_b.add_body(name="mobilebase0_support", pos=[0.0, 0.0, 0.793])
    child_spec = mj.MjSpec.from_file(str(spec.mjcf_path))
    # Remove child's floor plane, freejoint & keyframes so robot0_floating_base_joint is the sole free root
    for g in list(child_spec.worldbody.geoms):
        child_spec.delete(g)
    child_pelvis = child_spec.body("pelvis")
    for j in list(child_pelvis.joints):
        child_spec.delete(j)
    for k in list(child_spec.keys):
        child_spec.delete(k)
    child_pelvis.name = "manipulator_mount"
    child_pelvis.pos = [0.0, 0.0, 0.0]
    parent_spec.attach(child_spec, prefix="robot0_", frame=support_b.add_frame())
    m_mount = parent_spec.compile()
    phys_pelvis_id = int(m_mount.body("robot0_waist_yaw_link").parentid[0])
    bids_mount = [phys_pelvis_id] + [m_mount.body("robot0_" + name).id for name in cfg_policy.sparse5_bodies[1:]]
    q_mount = np.array([m_mount.jnt_qposadr[m_mount.joint("robot0_" + name).id] for name in cfg_policy.joint_names], dtype=int)

    odom_base = _StanceOdometry(m_base, bids_base, q_base)
    odom_mount = _StanceOdometry(m_mount, bids_mount, q_mount)

    # Nonzero roll/pitch/yaw tilt + bent knees/arms across 2 sequential steps
    q0 = np.asarray(cfg_policy.default_joint_pos, dtype=np.float64).copy()
    q1 = q0.copy()
    q1[0] -= 0.15  # hip pitch
    q1[3] += 0.30  # knee bend
    q1[15] += 0.25  # left shoulder pitch
    q1[22] += 0.20  # right shoulder pitch
    att0 = Rotation.from_euler("xyz", [10.0, 15.0, 35.0], degrees=True).as_quat(scalar_first=True)
    att1 = Rotation.from_euler("xyz", [12.0, 18.0, 40.0], degrees=True).as_quat(scalar_first=True)

    for q_cur, att_cur in ((q0, att0), (q1, att1)):
        p_base = odom_base.update(q_cur, att_cur).copy()
        p_mount = odom_mount.update(q_cur, att_cur).copy()
        assert 0.55 < p_mount[2] < 0.90, f"Mounted height broken: {p_mount[2]}"
        np.testing.assert_allclose(p_mount, p_base, atol=1e-10)
        np.testing.assert_allclose(odom_mount.fk.xpos[bids_mount[0]], np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(odom_mount.fk.xpos[bids_mount], odom_base.fk.xpos[bids_base], atol=1e-10)
        np.testing.assert_allclose(odom_mount.fk.xquat[bids_mount], odom_base.fk.xquat[bids_base], atol=1e-10)


# ---------------------------------------------------------------------------
# 3. WebSimSession strict B2 compliance, idle/gaze/timeout transitions & cold replay
# ---------------------------------------------------------------------------


def _run_b2_sequence_and_audit(tmp_path: Path, *, policy_yaml: Path, adapter_cfg: B2S0AdapterConfig):
    ep_dir = tmp_path / f"ep_{adapter_cfg.release_mode_variant}_{adapter_cfg.reference_mode}"
    turns: list[dict] = []
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=0,
        policy_yaml=policy_yaml,
        feedback_mode="b2",
        strict_b2_contract=True,
        b2_s0_adapter=adapter_cfg,
        paused=True,
    ) as sess:
        # Public runtime_meta stays strictly frozen B2 4-key contract
        assert sess.runtime_meta == {
            "obs_audit_mode": "B2",
            "governor_drift_feedback": False,
            "neck_world_stabilize": False,
            "privileged_receipt_fields_stripped": True,
        }
        # Private adapter_manifest stays separate from public observations
        am = get_session_adapter_manifest(sess)
        assert am is not None
        assert am["adapter_id"] == ADAPTER_ID
        assert am["release_mode_variant"] == adapter_cfg.release_mode_variant
        assert am["reference_mode"] == adapter_cfg.reference_mode
        assert am["g1_plus_flow"] is adapter_cfg.resolved_g1_plus_flow
        assert len(am["s0_fingerprint"]) == 64

        obs0 = sess.observe()
        assert "adapter_manifest" not in obs0
        assert "s0_fingerprint" not in obs0
        turns.append(
            {
                "op": "observe",
                "request": {},
                "response": {"status": "ok", **{k: v for k, v in obs0.items() if k != "rgb"}},
            }
        )

        # 1. Stationary reach + grasp close (tests flow_palm active + v6.1 vs v6.2 pure close)
        cmd1 = {
            "hands": {
                "right": {
                    "frame": "O",
                    "waypoints": [{"pos": [0.34, -0.16, 0.88], "orientation": "inward"}],
                }
            },
            "duration_s": 0.8,
        }
        r1 = sess.execute(cmd1, obs0["observation_id"], source="agent")
        assert r1["status"] == "ok"
        turns.append(
            {
                "op": "execute",
                "request": {"command": cmd1, "observation_id": obs0["observation_id"]},
                "response": {k: v for k, v in r1.items() if k != "observation"}
                | {"observation": {k: v for k, v in r1["observation"].items() if k != "rgb"}},
            }
        )

        # 2. Simulate unpaused idle hold ticks (10 ticks = 200 ms) between commands
        for _ in range(10):
            sess._call(sess._idle)
        obs_after_idle = sess.observe()
        turns.append(
            {
                "op": "observe",
                "request": {},
                "response": {"status": "ok", **{k: v for k, v in obs_after_idle.items() if k != "rgb"}},
            }
        )

        # 3. Pure gaze rotation-only command after idle
        cmd_gaze = {"gaze": {"target_O": [0.45, 0.0, 0.85], "stabilize": True}, "duration_s": 0.4}
        r_gaze = sess.execute(cmd_gaze, obs_after_idle["observation_id"], source="agent")
        assert r_gaze["status"] == "ok"
        turns.append(
            {
                "op": "execute",
                "request": {"command": cmd_gaze, "observation_id": obs_after_idle["observation_id"]},
                "response": {k: v for k, v in r_gaze.items() if k != "observation"}
                | {"observation": {k: v for k, v in r_gaze["observation"].items() if k != "rgb"}},
            }
        )

        # 4. Pure close (grip="power")
        cmd_close = {"hands": {"right": {"grip": "power"}}, "duration_s": 0.6}
        r_close = sess.execute(cmd_close, r_gaze["observation"]["observation_id"], source="agent")
        assert r_close["status"] == "ok"
        turns.append(
            {
                "op": "execute",
                "request": {"command": cmd_close, "observation_id": r_gaze["observation"]["observation_id"]},
                "response": {k: v for k, v in r_close.items() if k != "observation"}
                | {"observation": {k: v for k, v in r_close["observation"].items() if k != "rgb"}},
            }
        )

        # 5. Another idle pause (5 ticks = 100 ms) + pure open release
        for _ in range(5):
            sess._call(sess._idle)
        obs_pre_open = sess.observe()
        turns.append(
            {
                "op": "observe",
                "request": {},
                "response": {"status": "ok", **{k: v for k, v in obs_pre_open.items() if k != "rgb"}},
            }
        )
        cmd_open = {"hands": {"right": {"grip": "open"}}, "duration_s": 0.6}
        r_open = sess.execute(cmd_open, obs_pre_open["observation_id"], source="agent")
        assert r_open["status"] == "ok"
        assert r_open["fell"] is False
        turns.append(
            {
                "op": "execute",
                "request": {"command": cmd_open, "observation_id": obs_pre_open["observation_id"]},
                "response": {k: v for k, v in r_open.items() if k != "observation"}
                | {"observation": {k: v for k, v in r_open["observation"].items() if k != "rgb"}},
            }
        )

        saved = sess.save_episode(ep_dir)
        runtime_meta = dict(sess.runtime_meta)

    # Audit frozen HRD B2 contract + exposure FK + supersonic decomposition
    b2_res = audit_hrd_iter8_b2(turns, runtime_meta)
    assert b2_res["passed"], f"HRD B2 audit failed: {b2_res}"
    fk_res = audit_exposure_fk(turns, saved)
    assert fk_res["passed"], f"Exposure FK audit failed: {fk_res}"
    sup = decompose_supersonic_errors(saved)
    assert sup["commands_analyzed"] >= 1

    # Bit-exact 0.0 cold replay
    rep = replay_episode_headless(saved)
    assert rep["max_qpos_diff"] == 0.0, f"Expected bit-exact 0.0 cold replay, got {rep['max_qpos_diff']}"
    return saved, rep


def test_websim_strict_b2_flow_palm_and_cold_replay_t9(tmp_path):
    t9 = _default_t9_yaml()
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    saved, _ = _run_b2_sequence_and_audit(tmp_path, policy_yaml=t9, adapter_cfg=cfg)

    # Tampered s0_fingerprint must fail closed on cold replay
    mpath = saved / "manifest.json"
    orig_manifest = json.loads(mpath.read_text(encoding="utf-8"))

    # 1. Tampered s0_fingerprint
    m_bad_fp = json.loads(json.dumps(orig_manifest))
    m_bad_fp["adapter_manifest"]["s0_fingerprint"] = "0" * 64
    mpath.write_text(json.dumps(m_bad_fp), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match payload digest|s0_fingerprint mismatch"):
        replay_episode_headless(saved)

    # 2. Tampered nested provenance field while preserving s0_fingerprint
    m_bad_nested = json.loads(json.dumps(orig_manifest))
    m_bad_nested["adapter_manifest"]["policy_onnx_sha256"] = "1" * 64
    mpath.write_text(json.dumps(m_bad_nested), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match payload digest"):
        replay_episode_headless(saved)

    # 3. Deleted or nulled adapter_manifest must fail closed (never fail open)
    m_null = json.loads(json.dumps(orig_manifest))
    m_null["adapter_manifest"] = None
    mpath.write_text(json.dumps(m_null), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing adapter_manifest"):
        replay_episode_headless(saved)

    m_del = json.loads(json.dumps(orig_manifest))
    del m_del["adapter_manifest"]
    mpath.write_text(json.dumps(m_del), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing adapter_manifest"):
        replay_episode_headless(saved)

    # Restore valid manifest
    mpath.write_text(json.dumps(orig_manifest), encoding="utf-8")
    assert replay_episode_headless(saved)["max_qpos_diff"] == 0.0


def test_websim_strict_b2_flow_palm_and_cold_replay_m2_mb4_50(tmp_path):
    m2 = _optional_m2_yaml()
    if m2 is None:
        pytest.skip("M2_MB4_50 weights not present on this host")
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(m2))
    saved, _ = _run_b2_sequence_and_audit(tmp_path, policy_yaml=m2, adapter_cfg=cfg)

    # Cross-tracker replay mismatch (trying to replay M2 episode with T9) must fail closed
    t9 = _default_t9_yaml()
    with pytest.raises(ValueError, match="Tracker checksum mismatch"):
        replay_episode_headless(saved, policy_yaml=t9)


def test_websim_v61_vs_v62_pure_close_smoothing_distinction():
    t9 = _default_t9_yaml()
    smooth_flags: dict[str, tuple[bool, bool]] = {}
    for var in ("legacy", "v6.1", "v6.2"):
        cfg = B2S0AdapterConfig(release_mode_variant=var, reference_mode="flow_palm", policy_yaml=str(t9))
        with WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=0,
            policy_yaml=t9,
            feedback_mode="b2",
            strict_b2_contract=True,
            b2_s0_adapter=cfg,
            paused=True,
        ) as sess:
            obs = sess.observe()
            # Compile pure close vs pure open
            _, traj_close, _ = sess._call(
                lambda: sess._compile({"hands": {"right": {"grip": "power"}}, "duration_s": 0.6}, obs["observation_id"], agent=True)
            )
            _, traj_open, _ = sess._call(
                lambda: sess._compile({"hands": {"right": {"grip": "open"}}, "duration_s": 0.6}, obs["observation_id"], agent=True)
            )
            smooth_flags[var] = (
                bool(traj_close.notes.get("pure_grip_smooth", False)),
                bool(traj_open.notes.get("pure_grip_smooth", False)),
            )
    assert smooth_flags["legacy"] == (False, False)
    assert smooth_flags["v6.1"] == (True, True)
    assert smooth_flags["v6.2"] == (False, True)


def test_websim_flow_palm_origin_shift_pure_open_and_budget_timeout():
    """Verify non-zero origin_shift reconciliation during pure-open smoothing and clean budget exhaustion."""
    t9 = _default_t9_yaml()
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=0,
        policy_yaml=t9,
        feedback_mode="b2",
        strict_b2_contract=True,
        sim_time_budget_s=1.2,
        b2_s0_adapter=cfg,
        paused=True,
    ) as sess:
        obs = sess.observe()
        # Inject synthetic accumulated origin_shift (e.g. 25 cm after long walk) into preview & governor
        def _check_reconcile():
            assert sess.preview is not None and sess.preview.palm_feedback
            shift = np.array([0.25, -0.18], dtype=np.float64)
            sess.preview.origin_shift[:] = shift
            shifted_frame = sess.governor._last_safe_frame.copy()
            shifted_frame[:, :2] += shift
            sess.governor._last_safe_frame = shifted_frame
            # Must NOT reject with SPEED_LIMIT or shift compiled trajectory by 25 cm!
            _, traj, _ = sess._compile(
                {"hands": {"right": {"grip": "open"}}, "duration_s": 0.6},
                obs["observation_id"],
                agent=True,
            )
            assert traj.notes.get("pure_grip_smooth") is True
            delta_xy = np.linalg.norm(traj.sparse5_pos_W[-1, 0, :2] - traj.sparse5_pos_W[0, 0, :2])
            assert delta_xy < 0.05, f"Unreconciled origin_shift leaked into pure-open delta_xy={delta_xy:.4f} m"
            # Restore clean shift before stepping budget test
            sess.preview.origin_shift[:] = 0.0
            sess.governor._last_safe_frame[:, :2] -= shift

        sess._call(_check_reconcile)

        # Exhaust finite sim_time_budget_s cleanly without errors
        r1 = sess.execute(
            {"hands": {"right": {"grip": "power"}}, "duration_s": 0.8},
            obs["observation_id"],
            source="agent",
        )
        assert r1["status"] == "ok"
        r2 = sess.execute(
            {"hands": {"right": {"grip": "open"}}, "duration_s": 0.8},
            r1["observation"]["observation_id"],
            source="agent",
        )
        assert r2["status"] in ("ok", "stopped")
        r3 = sess.execute(
            {"hands": {"right": {"grip": "open"}}, "duration_s": 0.6},
            r2["observation"]["observation_id"],
            source="agent",
        )
        assert r3["status"] == "stopped"
        assert r3["stop_reason"] == "step_budget_exhausted"


def test_websim_default_t9_path_bit_exact_and_non_b2_rejection(tmp_path):
    """Default WebSimSession (without adapter args) is bit-exact identical to explicit baseline v6.2,
    and passing b2_s0_adapter rejects non-B2 / non-strict sessions fail-closed."""
    t9 = _default_t9_yaml()
    cfg_base = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="baseline", policy_yaml=str(t9))

    # P1-8 & P1-D: explicit b2_s0_adapter AND direct flow/preview args fail closed outside strict B2
    for bad_kwargs in (
        dict(feedback_mode="b0", strict_b2_contract=False, b2_s0_adapter=cfg_base),
        dict(feedback_mode="b0", strict_b2_contract=False, reference_mode="flow_palm"),
        dict(feedback_mode="b2", strict_b2_contract=False, reference_mode="flow_palm"),
        dict(feedback_mode="b2", strict_b2_contract=False, g1_plus_flow=True),
    ):
        with pytest.raises(ValueError, match="strict_b2_contract"):
            WebSimSession(
                robot="unitree_g1_plus",
                hand_id="dex3_1",
                scene="empty_sandbox",
                seed=0,
                policy_yaml=t9,
                paused=True,
                **bad_kwargs,
            )

    def _rollout(use_adapter: bool):
        with WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=7,
            policy_yaml=t9,
            feedback_mode="b2",
            strict_b2_contract=True,
            b2_s0_adapter=cfg_base if use_adapter else None,
            paused=True,
        ) as sess:
            assert sess.reference_mode == "baseline"
            assert sess.g1_plus_flow is False
            assert sess.preview is None
            assert sess.release_mode == "v6"
            assert sess.release_mode_variant == "v6.2"
            obs0 = sess.observe()
            r1 = sess.execute(
                {"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.33, -0.17, 0.86], "orientation": "inward"}]}}, "duration_s": 0.6},
                obs0["observation_id"],
                source="agent",
            )
            r2 = sess.execute(
                {"hands": {"right": {"grip": "power"}}, "duration_s": 0.5},
                r1["observation"]["observation_id"],
                source="agent",
            )
            r3 = sess.execute(
                {"hands": {"right": {"grip": "open"}}, "duration_s": 0.5},
                r2["observation"]["observation_id"],
                source="agent",
            )
            assert r3["status"] == "ok"
            return np.array([f["qpos"] for f in sess.frames]), np.array([f["ctrl"] for f in sess.frames])

    q_def, c_def = _rollout(False)
    q_adp, c_adp = _rollout(True)
    assert np.array_equal(q_def, q_adp)
    assert np.array_equal(c_def, c_adp)
    # NB-2: Verify bit-exact equivalence against pinned cf79dca golden rollout when using frozen T9
    t9_onnx_sha = compute_s0_fingerprint(policy_yaml=t9, release_mode_variant="v6.2", reference_mode="baseline")[
        "policy_onnx_sha256"
    ]
    if t9_onnx_sha == "422c0f346b82425ec5ca5de5639d36b0633ddfa1cb15e02e658a1af88407185f":
        q_sha = hashlib.sha256(np.ascontiguousarray(q_def, dtype=np.float64).tobytes()).hexdigest()
        c_sha = hashlib.sha256(np.ascontiguousarray(c_def, dtype=np.float64).tobytes()).hexdigest()
        assert q_sha == "d572603e450a1d4063f19e68b6cc47aa74f7fab8c0f994558efc706b85b06408"
        assert c_sha == "8c87ad0ec69b779a137981cdfeab85aff6438a16ca32499563531b4b519efbc0"


def test_websim_v7_manifest_tamper_with_null_tracker_yaml_and_override(tmp_path):
    """P1-A regression: nulling tracker_yaml + deleting adapter_manifest with a valid policy_yaml
    override MUST still fail closed on V7 recordings."""
    t9 = _default_t9_yaml()
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=5,
        policy_yaml=t9,
        feedback_mode="b2",
        strict_b2_contract=True,
        b2_s0_adapter=cfg,
        paused=True,
    ) as sess:
        obs0 = sess.observe()
        r1 = sess.execute({"hands": {"right": {"grip": "power"}}, "duration_s": 0.5}, obs0["observation_id"], source="agent")
        assert r1["status"] == "ok"
        ep_dir = sess.save_episode(tmp_path / "ep_p1a")

    mpath = ep_dir / "manifest.json"
    orig_manifest = json.loads(mpath.read_text(encoding="utf-8"))

    # Case 1: null tracker_yaml + delete adapter_manifest + keep manifest_format + pass valid policy_yaml override
    m1 = dict(orig_manifest)
    m1["tracker_yaml"] = None
    m1.pop("adapter_manifest", None)
    mpath.write_text(json.dumps(m1, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing tracker_yaml|Missing recorded adapter_manifest"):
        replay_episode_headless(ep_dir, policy_yaml=t9)

    # Case 2: also strip manifest_format while reference_mode stays flow_palm + valid policy_yaml override
    m2 = dict(orig_manifest)
    m2["tracker_yaml"] = None
    m2.pop("manifest_format", None)
    m2.pop("adapter_manifest", None)
    mpath.write_text(json.dumps(m2, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing adapter_manifest"):
        replay_episode_headless(ep_dir, policy_yaml=t9)

    # Case 3 (Round 3 P1-A): baseline V7 recording stripping manifest_format, adapter_manifest,
    # and release_mode_variant MUST STILL fail closed (both g1_plus_flow=False and True)
    cfg_base = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="baseline", policy_yaml=str(t9))
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=6,
        policy_yaml=t9,
        feedback_mode="b2",
        strict_b2_contract=True,
        b2_s0_adapter=cfg_base,
        paused=True,
    ) as sess_b:
        obs0 = sess_b.observe()
        rb = sess_b.execute({"hands": {"right": {"grip": "power"}}, "duration_s": 0.5}, obs0["observation_id"], source="agent")
        assert rb["status"] == "ok"
        ep_base = sess_b.save_episode(tmp_path / "ep_p1a_base")

    mb_path = ep_base / "manifest.json"
    orig_base = json.loads(mb_path.read_text(encoding="utf-8"))
    for flow_val in (False, True):
        m3 = dict(orig_base)
        m3.pop("manifest_format", None)
        m3.pop("adapter_manifest", None)
        m3.pop("release_mode_variant", None)
        m3["g1_plus_flow"] = flow_val
        mb_path.write_text(json.dumps(m3, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="Missing adapter_manifest"):
            replay_episode_headless(ep_base)


def test_websim_baseline_recovery_anchor_preserved_on_zero_tick_cancel(tmp_path):
    """P1-C regression: zero-tick cancellation must not discard an active baseline recovery anchor."""
    t9 = _default_t9_yaml()
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=4,
        policy_yaml=t9,
        feedback_mode="b2",
        strict_b2_contract=True,
        paused=True,
    ) as sess:
        obs0 = sess.observe()
        # Crouch with both open hands extended forward so a rising step triggers recover_open (trim != None)
        r0 = sess.execute(
            {
                "pelvis_z": 0.64,
                "hands": {
                    "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.16, 0.76], "orientation": "inward"}]},
                    "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.76], "orientation": "inward"}]},
                },
                "duration_s": 0.8,
            },
            obs0["observation_id"],
            source="agent",
        )
        assert r0["status"] == "ok"
        r1 = sess.execute(
            {"pelvis_z": 0.76, "base_move": {"target_xy": [-0.15, 0.0]}, "duration_s": 1.2},
            r0["observation"]["observation_id"],
            source="agent",
        )
        assert r1["status"] == "ok"
        assert sess._anchor is not None and sess._anchor.trim is not None
        anchor_before = sess._anchor
        sess.cancel()
        rc = sess.execute(
            {"hands": {"right": {"grip": "power"}}, "duration_s": 0.5},
            r1["observation"]["observation_id"],
            source="agent",
        )
        assert rc["status"] == "cancelled" and rc["steps_executed"] == 0
        assert sess._anchor is anchor_before
        sess.clear_cancel()
        sess._call(lambda: [sess._idle() for _ in range(5)])
        ep_dir = sess.save_episode(tmp_path / "ep_p1c")

    rep = replay_episode_headless(ep_dir)
    assert rep["max_qpos_diff"] == 0.0


def test_websim_zero_tick_cancel_and_push_budget_cold_replay(tmp_path):
    """P1-3 & P1-4 regressions: zero-tick cancellation does not mutate preview state,
    and apply_push respects sim_time_budget_s with bit-exact 0.0 cold replay."""
    t9 = _default_t9_yaml()
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=3,
        policy_yaml=t9,
        feedback_mode="b2",
        strict_b2_contract=True,
        sim_time_budget_s=1.0,
        b2_s0_adapter=cfg,
        paused=True,
    ) as sess:
        obs0 = sess.observe()
        r1 = sess.execute(
            {"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.87], "orientation": "inward"}]}}, "duration_s": 0.6},
            obs0["observation_id"],
            source="agent",
        )
        assert r1["status"] == "ok"
        prev_palm_corr = sess.preview.palm_corr.copy()
        prev_active = sess.preview.palm_active.copy()
        # Trigger zero-tick cancel on next command
        sess.cancel()
        rc = sess.execute(
            {"hands": {"right": {"grip": "open"}}, "duration_s": 0.5},
            r1["observation"]["observation_id"],
            source="agent",
        )
        assert rc["status"] == "cancelled" and rc["steps_executed"] == 0
        np.testing.assert_array_equal(sess.preview.palm_corr, prev_palm_corr)
        np.testing.assert_array_equal(sess.preview.palm_active, prev_active)
        sess.clear_cancel()

        # Apply push exceeding remaining budget (1.0 s budget, 0.6 s already spent -> 20 ticks left)
        sess.apply_push([5.0, 0.0, 0.0], duration_s=1.0)
        assert sess._call(sess._budget_exhausted) is True
        # Second push after exhaustion must execute 0 ticks cleanly
        frames_before = len(sess.frames)
        sess.apply_push([5.0, 0.0, 0.0], duration_s=0.4)
        assert len(sess.frames) == frames_before

        ep_dir = sess.save_episode(tmp_path / "ep_cancel_push")

    rep = replay_episode_headless(ep_dir)
    assert rep["max_qpos_diff"] == 0.0


# ---------------------------------------------------------------------------
# 4. HRD single-entry adapter parity test (synthetic HRD module + real G1+ MuJoCo model)
# ---------------------------------------------------------------------------


def test_activate_hrd_b2_s0_adapter_full_lifecycle_and_dojo_mro(monkeypatch, tmp_path):
    """Verify activate_hrd_b2_s0_adapter handles LML + Dojo MRO (is_idle capture!), dry-run purity,
    pure-gaze landing preservation, relaxed-hand deferral, B0 rejection, nested guard, and sidecar."""
    t9 = _default_t9_yaml()
    from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig
    from s0_bridge.agent_api.schema import Sparse5Frame
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig

    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, legacy_dex3=False)
    model = world.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    cfg_policy = Sparse5PolicyConfig.from_yaml(t9)
    bids = tuple(model.body(name).id for name in cfg_policy.sparse5_bodies)
    q_adr = np.array([model.jnt_qposadr[model.joint(name).id] for name in cfg_policy.joint_names], dtype=int)

    fake_hrd = types.ModuleType("hrd")
    fake_hrd_g1 = types.ModuleType("hrd.g1plus")
    fake_hrd_g1_sess = types.ModuleType("hrd.g1plus.session")
    fake_hrd_verify = types.ModuleType("hrd.verify")
    fake_hrd_iso = types.ModuleType("hrd.verify.isolation")

    class FakeIsolationError(Exception):
        pass

    def fake_validate_public_command(cmd):
        if not isinstance(cmd, dict) or not cmd:
            raise FakeIsolationError("invalid")
        return dict(cmd)

    fake_hrd_iso.IsolationError = FakeIsolationError
    fake_hrd_iso.validate_public_command = fake_validate_public_command

    class FakeEnv:
        def __init__(self):
            self._model = model
            self._data = data
            self.sparse5_body_ids = bids
            self.step_count = 0
            self.neck_calls: list = []
            self.neck = types.SimpleNamespace(command=lambda g, f: self.neck_calls.append(g))

        def read_proprio(self):
            return {
                "q_29": data.qpos[q_adr].astype(np.float32).copy(),
                "root_quat_wxyz": data.xquat[bids[0]].astype(np.float64).copy(),
                "hand_left_q_7": np.zeros(7, dtype=np.float32),
                "hand_right_q_7": np.array([0.0, 0.25, 0.0, -0.5, -0.5, -0.5, -0.5], dtype=np.float32),
            }

        def read_sparse5_world(self):
            return data.xpos[list(bids)].copy(), data.xquat[list(bids)].copy()

    class FakeGazeCompiler(OnlineSparse5Compiler):
        def __init__(self, session):
            super().__init__(fps=50.0, max_duration_s=10.0)
            self.session = session
            self.lookahead = None
            self.tick = 0

        def compile(self, start, command, **kwargs):
            return super().compile(start, command, **kwargs)

    class FakeG1PlusRuntime:
        def _init_policy(self):
            self.compiler = FakeGazeCompiler(self)
            self._policy = types.SimpleNamespace(cfg=cfg_policy, W=10)
            self._governor = AgentCommandGovernor(
                GovernorConfig(enable_drift_feedback=False, window_steps=10)
            )
            return cfg_policy

        def _initial_hold(self):
            pos, quat = self._env.read_sparse5_world()
            if not hasattr(self, "_heading"):
                self._heading = se2_from_pelvis(np.zeros(3), quat[0])
            pos = pos.copy()
            pos[:, :2] -= pos[0, :2].copy()
            pos, quat = self._heading.world_to_O_pose(pos, quat)
            return np.concatenate([pos, quat], axis=-1).astype(np.float32)

        def _prepare_motion(self, command_dict, observation_id, *, preview=False):
            pos, quat = self._env.read_sparse5_world()
            pos = pos.copy()
            pos[:, :2] -= pos[0, :2].copy()
            pos, quat = self._heading.world_to_O_pose(pos, quat)
            pos[:, :2] += self._hold_kp_6x7[0, :2]
            start = OnlineStartState.from_world("unitree_g1", pos, quat)
            traj = self.compiler.compile(start, command_dict)
            return start, traj

        def _step_single_tick(self, ref_win, **kwargs):
            # Mirror real hrd/g1plus/session.py:519-525 lookahead replacement
            frames = getattr(self.compiler, "lookahead", None)
            if frames is not None and not kwargs.get("is_idle"):
                indices = np.minimum(self.compiler.tick + np.arange(len(ref_win)), len(frames) - 1)
                ref_win = frames[indices]
                self.compiler.tick += 1
            return super()._step_single_tick(ref_win, **kwargs)

        def _close_impl(self):
            return {"closed": True}

    class FakeDojoSparse5Session:
        """Mirrors real HRD DojoSparse5Session._step_single_tick which overwrites is_idle=False."""

        def _step_single_tick(self, ref_win, **kwargs):
            return super()._step_single_tick(
                ref_win, is_idle=False, record_telemetry=False, check_visibility=False
            )

    class FakeG1PlusControl:
        def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False):
            self._last_ref_win = ref_win.copy()
            self._last_record_telemetry = record_telemetry
            self._governor.ingest(
                Sparse5Frame(keypoints=ref_win[0], future_keypoints=ref_win, timestamp_s=0.0, seq=1, hold=0.0),
                now_s=0.0,
            )
            self._env.step_count += 1
            return {"stepped": True}

    fake_hrd_g1_sess._G1PlusRuntime = FakeG1PlusRuntime
    fake_hrd_g1_sess._G1PlusControl = FakeG1PlusControl
    fake_hrd_g1_sess._GazeCompiler = FakeGazeCompiler
    fake_hrd.g1plus = fake_hrd_g1
    fake_hrd_g1.session = fake_hrd_g1_sess
    fake_hrd.verify = fake_hrd_verify
    fake_hrd_verify.isolation = fake_hrd_iso

    monkeypatch.setitem(sys.modules, "hrd", fake_hrd)
    monkeypatch.setitem(sys.modules, "hrd.g1plus", fake_hrd_g1)
    monkeypatch.setitem(sys.modules, "hrd.g1plus.session", fake_hrd_g1_sess)
    monkeypatch.setitem(sys.modules, "hrd.verify", fake_hrd_verify)
    monkeypatch.setitem(sys.modules, "hrd.verify.isolation", fake_hrd_iso)

    from harness.session import HarnessSession

    class FakeDojoSession(FakeG1PlusRuntime, FakeDojoSparse5Session, FakeG1PlusControl):
        def __init__(self, policy_yaml, *, obs_audit_mode="B2", tool_profile="h3", record_dir=None):
            self.policy_yaml = policy_yaml
            self.obs_audit_mode = obs_audit_mode
            self.tool_profile = tool_profile
            self.record_dir = record_dir
            self._env = FakeEnv()
            self._grip_mode = {"left": "open", "right": "power"}
            self._hand_posture = {"left": "open", "right": "closed"}
            self._hand_ramps = {"left": None, "right": None}
            self._hand_targets = {"left": np.zeros(7, dtype=np.float32), "right": np.ones(7, dtype=np.float32) * -0.4}
            self._last_grip_change_step = 0

        def _budget_exhausted(self):
            return False

        def _get_hand_target_7(self, side):
            return self._hand_targets[side]

        def _set_hand_target_7(self, side, q7):
            self._hand_targets[side] = q7.copy()

    orig_init = FakeG1PlusRuntime._init_policy
    orig_apply = HarnessSession._apply_grip

    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    reset_hrd_adapter_stats()

    with activate_hrd_b2_s0_adapter(cfg):
        # P2-2: nested activation must raise RuntimeError
        with pytest.raises(RuntimeError, match="already active"):
            with activate_hrd_b2_s0_adapter(cfg):
                pass

        # P1-8: B0 session must fail closed; NB-4: H2 session must also fail closed
        sess_b0 = FakeDojoSession(t9, obs_audit_mode="B0")
        with pytest.raises(ValueError, match="obs_audit_mode='B2'"):
            sess_b0._init_policy()
        sess_h2 = FakeDojoSession(t9, obs_audit_mode="B2", tool_profile="h2")
        with pytest.raises(ValueError, match="tool_profile='h3'"):
            sess_h2._init_policy()

        rec_dir = tmp_path / "dojo_rec"
        rec_dir.mkdir()
        sess = FakeDojoSession(t9, obs_audit_mode="B2", record_dir=rec_dir)
        sess._init_policy()
        assert sess.compiler.g1_plus_flow is True
        # P1-6: private adapter_manifest.json sidecar persisted in record_dir
        sidecar = json.loads((rec_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
        verify_adapter_manifest(sidecar, get_session_adapter_manifest(sess))

        # Call #1 pre-settle: preview must stay None during settle ticks
        sess._hold_kp_6x7 = sess._initial_hold()
        sess._governor.reset(sess._hold_kp_6x7, now_s=0.0)
        assert sess._b2_s0_preview is None
        win = np.repeat(sess._hold_kp_6x7[None], 11, axis=0)
        sess._step_single_tick(win, is_idle=False)
        assert get_hrd_adapter_stats()["preview_condition_ticks"] == 0

        # Call #2 post-settle: preview initializes cleanly
        sess._hold_kp_6x7 = sess._initial_hold()
        assert sess._b2_s0_preview is not None

        # P1-1: Dry-run preview=True with gaze + observe_at MUST be 100% side-effect free
        sess._prepare_motion(
            {
                "hands": {"right": {"grip": "open"}},
                "gaze": {"yaw_deg": 15.0},
                "observe_at": [0.5],
                "duration_s": 0.6,
            },
            None,
            preview=True,
        )
        assert get_hrd_adapter_stats()["preview_begin_calls"] == 0
        assert get_hrd_adapter_stats()["pure_grip_smooth_triggers"] == 0
        assert sess._env.neck_calls == []
        assert sess.compiler.lookahead is None
        assert sess._b2_s0_last_compiled is None

        # Real execution preview=False triggers pure-open smoothing + preview.begin()
        _, traj_open = sess._prepare_motion(
            {"hands": {"right": {"grip": "open"}}, "duration_s": 0.6}, None, preview=False
        )
        assert traj_open.notes.get("pure_grip_smooth") is True
        assert get_hrd_adapter_stats()["preview_begin_calls"] == 1
        assert get_hrd_adapter_stats()["pure_grip_smooth_triggers"] == 1

        # P0 #2: Real Dojo MRO preserves is_idle=True for preview.condition AND preserves record_telemetry=False!
        sess._step_single_tick(win, is_idle=False)
        sess._step_single_tick(win, is_idle=True)
        sess._step_single_tick(win, is_idle=True)
        stats = get_hrd_adapter_stats()
        assert stats["preview_condition_ticks"] == 3
        assert stats["preview_idle_ticks"] == 2
        assert sess._last_record_telemetry is False

        # P1-2: Pure gaze after completed landing uses unshifted landed pose (not stale _hold_kp_6x7)
        landed_pose = sess._hold_kp_6x7.copy()
        landed_pose[:, 2] -= 0.04
        sess._b2_s0_preview.landing = np.repeat(landed_pose[None], 11, axis=0)
        sess._b2_s0_preview.previous = np.repeat(landed_pose[None], 11, axis=0)
        sess._b2_s0_preview.origin_shift[:] = np.array([0.05, -0.03])
        sess._b2_s0_preview.previous[:, :, :2] += sess._b2_s0_preview.origin_shift
        _, traj_gaze = sess._prepare_motion({"gaze": {"yaw_deg": 10.0}, "duration_s": 0.4}, None, preview=False)
        np.testing.assert_allclose(traj_gaze.sparse5_pos_W[0, :, 2], landed_pose[:, 2], atol=1e-5)
        np.testing.assert_allclose(traj_gaze.sparse5_pos_W[0, :, :2], landed_pose[:, :2], atol=1e-5)

        # Pure close under v6.2 must NOT trigger pure_grip_smooth
        _, traj_close = sess._prepare_motion(
            {"hands": {"right": {"grip": "power"}}, "duration_s": 0.6}, None, preview=False
        )
        assert not traj_close.notes.get("pure_grip_smooth", False)
        assert get_hrd_adapter_stats()["pure_grip_smooth_triggers"] == 1

        # P2-3: observe_at -> idle -> gaze sequence + rejected gaze leaves stats untouched
        _, traj_obs = sess._prepare_motion(
            {
                "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.33, -0.17, 0.87], "orientation": "inward"}]}},
                "observe_at": [0.5],
                "duration_s": 0.6,
            },
            None,
            preview=False,
        )
        assert sess.compiler.lookahead is not None
        assert len(traj_obs.sparse5_pos_W) < len(sess.compiler.lookahead)
        sess._step_single_tick(win, is_idle=False)
        sess.compiler.lookahead = None
        sess._step_single_tick(win, is_idle=True)
        _, _ = sess._prepare_motion({"gaze": {"yaw_deg": 5.0}, "duration_s": 0.4}, None, preview=False)
        before_rej = get_hrd_adapter_stats()
        sess._env.neck.command = lambda g, f: (_ for _ in ()).throw(ValueError("bad gaze"))
        with pytest.raises(CommandRejectedError, match="bad gaze"):
            sess._prepare_motion(
                {"hands": {"right": {"grip": "open"}}, "gaze": {"yaw_deg": 10.0}, "duration_s": 0.6},
                None,
                preview=False,
            )
        assert get_hrd_adapter_stats() == before_rej

        # P1-7: Active 15-tick V6 release is NOT interrupted by automatic relaxed transition
        HarnessSession._apply_grip(sess, "right", "open")
        assert sess._hand_ramps["right"]["kind"] == "v6_open"
        HarnessSession._ensure_hand_posture(sess, "right", "relaxed", ticks=12)
        assert sess._hand_ramps["right"]["kind"] == "v6_open"
        assert sess._hand_ramps["right"]["v6_target"][1] == pytest.approx(0.45, abs=1e-4)
        for _ in range(15):
            HarnessSession._advance_hand_ramps(sess)
        assert sess._hand_ramps["right"] is None
        assert sess._hand_targets["right"][1] == pytest.approx(0.45, abs=1e-4)

        # Seal per-tick trajectory qpos/qvel digest sidecar on session close
        sess._close_impl()
        assert (rec_dir / "adapter_trajectory_digest.json").is_file()
        recorded_ticks = int(sess._b2_s0_traj_ticks)
        assert recorded_ticks == 6  # 1 settle + 3 dojo ticks + 2 observe_at/idle ticks

    # Verify clean restore on context exit
    assert FakeG1PlusRuntime._init_policy is orig_init
    assert HarnessSession._apply_grip is orig_apply

    # P1-B regression (Round 3): strict dispatch + full-trajectory per-tick equality verification
    seen_calls: list[tuple[str, str]] = []
    replay_perturb = {"delta": 0.0, "skip_close": False, "corrupt_return": False}

    def _run_fake_replay_session(out_dir: Path | None, policy_yaml: str):
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        rs = FakeDojoSession(policy_yaml, obs_audit_mode="B2", tool_profile="h3", record_dir=out_dir)
        rs._init_policy()
        rs._hold_kp_6x7 = rs._initial_hold()
        rs._governor.reset(rs._hold_kp_6x7, now_s=0.0)
        w = np.repeat(rs._hold_kp_6x7[None], 11, axis=0)
        # Step exact same 6 ticks (1 settle + 5 active/idle); optionally perturb tick 3 qpos
        rs._step_single_tick(w, is_idle=False)
        rs._hold_kp_6x7 = rs._initial_hold()
        orig_q0 = float(rs._env._data.qpos[0])
        try:
            for k in range(5):
                if k == 2 and replay_perturb["delta"] != 0.0:
                    rs._env._data.qpos[0] = orig_q0 + replay_perturb["delta"]
                else:
                    rs._env._data.qpos[0] = orig_q0
                rs._step_single_tick(w, is_idle=(k in (1, 2, 4)))
            rs._env._data.qpos[0] = orig_q0
        finally:
            rs._env._data.qpos[0] = orig_q0
        if not replay_perturb["skip_close"]:
            rs._close_impl()
        return rs

    def fake_lml_cold_replay(*, replay_dir, policy_yaml, obs_audit_mode="B2", record_dir=None, task_id="T1"):
        seen_calls.append(("lml", str(policy_yaml)))
        rs = _run_fake_replay_session(Path(record_dir) if record_dir else None, str(policy_yaml))
        out = {
            "backend": "lml",
            "policy_yaml": str(policy_yaml),
            "task_id": task_id,
            "final_qpos_sha256": "0" * 64 if replay_perturb["corrupt_return"] else rs._b2_s0_last_qpos_sha256,
            "final_qvel_sha256": rs._b2_s0_last_qvel_sha256,
        }
        return out

    def fake_dojo_play(*, args, binding, trial, path, source):
        seen_calls.append(("dojo", str(args.policy_yaml)))
        _run_fake_replay_session(Path(path), str(args.policy_yaml))
        return {"backend": "dojo", "policy_yaml": str(args.policy_yaml), "source": str(source)}

    fake_hrd_g1_sess.cold_replay = fake_lml_cold_replay
    fake_hrd_dojo = types.ModuleType("hrd.dojo")
    fake_hrd_dojo_runner = types.ModuleType("hrd.dojo.runner")
    fake_hrd_dojo_runner._play = fake_dojo_play
    fake_hrd_dojo.runner = fake_hrd_dojo_runner
    monkeypatch.setitem(sys.modules, "hrd.dojo", fake_hrd_dojo)
    monkeypatch.setitem(sys.modules, "hrd.dojo.runner", fake_hrd_dojo_runner)

    good_dojo_args = types.SimpleNamespace(
        condition="dojo_g1_plus", obs_audit_mode="B2", tool_profile="h3", policy_yaml=str(t9)
    )

    # Passing LML & Dojo replays with exact per-tick trajectory qpos/qvel digest match
    res_lml = run_hrd_cold_replay_verified(
        rec_dir, backend="lml", record_dir=tmp_path / "lml_out", task_id="lr_book_basket"
    )
    assert res_lml["backend"] == "lml"
    res_dojo = run_hrd_cold_replay_verified(
        rec_dir,
        backend="dojo",
        args=good_dojo_args,
        binding=None,
        trial=0,
        path=tmp_path / "dojo_out",
    )
    assert res_dojo["backend"] == "dojo"
    assert len(seen_calls) == 2

    # Round 3 P1-B(a): Dojo/LML dispatch fails closed on conflicting/null source, non-g1plus, B0, H2, null policy
    other_dir = tmp_path / "other_rec"
    other_dir.mkdir()
    with pytest.raises(ValueError, match="Dojo source conflict"):
        run_hrd_cold_replay_verified(
            rec_dir, backend="dojo", source=other_dir, args=good_dojo_args, binding=None, trial=0, path=tmp_path / "d1"
        )
    with pytest.raises(ValueError, match="Dojo source conflict"):
        run_hrd_cold_replay_verified(
            rec_dir, backend="dojo", source=None, args=good_dojo_args, binding=None, trial=0, path=tmp_path / "d2"
        )
    with pytest.raises(ValueError, match="args.condition='dojo_g1_plus'"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="dojo",
            args=types.SimpleNamespace(condition="dojo_v3", obs_audit_mode="B2", tool_profile="h3", policy_yaml=str(t9)),
            binding=None,
            trial=0,
            path=tmp_path / "d3",
        )
    with pytest.raises(ValueError, match="args.obs_audit_mode='B2'"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="dojo",
            args=types.SimpleNamespace(condition="dojo_g1_plus", obs_audit_mode="B0", tool_profile="h3", policy_yaml=str(t9)),
            binding=None,
            trial=0,
            path=tmp_path / "d4",
        )
    with pytest.raises(ValueError, match="args.tool_profile='h3'"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="dojo",
            args=types.SimpleNamespace(condition="dojo_g1_plus", obs_audit_mode="B2", tool_profile="h2", policy_yaml=str(t9)),
            binding=None,
            trial=0,
            path=tmp_path / "d5",
        )
    with pytest.raises(ValueError, match="args.policy_yaml mismatch"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="dojo",
            args=types.SimpleNamespace(condition="dojo_g1_plus", obs_audit_mode="B2", tool_profile="h3", policy_yaml=None),
            binding=None,
            trial=0,
            path=tmp_path / "d6",
        )
    with pytest.raises(ValueError, match="LML verified replay requires obs_audit_mode='B2'"):
        run_hrd_cold_replay_verified(rec_dir, backend="lml", obs_audit_mode="B0", task_id="T1")
    with pytest.raises(ValueError, match="LML policy_yaml conflict"):
        run_hrd_cold_replay_verified(rec_dir, backend="lml", policy_yaml=None, task_id="T1")

    # Round 3 P1-B(b): Negative trajectory divergence tests (mid-episode 1-bit delta, missing seal, corrupt return, missing digest)
    replay_perturb["delta"] = 1e-9  # Mid-episode single-tick divergence while final qpos matches!
    try:
        with pytest.raises(ValueError, match="trajectory divergence on trajectory_qpos_sha256"):
            run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=tmp_path / "lml_div", task_id="T1")
        with pytest.raises(ValueError, match="trajectory divergence on trajectory_qpos_sha256"):
            run_hrd_cold_replay_verified(
                rec_dir, backend="dojo", args=good_dojo_args, binding=None, trial=0, path=tmp_path / "dojo_div"
            )
    finally:
        replay_perturb["delta"] = 0.0

    replay_perturb["skip_close"] = True
    try:
        with pytest.raises(ValueError, match="without sealing a fresh in-memory trajectory digest"):
            run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=tmp_path / "lml_noclose", task_id="T1")
        # Round 4 P1-B(b): pre-existing matching digest on disk MUST NOT satisfy missing-seal check
        stale_dir = tmp_path / "stale_match_out"
        stale_dir.mkdir()
        (stale_dir / "adapter_trajectory_digest.json").write_text(
            (rec_dir / "adapter_trajectory_digest.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="without sealing a fresh in-memory trajectory digest"):
            run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=stale_dir, task_id="T1")
    finally:
        replay_perturb["skip_close"] = False

    # Round 4 P1-B(b): output directory cannot alias source replay_dir
    with pytest.raises(ValueError, match="cannot alias source replay_dir"):
        run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=rec_dir, task_id="T1")
    with pytest.raises(ValueError, match="cannot alias source replay_dir"):
        run_hrd_cold_replay_verified(
            rec_dir, backend="dojo", args=good_dojo_args, binding=None, trial=0, path=rec_dir
        )

    replay_perturb["corrupt_return"] = True
    try:
        with pytest.raises(ValueError, match="return digest divergence on final_qpos_sha256"):
            run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=tmp_path / "lml_retdiv", task_id="T1")
    finally:
        replay_perturb["corrupt_return"] = False

    # Missing sidecar & missing trajectory digest & mismatched variant/reference_mode/tracker
    empty_dir = tmp_path / "no_sidecar"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="Missing required HRD provenance sidecar"):
        run_hrd_cold_replay_verified(empty_dir, backend="lml")

    no_digest_dir = tmp_path / "no_digest"
    no_digest_dir.mkdir()
    (no_digest_dir / "adapter_manifest.json").write_text((rec_dir / "adapter_manifest.json").read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required HRD trajectory digest sidecar"):
        run_hrd_cold_replay_verified(no_digest_dir, backend="lml")

    with pytest.raises(ValueError, match="release_mode_variant mismatch"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="lml",
            expected_config=B2S0AdapterConfig(release_mode_variant="v6.1", reference_mode="flow_palm", policy_yaml=str(t9)),
        )
    with pytest.raises(ValueError, match="reference_mode mismatch"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="lml",
            expected_config=B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="baseline", policy_yaml=str(t9)),
        )
    other_yaml = tmp_path / "wrong_tracker.yaml"
    other_yaml.write_text("dummy: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="policy_yaml mismatch"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="lml",
            expected_config=B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(other_yaml)),
        )
    with pytest.raises(ValueError, match="args.policy_yaml mismatch"):
        run_hrd_cold_replay_verified(
            rec_dir,
            backend="dojo",
            args=types.SimpleNamespace(
                condition="dojo_g1_plus", obs_audit_mode="B2", tool_profile="h3", policy_yaml=str(other_yaml)
            ),
            binding=None,
            trial=0,
            path=tmp_path / "dojo_out2",
        )


def test_verify_import_provenance_detects_foreign_checkout(monkeypatch, tmp_path):
    """NB-3 regression: verify_import_provenance fails closed if a module comes from another checkout."""
    import s0_data.agent_synth.online as online_mod

    verify_import_provenance()
    fake_file = tmp_path / "foreign_online.py"
    fake_file.write_text("# foreign\n", encoding="utf-8")
    monkeypatch.setattr(online_mod, "__file__", str(fake_file))
    with pytest.raises(RuntimeError, match="Import provenance mismatch"):
        verify_import_provenance()


def test_lazy_env_adapter_spec_fresh_subprocess(tmp_path):
    """P2-3 regression: verify install_hrd_b2_s0_adapter_from_env installs a lazy meta_path
    hook in a fresh process and patches hrd.g1plus.session upon subsequent import."""
    import subprocess

    t9 = _default_t9_yaml()
    fake_root = tmp_path / "fake_hrd_pkg"
    (fake_root / "hrd" / "g1plus").mkdir(parents=True)
    (fake_root / "hrd" / "verify").mkdir(parents=True)
    (fake_root / "hrd" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "g1plus" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "isolation.py").write_text(
        "class IsolationError(Exception): pass\ndef validate_public_command(c): return dict(c)\n",
        encoding="utf-8",
    )
    (fake_root / "hrd" / "g1plus" / "session.py").write_text(
        "class _G1PlusRuntime:\n"
        "    def _init_policy(self): return 'orig'\n"
        "    def _initial_hold(self): return None\n"
        "    def _prepare_motion(self, *a, **k): return None\n"
        "    def _step_single_tick(self, ref_win, **k): return super()._step_single_tick(ref_win, **k)\n"
        "class _G1PlusControl:\n"
        "    def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False): return {}\n"
        "class _GazeCompiler:\n"
        "    def compile(self, start, command, **k): return None\n",
        encoding="utf-8",
    )

    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    env = dict(os.environ)
    env[ENV_ADAPTER_SPEC] = cfg.to_json()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{fake_root}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
    code = (
        "import sys\n"
        "from s0_bridge.runtime.b2_s0_adapter import install_hrd_b2_s0_adapter_from_env, _ACTIVE_HRD_ADAPTER\n"
        "cfg = install_hrd_b2_s0_adapter_from_env()\n"
        "assert cfg is not None and 'hrd.g1plus.session' not in sys.modules\n"
        "import hrd.g1plus.session as gs\n"
        "import s0_bridge.runtime.b2_s0_adapter as mod\n"
        "assert mod._ACTIVE_HRD_ADAPTER == cfg\n"
        "assert gs._G1PlusRuntime._init_policy.__name__ == 'patched_init_policy'\n"
        "assert gs._G1PlusControl._step_single_tick.__name__ == 'patched_step_single_tick'\n"
        "print('LAZY_IMPORT_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_flow_palm_v2_config_defaults_and_strict_b2():
    """Gate 2: flow_palm_v2 defaults g1_plus_flow=False while keeping frozen flow_palm=True and requiring strict B2."""
    t9 = _default_t9_yaml()
    cfg_v1 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    cfg_v2 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
    assert cfg_v1.resolved_g1_plus_flow is True
    assert cfg_v2.resolved_g1_plus_flow is False
    assert cfg_v1.manifest_metadata()["s0_fingerprint"] != cfg_v2.manifest_metadata()["s0_fingerprint"]

    # Explicit override still honored
    cfg_v2_flow = B2S0AdapterConfig(
        release_mode_variant="v6.2", reference_mode="flow_palm_v2", g1_plus_flow=True, policy_yaml=str(t9)
    )
    assert cfg_v2_flow.resolved_g1_plus_flow is True

    # Strict B2 is still required for flow_palm_v2 even though default g1_plus_flow=False
    with pytest.raises(ValueError, match="require feedback_mode='b2' and strict_b2_contract=True"):
        WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=1,
            paused=True,
            feedback_mode="b0",
            strict_b2_contract=False,
            reference_mode="flow_palm_v2",
            policy_yaml=str(t9),
        )
    with pytest.raises(ValueError, match="require feedback_mode='b2' and strict_b2_contract=True"):
        WebSimSession(
            robot="unitree_g1_plus",
            hand_id="dex3_1",
            scene="empty_sandbox",
            seed=1,
            paused=True,
            feedback_mode="b2",
            strict_b2_contract=False,
            reference_mode="flow_palm_v2",
            policy_yaml=str(t9),
        )


def test_flow_palm_v2_pure_close_standing_inward_high_z_and_osc_damper():
    """Gate 2 unit verification of all four motion_preview.py flow_palm_v2 fixes."""
    from s0_bridge.agent_api.motion_preview import G1PlusPreview, _is_pure_close_command

    # 1. _is_pure_close_command truth table
    for g in ("closed", "power", "pinch", "lateral"):
        assert _is_pure_close_command({"hands": {"right": {"grip": g, "grip_at": "start"}}}) is True
    assert _is_pure_close_command({"hands": {"left": {"grip": "power"}, "right": {"grip": "closed"}}}) is True
    assert _is_pure_close_command({"hands": {"right": {"grip": "open"}}}) is False
    assert _is_pure_close_command({"hands": {"left": {"grip": "power"}, "right": {"grip": "open"}}}) is False
    assert _is_pure_close_command({"hands": {"right": {"grip": "power", "waypoints": [{"pos": [0.3, 0, 1.0]}]}}}) is False
    assert _is_pure_close_command({"hands": {"right": {"grip": "power", "home": True}}}) is False
    assert _is_pure_close_command({"pelvis_z": 0.75, "hands": {"right": {"grip": "power"}}}) is False
    assert _is_pure_close_command({"base_move": {"target_xy": [0.1, 0]}, "hands": {"right": {"grip": "power"}}}) is False
    assert _is_pure_close_command({"gaze": {"pitch_deg": -10}}) is False

    # Build lightweight synthetic preview using real G1+ Web model
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, legacy_dex3=False)
    model = world.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    spec = world.robot_spec
    bids = [model.body(name).id for name in spec.sparse5_bodies]
    enc = np.array([model.jnt_qposadr[model.joint(n).id] for n in spec.joint_names], dtype=int)
    p_offs = [(np.array([0.09, 0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
              (np.array([0.09, -0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))]
    joints = data.qpos[enc].copy()
    attitude = np.array([1.0, 0.0, 0.0, 0.0])

    def _window(z_pel=0.78, z_wr=1.00, y_l=0.10, y_r=-0.10):
        w = np.zeros((11, 6, 7), dtype=float)
        w[:, :, 3] = 1.0
        w[:, 0, 2] = z_pel
        w[:, 1, 2] = z_pel + 0.044
        w[:, 2, :3] = [0.35, y_l, z_wr]
        w[:, 3, :3] = [0.35, y_r, z_wr]
        w[:, 4, :3] = [0.0, 0.1185, 0.04]
        w[:, 5, :3] = [0.0, -0.1185, 0.04]
        return w

    # 2. Standing dual-hand inward clamp (put_bowl_sink) suppresses palm_feedback cleanly,
    #    while tilted-dict dual-hand (floor_box) keeps palm_feedback active.
    p_v1 = G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v2=False)
    p_v2 = G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v2=True)
    bowl_cmd = {
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.32, 0.07, 0.945], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.32, -0.01, 0.945], "orientation": "inward"}], "grip": "power"},
        }
    }
    p_v1.begin(bowl_cmd)
    p_v2.begin(bowl_cmd)
    assert p_v2.paired_inward is True and p_v2.paired_reach is False
    w_bowl = _window(z_pel=0.78, z_wr=0.95, y_l=0.05, y_r=-0.05)
    for _ in range(15):
        p_v1.condition(w_bowl, joints, attitude, idle=False)
        p_v2.condition(w_bowl, joints, attitude, idle=False)
    assert float(np.linalg.norm(p_v1.palm_corr)) > 0.005  # legacy flow_palm winds up
    assert float(np.linalg.norm(p_v2.palm_corr)) == 0.0   # flow_palm_v2 zero windup
    assert float(np.linalg.norm(p_v2.palm_rot_corr)) == 0.0

    floor_box_cmd = {
        "pelvis_z": 0.55,
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.42, 0.24, 0.43], "orientation": {"normal": [0, -1, 0], "fingers": [0.9, 0, -0.44]}}]},
            "right": {"frame": "O", "waypoints": [{"pos": [0.42, -0.28, 0.43], "orientation": {"normal": [0, 1, 0], "fingers": [0.9, 0, -0.44]}}]},
        },
    }
    p_v2.begin(floor_box_cmd)
    assert p_v2.paired_inward is False and p_v2.deep_low is True and p_v2.palm_active.all()

    # 3. Pure-close continuity: preserves palm_corr when preserve_palm_corr=True, zeroes when False or v1
    reach_cmd = {"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.43, 0.02, 0.94], "orientation": "down"}]}}}
    close_cmd = {"hands": {"right": {"grip": "power", "grip_at": "start"}}}
    p_v2.reset()
    p_v2.begin(reach_cmd)
    w_reach = _window(z_pel=0.78, z_wr=0.98)  # z_rel = 0.20 m -> g_high = 1.0
    for _ in range(10):
        p_v2.condition(w_reach, joints, attitude, idle=False)
    saved_pc = p_v2.palm_corr[1].copy()
    saved_rc = p_v2.palm_rot_corr[1].copy()
    assert float(np.linalg.norm(saved_pc)) > 0.002
    p_v2.begin(close_cmd, preserve_palm_corr=True)
    assert p_v2._pure_close_hold is True
    assert not p_v2.palm_active.any()
    np.testing.assert_allclose(p_v2.palm_corr[1], saved_pc, atol=0.0)
    np.testing.assert_allclose(p_v2.palm_rot_corr[1], saved_rc, atol=0.0)
    # When preserve_palm_corr=False (e.g. V6.1 pure_grip_smooth), must zero to prevent double-counting
    p_v2.begin(close_cmd, preserve_palm_corr=False)
    assert float(np.linalg.norm(p_v2.palm_corr[1])) == 0.0

    # 4. High-Z taper (z_rel = 0.42 m -> g_high = 0.0) smoothly bleeds palm_corr at <= 0.8 mm/tick on active & idle
    p_v2.reset()
    p_v2.begin(reach_cmd)
    p_v2.condition(w_reach, joints, attitude, idle=False)
    p_v2.palm_corr[1] = np.array([0.020, 0.0, 0.0])
    p_v2.palm_rot_corr[1] = np.array([0.06, 0.0, 0.0])
    w_high = _window(z_pel=0.78, z_wr=1.20)  # z_rel = 0.42 m -> g_high = 0.0 after splice
    prev_n = float(np.linalg.norm(p_v2.palm_corr[1]))
    for tick in range(36):
        p_v2.condition(w_high, joints, attitude, idle=(tick >= 18))
        cur_n = float(np.linalg.norm(p_v2.palm_corr[1]))
        assert prev_n - cur_n <= 0.0008 + 1e-9
        prev_n = cur_n
    assert prev_n == 0.0
    assert float(np.linalg.norm(p_v2.palm_rot_corr[1])) == 0.0

    # 5. Oscillation reversal damper triggers on sustained pelvis-local arm reversals at mid-height
    p_v2.reset()
    p_v2.begin(reach_cmd)
    w_mid = _window(z_pel=0.78, z_wr=0.98)  # z_rel = 0.20 m (g_high = 1.0)
    p_v2.condition(w_mid, joints, attitude, idle=False)
    p_v2.palm_corr[1] = np.array([0.020, 0.0, 0.0])
    sh_idx = spec.joint_names.index("right_shoulder_pitch_joint")
    for k in range(35):
        j_osc = joints.copy()
        j_osc[sh_idx] += 0.25 if (k % 2 == 0) else -0.25
        p_v2.condition(w_mid, j_osc, attitude, idle=True)
    assert p_v2.osc_ema[1] > 0.18
    assert float(np.linalg.norm(p_v2.palm_corr[1])) < 0.015


def test_flow_stance_decouples_crouch_pitch_from_diagonal_walk_sway():
    """Gate 2: g1_plus_flow_stance=True preserves single-hand deep crouch pelvis tilt without g1_plus_flow walking sway cut."""
    from s0_data.agent_synth.online import OnlineSparse5Compiler, OnlineStartState, compile_command

    t9 = _default_t9_yaml()
    # Positional constructor compatibility check (all fields appended at end)
    c_pos = OnlineSparse5Compiler(50.0, 1.2, 4.0, 1.4, 2.0, 3.2, 10.0, True, None, False, False, False, False, True)
    assert c_pos.g1_plus_flow is False and c_pos.g1_plus_flow_stance is True

    with WebSimSession(
        robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
        paused=True, feedback_mode="b2", strict_b2_contract=True,
        b2_s0_adapter=B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9)),
    ) as s:
        assert s.compiler.g1_plus_flow is False
        assert s.compiler.g1_plus_flow_stance is True
        start = s._start()
        # Stationary deep crouch (lr_remote_basket T11): flow_stance tilts pelvis identically to g1_plus_flow=True
        crouch_cmd = {
            "pelvis_z": 0.55,
            "torso_rpy_deg": [0, 25, 0],
            "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.24, -0.29, 0.78], "orientation": "inward"}]}},
            "duration_s": 1.3,
        }
        tr_base = compile_command(start, crouch_cmd, g1_plus_motion=False, g1_plus_flow=False, g1_plus_flow_stance=False)
        tr_flow = compile_command(start, crouch_cmd, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_stance=False)
        tr_v2 = compile_command(start, crouch_cmd, g1_plus_motion=False, g1_plus_flow=False, g1_plus_flow_stance=True)
        np.testing.assert_allclose(tr_v2.sparse5_quat_O[:, 0], tr_flow.sparse5_quat_O[:, 0], atol=1e-12)
        assert not np.allclose(tr_v2.sparse5_quat_O[-1, 0], tr_base.sparse5_quat_O[-1, 0], atol=1e-3)

        # Diagonal walk + turn (lr_book_basket T09): flow_stance keeps exact baseline gait (no flow sway cut/lead flip)
        walk_cmd = {"base_move": {"target_xy": [0.98, 0.1959], "turn_deg": -25.3025}, "duration_s": 3.9, "wait_s": 0.3}
        tw_base = compile_command(start, walk_cmd, g1_plus_motion=False, g1_plus_flow=False, g1_plus_flow_stance=False)
        tw_v2 = compile_command(start, walk_cmd, g1_plus_motion=False, g1_plus_flow=False, g1_plus_flow_stance=True)
        np.testing.assert_allclose(tw_v2.sparse5_pos_O, tw_base.sparse5_pos_O, atol=0.0)
        np.testing.assert_allclose(tw_v2.sparse5_quat_O, tw_base.sparse5_quat_O, atol=0.0)


def test_hrd_env_hook_pure_stdlib_and_reentrancy_safe(tmp_path):
    """Gate 2 H14 polish: pure-stdlib lazy env hook imports zero mujoco/numpy, and explicit install after lazy hook never re-enters."""
    import subprocess

    t9 = _default_t9_yaml()
    fake_root = tmp_path / "fake_hrd_pkg2"
    (fake_root / "hrd" / "g1plus").mkdir(parents=True)
    (fake_root / "hrd" / "verify").mkdir(parents=True)
    (fake_root / "hrd" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "g1plus" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "isolation.py").write_text(
        "class IsolationError(Exception): pass\ndef validate_public_command(c): return dict(c)\n",
        encoding="utf-8",
    )
    (fake_root / "hrd" / "g1plus" / "session.py").write_text(
        "class _G1PlusRuntime:\n"
        "    def _init_policy(self): return 'orig'\n"
        "    def _initial_hold(self): return None\n"
        "    def _prepare_motion(self, *a, **k): return None\n"
        "    def _step_single_tick(self, ref_win, **k): return super()._step_single_tick(ref_win, **k)\n"
        "class _G1PlusControl:\n"
        "    def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False): return {}\n"
        "class _GazeCompiler:\n"
        "    def compile(self, start, command, **k): return None\n",
        encoding="utf-8",
    )

    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
    env = dict(os.environ)
    env[ENV_ADAPTER_SPEC] = cfg.to_json()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{fake_root}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

    # Subprocess A: pure-stdlib lazy hook MUST NOT import mujoco, numpy, onnxruntime, or b2_s0_adapter
    # until hrd.g1plus.session is imported
    code_a = (
        "import sys\n"
        "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy\n"
        "assert install_hrd_b2_s0_adapter_from_env_lazy() is True\n"
        "assert install_hrd_b2_s0_adapter_from_env_lazy() is True  # idempotent\n"
        "assert 'mujoco' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'onnxruntime' not in sys.modules\n"
        "assert 's0_bridge.runtime.b2_s0_adapter' not in sys.modules\n"
        "import hrd.g1plus.session as gs\n"
        "import s0_bridge.runtime.b2_s0_adapter as mod\n"
        "assert mod._ACTIVE_HRD_ADAPTER is not None and mod._ACTIVE_HRD_ADAPTER.reference_mode == 'flow_palm_v2'\n"
        "assert gs._G1PlusRuntime._init_policy.__name__ == 'patched_init_policy'\n"
        "print('PURE_STDLIB_LAZY_OK')\n"
    )
    proc_a = subprocess.run([sys.executable, "-c", code_a], env=env, capture_output=True, text=True, check=True)
    assert "PURE_STDLIB_LAZY_OK" in proc_a.stdout

    # Subprocess B: lazy hook registered (e.g. sitecustomize.py), then caller explicitly invokes
    # install_hrd_b2_s0_adapter_global(cfg) BEFORE importing hrd.g1plus.session -> zero re-entrancy!
    code_b = (
        "import sys\n"
        "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy\n"
        "assert install_hrd_b2_s0_adapter_from_env_lazy() is True\n"
        "from s0_bridge.runtime.b2_s0_adapter import B2S0AdapterConfig, install_hrd_b2_s0_adapter_global\n"
        "cfg = B2S0AdapterConfig.from_env()\n"
        "install_hrd_b2_s0_adapter_global(cfg)\n"
        "install_hrd_b2_s0_adapter_global(cfg)  # idempotent second call\n"
        "import hrd.g1plus.session as gs\n"
        "assert gs._G1PlusRuntime._init_policy.__name__ == 'patched_init_policy'\n"
        "assert gs._G1PlusControl._step_single_tick.__name__ == 'patched_step_single_tick'\n"
        "print('REENTRANCY_SAFE_OK')\n"
    )
    proc_b = subprocess.run([sys.executable, "-c", code_b], env=env, capture_output=True, text=True, check=True)
    assert "REENTRANCY_SAFE_OK" in proc_b.stdout


def test_flow_palm_v2_web_cold_replay_and_v1_invariance(tmp_path):
    """Gate 2: flow_palm_v2 Web cold replay is bit-exact 0.0, and frozen flow_palm stays bit-exact when palm_v2=False."""
    from web.recording import replay_episode_headless, save_episode

    t9 = _default_t9_yaml()
    ep_dir = tmp_path / "v2_ep"
    cfg_v2 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
    with WebSimSession(
        robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=2,
        paused=True, feedback_mode="b2", strict_b2_contract=True, b2_s0_adapter=cfg_v2,
    ) as s:
        assert s.preview is not None and s.preview.palm_v2 is True
        s.execute({"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.35, -0.15, 0.95], "orientation": "inward"}]}}, "duration_s": 0.6})
        s.execute({"hands": {"right": {"grip": "power", "grip_at": "start"}}, "duration_s": 0.4})
        for _ in range(5):
            s._idle()
        save_episode(s, ep_dir)
    rep = replay_episode_headless(ep_dir)
    assert rep["max_qpos_diff"] == 0.0
    man = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["reference_mode"] == "flow_palm_v2"
    assert man["g1_plus_flow"] is False
    assert man["adapter_manifest"]["s0_fingerprint"] == cfg_v2.manifest_metadata()["s0_fingerprint"]


def test_flow_palm_v2_hrd_compiler_flags_and_verified_replay(monkeypatch, tmp_path):
    """Gate 2: HRD adapter sets g1_plus_flow=False, g1_plus_flow_stance=True, palm_v2=True for flow_palm_v2 and seals replay."""
    from s0_bridge.runtime.b2_s0_adapter import (
        activate_hrd_b2_s0_adapter,
        get_last_hrd_trajectory_digest,
        run_hrd_cold_replay_verified,
    )
    from s0_data.agent_synth.online import OnlineSparse5Compiler

    t9 = _default_t9_yaml()
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, legacy_dex3=False)
    spec = world.robot_spec
    enc = np.array([world.model.jnt_qposadr[world.model.joint(n).id] for n in spec.joint_names], dtype=int)

    class _FakeEnv:
        def __init__(self):
            self._model = world.model
            self._data = mj.MjData(world.model)
            mj.mj_forward(self._model, self._data)
            self.step_count = 0
            self.neck = types.SimpleNamespace(neck_locked=False, command=lambda *a, **k: None)

        def read_proprio(self):
            return {
                "q_29": self._data.qpos[enc].copy(),
                "root_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
                "hand_left_q_7": np.zeros(7),
                "hand_right_q_7": np.zeros(7),
            }

    class _FakeControl:
        def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False):
            self._env.step_count += 1
            self._env._data.qpos[0] += 1e-4
            return {"stepped": True}

    class _FakeRuntime(_FakeControl):
        def _init_policy(self):
            self.compiler = OnlineSparse5Compiler(g1_plus_motion=False)
            self._env = _FakeEnv()
            self._heading = types.SimpleNamespace(world_to_O_quat=lambda q: np.asarray(q, dtype=float))
            self._policy = types.SimpleNamespace(
                W=10,
                cfg=types.SimpleNamespace(
                    sparse5_bodies=spec.sparse5_bodies,
                    joint_names=spec.joint_names,
                ),
            )
            self._hold_kp_6x7 = np.zeros((6, 7), dtype=float)
            self._hold_kp_6x7[:, 3] = 1.0
            self._governor = types.SimpleNamespace(_last_safe_frame=None)
            return self._policy.cfg

        def _initial_hold(self):
            return self._hold_kp_6x7

        def _prepare_motion(self, cmd, obs_id, *, preview=False):
            return None

        def _budget_exhausted(self):
            return False

        def _close_impl(self):
            return None

    class _FakeGazeCompiler:
        def compile(self, start, command, **kwargs):
            return None

    fake_hrd = types.ModuleType("hrd")
    fake_hrd_g1 = types.ModuleType("hrd.g1plus")
    fake_hrd_sess = types.ModuleType("hrd.g1plus.session")
    fake_hrd_verify = types.ModuleType("hrd.verify")
    fake_hrd_iso = types.ModuleType("hrd.verify.isolation")
    fake_hrd_iso.IsolationError = RuntimeError
    fake_hrd_iso.validate_public_command = lambda c: dict(c)
    fake_hrd_sess._G1PlusRuntime = _FakeRuntime
    fake_hrd_sess._G1PlusControl = _FakeControl
    fake_hrd_sess._GazeCompiler = _FakeGazeCompiler
    fake_hrd.g1plus = fake_hrd_g1
    fake_hrd.verify = fake_hrd_verify
    fake_hrd_g1.session = fake_hrd_sess
    fake_hrd_verify.isolation = fake_hrd_iso
    for name, mod in [
        ("hrd", fake_hrd),
        ("hrd.g1plus", fake_hrd_g1),
        ("hrd.g1plus.session", fake_hrd_sess),
        ("hrd.verify", fake_hrd_verify),
        ("hrd.verify.isolation", fake_hrd_iso),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    def _run_sess(rec_dir):
        sess = _FakeRuntime()
        sess.obs_audit_mode = "B2"
        sess.tool_profile = "h3"
        sess.policy_yaml = str(t9)
        sess.record_dir = str(rec_dir)
        sess._init_policy()
        sess._initial_hold()
        sess._initial_hold()
        assert sess.compiler.g1_plus_flow is False
        assert sess.compiler.g1_plus_flow_stance is True
        assert sess._b2_s0_preview is not None and sess._b2_s0_preview.palm_v2 is True
        w = np.zeros((11, 6, 7), dtype=float)
        w[:, :, 3] = 1.0
        w[:, 0, 2] = 0.78
        sess._step_single_tick(w, is_idle=False)
        sess._step_single_tick(w, is_idle=True)
        sess._close_impl()
        return {"ok": True}

    rec_dir = tmp_path / "hrd_v2_rec"
    rec_dir.mkdir()
    cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
    with activate_hrd_b2_s0_adapter(cfg):
        _run_sess(rec_dir)
    dig = get_last_hrd_trajectory_digest()
    assert dig is not None and dig["stepped_ticks"] == 2

    out_dir = tmp_path / "hrd_v2_rep"
    out_dir.mkdir()
    fake_hrd_sess.cold_replay = lambda **kw: _run_sess(kw["record_dir"])
    res = run_hrd_cold_replay_verified(rec_dir, backend="lml", record_dir=out_dir)
    assert res == {"ok": True}


def test_flow_palm_v2_round2_pure_close_steady_partial_taper_and_pelvis_frame():
    """Gate 2 Round 2 regressions for P1-1 (sustained pure-close hold), P1-2 (partial-taper rate limits),
    and P2-2 (command-boundary osc reset + rigid pelvis-rotation invariance)."""
    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, legacy_dex3=False)
    model = world.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    spec = world.robot_spec
    bids = [model.body(name).id for name in spec.sparse5_bodies]
    enc = np.array([model.jnt_qposadr[model.joint(n).id] for n in spec.joint_names], dtype=int)
    p_offs = [
        (np.array([0.09, 0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.09, -0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]
    joints = data.qpos[enc].copy()
    attitude = np.array([1.0, 0.0, 0.0, 0.0])

    def _window(z_pel=0.78, z_wr=1.00, y_l=0.10, y_r=-0.10):
        w = np.zeros((11, 6, 7), dtype=float)
        w[:, :, 3] = 1.0
        w[:, 0, 2] = z_pel
        w[:, 1, 2] = z_pel + 0.044
        w[:, 2, :3] = [0.35, y_l, z_wr]
        w[:, 3, :3] = [0.35, y_r, z_wr]
        w[:, 4, :3] = [0.0, 0.1185, 0.04]
        w[:, 5, :3] = [0.0, -0.1185, 0.04]
        return w

    # P1-1: Pure-close hold stays strictly steady across sustained active, idle, and resumed ticks
    # (balance, stance, height, height_int, reach_pitch, wrist_pitch, wrist_z_follow, palm_corr,
    # palm_rot_corr, AND the conditioned output wrist pose itself remain bit-exact constant even
    # under crouched height error and high-Z z_rel=0.40 m).
    p = G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v2=True)
    reach_cmd = {
        "pelvis_z": 0.61,
        "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.43, 0.02, 0.58], "orientation": "down"}]}},
    }
    close_cmd = {"hands": {"right": {"grip": "power", "grip_at": "start"}}}
    p.begin(reach_cmd)
    # Fixed crouched reference at z=0.61 m while standing joints give z_est ~ 0.78 m (large height error!)
    w_crouch = _window(z_pel=0.61, z_wr=1.01)  # z_rel = 0.40 m (high-Z taper) AND low crouch (z=0.61 < 0.70)!
    p.condition(w_crouch, joints, attitude, idle=False)
    p.balance[:] = np.array([0.011, -0.006])
    p.stance[:] = np.array([[0.004, -0.003], [-0.004, 0.003]])
    p.height = -0.022
    p.height_int = -0.014
    p.reach_pitch = 0.35
    p.wrist_pitch = 0.42
    p.wrist_z_follow[:] = np.array([0.45, 0.12])
    p.palm_corr[1] = np.array([0.018, -0.005, 0.004])
    p.palm_rot_corr[1] = np.array([0.04, -0.02, 0.01])
    saved_bal = p.balance.copy()
    saved_stance = p.stance.copy()
    saved_h = float(p.height)
    saved_hi = float(p.height_int)
    saved_rp = float(p.reach_pitch)
    saved_wp = float(p.wrist_pitch)
    saved_wzf = p.wrist_z_follow.copy()
    saved_pc = p.palm_corr.copy()
    saved_rc = p.palm_rot_corr.copy()
    p.begin(close_cmd, preserve_palm_corr=True)
    out0 = p.condition(w_crouch, joints, attitude, idle=False)
    expected_wrists = out0[:, 2:4, :].copy()
    for tick in range(18):
        is_idle = 6 <= tick < 12  # active -> idle -> resumed
        out = p.condition(w_crouch, joints, attitude, idle=is_idle)
        np.testing.assert_array_equal(out[:, 2:4, :], expected_wrists)
        np.testing.assert_array_equal(p.balance, saved_bal)
        np.testing.assert_array_equal(p.stance, saved_stance)
        assert p.height == saved_h
        assert p.height_int == saved_hi
        assert p.reach_pitch == saved_rp
        assert p.wrist_pitch == saved_wp
        np.testing.assert_array_equal(p.wrist_z_follow, saved_wzf)
        np.testing.assert_array_equal(p.palm_corr, saved_pc)
        np.testing.assert_array_equal(p.palm_rot_corr, saved_rc)

    # P1-2: Partial-taper (z_rel = 0.34 m -> g_v2 = 0.5) bounds BOTH active and idle radial decay
    # to <= 0.80 mm/tick and <= 0.003 rad/tick for 30 mm / 0.10 rad initial corrections.
    for is_idle in (False, True):
        p.reset()
        p.begin(reach_cmd)
        w_half = _window(z_pel=0.78, z_wr=1.12)  # z_rel = 0.34 m -> u_hz = 0.5 -> g_high = 0.5
        p.condition(w_half, joints, attitude, idle=False)
        p.palm_corr[1] = np.array([0.030, 0.0, 0.0])
        p.palm_rot_corr[1] = np.array([0.10, 0.0, 0.0])
        p.condition(w_half, joints, attitude, idle=is_idle)
        drop_pc = 0.030 - float(np.linalg.norm(p.palm_corr[1]))
        drop_rc = 0.10 - float(np.linalg.norm(p.palm_rot_corr[1]))
        assert 0.00079 <= drop_pc <= 0.0008 + 1e-12, f"idle={is_idle} drop_pc={drop_pc}"
        assert 0.00299 <= drop_rc <= 0.003 + 1e-12, f"idle={is_idle} drop_rc={drop_rc}"

    # P2-2(a): Oscillation history clears on unrelated next command and never accumulates on suppressed hands.
    p.reset()
    p.begin(reach_cmd)
    w_mid = _window(z_pel=0.78, z_wr=0.98)
    p.condition(w_mid, joints, attitude, idle=False)
    p.osc_ema[:] = np.array([0.30, 0.40])
    p.begin({"hands": {"left": {"frame": "O", "waypoints": [{"pos": [0.35, 0.15, 0.98], "orientation": "inward"}]}}})
    np.testing.assert_allclose(p.osc_ema, np.zeros(2), atol=0.0)
    assert p.prev_est_palm_local is None and p.prev_palm_vel_local is None

    # P2-2(b): Rigid-body pelvis attitude rotation with fixed encoders must NOT trigger osc_ema.
    p.reset()
    p.begin(reach_cmd)
    p.condition(w_mid, joints, attitude, idle=False)
    p.palm_corr[1] = np.array([0.015, 0.0, 0.0])
    for k in range(25):
        ang = 0.35 if (k % 2 == 0) else -0.35  # large alternating rigid pelvis pitch rotation
        q_rot = np.array([float(np.cos(0.5 * ang)), 0.0, float(np.sin(0.5 * ang)), 0.0])
        p.condition(w_mid, joints, q_rot, idle=True)
    assert float(p.osc_ema[1]) < 1e-9
    np.testing.assert_allclose(p.palm_corr[1], np.array([0.015, 0.0, 0.0]), atol=0.0)


def test_hrd_verified_replay_lazy_hooks_and_find_spec_fresh_subprocesses(tmp_path):
    """Gate 2 Round 2 regressions for P1-3 (no double-patch across pending/installed lazy hooks and
    default/explicit g1_plus_flow) and P2-1 (importlib.util.find_spec does not disarm lazy hooks)."""
    import subprocess

    t9 = _default_t9_yaml()
    fake_root = tmp_path / "fake_hrd_r2"
    (fake_root / "hrd" / "g1plus").mkdir(parents=True)
    (fake_root / "hrd" / "verify").mkdir(parents=True)
    (fake_root / "hrd" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "g1plus" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "hrd" / "verify" / "isolation.py").write_text(
        "class IsolationError(Exception): pass\ndef validate_public_command(c): return dict(c)\n",
        encoding="utf-8",
    )
    (fake_root / "hrd" / "g1plus" / "session.py").write_text(
        "import types, mujoco as mj, numpy as np\n"
        "from web.composer import compose_world\n"
        "from s0_data.agent_synth.online import OnlineSparse5Compiler\n"
        "_WORLD = compose_world('unitree_g1_plus', 'dex3_1', 'empty_sandbox', 0, False, legacy_dex3=False)\n"
        "_SPEC = _WORLD.robot_spec\n"
        "_ENC = np.array([_WORLD.model.jnt_qposadr[_WORLD.model.joint(n).id] for n in _SPEC.joint_names], dtype=int)\n"
        "class _FakeEnv:\n"
        "    def __init__(self):\n"
        "        self._model = _WORLD.model\n"
        "        self._data = mj.MjData(_WORLD.model)\n"
        "        mj.mj_forward(self._model, self._data)\n"
        "        self.step_count = 0\n"
        "        self.neck = types.SimpleNamespace(neck_locked=False, command=lambda *a, **k: None)\n"
        "    def read_proprio(self):\n"
        "        return {'q_29': self._data.qpos[_ENC].copy(), 'root_quat_wxyz': np.array([1.,0.,0.,0.]), 'hand_left_q_7': np.zeros(7), 'hand_right_q_7': np.zeros(7)}\n"
        "class _G1PlusControl:\n"
        "    def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False):\n"
        "        self._env.step_count += 1\n"
        "        self._env._data.qpos[0] += 1e-4\n"
        "        return {'stepped': True}\n"
        "class _G1PlusRuntime(_G1PlusControl):\n"
        "    def _init_policy(self):\n"
        "        self.compiler = OnlineSparse5Compiler(g1_plus_motion=False)\n"
        "        self._env = _FakeEnv()\n"
        "        self._heading = types.SimpleNamespace(world_to_O_quat=lambda q: np.asarray(q, dtype=float))\n"
        "        self._policy = types.SimpleNamespace(W=10, cfg=types.SimpleNamespace(sparse5_bodies=_SPEC.sparse5_bodies, joint_names=_SPEC.joint_names))\n"
        "        self._hold_kp_6x7 = np.zeros((6, 7), dtype=float); self._hold_kp_6x7[:, 3] = 1.0\n"
        "        self._governor = types.SimpleNamespace(_last_safe_frame=None)\n"
        "        return self._policy.cfg\n"
        "    def _initial_hold(self): return self._hold_kp_6x7\n"
        "    def _prepare_motion(self, *a, **k): return None\n"
        "    def _budget_exhausted(self): return False\n"
        "    def _close_impl(self): return None\n"
        "class _GazeCompiler:\n"
        "    def compile(self, start, command, **k): return None\n"
        "def run_one(rec_dir, policy_yaml):\n"
        "    s = _G1PlusRuntime()\n"
        "    s.obs_audit_mode = 'B2'; s.tool_profile = 'h3'; s.policy_yaml = str(policy_yaml); s.record_dir = str(rec_dir)\n"
        "    s._init_policy(); s._initial_hold(); s._initial_hold()\n"
        "    w = np.zeros((11, 6, 7), dtype=float); w[:, :, 3] = 1.0; w[:, 0, 2] = 0.78\n"
        "    s._step_single_tick(w, is_idle=False); s._step_single_tick(w, is_idle=True); s._close_impl()\n"
        "    return {'ok': True}\n"
        "def cold_replay(**kw): return run_one(kw['record_dir'], kw['policy_yaml'])\n",
        encoding="utf-8",
    )

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = f"{REPO_ROOT}:{fake_root}" + (f":{base_env['PYTHONPATH']}" if base_env.get("PYTHONPATH") else "")

    # 1. P2-1: importlib.util.find_spec() MUST NOT disarm either lazy hook
    for hook_kind in ("stdlib", "runtime"):
        cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
        env = dict(base_env)
        env[ENV_ADAPTER_SPEC] = cfg.to_json()
        install_line = (
            "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy; assert install_hrd_b2_s0_adapter_from_env_lazy() is True"
            if hook_kind == "stdlib"
            else "from s0_bridge.runtime.b2_s0_adapter import install_hrd_b2_s0_adapter_from_env; assert install_hrd_b2_s0_adapter_from_env() is not None"
        )
        code = (
            "import importlib.util\n"
            f"{install_line}\n"
            "spec = importlib.util.find_spec('hrd.g1plus.session')\n"
            "assert spec is not None\n"
            "import hrd.g1plus.session as gs\n"
            "assert gs._G1PlusControl._step_single_tick.__name__ == 'patched_step_single_tick'\n"
            "print('FIND_SPEC_OK')\n"
        )
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert "FIND_SPEC_OK" in p.stdout

    # 1b. Round 2 P1-2: Failed import (raises ImportError once) MUST leave lazy finder armed for retry
    for hook_kind in ("stdlib", "runtime"):
        retry_root = tmp_path / f"fake_hrd_retry_{hook_kind}"
        (retry_root / "hrd" / "g1plus").mkdir(parents=True)
        (retry_root / "hrd" / "verify").mkdir(parents=True)
        (retry_root / "hrd" / "__init__.py").write_text("", encoding="utf-8")
        (retry_root / "hrd" / "g1plus" / "__init__.py").write_text("", encoding="utf-8")
        (retry_root / "hrd" / "verify" / "__init__.py").write_text("", encoding="utf-8")
        (retry_root / "hrd" / "verify" / "isolation.py").write_text(
            "class IsolationError(Exception): pass\ndef validate_public_command(c): return dict(c)\n",
            encoding="utf-8",
        )
        flag_file = retry_root / "failed_once.flag"
        (retry_root / "hrd" / "g1plus" / "session.py").write_text(
            "from pathlib import Path\n"
            f"_FLAG = Path({str(flag_file)!r})\n"
            "if not _FLAG.exists():\n"
            "    _FLAG.write_text('1', encoding='utf-8')\n"
            "    raise ImportError('transient first-import failure')\n"
            "class _G1PlusControl:\n"
            "    def _step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False): return {}\n"
            "class _G1PlusRuntime(_G1PlusControl):\n"
            "    def _init_policy(self): return None\n"
            "    def _initial_hold(self): return None\n"
            "    def _prepare_motion(self, *a, **k): return None\n"
            "class _GazeCompiler:\n"
            "    def compile(self, start, command, **k): return None\n",
            encoding="utf-8",
        )
        cfg = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v2", policy_yaml=str(t9))
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_ROOT}:{retry_root}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        env[ENV_ADAPTER_SPEC] = cfg.to_json()
        install_line = (
            "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy; assert install_hrd_b2_s0_adapter_from_env_lazy() is True"
            if hook_kind == "stdlib"
            else "from s0_bridge.runtime.b2_s0_adapter import install_hrd_b2_s0_adapter_from_env; assert install_hrd_b2_s0_adapter_from_env() is not None"
        )
        code = (
            f"{install_line}\n"
            "try:\n"
            "    import hrd.g1plus.session\n"
            "    raise AssertionError('Expected transient ImportError')\n"
            "except ImportError:\n"
            "    pass\n"
            "import hrd.g1plus.session as gs\n"
            "import s0_bridge.runtime.b2_s0_adapter as mod\n"
            "assert mod._ACTIVE_HRD_ADAPTER == mod._INSTALLED_HRD_CONFIG and mod._ACTIVE_HRD_ADAPTER is not None\n"
            "assert gs._G1PlusControl._step_single_tick.__name__ == 'patched_step_single_tick'\n"
            "print('RETRY_INSTALL_OK')\n"
        )
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert "RETRY_INSTALL_OK" in p.stdout

    # 2. P1-3: Create clean recordings for both default g1_plus_flow=False and explicit g1_plus_flow=True,
    #    then replay each under ALL 4 initial hook states + conflicting global hook rejection!
    for flow_flag in (False, True):
        rec_dir = tmp_path / f"rec_flow_{int(flow_flag)}"
        rec_dir.mkdir()
        cfg = B2S0AdapterConfig(
            release_mode_variant="v6.2",
            reference_mode="flow_palm_v2",
            g1_plus_flow=flow_flag,
            policy_yaml=str(t9),
        )
        gen_code = (
            "from s0_bridge.runtime.b2_s0_adapter import B2S0AdapterConfig, activate_hrd_b2_s0_adapter\n"
            f"cfg = B2S0AdapterConfig.from_json({cfg.to_json()!r})\n"
            "with activate_hrd_b2_s0_adapter(cfg):\n"
            "    import hrd.g1plus.session as gs\n"
            f"    gs.run_one({str(rec_dir)!r}, {str(t9)!r})\n"
        )
        subprocess.run([sys.executable, "-c", gen_code], env=base_env, capture_output=True, text=True, check=True)

        for state in ("none", "pending_stdlib", "pending_runtime", "installed_match", "installed_conflict", "installed_policy_conflict"):
            out_dir = tmp_path / f"rep_flow_{int(flow_flag)}_{state}"
            out_dir.mkdir()
            env = dict(base_env)
            if state == "installed_conflict":
                bad_cfg = B2S0AdapterConfig(
                    release_mode_variant="v6.2",
                    reference_mode="flow_palm_v2",
                    g1_plus_flow=not flow_flag,
                    policy_yaml=str(t9),
                )
                env[ENV_ADAPTER_SPEC] = bad_cfg.to_json()
            elif state == "installed_policy_conflict":
                other_yaml = tmp_path / f"other_policy_{int(flow_flag)}.yaml"
                other_yaml.write_text("dummy: 1\n", encoding="utf-8")
                bad_cfg = B2S0AdapterConfig(
                    release_mode_variant="v6.2",
                    reference_mode="flow_palm_v2",
                    g1_plus_flow=flow_flag,
                    policy_yaml=str(other_yaml),
                )
                env[ENV_ADAPTER_SPEC] = bad_cfg.to_json()
            elif state != "none":
                env[ENV_ADAPTER_SPEC] = cfg.to_json()
            else:
                env.pop(ENV_ADAPTER_SPEC, None)

            if state == "none":
                setup = ""
            elif state == "pending_stdlib":
                setup = "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy; assert install_hrd_b2_s0_adapter_from_env_lazy() is True\n"
            elif state == "pending_runtime":
                setup = "from s0_bridge.runtime.b2_s0_adapter import install_hrd_b2_s0_adapter_from_env; assert install_hrd_b2_s0_adapter_from_env() is not None\n"
            else:
                setup = "from s0_bridge.hrd_env_hook import install_hrd_b2_s0_adapter_from_env_lazy; assert install_hrd_b2_s0_adapter_from_env_lazy() is True\nimport hrd.g1plus.session\n"

            if state in ("installed_conflict", "installed_policy_conflict"):
                run_code = (
                    f"{setup}"
                    "from s0_bridge.runtime.b2_s0_adapter import run_hrd_cold_replay_verified\n"
                    "try:\n"
                    f"    run_hrd_cold_replay_verified({str(rec_dir)!r}, backend='lml', record_dir={str(out_dir)!r})\n"
                    "    raise AssertionError('Expected conflict rejection')\n"
                    "except RuntimeError as e:\n"
                    "    assert 'conflicts with recorded locked config' in str(e)\n"
                    "print('CONFLICT_REJECTED_OK')\n"
                )
                proc = subprocess.run([sys.executable, "-c", run_code], env=env, capture_output=True, text=True, check=True)
                assert "CONFLICT_REJECTED_OK" in proc.stdout
            else:
                expect_restored = state != "installed_match"
                run_code = (
                    f"{setup}"
                    "from s0_bridge.runtime.b2_s0_adapter import get_hrd_adapter_stats, reset_hrd_adapter_stats, run_hrd_cold_replay_verified\n"
                    "import s0_bridge.runtime.b2_s0_adapter as mod\n"
                    "reset_hrd_adapter_stats()\n"
                    f"res = run_hrd_cold_replay_verified({str(rec_dir)!r}, backend='lml', record_dir={str(out_dir)!r})\n"
                    "assert res == {'ok': True}\n"
                    "st = get_hrd_adapter_stats()\n"
                    "assert st['preview_condition_ticks'] == 2, f'double-conditioned! {st}'\n"
                    "assert st['preview_idle_ticks'] == 1, f'bad idle count! {st}'\n"
                    "import hrd.g1plus.session as gs\n"
                    + (
                        "assert mod._ACTIVE_HRD_ADAPTER is None\n"
                        "assert gs._G1PlusControl._step_single_tick.__name__ == '_step_single_tick'\n"
                        if expect_restored
                        else "assert mod._ACTIVE_HRD_ADAPTER is not None\n"
                    )
                    + "print('REPLAY_STATE_OK')\n"
                )
                proc = subprocess.run([sys.executable, "-c", run_code], env=env, capture_output=True, text=True, check=True)
                assert "REPLAY_STATE_OK" in proc.stdout


def test_flow_palm_v3_bit_exact_remote_floor_invariance_and_targeted_fixes(tmp_path):
    """Gate 2.5 (flow_palm_v3): proves bit-exact 0.0 parity with frozen flow_palm on lr_remote_basket
    and floor_box T09..T12 while fixing put_bowl_sink, high-Z [0.29, 0.35] m + z_rel>0.25 osc damper,
    and combined walk+large-turn (T09) without affecting straight/short-turn/carry commands."""
    from s0_bridge.agent_api.motion_preview import G1PlusPreview
    from s0_data.agent_synth.online import OnlineSparse5Compiler, compile_command
    from web.recording import replay_episode_headless, save_episode

    t9 = _default_t9_yaml()
    cfg_v1 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    cfg_v3 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v3", policy_yaml=str(t9))
    assert cfg_v3.resolved_g1_plus_flow is True
    assert cfg_v3.manifest_metadata()["s0_fingerprint"] != cfg_v1.manifest_metadata()["s0_fingerprint"]

    # Positional constructor compatibility (g1_plus_flow_turn_preserve appended at end)
    c_pos = OnlineSparse5Compiler(
        50.0, 1.2, 4.0, 1.4, 2.0, 3.2, 10.0, True, None, False, False, False, True, False, True
    )
    assert c_pos.g1_plus_flow is True and c_pos.g1_plus_flow_turn_preserve is True

    # 1. Mutual exclusion of palm_v2 and palm_v3
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, legacy_dex3=False)
    model = world.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    spec = world.robot_spec
    bids = [model.body(name).id for name in spec.sparse5_bodies]
    enc = np.array([model.jnt_qposadr[model.joint(n).id] for n in spec.joint_names], dtype=int)
    p_offs = [
        (np.array([0.09, 0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.09, -0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]
    joints = data.qpos[enc].copy()
    attitude = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="mutually exclusive"):
        G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v2=True, palm_v3=True)

    # 2. Strict B2 enforcement
    with pytest.raises(ValueError, match="require feedback_mode='b2' and strict_b2_contract=True"):
        WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=False,
            reference_mode="flow_palm_v3", policy_yaml=str(t9),
        )

    def _window(z_pel=0.78, z_wr=1.00, y_l=0.10, y_r=-0.10):
        w = np.zeros((11, 6, 7), dtype=float)
        w[:, :, 3] = 1.0
        w[:, 0, 2] = z_pel
        w[:, 1, 2] = z_pel + 0.044
        w[:, 2, :3] = [0.35, y_l, z_wr]
        w[:, 3, :3] = [0.35, y_r, z_wr]
        w[:, 4, :3] = [0.0, 0.1185, 0.04]
        w[:, 5, :3] = [0.0, -0.1185, 0.04]
        return w

    # 3. High-Z [0.29, 0.35] m taper, z_rel > 0.25 m osc_ema gate, paired_inward, and NO pure-close freeze
    p3 = G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v3=True)
    reach_cmd = {"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.43, 0.02, 0.94], "orientation": "down"}]}}}
    # (a) Low-height bounce (z_rel = 0.00 m <= 0.25 m): osc_ema MUST stay 0.0 (protects floor_box/remote!)
    p3.begin(reach_cmd)
    w_low = _window(z_pel=0.55, z_wr=0.55)
    p3.condition(w_low, joints, attitude, idle=False)
    p3.palm_corr[1] = np.array([0.020, 0.0, 0.0])
    sh_idx = spec.joint_names.index("right_shoulder_pitch_joint")
    for k in range(25):
        j_osc = joints.copy()
        j_osc[sh_idx] += 0.25 if (k % 2 == 0) else -0.25
        p3.condition(w_low, j_osc, attitude, idle=True)
    assert float(p3.osc_ema[1]) == 0.0
    np.testing.assert_array_equal(p3.palm_corr[1], np.array([0.020, 0.0, 0.0]))

    # (b) High-height reversal (z_rel = 0.28 m > 0.25 m, g_high=1.0): osc_ema triggers and bleeds!
    p3.reset()
    p3.begin(reach_cmd)
    w_shelf = _window(z_pel=0.78, z_wr=1.06)  # z_rel = 0.28 m <= 0.29 m -> g_high = 1.0
    p3.condition(w_shelf, joints, attitude, idle=False)
    p3.palm_corr[1] = np.array([0.020, 0.0, 0.0])
    for k in range(30):
        j_osc = joints.copy()
        j_osc[sh_idx] += 0.25 if (k % 2 == 0) else -0.25
        p3.condition(w_shelf, j_osc, attitude, idle=True)
    assert float(p3.osc_ema[1]) > 0.18
    assert float(np.linalg.norm(p3.palm_corr[1])) < 0.015

    # (c) Partial high-Z taper (z_rel = 0.32 m -> g_high = 0.5) bounds BOTH active and idle decay <= 0.8mm / 0.003rad
    for is_idle in (False, True):
        p3.reset()
        p3.begin(reach_cmd)
        w_half = _window(z_pel=0.78, z_wr=1.10)  # z_rel = 0.32 m -> u_hz = 0.5 -> g_high = 0.5
        p3.condition(w_half, joints, attitude, idle=False)
        p3.palm_corr[1] = np.array([0.030, 0.0, 0.0])
        p3.palm_rot_corr[1] = np.array([0.10, 0.0, 0.0])
        p3.condition(w_half, joints, attitude, idle=is_idle)
        drop_pc = 0.030 - float(np.linalg.norm(p3.palm_corr[1]))
        drop_rc = 0.10 - float(np.linalg.norm(p3.palm_rot_corr[1]))
        assert 0.00079 <= drop_pc <= 0.0008 + 1e-12
        assert 0.00299 <= drop_rc <= 0.003 + 1e-12

    # (d) High carry z_rel = 0.36 m (e.g. C2v2 ep_12204 z_rel=0.373 m): g_high = 0.0 bleeds to 0.0
    p3.reset()
    p3.begin(reach_cmd)
    w_carry = _window(z_pel=0.78, z_wr=1.14)  # z_rel = 0.36 m >= 0.35 m -> g_high = 0.0
    p3.condition(w_carry, joints, attitude, idle=False)
    p3.palm_corr[1] = np.array([0.020, 0.0, 0.0])
    p3.palm_rot_corr[1] = np.array([0.06, 0.0, 0.0])
    for _ in range(30):
        p3.condition(w_carry, joints, attitude, idle=False)
    assert float(np.linalg.norm(p3.palm_corr[1])) == 0.0
    assert float(np.linalg.norm(p3.palm_rot_corr[1])) == 0.0

    # (e) Standing dual-hand inward clamp (put_bowl_sink, pos.z>=0.65): zero windup;
    #     crouched floor-level dual-hand inward reach (floor_box T12, pos.z<0.65): stays palm_active!
    bowl_cmd = {
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.32, 0.07, 0.945], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.32, -0.01, 0.945], "orientation": "inward"}], "grip": "power"},
        }
    }
    p3.reset()
    p3.begin(bowl_cmd)
    assert p3.paired_inward is True and p3.paired_reach is False and not p3.palm_active.any()
    w_bowl = _window(z_pel=0.78, z_wr=0.95, y_l=0.05, y_r=-0.05)
    for _ in range(15):
        p3.condition(w_bowl, joints, attitude, idle=False)
    assert float(np.linalg.norm(p3.palm_corr)) == 0.0 and float(np.linalg.norm(p3.palm_rot_corr)) == 0.0

    floor_t12_cmd = {
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.16, 0.42], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.42], "orientation": "inward"}], "grip": "power"},
        }
    }
    p3.reset()
    p3.begin(floor_t12_cmd)
    assert p3.paired_inward is False and p3.paired_reach is False and bool(p3.palm_active.all())

    # (f) Pure close does NOT freeze palm_corr in v3 (preserves lr_remote_basket T15 natural settle!)
    p3.reset()
    p3.begin(reach_cmd)
    p3.condition(w_low, joints, attitude, idle=False)
    p3.palm_corr[1] = np.array([0.015, 0.0, 0.010])
    p3.begin({"hands": {"right": {"grip": "power", "grip_at": "start"}}})
    assert p3._pure_close_hold is False
    assert float(np.linalg.norm(p3.palm_corr[1])) == 0.0

    # 4. Compiler g1_plus_flow_turn_preserve targeted scope + loaded-foot restart guard
    #    + BIT-EXACT Web parity with flow_palm on BOTH lr_remote_basket AND floor_box!
    rem_cmds = [
        {"pelvis_z": 0.55, "torso_rpy_deg": [0, 25, 0], "auto_slow": True, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.24, -0.29, 0.78], "orientation": "inward"}]}}, "duration_s": 1.3},
        {"auto_slow": True, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.4136, -0.2504, 0.5506], "orientation": "down"}]}}, "duration_s": 0.85},
        {"hands": {"right": {"grip": "power", "grip_at": "start"}}, "duration_s": 0.58},
    ]
    floor_cmds = [
        {"pelvis_z": 0.545, "torso_rpy_deg": [0, 25, 0], "auto_slow": True, "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.24, 0.45], "orientation": "inward"}]},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.24, 0.45], "orientation": "inward"}]},
        }, "duration_s": 1.6},
        {"auto_slow": True, "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.16, 0.45], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.45], "orientation": "inward"}], "grip": "power"},
        }, "duration_s": 1.0},
        {"pelvis_z": 0.76, "torso_rpy_deg": [0, 5, 0], "auto_slow": True, "hands": {
            "left": {"frame": "pelvis", "grip": "power"},
            "right": {"frame": "pelvis", "grip": "power"},
        }, "duration_s": 1.5},
    ]
    qpos_rem, qpos_floor = {}, {}
    ep_dir = tmp_path / "v3_remote_ep"
    for rm, cfg in (("flow_palm", cfg_v1), ("flow_palm_v3", cfg_v3)):
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=True, b2_s0_adapter=cfg,
        ) as s:
            if rm == "flow_palm_v3":
                start = s._start()
                # Combined walk+large-turn (T09) matches baseline G1+ gait (g1_plus_motion=True, g1_plus_flow=False) bit-for-bit
                t09 = {"base_move": {"target_xy": [0.98, 0.1959], "turn_deg": -25.3025}, "duration_s": 3.9, "wait_s": 0.3}
                tr_v3 = compile_command(start, t09, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_turn_preserve=True)
                tr_base = compile_command(start, t09, g1_plus_motion=True, g1_plus_flow=False)
                np.testing.assert_array_equal(tr_v3.sparse5_pos_O, tr_base.sparse5_pos_O)
                np.testing.assert_array_equal(tr_v3.sparse5_quat_O, tr_base.sparse5_quat_O)
                # Straight/diagonal turn=0 (FB_T03) and short turn (dist<0.04) stay bit-exact identical to g1_plus_flow=True
                for kept_cmd in (
                    {"base_move": {"target_xy": [0.9431, -0.3325], "turn_deg": 0.0}, "duration_s": 3.53, "wait_s": 0.45},
                    {"base_move": {"target_xy": [0.5847, -0.1946], "turn_deg": -6.3}, "duration_s": 2.52, "wait_s": 0.45},
                    {"base_move": {"target_xy": [0.036, 0.0], "turn_deg": 25.0}, "duration_s": 1.2},
                ):
                    ta = compile_command(start, kept_cmd, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_turn_preserve=True)
                    tb = compile_command(start, kept_cmd, g1_plus_motion=False, g1_plus_flow=True)
                    np.testing.assert_array_equal(ta.sparse5_pos_O, tb.sparse5_pos_O)
                    np.testing.assert_array_equal(ta.sparse5_quat_O, tb.sparse5_quat_O)
                # Gate 2.5 P1 regression: loaded-foot restart guard preserved across BOTH unitree_g1_plus & unitree_g1
                # even when turn_preserve disables g1_plus_flow (dist=0.26m > 0.25m, |turn_deg|=12 deg > 10 deg)
                from dataclasses import replace as _dc_replace
                from s0_data.agent_synth.online import _plan_footsteps_O
                for robot_name in ("unitree_g1_plus", "unitree_g1"):
                    prof_r = _dc_replace(start.profile, name=robot_name)
                    for lat_shift, turn_deg, expected_first in ((0.070, 12.0, "right"), (-0.070, -12.0, "left")):
                        pos_asym = start.sparse5_pos_O.copy()
                        pos_asym[4, :2] = [0.0, start.nominal_pose.half_stance_y - lat_shift]
                        pos_asym[5, :2] = [0.0, -start.nominal_pose.half_stance_y - lat_shift]
                        st_asym = _dc_replace(start, sparse5_pos_O=pos_asym, profile=prof_r)
                        cmd_asym = {"base_move": {"target_xy": [0.26, 0.0], "turn_deg": turn_deg}, "duration_s": 2.0, "auto_slow": False}
                        tr_asym = compile_command(
                            st_asym, cmd_asym, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_turn_preserve=True
                        )
                        assert abs((len(tr_asym.sparse5_pos_O) - 1) / tr_asym.fps - 2.0) < 1e-6
                        # First moving ankle must be the unloaded foot, not the loaded foot
                        l_move = np.linalg.norm(tr_asym.sparse5_pos_O[:, 4, :2] - pos_asym[4, :2], axis=1)
                        r_move = np.linalg.norm(tr_asym.sparse5_pos_O[:, 5, :2] - pos_asym[5, :2], axis=1)
                        t_l = int(np.argmax(l_move > 0.005))
                        t_r = int(np.argmax(r_move > 0.005))
                        actual_first = "left" if t_l < t_r else "right"
                        assert actual_first == expected_first
                        # Verify planner directly matches frozen flow lead foot
                        from s0_data.agent_synth.online import parse_command as _parse_cmd
                        bm = _parse_cmd(cmd_asym).base_move
                        steps_v3, _, _ = _plan_footsteps_O(
                            st_asym, bm, prof_r, start.nominal_pose,
                            g1_plus_motion=(robot_name == "unitree_g1_plus"), g1_plus_flow=False, g1_plus_safety=True,
                        )
                        assert steps_v3[0][0] == expected_first
            for c in rem_cmds:
                res = s.execute(c, observe=False)
                assert res["status"] == "ok"
            qpos_rem[rm] = np.array([fr["qpos"] for fr in s.frames])
            if rm == "flow_palm_v3":
                save_episode(s, ep_dir)
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=True, b2_s0_adapter=cfg,
        ) as s_fl:
            for c in floor_cmds:
                res = s_fl.execute(c, observe=False)
                assert res["status"] == "ok"
            qpos_floor[rm] = np.array([fr["qpos"] for fr in s_fl.frames])
    # Bit-exact 0.0 trajectory parity with frozen flow_palm on BOTH lr_remote_basket AND floor_box!
    np.testing.assert_array_equal(qpos_rem["flow_palm_v3"], qpos_rem["flow_palm"])
    np.testing.assert_array_equal(qpos_floor["flow_palm_v3"], qpos_floor["flow_palm"])
    rep = replay_episode_headless(ep_dir)
    assert rep["max_qpos_diff"] == 0.0
    man = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["reference_mode"] == "flow_palm_v3" and man["g1_plus_flow"] is True


def test_flow_palm_v4_diagonal_walk_and_standing_only_pure_close(tmp_path):
    """Gate 2.6 (flow_palm_v4): proves diagonal/curved walk preservation (|y|>0.12 or |turn|>10),
    standing-only _pure_close_hold (z_prev >= 0.70 m) orthogonal to crouched lr_remote_basket T15,
    defensive _inward_reach_z parsing, HRD wiring, and bit-exact 0.0 parity on remote/floor."""
    from dataclasses import replace as _dc_replace
    from s0_bridge.agent_api.motion_preview import G1PlusPreview, _inward_reach_z
    from s0_data.agent_synth.online import OnlineSparse5Compiler, _plan_footsteps_O, compile_command, parse_command
    from web.recording import replay_episode_headless, save_episode

    t9 = _default_t9_yaml()
    cfg_v1 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm", policy_yaml=str(t9))
    cfg_v3 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v3", policy_yaml=str(t9))
    cfg_v4 = B2S0AdapterConfig(release_mode_variant="v6.2", reference_mode="flow_palm_v4", policy_yaml=str(t9))
    assert cfg_v4.resolved_g1_plus_flow is True
    assert len({
        cfg_v1.manifest_metadata()["s0_fingerprint"],
        cfg_v3.manifest_metadata()["s0_fingerprint"],
        cfg_v4.manifest_metadata()["s0_fingerprint"],
    }) == 3

    # Positional constructor compatibility (g1_plus_flow_diag_preserve appended at end)
    c_pos = OnlineSparse5Compiler(
        50.0, 1.2, 4.0, 1.4, 2.0, 3.2, 10.0, True, None, False, False, False, True, False, False, True
    )
    assert c_pos.g1_plus_flow is True and c_pos.g1_plus_flow_diag_preserve is True

    # Defensive _inward_reach_z non-numeric/NaN handling (closes Gate 2.5 P2-2)
    assert _inward_reach_z({"waypoints": [{"pos": [0.3, 0.0, "bad"]}]}) is None
    assert _inward_reach_z({"waypoints": [{"pos": [0.3, 0.0, None]}]}) is None
    assert _inward_reach_z({"waypoints": [{"pos": [0.3, 0.0, float("nan")]}]}) is None
    assert _inward_reach_z({"waypoints": [{"pos": [0.3, 0.0, 0.85]}]}) == 0.85

    # Mutual exclusivity across all v2/v3/v4 pairs and triple
    world = compose_world("unitree_g1_plus", "dex3_1", "empty_sandbox", 0, False, legacy_dex3=False)
    model = world.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    spec = world.robot_spec
    bids = [model.body(name).id for name in spec.sparse5_bodies]
    enc = np.array([model.jnt_qposadr[model.joint(n).id] for n in spec.joint_names], dtype=int)
    p_offs = [
        (np.array([0.09, 0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.09, -0.04, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]
    joints = data.qpos[enc].copy()
    attitude = np.array([1.0, 0.0, 0.0, 0.0])
    for kw in (
        dict(palm_v2=True, palm_v3=True),
        dict(palm_v2=True, palm_v4=True),
        dict(palm_v3=True, palm_v4=True),
        dict(palm_v2=True, palm_v3=True, palm_v4=True),
    ):
        with pytest.raises(ValueError, match="mutually exclusive"):
            G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, **kw)

    # Strict B2 enforcement
    with pytest.raises(ValueError, match="require feedback_mode='b2' and strict_b2_contract=True"):
        WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=False,
            reference_mode="flow_palm_v4", policy_yaml=str(t9),
        )

    def _window(z_pel=0.78, z_wr=1.00, y_l=0.10, y_r=-0.10):
        w = np.zeros((11, 6, 7), dtype=float)
        w[:, :, 3] = 1.0
        w[:, 0, 2] = z_pel
        w[:, 1, 2] = z_pel + 0.044
        w[:, 2, :3] = [0.35, y_l, z_wr]
        w[:, 3, :3] = [0.35, y_r, z_wr]
        w[:, 4, :3] = [0.0, 0.1185, 0.04]
        w[:, 5, :3] = [0.0, -0.1185, 0.04]
        return w

    # 1. Standing-only _pure_close_hold (z_prev >= 0.70 m -> hold steady; z_prev < 0.70 m -> release to settle)
    p4 = G1PlusPreview(model, bids, enc, odometry=True, palm_feedback=True, palm_offsets=p_offs, palm_v4=True)
    reach_cmd = {"hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.43, 0.02, 0.94], "orientation": "down"}]}}}
    close_cmd = {"hands": {"right": {"grip": "power", "grip_at": "start"}}}

    # (a) Standing grasp (lr_book_basket T17 / R06 T11, z_pel=0.78): holds byte-exact steady across active/idle/resumed
    p4.begin(reach_cmd)
    w_stand = _window(z_pel=0.78, z_wr=1.02)
    p4.condition(w_stand, joints, attitude, idle=False)
    p4.palm_corr[1] = np.array([0.014, -0.006, 0.009])
    p4.palm_rot_corr[1] = np.array([0.03, -0.02, 0.01])
    p4.balance[:] = np.array([0.008, -0.005])
    p4.height = 0.012
    p4.begin(close_cmd)
    assert p4._pure_close_hold is True
    saved_pc = p4.palm_corr.copy()
    saved_rc = p4.palm_rot_corr.copy()
    saved_bal = p4.balance.copy()
    saved_h = float(p4.height)
    ref_out = None
    for is_idle in ([False] * 6 + [True] * 6 + [False] * 6):
        out = p4.condition(w_stand, joints, attitude, idle=is_idle)
        if ref_out is None:
            ref_out = out[0, 3].copy()
        np.testing.assert_array_equal(out[0, 3], ref_out)
        np.testing.assert_array_equal(p4.palm_corr, saved_pc)
        np.testing.assert_array_equal(p4.palm_rot_corr, saved_rc)
        np.testing.assert_array_equal(p4.balance, saved_bal)
        assert float(p4.height) == saved_h

    # (b) Crouched grasp (lr_remote_basket T15, z_pel=0.56 < 0.70, even after pelvis_z=None reach): NO pure-close hold!
    p4.reset()
    p4.begin(reach_cmd)
    w_crouch = _window(z_pel=0.56, z_wr=0.55)
    p4.condition(w_crouch, joints, attitude, idle=False)
    p4.palm_corr[1] = np.array([0.015, 0.0, 0.010])
    p4.begin(close_cmd)
    assert p4._pure_close_hold is False
    assert float(np.linalg.norm(p4.palm_corr[1])) == 0.0

    # (c) Standing tabletop paired_inward + high-Z [0.29, 0.35] m + z_rel > 0.25 m osc_ema inherited from v3
    p4.reset()
    p4.begin({
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.32, 0.07, 0.945], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.32, -0.01, 0.945], "orientation": "inward"}], "grip": "power"},
        }
    })
    assert p4.paired_inward is True and not p4.palm_active.any()
    p4.reset()
    p4.begin({
        "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.16, 0.42], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.42], "orientation": "inward"}], "grip": "power"},
        }
    })
    assert p4.paired_inward is False and bool(p4.palm_active.all())

    # 2. Compiler g1_plus_flow_diag_preserve: diagonal & curved long walks match baseline G1+ bit-for-bit,
    #    straight/pure-turn/short steps stay bit-exact to g1_plus_flow=True, and loaded-foot guard preserved.
    rem_cmds = [
        {"pelvis_z": 0.55, "torso_rpy_deg": [0, 25, 0], "auto_slow": True, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.24, -0.29, 0.78], "orientation": "inward"}]}}, "duration_s": 1.3},
        {"auto_slow": True, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.4136, -0.2504, 0.5506], "orientation": "down"}]}}, "duration_s": 0.85},
        {"hands": {"right": {"grip": "power", "grip_at": "start"}}, "duration_s": 0.58},
    ]
    floor_cmds = [
        {"pelvis_z": 0.545, "torso_rpy_deg": [0, 25, 0], "auto_slow": True, "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.24, 0.45], "orientation": "inward"}]},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.24, 0.45], "orientation": "inward"}]},
        }, "duration_s": 1.6},
        {"auto_slow": True, "hands": {
            "left": {"frame": "O", "waypoints": [{"pos": [0.34, 0.16, 0.45], "orientation": "inward"}], "grip": "power"},
            "right": {"frame": "O", "waypoints": [{"pos": [0.34, -0.16, 0.45], "orientation": "inward"}], "grip": "power"},
        }, "duration_s": 1.0},
        {"pelvis_z": 0.76, "torso_rpy_deg": [0, 5, 0], "auto_slow": True, "hands": {
            "left": {"frame": "pelvis", "grip": "power"},
            "right": {"frame": "pelvis", "grip": "power"},
        }, "duration_s": 1.5},
    ]
    qpos_rem, qpos_floor = {}, {}
    ep_dir = tmp_path / "v4_remote_ep"
    for rm, cfg in (("flow_palm", cfg_v1), ("flow_palm_v4", cfg_v4)):
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=True, b2_s0_adapter=cfg,
        ) as s:
            if rm == "flow_palm_v4":
                start = s._start()
                # Diagonal zero-turn walks (put_bowl_sink T07, lr_book_basket T06/T12, floor_box T03) + curved T09
                # MUST match standard G1+ gait (g1_plus_motion=True, g1_plus_flow=False) bit-for-bit!
                for fallback_cmd in (
                    {"base_move": {"target_xy": [0.58, -0.46], "turn_deg": 0.0}, "duration_s": 3.0, "wait_s": 0.3},
                    {"base_move": {"target_xy": [0.26, 0.59], "turn_deg": 0.0}, "duration_s": 3.0, "wait_s": 0.3},
                    {"base_move": {"target_xy": [0.95, 0.20], "turn_deg": 0.0}, "duration_s": 3.5, "wait_s": 0.3},
                    {"base_move": {"target_xy": [0.9431, -0.3325], "turn_deg": 0.0}, "duration_s": 3.53, "wait_s": 0.45},
                    {"base_move": {"target_xy": [0.98, 0.1959], "turn_deg": -25.3025}, "duration_s": 3.9, "wait_s": 0.3},
                ):
                    tr_v4 = compile_command(start, fallback_cmd, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_diag_preserve=True)
                    tr_base = compile_command(start, fallback_cmd, g1_plus_motion=True, g1_plus_flow=False)
                    np.testing.assert_array_equal(tr_v4.sparse5_pos_O, tr_base.sparse5_pos_O)
                    np.testing.assert_array_equal(tr_v4.sparse5_quat_O, tr_base.sparse5_quat_O)
                # Straight walks (R06), small-y walks (|y|<=0.12), pure turns, short diagonal (dist<=0.25), short turns
                # MUST stay bit-exact identical to g1_plus_flow=True!
                for kept_cmd in (
                    {"base_move": {"target_xy": [0.70, 0.0], "turn_deg": 0.0}, "duration_s": 2.6, "wait_s": 0.3},
                    {"base_move": {"target_xy": [0.60, -0.10], "turn_deg": -5.0}, "duration_s": 2.5, "wait_s": 0.3},
                    {"base_move": {"target_xy": [0.0, 0.0], "turn_deg": 35.0}, "duration_s": 1.6},
                    {"base_move": {"target_xy": [0.15, 0.15], "turn_deg": 0.0}, "duration_s": 1.4},
                    {"base_move": {"target_xy": [0.036, 0.0], "turn_deg": 25.0}, "duration_s": 1.2},
                ):
                    ta = compile_command(start, kept_cmd, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_diag_preserve=True)
                    tb = compile_command(start, kept_cmd, g1_plus_motion=False, g1_plus_flow=True)
                    np.testing.assert_array_equal(ta.sparse5_pos_O, tb.sparse5_pos_O)
                    np.testing.assert_array_equal(ta.sparse5_quat_O, tb.sparse5_quat_O)
                # Loaded-foot restart guard preserved across BOTH unitree_g1_plus & unitree_g1 on diagonal & curved fallback
                for robot_name in ("unitree_g1_plus", "unitree_g1"):
                    prof_r = _dc_replace(start.profile, name=robot_name)
                    for lat_shift, turn_deg, expected_first in ((0.070, 12.0, "right"), (-0.070, -12.0, "left")):
                        pos_asym = start.sparse5_pos_O.copy()
                        pos_asym[4, :2] = [0.0, start.nominal_pose.half_stance_y - lat_shift]
                        pos_asym[5, :2] = [0.0, -start.nominal_pose.half_stance_y - lat_shift]
                        st_asym = _dc_replace(start, sparse5_pos_O=pos_asym, profile=prof_r)
                        cmd_asym = {"base_move": {"target_xy": [0.26, 0.0], "turn_deg": turn_deg}, "duration_s": 2.0, "auto_slow": False}
                        tr_asym = compile_command(
                            st_asym, cmd_asym, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_diag_preserve=True
                        )
                        assert abs((len(tr_asym.sparse5_pos_O) - 1) / tr_asym.fps - 2.0) < 1e-6
                        bm = parse_command(cmd_asym).base_move
                        steps_v4, _, _ = _plan_footsteps_O(
                            st_asym, bm, prof_r, start.nominal_pose,
                            g1_plus_motion=(robot_name == "unitree_g1_plus"), g1_plus_flow=False, g1_plus_safety=True,
                        )
                        assert steps_v4[0][0] == expected_first
            for c in rem_cmds:
                res = s.execute(c, observe=False)
                assert res["status"] == "ok"
            qpos_rem[rm] = np.array([fr["qpos"] for fr in s.frames])
            if rm == "flow_palm_v4":
                save_episode(s, ep_dir)
        with WebSimSession(
            robot="unitree_g1_plus", hand_id="dex3_1", scene="empty_sandbox", seed=1,
            paused=True, feedback_mode="b2", strict_b2_contract=True, b2_s0_adapter=cfg,
        ) as s_fl:
            for c in floor_cmds:
                res = s_fl.execute(c, observe=False)
                assert res["status"] == "ok"
            qpos_floor[rm] = np.array([fr["qpos"] for fr in s_fl.frames])
    # Bit-exact 0.0 trajectory parity with frozen flow_palm on BOTH crouched remote AND floor crouch/lift!
    np.testing.assert_array_equal(qpos_rem["flow_palm_v4"], qpos_rem["flow_palm"])
    np.testing.assert_array_equal(qpos_floor["flow_palm_v4"], qpos_floor["flow_palm"])
    rep = replay_episode_headless(ep_dir)
    assert rep["max_qpos_diff"] == 0.0
    man = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["reference_mode"] == "flow_palm_v4" and man["g1_plus_flow"] is True

    # 3. Verify HRD adapter wiring for flow_palm_v4 (compiler flags + preview.palm_v4)
    from s0_bridge.runtime.b2_s0_adapter import build_g1_plus_preview
    prev_v4 = build_g1_plus_preview(
        model, bids, enc, reference_mode="flow_palm_v4", window=10, palm_offsets=p_offs
    )
    assert prev_v4 is not None and prev_v4.palm_v4 is True and prev_v4.palm_v3 is False and prev_v4.palm_v2 is False
    # Diagonal zero-turn loaded-foot restart check (|y|=0.13 > 0.12, dist=0.327 > 0.25, turn=0, not lateral)
    for robot_name in ("unitree_g1_plus", "unitree_g1"):
        prof_r = _dc_replace(start.profile, name=robot_name)
        for lat_shift, dy, expected_first in ((0.070, -0.13, "right"), (-0.070, 0.13, "left")):
            pos_asym = start.sparse5_pos_O.copy()
            pos_asym[4, :2] = [0.0, start.nominal_pose.half_stance_y - lat_shift]
            pos_asym[5, :2] = [0.0, -start.nominal_pose.half_stance_y - lat_shift]
            st_asym = _dc_replace(start, sparse5_pos_O=pos_asym, profile=prof_r)
            cmd_diag = {"base_move": {"target_xy": [0.30, dy], "turn_deg": 0.0}, "duration_s": 2.0, "auto_slow": False}
            tr_d = compile_command(
                st_asym, cmd_diag, g1_plus_motion=False, g1_plus_flow=True, g1_plus_flow_diag_preserve=True
            )
            assert abs((len(tr_d.sparse5_pos_O) - 1) / tr_d.fps - 2.0) < 1e-6
            l_move = np.linalg.norm(tr_d.sparse5_pos_O[:, 4, :2] - pos_asym[4, :2], axis=1)
            r_move = np.linalg.norm(tr_d.sparse5_pos_O[:, 5, :2] - pos_asym[5, :2], axis=1)
            assert ("left" if int(np.argmax(l_move > 0.005)) < int(np.argmax(r_move > 0.005)) else "right") == expected_first
            if robot_name == "unitree_g1_plus":
                tr_ref = compile_command(st_asym, cmd_diag, g1_plus_motion=True, g1_plus_flow=False)
                np.testing.assert_array_equal(tr_d.sparse5_pos_O, tr_ref.sparse5_pos_O)
