"""Integration checks for the real headless and Viser paths."""

import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
import pytest

from harness.broker import RobotBroker, build_codex_system_prompt
from s0_bridge.sim2sim.runner import _build_eval_model
from web.composer import compose_world
from web.recording import FIELDS, replay_episode_headless
from web.registry import ROBOTS, ROOT, SCENES, available_hands, discover_trackers
from web.session import WebSimSession, run_b1_parity_benchmark

POLICY = ROOT / "outputs/deploy/unitree_g1_s2_pdcal/policy_s2.yaml"
MOVE = {"duration_s": 0.7, "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.25, -0.20, 0.78]}]}}}


@pytest.fixture
def tracker():
    if not POLICY.is_file():
        pytest.skip("G1 deployment bundle unavailable")
    return POLICY


def test_discovery(tmp_path, monkeypatch):
    monkeypatch.delenv("S0_DEPLOY_ROOT", raising=False)
    if POLICY.exists():
        assert POLICY in [t.yaml_path for t in discover_trackers()]
    monkeypatch.setenv("S0_DEPLOY_ROOT", str(tmp_path))
    assert discover_trackers(tmp_path / "missing") == []
    for name in ("unitree_g1_s2_v3", "unitree_g1_plus_s2_v1", "agibot_a3_s2_v3_prior", "unitree_h2_s2_v3", "unitree_g1_s2_v4"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "policy_s2.yaml").write_text("{}")
        (folder / "policy_s2.onnx").touch()
        (folder / "policy_bad.yaml").write_text("[")
        (folder / "policy_missing.yaml").write_text("{}")
    assert sorted(t.robot for t in discover_trackers()) == sorted([*ROBOTS, "unitree_g1"])
    custom = tmp_path / "my_tracker.yaml"
    custom.write_text("robot_name: agibot_a3\nmodel_path: custom.onnx")
    (tmp_path / "custom.onnx").touch()
    assert discover_trackers(custom)[0].robot == "agibot_a3"
    assert len(discover_trackers(policy_yaml=custom)) == 6
    assert {"debug", "dev"}.issubset({s.role for s in SCENES.values()})
    assert {s.role for s in SCENES.values()}.issubset({"debug", "dev", "heldout"})
    assert all(available_hands(robot)["none"] for robot in ROBOTS)


@pytest.mark.parametrize("robot", ROBOTS)
def test_composed_physics_and_pd_stance(robot):
    w = compose_world(robot)
    m = w.model
    baseline = _build_eval_model(w.robot_spec, closed_chain=robot == "agibot_a3")
    assert m.opt.timestep == 0.002
    assert len(w.body_joint_ids) == 29
    assert w.audit_info["has_weld_cheat"] is False
    assert m.neq == baseline.neq and (robot != "agibot_a3" or m.neq > 0)
    assert m.camera(w.head_cam_name).id >= 0 and m.ncam >= 3
    for attr in ("dof_armature", "dof_frictionloss", "actuator_ctrlrange", "body_mass", "geom_friction"):
        np.testing.assert_allclose(getattr(m, attr), getattr(baseline, attr))
    with WebSimSession(w) as s:
        assert len(s.body.chains) == (3 if robot == "agibot_a3" else 0)
        assert not s.execute({"duration_s": 2.0}, observe=False)["fell"]
        obs = s.observe()
        assert obs["rgb"].shape == (360, 480, 3)
        assert s.perceive([[500, 500]])["points"][0]["valid"]


@pytest.mark.parametrize("robot", ROBOTS)
def test_live_waist_limit_matches_loaded_model(robot):
    with WebSimSession(robot=robot) as s:
        upper = float(np.degrees(s.model.joint("waist_pitch_joint").range[1]))
        assert s.agent_prompt_options["pitch_bounds_deg"] == pytest.approx((-15, upper))
        assert s.preview_command({"torso_rpy_deg": [0, upper, 0]})["status"] == "ok"
        cmd = {"torso_rpy_deg": [0, 31, 0]}
        assert s.preview_command(cmd)["reason"] == "OUT_OF_RANGE"
        result = s.execute(cmd, source="agent", observe=False)
        assert result["reason"] == "OUT_OF_RANGE"
        assert result["details"]["bounds"][1] == pytest.approx(upper)
        assert not s.frames


def test_live_grip_matches_finger_actuation():
    grasp = {"hands": {"left": {"grip": "power"}}}
    with WebSimSession() as s:
        oid = s.observe()["observation_id"]
        assert s.preview_command(grasp, oid)["reason"] == "INVALID_GRIP"
        assert s.execute(grasp, oid, observe=False)["reason"] == "INVALID_GRIP"
        assert not s.frames and s.grip["left"] == "open"
        assert s.preview_command(grasp)["status"] == "ok"  # manual logical-grip benchmark

    if available_hands("unitree_g1")["dex3_1"]:
        with WebSimSession(hand_id="dex3_1") as s:
            prompt = build_codex_system_prompt("Reach.", 10, **s.agent_prompt_options)
            assert "dex3_1" in prompt and '"power"' in prompt and "lateral" not in prompt
            assert s.execute(grasp, source="agent", observe=False)["status"] == "ok"
            assert s.grip["left"] == "power"
            invalid = {"hands": {"left": {"grip": "lateral"}}}
            assert s.execute(invalid, source="agent", observe=False)["reason"] == "INVALID_GRIP"


def test_hand_mass_and_availability(monkeypatch, tmp_path):
    if available_hands("unitree_g1")["dex3_1"]:
        w = compose_world(hand_id="dex3_1")
        assert w.model.nu > 29
        assert list(w.audit_info["distal_mass_kg"].values()) == pytest.approx([0.765] * 2, rel=0.05)
    monkeypatch.setattr("web.registry.ASSETS_ROOT", tmp_path)
    assert not available_hands("unitree_g1")["dex3_1"]
    with pytest.raises(ValueError, match="unavailable"):
        compose_world(hand_id="dex3_1")


def test_compiler_and_broker(tracker, tmp_path):
    with WebSimSession(policy_yaml=tracker) as s:
        initial = s.data.qpos.copy()
        start = time.perf_counter()
        preview = s.preview_command(MOVE)
        assert time.perf_counter() - start < 0.2
        assert preview["positions"].shape[1:] == (6, 3)
        assert s.preview_command({"pelvis_z": 3})["reason"] == "OUT_OF_RANGE"
        np.testing.assert_array_equal(initial, s.data.qpos)
        assert not s.frames
        broker = RobotBroker(s, tmp_path)
        obs = broker.handle_request("observe")
        oid = obs["observation_id"]
        for op, key, items in [
            ("perceive", "points", [[500, 500]]),
            ("perceive_region", "boxes", [[250, 300, 600, 700]]),
        ]:
            resp = broker.handle_request(op, {"observation_id": oid, key: items})
            assert resp["status"] == "ok"
        rec = broker.handle_request("execute", {"observation_id": oid, "command": MOVE})
        assert rec["status"] == "ok" and rec["steps_executed"] == len(preview["positions"])
        assert rec["cmd_vs_measured"]["right_palm_err_m"] < 0.08
        assert rec["observation"]["observation_id"] != oid
        assert s.commands[-1]["source"] == "agent"
        assert s.idle_ticks == 0
        assert broker.handle_request("finish", {"status": "success"})["finished"]


@pytest.mark.parametrize("paused", [True, False])
def test_record_replay(tracker, tmp_path, paused):
    with WebSimSession(policy_yaml=tracker, paused=paused, seed=17, scene="desk_can_to_basket") as s:
        s.apply_push([15, 0, 0], duration_s=0.06)
        assert not s.data.xfrc_applied.any()
        assert s.execute({"pelvis_z": 9})["status"] == "rejected"
        obs = s.observe()
        time.sleep(0.12)
        assert (s.idle_ticks > 0) is (not paused)
        assert s.execute(MOVE, obs["observation_id"], observe=False)["status"] == "ok"
        path = s.save_episode(tmp_path / "episode")
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["scene_role"] == "dev" and manifest["seed"] == 17 and manifest["paused"] == paused
        assert len(manifest["tracker_sha256"]) == 64
        assert len((path / "commands.jsonl").read_text().splitlines()) == 3
        with np.load(path / "trajectory.npz") as z:
            assert set(FIELDS) <= set(z.files)
            assert z["sparse5_meas_pos"].shape[1:] == (6, 3)
            assert np.all(z["clock_paused"] == paused)
            assert np.all(np.diff(z["wall_elapsed_s"]) >= 0)
        metrics = json.loads((path / "metrics.json").read_text())
    report = replay_episode_headless(path)
    assert report["frames"] == metrics["total_ticks"]
    assert report["max_qpos_diff"] < 1e-4
    assert report["verifier"] == metrics["verifier"]


def test_desk_verifier_and_reset():
    with WebSimSession(scene="desk_can_to_basket", seed=123) as s:
        m, d, scene = s.model, s.data, s.world.scene
        can = d.joint("can_free")
        original = can.qpos.copy()
        s.reset(seed=123)
        np.testing.assert_allclose(can.qpos, original)
        s.reset(seed=42)
        assert not np.allclose(can.qpos[:2], original[:2])
        assert m.body("can").mass[0] == pytest.approx(0.18)
        np.testing.assert_allclose(m.geom("can_geom").friction, [0.8, 0.005, 0.0001])
        assert not s.finish()["verifier"]["passed"]
        assert s.execute({"duration_s": 0.7}, observe=False)["status"] == "ok"
        assert not s.finish()["verifier"]["passed"]  # Supported on desk outside basket.
        can.qpos[:3] = d.body("basket").xpos + [0, 0, 0.12]
        can.qvel[:] = 0
        mj.mj_forward(m, d)
        assert not s.finish()["verifier"]["passed"]  # Suspended.
        s.execute({"duration_s": 0.3}, observe=False)
        assert not s.finish()["verifier"]["passed"]  # Insufficient settle time.
        s.execute({"duration_s": 0.8}, observe=False)
        assert s.finish()["verifier"]["passed"]
        for key, value in [("fell", True), ("resting", False)]:
            changed = [*s.history[:-1], dict(s.history[-1], **{key: value})]
            assert not scene.verify(m, d, changed)["passed"]
        d.xfrc_applied[m.body("can").id, 2] = 1.0
        assert not s.finish()["verifier"]["passed"]
        d.xfrc_applied[:] = 0
        can.qvel[3] = 1
        assert not s.finish()["verifier"]["passed"]


def test_b1_parity(tracker, tmp_path):
    report = run_b1_parity_benchmark(tracker, hold_s=0.5, output_json=tmp_path / "b1.json")
    assert report["all_passed"] and len(report["scenarios"]) == 4
    for row in report["scenarios"].values():
        assert row["passed"] and not row["fell"]
        for key, delta in row.get("delta_from_baseline", {}).items():
            if key.endswith("_m"):
                assert abs(delta) < 0.035
            elif key.endswith("_mm"):
                assert abs(delta) < 10


def test_viser_smoke(tracker, tmp_path):
    from web.viser_app import ViserWebApp

    s = WebSimSession(policy_yaml=tracker)
    app = ViserWebApp(s, port=0)
    try:
        assert app.server.get_host() == "127.0.0.1" and app.server.get_port() > 0
        assert len(app.gizmos) == 3 and len(app.targets) == len(app.measured) == 6
        app.show_gizmos.value = True
        app._build_command(True)
        assert app.preview_command()["status"] == "ok" and len(app.paths) == 6
        assert app.preview_command({"pelvis_z": 4})["status"] == "rejected" and not app.paths
        s.execute(MOVE, observe=False)
        folder = s.save_episode(tmp_path / "inspect")
        app.load_replay(folder)
        app.timeline.value = 5
        np.testing.assert_array_equal(app._frame()["qpos"], s.frames[5]["qpos"])
        app._live()
        assert app._display.is_alive()
    finally:
        app.close()
    assert not s._thread.is_alive() and not app._display.is_alive()
