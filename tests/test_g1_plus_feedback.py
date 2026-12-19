"""Public feedback, inference isolation and replay on the native G1+ plant."""

import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from harness.broker import RobotBroker, build_codex_system_prompt
from harness.mcp_server import tools_for_gaze
from harness.public_schema import public_response, public_turn
from s0_bridge.agent_api.gaze import look_at
from s0_bridge.agent_api.odometry import G1Odometry
from s0_data.agent_synth.online import CommandRejectedError, resolve_measured_waypoints
from web.composer import BodyControl, compose_world
from web.drivers.base import audit_turns_zero_leakage
from web.recording import replay_episode_headless
from web.registry import ROOT
from web.session import WebSimSession, _WristAnchor

ROBOT = "unitree_g1_plus"
POLICY = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"


def _session(mode="b2", **kwargs):
    if not POLICY.is_file() or not POLICY.with_suffix(".onnx").is_file():
        pytest.skip("Native G1+ bundle unavailable")
    return WebSimSession(robot=ROBOT, hand_id="dex3_1", policy_yaml=POLICY, feedback_mode=mode, **kwargs)


def test_encoder_fk_has_no_free_root_or_scene_inputs():
    world = compose_world(ROBOT, "dex3_1", "g1p_bilateral_can_search")
    model = world.model
    data = mj.MjData(model)
    body = BodyControl(world)
    body.reset(data, 0)
    ids = [model.body(name).id for name in world.robot_spec.sparse5_bodies]
    odo = G1Odometry(model, ids)
    assert len(odo.encoders) == 29 + 2 + 14
    assert np.all(odo.encoders >= 7)
    a = odo.update(data.qpos[odo.encoders])
    assert a[0, 2] == pytest.approx(data.qpos[2], abs=0.03)
    data.qpos[:3] += [7.0, -12.0, 0.3]
    data.qpos[3:7] = [0.0, 0.0, 0.0, 1.0]
    mj.mj_forward(model, data)
    np.testing.assert_allclose(odo.update(data.qpos[odo.encoders]), a, atol=1e-12)
    odo.integrate(np.array([0., 0., 1.]), np.array([0., 0., 9.81]), 0.2)
    b = odo.update(data.qpos[odo.encoders])
    np.testing.assert_allclose(b[0, 3:], [np.cos(0.1), 0, 0, np.sin(0.1)], atol=1e-12)


def test_pelvis_imu_corrects_sustained_bias_but_keeps_real_turns():
    world = compose_world(ROBOT, "dex3_1", "empty_sandbox")
    model = world.model
    data = mj.MjData(model)
    BodyControl(world).reset(data, 0)
    odo = G1Odometry(model, [model.body(n).id for n in world.robot_spec.sparse5_bodies])
    q = data.qpos[odo.encoders]
    gravity = np.array([0., 0., 9.81])

    def integrate(rate, seconds):
        odo.reset()
        odo.update(q)
        for _ in range(seconds * 50):
            for _ in range(10):
                odo.integrate(rate, gravity, .002)
            odo.update(q)

    bias = np.array([.0025, -.002, .002])
    integrate(bias, 20)
    np.testing.assert_allclose(odo.angular_velocity(bias), 0., atol=1e-4)
    assert 2 * np.linalg.norm(odo.attitude[1:3]) < .002
    assert abs(odo.attitude[3]) * 2 < .012

    turn = np.array([0., 0., .2])
    integrate(turn, 5)
    np.testing.assert_array_equal(odo.angular_velocity(turn), turn)
    np.testing.assert_allclose(odo.attitude, [np.cos(.5), 0, 0, np.sin(.5)], atol=1e-12)


def test_only_explicit_O_wrist_uses_bounded_horizontal_correction():
    hands = {"left": {"waypoints": [{}]}, "right": {"frame": "pelvis", "waypoints": [{}]}}
    anchor = _WristAnchor(hands)
    plan = np.zeros((11, 6, 7))
    plan[..., 3] = 1
    plan[:, 2, :3] = [.2, .18, .9]
    initial = plan.copy()
    pose = plan[0].copy()
    root = pose[0]
    root[:3] = [-.2, 0., -.15]
    for step in range(50):
        corrected = anchor.apply(plan, pose)
        if step == 0:
            assert 0 < corrected[0, 2, 0] - .2 <= .01001
    np.testing.assert_array_equal(plan, initial)
    np.testing.assert_allclose(corrected[:, 2, 0], .26, atol=1e-5)
    corrected[:, 2, 0] = .2
    np.testing.assert_allclose(corrected, initial)
    assert _WristAnchor({"left": {"grip": "open"}}).apply(plan, pose) is plan

    hands["right"]["frame"] = "O"
    plan[:, 3, :3] = [.2, -.18, .9]
    pair = _WristAnchor(hands)
    root[3:] = [.995004165, 0, 0, .099833417]
    for _ in range(10):
        corrected = pair.apply(plan, pose)
    # A rigidly held object requires one transform for both hands.
    span = np.linalg.norm(corrected[:, 2, :3] - corrected[:, 3, :3], axis=1)
    np.testing.assert_allclose(span, .36, atol=1e-7)
    assert np.all(corrected[:, 2:4, 0] > .2)


def test_rise_trim_uses_shared_fk_residual_only_at_rest_and_stops_during_idle():
    plan = np.zeros((11, 6, 7))
    plan[..., 3] = 1
    plan[:, 2:4, 1] = [.2, -.2]
    pose = plan[0].copy()
    pose[2:4, 0] = [-.04, -.02]
    anchor = _WristAnchor({}, recover_open=True)
    plan[-1, 0, 0] = .1
    np.testing.assert_array_equal(anchor.apply(plan, pose), plan)
    plan[-1, 0, 0] = 0
    first = anchor.apply(plan, pose)
    np.testing.assert_allclose(first[:, 2:4, 0], .002)
    for _ in range(24):
        last = anchor.apply(plan, pose)
    np.testing.assert_allclose(last[:, 2:4, 0], .012)
    pose[2:4, 0] = .03
    np.testing.assert_array_equal(anchor.apply(plan, pose), last)
    np.testing.assert_array_equal(last[:, :, 1:], plan[:, :, 1:])
    assert not plan[:, :, 0].any()


def test_open_rise_replay_and_interruption_boundaries(tmp_path, monkeypatch):
    crouch = {
        "duration_s": 1.5, "pelvis_z": .67, "torso_rpy_deg": [0, 24, 0],
        "hands": {side: {"grip": "open", "waypoints": [{"pos": [.36, y, .85], "orientation": "inward"}]}
                  for side, y in (("left", .19), ("right", -.19))},
    }
    rise = {"duration_s": 1., "pelvis_z": .76, "base_move": {"target_xy": [-.16, 0]}}
    with _session() as s:
        def start():
            s.reset()
            assert s.execute(crouch, observe=False)["status"] == "ok"

        start()
        assert s.execute(rise, observe=False)["status"] == "ok"
        assert s._anchor.trim is not None
        expected = np.stack([f["qpos"] for f in s.frames])
        path = s.save_episode(tmp_path / "rise")
        with monkeypatch.context() as m:
            measure = s._measure
            def shifted():
                pose = measure()
                pose[:, :3] += [.4, -.3, -.2]
                return pose
            m.setattr(s, "_measure", shifted)
            start()
            s.execute(rise, observe=False)
            np.testing.assert_array_equal([f["qpos"] for f in s.frames], expected)
        start()
        cancelled = s._call(lambda: s._execute(rise, None, "manual", False, False, max_steps=10))
        assert cancelled["status"] == "cancelled" and s._anchor is None
        start()
        assert s.execute({**rise, "base_move": {"target_xy": [0, 0]}}, observe=False)["status"] == "ok"
        assert s._anchor.trim is None
        start()
        stop = s.execute({**rise, "observe_at": [.4], "pause_after_observe": True})
        assert stop["status"] == "paused_for_replan"
        assert s._anchor is None or s._anchor.trim is None
    assert replay_episode_headless(path)["max_qpos_diff"] == 0


@pytest.mark.parametrize("sole", ['type="capsule" size=".02 .01"', 'type="sphere" size=".03"'])
def test_fk_uses_floating_base_above_mount_and_excludes_scene_hinges(sole):
    model = mj.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body><joint/><geom type="sphere" size=".02"/></body>
      <body><freejoint/><geom type="sphere" size=".02"/>
        <body name="mount" pos="0 0 .793">
          <site name="imu"/>
          <body name="left" pos="0 .1 -.75">
            <joint/><geom {sole}/>
            <geom type="sphere" size=".2" contype="0" conaffinity="0"/>
          </body>
          <body name="right" pos="0 -.1 -.75">
            <joint/><geom {sole}/>
          </body>
        </body>
      </body>
    </worldbody>
    <sensor><accelerometer name="imu-pelvis-linear-acceleration" site="imu"/></sensor>
    </mujoco>""")
    mount = model.body("mount").id
    odo = G1Odometry(model, [mount] * 4 + [model.body(name).id for name in ("left", "right")])
    np.testing.assert_array_equal(odo.encoders, [8, 9])
    assert odo.update(np.zeros(2))[0, 2] == pytest.approx(.78)


def test_nonstandard_head_mount_aligns_public_ray_and_gaze():
    # A forward-looking Full40-style camera, much flatter than G1+'s stock eye.
    world = compose_world(ROBOT, "dex3_1")
    eye = world.model.camera(world.head_cam_name)
    eye.pos[:] = [0.04644, 0.0, 0.04294]
    eye.quat[:] = [0.5289483, 0.46926932, -0.46926932, -0.5289483]
    eye.quat[:] /= np.linalg.norm(eye.quat)
    with _session(world=world) as session:
        assert 6 < session.agent_prompt_options["camera_tilt_deg"] < 8
        target = np.array([1.2, -0.6, 1.07])
        first = session.observe()
        assert abs(first["cam_pose_O"]["forward"][2]) < 0.25
        cmd = {"gaze": {"target_O": target.tolist(), "stabilize": True}, "duration_s": 1.5}
        result = session.execute(cmd, first["observation_id"])
        obs = result["observation"]
        measured = session.data.camera(eye.name)
        frame = session._judge_frame()
        ray = frame.world_to_O_vec(-measured.xmat.reshape(3, 3)[:, 2])
        np.testing.assert_allclose(ray, obs["cam_pose_O"]["forward"], atol=0.005)
        np.testing.assert_allclose(frame.world_to_O_point(measured.xpos), obs["cam_pose_O"]["pos"], atol=0.005)
        desired = session._obs[first["observation_id"]].judge.O_to_world_point(target) - measured.xpos
        assert ray @ frame.world_to_O_vec(desired / np.linalg.norm(desired)) > np.cos(np.deg2rad(2.0))


@pytest.mark.parametrize("mode", ["b1", "b2"])
def test_sensor_schema_excludes_legacy_fields_even_in_nested_views_and_rejections(mode):
    view = {"neck": {"yaw_deg": 2.0}, "camera": {"intrinsics": [200.0], "width": 480}}
    sensor_view = {"camera": {"width": 480}}
    receipt = {
        "observation": view,
        "intermediate_observations": [view],
        "details": {"xy_drift_m": .013, "yaw_drift_deg": 1.2, "max_xy_drift_m": .10},
    }
    assert public_response(view, "observe", feedback_mode=mode) == sensor_view
    assert public_response(receipt, "execute", feedback_mode=mode) == {
        "observation": sensor_view,
        "intermediate_observations": [sensor_view],
        "details": {"max_xy_drift_m": .10},
    }
    turn = {"op": "execute", "request": {}, "response": receipt}
    assert not public_turn(turn, feedback_mode=mode)
    assert public_turn(turn, feedback_mode="b0")
    fault = {"status": "error", "message": "private world coordinates", "reason": "RuntimeError"}
    assert "private" not in public_response(fault, "execute", feedback_mode=mode)["message"]
    geometry = {"details": {"dist_m": 0.77, "shoulder_pos_O": [.03, 0, 1.]}}
    projected = public_response(geometry, feedback_mode=mode)
    assert projected == (geometry if mode == "b2" else {"details": {}})


def test_b1_rejection_keeps_compiler_measurements_in_the_private_log():
    with _session("b1") as s:
        oid = s.observe()["observation_id"]
        cmd = {"duration_s": 2., "hands": {"right": {"waypoints": [{"pos": [.84, -.21, .96]}]}}}
        first = s.execute(cmd, oid)
        # Change only the historical controller's current world pose, after exposure.
        s.sparse5_meas[:, 0] += .063
        second = s.execute(cmd, oid)
        assert first == second and first["reason"] == "UNREACHABLE_WRIST"
        assert "details" not in first
        a, b = (row["error"] for row in s.commands)
        assert a["details"]["dist_m"] != b["details"]["dist_m"]
        assert a["message"] != b["message"]
        turn = {"op": "execute", "request": {}, "response": a}
        assert not public_turn(turn, feedback_mode="b1")
        assert public_turn({**turn, "response": first}, feedback_mode="b1")
        assert public_turn(turn, feedback_mode="b2")


@pytest.mark.parametrize("mode", ["b1", "b2"])
def test_public_feedback_is_proprioceptive(mode, tmp_path, monkeypatch):
    with _session(mode) as session:
        execute = session.execute

        def with_legacy_metrics(*args):
            # Simulate an adapter accidentally returning the historical B0 receipts.
            return dict(execute(*args), idle_pelvis_drift_m=0.017, cmd_vs_measured={"pelvis_yaw_meas_deg": 22.0})

        monkeypatch.setattr(session, "execute", with_legacy_metrics)
        broker = RobotBroker(session, tmp_path)
        obs = broker.handle_request("observe")
        assert obs["exposure_sim_step"] == round(obs["sim_time_s"] * 50) == 25
        assert obs["obs_audit_mode"] == mode.upper()
        assert set(obs["cam_pose_O"]) == {"pos", "forward"}
        assert set(obs["camera"]) == {"width", "height", "fovy_deg", "coord_range"}
        assert set(obs["neck_state"]) == {"mode", "pitch_deg", "yaw_deg", "pitch_vel_deg_s", "yaw_vel_deg_s"}
        assert len(obs["hands"]["right"]["finger_q_rad"]) == 7
        res = broker.handle_request("execute", {
            "observation_id": obs["observation_id"],
            "command": {"duration_s": 0.6, "gaze": {"yaw_deg": 12}},
        })
        assert res["status"] == "ok"
        assert "motion_estimate" not in res
        assert {"idle_pelvis_drift_m", "cmd_vs_measured"}.isdisjoint(res)
        assert res["steps_executed"] == res["observation"]["exposure_sim_step"] - obs["exposure_sim_step"] == 30
        assert res["proprio_receipt"]["neck_yaw_deg"] == res["observation"]["neck_state"]["yaw_deg"]
        assert res["proprio_receipt"]["left_finger_closure"] == 0.0
        assert "cmd_vs_measured" in session.commands[0]
    log = tmp_path / "agent_turns.jsonl"
    for hidden in ("cmd_vs_measured", "drift_m", "torque_sat", "self_coll", "judge_frame", "base_odom"):
        assert hidden not in log.read_text()
    assert audit_turns_zero_leakage(log, tmp_path, feedback_mode=mode) == []
    turns = [json.loads(line) for line in log.read_text().splitlines()]
    turns[-1]["response"]["self_coll_pct"] = 0.5
    log.write_text("".join(json.dumps(t) + "\n" for t in turns))
    assert audit_turns_zero_leakage(log, tmp_path, feedback_mode=mode)


def test_b2_motion_estimate_follows_the_exposure_and_plan(tmp_path):
    with _session(motion_receipt=True) as s:
        broker = RobotBroker(s, tmp_path)
        first = broker.handle_request("observe")["observation_id"]
        result = broker.handle_request("execute", {
            "observation_id": first,
            "command": {"duration_s": 1.4, "base_move": {"target_xy": [0.21, 0.04], "turn_deg": 10}},
        })
        assert result["status"] == "ok"
        estimate = result["motion_estimate"]
        prior = s._obs[first].control
        xy = prior.world_to_O_point(s._estimated[0, :3])[:2]
        np.testing.assert_allclose(estimate["delta_xy_m"], xy, atol=5.1e-5)
        assert estimate["delta_yaw_deg"] == pytest.approx(
            np.degrees(s._obs[s.latest_observation_id].control.yaw_w - prior.yaw_w), abs=0.006
        )
        assert "left_palm_error_m" not in estimate
        cmd = {"duration_s": 1.4, "hands": {"right": {"frame": "O", "waypoints": [
            {"pos": [.32, -.22, .90], "orientation": "inward"},
        ]}}, "gaze": {"target_O": [.42, -.18, .81]}, "observe_at": [.45], "pause_after_observe": True}
        oid = s.latest_observation_id
        before = s._obs[oid].control
        result = broker.handle_request("execute", {"observation_id": oid, "command": cmd})
        assert result["status"] == "paused_for_replan"
        assert result["steps_executed"] < result["planned_steps"]
        estimate = result["motion_estimate"]
        actual = s._palms(s._estimated)[3, :3]
        planned = s._palms(s.sparse5_ref)[3, :3]
        np.testing.assert_allclose(estimate["right_palm_error_m"],
                                   before.world_to_O_vec(actual - planned), atol=5.1e-5)
        assert 0 <= estimate["gaze_offset_deg"] <= 180
        assert "motion_estimate" not in broker.handle_request("execute", {"observation_id": oid, "command": cmd})
        for other in ("b0", "b1", "b2"):
            assert "motion_estimate" not in public_response(result, "execute", feedback_mode=other)
        for steps in (0, -1, True, None):
            stopped = dict(result, status="stopped", steps_executed=steps)
            assert "motion_estimate" not in public_response(stopped, "execute", feedback_mode="b2", motion_receipt=True)
        for patch in ({"delta_xy_m": [0, 0, 0]}, {"yaw_error_deg": float("inf")},
                      {"right_palm_error_m": [0, False, 0]}, {"gaze_offset_deg": 181}, {"xpos": [0, 0, 0]}):
            raw = dict(result, motion_estimate={**estimate, **patch})
            assert "motion_estimate" not in public_response(raw, "execute", feedback_mode="b2", motion_receipt=True)
        turns = tmp_path / "agent_turns.jsonl"
        assert audit_turns_zero_leakage(turns, tmp_path, feedback_mode="b2")
        assert not audit_turns_zero_leakage(turns, tmp_path, feedback_mode="b2", motion_receipt=True)
        oid = s.latest_observation_id
        assert s.execute({"duration_s": 1.0, "hands": None}, oid)["status"] == "rejected"


def test_motion_estimate_aim_limit_uses_returned_view_after_turn():
    with _session(motion_receipt=True) as s:
        oid = s.observe()["observation_id"]
        target = [.4, -.35, .8]
        frame = s._obs[oid].control
        goal = frame.O_to_world_point(target)
        assert not look_at(s._gaze_target(goal, first=True))["clamped"]
        result = s.execute({
            "duration_s": 2.8, "base_move": {"target_xy": [.15, 0], "turn_deg": 90},
            "gaze": {"target_O": target, "stabilize": False},
        }, oid)
        assert result["status"] == "ok"
        assert result["motion_estimate"]["aim_clamped"]
        assert look_at(s._gaze_target(goal, first=False))["clamped"]
        residual = frame.world_to_O_vec(s._estimated[0, :3] - s.sparse5_ref[0, :3])
        np.testing.assert_allclose(result["motion_estimate"]["pelvis_error_m"], residual, atol=5.1e-5)


def test_b2_telemetry_cannot_move_the_robot(monkeypatch, tmp_path):
    def sample(s):
        obs = s.observe()
        result = s.execute({
            "duration_s": 1.4, "base_move": {"target_xy": [0.21, 0.04], "turn_deg": 10},
            "gaze": {"target_O": [0.5, -0.1, 0.6], "stabilize": True},
        }, obs["observation_id"])
        assert result["status"] == "ok"
        s._call(lambda: [s._idle() for _ in range(10)])
        return np.stack([f["qpos"] for f in s.frames]), result["observation"], result["motion_estimate"]

    with _session(motion_receipt=True) as s:
        baseline, before, estimate = sample(s)
        path = s.save_episode(tmp_path / "episode")
        measure = s._measure

        def shifted():
            pose = measure()
            pose[:, :3] += [1.0, -3.0, -0.8]
            return pose

        monkeypatch.setattr(s, "_measure", shifted)
        s.reset()
        changed, after, shifted_estimate = sample(s)
        assert shifted_estimate == estimate
        assert s.snapshot["cmd_vs_measured"]["pelvis_pos_err_m"] > 0.5
        np.testing.assert_array_equal(changed, baseline)
        for key in ("hands", "neck_state", "cam_pose_O", "pelvis_z_m", "upright"):
            assert after[key] == before[key]
    assert json.loads((path / "manifest.json").read_text())["feedback_mode"] == "b2"
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.0


def test_b2_editor_builds_from_the_estimate_even_if_telemetry_drifts(monkeypatch):
    from web.viser_app import ViserWebApp

    app = ViserWebApp(_session(), port=0)
    try:
        s = app.session
        measure = s._measure

        def shifted():
            pose = measure()
            pose[:, :3] += [0.3, -0.5, -0.2]
            return pose

        monkeypatch.setattr(s, "_measure", shifted)
        s.reset()
        app._align()
        np.testing.assert_allclose(app.gizmos["Pelvis"].position, s._estimated[0, :3])
        for gizmos in (True, False):
            app._build_command(gizmos)
            cmd = json.loads(app.raw.value)
            dz = 0 if gizmos else app.dz.value
            assert cmd["pelvis_z"] == pytest.approx(s._estimated[0, 2] + dz)
            if gizmos:
                assert "base_move" not in cmd
    finally:
        app.close()


def test_posture_sequence_keeps_the_stance_but_uses_the_live_gaze_frame():
    bend = {"pelvis_z": 0.64, "torso_rpy_deg": [0, 24, 0], "duration_s": 1.24}
    stand = {"pelvis_z": 0.75, "torso_rpy_deg": [0, 0, 0], "duration_s": 1.24}
    point = [0.4, 0.12, 0.12]
    with _session() as s:
        assert s.execute(bend, observe=False)["status"] == "ok"
        held = s.sparse5_ref.copy()
        assert s.execute({"gaze": {"pitch_deg": 8}, "duration_s": 0.4}, observe=False)["status"] == "ok"
        assert s.preview_command({"pelvis_z": 3})["status"] == "rejected"
        _, traj, target = s._call(lambda: s._compile(dict(stand, gaze={"target_O": point})))
        np.testing.assert_allclose(target, s._start().obs_frame.O_to_world_point(point), atol=1e-8)
        np.testing.assert_allclose(traj.sparse5_pos_W[-1, 2:], held[2:, :3], atol=1e-6)
        assert np.linalg.norm(held[2:, :3] - s._control_pose[2:, :3]) > 1e-3

        # Grip events keep the stance. A new reach starts at the measured
        # wrist and finishes at the point in the live observation frame.
        release = {"hands": {"right": {"grip": "open"}}, "duration_s": 0.5}
        assert s.execute(release, observe=False)["status"] == "ok"
        plan = s.preview_command(stand)
        np.testing.assert_allclose(plan["positions"][-1, 2:], held[2:, :3], atol=1e-6)
        goal = [0.36, -0.21, 0.83]
        reach = dict(stand, hands={"right": {"waypoints": [{"pos": goal, "orientation": "inward"}]}})
        plan = s.preview_command(reach)
        np.testing.assert_allclose(plan["positions"][0, 3], s._control_pose[3, :3], atol=1e-3)
        np.testing.assert_allclose(plan["palms"]["right"][-1], s._start().obs_frame.O_to_world_point(goal), atol=1e-6)
        np.testing.assert_allclose(plan["positions"][-1, 4:], held[4:, :3], atol=1e-6)

        # Contact commands use the sensed stance as well as the sensed palm.
        # Ask for the same point with a closing event, then for a carry.
        reach["hands"]["right"].update(grip="closed", grip_at="end")
        carry = dict(stand, hands={"right": {"frame": "pelvis", "grip": "power"}})
        for move in (reach, carry):
            plan = s.preview_command(move)
            np.testing.assert_allclose(plan["positions"][-1, 4:], s._control_pose[4:, :3], atol=1e-6)
        assert s.preview_command(dict(stand, hands={"left": None}))["status"] == "rejected"

        # Restore the live start after locomotion, with no old stance to replay.
        walk = {"duration_s": 1.8, "base_move": {"target_xy": [.24, 0], "turn_deg": 0}}
        assert s.execute(walk, observe=False)["status"] == "ok"
        plan = s.preview_command(stand)
        np.testing.assert_allclose(plan["positions"][-1, 2:], s._control_pose[2:, :3], atol=1e-6)


def test_invalid_dynamics_aborts_instead_of_returning_a_fall():
    with _session() as s:
        s.data.warning.number[mj.mjtWarning.mjWARN_BADQACC] = 1
        with pytest.raises(FloatingPointError, match="MuJoCo"):
            s.execute({"duration_s": 0.6}, observe=False)
        assert not s.fell and not s.frames
        with pytest.raises(RuntimeError, match="closed"):
            s.observe()


def test_native_dex3_order_and_grip_after_idle():
    from harness.env_adapter import DEX3_JOINT_SUFFIXES, get_dex3_preset

    with _session() as s:
        assert s.grip_modes == ("open", "closed", "power", "pinch", "lateral")
        modes = {"left": "pinch", "right": "lateral"}
        command = {"duration_s": 0.6, "hands": {side: {"grip": mode, "grip_at": "start"}
                                               for side, mode in modes.items()}}
        assert s.execute(command, observe=False)["status"] == "ok"
        s._call(lambda: [s._idle() for _ in range(10)])
        hands = s.observe()["hands"]
        for side, mode in modes.items():
            names = [f"{side}_hand_{suffix}_joint" for suffix in DEX3_JOINT_SUFFIXES]
            actual = np.array([s.data.joint(n).qpos[0] for n in names])
            assert hands[side]["grip"] == mode
            np.testing.assert_array_equal(hands[side]["finger_q_rad"], actual.round(4))
            preset = s.world.hand_controller.hand.presets[mode][side]
            np.testing.assert_allclose([preset[n] for n in names], get_dex3_preset(mode, side))
        assert abs(hands["left"]["finger_q_rad"][3] - hands["left"]["finger_q_rad"][5]) > 0.4


def test_gaze_frame_and_rate_preserve_the_motion_limits_and_replay(tmp_path):
    with _session() as s:
        goal = {"frame": "torso", "yaw_deg": 95}
        for gaze in (
            {"frame": "torso"}, {"max_rate_deg_s": 1}, {**goal, "frame": "O"},
            {"frame": "torso", "target_O": [1, 0, 0]},
            *({**goal, "max_rate_deg_s": v} for v in (0, True, 361, np.nan)),
        ):
            assert s.execute({"gaze": gaze}, observe=False)["status"] == "rejected"
        assert not s.frames

        def speed(gaze):
            result = s.execute({"duration_s": .1, "gaze": gaze}, observe=False)
            assert result["steps_executed"] == 5
            return np.degrees(s._gaze.velocity[1])

        assert speed({**goal, "max_rate_deg_s": 20}) == pytest.approx(20)
        assert speed(goal) == pytest.approx(60)
        assert speed({**goal, "max_rate_deg_s": 360}) == pytest.approx(100)
        assert speed({**goal, "max_rate_deg_s": 360}) == pytest.approx(120)
        # A lower request preserves the braking ramp.
        assert speed({**goal, "max_rate_deg_s": 30}) == pytest.approx(80)
        path = s.save_episode(tmp_path / "rate")
    assert replay_episode_headless(path)["max_qpos_diff"] == 0


def test_short_gaze_exposures_never_shorten_a_body_move_or_execute_past_a_stop():
    with _session() as s:
        look = {"duration_s": .1, "gaze": {"yaw_deg": 15}}
        for command in (
            {**look, "base_move": {"target_xy": [.1, 0]}},
            {**look, "duration_s": .09},
            {**look, "duration_s": 10.01},
            {**look, "observe_at": [.41, .42]},
            {**look, "observe_at": [.6, .2]},
            {"duration_s": .4, "hands": {"right": {"grip": "closed", "grip_at": "end"}},
             "observe_at": [.999], "pause_after_observe": True},
        ):
            assert s.execute(command)["status"] == "rejected"
        assert not s.frames and s.grip["right"] == "open"
        assert s.preview_command({**look, "duration_s": 10})["planned_steps"] == 500
        ref = s.sparse5_ref.copy()
        r = s.execute({**look, "observe_at": [.2, .8]})
        assert r["steps_executed"] == 5
        assert [o["exposure_sim_step"] for o in r["intermediate_observations"]] == [26, 29]
        np.testing.assert_array_equal(s.sparse5_ref, ref)


def test_b2_neck_setpoint_obeys_slew_limits_across_replan_and_surprise_cancel(tmp_path):
    with _session() as s:
        targets = [s.body.aux_target.copy()]
        tick = s._tick

        def record(*args, **kwargs):
            tick(*args, **kwargs)
            targets.append(s.body.aux_target.copy())

        s._tick = record
        r = s.execute({"duration_s": 1., "gaze": {"yaw_deg": 90, "pitch_deg": 35},
                       "observe_at": [.32], "pause_after_observe": True})
        assert r["status"] == "paused_for_replan" and r["steps_executed"] == 16
        neck = r["observation"]["neck_state"]
        assert neck["yaw_deg"] > 5
        s._call(lambda: [s._idle() for _ in range(15)])
        angles = np.degrees([f["qpos"][s.body.aux_q] for f in s.frames[16:]])
        assert np.max(abs(angles - [neck["pitch_deg"], neck["yaw_deg"]])) < 1.5

        reverse = {"duration_s": 1., "gaze": {"yaw_deg": -100}}
        r = s._call(lambda: s._execute(reverse, None, "manual", False, False, max_steps=14))
        assert r["status"] == "cancelled" and r["steps_executed"] == 14
        s._call(lambda: [s._idle() for _ in range(40)])
        speed = np.diff(np.degrees(targets), axis=0) * 50
        assert abs(speed).max() <= 120 + 1e-8
        assert abs(np.diff(speed, axis=0)).max() * 50 <= 400 + 1e-8
        del s._tick
        path = s.save_episode(tmp_path / "neck")
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.0


def test_native_step_limit_wins_over_replan_without_late_grip_or_clock_advancement(monkeypatch):
    with _session() as s:
        limit = s._seq + 10
        monkeypatch.setattr(s, "_budget_exhausted", lambda: s._seq >= limit)
        move = dict(duration_s=.4, hands={"right": {"grip": "closed", "grip_at": "end"}},
                    observe_at=[.5], pause_after_observe=True)
        for expected in (10, 0):
            result = s.execute(move)
            assert result["status"] == "stopped" and result["stop_reason"] == "step_budget_exhausted"
            assert result["steps_executed"] == expected
            assert result["observation"]["exposure_sim_step"] == s._seq == limit
            assert s.grip["right"] == "open" and "intermediate_observations" not in result


def test_b2_replan_drops_future_release_but_applies_one_at_the_exposure(tmp_path):
    with _session() as s:
        closed = s.execute(dict(duration_s=.5, hands={"right": {"grip": "power", "grip_at": "start"}}))
        obs = closed["observation"]
        for fraction, expected in ((.25, "power"), (.5, "open")):
            pos = obs["hands"]["right"]["palm_pos_O"]
            hand = dict(grip="open", grip_at="waypoint_2", waypoints=[
                dict(pos=pos, t_frac=t) for t in (.25, .5, 1.)
            ])
            move = dict(duration_s=1.6, hands={"right": hand}, observe_at=[fraction], pause_after_observe=True)
            result = s.execute(move, obs["observation_id"])
            assert result["status"] == "paused_for_replan"
            obs = result["observation"]
            assert s.grip["right"] == obs["hands"]["right"]["grip"] == expected
        path = s.save_episode(tmp_path / "waypoint_release")
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.


def test_b2_pause_stops_at_exposure_and_revokes_the_previous_observation(tmp_path):
    with _session() as s:
        obs = s.observe()
        first = obs["observation_id"]
        assert s.execute({"duration_s": 0.5, "pause_after_observe": True}, first)["reason"] == "INVALID_SCHEMA"
        r = s.execute({
            "base_move": {"target_xy": [0.48, 0]}, "duration_s": 1.8,
            "observe_at": [0.5], "pause_after_observe": True,
            "hands": {"right": {"grip": "power", "grip_at": "end"}},
        }, first)
        assert (r["status"], r["stop_reason"]) == ("paused_for_replan", "observe_at")
        assert r["steps_executed"] == len(s.frames) == round(r["planned_steps"] * 0.5)
        assert r["observation"]["exposure_sim_step"] == obs["exposure_sim_step"] + len(s.frames)
        assert s.grip["right"] == "open"
        assert s.execute({"duration_s": 0.5}, first)["reason"] == "OBSERVATION_STALE"
        r = s.execute({"duration_s": 0.6, "observe_at": [0.5]}, r["observation"]["observation_id"])
        assert r["status"] == "ok" and r["steps_executed"] == 30
        assert r["observation"]["exposure_sim_step"] - r["intermediate_observations"][0]["exposure_sim_step"] == 15
        path = s.save_episode(tmp_path / "interrupted")
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.0


def test_dev_probe_preserves_the_replan_wait_without_scoring_the_aborted_endpoint():
    from s0_dev.probe import _play

    view = {"duration_s": 1.0, "gaze": {"yaw_deg": 20}, "observe_at": [0.4], "pause_after_observe": True}
    prefix = {"command": view, "idle_ticks": 150}
    resume = {"command": {"duration_s": 0.6}, "idle_ticks": 0, "observe_at": 0}
    with _session() as s:
        status, rows = s._call(lambda: _play(s, {"steps": [prefix, resume]}))
        assert status == "completed" and s.idle_ticks == 150
        assert rows[0]["status"] == "paused_for_replan"
        assert rows[0]["execute_ticks"] == 20 and rows[0]["planned_ticks"] == 50
        assert "arrival_mm" not in rows[0] and "tail_3s" in rows[0]
        assert "arrival_mm" in rows[1] and s.commands[1]["start_tick"] == 170
        s.reset()
        status, _ = s._call(lambda: _play(s, {"steps": [{**prefix, "idle_ticks": 0}]}))
        assert status == "paused_for_replan"


def test_live_camera_warms_before_start_without_issuing_an_observation(monkeypatch):
    with _session(encoder_noise_std_rad=.01) as s:
        initial = s._encoder_rng.bit_generator.state
        events = []
        original = s._render_camera

        def draw():
            events.append((s.paused, s._seq))
            return original()

        monkeypatch.setattr(s, "_render_camera", draw)
        s.set_paused(False, warm_camera=True)
        s.set_paused(True)
        s.set_paused(False, warm_camera=True)
        s.set_paused(True)
        assert events == [(True, 25)]
        assert s._encoder_rng.bit_generator.state == initial
        assert not s._obs
        assert s.observe()["observation_id"] == "obs_000001"


@pytest.mark.parametrize("slow_view", [False, True])
def test_live_exposures_never_add_a_terminal_interval_or_burst_after_a_stall(monkeypatch, slow_view):
    with _session() as s:
        def measure():
            clock = [10.0]
            starts = []
            tick = s._tick

            def step(window):
                starts.append(clock[0])
                tick(window)

            def advance(seconds):
                clock[0] += seconds
                if len(starts) == 8:
                    clock[0] += 0.048  # A late wake-up, independent of camera latency.

            def expose():
                advance(0.075 if slow_view and len(starts) == 15 else 0.012)
                return {"exposure_sim_step": s._seq, "observation_id": str(s._seq)}

            with monkeypatch.context() as patch:
                patch.setattr("web.session.time", SimpleNamespace(monotonic=lambda: clock[0]))
                patch.setattr(s, "paused", False)
                patch.setattr(s._cancel, "wait", advance)
                patch.setattr(s, "_tick", step)
                patch.setattr(s, "_observe", expose)
                command = {"duration_s": 0.6, "gaze": {"pitch_deg": 2}, "observe_at": [0.5]}
                receipt = s._execute(command, None, "manual", True, False)
                return receipt, clock[0], s._next_tick, starts

        result, end, next_tick, starts = s._call(measure)
        assert result["observation"]["exposure_sim_step"] == 25 + result["steps_executed"]
        assert len(starts) == result["steps_executed"] == 30
        assert result["intermediate_observations"][0]["exposure_sim_step"] == 40
        assert starts[8] - starts[7] == pytest.approx(0.068)
        np.testing.assert_allclose(np.diff(starts[8:15]), 0.020)
        np.testing.assert_allclose(np.diff(starts[15:]), 0.020)
        assert end == pytest.approx(10 + result["duration_s"] + 0.048 + (0.055 if slow_view else 0))
        assert next_tick == end


def test_surprise_cancellation_lands_without_extra_steps_or_advancing_hand_targets(tmp_path):
    with _session() as s:
        command = {
            "duration_s": 1.8, "base_move": {"target_xy": [0.42, 0]},
            "gaze": {"yaw_deg": 60},
            "hands": {"right": {
                "frame": "O", "waypoints": [{"pos": [0.69, -0.2, 0.88]}],
                "grip": "power", "grip_at": "end",
            }},
        }
        plan = s.preview_command(command)
        pos = plan["positions"]
        peak = np.argmax(abs(pos[:, 4, 2] - pos[:, 5, 2]))
        assert abs(pos[peak, 4, 2] - pos[peak, 5, 2]) > 0.03
        receipt = s._call(lambda: s._execute(command, None, "manual", False, False, max_steps=peak + 1))
        assert receipt["status"] == "cancelled"
        assert receipt["steps_executed"] == peak + 1 == len(s.frames)
        np.testing.assert_array_equal(s.frames[-1]["sparse5_ref_pos"], pos[peak])
        np.testing.assert_array_equal(s.sparse5_ref[3, :3], pos[peak, 3])
        assert s.sparse5_ref[4, 2] == s.sparse5_ref[5, 2]
        for _ in range(40):
            s._call(s._idle)
        assert not s.fell and s.grip["right"] == "open"
        path = s.save_episode(tmp_path / "cancelled")
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.0


def _reach(pos, frame="O"):
    return {"duration_s": 1.4, "hands": {"right": {"frame": frame, "waypoints": [{"pos": pos}]}}}


def test_measured_waypoints_require_current_public_points_and_a_fixed_frame():
    tools = tools_for_gaze("full", measurement_refs=True, grip_modes=("open", "closed", "power", "pinch"))
    assert len(tools) == 5 and "measurement_id" in json.dumps(tools)
    assert '"lateral"' not in json.dumps(tools)
    assert '"lateral"' in json.dumps(tools_for_gaze("full"))
    assert '"grip_at"' not in json.dumps(tools_for_gaze("full", measurement_refs=True, grip_modes=()))
    assert "norm_xy" in json.dumps(tools)
    assert "measurement_id" not in json.dumps(tools_for_gaze("full"))
    execute = next(t for t in tools if t["name"] == "robot_execute")
    command = execute["inputSchema"]["properties"]["command"]["properties"]
    for hand in command["hands"]["properties"].values():
        timings = hand["properties"]["grip_at"]["enum"]
        assert timings == ["start", "end", *(f"waypoint_{n}" for n in range(1, 13))]
    assert "waypoint_1" not in json.dumps(tools_for_gaze("full"))
    assert "norm_xy" in json.dumps(command["gaze"]["properties"]["target_O"])
    prompt = build_codex_system_prompt("Reach", 2, measurement_refs=True)
    assert "norm_xy" in prompt and "then `robot_perceive`" not in prompt
    assert 'points=[{"x"' in prompt and '"quat_wxyz"' in prompt and '"t_frac": 0.5' not in prompt
    assert "cmd-vs-measured" not in json.dumps(tools)
    assert "norm_xy" not in build_codex_system_prompt("Reach", 2)
    points = {"p": [0.4, -0.1, 0.8]}
    ref = {"measurement_id": "p", "offset_O": [-0.05, 0, 0.03]}
    cmd = _reach(ref)
    numeric, used = resolve_measured_waypoints(cmd, points)
    assert used == points and cmd == _reach(ref)
    np.testing.assert_allclose(numeric["hands"]["right"]["waypoints"][0]["pos"], [0.35, -0.1, 0.83])
    assert resolve_measured_waypoints(numeric, {})[0] is numeric
    pixel = {"norm_xy": [450, 560], "offset_O": ref["offset_O"]}
    request = _reach(pixel)
    expansion, samples = resolve_measured_waypoints(
        request, {}, observation_id="o1", measure=lambda xy: points["p"],
    )
    assert expansion == numeric
    assert resolve_measured_waypoints(request, samples, observation_id="o1")[0] == numeric
    # One exposure, two distinct offsets, only one depth read.
    readings = []
    shared = {**request, "gaze": {"target_O": dict(pixel, offset_O=[0, 0, 0]), "stabilize": True}}
    both, used = resolve_measured_waypoints(
        shared, {}, observation_id="o1", measure=lambda xy: readings.append(xy) or points["p"],
    )
    assert readings == [[450, 560]] and used == samples
    assert both == {**numeric, "gaze": {"target_O": points["p"], "stabilize": True}}
    assert resolve_measured_waypoints({"gaze": shared["gaze"]}, samples, observation_id="o1")[0]["gaze"] == both["gaze"]
    with pytest.raises(CommandRejectedError):
        resolve_measured_waypoints(request, samples, observation_id="o2")
    for bad in (
        {"gaze": {"target_O": dict(pixel, offset_O=[0, 0])}},
        _reach(ref, "pelvis"), _reach(dict(ref, measurement_id="other")),
        _reach(dict(ref, norm_xy=[450, 560])), _reach(dict(pixel, norm_xy=[False, 2])),
        _reach(dict(pixel, norm_xy=[450, 1001])), _reach(dict(pixel, norm_xy=[1, np.nan])),
        _reach(dict(ref, offset_O=[True, 0, 0])), _reach(dict(ref, offset_O=[1, 0, np.nan])),
        _reach(dict(ref, world_pose=[0, 0, 0])),
    ):
        with pytest.raises(CommandRejectedError):
            resolve_measured_waypoints(bad, points)


def test_measured_reach_executes_and_replays_but_cannot_follow_a_moved_object(tmp_path):
    with _session(scene="desk_can_to_basket") as s:
        def public_point():
            obs = s.observe()
            # Select the red surface exclusively from the public RGB image.
            r, g, b = np.asarray(obs["rgb"], dtype=float).transpose(2, 0, 1)
            y, x = np.nonzero((r > 80) & (r > 1.8 * g) & (r > 1.8 * b))
            xy = [1000 * np.median(x) / (r.shape[1] - 1), 1000 * np.median(y) / (r.shape[0] - 1)]
            oid = obs["observation_id"]
            point = s.perceive([xy], oid)["points"][0]
            target = {"measurement_id": point["measurement_id"], "offset_O": [0, 0, 0]}
            reach = _reach(dict(target, offset_O=[-0.09, 0.0, 0.06]))
            return oid, {**reach, "gaze": {"target_O": target, "stabilize": True}}, xy

        oid, request, xy = public_point()
        s._call(lambda: [s._idle() for _ in range(15)])
        assert s.execute(request, oid)["status"] == "ok"
        assert s.commands[0]["requested_command"] == request
        assert s.execute(request, oid)["reason"] == "STALE_MEASUREMENT"
        path = s.save_episode(tmp_path / "measured")
        numeric = s.commands[0]["command"]
        positions = [f["qpos"] for f in s.frames]
        s.reset()
        oid = s.observe()["observation_id"]
        s._call(lambda: [s._idle() for _ in range(15)])
        assert s.execute(numeric, oid)["status"] == "ok"
        np.testing.assert_array_equal([f["qpos"] for f in s.frames], positions)

        s.reset()
        broker = RobotBroker(s, tmp_path / "inline-log")
        broker.provenance["actor_type"] = "scripted_probe"
        assert RobotBroker(s, tmp_path / "agent-log").provenance["actor_type"] == "llm_mcp"
        oid = broker.handle_request("observe")["observation_id"]
        inline = _reach({"norm_xy": list(map(float, xy)), "offset_O": [-0.09, 0.0, 0.06]})
        inline["gaze"] = {"target_O": {"norm_xy": list(map(float, xy)), "offset_O": [0, 0, 0]}, "stabilize": True}
        s._call(lambda: [s._idle() for _ in range(15)])
        receipt = broker.handle_request("execute", {"command": inline, "observation_id": oid})
        assert receipt["status"] == "ok"
        assert s.commands[0]["command"] == numeric
        np.testing.assert_array_equal([f["qpos"] for f in s.frames], positions)
        inline_path = s.save_episode(tmp_path / "inline")
        log = (tmp_path / "inline-log/agent_turns.jsonl").read_text()
        assert "norm_xy" in log
        assert {json.loads(line)["actor_type"] for line in log.splitlines()} == {"scripted_probe"}

        s.reset()
        oid, request, _ = public_point()
        s.data.joint("can_free").qpos[1] -= 0.12  # Test-only scene intervention.
        s._call(lambda: [s._idle() for _ in range(15)])
        assert s.execute(request, oid)["reason"] == "STALE_MEASUREMENT"
        assert s.execute(inline, oid)["reason"] == "STALE_MEASUREMENT"
        assert len(s.frames) == 15
    assert replay_episode_headless(path)["max_qpos_diff"] == 0.0
    assert replay_episode_headless(inline_path)["max_qpos_diff"] == 0.0
    commands = path / "commands.jsonl"
    entry = json.loads(commands.read_text().splitlines()[0])
    # Changing the answer key or the claimed duration does not alter qpos.
    commands.write_text(json.dumps({**entry, "judge_frame": [[1, 0, 0], 0]}))
    with pytest.raises(ValueError, match="scoring frame"):
        replay_episode_headless(path)
    commands.write_text(json.dumps({**entry, "steps_executed": 1}))
    with pytest.raises(ValueError, match="duration"):
        replay_episode_headless(path)
    entry["command"]["hands"]["right"]["waypoints"][0]["pos"][2] += 0.1
    commands.write_text(json.dumps(entry) + "\n")
    with pytest.raises(ValueError, match="Measured command"):
        replay_episode_headless(path)
    np.savez(path / "trajectory.npz", qpos=[[float("nan")]], idle_ticks=[0])
    with pytest.raises(ValueError, match="trajectory"):
        replay_episode_headless(path)
