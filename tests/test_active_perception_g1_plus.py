"""G1+ active perception through the public tools and the real 500 Hz plant."""

import json

import mujoco as mj
import numpy as np
import pytest

from harness.broker import RobotBroker, build_codex_system_prompt
from harness.mcp_server import GAZE_CAPABILITIES, MCPServerHandler, tools_for_gaze
from s0_bridge.agent_api.gaze import (
    GazeController,
    camera_pose,
    forward_kinematics,
    look_at,
)
from web.composer import BodyControl, compose_world
from web.drivers.base import audit_turns_zero_leakage
from web.recording import replay_episode_headless
from web.registry import ROOT
from web.scenes.oracles import _crate, _motion, _pick
from web.session import DT, WebSimSession

ROBOT = "unitree_g1_plus"
BILATERAL_SCENE = "g1p_bilateral_can_search"
PLUS_POLICY = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
POLICY = ROOT / "outputs/deploy/unitree_g1_s2_v6/policy_s2.yaml"


def session(capability="full", **kwargs):
    if not POLICY.is_file() or not POLICY.with_suffix(".onnx").is_file():
        pytest.skip("G1 v6 deployment bundle unavailable")
    return WebSimSession(
        robot=ROBOT,
        hand_id="dex3_1",
        policy_yaml=POLICY,
        allow_cross_robot=True,
        gaze_capability=capability,
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["neutral_pd", "locked"])
def test_camera_extrinsics_and_neck_pd(mode):
    world = compose_world(ROBOT, neck_mode=mode)
    body, model = BodyControl(world), world.model
    data = mj.MjData(model)
    body.reset(data, 0)
    camera = model.camera("web_head_cam")
    assert camera.bodyid[0] == model.body("head_link").id
    np.testing.assert_array_equal(model.cam_resolution[camera.id], [480, 360])
    assert camera.fovy[0] == 76
    np.testing.assert_allclose(model.actuator_ctrlrange[body.aux_direct, 1], [41, 13.4])
    np.testing.assert_allclose(model.dof_armature[body.aux_v], [0.0036, 0.00218])
    rng = np.random.default_rng(4)
    for q in [np.zeros(2), *rng.uniform(body.aux_lo, body.aux_hi, (50, 2))]:
        data.qpos[body.aux_q] = q
        mj.mj_forward(model, data)
        cam = data.camera("web_head_cam")
        site = data.site("camera_left_reference")
        rot = cam.xmat.reshape(3, 3)
        np.testing.assert_allclose(-rot[:, 2], site.xmat.reshape(3, 3)[:, 0], atol=1e-8)
        np.testing.assert_allclose(cam.xpos, site.xpos, atol=1e-9)
        torso = data.body("torso_link")
        tr = torso.xmat.reshape(3, 3)
        pos, orientation = camera_pose(*q)
        np.testing.assert_allclose(tr.T @ (cam.xpos - torso.xpos), pos, atol=1e-9)
        np.testing.assert_allclose(tr.T @ rot, orientation, atol=1e-8)
        if not q.any():
            np.testing.assert_allclose(orientation[:, 0], [0, -1, 0], atol=1e-8)
            assert np.degrees(np.arcsin(orientation[2, 2])) == pytest.approx(45.3, abs=1e-4)


def test_exact_ik_and_limits():
    rng = np.random.default_rng(99)
    for q in rng.uniform([-0.43633, -2.0071], [0.62831, 2.0071], (50, 2)):
        pos, ray = forward_kinematics(*q)
        target = pos + rng.uniform(0.15, 3) * ray
        result = look_at(target)
        assert result["reachable"] and result["angular_error_deg"] < 0.1
        origin, forward = forward_kinematics(result["pitch_rad"], result["yaw_rad"])
        direction = (target - origin) / np.linalg.norm(target - origin)
        assert direction @ forward > np.cos(np.radians(0.1))
    for target in ([0, 0, 2], [-1, 0, 0], [0, 0, -1]):
        result = look_at(target)
        assert not result["reachable"] and result["clamped"]
        assert -25 <= result["pitch_deg"] <= 36 and abs(result["yaw_deg"]) <= 115


def test_discrete_braking_and_reversal():
    controller = GazeController()
    positions = [np.zeros(2)]
    for goal, ticks in [([36, 115], 20), ([-25, -115], 100), ([12, -17], 90)]:
        controller.goal[:] = np.radians(goal)
        positions.extend(controller.step() for _ in range(ticks))
    velocity = np.diff(np.degrees(positions), axis=0) / DT
    assert np.max(abs(velocity)) <= 120 + 1e-8
    assert np.max(abs(np.diff(velocity, axis=0) / DT)) <= 400 + 1e-8
    np.testing.assert_allclose(np.degrees(positions[-1]), [12, -17], atol=1e-8)


@pytest.mark.parametrize("capability", GAZE_CAPABILITIES)
def test_ablation_boundaries(capability):
    level = GAZE_CAPABILITIES.index(capability)
    schema = next(t for t in tools_for_gaze(capability) if t["name"] == "robot_execute")
    props = schema["inputSchema"]["properties"]["command"]["properties"]
    gaze = props.get("gaze", {}).get("properties", {})
    assert ("yaw_deg" in gaze) == (level >= 1)
    assert ("target_O" in gaze) == (level >= 2)
    assert ("stabilize" in gaze) == (level >= 3)
    assert ("observe_at" in props) == ("pause_after_observe" in props) == (level == 4)
    with session(capability) as s:
        prompt = build_codex_system_prompt("Explore.", 10, **s.agent_prompt_options)
        assert ("command.gaze" in prompt) == (level >= 1)
        assert s.observe()["neck"]["locked"] == (level == 0)
        commands = [
            {"gaze": {"pitch_deg": 10}},
            {"gaze": {"target_O": [1, 0, 0]}},
            {"gaze": {"target_O": [1, 0, 0], "stabilize": True}},
            {"observe_at": [0.5], "duration_s": 1},
            {"pause_after_observe": True, "duration_s": 1},
        ]
        for i, command in enumerate(commands):
            allowed = level >= min(i + 1, 4)
            assert (s.preview_command(command)["status"] == "ok") == allowed
            if not allowed:
                assert s.execute(command)["status"] == "rejected"
        assert not s.frames


def test_locked_override_and_validation():
    with session(neck_mode="locked") as s:
        assert s.gaze_capability == "locked"
        assert s.execute({"gaze": {"yaw_deg": 15}})["status"] == "rejected"
        s.execute({"duration_s": 0.5}, observe=False)
        np.testing.assert_array_equal(s.body.aux_target, [0, 0])
    with session() as s:
        for gaze in [
            None,
            {},
            {"pitch_deg": True},
            {"yaw_deg": 116},
            {"pitch_deg": -26},
            {"yaw_deg": np.nan},
            {"target_O": [0, np.inf, 0]},
            {"target_O": [0, 0]},
            {"target_O": [1, 0, 0], "pitch_deg": 0},
            {"stabilize": True},
            {"look_at_object": "can"},
            {"target_O": [1, 0, 0], "stabilize": 1},
        ]:
            assert s.execute({"gaze": gaze})["status"] == "rejected"
        for fractions in [[0], [1], [True], [np.nan], [0.1] * 5, "0.5"]:
            assert s.execute({"duration_s": 1, "observe_at": fractions})["status"] == "rejected"
        assert not s.frames


def test_angle_gaze_real_pixels_and_hold():
    with session("angle", scene="desk_can_to_basket") as s:
        initial = s.observe()
        ref = s.sparse5_ref.copy()
        r = s.execute({"gaze": {"yaw_deg": -45, "pitch_deg": 12}, "duration_s": 1.1})
        obs = r["observation"]
        assert r["status"] == "ok" and not r["fell"]
        assert np.mean(abs(initial["rgb"].astype(float) - obs["rgb"])) > 5
        assert obs["neck"]["cam_pose_O"] != initial["neck"]["cam_pose_O"]
        assert obs["neck"]["pitch_deg"] == pytest.approx(12, abs=2)
        assert obs["neck"]["yaw_deg"] == pytest.approx(-45, abs=2)
        assert abs(s.frames[0]["qpos"][s.body.aux_q[1]]) < np.deg2rad(0.2)
        r = s.execute({"gaze": {"pitch_deg": 0}})
        assert r["steps_executed"] == 30 and r["duration_s"] == pytest.approx(0.6)
        assert r["observation"]["neck"]["yaw_deg"] == pytest.approx(-45, abs=2)
        assert r["cmd_vs_measured"]["pelvis_pos_err_m"] < 0.03
        np.testing.assert_array_equal(s.sparse5_ref, ref)
        assert s.grip == {"left": "open", "right": "open"}


def test_spatial_fixation_and_encoder_noise():
    with session("target") as s:
        initial = s.observe()
        target = [1.0, 0.4, 0.0]
        s.execute({"gaze": {"target_O": target}, "duration_s": 1.2}, initial["observation_id"])
        hit = s.perceive([[500, 500]])["points"][0]
        assert hit["valid"] and np.linalg.norm(np.array(hit["pos_O"]) - target) < 0.04
    with session("target", encoder_noise_std_rad=0.01) as s:
        a, b = s.observe(), s.observe()
        assert a["neck"]["cam_pose_O"] != b["neck"]["cam_pose_O"]
        # EGL can round individual channels differently on successive renders.
        np.testing.assert_allclose(a["rgb"], b["rgb"], atol=1)
        assert a["sim_time_s"] == b["sim_time_s"]


def test_stabilized_crouch_and_walk():
    with session("stabilize") as s:
        target = s._start().obs_frame.O_to_world_point([1.0, 0.35, 0])
        d = mj.MjData(s.model)
        for i, motion in enumerate(
            [
                {"duration_s": 1.1},
                {"pelvis_z": 0.63, "duration_s": 1.3},
                {"pelvis_z": 0.76, "duration_s": 1.3},
                {"base_move": {"target_xy": [0.25, 0]}, "duration_s": 1.8, "wait_s": 0.5},
            ]
        ):
            frame = s._start().obs_frame
            gaze = {"target_O": frame.world_to_O_point(target).tolist(), "stabilize": True}
            r = s.execute({**motion, "gaze": gaze}, observe=False)
            assert r["status"] == "ok"
            if i == 0:
                continue
            for row in s.frames[-r["steps_executed"] :]:
                d.qpos[:] = row["qpos"]
                mj.mj_forward(s.model, d)
                cam = d.camera("web_head_cam")
                ray = -cam.xmat.reshape(3, 3)[:, 2]
                delta = target - cam.xpos
                assert ray @ delta / np.linalg.norm(delta) > np.cos(np.radians(3))
        assert s.sparse5_meas[0, 0] > 0.15


def test_checkpoints_and_deterministic_replay(tmp_path):
    with session() as s:
        start = s.observe()
        cmd = {"gaze": {"yaw_deg": 30}, "duration_s": 1, "observe_at": [0.2, 0.6, 0.8]}
        result = s.execute(cmd, start["observation_id"])
        views = result["intermediate_observations"]
        assert [o["sim_time_s"] - start["sim_time_s"] for o in views] == pytest.approx(cmd["observe_at"])
        for obs in views:
            assert s.perceive([[500, 500]], obs["observation_id"])["points"][0]["valid"]
            assert s.perceive_region([[420, 420, 580, 580]], obs["observation_id"])["status"] == "ok"
        cmd.update(gaze={"target_O": [1, 0, 0], "stabilize": True}, pause_after_observe=True)
        result = s.execute(cmd, result["observation"]["observation_id"])
        assert result["status"] == "paused_for_replan"
        assert result["steps_executed"] == result["total_ticks"] == 10
        assert result["sim_time_s"] - start["sim_time_s"] == pytest.approx(1.2)
        assert result["intermediate_observations"] == [result["observation"]]
        oid = result["observation"]["observation_id"]
        assert s.execute({"gaze": {"yaw_deg": 0}}, oid)["status"] == "ok"
        path = s.save_episode(tmp_path / "episode")
    assert json.loads((path / "manifest.json").read_text())["gaze_capability"] == "full"
    assert json.loads((path / "commands.jsonl").read_text().splitlines()[1])["command"] == cmd
    assert replay_episode_headless(path)["max_qpos_diff"] < 1e-6


def test_mcp_checkpoint_images_and_audit(tmp_path):
    with session() as s:
        broker = RobotBroker(s, tmp_path)
        oid = broker.handle_request("observe")["observation_id"]

        class Client:
            call = broker.handle_request

        handler = MCPServerHandler(Client(), s.gaze_capability)
        args = {"observation_id": oid, "command": {"gaze": {"pitch_deg": 10}, "observe_at": [0.3, 0.7]}}
        response = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "robot_execute", "arguments": args},
            }
        )["result"]
        assert sum(item["type"] == "image" for item in response["content"]) == 3
        text = response["content"][0]["text"]
        assert "image_jpeg_b64" not in text
        first = json.loads(text)["intermediate_observations"][0]["observation_id"]
        assert (
            broker.handle_request("perceive", {"observation_id": first, "points": [[500, 500]]})["status"]
            == "ok"
        )
        assert broker.handle_request("execute", {**args, "observation_id": first})["status"] == "rejected"
        log = tmp_path / "agent_turns.jsonl"
        assert audit_turns_zero_leakage(log, tmp_path) == []
        assert "image_jpeg_b64" not in log.read_text()
    for bad in [
        {"gaze": {"object_name": "can"}},
        {"gaze": {"target_O": {"name": "can"}}},
        {"neck": {"cam_pose_O": {"gt_pose": []}}},
        {"intermediate_observations": [{"object_pose_O": []}]},
        {"look_at_object": "can"},
    ]:
        log.write_text(json.dumps(bad))
        assert audit_turns_zero_leakage(log, tmp_path)


def _geom_pixels(seg, model, name):
    return np.argwhere((seg[:, :, 0] == model.geom(name).id) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM))


def test_bilateral_neutral_view():
    images = []
    for seed, y in [(0, 0.76), (1, -0.76)]:
        world = compose_world(ROBOT, "dex3_1", BILATERAL_SCENE, seed=seed)
        model = world.model
        body, data = BodyControl(world), mj.MjData(model)
        body.reset(data, seed)
        assert data.geom("desk_top").xpos[1] == data.body("basket").xpos[1] == 0
        desk_top_z = float(data.geom("desk_top").xpos[2] + model.geom("desk_top").size[2])
        basket_bottom_z = float(data.geom("basket_base").xpos[2] - model.geom("basket_base").size[2])
        assert basket_bottom_z >= desk_top_z - 1e-4
        can = data.body("can").xpos
        np.testing.assert_allclose(can[:2], [0.35, y], atol=0.015)
        assert can[2] - model.geom("can_geom").size[1] >= data.body("desk").xpos[2]
        with mj.Renderer(model, height=360, width=480) as renderer:
            renderer.update_scene(data, camera="web_head_cam")
            images.append(renderer.render())
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="web_head_cam")
            seg = renderer.render()
            assert len(_geom_pixels(seg, model, "can_geom")) == 0
            assert len(_geom_pixels(seg, model, "basket_base")) > 1000
        # A session can change seeds without recompiling its world.
        body.reset(data, 1 - seed)
        assert data.body("can").xpos[1] == pytest.approx(-y, abs=0.015)
    np.testing.assert_array_equal(*images)


def _bilateral_commands(seed):
    # Calibrate each sidestep for the native tracker's measured lateral travel.
    if seed == 0:
        hand, sign = "left", 1
        approach, carry = _motion(1.8, step=0.55, wait=0.3), _motion(2.0, step=-0.68)
        x, y, drop = 0.35, 0.21, [0.50, 0, 0.91]
    else:
        hand, sign = "right", -1
        approach, carry = _motion(1.8, step=-0.55, wait=0.3), _motion(1.8, step=0.55)
        x, y, drop = 0.36, -0.21, [0.49, 0, 0.90]

    def reach(seconds, path, **options):
        return _motion(seconds, **{hand: path}, **options)

    return [
        approach,
        reach(1.4, [[0.16, sign * 0.24, 0.94], [x, y, 0.97]]),
        reach(0.65, [x, y, 0.76]),
        reach(0.4, [x, y, 0.76], closed=True),
        reach(0.7, [0.35, sign * 0.21, 0.985], closed=True),
        carry,
        reach(0.8, drop, closed=True),
        reach(0.55, [0.45, sign * 0.06, 1.06], wait=3.0),
    ]


@pytest.mark.parametrize("seed,yaw", [(0, 55), (1, -55)])
def test_bilateral_discovery_and_real_physics_rollout(seed, yaw):
    if not PLUS_POLICY.is_file() or not PLUS_POLICY.with_suffix(".onnx").is_file():
        pytest.skip("Native G1+ deployment bundle unavailable")
    with WebSimSession(
        robot=ROBOT, hand_id="dex3_1", scene=BILATERAL_SCENE, seed=seed, policy_yaml=PLUS_POLICY
    ) as s:
        assert s.world.scene.no_weld(s.model)
        receipt = s.execute({"gaze": {"yaw_deg": yaw}, "duration_s": 1.5}, source="agent")
        assert receipt["status"] == "ok"
        assert receipt["observation"]["neck"]["yaw_deg"] == pytest.approx(yaw, abs=2)
        assert s.data.body("can").xmat[8] > 0.999
        with mj.Renderer(s.model, height=360, width=480) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(s.data, camera="web_head_cam")
            seen = _geom_pixels(renderer.render(), s.model, "can_geom")
        assert len(seen) > 100 and np.linalg.norm(seen.mean(axis=0) - [180, 240]) < 80
        xy = 1000 * seen.mean(axis=0)[::-1] / [479, 359]
        hit = s.perceive([xy.tolist()], receipt["observation"]["observation_id"])["points"][0]
        target = s._start().obs_frame.world_to_O_point(s.data.body("can").xpos)
        assert hit["valid"] and np.linalg.norm(hit["pos_O"] - target) < 0.05

        for i, command in enumerate(_bilateral_commands(seed)):
            receipt = s.execute(command, source="agent", observe=False)
            assert receipt["status"] == "ok", (i, receipt)
        result = s.finish()
        verifier = result["verifier"]
        assert not result["fell"] and verifier["passed"], verifier
        assert verifier["had_hand_lift"] and verifier["unassisted"]
        assert verifier["resting"] and verifier["settled"] and not verifier["held"]


@pytest.mark.parametrize(
    "scene,geom,pitch,yaw",
    [
        ("g1p_lateral_desk_can", "can_geom", 0, -65),
        ("g1p_close_floor_pick", "item_geom", 30, 0),
        ("g1p_bimanual_carry_find", "pallet_top", 0, 80),
    ],
)
def test_scene_visibility_and_verification(scene, geom, pitch, yaw):
    with session("locked", scene=scene) as locked:
        neutral_cam = locked.data.camera("web_head_cam").xmat.copy()
        neutral_pos = locked.data.camera("web_head_cam").xpos.copy()
        locked_state = locked.data.qpos.copy()
    with session("angle", scene=scene) as s:
        np.testing.assert_array_equal(s.data.qpos, locked_state)
        np.testing.assert_array_equal(s.data.camera("web_head_cam").xpos, neutral_pos)
        np.testing.assert_array_equal(s.data.camera("web_head_cam").xmat, neutral_cam)
        assert s.world.scene.no_weld(s.model)
        initial = s.finish()["verifier"]
        assert not initial["passed"]
        with mj.Renderer(s.model, height=360, width=480) as renderer:
            renderer.enable_segmentation_rendering()

            def pixels():
                renderer.update_scene(s.data, camera="web_head_cam")
                return _geom_pixels(renderer.render(), s.model, geom)

            neutral = pixels()
            if pitch:
                # The raised block is visible, but entirely in the bottom quarter.
                assert np.min(neutral[:, 0]) > 0.75 * 360
                assert neutral[:, 0].mean() > 0.8 * 360
            else:
                assert len(neutral) == 0
            r = s.execute({"gaze": {"yaw_deg": yaw, "pitch_deg": pitch}, "duration_s": 1.5})
            assert r["status"] == "ok"
            seen = pixels()
            assert len(seen) > 50 and np.linalg.norm(seen.mean(axis=0) - [180, 240]) < 80
            if pitch:
                assert abs(seen[:, 0].mean() - 180) < 15
        assert not s.finish()["verifier"]["passed"]
        s.reset()
        assert s.finish()["verifier"] == initial


def test_viser_gaze_builder():
    from web.viser_app import ViserWebApp

    app = ViserWebApp(session=session(), port=0)
    try:
        app.yaw.value = 20
        app._build_gaze()
        assert json.loads(app.raw.value)["gaze"] == {"pitch_deg": 0, "yaw_deg": 20}
        app.use_target.value = True
        app._gaze_controls()
        app.stabilize.value = True
        app.observe_at.value = "0.25, 0.75"
        app.pause_after.value = True
        app.raw.value = '{"pelvis_z": 0.65}'
        app._build_gaze(combine=True)
        assert json.loads(app.raw.value) == {
            "pelvis_z": 0.65,
            "gaze": {"target_O": [1, 0, 0], "stabilize": True},
            "observe_at": [0.25, 0.75],
            "pause_after_observe": True,
        }
        assert app.preview_command()["status"] == "ok"
        app.gaze_capability.value = "locked"
        app._load()
        assert not app.gaze_folder.visible
        assert app.preview_command()["status"] == "rejected"
    finally:
        app.close()


def test_stationary_hold_identical_across_capabilities():
    def hold(mode, **command):
        with session(mode) as s:
            receipt = s.execute({"duration_s": 0.6, **command}, observe=False)
            assert receipt["status"] == "ok"
            refs = [np.c_[f["sparse5_ref_pos"], f["sparse5_ref_quat"]] for f in s.frames]
            return receipt, refs, s.data.qpos.copy()

    locked, stationary, q = hold("locked")
    active, gaze, q_gaze = hold("full", gaze={"pitch_deg": 0, "yaw_deg": 0})
    assert locked["steps_executed"] == active["steps_executed"] == 30
    assert locked["sim_time_s"] == active["sim_time_s"]
    np.testing.assert_array_equal(stationary, gaze)
    assert np.max(abs(q - q_gaze)) < 1e-9


@pytest.mark.parametrize(
    "gaze",
    [
        {"yaw_deg": 90, "pitch_deg": 35},
        {"target_O": [0.08, 1, 1.2], "stabilize": True},
    ],
)
def test_checkpoint_brakes_during_unpaused_replanning(gaze):
    with session(paused=False) as s:
        r = s.execute({"duration_s": 1, "gaze": gaze, "observe_at": [0.32], "pause_after_observe": True})
        assert r["status"] == "paused_for_replan"
        neck = r["observation"]["neck"]
        checkpoint = np.array([neck["pitch_deg"], neck["yaw_deg"]])
        # Run exactly 300 ms on the simulation owner, independent of wall-clock load.
        s._call(lambda: [s._idle() for _ in range(15)])
        start = s.commands[-1]["start_tick"] + r["steps_executed"]
        views = np.degrees([f["qpos"][s.body.aux_q] for f in s.frames[start : start + 15]])
        assert len(views) == 15 and not s.paused
        assert np.max(abs(views - checkpoint)) < 1.5


def test_gaze_transform_overflow_is_rejected_before_recording(tmp_path):
    with session() as s:
        cmd = {"gaze": {"target_O": [np.finfo(float).max] * 3, "stabilize": True}}
        assert s.preview_command(cmd)["status"] == "rejected"
        assert s.execute(cmd)["status"] == "rejected"
        assert not s.commands and not s.frames
        assert s.execute({"duration_s": 0.6}, observe=False)["status"] == "ok"
        path = s.save_episode(tmp_path / "valid")
    assert replay_episode_headless(path)["max_qpos_diff"] < 1e-9


def test_unpaused_to_paused_replay(tmp_path):
    with session(paused=False) as s:
        s.execute({"gaze": {"yaw_deg": 20}}, observe=False)
        s._call(lambda: [s._idle() for _ in range(10)])
        s.set_paused(True)
        s.execute({"duration_s": 0.6}, observe=False)
        path = s.save_episode(tmp_path / "mixed")
        idle_ticks = s.idle_ticks
    result = replay_episode_headless(path)
    assert result["idle_ticks"] == idle_ticks >= 10
    assert result["max_qpos_diff"] < 1e-9


def _reference_commands(scene):
    """Seed-zero open-loop palm paths in each successive observation frame."""
    if scene == "g1p_close_floor_pick":
        crouch = {"pelvis": 0.58, "lean": 25, "pitch": 30}
        return [
            {"gaze": {"pitch_deg": 30}, "duration_s": 1.5},
            _motion(1.6, right=[[0.32, -0.29, 0.61], [0.34, -0.16, 0.4]], **crouch),
            _motion(0.4, right=[0.34, -0.16, 0.4], closed=True, **crouch),
            _motion(1.5, right=[0.41, -0.25, 1.0], closed=True, pelvis=0.76),
            _motion(1.0, right=[0.45, 0.2, 0.99], closed=True),
            _motion(0.6, right=[0.45, 0.13, 1.1], wait=1.5),
        ]
    if scene == "g1p_lateral_desk_can":
        return [
            {"gaze": {"yaw_deg": -65}, "duration_s": 1.5},
            _motion(1.6, step=-0.49, wait=0.3),
            *_pick(0.35, -0.31, 0.76),
            _motion(0.7, right=[0.35, -0.27, 0.985], closed=True),
            _motion(2.5, step=0.78),
            _motion(0.8, right=[0.49, 0.02, 0.96], closed=True),
            _motion(0.55, right=[0.45, -0.06, 1.06], wait=1.5),
        ]
    assert scene == "g1p_bimanual_carry_find"
    # Brace under the lid, then step diagonally back to clear the bin legs.
    diagonal = _crate(0.43, 0.14, 0.18, 2.0, step=0.55, frame="pelvis")
    diagonal["base_move"]["target_xy"][0] = -0.17
    return [
        {"gaze": {"yaw_deg": 80}, "duration_s": 1.5},
        _crate(0.36, 0.31, 0.78, 1.0),
        _crate(0.43, 0.14, 0.77, 0.7),
        _crate(0.43, 0.14, 0.95, 0.55),
        diagonal,
        _crate(0.43, 0.14, 0.18, 2.0, step=0.68, frame="pelvis"),
        _crate(0.43, 0.35, 0.94, 0.6, wait=1.0),
    ]


@pytest.mark.parametrize("scene", ["g1p_close_floor_pick", "g1p_lateral_desk_can", "g1p_bimanual_carry_find"])
def test_scene_real_physics_reference_rollout(scene):
    with session(scene=scene, seed=0) as s:
        assert s.world.scene.no_weld(s.model)
        for i, command in enumerate(_reference_commands(scene)):
            receipt = s.execute(command, source="agent", observe=i == 0)
            assert receipt["status"] == "ok", (i, receipt)
        result = s.finish()
        verifier = result["verifier"]
        assert not result["fell"] and verifier["passed"], verifier
        assert verifier["had_robot_contact"] and verifier["unassisted"] and verifier["settled"]
        if scene == "g1p_bimanual_carry_find":
            assert verifier["had_bimanual_lift"]
        else:
            assert verifier["had_hand_lift"]
        if scene == "g1p_lateral_desk_can":
            # Identical resting state without a preceding lift must fail.
            final_only = s.world.scene.verify(s.model, s.data, s.history[-26:])
            assert final_only["resting"] and final_only["settled"] and not final_only["passed"]


@pytest.mark.parametrize(
    "private",
    [
        "cam_pos_w",
        "cam_rot_w",
        "qpos",
        "qvel",
        "item_xy",
        "pos_W",
        "target_pose_W",
        "arbitrary_w",
        "object_poses",
        "ground_truth",
        "look_at_object",
        "unknown_extension",
    ],
)
def test_broker_and_audit_reject_nested_private_fields(tmp_path, private):
    leak = {private: [1, 2, 3]}

    class Contaminated:
        def observe(self):
            return {
                "observation_id": "start",
                "camera": {"width": 480, **leak},
                "hands": {"left": {"palm_pos_O": [0, leak, 1]}},
            }

        def execute(self, command, observation_id):
            return {
                "status": "ok",
                "cmd_vs_measured": {"grip": {"left": "open", **leak}},
                "observation": {**self.observe(), "observation_id": "end"},
                "intermediate_observations": [
                    {"observation_id": "mid", "neck": {"cam_pose_O": {"forward": [1, 0, 0], **leak}}}
                ],
            }

    broker = RobotBroker(Contaminated(), tmp_path)
    obs = broker.handle_request("observe")
    assert obs["camera"] == {"width": 480} and "palm_pos_O" not in obs["hands"]["left"]
    receipt = broker.handle_request("execute", {"observation_id": "start", "command": {"duration_s": 1}})
    assert receipt["cmd_vs_measured"]["grip"] == {"left": "open"}
    assert receipt["intermediate_observations"][0]["neck"]["cam_pose_O"] == {"forward": [1, 0, 0]}
    assert private not in json.dumps([obs, receipt])
    log = tmp_path / "agent_turns.jsonl"
    assert private not in log.read_text()
    assert audit_turns_zero_leakage(log, tmp_path) == []
    turn = json.loads(log.read_text().splitlines()[-1])
    response = turn["response"]
    for nested in (
        response,
        response["cmd_vs_measured"]["grip"],
        response["observation"]["camera"],
        response["intermediate_observations"][0]["neck"]["cam_pose_O"],
    ):
        nested.update(leak)
        log.write_text(json.dumps(turn))
        assert audit_turns_zero_leakage(log, tmp_path)
        del nested[private]


def test_rejected_client_schema_typo_is_not_flagged_as_leak(tmp_path):
    base_turn = {
        "turn_index": 1,
        "timestamp_s": 1.0,
        "elapsed_ms": 1.2,
        "op": "execute",
        "calls_used": 1,
        "request": {
            "observation_id": "obs_000001",
            "command": {"duration_s": 0.5, "grip_at": "end"},
        },
        "response": {
            "status": "rejected",
            "reason": "INVALID_SCHEMA",
            "message": "Unknown command keys ['grip_at']",
            "details": {},
            "calls_remaining": 17,
        },
        "image_rel_path": None,
        "interface": "mcp",
        "tool_surface": "public_mcp",
        "perception_mode": "visual_only",
        "actor_type": "llm_mcp",
    }
    log = tmp_path / "agent_turns.jsonl"
    log.write_text(json.dumps(base_turn) + "\n")
    assert audit_turns_zero_leakage(log, tmp_path) == []

    # Every undeclared / private field from the strict audit matrix must still fail
    # even inside a broker-rejected INVALID_SCHEMA request (both top-level and nested).
    for private in (
        "cam_pos_w",
        "cam_rot_w",
        "qpos",
        "qvel",
        "item_xy",
        "pos_W",
        "target_pose_W",
        "arbitrary_w",
        "object_poses",
        "ground_truth",
        "look_at_object",
        "unknown_extension",
        "debug_state",
        "object_name",
    ):
        for bad_req in (
            {"observation_id": "obs_000001", "command": {"duration_s": 0.5, private: [1, 2, 3]}},
            {"observation_id": "obs_000001", private: "secret", "command": {"duration_s": 0.5}},
        ):
            bad = {**base_turn, "request": bad_req}
            log.write_text(json.dumps(bad) + "\n")
            assert audit_turns_zero_leakage(log, tmp_path), f"failed to reject {private}"

    # Misplaced public leaf key carrying a nested container must still fail the audit.
    nested_container = {
        **base_turn,
        "request": {"observation_id": "obs_000001", "command": {"duration_s": 0.5, "grip_at": {"nested": 1}}},
    }
    log.write_text(json.dumps(nested_container) + "\n")
    assert audit_turns_zero_leakage(log, tmp_path)

    # Undeclared response keys on a rejected turn must still fail the audit.
    bad_resp = {**base_turn, "response": {**base_turn["response"], "debug_state": 1}}
    log.write_text(json.dumps(bad_resp) + "\n")
    assert audit_turns_zero_leakage(log, tmp_path)
