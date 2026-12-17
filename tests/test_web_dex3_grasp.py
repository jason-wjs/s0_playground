"""Web Dex3 control, contact and replay contracts."""

import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
import pytest

from harness.broker import build_codex_system_prompt
from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST
from web.composer import compose_world
from web.recording import replay_episode_headless
from web.session import WebSimSession


def test_dex3_ramp_clock_reversal_and_release():
    world = compose_world(hand_id="dex3_1")
    controller = world.hand_controller
    data = mj.MjData(world.model)
    left, right = controller._slices.values()
    ctrl = controller._target
    controller.apply(data, {"left": "closed", "right": "power"})
    assert ctrl[right][-1] == pytest.approx(1.5 / 150)
    assert ctrl[left][-1] == pytest.approx(-1.15 / 150)
    # Duplicate calls at the same simulation time must not advance a ramp.
    controller.apply(data, {"left": "hold", "right": "power"})
    assert ctrl[right][-1] == pytest.approx(1.5 / 150)
    data.time = 0.148
    controller.apply(data, {"right": "power"})
    assert ctrl[left][-1] == pytest.approx(-1.15 / 2)
    assert ctrl[right][-1] == pytest.approx(0.75)
    data.time = 0.15
    controller.apply(data, {"left": "pinch"})
    assert abs(ctrl[left][-1] + 1.15 / 2) < 0.01
    data.time = 0.298
    controller.apply(data, {})
    assert ctrl[right][-1] == 1.5
    # A blocked right finger is at 0.6 rad when the grip is released.
    data.qpos[controller._q[right][-1]] = 0.6
    for t, expected in [(0.30, 1.47), (0.358, 0.6), (0.478, 0.30), (0.598, 0.0)]:
        data.time = t
        controller.apply(data, {"right": "open"})
        assert ctrl[right][-1] == pytest.approx(expected)
        assert np.max(np.abs(data.ctrl)) <= 1.4
    assert ctrl[left][-1] == pytest.approx(-1.1)
    controller.apply(data, {"right": "closed"})
    controller.reset()
    controller.apply(data, {})
    np.testing.assert_array_equal(ctrl, 0)


def test_dex3_hardware_and_observation_frames():
    with WebSimSession(hand_id="dex3_1") as s:
        m, d = s.model, s.data
        assert m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
        assert m.opt.impratio == 10
        obs = s.observe()
        start = s._start()
        for side in ("left", "right"):
            sign = 1 if side == "right" else -1
            hand = obs["hands"][side]
            offset, _ = start.palm_offset_for_side(side)
            np.testing.assert_allclose(offset, DEX3_GRASP_POCKET_IN_WRIST[side]["pos"])
            np.testing.assert_allclose(hand["palm_pos_O"], start.palm_pose_O(side)[0])
            np.testing.assert_allclose(
                hand["thumb_dir_O"], hand["palm_normal_O"], atol=0.03
            )
            thumb = m.body(f"{side}_hand_thumb_1_link").id
            (gid,) = np.flatnonzero((m.geom_bodyid == thumb) & (m.geom_contype != 0))
            assert m.geom_type[gid] == mj.mjtGeom.mjGEOM_CAPSULE
            assert m.geom_condim[gid] == 4
            assert m.geom_pos[gid, 1] == pytest.approx(sign * 0.030)
            assert not any(gid in c.geom for c in d.contact)
        prompt = build_codex_system_prompt("Reach.", 10, **s.agent_prompt_options)
        assert "grasp pocket" in prompt and "0.30 s" in prompt
        assert (
            s.execute(
                {
                    "hands": {"right": {"grip": "power", "grip_at": "start"}},
                    "duration_s": 0.5,
                },
                observe=False,
            )["status"]
            == "ok"
        )
        hand = s.observe()["hands"]["right"]
        assert np.dot(hand["thumb_dir_O"], hand["palm_normal_O"]) < 0.5
        s.reset()
        np.testing.assert_array_equal(s.world.hand_controller._target, 0)


@pytest.mark.parametrize("legacy", [True, False])
def test_dex3_recording_preserves_physics(tmp_path, legacy):
    with WebSimSession(hand_id="dex3_1", legacy_dex3=legacy) as s:
        for mode in ("closed", "open"):
            result = s.execute(
                {
                    "hands": {"right": {"grip": mode, "grip_at": "end"}},
                    "duration_s": 0.4,
                    "wait_s": 0.15,
                },
                observe=False,
            )
            assert result["status"] == "ok"
        folder = s.save_episode(tmp_path / "recording")
    manifest = folder / "manifest.json"
    values = json.loads(manifest.read_text())
    assert values["legacy_dex3"] == legacy
    if legacy:
        del values["legacy_dex3"]  # Existing v1 recordings predate the profile field.
        manifest.write_text(json.dumps(values))
    assert replay_episode_headless(folder)["max_qpos_diff"] < 1e-8


def test_idle_touch_loss_requires_sustained_external_contact(monkeypatch):
    with WebSimSession(hand_id="dex3_1") as s:
        samples = iter([1.0] * 5 + [0.0] * 5)

        def pressure(data, side, exclude_body_ids):
            assert side == "right" and s.bids[0] in exclude_body_ids
            return next(samples)

        monkeypatch.setattr(
            s.world.hand_controller, "get_finger_contact_force", pressure
        )
        s.grip["right"] = "power"
        for _ in range(9):
            s._call(s._idle)
        np.testing.assert_array_equal(s.snapshot["idle_touch_loss_s"], [-1, -1])
        s._call(s._idle)
        assert s.snapshot["idle_touch_loss_s"] == pytest.approx(
            [-1, s.data.time - 0.08]
        )
        s.reset()
        np.testing.assert_array_equal(s.snapshot["idle_touch_loss_s"], [-1, -1])


def test_dex3_fixed_wrist_block_slip():
    """Free 220 g block under gravity for 5 s after closing and settling."""
    from s0_assets.registry import ASSETS_ROOT
    from web.hand_adapter import configure_dex3_contacts, load_hand_manifest

    hand = load_hand_manifest("dex3_1")
    spec = mj.MjSpec.from_file(
        str(ASSETS_ROOT / "hands" / hand.hand_id / hand.right_xml)
    )
    configure_dex3_contacts(spec)
    block = spec.worldbody.add_body(name="block", pos=[0.115, 0.050, 0])
    block.add_freejoint(name="block_free")
    block.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.027, 0.027, 0.145],
        mass=0.22,
        friction=[0.9, 0.005, 0.0001],
        condim=4,
    )
    model = spec.compile()
    data = mj.MjData(model)
    target = np.array(
        [hand.presets["power_grasp"]["right"][name] for name in hand.joints_right]
    )
    n = len(target)
    joint = data.joint("block_free")
    for k in range(3300):
        # A test fixture supports the block only for the first 0.5 s.
        joint.qfrc_applied[2] = 0.22 * 9.81 if k < 250 else 0
        error = target * min(1, (k + 1) / 150) - data.qpos[:n]
        tau = hand.pd_kp * error - hand.pd_kd * data.qvel[:n]
        data.qfrc_applied[:n] = np.clip(tau, -hand.torque_limit, hand.torque_limit)
        mj.mj_step(model, data)
        if k == 799:
            start_z = float(joint.qpos[2])
    assert abs(start_z) < 0.01
    assert abs(joint.qpos[2] - start_z) < 0.001
    assert not data.warning.number.any()
