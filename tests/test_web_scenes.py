"""B-Web-2 robot compatibility, verifier specificity and physical solvability."""

import json

import mujoco as mj
import numpy as np
import pytest

from web.composer import BodyControl, compose_world
from web.registry import ROOT
from web.scenes.catalog import ALL_SCENES, SCENE_BY_ID, SCENE_SPLITS
from web.scenes.home_floor_crouch_pick import hand_side
from web.scenes.oracles import (
    DEFAULT_POLICY,
    run_b2_scene_solvability_benchmark,
    run_verifier_negative_suite,
)


def test_catalog():
    assert SCENE_SPLITS == {
        "debug": ("empty_sandbox",),
        "dev": (
            "desk_can_to_basket",
            "kitchen_drawer_open_pick",
            "kitchen_fridge_door",
            "retail_shelf_carry_place",
            "home_floor_crouch_pick",
        ),
        "heldout": ("factory_bimanual_box", "office_tidy_composite"),
    }
    assert tuple(SCENE_BY_ID.values()) == ALL_SCENES
    assert all(scene.default_prompt and scene.display_name for scene in ALL_SCENES)


@pytest.mark.parametrize(
    "robot,hand",
    [
        ("unitree_g1", "dex3_1"),
        ("agibot_a3", "omnihand_std"),
        ("unitree_h2", "inspire_rh56"),
    ],
)
@pytest.mark.parametrize("scene_id", SCENE_BY_ID)
def test_scene_composition(scene_id, robot, hand):
    world = compose_world(robot, hand, scene_id, seed=0)
    model, scene = world.model, world.scene
    assert scene.scene_id == scene_id
    assert scene.no_weld(model)
    assert np.all(model.geom_friction[:, 0] <= 1.2)
    if robot == "agibot_a3":
        assert world.closed_chain and model.neq >= 6
    if scene_id == "factory_bimanual_box":
        for side in ("left", "right"):
            palm = model.site(side + "_virtual_palm").bodyid[0]
            finger = np.flatnonzero(model.body_parentid == palm)[0]
            assert hand_side(model, finger) == side
        assert hand_side(model, model.body(world.robot_spec.sparse5_bodies[-1]).id) == "other"
    data = mj.MjData(model)
    control = BodyControl(world)
    control.reset(data, 0)
    initial = data.qpos.copy()
    assert np.isfinite(initial).all()
    assert not scene.verify(model, data, [])["passed"]
    for contact in data.contact:
        roots = model.body_rootid[model.geom_bodyid[contact.geom]]
        if any(root != control.root for root in roots):
            assert contact.dist >= -1e-6
    control.reset(data, 42)
    if scene_id != "empty_sandbox":
        assert not np.array_equal(data.qpos, initial)
    control.reset(data, 0)
    np.testing.assert_array_equal(data.qpos, initial)


@pytest.mark.parametrize("scene_id", SCENE_BY_ID)
def test_verifier_negatives(scene_id):
    result = run_verifier_negative_suite(scene_id)
    assert len(result["cases"]) >= 4
    assert all(passed is False for passed in result["cases"].values())
    assert result["passed"] and result["false_positives"] == result["fpr"] == 0


def test_b2_physical_solvability(tmp_path):
    # This 8/8 reference is calibrated to the PDCal policy and the original virtual palm.
    output = tmp_path / "b_web2_scenes.json"
    report = run_b2_scene_solvability_benchmark(DEFAULT_POLICY, output_json=output, legacy_dex3=True)
    assert report["legacy_dex3"]
    assert json.loads(output.read_text()) == report
    assert tuple(report["scenes"]) == tuple(SCENE_BY_ID)
    for scene_id, row in report["scenes"].items():
        assert row["passed"] and row["verifier"]["passed"] and not row["fell"], row
        assert row["commands_executed"] and row["tracker_sha256"]
        if scene_id != "empty_sandbox":
            assert row["verifier"]["had_robot_contact"]
        if scene_id == "factory_bimanual_box":
            assert row["verifier"]["had_bimanual_lift"]
            assert {
                "single_tick_pedestal_bimanual",
                "single_tick_airborne_bimanual",
                "nonconsecutive_bimanual",
                "bimanual_without_lift",
            } <= set(row["negative"]["cases"])
        elif scene_id in (
            "home_floor_crouch_pick",
            "retail_shelf_carry_place",
            "kitchen_drawer_open_pick",
            "office_tidy_composite",
        ):
            assert row["verifier"]["had_hand_lift"]
            assert {
                "incidental_body_contact_only",
                "shoved_without_lift",
                "interrupted_hand_lift",
            } <= set(row["negative"]["cases"])
        if scene_id == "retail_shelf_carry_place":
            assert row["verifier"]["carried_while_lifted"]
            assert {"thrown_no_carry", "separated_recontact_transport"} <= set(
                row["negative"]["cases"]
            )
        assert row["negative"]["fpr"] == 0
    assert report["all_passed"] and report["passed_count"] == 8
    assert report["falls"] == report["false_positives"] == 0


@pytest.mark.parametrize("idle_ticks", [0, 250])
def test_v5_grasp_and_transport(idle_ticks):
    policy = ROOT / "outputs/deploy/unitree_g1_s2_v5/policy_s2.yaml"
    if not policy.is_file():
        pytest.skip("Local G1 v5 deployment bundle unavailable")
    report = run_b2_scene_solvability_benchmark(
        policy, scenes=["home_floor_crouch_pick", "factory_bimanual_box"], unpaused_idle_ticks=idle_ticks
    )
    assert not report["legacy_dex3"]
    assert report["all_passed"], report
    assert report["falls"] == report["false_positives"] == 0
    assert report["scenes"]["home_floor_crouch_pick"]["verifier"]["had_hand_lift"]
    assert report["scenes"]["factory_bimanual_box"]["verifier"]["had_bimanual_lift"]
