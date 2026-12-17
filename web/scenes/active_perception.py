"""G1+ view-limited variants using the existing free-body placement verifiers."""

import numpy as np

from .desk_can_to_basket import DeskCanToBasket
from .factory_bimanual_box import FactoryBimanualBox
from .home_floor_crouch_pick import (
    BLUE,
    GREEN,
    HomeFloorCrouchPick,
    box,
    contiguous_runs,
    forced,
    robot_contacts,
    scene_inertias,
    table,
)


class LateralDeskCan(DeskCanToBasket):
    scene_id = "g1p_lateral_desk_can"
    display_name = "Lateral can search"
    item = "can"

    def build_spec(self, mspec, seed, robot_spec):
        super().build_spec(mspec, seed, robot_spec)
        mspec.geom("desk_top").size[1] = 0.78
        mspec.body("can").pos[:2] = [0.35, -0.68]
        mspec.body("basket").pos[1] = 0.35

    def reset_state(self, model, data, seed, robot_spec):
        joint = data.joint("can_free")
        joint.qpos[:2] = model.body("can").pos[:2] + np.random.default_rng(seed).uniform(-0.015, 0.015, 2)
        joint.qvel[:] = 0

    def sample(self, model, data):
        can = model.body(self.item).id
        contact = bool(robot_contacts(model, data, can) & {"left", "right"})
        # Clear even the basket rim, including when the can is tilted.
        lifted = data.xpos[can, 2] > data.body("desk").xpos[2] + 0.17
        return {
            **super().sample(model, data),
            "hand_contact": contact,
            "lifted_by_hand": bool(contact and lifted),
            "forced": forced(data, can, "can_free"),
        }

    def verify(self, model, data, history):
        result = super().verify(model, data, history)
        lifts = contiguous_runs(history, lambda row: row.get("hand_contact") and row.get("lifted_by_hand"))
        evidence = {
            "had_robot_contact": any(row.get("hand_contact") for row in history),
            "had_hand_lift": any(len(run) >= 5 for run in lifts),
            "unassisted": not any(row.get("forced") for row in history),
        }
        return {**result, **evidence, "passed": result["passed"] and all(evidence.values())}


class CloseFloorPick(HomeFloorCrouchPick):
    scene_id = "g1p_close_floor_pick"
    display_name = "Close low-step pickup"
    default_prompt = "Crouch to pick up the green block from the low blue step and place it on the table."

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        x, y = 0.34, -0.16
        box(mspec.worldbody, "step", [x, y, 0.16], [0.08, 0.10, 0.16], BLUE)
        table(mspec, "table", 0.42 * h, 0.22 * h, 0.52 * h, 0.19 * h, 0.19 * h)
        item = mspec.worldbody.add_body(name=self.item, pos=[x, y, 0.381])
        item.add_freejoint(name="item_free")
        box(item, "item_geom", [0, 0, 0], [0.027, 0.027, 0.06], GREEN, mass=0.12, condim=4)
        scene_inertias(mspec, item)


class BimanualCarryFind(FactoryBimanualBox):
    scene_id = "g1p_bimanual_carry_find"
    display_name = "Bimanual crate and bin search"
    default_prompt = "Use both hands to lift the cardboard crate and leave it resting in the blue bin."
    role = "dev"

    def build_spec(self, mspec, seed, robot_spec):
        super().build_spec(mspec, seed, robot_spec)
        bin_body = mspec.body("pallet")
        bin_body.pos[:2] = [0.16, 1.22]
        for sign in (-1, 1):
            box(bin_body, f"bin_x{sign}", [sign * 0.195, 0, 0.04], [0.005, 0.26, 0.04], BLUE)
            box(bin_body, f"bin_y{sign}", [0, sign * 0.255, 0.04], [0.19, 0.005, 0.04], BLUE)
