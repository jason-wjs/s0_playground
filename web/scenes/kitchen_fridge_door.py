import mujoco as mj
import numpy as np

from .base import BaseScene
from .home_floor_crouch_pick import STEEL, box, fixture_state, scene_inertias


class KitchenFridgeDoor(BaseScene):
    scene_id = "kitchen_fridge_door"
    display_name = "Open the refrigerator"
    role = "dev"
    default_prompt = (
        "Approach the refrigerator, pull its door open past 40 degrees, "
        "then release the handle and leave the door resting open."
    )

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        cabinet = mspec.worldbody.add_body(name="fridge", pos=[0.43 * h, 0.08 * h, 0])
        box(cabinet, "fridge_case", [0.26 * h, 0, 0.56 * h], [0.22 * h, 0.25 * h, 0.56 * h], STEEL)
        door = cabinet.add_body(name="door", pos=[0, -0.25 * h, 0])
        door.add_joint(
            name="fridge_hinge",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            range=[0, 1.45],
            limited=True,
            damping=1.0,
            frictionloss=0.18,
        )
        box(
            door,
            "fridge_panel",
            [0, 0.25 * h, 0.565 * h],
            [0.019, 0.25 * h, 0.55 * h],
            [0.80, 0.86, 0.90, 1],
            mass=7.0,
        )
        brass = [0.85, 0.49, 0.08, 1]
        for i, z in enumerate((0.55, 0.83)):
            box(
                door,
                f"handle_mount_{i}",
                [-0.06 * h, 0.435 * h, z * h],
                [0.05 * h, 0.011, 0.011],
                brass,
                mass=0.07,
            )
        box(
            door,
            "fridge_handle",
            [-0.11 * h, 0.435 * h, 0.69 * h],
            [0.013, 0.013, 0.15 * h],
            brass,
            mass=0.23,
        )
        scene_inertias(mspec, door)

    def reset_state(self, model, data, seed, robot_spec):
        hinge = data.joint("fridge_hinge")
        hinge.qpos[:] = np.random.default_rng(seed).uniform(0, 0.015)
        hinge.qvel[:] = 0

    def sample(self, model, data):
        state = fixture_state(model, data, "door", "fridge_hinge", lambda q: q >= 0.70)
        return {**super().sample(model, data), **state, "resting": state["fixture_done"]}

    def verify(self, model, data, history):
        state = self.sample(model, data)
        settled = self.settled(data, history, "resting")
        touched = any(row.get("fixture_contact") for row in history)
        unassisted = not any(row.get("fixture_forced") for row in history)
        passed = state["resting"] and touched and settled and unassisted and self.no_weld(model)
        return {
            **state,
            "unassisted": unassisted,
            "had_robot_contact": touched,
            "settled": settled,
            "passed": bool(passed),
        }
