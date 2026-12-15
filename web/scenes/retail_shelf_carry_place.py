import mujoco as mj
import numpy as np

from .home_floor_crouch_pick import (
    BLUE,
    STEEL,
    PlacementScene,
    box,
    contiguous_runs,
    scene_inertias,
    table,
)


class RetailShelfCarryPlace(PlacementScene):
    scene_id = "retail_shelf_carry_place"
    display_name = "Stock the pantry rack"
    role = "dev"
    default_prompt = (
        "Pick up the red can from the start table, carry it to the pantry rack, "
        "and place it stably on the upper shelf."
    )
    item = "can"
    destination = "upper_shelf"

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        x, y = 0.345 * h, -0.127 * h
        table(mspec, "start", x + 0.08, y, 0.54 * h, 0.19 * h, 0.18 * h)
        can = mspec.worldbody.add_body(name="can", pos=[x, y, 0.54 * h + 0.061])
        can.add_freejoint(name="can_free")
        can.add_geom(
            name="can_geom",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.032, 0.06, 0],
            rgba=[0.94, 0.06, 0.03, 1],
            mass=0.18,
            condim=4,
            friction=[1.0, 0.005, 0.0001],
        )
        rack = mspec.worldbody.add_body(name="rack", pos=[x, y + 1.42, 0])
        for z, name in [(0.31 * h, "lower_shelf"), (0.63 * h, "upper_shelf")]:
            box(rack, name, [0, 0, z - 0.018], [0.19 * h, 0.32 * h, 0.018], BLUE)
        for i, (a, b) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
            box(
                rack, f"post_{i}", [a * 0.17 * h, b * 0.30 * h, 0.315 * h], [0.018, 0.018, 0.315 * h], STEEL
            )
        scene_inertias(mspec, can)

    def sample(self, model, data):
        state = super().sample(model, data)
        distance = np.linalg.norm(data.body("can").xpos[:2] - data.body("start").xpos[:2])
        state["transport_m"] = float(distance)
        state["resting"] &= bool(distance > 1.0)
        return state

    def evidence(self, history):
        runs = contiguous_runs(history, lambda r: bool(r.get("lifted_by_hand")))
        max_lift_ticks = max((len(run) for run in runs), default=0)
        max_carry_span_m = 0.0
        for run in runs:
            if len(run) >= 10:
                pts = np.array([r["item_xy"] for r in run], dtype=float)
                span = float(np.linalg.norm(pts[-1] - pts[0]))
                max_carry_span_m = max(max_carry_span_m, span)
        return {
            "had_robot_contact": max_lift_ticks >= 10,
            "had_hand_lift": max_lift_ticks >= 10,
            "carried_while_lifted": max_carry_span_m >= 0.50,
        }
