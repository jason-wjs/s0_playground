import mujoco as mj

from .home_floor_crouch_pick import (
    GREEN,
    STEEL,
    PlacementScene,
    box,
    fixture_state,
    scene_inertias,
    table,
)


class OfficeTidyComposite(PlacementScene):
    scene_id = "office_tidy_composite"
    display_name = "Tidy the office desk"
    role = "heldout"
    default_prompt = "Close the open laptop lid and place the yellow mug stably onto the green coaster."
    item = "mug"
    destination = "coaster"

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        z = 0.54 * h
        desk = table(mspec, "desk", 0.46 * h, 0, z, 0.22 * h, 0.45 * h)
        box(desk, "coaster", [-0.09 * h, 0.04 * h, 0.003], [0.098, 0.098, 0.003], GREEN)
        box(desk, "keyboard", [-0.14 * h, 0.275 * h, 0.009], [0.11, 0.15, 0.009], STEEL)
        lid = desk.add_body(name="lid", pos=[-0.14 * h + 0.11, 0.275 * h, 0.025])
        lid.add_joint(
            name="laptop_hinge",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            range=[0, 1.6],
            limited=True,
            damping=0.12,
            frictionloss=0.15,
        )
        box(lid, "laptop_lid", [-0.11, 0, 0], [0.11, 0.15, 0.006], [0.35, 0.43, 0.53, 1], mass=0.39)
        box(lid, "screen", [-0.11, 0, -0.006], [0.10, 0.14, 0.001], [0.07, 0.14, 0.22, 1], mass=0.02)
        mug = mspec.worldbody.add_body(name="mug", pos=[0.345 * h, -0.127 * h, z + 0.061])
        mug.add_freejoint(name="mug_free")
        yellow = [0.99, 0.72, 0.04, 1]
        mug.add_geom(
            name="mug_geom",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.033, 0.06, 0],
            rgba=yellow,
            mass=0.18,
            friction=[0.9, 0.005, 0.0001],
        )
        for i, a in enumerate((-0.035, 0.035)):
            box(mug, f"ear_{i}", [0.05, 0, a], [0.02, 0.006, 0.006], yellow, mass=0.005)
        box(mug, "mug_handle", [0.069, 0, 0], [0.006, 0.006, 0.036], yellow, mass=0.01)
        scene_inertias(mspec, lid, mug)

    def reset_state(self, model, data, seed, robot_spec):
        super().reset_state(model, data, seed, robot_spec)
        data.joint("laptop_hinge").qpos[:] = 1.35
        data.joint("laptop_hinge").qvel[:] = 0

    def sample(self, model, data):
        state = super().sample(model, data)
        state.update(fixture_state(model, data, "lid", "laptop_hinge", lambda q: q <= 0.18))
        state["resting"] &= state["fixture_done"]
        return state

    def evidence(self, history):
        return {
            **super().evidence(history),
            "had_lid_contact": any(r.get("fixture_contact") for r in history),
        }
