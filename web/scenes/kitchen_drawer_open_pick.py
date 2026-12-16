import mujoco as mj

from .home_floor_crouch_pick import (
    STEEL,
    WOOD,
    PlacementScene,
    box,
    fixture_state,
    scene_inertias,
)


class KitchenDrawerOpenPick(PlacementScene):
    scene_id = "kitchen_drawer_open_pick"
    display_name = "Drawer apple to counter"
    role = "dev"
    default_prompt = "Pull open the kitchen drawer and lift out the apple onto the counter."
    item = "apple"
    destination = "counter"

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        cabinet = mspec.worldbody.add_body(name="cabinet", pos=[0.405 * h, 0, 0])
        box(cabinet, "cabinet_base", [0.16 * h, 0, 0.24 * h], [0.16 * h, 0.34 * h, 0.24 * h], WOOD)
        box(
            cabinet,
            "counter",
            [0.16 * h, 0, 0.63 * h],
            [0.16 * h, 0.35 * h, 0.015 * h],
            [0.69, 0.77, 0.8, 1],
            condim=6,
        ).friction = [0.9, 0.005, 0.001]
        for sign in (-1, 1):
            box(
                cabinet,
                f"cabinet_side_{sign}",
                [0.16 * h, sign * 0.33 * h, 0.55 * h],
                [0.16 * h, 0.01 * h, 0.07 * h],
                STEEL,
            )
        drawer = cabinet.add_body(name="drawer", pos=[0, 0, 0.51 * h])
        drawer.add_joint(
            name="drawer_slide",
            type=mj.mjtJoint.mjJNT_SLIDE,
            axis=[-1, 0, 0],
            range=[0, 0.205 * h],
            limited=True,
            damping=6.0,
            frictionloss=1.5,
        )
        box(drawer, "tray", [0.14 * h, 0, 0.032], [0.14 * h, 0.30 * h, 0.008], WOOD, mass=1.0)
        for i, x in enumerate((0, 0.28)):
            box(drawer, f"drawer_end_{i}", [x * h, 0, 0.047], [0.009, 0.30 * h, 0.019], WOOD, mass=0.34)
        for sign in (-1, 1):
            box(
                drawer,
                f"drawer_side_{sign}",
                [0.14 * h, sign * 0.30 * h, 0.033],
                [0.14 * h, 0.009, 0.05],
                WOOD,
                mass=0.22,
            )
        for i, y in enumerate((0.035, 0.245)):
            box(
                drawer,
                f"pull_mount_{i}",
                [-0.055 * h, y * h, 0.04],
                [0.055 * h, 0.01, 0.01],
                STEEL,
                mass=0.07,
            )
        box(
            drawer,
            "drawer_handle",
            [-0.11 * h, 0.14 * h, 0.04],
            [0.012, 0.115 * h, 0.012],
            STEEL,
            mass=0.15,
        )
        apple = mspec.worldbody.add_body(name="apple", pos=[0.49 * h, -0.13 * h, 0.51 * h + 0.081])
        apple.add_freejoint(name="apple_free")
        red = [0.91, 0.04, 0.025, 1]
        apple.add_geom(
            name="apple_geom",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.033, 0.029, 0],
            rgba=red,
            mass=0.11,
            condim=4,
            friction=[1, 0.005, 0.0001],
        )
        for sign in (-1, 1):
            apple.add_geom(
                name=f"apple_end_{sign}",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                pos=[0, 0, sign * 0.01],
                size=[0.029, 0, 0],
                rgba=red,
                mass=0.02,
                condim=6,
                friction=[1, 0.005, 0.002],
            )
        apple.add_geom(
            name="apple_base",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, -0.035],
            size=[0.019, 0.004, 0],
            rgba=red,
            mass=0.01,
        )
        apple.add_geom(
            name="stem",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, 0.044],
            size=[0.003, 0.009, 0],
            rgba=[0.24, 0.14, 0.06, 1],
            mass=0.001,
        )
        scene_inertias(mspec, drawer, apple)

    def reset_state(self, model, data, seed, robot_spec):
        super().reset_state(model, data, seed, robot_spec)
        data.joint("drawer_slide").qpos[:] = 0
        data.joint("drawer_slide").qvel[:] = 0

    def sample(self, model, data):
        state = super().sample(model, data)
        state.update(fixture_state(model, data, "drawer", "drawer_slide", lambda q: q >= 0.16))
        state["resting"] &= state["fixture_done"]
        return state

    def evidence(self, history):
        return {
            **super().evidence(history),
            "had_drawer_contact": any(r.get("fixture_contact") for r in history),
        }
