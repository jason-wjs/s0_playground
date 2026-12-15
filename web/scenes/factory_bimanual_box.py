from .home_floor_crouch_pick import (
    BLUE,
    STEEL,
    WOOD,
    PlacementScene,
    box,
    contiguous_runs,
    scene_inertias,
    table,
)


class FactoryBimanualBox(PlacementScene):
    scene_id = "factory_bimanual_box"
    display_name = "Bimanual crate transfer"
    role = "heldout"
    default_prompt = (
        "Use both hands to lift the cardboard crate from the start pedestal "
        "and place it steadily on the target pallet."
    )
    item = "crate"
    destination = "pallet_top"

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        x = 0.33 * h
        table(mspec, "pedestal", x, 0, 0.51 * h, 0.14 * h, 0.14 * h, STEEL)
        table(mspec, "pallet", x, 1.0, 0.46 * h, 0.20 * h, 0.26 * h, BLUE)
        crate = mspec.worldbody.add_body(name="crate", pos=[x, 0, 0.51 * h + 0.09])
        crate.add_freejoint(name="crate_free")
        box(crate, "crate_geom", [0, 0, 0], [0.10, 0.13, 0.089], WOOD, mass=1.2)
        box(crate, "crate_lid", [0, 0, 0.10], [0.11, 0.16, 0.011], [0.95, 0.70, 0.36, 1], mass=0.1)
        scene_inertias(mspec, crate)

    def evidence(self, history):
        runs = contiguous_runs(
            history,
            lambda r: bool(r.get("left_contact") and r.get("right_contact") and r.get("airborne")),
        )
        max_bimanual_ticks = max((len(run) for run in runs), default=0)
        return {
            "had_robot_contact": max_bimanual_ticks >= 5,
            "had_bimanual_lift": max_bimanual_ticks >= 5,
        }
