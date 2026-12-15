"""Adversarial verifier negative checks on isolated data copies (never stepped live)."""

from __future__ import annotations

from copy import copy


def evaluate_negative_cases(session, cases: dict[str, bool]) -> dict:
    """Challenge a genuine end state without altering live simulation physics."""
    model, data, history = session.model, session.data, session.history
    scene = session.world.scene

    def check(name: str, rows=history, state=data) -> None:
        cases[name] = bool(scene.verify(model, state, rows)["passed"])

    check("insufficient_settle", history[-25:])
    if history:
        check("prior_fall", [dict(history[0], fell=True), *history[1:]])
        check("missing_tick", [*history[:-2], history[-1]])
    if scene.scene_id == "empty_sandbox":
        moving = copy(data)
        moving.qvel[0] = 0.5
        check("moving", state=moving)
    else:
        joint = {
            "desk_can_to_basket": "can_free",
            "kitchen_fridge_door": "fridge_hinge",
        }.get(scene.scene_id)
        if joint is None:
            joint = scene.item + "_free"
        held = copy(data)
        held.joint(joint).qfrc_applied[0] = 1.0
        check("externally_held", state=held)
        moving = copy(data)
        moving.joint(joint).qvel[-1] = 1.0
        check("moving", state=moving)
        if joint.endswith("_free"):
            # Keep the exact same contacts and pose, but remove reaction support forces.
            unloaded = copy(data)
            unloaded.efc_force[:] = 0
            check("unsupported", state=unloaded)
        if history and scene.scene_id != "desk_can_to_basket":
            key = "fixture_forced" if joint == "fridge_hinge" else "forced"
            check("assisted_earlier", [dict(history[0], **{key: True}), *history[1:]])
        if scene.scene_id == "factory_bimanual_box":
            check("one_hand_only", [dict(r, left_contact=False) for r in history])
            check(
                "single_tick_pedestal_bimanual",
                [
                    dict(
                        r,
                        left_contact=(idx == 0),
                        right_contact=(idx == 0),
                        airborne=False,
                        lifted_by_hand=False,
                    )
                    for idx, r in enumerate(history)
                ],
            )
            lifted_bi = [
                idx
                for idx, r in enumerate(history)
                if r.get("left_contact") and r.get("right_contact") and r.get("airborne")
            ]
            first_bi = lifted_bi[0] if lifted_bi else 0
            check(
                "single_tick_airborne_bimanual",
                [
                    dict(
                        r,
                        left_contact=(idx == first_bi),
                        right_contact=bool(r.get("right_contact") or idx == first_bi),
                        airborne=bool(r.get("airborne") or idx == first_bi),
                    )
                    for idx, r in enumerate(history)
                ],
            )
            sparse_bi = set(lifted_bi[::2][:5]) if len(lifted_bi) >= 9 else {0, 2, 4, 6, 8}
            check(
                "nonconsecutive_bimanual",
                [
                    dict(
                        r,
                        left_contact=(idx in sparse_bi),
                        right_contact=bool(r.get("right_contact") or idx in sparse_bi),
                        airborne=bool(r.get("airborne") or idx in sparse_bi),
                    )
                    for idx, r in enumerate(history)
                ],
            )
            check(
                "bimanual_without_lift",
                [dict(r, airborne=False, lifted_by_hand=False) for r in history],
            )
        elif scene.scene_id not in ("desk_can_to_basket", "kitchen_fridge_door"):
            check(
                "no_pickup",
                [dict(r, robot_contact=False, hand_contact=False, lifted_by_hand=False) for r in history],
            )
            check(
                "incidental_body_contact_only",
                [
                    dict(
                        r,
                        robot_contact=True,
                        hand_contact=False,
                        left_contact=False,
                        right_contact=False,
                        airborne=False,
                        lifted_by_hand=False,
                    )
                    for r in history
                ],
            )
            check(
                "shoved_without_lift",
                [dict(r, hand_contact=True, airborne=False, lifted_by_hand=False) for r in history],
            )
            lifted_idx = [idx for idx, r in enumerate(history) if r.get("lifted_by_hand")]
            n_isolated = 10 if scene.scene_id == "retail_shelf_carry_place" else 5
            sparse_lift = (
                set(lifted_idx[::2][:n_isolated])
                if len(lifted_idx) >= 2 * n_isolated - 1
                else {2 * k for k in range(n_isolated)}
            )
            check(
                "interrupted_hand_lift",
                [
                    dict(
                        r,
                        hand_contact=(idx in sparse_lift),
                        airborne=bool(r.get("airborne") or idx in sparse_lift),
                        lifted_by_hand=(idx in sparse_lift),
                    )
                    for idx, r in enumerate(history)
                ],
            )
            if scene.scene_id == "retail_shelf_carry_place":
                fixed_xy = history[0].get("item_xy", [0.0, 0.0]) if history else [0.0, 0.0]
                check(
                    "thrown_no_carry",
                    [dict(r, item_xy=fixed_xy) for r in history],
                )
                # Keep short contiguous pickup + recontact bursts with unheld transport between them.
                head_end = lifted_idx[:10] if len(lifted_idx) >= 30 else list(range(10))
                tail_end = lifted_idx[-10:] if len(lifted_idx) >= 30 else list(range(max(12, len(history) - 36), max(22, len(history) - 26)))
                split_keep = set(head_end) | set(tail_end)
                check(
                    "separated_recontact_transport",
                    [
                        dict(
                            r,
                            hand_contact=(idx in split_keep),
                            lifted_by_hand=(idx in split_keep),
                        )
                        for idx, r in enumerate(history)
                    ],
                )
        if any("fixture_contact" in r for r in history):
            check("no_fixture_contact", [dict(r, fixture_contact=False) for r in history])

    false_positives = sum(cases.values())
    return {
        "cases": cases,
        "false_positives": false_positives,
        "fpr": false_positives / len(cases),
        "passed": false_positives == 0,
    }
