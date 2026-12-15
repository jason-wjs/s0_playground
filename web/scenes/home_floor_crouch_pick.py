"""Low pickup and shared physics for the freestanding placement tasks."""

import mujoco as mj
import numpy as np

from .base import BaseScene

WOOD = [0.73, 0.50, 0.29, 1]
STEEL = [0.19, 0.26, 0.34, 1]
GREEN = [0.08, 0.67, 0.32, 1]
BLUE = [0.10, 0.42, 0.79, 1]


def box(body, name, pos, size, color, **kwargs):
    return body.add_geom(
        name=name,
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=color,
        friction=[0.9, 0.005, 0.0001],
        **kwargs,
    )


def table(spec, name, x, y, h, dx, dy, color=WOOD):
    body = spec.worldbody.add_body(name=name, pos=[x, y, h])
    box(body, name + "_top", [0, 0, -0.02], [dx, dy, 0.02], color)
    for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        box(
            body,
            f"{name}_leg_{i}",
            [a * (dx - 0.03), b * (dy - 0.03), -(h + 0.04) / 2],
            [0.021, 0.021, (h - 0.04) / 2],
            STEEL,
        )
    return body


def scene_inertias(mspec, *bodies):
    """Compute compound inertias locally when the robot forbids geom inference (A3).

    Changing that compiler flag globally would also give mass to robot shells.
    """
    if mspec.compiler.inertiafromgeom != mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE:
        return
    parts = mj.MjSpec()
    for body in bodies:
        part = parts.worldbody.add_body(name=body.name)
        part.add_freejoint()
        for geom in body.geoms:
            part.add_geom(type=geom.type, size=geom.size, pos=geom.pos, quat=geom.quat, mass=geom.mass)
    model = parts.compile()
    for body in bodies:
        part = model.body(body.name)
        body.mass = part.mass[0]
        body.ipos = part.ipos
        body.iquat = part.iquat
        body.inertia = part.inertia
        body.explicitinertial = True


def hand_side(model, body_id):
    """Finger names differ across dex3_1, omnihand_std and inspire_rh56."""
    for side in ("left", "right"):
        site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, side + "_virtual_palm")
        if site < 0:
            continue
        palm = model.site_bodyid[site]
        ancestor = body_id
        while ancestor:
            if ancestor == palm:
                return side
            ancestor = model.body_parentid[ancestor]
    return "other"


def robot_contacts(model, data, body_id):
    """Identify contacts by the robot's free root, excluding other scene bodies."""
    root = model.jnt_bodyid[0]
    sides = set()
    for contact in data.contact:
        a, b = model.geom_bodyid[contact.geom]
        if contact.efc_address < 0 or body_id not in (a, b):
            continue
        other = b if a == body_id else a
        if model.body_rootid[other] == root:
            sides.add(hand_side(model, other))
    return sides


def forced(data, body, joint):
    return bool(data.xfrc_applied[body].any() or data.joint(joint).qfrc_applied.any())


def fixture_state(model, data, name, joint, reached):
    body = model.body(name).id
    j = data.joint(joint)
    contact = bool(robot_contacts(model, data, body))
    still = abs(j.qvel[0]) < 0.025
    external = forced(data, body, joint)
    released = not contact and not external
    return {
        joint: float(j.qpos[0]),
        "fixture_contact": contact,
        "fixture_forced": external,
        "fixture_released": released,
        "fixture_still": bool(still),
        "fixture_done": bool(reached(j.qpos[0]) and still and released),
    }


def contiguous_runs(history, predicate):
    """Split history into maximal runs of consecutive 20 ms ticks satisfying predicate."""
    runs = []
    current = []
    for row in history:
        if predicate(row):
            if current and not np.isclose(
                float(row.get("time", 0.0)) - float(current[-1].get("time", 0.0)),
                0.02,
                atol=1e-4,
            ):
                runs.append(current)
                current = [row]
            else:
                current.append(row)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


class PlacementScene(BaseScene):
    item: str
    destination: str
    jitter = 0.01

    def reset_state(self, model, data, seed, robot_spec):
        name = self.item + "_free"
        start = model.joint(name).qposadr[0]
        joint = data.joint(name)
        joint.qpos[:] = model.qpos0[start : start + 7]
        joint.qpos[:2] += np.random.default_rng(seed).uniform(-self.jitter, self.jitter, 2)
        joint.qvel[:] = 0

    def sample(self, model, data):
        body = model.body(self.item).id
        joint = self.item + "_free"
        target = model.geom(self.destination).id
        root = model.jnt_bodyid[0]
        sides = robot_contacts(model, data, body)
        external = forced(data, body, joint)
        held = bool(sides) or external
        load = 0.0
        env_contact = False
        force = np.empty(6)
        for i, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            b1, b2 = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            if body not in (b1, b2):
                continue
            other_body = b2 if b1 == body else b1
            if model.body_rootid[other_body] != root:
                env_contact = True
            if target not in contact.geom:
                continue
            first = contact.geom1 == target
            if model.geom_bodyid[contact.geom2 if first else contact.geom1] != body:
                continue
            mj.mj_contactForce(model, data, i, force)
            load += force[0] * contact.frame[2] * (1 if first else -1)
        weight = model.body_mass[body] * abs(model.opt.gravity[2])
        supported = load >= 0.8 * weight > 0
        vel = data.joint(joint).qvel
        still = np.linalg.norm(vel[:3]) < 0.025 and np.linalg.norm(vel[3:]) < 0.25
        offset = data.xipos[body] - data.geom_xpos[target]
        on_target = np.all(abs(offset[:2]) <= model.geom_size[target, :2]) and offset[2] > 0
        hand_contact = "left" in sides or "right" in sides
        airborne = not env_contact
        return {
            **super().sample(model, data),
            "robot_contact": bool(sides),
            "hand_contact": bool(hand_contact),
            "left_contact": "left" in sides,
            "right_contact": "right" in sides,
            "airborne": bool(airborne),
            "lifted_by_hand": bool(hand_contact and airborne),
            "item_xy": data.xipos[body, :2].tolist(),
            "held": held,
            "forced": external,
            "still": bool(still),
            "supported": bool(supported),
            "on_target": bool(on_target),
            "load_n": float(load),
            "resting": bool(on_target and supported and still and not held),
        }

    def evidence(self, history):
        runs = contiguous_runs(history, lambda row: bool(row.get("lifted_by_hand")))
        max_lift_ticks = max((len(run) for run in runs), default=0)
        return {
            "had_robot_contact": any(row.get("hand_contact") for row in history),
            "had_hand_lift": max_lift_ticks >= 5,
        }

    def verify(self, model, data, history):
        state = self.sample(model, data)
        settled = self.settled(data, history, "resting")
        evidence = self.evidence(history)
        evidence["unassisted"] = not any(r.get("forced") or r.get("fixture_forced") for r in history)
        free = model.joint(self.item + "_free").type[0] == mj.mjtJoint.mjJNT_FREE
        passed = state["resting"] and settled and all(evidence.values()) and free and self.no_weld(model)
        return {**state, **evidence, "settled": settled, "passed": bool(passed)}


class HomeFloorCrouchPick(PlacementScene):
    scene_id = "home_floor_crouch_pick"
    display_name = "Floor mat to table"
    default_prompt = (
        "Crouch to pick up the green block from the low floor mat and place it stably on the table."
    )
    role = "dev"
    item = "item"
    destination = "table_top"

    def build_spec(self, mspec, seed, robot_spec):
        h = robot_spec.morphology.height_m
        height = 0.105 * h
        x, y = 0.248 * h, -0.16 * h
        box(mspec.worldbody, "mat", [x, y, height / 2], [0.085 * h, 0.10 * h, height / 2], BLUE)
        table(mspec, "table", 0.42 * h, 0.18 * h, 0.52 * h, 0.19 * h, 0.19 * h)
        item = mspec.worldbody.add_body(name=self.item, pos=[x, y, height + 0.146])
        item.add_freejoint(name="item_free")
        box(item, "item_geom", [0, 0, 0], [0.027, 0.027, 0.145], GREEN, mass=0.22, condim=4)
        scene_inertias(mspec, item)
