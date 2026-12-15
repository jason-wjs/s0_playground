import mujoco
import numpy as np

from .base import BaseScene


class DeskCanToBasket(BaseScene):
    scene_id = "desk_can_to_basket"
    display_name = "Can into basket"
    role = "dev"
    default_prompt = "Pick up the red can and leave it resting inside the blue basket on the desk."

    def build_spec(self, mspec, seed, robot_spec):
        h = 0.54 * robot_spec.morphology.height_m
        x = 0.34 * robot_spec.morphology.height_m
        desk = mspec.worldbody.add_body(name="desk", pos=[x + 0.16, 0, h])

        def box(body, name, center, size, color):
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=size, rgba=color)

        box(desk, "desk_top", [0, 0, -0.022], [0.32, 0.48, 0.022], [0.72, 0.52, 0.32, 1])
        for i, (dx, dy) in enumerate([(a, b) for a in (-0.27, 0.27) for b in (-0.43, 0.43)]):
            box(desk, f"leg_{i}", [dx, dy, -h / 2], [0.021, 0.021, h / 2], [0.25, 0.2, 0.16, 1])
        basket = mspec.worldbody.add_body(name="basket", pos=[x + 0.06, 0.16, h])
        blue = [0.12, 0.48, 0.78, 1]
        box(basket, "basket_base", [0, 0, 0.006], [0.128, 0.128, 0.006], blue)
        for sign in (-1, 1):
            box(basket, f"wall_x{sign}", [0.124 * sign, 0, 0.057], [0.004, 0.128, 0.045], blue)
            box(basket, f"wall_y{sign}", [0, 0.124 * sign, 0.057], [0.12, 0.004, 0.045], blue)
        can = mspec.worldbody.add_body(
            name="can",
            pos=[x, -0.14, h + 0.061],
            mass=0.18,
            inertia=[0.000262, 0.000262, 0.000092],
            ipos=[0, 0, 0],
            explicitinertial=True,
        )
        can.add_freejoint(name="can_free")
        can.add_geom(
            name="can_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.032, 0.06, 0],
            mass=0.18,
            rgba=[0.9, 0.04, 0.03, 1],
            friction=[0.8, 0.005, 0.0001],
        )

    def reset_state(self, model, data, seed, robot_spec):
        rng = np.random.default_rng(seed)
        joint = data.joint("can_free")
        start = model.joint("can_free").qposadr[0]
        joint.qpos[:] = model.qpos0[start : start + 7]
        joint.qpos[:2] += rng.uniform([-0.04, -0.06], [0.04, 0.06])
        joint.qvel[:] = 0

    def sample(self, model, data):
        can = data.body("can")
        offset = can.xpos - data.body("basket").xpos
        # Horizontal extent of a cylinder projected onto each world axis.
        axis = can.xmat.reshape(3, 3)[:, 2]
        extent = 0.06 * abs(axis) + 0.032 * np.sqrt(np.maximum(0, 1 - axis**2))
        inside = np.all(abs(offset[:2]) + extent[:2] <= 0.121) and abs(offset[2] - extent[2] - 0.012) < 0.004
        vel = data.joint("can_free").qvel
        still = np.linalg.norm(vel[:3]) < 0.025 and np.linalg.norm(vel[3:]) < 0.25
        gid = model.geom("can_geom").id
        support = {model.geom("basket_base").id, model.geom("desk_top").id}
        basket = model.body("basket").id
        held = bool(np.any(data.xfrc_applied[can.id]) or np.any(data.joint("can_free").qfrc_applied))
        load = 0.0
        for i, contact in enumerate(data.contact):
            if gid not in contact.geom or contact.efc_address < 0:
                continue
            other = contact.geom2 if contact.geom1 == gid else contact.geom1
            if other in support:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                load += force[0] * contact.frame[2] * (1 if contact.geom2 == gid else -1)
            elif model.geom_bodyid[other] != basket:
                held = True
        supported = load >= 0.8 * model.body_mass[can.id] * abs(model.opt.gravity[2]) > 0
        return {
            **super().sample(model, data),
            "inside": bool(inside),
            "supported": bool(supported),
            "held": held,
            "still": bool(still),
            "resting": bool(inside and supported and still and not held),
        }

    def verify(self, model, data, history):
        state = self.sample(model, data)
        settled = self.settled(data, history, "resting")
        passed = (
            state["resting"]
            and settled
            and self.no_weld(model)
            and model.joint("can_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
        )
        return {**state, "settled": settled, "passed": bool(passed)}
