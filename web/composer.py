"""Build a single robot + scene model with the CPU Sim2Sim actuator contract."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco as mj
import numpy as np

from s0_assets.registry import S0RobotSpec
from s0_bridge.sim2sim.runner import (
    CONTROL_HZ,
    GROUND_FRICTION,
    PHYSICS_HZ,
    _closed_chain_serial_to_motor_torque,
    _detect_parallel_chains,
)

from .registry import SCENES, available_hands, robot_spec
from .scenes.base import BaseScene


HEAD_TILT_DEG = 35


class BareWrists:
    """Grip requests are recorded as intent only. There are no finger motors."""

    def apply(self, data, grip):
        pass


if TYPE_CHECKING:
    from .hand_adapter import HandController


def attach_real_hand(mspec, robot_spec, hand_id):
    """M2 owns placeholder replacement, meshes and motor installation."""
    if not available_hands(robot_spec.name).get(hand_id):
        raise ValueError(f"{hand_id} is unavailable for {robot_spec.name}")
    from .hand_adapter import attach_real_hand_to_spec

    return attach_real_hand_to_spec(mspec, robot_spec, hand_id)


def _physics(mspec, spec, closed):
    planes = [g for g in mspec.worldbody.geoms if g.type == mj.mjtGeom.mjGEOM_PLANE]
    if not planes:
        planes.append(
            mspec.worldbody.add_geom(
                name="s0_ground",
                type=mj.mjtGeom.mjGEOM_PLANE,
                size=[50, 50, 0.1],
                contype=1,
                conaffinity=1,
                rgba=[0.6, 0.64, 0.66, 1],
            )
        )
    for plane in planes:
        plane.friction = GROUND_FRICTION
    if closed:
        return
    for actuator in list(mspec.actuators):
        mspec.delete(actuator)
    for name in spec.joint_names:
        joint = mspec.joint(name)
        group = spec.actuator_for_joint(name)
        joint.armature = group.armature
        if group.frictionloss > 0:
            joint.frictionloss = group.frictionloss
        motor = mspec.add_actuator(
            name=f"motor_{name}",
            target=name,
            trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-group.effort_limit, group.effort_limit],
        )
        motor.gainprm[0] = 1


def _cameras(mspec, spec):
    # MuJoCo uses camera -Z forward. Aim down from torso +X.
    h = spec.morphology.height_m
    tilt = np.deg2rad(HEAD_TILT_DEG)
    if mspec.camera("web_head_cam") is None:
        mspec.body(spec.sparse5_bodies[1]).add_camera(
            name="web_head_cam",
            pos=[0.115 * h, 0, 0.31 * h],
            xyaxes=[0, -1, 0, np.sin(tilt), 0, np.cos(tilt)],
            fovy=76,
            resolution=[480, 360],
        )
    for name, pos in [("web_front", [1.8 * h, -h, 1.25 * h]), ("web_side", [0, -2 * h, h])]:
        mspec.worldbody.add_camera(
            name=name,
            pos=pos,
            mode=mj.mjtCamLight.mjCAMLIGHT_TARGETBODY,
            targetbody=spec.sparse5_bodies[0],
            fovy=48,
        )


@dataclass
class ComposedWorld:
    model: mj.MjModel
    robot_spec: S0RobotSpec
    hand_id: str
    closed_chain: bool
    scene: BaseScene
    head_cam_name: str
    body_joint_ids: np.ndarray
    hand_controller: "BareWrists | HandController"
    audit_info: dict
    seed: int
    legacy_dex3: bool = False


def compose_world(
    robot="unitree_g1", hand_id="none", scene="empty_sandbox", seed=0, closed_chain=None,
    *, legacy_dex3=False,
):
    spec = robot_spec(robot)
    if closed_chain is None:
        closed_chain = robot == "agibot_a3"
    xml = spec.eval_mjcf_path if closed_chain else spec.mjcf_path
    if xml is None:
        raise ValueError(f"No closed-chain MJCF for {robot}")
    mspec = mj.MjSpec.from_file(str(xml))
    _physics(mspec, spec, closed_chain)
    _cameras(mspec, spec)
    if hand_id != "none":
        meta = attach_real_hand(mspec, spec, hand_id)
    if hand_id == "dex3_1" and not legacy_dex3:
        from .hand_adapter import configure_dex3_contacts

        configure_dex3_contacts(mspec)
    scene = SCENES[scene] if isinstance(scene, str) else scene
    scene.build_spec(mspec, seed, spec)
    model = mspec.compile()
    model.opt.timestep = 1 / PHYSICS_HZ
    model.geom_friction[model.geom_type == mj.mjtGeom.mjGEOM_PLANE] = GROUND_FRICTION
    if not scene.no_weld(model):
        raise ValueError("Web scenes do not permit weld equalities")
    joints = np.array([model.joint(name).id for name in spec.joint_names])
    masses = {
        side: float(model.body_subtreemass[model.body(name).id])
        for side, name in zip(("left", "right"), spec.wrist_bodies, strict=True)
    }
    audit = {"neq": model.neq, "distal_mass_kg": masses, "has_weld_cheat": False}
    controller = BareWrists()
    if hand_id != "none":
        from .hand_adapter import HandController, verify_attached_hand_invariants

        audit.update(verify_attached_hand_invariants(model, spec, hand_id, meta))
        audit["distal_mass_kg"] = {side: row["mass_kg"] for side, row in audit["sides"].items()}
        controller = HandController(model, hand_id, meta, legacy_dex3=legacy_dex3)
    return ComposedWorld(
        model, spec, hand_id, closed_chain, scene, "web_head_cam", joints, controller, audit, seed, legacy_dex3
    )


class BodyControl:
    """Sim2Sim control for the 29 body joints, excluding scene and distal DOFs."""

    def __init__(self, world):
        self.world = world
        model, spec = world.model, world.robot_spec
        self.q = model.jnt_qposadr[world.body_joint_ids]
        self.v = model.jnt_dofadr[world.body_joint_ids]
        self.default = np.array(spec.default_joint_pos_list(), np.float32)
        self.kp = np.array(spec.kp_list(), np.float32)
        self.kd = np.array(spec.kd_list(), np.float32)
        self.limits = np.array(spec.effort_limit_list(), np.float32)
        self.ankles = np.array(
            [
                spec.joint_names.index(f"{side}_ankle_{axis}_joint")
                for side in ("left", "right")
                for axis in ("pitch", "roll")
            ]
        )
        self.root = model.body(spec.sparse5_bodies[0]).id
        self.feet = [model.body(name).id for name in spec.sparse5_bodies[4:]]
        self.chains = _detect_parallel_chains(model, spec) if world.closed_chain else []
        self.jacs = np.zeros((2, 3, model.nv))
        motors = {j: a for a, j in enumerate(model.actuator_trnid[:, 0])}
        self.serial = np.array([i for i, j in enumerate(world.body_joint_ids) if j in motors])
        self.direct = np.array([motors[world.body_joint_ids[i]] for i in self.serial])
        self.extra = [
            i
            for i in range(model.nu)
            if i not in self.direct
            and not any(i in ch.motor_act_ids for ch in self.chains)
            and not model.actuator(i).name.startswith("motor_")
        ]

    def reset(self, data, seed):
        model, spec = self.world.model, self.world.robot_spec
        mj.mj_resetData(model, data)
        if self.world.hand_id != "none":
            self.world.hand_controller.reset()
        data.qpos[:3] = spec.init_pos
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qpos[self.q] = self.default
        if self.chains:
            # Project auxiliary shaft and pushrod DOFs as in Sim2SimEvaluator.reset.
            gravity = model.opt.gravity.copy()
            pose = data.qpos[:7].copy()
            try:
                model.opt.gravity[:] = 0
                for _ in range(150):
                    data.qpos[:7] = pose
                    data.qpos[self.q] = self.default
                    data.qvel *= 0.5
                    data.qvel[:6] = 0
                    data.qvel[self.v] = 0
                    mj.mj_step(model, data)
            finally:
                model.opt.gravity[:] = gravity
            data.qpos[:7] = pose
            data.qpos[self.q] = self.default
            data.qvel[:] = 0
            data.time = 0
        self.world.scene.reset_state(model, data, seed, spec)
        mj.mj_forward(model, data)

        self.spawn_com = data.subtree_com[self.root, :2].copy()
        self.spawn_ankles = data.xpos[self.feet, :2].mean(axis=0)

    def standing_target(self, data):
        """PD balance about the initial stance without a tracker or external forces."""
        model = self.world.model
        mj.mj_subtreeVel(model, data)
        error = data.subtree_com[self.root, :2] - self.spawn_com
        velocity = data.subtree_linvel[self.root, :2]
        # Split the gravitational moment and COM feedback equally across both ankles.
        arm = self.spawn_com - self.spawn_ankles + 2.2 * error + 0.6 * velocity
        torque = arm * [1, -1] * model.body_subtreemass[self.root] * abs(model.opt.gravity[2]) / 2
        target = self.default.copy()
        target[self.ankles] += np.tile(torque, 2) / self.kp[self.ankles]
        return target

    def step(self, data, target, grip):
        model = self.world.model
        saturation = 0
        substeps = round(PHYSICS_HZ / CONTROL_HZ)
        lo, hi = model.actuator_ctrlrange.T
        for _ in range(substeps):
            raw = self.kp * (target - data.qpos[self.q]) - self.kd * data.qvel[self.v]
            tau = np.clip(raw, -self.limits, self.limits)
            data.ctrl[self.direct] = tau[self.serial]
            saturation += np.count_nonzero(abs(raw[self.serial]) >= 0.99 * self.limits[self.serial])
            for chain in self.chains:
                ids = list(chain.motor_act_ids)
                t = _closed_chain_serial_to_motor_torque(
                    model, data, chain, tau[list(chain.serial_joint_indices)], *self.jacs
                )
                data.ctrl[ids] = t
                saturation += np.count_nonzero(abs(t) >= 0.99 * np.maximum(abs(lo[ids]), abs(hi[ids])))
            for aid in self.extra:
                j = model.actuator_trnid[aid, 0]
                data.ctrl[aid] = -40 * data.qpos[model.jnt_qposadr[j]] - 4 * data.qvel[model.jnt_dofadr[j]]
            self.world.hand_controller.apply(data, grip)
            np.clip(data.ctrl, lo, hi, out=data.ctrl)
            mj.mj_step(model, data)
        mj.mj_forward(model, data)
        return saturation / (substeps * len(self.q))
