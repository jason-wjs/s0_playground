"""Run the S0 B2 control loop on HRD's isolated LocoManiLab EmptyEnv.

This is an integration probe. It does not run the HRD teacher or change a
benchmark's controller. The native plant supplies the physics, RGB-D and joint
samples. Web and this probe use the same S0 implementation for commands,
odometry, inference, gaze, finger trajectories and public observations.
"""

from functools import partial

import numpy as np
from hrd.g1plus.session import G1PlusEnvAdapter

from s0_assets.registry import get_robot_spec
from s0_bridge.sim2sim.control import JointControl
from web.composer import SCENES, ComposedWorld
from web.hand_adapter import HandController, load_hand_manifest
from web.session import DT, SIDES, WebSimSession


class _LabControl(JointControl):
    def __init__(self, world, env, prefix, *, neck_locked, **options):
        super().__init__(world.model, world.robot_spec, joint_prefix=prefix, **options)
        self.env, self.hands = env, world.hand_controller
        self.neck_locked = neck_locked
        self.q = self.model.jnt_qposadr[self.body_ids]
        self.v = self.model.jnt_dofadr[self.body_ids]
        self.order = [list(self.q).index(q) for q in env.controller.qadr]
        self._hand_order = {
            side: [list(self.hands._q).index(q) for q in env.controller.hand_qadr[side]]
            for side in SIDES
        }
        if not np.array_equal(self.aux_direct, env.neck.act_ids):
            raise ValueError("Native neck motor order differs from G1+")
        self._gyro = env._data.sensor(prefix + "imu-pelvis-angular-velocity").data
        self._accel = env._data.sensor(prefix + "imu-pelvis-linear-acceleration").data
        self._samples = []
        if not np.isclose(self.model.opt.timestep, DT / 10):
            raise ValueError("Expected ten native substeps per control tick")
        # The native PD wrapper calls neck.substep just before integration.
        # Only override callbacks on this probe's private instance.
        env.neck.control_step = lambda: None
        env.neck.substep = self._auxiliary
        sim = env.base.sim
        method = "step2" if env.base.lite_physics else "step"
        setattr(sim, method, partial(self._sample, getattr(sim, method)))

    def reset(self, data, seed):
        if self.env.step_count or self.env.seed != seed:
            raise RuntimeError("Each native trial needs a fresh environment")
        self.reset_control()
        self.hands.reset()

    def _auxiliary(self):
        data = self.env._data
        raw = self.kp * (self._target - data.qpos[self.q]) - self.kd * data.qvel[self.v]
        self.apply_auxiliary(data, raw, data.qvel[self.v])
        self.hands.apply(data, self._grip)

    def _sample(self, integrate, *args, **kwargs):
        result = integrate(*args, **kwargs)
        self._samples.append((self._gyro.copy(), self._accel.copy()))
        return result

    def step(self, data, target, grip, *, odometry):
        self._samples.clear()
        self._grip, self._target = grip, target
        # The host needs a full action. Its coarse hand commands are replaced
        # by the S0 ramps at each physics substep before applying torque.
        info = self.env.step_pd(
            target[self.order], self.kp[self.order], self.kd[self.order],
            *(self.hands._target[self._hand_order[side]] for side in SIDES),
        )
        if not info["stepped"] or len(self._samples) != 10:
            raise RuntimeError("Incomplete native control interval")
        for i, (_, accel) in enumerate(self._samples):
            rate = self._samples[i + 1][0] if i + 1 < len(self._samples) else self._gyro
            odometry.integrate(rate, accel, self.model.opt.timestep)
        return info["torque_sat_frac"]


class LabProbe(WebSimSession):
    """One 50 Hz rollout, with the native camera and mounted G1+ joint order."""

    def __init__(self, policy, out):
        self.lab = G1PlusEnvAdapter("EmptyEnv", out, policy_yaml=policy, ignore_step_budget=True)
        try:
            self._prefix = self.lab.controller.robot_model.naming_prefix
            super().__init__(world=self._world(), policy_yaml=policy, feedback_mode="b2", paused=True,
                             pd_source="robot", effort_source="robot")
        except BaseException:
            self.lab.close()
            raise

    def _world(self):
        model, prefix = self.lab._model, self._prefix
        spec = get_robot_spec("unitree_g1_plus")
        body = np.array([model.joint(prefix + name).id for name in spec.joint_names])
        hand = load_hand_manifest("dex3_1")
        meta = {"hand_id": "dex3_1"}
        for side in SIDES:
            names = getattr(hand, "joints_" + side)
            meta[side + "_joint_names"] = names
            meta[side + "_actuator_names"] = [prefix + name for name in names]
            palm = model.body(prefix + side + "_hand_thumb_0_link").parentid[0]
            meta["root_body_" + side] = model.body(palm).name
        controller = HandController(model, "dex3_1", meta, joint_prefix=prefix)
        return ComposedWorld(
            model, spec, "dex3_1", False, SCENES["empty_sandbox"], model.camera(self.lab.head_cam_id).name,
            body, controller, {}, self.lab.seed,
        )

    def _bind_robot(self, **options):
        control = _LabControl(self.world, self.lab, self._prefix, **options)
        return self.lab._data, control, list(self.lab.sparse5_body_ids)

    def close(self):
        try:
            super().close()
        finally:
            self.lab.close()
