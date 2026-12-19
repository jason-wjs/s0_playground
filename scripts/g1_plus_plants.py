"""Exercise the S0 B2 control loop on isolated native simulation models.

The probes run fixed, non-task commands. No teacher, trial reset or benchmark
score participates. Native physics, RGB-D, joint encoders and IMUs feed S0.
"""

import json
from dataclasses import replace
from functools import partial

import mujoco as mj
import numpy as np
from hrd.g1plus.session import G1PlusEnvAdapter

from s0_assets.registry import get_robot_spec
from s0_bridge.agent_api.gaze import PITCH_ORIGIN
from s0_bridge.sim2sim.control import JointControl
from web.composer import SCENES, BodyControl, ComposedWorld
from web.hand_adapter import HandController, load_hand_manifest
from web.session import DT, SIDES, WebSimSession


def _mounted_world(model, prefix, camera, seed):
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
        model, spec, "dex3_1", False, SCENES["empty_sandbox"], camera,
        body, controller, {}, seed,
    )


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

    def __init__(self, policy, out, *, ignore_step_budget=True, rotation_only=False):
        self.rotation_only = rotation_only
        self.lab = G1PlusEnvAdapter("EmptyEnv", out, policy_yaml=policy, ignore_step_budget=ignore_step_budget)
        try:
            self._prefix = self.lab.controller.robot_model.naming_prefix
            camera = self.lab._model.camera(self.lab.head_cam_id).name
            world = _mounted_world(self.lab._model, self._prefix, camera, self.lab.seed)
            super().__init__(world=world, policy_yaml=policy, feedback_mode="b2", paused=True,
                             pd_source="robot", effort_source="robot")
        except BaseException:
            self.lab.close()
            raise

    def _bind_robot(self, **options):
        control = _LabControl(self.world, self.lab, self._prefix, **options)
        return self.lab._data, control, list(self.lab.sparse5_body_ids)

    def _budget_exhausted(self):
        return not self.lab.ignore_step_budget and self.lab.step_count >= self.lab.effective_max_steps

    def _reset(self, seed):
        if self.rotation_only:
            # Apply before the first settle tick, including the policy history.
            self.governor.cfg = replace(self.governor.cfg, enable_drift_feedback=False)
        super()._reset(seed)

    def _gaze_target(self, point, *, first):
        if not self.rotation_only:
            return super()._gaze_target(point, first=first)
        # HRD's rotation-only stabilization latches a ray at the pitch pivot.
        # Preserve range for the optical offset. Never translate it during motion.
        rot = self.odometry.body_rotation(self.bids[1])
        if first:
            self._ray = point - (self._control_pose[1, :3] + rot @ PITCH_ORIGIN)
        return PITCH_ORIGIN + rot.T @ self._ray

    def runtime_audit_meta(self):
        return dict(obs_audit_mode=self.feedback_mode.upper(),
                    governor_drift_feedback=self.governor.cfg.enable_drift_feedback,
                    neck_world_stabilize=not self.rotation_only,
                    privileged_receipt_fields_stripped=self.feedback_mode in ("b1", "b2"))

    def close(self):
        try:
            super().close()
        finally:
            self.lab.close()


class _DojoControl(BodyControl):
    def configure(self, policy):
        # JointControl installs the spec limits on a Web world. On Full40
        # preserve the supplied SONIC plant and respect both sets of limits.
        motors = self.model.actuator_ctrlrange.copy()
        joints = self.model.jnt_actfrcrange.copy()
        super().configure(policy)
        self.model.actuator_ctrlrange[:] = motors
        self.model.jnt_actfrcrange[:] = joints
        bounds = motors[self.body_act]
        if np.any(self.body_act < 0) or not np.allclose(-bounds[:, 0], bounds[:, 1]) or np.any(bounds[:, 1] <= 0):
            raise ValueError("Expected symmetric Full40 body motors")
        self.limits = np.minimum(self.limits, bounds[:, 1])

    def reset(self, data, seed):
        self.reset_control()
        mj.mj_resetData(self.model, data)
        self.world.hand_controller.reset()
        # Use the policy stance at the scene's heading. No task initial state.
        data.qpos[self.q] = self.default
        root = self.model.joint("g1_floating_base_joint").qposadr[0]
        data.qpos[root + 2] = self.spec.init_pos[2]
        mj.mj_forward(self.model, data)


class DojoProbe(WebSimSession):
    """Unscored physics probe on a local Full40 scene with the G1+ upgrade."""

    _prefix = "g1_"

    def __init__(self, policy, scene_dir):
        import full40
        from g1_humanoidbench_bridge import SonicAdapter
        from hrd.dojo.g1plus_session import upgrade_dojo_model_to_g1plus

        description = json.loads((scene_dir / "task.json").read_text())
        description["model"] = str(scene_dir / "model.mjb")
        scene = full40.load_environment(description)  # checks the MJB digest
        host = SonicAdapter(scene, full40.B / "runtime_assets/sonic")
        mj.mj_forward(scene.model, scene.data)
        model, _ = upgrade_dojo_model_to_g1plus(scene.model, scene.data, scene.camera_id)
        if not np.isclose(model.opt.timestep, DT / 10):
            raise ValueError("Expected ten Full40 substeps per control tick")
        camera = scene.model.camera(scene.camera_id).name
        self.scene_sha = description["model_sha256"]
        world = _mounted_world(model, self._prefix, camera, 0)
        lo, hi = host.hand_effort_limits
        if not np.allclose(hi, hi[0]) or not np.allclose(lo, -hi):
            raise ValueError("Expected a uniform symmetric Full40 finger limit")
        hands = world.hand_controller
        hands.hand = replace(hands.hand, pd_kp=host.hand_kp, pd_kd=host.hand_kd, torque_limit=float(hi[0]))
        super().__init__(world=world, policy_yaml=policy, feedback_mode="b2", paused=True,
                         pd_source="robot", effort_source="robot")

    def _bind_robot(self, **options):
        control = _DojoControl(self.world, joint_prefix=self._prefix, **options)
        ids = [self.model.body(self._prefix + name).id for name in self.spec.sparse5_bodies]
        # Full40 keeps G1 shoulders and wrists after adding the G1+ neck.
        # Recover the two link translations embedded in the tracker's FK.
        native = mj.MjSpec.from_file(str(self.spec.mjcf_path))
        self._wrist_frames = []
        for side in SIDES:
            for link in ("shoulder_pitch_link", "wrist_yaw_link"):
                name = f"{side}_{link}"
                body = self.model.body(self._prefix + name)
                self._wrist_frames.append((body.parentid[0], native.body(name).pos - body.pos))
        return mj.MjData(self.model), control, ids

    def _policy_reference(self, window):
        # Locally approximate the correction over the lookahead using the
        # current encoder FK. Do not transform the physical goal or receipt.
        out = window.copy()
        for i, (parent, delta) in enumerate(self._wrist_frames):
            out[:, 2 + i // 2, :3] += self.odometry.body_rotation(parent) @ delta
        return out
