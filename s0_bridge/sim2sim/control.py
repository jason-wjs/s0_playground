"""Shared 500 Hz body and auxiliary control for Sim2Sim and Web."""

from array import array
import math

import mujoco as mj
import numpy as np

NECK_MODES = ("neutral_pd", "locked", "sweep", "step")
SOURCES = ("policy", "robot")


def add_control_args(parser):
    parser.add_argument("--pd-source", choices=SOURCES, default="policy")
    parser.add_argument("--effort-source", choices=SOURCES, default="policy")
    parser.add_argument("--neck-mode", choices=NECK_MODES, default="neutral_pd")
    parser.add_argument("--allow-cross-robot", action="store_true")


def control_options(args):
    return {k: getattr(args, k) for k in ("pd_source", "effort_source", "neck_mode", "allow_cross_robot")}


def install_motors(mspec, spec, neck_mode):
    """Keep the G1+ direct motors. Only a welded joint loses its motor."""
    if neck_mode not in NECK_MODES:
        raise ValueError(f"Unknown neck mode {neck_mode!r}")
    if neck_mode in ("sweep", "step") and not spec.auxiliary_joint_names:
        raise ValueError(f"{spec.name} has no auxiliary neck")
    if spec.auxiliary_joint_names:
        # Demo keyframes have fixed qpos widths, invalid after welding or hand attachment.
        for key in list(mspec.keys):
            mspec.delete(key)
    existing = {}
    for act in list(mspec.actuators):
        if spec.auxiliary_joint_names and act.target in spec.all_joint_names:
            existing[act.target] = act
        else:
            mspec.delete(act)
    for name in spec.all_joint_names:
        joint = mspec.joint(name)
        if neck_mode == "locked" and name in spec.auxiliary_joint_names:
            if name in existing:
                mspec.delete(existing[name])
            mspec.delete(joint)
            continue
        group = spec.actuator_for_joint(name)
        joint.armature = group.armature
        if group.frictionloss > 0:
            joint.frictionloss = group.frictionloss
        if name not in existing:
            motor = mspec.add_actuator(
                name=f"motor_{name}", target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                ctrllimited=True, ctrlrange=[-group.effort_limit, group.effort_limit],
            )
            motor.gainprm[0] = 1


class ControlStats:
    """Physics-step counts in policy order followed by any live auxiliary axes."""

    def __init__(self, names):
        self.names = names
        self.steps = 0
        self.torque = np.zeros(len(names), dtype=np.int64)
        self.velocity = np.zeros_like(self.torque)
        self.errors = array("d")
        self.settled_errors = array("d")
        self.tail_error_max = 0.0

    def merge(self, other):
        self.steps += other.steps
        self.torque += other.torque
        self.velocity += other.velocity
        self.errors.extend(other.errors)
        self.settled_errors.extend(other.settled_errors)
        self.tail_error_max = max(self.tail_error_max, other.tail_error())

    def tail_error(self):
        # Worst residual over the final 100 ms (two axes at 500 Hz).
        return max(self.tail_error_max, max(self.errors[-100:], default=0.0))

    def report(self):
        def percentages(count):
            return dict(zip(self.names, (100 * count / max(1, self.steps)).tolist(), strict=True))

        error = np.degrees(np.asarray(self.errors))
        settled = np.degrees(np.asarray(self.settled_errors))
        return {
            "torque_saturation_pct": percentages(self.torque),
            "velocity_saturation_pct": percentages(self.velocity),
            "neck_tracking": {
                "mean_deg": float(error.mean()) if error.size else 0.0,
                "p95_deg": float(np.percentile(error, 95)) if error.size else 0.0,
                "max_deg": float(error.max()) if error.size else 0.0,
                "tail_max_err_deg": math.degrees(self.tail_error()),
                "static_err_deg": (
                    float(settled.max()) if settled.size else (0.0 if not error.size else None)
                ),
            },
        }


class JointControl:
    """Resolve the body controller independently of neck control and policy action scaling."""

    def __init__(self, model, spec, *, neck_mode="neutral_pd", pd_source="policy",
                 effort_source="policy", allow_cross_robot=False, joint_prefix=""):
        if pd_source not in SOURCES or effort_source not in SOURCES or neck_mode not in NECK_MODES:
            raise ValueError("Invalid PD source, effort source or neck mode")
        if neck_mode in ("step", "sweep") and not spec.auxiliary_joint_names:
            raise ValueError(f"{spec.name} has no auxiliary neck")
        self.model, self.spec = model, spec
        self.neck_mode = neck_mode
        self.pd_source, self.effort_source = pd_source, effort_source
        self.allow_cross_robot = allow_cross_robot
        self.aux_names = () if neck_mode == "locked" else spec.auxiliary_joint_names
        self.names = spec.joint_names + self.aux_names
        self.velocity_limits = np.array([spec.actuator_for_joint(j).velocity_limit for j in self.names])
        motors = {j: i for i, j in enumerate(model.actuator_trnid[:, 0])}
        self.body_ids = np.array([model.joint(joint_prefix + n).id for n in spec.joint_names])
        self.body_act = np.array([motors.get(j, -1) for j in self.body_ids])
        aux = np.array([model.joint(joint_prefix + n).id for n in self.aux_names], dtype=int)
        self.aux_q = model.jnt_qposadr[aux]
        self.aux_v = model.jnt_dofadr[aux]
        self.aux_direct = np.array([motors[j] for j in aux], dtype=int)
        self.aux_ranges = model.jnt_range[aux]
        self.aux_kp = np.array(spec.auxiliary_kp_list())[:len(aux)]
        self.aux_kd = np.array(spec.auxiliary_kd_list())[:len(aux)]
        self.aux_limits = np.array(spec.auxiliary_effort_limit_list())[:len(aux)]
        self.aux_target = np.array(spec.default_auxiliary_joint_pos_list())[:len(aux)]
        self.reset_control()
        self.configure(None)

    def configure(self, policy):
        cfg = policy.cfg if policy is not None else None
        spec = self.spec
        self.cross_robot_eval = cfg is not None and cfg.robot not in (spec.name, *spec.aliases)
        if self.cross_robot_eval and not (
            self.allow_cross_robot and cfg.robot == "unitree_g1" and spec.name == "unitree_g1_plus"
            and tuple(cfg.joint_names) == spec.joint_names and tuple(cfg.sparse5_bodies) == spec.sparse5_bodies
        ):
            raise ValueError("Policy robot mismatch. G1 to G1+ requires --allow-cross-robot and matching joint/sparse5 order")
        if cfg is not None and tuple(cfg.sparse5_bodies) != spec.sparse5_bodies:
            raise ValueError("Policy sparse5 body order mismatch")
        if policy is not None and policy.mapper.to_names != spec.joint_names:
            raise ValueError("Policy target joint order mismatch")
        self.policy = policy
        use_pd = policy is not None and self.pd_source == "policy"
        use_effort = policy is not None and self.effort_source == "policy"
        self.kp = policy.target_kp if use_pd else np.array(spec.kp_list(), np.float32)
        self.kd = policy.target_kd if use_pd else np.array(spec.kd_list(), np.float32)
        self.limits = policy.target_effort_limit if use_effort else np.array(spec.effort_limit_list(), np.float32)
        self.action_scale = (policy.mapper.map_action_from_to(cfg.action_scale) if policy is not None
                             else np.array(spec.action_scale_list()))
        # Both levels can independently clip torque. Leave closed-chain transmission
        # limits alone, since they constrain motor shafts rather than serial joints.
        direct = self.body_act >= 0
        bounds = np.column_stack((-self.limits, self.limits))
        self.model.actuator_ctrlrange[self.body_act[direct]] = bounds[direct]
        limited = direct & self.model.jnt_actfrclimited[self.body_ids].astype(bool)
        self.model.jnt_actfrcrange[self.body_ids[limited]] = bounds[limited]

    def metadata(self):
        return {
            "robot": self.spec.name,
            "policy_robot": self.policy.cfg.robot if self.policy is not None else None,
            "cross_robot_eval": self.cross_robot_eval,
            "pd_source": self.pd_source if self.policy is not None else "robot",
            "effort_source": self.effort_source if self.policy is not None else "robot",
            "neck_mode": self.neck_mode,
            "joint_names": list(self.spec.joint_names),
            "kp": self.kp.tolist(), "kd": self.kd.tolist(), "effort_limit": self.limits.tolist(),
            "action_scale": self.action_scale.tolist(),
            "auxiliary_joint_names": list(self.aux_names),
            "auxiliary_kp": self.aux_kp.tolist(), "auxiliary_kd": self.aux_kd.tolist(),
            "auxiliary_effort_limit": self.aux_limits.tolist(),
        }

    def reset_control(self):
        self.stats = ControlStats(self.names)
        self.aux_target.fill(0)
        self._aux_settled_s = 0.0

    def apply_auxiliary(self, data, raw, velocity):
        """Update telemetry and write auxiliary torques once per physics substep."""
        stats = self.stats
        j = self.spec.num_joints
        stats.torque[:j] += np.abs(raw) >= 0.99 * self.limits
        stats.velocity[:j] += np.abs(velocity) >= 0.99 * self.velocity_limits[:j]
        dt = self.model.opt.timestep
        t = stats.steps * dt
        stats.steps += 1
        if not self.aux_names:
            return
        moving_target = False
        if self.neck_mode == "sweep":
            self.aux_target[:] = np.radians([5 + 25 * math.sin(math.tau * 0.3 * t),
                                             90 * math.sin(math.tau * 0.4 * t)])
            moving_target = True
        elif self.neck_mode == "step":
            # Start at zero, slew towards the first fixation immediately.
            goal = np.radians(((28, 75), (-18, -75), (0, 0))[int(t / 1.5) % 3])
            delta = goal - self.aux_target
            step = math.radians(150) * dt
            moving_target = bool(np.any(np.abs(delta) > 1e-6))
            self.aux_target += np.clip(delta, -step, step)
        np.clip(self.aux_target, *self.aux_ranges.T, out=self.aux_target)
        if moving_target:
            self._aux_settled_s = 0.0
        else:
            self._aux_settled_s += dt
        error = self.aux_target - data.qpos[self.aux_q]
        speed = data.qvel[self.aux_v]
        torque = self.aux_kp * error - self.aux_kd * speed
        data.ctrl[self.aux_direct] = np.clip(torque, -self.aux_limits, self.aux_limits)
        stats.torque[j:] += np.abs(torque) >= 0.99 * self.aux_limits
        stats.velocity[j:] += np.abs(speed) >= 0.99 * self.velocity_limits[j:]
        abs_err = np.abs(error)
        stats.errors.extend(abs_err)
        if self._aux_settled_s >= 0.25:
            stats.settled_errors.extend(abs_err)
