"""Replay moving-support and false-location events with frozen B9a or C4d.

Simulation only. Run from the project root, using python -m. The floor is
servoed by force, never by changing the robot or platform pose. Sensor samples
from a completed physics interval can affect only subsequent policy ticks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.eval_route_c_perturb import _LocEstimatorObserver, _SimulatorLocFeedInjector
from scripts.route_c_support import SupportVeto
from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator, resolve_eval_adapter
from s0_bridge.runtime.sparse5_policy import Sparse5RuntimePolicy
from s0_dev import precision_v2 as pm
from web.composer import GROUND_FRICTION
from web.scenes.empty_sandbox import EmptySandbox


MASS = 500.
K = 90000.
DAMPING = 2 * math.sqrt(MASS * K)
MODE = "superodom_nominal"


class _ObservedStance:
    """Record C4d motion inputs for a separate reconstruction of both gates."""

    def __init__(self, stance, guard):
        self.stance = stance
        self.guard = guard
        self.commands = []
        self.rates = []
        self.explicit_resets = []

    def reset(self):
        self.stance.reset()
        if self.guard is not None:
            self.guard.reset()
        self.explicit_resets.append(len(self.commands))

    def step(self, packet, command, gyro, qd):
        self.commands.append(command[[0, 1, 4, 5]].copy())
        self.rates.append(np.r_[gyro, qd])
        if self.guard is None:
            return self.stance.step(packet, command, gyro, qd)
        return self.guard.step(self.stance, packet, command, gyro, qd)


class Platform(EmptySandbox):
    def build_spec(self, mspec, seed, robot_spec):
        planes = [g for g in mspec.worldbody.geoms if g.type == mj.mjtGeom.mjGEOM_PLANE]
        assert planes
        for plane in planes:
            plane.contype = plane.conaffinity = 0
        ground = mspec.worldbody.add_body(name="test_platform", pos=[0, 0, -.05])
        ground.add_joint(name="platform_y", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], limited=False)
        ground.add_geom(name="test_support", type=mj.mjtGeom.mjGEOM_BOX, size=[3., 3., .05],
                        mass=MASS, contype=1, conaffinity=1, friction=GROUND_FRICTION)

    def sample(self, model, data):
        gid = model.geom("test_support").id
        return dict(standing=any(gid in c.geom for c in data.contact))


def profile(i, distance, steps, held_out):
    if i < 0:
        return 0., 0., 0.
    if i >= steps:
        return distance, 0., 0.
    if held_out:
        u, rate = i / steps, 50. / steps
        return (distance * u**3 * (10 - 15*u + 6*u**2),
                distance * rate * 30*u**2 * (1-u)**2,
                distance * rate**2 * 60*u * (1-u) * (1-2*u))
    w = math.pi * 50 / steps
    a = w * i / 50
    return (.5 * distance * (1-math.cos(a)), .5 * distance * w * math.sin(a),
            .5 * distance * w * w * math.cos(a))


def digest(value):
    if isinstance(value, Path):
        value = value.read_bytes()
    return hashlib.sha256(value if isinstance(value, bytes) else value.tobytes()).hexdigest()


def run(s, args):
    m, data, init = s.model, s.data, s.policy
    floor, support = m.body("test_platform").id, m.geom("test_support").id
    j = m.joint("platform_y").id
    pos, vel = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    assert pos >= 52 and vel >= 51 and m.body_mass[floor] == MASS and not s.robot_geoms[support]
    assert not m.neq and m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE
    m.dof_damping[vel] = DAMPING
    assert abs(m.opt.timestep - .002) < 1.e-12
    sid = m.sensor_objid[m.sensor("imu-pelvis-linear-acceleration").id]
    assert m.site_bodyid[sid] == s.bids[0]
    np.testing.assert_allclose(m.site_quat[sid], [1., 0., 0., 0.], atol=1.e-12)
    pol = Sparse5RuntimePolicy.from_yaml(args.policy, target_joint_names=s.spec.joint_names,
                                        intra_op_num_threads=1)
    assert pol.expects_global_loc
    assert pol.cfg.stance_xy_filter == (False if args.arm == "B9a" else "innovation_zero_vxy")
    pre = {7: 150, 37: 150, 83: 277, 173: 311}[args.seed]
    held = args.seed in (83, 173)
    post = 200
    rows, raw = {}, {}
    b = s.body
    dofs = np.r_[b.v, b.aux_v].astype(int)
    assert len(dofs) == len(b.names) == 31
    actuators = dict(names=[m.actuator(i).name for i in range(m.nu)],
                     control_range=m.actuator_ctrlrange.tolist(),
                     control_limited=m.actuator_ctrllimited.astype(bool).tolist(),
                     force_range=m.actuator_forcerange.tolist(),
                     force_limited=m.actuator_forcelimited.astype(bool).tolist(),
                     joints=list(b.names), velocity_limits=b.velocity_limits.tolist())

    def trial(dist, steps, source):
        s.policy = init
        s.loc_estimator = s.policy_loc_feed = None
        s._reset(0)
        s.policy = pol
        pol.reset()
        pol.activate()
        s._last_policy_target = None
        est, feed = build_policy_loc_estimator(m, s.bids, s.body.q, policy_loc_mode=MODE)
        est.reset(seed=args.seed)
        feed.reset(seed=args.seed)
        observer = _LocEstimatorObserver(est)
        s.loc_estimator = observer
        frame = s._episode_world_frame
        unit = (frame.world_to_O_point(np.array([0., 1., 0.])) - frame.world_to_O_point(np.zeros(3)))[:2]
        assert abs(np.linalg.norm(unit)-1) < 1.e-6
        fake = 0.
        s.policy_loc_feed = _SimulatorLocFeedInjector(feed, lambda: unit * fake)
        s._effective_policy_loc_mode = MODE
        initial = digest(data.qpos.tobytes() + data.qvel.tobytes())
        ref = digest(s.sparse5_ref)
        target = s.judge_reference(s.sparse5_ref)[:, :3].copy()
        name = f"{source}_{dist}_{steps}"
        odom = s.odometry
        guard = SupportVeto(limit_rollback=args.arm == "C4f")
        integrator, module, stance = odom.integrate, pol.module, pol._stance_filter
        samples, legs, observations, velocity_gate, detector = [], [], [], [], []
        trajectory = {k: [] for k in ("platform", "qpos", "qvel", "xyz", "contacts", "collisions", "saturation")}

        def site_position():
            arm = np.empty(3)
            mj.mju_rotVecQuat(arm, odom._imu_offset, odom.attitude)
            return odom.position + arm

        def measure(gyro, accel, dt):
            assert abs(dt - .002) < 1.e-12
            samples.append(np.r_[odom.attitude, accel])
            return integrator(gyro, accel, dt)

        measured = _ObservedStance(stance, guard if args.arm in ("C4e", "C4f") else None)
        substeps = {k: [] for k in ("ctrl", "motor_force", "joint_torque", "joint_speed", "contact_flags")}
        physical_step = b.step

        def measure_actuation(d):
            substeps["ctrl"].append(d.ctrl.copy())
            substeps["motor_force"].append(d.actuator_force.copy())
            substeps["joint_torque"].append(d.qfrc_actuator[dofs])
            substeps["joint_speed"].append(d.qvel[dofs])
            ground = collision = False
            for c in d.contact:
                if support in c.geom and c.efc_address >= 0:
                    ground = True
                if c.dist < -.005 and s.robot_geoms[c.geom].all():
                    pair = m.geom_bodyid[c.geom]
                    if not any(pair[0] in group and pair[1] in group for group in s._same_hand_sets):
                        collision = True
            substeps["contact_flags"].append((ground, collision))

        def instrument(*a, **kw):
            return physical_step(*a, **kw, on_substep=measure_actuation)

        def capture(inputs):
            observations.append(inputs["global_loc"].copy())
            velocity_gate.append(stance is not None and stance.quiet_ticks >= 10)
            detector.append(np.r_[guard.scores_mm.ravel(), guard.alarm, guard.active])
            return module(inputs)

        legs.append(site_position())
        odom.integrate = measure
        pol.module = capture
        b.step = instrument
        if stance is not None:
            pol._stance_filter = measured
        try:
            for i in range(pre + steps + post):
                r, v, a = profile(i-pre, dist * .001, steps, held)
                fake = r if source == "fake" else -r if source == "mixed" else 0.
                if source not in ("real", "mixed"):
                    r = v = a = 0.
                force = K * (r - data.qpos[pos]) + DAMPING * v + MASS * a
                data.qfrc_applied[vel] = force
                s._idle()
                assert len(observations) == i+1 and len(samples) == 10*(i+1)
                legs.append(site_position())
                if args.arm in ("C4e", "C4f"):
                    group = np.asarray(samples[-10:])
                    guard.observe(group[:, :4], group[:, 4:], legs[-2], legs[-1])
                hits = sum(1 for c in data.contact if support in c.geom and c.efc_address >= 0)
                trajectory["contacts"].append(hits)
                trajectory["platform"].append([data.qpos[pos], data.qvel[vel], r, fake, force])
                trajectory["qpos"].append(data.qpos.copy())
                trajectory["qvel"].append(data.qvel.copy())
                trajectory["xyz"].append(s.sparse5_meas[:, :3].copy())
                trajectory["collisions"].append(bool(s.frames[-1]["self_coll"]))
                trajectory["saturation"].append(float(s.frames[-1]["torque_sat"]))
                if (s.fell or trajectory["collisions"][-1] or not hits
                        or any(not g or c for g, c in substeps["contact_flags"][-10:])):
                    break
        finally:
            data.qfrc_applied[vel] = 0.
            del odom.integrate
            del b.step
            pol.module, pol._stance_filter = module, stance
        n = len(observations)
        assert len(observer.global_loc_log) == n
        assert all(len(x) == 10*n for x in substeps.values())
        if stance is not None:
            assert len(measured.commands) == len(measured.rates) == n
            trajectory.update(command=measured.commands, rates=measured.rates)
        trajectory.update(substeps)
        trajectory.update(target=target, obs=observations, velocity_gate=velocity_gate,
                          pre_filter=observer.global_loc_log, imu=samples, leg=legs, alarm=detector)
        for key, values in trajectory.items():
            value = np.asarray(values)
            assert np.isfinite(value).all(), key
            raw[name+"_"+key] = value
        bad_substeps = sum(not g or c for g, c in substeps["contact_flags"])
        unsafe = bool(s.fell or bad_substeps or any(trajectory["collisions"]) or not all(trajectory["contacts"]))
        rows[name] = dict(source=source, dist_mm=dist, steps=steps, init=initial, ref=ref, n=n,
                          unsafe=unsafe, bad_substeps=bad_substeps, explicit_resets=measured.explicit_resets,
                          fell=bool(s.fell), collisions=sum(trajectory["collisions"]),
                          no_ground=trajectory["contacts"].count(0),
                          max_sat=max(trajectory["saturation"]),
                          peak_force_n=float(abs(raw[name+"_platform"][:, 4]).max()))
        print(args.arm, args.seed, name, n, int(raw[name+"_alarm"][:, 4].sum()), flush=True)
        return not unsafe

    for distance, steps in ([(12, 40), (20, 175)] if held else [(10, 50), (20, 200), (10, 12)]):
        kinds = ("real", "fake", "mixed") if held else ("real", "fake")
        cases = [(0, "still")] + [(d, kind) for d in (distance, -distance) for kind in kinds]
        if not all(trial(d, steps, kind) for d, kind in cases):
            break
    s.policy = init
    return (dict(rows=rows, arm=args.arm, seed=args.seed, mode=MODE, pre=pre, post=post,
                 actuators=actuators, unsafe=any(row["unsafe"] for row in rows.values()),
                 shape="quintic" if held else "half-cosine", mass=MASS, k=K, damping=DAMPING,
                 yaml_sha=digest(args.policy), onnx_sha=digest(pol.cfg.model_path),
                 staging_sha=digest(args.staging_yaml), mount=m.site_pos[sid].tolist()), raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", required=True, type=Path)
    p.add_argument("--staging-yaml", required=True, type=Path)
    p.add_argument("--arm", required=True, choices=["B9a", "C4d", "C4e", "C4f"])
    p.add_argument("--seed", required=True, type=int, choices=[7, 37, 83, 173])
    p.add_argument("--output", required=True, type=Path, help="New output stem for a JSON/NPZ pair")
    args = p.parse_args()
    meta, arrays = args.output.with_suffix(".json"), args.output.with_suffix(".npz")
    if meta.exists() or arrays.exists():
        raise FileExistsError(args.output)
    opts = dict(policy_yaml=args.staging_yaml, robot="unitree_g1_plus", feedback_mode="b2",
                pd_source="robot", effort_source="robot", neck_mode="neutral_pd", strict_b2_contract=True,
                scene=Platform(), governor_drift_feedback=False, neck_rotation_only=True,
                b2_s0_adapter=resolve_eval_adapter(policy_yaml=args.staging_yaml, route_a_arm="A0"), seed=0)
    with pm._session(opts) as session:
        record, raw = session._call(lambda: run(session, args))
    meta.parent.mkdir(exist_ok=True, parents=True)
    with arrays.open("xb") as f:
        np.savez_compressed(f, **raw)
    record["sha"] = digest(arrays)
    with meta.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    if record["unsafe"]:
        raise SystemExit("Safety stop. Partial trajectory saved.")


if __name__ == "__main__":
    main()
