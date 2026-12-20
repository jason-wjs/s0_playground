"""Build G1 training manifests with static endings or paired compiler/IK references.

Run with .venv/bin/python scripts/build_g1_hold_dataset.py {append-tails,build-dual-ref} --help.
The raw compiler reference is never projected onto the IK solution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":
    # Keep small Jacobian solves single-threaded inside each worker.
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s0_assets.hands import get_hand_spec
from s0_assets.registry import get_robot_spec
from s0_data.agent_synth.online import (
    CommandRejectedError,
    OnlineSparse5Compiler,
    OnlineStartState,
    quat_angle_rad,
)

ROBOT = "unitree_g1"
FPS = 50
FAMILIES = ("standing", "reach", "lean", "crouch", "pull", "walk_turn", "resume", "floor_crouch", "sidestep")
TARGETED_FAMILIES = ("cross_midline", "floor_crouch_roll", "crouch_resume_fast", "long_sidestep")
PRECISION_FAMILIES = ("walk_stop_precise", "articulated_pull_push", "high_reach_lean", "bimanual_carry_place")
FLOW_FAMILIES = ("carry_lateral", "stop_restart", "rise_step_back", "turn_carry")
PLANTED_FAMILIES = ("low_reach_hold", "bimanual_crouch_hold", "high_reach_hold", "decoupled_crouch_hold")
MANIP_FAMILIES = ("low_reach_hold", "high_reach_hold", "decoupled_crouch_hold", "walk_stop_reach_manip")
FAMILY_SETS = {
    "v5": FAMILIES,
    "v6_targeted": TARGETED_FAMILIES,
    # Cover all 13 families before repeating, with 8 targeted clips per 17.
    "v6_full": FAMILIES[:5] + TARGETED_FAMILIES + FAMILIES[5:] + TARGETED_FAMILIES,
    "v7_g1plus_precision": PRECISION_FAMILIES + TARGETED_FAMILIES,
    "v8_g1plus_flow": FLOW_FAMILIES,
    "v9_g1plus_depth": ("low_reach_hold",),
    "v10_g1plus_bimanual": ("bimanual_crouch_hold",),
    "v14_g1plus_manip": MANIP_FAMILIES,
}
SEED_BASES = {
    "v5": 1 << 40,
    "v6_targeted": 1 << 41,
    "v6_full": 1 << 42,
    "v7_g1plus_precision": 1 << 43,
    "v8_g1plus_flow": 1 << 44,
    "v9_g1plus_depth": 1 << 46,
    "v10_g1plus_bimanual": 1 << 47,
    "v14_g1plus_manip": 1 << 48,
}


class Reject(ValueError):
    """Candidate failed a dataset filter."""


@lru_cache(maxsize=2)
def model(robot=ROBOT):
    spec = get_robot_spec(robot)
    scene = mj.MjSpec.from_file(str(spec.mjcf_path))
    # The G1+ demo floor would count ground contacts as self collisions.
    # Check penetration analytically against z=0 for both robots.
    for geom in list(scene.worldbody.geoms):
        if geom.type == mj.mjtGeom.mjGEOM_PLANE:
            scene.delete(geom)
    m = scene.compile()
    assert tuple(m.joint(i).name for i in range(1, m.njnt)) == spec.all_joint_names
    return m, np.array([m.body(name).id for name in spec.sparse5_bodies]), spec


def velocities(qpos, fps, robot=ROBOT):
    """MuJoCo free-joint angular velocities are in the root frame."""
    m, _, _ = model(robot)
    v = np.zeros((len(qpos), m.nv))
    for i in range(len(qpos)):
        a, b = max(i - 1, 0), min(i + 1, len(qpos) - 1)
        if b > a:
            mj.mj_differentiatePos(m, v[i], (b - a) / fps, qpos[a], qpos[b])
    return v


def body_arrays(qpos, qvel, body_ids, robot=ROBOT):
    m, _, _ = model(robot)
    d = mj.MjData(m)
    p = np.empty((len(qpos), len(body_ids), 3))
    quat = np.empty((*p.shape[:2], 4))
    vel = np.empty((*p.shape[:2], 6))
    for i, (q, v) in enumerate(zip(qpos, qvel)):
        d.qpos[:], d.qvel[:] = q, v
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        p[i], quat[i], vel[i] = d.xpos[body_ids], d.xquat[body_ids], d.cvel[body_ids]
        # cvel is centered at the tree COM. Translate to each link origin below.
        vel[i, :, 3:] += np.cross(vel[i, :, :3], p[i] - d.subtree_com[1])
    return {"body_pos_w": p, "body_quat_w": quat, "body_lin_vel_w": vel[..., 3:], "body_ang_vel_w": vel[..., :3]}


def pack(qpos, qvel, hold, body_names=None, *, robot=ROBOT):
    """Compute FK once per moving frame and repeat the exact final rest state."""
    m, kp, spec = model(robot)
    if body_names is None:
        body_names = [m.body(i).name for i in range(1, m.nbody)]
    ids = [m.body(str(n)).id for n in body_names]
    arrays = body_arrays(qpos, qvel, ids, robot)
    arrays.update(
        qpos=qpos,
        qvel=qvel,
        joint_pos=qpos[:, 7:],
        joint_vel=qvel[:, 6:],
        root_pos=qpos[:, :3],
        root_quat=qpos[:, 3:7],
    )
    if 1 in ids:
        arrays.update(root_v=qvel[:, :3], root_w=arrays["body_ang_vel_w"][:, ids.index(1)])
    if all(i in ids for i in kp):
        idx = [ids.index(i) for i in kp]
        arrays.update(sparse5_pos_w=arrays["body_pos_w"][:, idx], sparse5_quat_w=arrays["body_quat_w"][:, idx])
    for key, arr in arrays.items():
        arrays[key] = np.concatenate((arr, np.repeat(arr[-1:], hold, axis=0))).astype(np.float32)
    arrays.update(fps=np.array(FPS), joint_names=np.asarray(spec.all_joint_names), body_names=np.asarray(body_names))
    return arrays


def stable(q, robot=ROBOT):
    m, kp, _ = model(robot)
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    x, y, z = d.xpos[kp[4:]].T
    return (
        z.max() <= 0.12
        and z.min() >= 0
        and d.xmat[1, 8] >= np.cos(np.deg2rad(25))
        and x.min() - 0.06 <= q[0] <= x.max() + 0.08
        and y.min() <= q[1] <= y.max()
    )


def append_tail(entry, rng, args):
    from s0_train.engines.partymimic.motion import (
        ECHO_G1_ISAACLAB_JOINTS,
        load_clip_arrays,
    )

    robot = getattr(args, "robot", ROBOT)
    m, _, spec = model(robot)
    path = entry["path"]
    with np.load(path) as data:
        src = dict(data)
    # Existing clips can contain only the policy joints or the full native state.
    native = spec.auxiliary_joint_names and set(spec.auxiliary_joint_names) <= set(src.get("joint_names", ()))
    joints_order = spec.all_joint_names if native else spec.joint_names
    p, quat, joints, fps = load_clip_arrays(
        path, robot_joint_names=joints_order, robot_name=robot, fmt=entry["format"]
    )
    q = np.zeros((len(p), m.nq))
    q[:, :7 + len(joints_order)] = np.column_stack((p, quat, joints))
    if not len(q) or not np.isfinite(q).all() or not stable(q[-1], robot):
        raise Reject("unstable endpoint")
    # Preserve source order, including IsaacLab's breadth-first arrays.
    names = list(src.get("joint_names", joints_order))[-len(joints_order) :]
    if "joint_names" not in src and (
        entry["format"] == "echo_g1" or not np.array_equal(src.get("joint_pos", joints), joints)
    ):
        names = list(ECHO_G1_ISAACLAB_JOINTS)
    order = [joints_order.index(n) for n in names]
    bodies = src.get("body_names")
    if bodies is None and names == list(ECHO_G1_ISAACLAB_JOINTS):
        bodies = ["pelvis", *(n.replace("_joint", "_link") for n in names)]
    pelvis = list(bodies).index("pelvis") if bodies is not None else 0
    v = velocities(q, fps, robot)
    if "qvel" in src:
        v[:, :6] = src["qvel"][:, :6]
        v[:, 6:6 + len(order)] = src["qvel"][:, 6:][:, np.argsort(order)]
    if "joint_vel" in src:
        v[:, 6:6 + len(order)] = src["joint_vel"][:, np.argsort(order)]
    for key in ("body_lin_vel_w", "root_lin_vel", "root_v"):
        if key in src:
            v[:, :3] = src[key][:, pelvis] if key.startswith("body") else src[key]
    for key in ("body_ang_vel_w", "root_ang_vel", "root_w"):
        if key in src:
            w = src[key][-1, pelvis] if key.startswith("body") else src[key][-1]
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, q[-1, 3:7])
            v[-1, 3:6] = rot.reshape(3, 3).T @ w
    if not np.isfinite(v).all():
        raise Reject("nonfinite velocity")
    moving = np.linalg.norm(v[-1, :6]) > 0.02 or np.mean(v[-1, 6:] ** 2) > 0.08**2
    ramp = round(0.30 * fps) if moving else 0
    hold = int(rng.integers(round(args.tail_min_s * fps), round(args.tail_max_s * fps) + 1))
    if ramp:
        # Cubic Hermite displacement with initial tangent v and zero terminal tangent.
        u = np.arange(1, ramp + 1) / ramp
        tail = np.repeat(q[-1:], ramp, axis=0)
        for row, t in zip(tail, u):
            mj.mj_integratePos(m, row, v[-1], (ramp / fps) * (t - t * t + t**3 / 3))
        lo, hi = m.jnt_range[1:].T
        if (tail[:, 7:] < lo).any() or (tail[:, 7:] > hi).any():
            raise Reject("ramp joint limit")
        if not stable(tail[-1], robot):
            raise Reject("unstable ramp")
        q = np.concatenate((q, tail))
        v = np.concatenate((v, (1 - u[:, None]) ** 2 * v[-1]))
    else:
        v[-1] = 0
    dst = pack(q, v, hold, bodies, robot=robot)
    dst["fps"] = np.array(fps)
    dst["joint_names"] = np.asarray(names)
    for key, idx in (("joint_pos", 7), ("joint_vel", 6)):
        dst[key] = dst[key][:, order]
        state = "qpos" if idx == 7 else "qvel"
        dst[state] = np.column_stack((dst[state][:, :idx], dst[key]))
    for alias, key in (("root_lin_vel", "root_v"), ("root_ang_vel", "root_w")):
        if alias in src:
            dst[alias] = dst[key]
    n = len(p)
    for key, arr in src.items():
        if key in ("joint_names", "body_names", "fps") or not arr.ndim or len(arr) != n:
            dst[key] = arr
        else:
            extra = dst[key][n:] if key in dst else np.repeat(arr[-1:], ramp + hold, axis=0)
            dst[key] = np.concatenate((arr, extra.astype(arr.dtype)))
    if "s0_meta" in src:
        meta = json.loads(str(src["s0_meta"].item()))
        meta.update(frames=len(dst["qpos"]), duration_s=(len(dst["qpos"]) - 1) / fps)
        dst["s0_meta"] = np.asarray(json.dumps(meta))
    fmt = "roto_npz" if len(dst["joint_names"]) == len(joints_order) + 1 else "s0_npz"
    meta_out = {
        "source_motion": entry.get("source_motion") or path,
        "tail_source_clip": path,
        "subset": entry["subset"],
        "weight": entry["weight"],
        "ramp_frames": ramp,
        "hold_frames": hold,
        "format": fmt,
    }
    for ancestry_key in ("source_capture", "capture_id", "source_group"):
        if entry.get(ancestry_key):
            meta_out[ancestry_key] = entry[ancestry_key]
    return dst, meta_out


def _sample_orientation(rng, side):
    choice = int(rng.integers(0, 8))
    if choice in (0, 1):
        # Pitched/downward drawer-handle grasp orientation (normal pointing back+down, fingers down+forward).
        pitch = np.deg2rad(rng.uniform(10.0, 42.0))
        normal = np.array([-np.cos(pitch), rng.uniform(-0.15, 0.15), -np.sin(pitch)])
        normal /= np.linalg.norm(normal)
        fingers = np.array([np.sin(pitch), rng.uniform(-0.15, 0.15), -np.cos(pitch)])
        fingers = fingers - np.dot(fingers, normal) * normal
        fingers /= np.linalg.norm(fingers)
        return {"normal": normal.tolist(), "fingers": fingers.tolist()}
    if choice in (2, 3):
        # Euler-pitched grasp orientation (covers 15-65 deg pitched handles, floor picks, and fridge/drawer arcs).
        roll = float(rng.uniform(-15.0, 15.0))
        pitch = float(rng.uniform(15.0, 65.0))
        yaw = float(rng.uniform(-15.0, 15.0))
        return Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_quat(scalar_first=True).tolist()
    if choice == 4:
        return "inward"
    if choice == 5:
        return "down"
    if choice == 6:
        return "forward"
    # Sideways/tilted shelf-grasp orientation.
    sgn = -1.0 if side == "left" else 1.0
    roll = np.deg2rad(rng.uniform(-30.0, 30.0))
    normal = np.array([rng.uniform(-0.25, 0.15), sgn * np.cos(roll), np.sin(roll)])
    normal /= np.linalg.norm(normal)
    fingers = np.array([1.0, 0.0, rng.uniform(-0.35, 0.35)])
    fingers = fingers - np.dot(fingers, normal) * normal
    fingers /= np.linalg.norm(fingers)
    return {"normal": normal.tolist(), "fingers": fingers.tolist()}


def _sample_targeted(family, rng, side, sign):
    u = rng.uniform
    other = "right" if side == "left" else "left"

    def reach(x, y, z, ori="inward", frame="O"):
        return {"frame": frame, "waypoints": [{"pos": [x, y, z], "orientation": ori}]}

    def single(x, y, z, ori="inward"):
        return {side: reach(x, y, z, ori), other: {"home": True}}

    def pitched(deg):
        angle = np.deg2rad(deg)
        return {"normal": [0, -sign, 0], "fingers": [np.cos(angle), 0, -np.sin(angle)]}

    if family == "high_reach_hold":
        # High shelf reach with upright or lightly pitched torso, single or bimanual, plus optional recovery.
        both = rng.random() < .35
        x, y, h = u(.31, .43), u(.14, .24), u(.98, 1.14)
        hands = {side: reach(x, sign * y, h)}
        if both:
            hands[other] = reach(x + u(-.02, .02), -sign * y, h + u(-.02, .02))
        else:
            hands[other] = {"home": True}
        commands = [{
            "duration_s": u(1.2, 1.8), "wait_s": u(.4, 1.1),
            "pelvis_z": u(.75, .79), "torso_rpy_deg": [0, u(1, 14), u(-4, 4)],
            "hands": hands,
        }]
        if rng.random() < .45:
            commands.append({"duration_s": u(1.1, 1.6), "pelvis_z": .76,
                             "torso_rpy_deg": [0, u(1, 5), 0], "recover": True})
        return commands

    if family == "decoupled_crouch_hold":
        # SuperSONIC-inspired upper/lower decoupling: keep palm(s) fixed in O while lowering and raising the pelvis.
        both = rng.random() < .55
        x, y, h = u(.30, .39), u(.16, .24), u(.66, .82)
        hands = {side: reach(x, sign * y, h)}
        if both:
            hands[other] = reach(x, -sign * y, h)
        else:
            hands[other] = {"home": True}
        z_low = u(.57, .64)
        p_low = u(18., 27.)
        return [
            {"duration_s": u(1.0, 1.4), "wait_s": u(.2, .4), "pelvis_z": .76, "torso_rpy_deg": [0, u(4, 10), 0], "hands": deepcopy(hands)},
            {"duration_s": u(1.3, 1.8), "wait_s": u(.35, .8), "pelvis_z": z_low, "torso_rpy_deg": [0, p_low, 0], "hands": deepcopy(hands)},
            {"duration_s": u(1.2, 1.7), "wait_s": u(.35, .8), "pelvis_z": .76, "torso_rpy_deg": [0, u(3, 8), 0], "hands": deepcopy(hands)},
        ]

    if family == "walk_stop_reach_manip":
        # Walk/turn/sidestep -> stop -> accurate low, desk, or high O-frame reach + hold.
        kind = int(rng.integers(0, 3))
        if kind == 0:
            move = {"target_xy": [u(.35, .75), u(-.12, .12)], "turn_deg": u(-35, 35)}
            dur = u(1.8, 2.5)
        elif kind == 1:
            move = {"target_xy": [0., sign * u(.32, .65)], "turn_deg": 0.}
            dur = u(2.0, 2.8)
        else:
            move = {"target_xy": [0., 0.], "turn_deg": sign * u(50, 120)}
            dur = u(2.2, 3.2)
        level = int(rng.integers(0, 3))
        if level == 0:
            pz, pitch = u(.555, .615), u(23, 29)
            hx, hy, hz = u(.24, .30), sign * u(.17, .25), u(.39, .51)
            ori = pitched(u(40, 62))
        elif level == 1:
            pz, pitch = .75, u(5, 14)
            hx, hy, hz = u(.31, .41), sign * u(.15, .24), u(.76, .92)
            ori = "inward"
        else:
            pz, pitch = .77, u(2, 10)
            hx, hy, hz = u(.31, .40), sign * u(.15, .24), u(1.00, 1.13)
            ori = "inward"
        return [
            {"duration_s": dur, "wait_s": u(.25, .45), "pelvis_z": .76, "torso_rpy_deg": [0, 3, 0], "base_move": move},
            {"duration_s": u(1.3, 1.7), "wait_s": u(.5, .9), "pelvis_z": pz, "torso_rpy_deg": [0, pitch, 0],
             "hands": {side: reach(hx, hy, hz, ori)}},
        ]

    if family == "bimanual_crouch_hold":
        # Reach at table height while lowering the hips. Keep both palms in
        # the command frame, with independent fore-aft and height offsets.
        x, y, h = u(.31, .44), u(.15, .26), u(.76, .94)
        hands = {s: reach(x + u(-.025, .025), k * y, h + u(-.025, .025))
                 for s, k in (("left", 1), ("right", -1))}
        return [{
            "duration_s": u(1.2, 2.), "wait_s": u(.14, .6), "pelvis_z": u(.61, .72),
            "torso_rpy_deg": [u(-3, 3), u(15, 29), u(-5, 5)], "hands": hands,
        }]

    if family == "low_reach_hold":
        # Vary hand and hip height independently. The other wrist remains in
        # place, clear of the hip as the knees bend.
        z = u(.545, .595)
        both = rng.random() < .20
        pitch = u(38., 67.)
        x, y, h = u(.235, .325), u(.175, .285), u(.375, .535)
        hands = {side: reach(x, sign*y, h, pitched(pitch))}
        if both:
            other_ori = pitched(pitch)
            other_ori["normal"][1] *= -1
            hands[other] = reach(x, -sign*y, h, other_ori)
        commands = [{
            "duration_s": u(1.25, 2.1), "wait_s": u(.4, 1.6),
            "pelvis_z": z, "torso_rpy_deg": [0 if both else -sign*u(0, 6), u(22, 30), u(-4, 4)],
            "hands": hands,
        }]
        if rng.random() < .5:
            commands.append({"duration_s": u(1.15, 1.8), "pelvis_z": .76,
                             "torso_rpy_deg": [0, u(0, 6), 0], "recover": True})
        return commands

    if family == "rise_step_back":
        z = u(0.56, 0.66)
        return [
            {
                "duration_s": u(1.4, 2.0),
                "pelvis_z": z,
                "torso_rpy_deg": [-sign * u(0, 8), u(24, 30), u(-3, 3)],
                "hands": single(u(0.25, 0.35), sign * u(0.20, 0.29), z - u(0.03, 0.16), pitched(u(40, 62))),
            },
            {"duration_s": u(1.0, 1.7), "wait_s": u(0.1, 0.8), "recover": True},
            {
                "duration_s": u(1.2, 2.1),
                "base_move": {"target_xy": [-u(0.12, 0.38), u(-0.06, 0.06)], "turn_deg": u(-12, 12)},
            },
        ]

    if family in ("carry_lateral", "stop_restart", "turn_carry"):
        hx, hy, hz = u(0.26, 0.41), u(0.14, 0.25), u(0.06, 0.23)
        both = family == "carry_lateral" or rng.random() < 0.3
        carry = {s: reach(hx, k * hy, hz, frame="pelvis") for s, k in (("left", 1), ("right", -1))
                 if both or s == side}

        def step(dx, dy, yaw, duration, wait):
            return {"duration_s": duration, "wait_s": wait, "hands": carry,
                    "base_move": {"target_xy": [dx, dy], "turn_deg": yaw}}

        if family == "carry_lateral":
            dy = sign * u(0.23, 0.85)
            start = step(u(-0.1, 0.1), dy, u(-12, 12), max(1.7, abs(dy) / u(0.20, 0.35)), u(0.1, 0.6))
        elif family == "stop_restart":
            start = step(u(0.15, 0.49), u(-0.12, 0.12), u(-20, 20), u(1.1, 1.9), u(0.25, 1.0))
        else:
            yaw = sign * u(45, 180)
            start = step(0., 0., yaw, max(1.8, abs(yaw) / u(32, 51)), u(0.10, 0.6))
        return [{"duration_s": u(0.9, 1.6), "hands": carry}, start,
                step(u(0.21, 0.73), u(-0.16, 0.16), u(-32, 32), u(1.6, 2.6), u(0.15, 0.65))]

    if family == "walk_stop_precise":
        distance = u(0.25, 0.95)
        commands = [{
            "duration_s": max(1.4, distance / u(0.28, 0.42)),
            "base_move": {"target_xy": [distance, 0.0], "turn_deg": u(-50, 50)},
        }]
        if rng.random() < 0.5:
            commands.append({
                "duration_s": u(0.9, 1.3),
                "hands": single(u(0.33, 0.43), sign * u(0.16, 0.26), u(0.80, 1.02)),
            })
        return commands

    if family == "articulated_pull_push":
        z = u(0.62, 0.76)
        y, height = sign * u(0.16, 0.26), z + u(0.02, 0.17)
        far, stroke = u(0.40, 0.47), u(0.15, 0.30)
        x0, x1 = far, far - stroke
        pull = rng.random() < 0.6
        if not pull:
            x0, x1 = x1, x0
        posture = {"pelvis_z": z, "torso_rpy_deg": [0, u(8, 16), 0]}
        ori = pitched(u(10, 40))
        grasp = single(x0, y, height, ori)
        grasp[side]["grip"] = "power"
        move = {**posture, "duration_s": u(0.75, 1.1), "hands": single(x1, y, height, ori)}
        if pull and rng.random() < 0.5:
            move["base_move"] = {"target_xy": [-u(0.08, 0.16), 0.0]}
        return [{**posture, "duration_s": u(1.0, 1.5), "hands": grasp}, move]

    if family == "high_reach_lean":
        x, y, z = u(0.39, 0.49), u(0.15, 0.24), u(0.95, 1.15)
        hands = single(x, sign * y, z)
        if rng.random() < 0.5:
            hands[other] = reach(x, -sign * y, z)
        return [{
            "duration_s": u(1.2, 1.7),
            "pelvis_z": u(0.76, 0.79),
            "torso_rpy_deg": [0, u(8, 22), 0],
            "hands": hands,
        }]

    if family == "bimanual_carry_place":
        x, y, dz = u(0.32, 0.40), u(0.13, 0.22), u(0.13, 0.22)
        carry = {s: reach(x, k * y, dz, frame="pelvis") for s, k in (("left", 1), ("right", -1))}
        place_x, place_z = x + u(0.02, 0.06), u(0.68, 0.81)
        place = {s: reach(place_x, k * y, place_z) for s, k in (("left", 1), ("right", -1))}
        return [
            {"duration_s": u(1.0, 1.5), "hands": carry},
            {
                "duration_s": u(2.0, 3.0),
                "base_move": {"target_xy": [u(0.12, 0.44), sign * u(0.10, 0.36)], "turn_deg": u(-35, 35)},
                "hands": carry,
            },
            {
                "duration_s": u(1.0, 1.5),
                "pelvis_z": u(0.66, 0.73),
                "torso_rpy_deg": [0, u(10, 18), 0],
                "hands": place,
            },
        ]

    if family == "cross_midline":
        commands = []
        if rng.random() < 0.4:
            commands.append(
                {
                    "duration_s": u(1.1, 1.6),
                    "pelvis_z": u(0.70, 0.76),
                    "torso_rpy_deg": [0, u(10, 20), 0],
                    "hands": single(u(0.32, 0.42), sign * u(0.15, 0.25), u(0.66, 0.86), pitched(u(10, 35))),
                }
            )
        # Yaw toward the opposite side as the active hand crosses the sagittal plane.
        ori = "inward" if rng.random() < 0.7 else pitched(u(5, 30))
        commands.append(
            {
                "duration_s": u(1.2, 1.8),
                "pelvis_z": u(0.73, 0.79),
                "torso_rpy_deg": [u(-6, 6), u(6, 22), -sign * u(12, 32)],
                "hands": single(u(0.34, 0.50), -sign * u(-0.04, 0.18), u(0.80, 1.02), ori),
            }
        )
        return commands

    if family == "floor_crouch_roll":
        variant = rng.random()
        pregrasp = 0.5 <= variant < 0.8
        # Positive roll lowers the right shoulder. Leave room for a lower second grasp.
        roll = -sign * u(4, 16) if rng.random() < 0.7 else 0.0
        z = u(0.365 if pregrasp else 0.33, 0.50)
        x, y = u(0.24, 0.38), sign * u(0.18, 0.34)
        crouch = {
            "duration_s": u(1.3, 1.9),
            "pelvis_z": u(0.545, 0.64),
            "torso_rpy_deg": [roll, u(20, 30), u(-8, 8)],
            "hands": single(x, y, z, pitched(u(25, 80))),
        }
        commands = [crouch]
        if pregrasp:
            x2 = np.clip(x + u(-0.04, 0.04), 0.24, 0.38)
            y2 = sign * np.clip(abs(y) + u(-0.07, 0.07), 0.18, 0.34)
            hands = single(x2, y2, z - u(0.015, 0.035), pitched(u(25, 80)))
            hands[side]["grip"] = "power"
            commands.append({**crouch, "duration_s": u(0.75, 1.1), "hands": hands})
        elif variant >= 0.8:
            commands.append(
                {
                    "duration_s": u(1.3, 1.8),
                    "pelvis_z": u(0.76, 0.79),
                    "torso_rpy_deg": [0, u(0, 6), 0],
                    "hands": single(u(0.34, 0.44), sign * u(0.16, 0.26), u(0.88, 1.02)),
                }
            )
        return commands

    bimanual = rng.random() < 0.7
    if family == "crouch_resume_fast":
        z = u(0.62, 0.73)
        hands = {
            s: reach(u(0.32, 0.48), k * u(0.16, 0.26), z + u(0.06, 0.20))
            for s, k in (("left", 1), ("right", -1))
            if bimanual or s == side
        }
        return [
            {
                "duration_s": u(1.2, 1.8),
                "pelvis_z": z,
                "torso_rpy_deg": [u(-6, 6), u(16, 28), u(-8, 8)],
                "hands": hands,
            },
            {
                "duration_s": u(0.70, 0.95),
                "wait_s": u(0.15, 0.25),
                "pelvis_z": 0.76,
                "torso_rpy_deg": [0, u(0, 6), 0],
                "base_move": {"target_xy": [-u(0.10, 0.24), u(-0.08, 0.08)], "turn_deg": u(-15, 15)},
            },
        ]

    assert family == "long_sidestep"
    step_y = sign * u(0.50, 1.15)
    hx, hy, hz = u(0.30, 0.42), u(0.10, 0.26), u(0.08, 0.22)
    return [
        {
            "duration_s": float(np.clip(abs(step_y) / u(0.18, 0.32), 1.8, 5.2)),
            "wait_s": u(0.2, 0.5),
            "base_move": {"target_xy": [u(-0.08, 0.08), step_y], "turn_deg": u(-15, 15)},
            "hands": {
                s: reach(hx, k * hy, hz, frame="pelvis")
                for s, k in (("left", 1), ("right", -1))
                if bimanual or s == side
            },
        }
    ]


def sample_commands(family, rng):
    u = rng.uniform
    side = rng.choice(["left", "right"]).item()
    sign = 1 if side == "left" else -1

    if family in TARGETED_FAMILIES + PRECISION_FAMILIES + FLOW_FAMILIES + PLANTED_FAMILIES + MANIP_FAMILIES:
        return _sample_targeted(family, rng, side, sign)

    def hand(x, y, z, s=side, ori=None, frame="O"):
        return {
            "frame": frame,
            "waypoints": [{"pos": [x, y, z], "orientation": _sample_orientation(rng, s) if ori is None else ori}],
        }

    if family == "standing":
        return [{"wait_s": u(0.4, 1.2)}]
    if family == "walk_turn":
        return [
            {
                "duration_s": u(1.5, 2.6),
                "base_move": {"target_xy": [u(0.05, 0.45), u(-0.1, 0.1)], "turn_deg": u(-50, 50)},
            }
        ]
    if family == "sidestep":
        # Lateral sidestep carrying one or both hands in pelvis frame (covers shelf carry & bimanual crate transport).
        step_y = sign * u(0.20, 0.55)
        dur = u(1.6, 2.6)
        if rng.random() < 0.5:
            hy = u(0.18, 0.27)
            hz = u(0.10, 0.22)
            hx = u(0.32, 0.42)
            return [
                {
                    "duration_s": dur,
                    "base_move": {"target_xy": [u(-0.04, 0.04), step_y], "turn_deg": u(-10, 10)},
                    "hands": {
                        "left": hand(hx, hy, hz, s="left", ori="inward", frame="pelvis"),
                        "right": hand(hx, -hy, hz, s="right", ori="inward", frame="pelvis"),
                    },
                }
            ]
        return [
            {
                "duration_s": dur,
                "base_move": {"target_xy": [u(-0.05, 0.05), step_y], "turn_deg": u(-12, 12)},
                "hands": {side: hand(u(0.30, 0.40), sign * u(0.18, 0.26), u(0.12, 0.24), s=side, ori="inward", frame="pelvis")},
            }
        ]
    if family == "floor_crouch":
        # Deep crouch + forward lean reaching down toward floor/low shelf, optionally rising back upright.
        pz = u(0.54, 0.63)
        lean = u(20.0, 30.0)
        pitch_ori = Rotation.from_euler("xyz", [0.0, float(u(15.0, 42.0)), 0.0], degrees=True).as_quat(scalar_first=True).tolist()
        hx, hy, hz = u(0.30, 0.40), sign * u(0.16, 0.25), u(0.36, 0.56)
        cmds = [
            {
                "duration_s": u(1.3, 1.9),
                "pelvis_z": pz,
                "torso_rpy_deg": [0, lean, u(-4, 4)],
                "hands": {side: hand(hx, hy, hz, s=side, ori=pitch_ori)},
            }
        ]
        if rng.random() < 0.5:
            cmds.append(
                {
                    "duration_s": u(1.2, 1.7),
                    "pelvis_z": 0.7585,
                    "torso_rpy_deg": [0, u(0, 6), 0],
                    "hands": {side: hand(u(0.34, 0.44), sign * u(0.16, 0.26), u(0.88, 1.02), s=side, ori="inward")},
                }
            )
        return cmds
    if family in ("lean", "crouch"):
        z = u(0.58, 0.74) if family == "crouch" else 0.7585
        cmd = {
            "duration_s": u(1.2, 2.1),
            "torso_rpy_deg": [0, u(10, 28), u(-6, 6)],
            "hands": {
                s: hand(u(0.32, 0.50), k * u(0.15, 0.27), z + u(0.02, 0.22), s=s)
                for s, k in (("left", 1), ("right", -1))
            },
        }
        if family == "crouch":
            cmd["pelvis_z"] = z
        return [cmd]
    y, z = sign * u(0.13, 0.27), u(0.74, 1.05)
    ori = _sample_orientation(rng, side)
    commands = [{"duration_s": u(1.0, 1.7), "hands": {side: hand(u(0.33, 0.49), y, z, s=side, ori=ori)}}]
    if family == "pull":
        if rng.random() < 0.5:
            # Standing horizontal pull-back (covers drawer & fridge door arcs without base step).
            pull_ori = Rotation.from_euler("xyz", [0.0, float(u(18.0, 62.0)), 0.0], degrees=True).as_quat(scalar_first=True).tolist()
            commands = [
                {"duration_s": u(0.9, 1.4), "hands": {side: hand(u(0.36, 0.46), y, u(0.71, 0.94), s=side, ori=pull_ori)}},
                {
                    "duration_s": u(0.7, 1.2),
                    "hands": {side: dict(hand(u(-0.04, 0.20), y + sign * u(-0.06, 0.08), u(0.71, 0.94), s=side, ori=pull_ori), grip="power")},
                },
            ]
        else:
            commands.append(
                {
                    "duration_s": u(1.4, 2.0),
                    "base_move": {"target_xy": [-u(0.09, 0.19), 0.0]},
                    "hands": {side: dict(hand(u(0.12, 0.22), y + sign * u(0, 0.09), z, s=side, ori=ori), grip="power")},
                }
            )
    elif family == "resume":
        if rng.random() < 0.65:
            # Crouch + lean bimanual hold -> crisp stand up & step back/sideways (trains fast post-hold recovery).
            z = u(0.62, 0.74)
            commands = [
                {
                    "duration_s": u(1.2, 1.8),
                    "pelvis_z": z,
                    "torso_rpy_deg": [0, u(14, 28), u(-5, 5)],
                    "hands": {
                        s: hand(u(0.32, 0.48), k * u(0.16, 0.26), z + u(0.06, 0.20), s=s)
                        for s, k in (("left", 1), ("right", -1))
                    },
                },
                {
                    "duration_s": u(0.75, 1.05),
                    "pelvis_z": 0.7585,
                    "torso_rpy_deg": [0, u(0, 6), 0],
                    "base_move": {"target_xy": [-u(0.10, 0.22), u(-0.06, 0.06)], "turn_deg": u(-15, 15)},
                },
            ]
        else:
            commands.append(
                {
                    "duration_s": u(0.75, 1.2),
                    "hands": {side: hand(u(0.24, 0.42), y, u(0.72, 1.02), s=side)},
                }
            )
    return commands


def hand_spec(hand_profile, robot=ROBOT):
    if hand_profile == "virtual_palm":
        return get_hand_spec(robot, "dex3_1")
    if hand_profile == "web_pocket":
        from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST

        pocket = DEX3_GRASP_POCKET_IN_WRIST["left"]
        return {"palm_offset_m": pocket["pos"], "palm_quat_wxyz": pocket["quat"]}
    raise ValueError(f"Unknown hand profile {hand_profile!r}")


def compile_task(family, commands, rng, hand_profile="virtual_palm", robot=ROBOT):
    compiler = OnlineSparse5Compiler()
    hands = hand_spec(hand_profile, robot)
    start = OnlineStartState.from_nominal(robot, hand_spec=hands, yaw_w=rng.uniform(-np.pi, np.pi))
    parts = []
    for i, cmd in enumerate(commands):
        traj = compiler.compile(start, cmd)
        raw = np.concatenate((traj.sparse5_pos_W, traj.sparse5_quat_W), axis=-1)
        parts.append(raw[int(i > 0) :])
        if i + 1 < len(commands):
            if family == "resume":
                parts.append(np.repeat(raw[-1:], 3 * FPS, axis=0))
            elif family == "crouch_resume_fast":
                pause = int(rng.integers(4 * FPS, 6 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            start = OnlineStartState.from_world(robot, raw[-1, :, :3], raw[-1, :, 3:], hand_spec=hands)
    if family == "resume":
        hold = 2 * FPS
    else:
        lo, hi = {"crouch_resume_fast": (2, 3), "long_sidestep": (2, 4), "walk_stop_precise": (2, 4)}.get(family, (3, 6))
        hold = int(rng.integers(lo * FPS, hi * FPS + 1))
    return np.concatenate(parts).astype(np.float32), hold


def mirror_commands(commands):
    """Reflect local targets and swap hands. Different commands may share hand dicts."""
    mirrored = [deepcopy(cmd) for cmd in commands]
    for cmd in mirrored:
        if "torso_rpy_deg" in cmd:
            roll, pitch, yaw = cmd["torso_rpy_deg"]
            cmd["torso_rpy_deg"] = [-roll, pitch, -yaw]
        if "base_move" in cmd:
            move = cmd["base_move"]
            move["target_xy"][1] *= -1
            if "turn_deg" in move:
                move["turn_deg"] *= -1
        if "hands" in cmd:
            cmd["hands"] = {"right" if side == "left" else "left": h for side, h in cmd["hands"].items()}
            for hand in cmd["hands"].values():
                for wp in hand.get("waypoints", ()):
                    wp["pos"][1] *= -1
                    ori = wp.get("orientation")
                    if isinstance(ori, dict):
                        ori["normal"][1] *= -1
                        ori["fingers"][1] *= -1
                    elif isinstance(ori, list):
                        ori[1] *= -1
                        ori[3] *= -1
    return mirrored


def mirror_task(task):
    # Reflect the compiled path itself, including initial world yaw and lead-foot timing.
    mirrored = task[:, [0, 1, 3, 2, 5, 4]].copy()
    mirrored[..., [1, 4, 6]] *= -1  # y and quaternion x,z
    return mirrored


def _mirror_map(names, *, velocity):
    """Signed involution on free-root and hinge coordinates, also used for Jacobian columns."""
    signs = [1, -1, 1, -1, 1, -1] if velocity else [1, -1, 1, 1, -1, 1, -1]
    offset = len(signs)
    perm = list(range(offset))
    for name in names:
        partner = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(offset + names.index(partner))
        signs.append(-1 if "_roll_" in name or "_yaw_" in name else 1)
    return np.array(perm), np.array(signs)


def solve(task, *, crouch_blend=False, robot=ROBOT):
    return _solve_tasks(task, None, crouch_blend, robot)[0]


def _refit_at_limits(system, rhs, step, lower, upper):
    """Refit the free root and remaining hinges after a joint hits a soft limit."""
    free = np.ones(len(step), dtype=bool)
    while True:
        over = np.flatnonzero(free[6:] & ((step[6:] < lower) | (step[6:] > upper)))
        if not len(over):
            return
        fixed = over + 6
        free[fixed] = False
        step[fixed] = np.clip(step[fixed], lower[over], upper[over])
        sub = system[free]
        step[free] = np.linalg.solve(sub[:, free], rhs[free] - sub[:, ~free] @ step[~free])


def _solve_tasks(task, mirrored, crouch_blend, robot, *, family=None):
    """Warm-started DLS, optionally solving both targets under an exact joint mirror constraint."""
    m, kp, spec = model(robot)
    d = mj.MjData(m)
    q_def = np.asarray(spec.default_joint_pos_list(), dtype=float)
    # Only the free root and policy hinges participate in DLS (including the COM row).
    nv = 6 + spec.num_joints
    delta = np.zeros(m.nv)
    d.qpos[:] = np.r_[task[0, 0], q_def, spec.default_auxiliary_joint_pos_list()]
    joints = d.qpos[7:7 + spec.num_joints]
    lo, hi = m.jnt_range[1:1 + spec.num_joints].T
    mid = 0.5 * (lo + hi)
    half_range = 0.5 * (hi - lo)
    # Keep waist & arm joints strictly inside 88% soft limits (avoiding w_joint_limit=-2.0 penalty);
    # keep leg joints within 94% (v5) or 95% (v6 crouch blend) so deep floor crouches avoid toe penetration.
    is_upper = np.array([any(tok in n for tok in ("waist", "shoulder", "elbow", "wrist")) for n in spec.joint_names])
    margin = np.where(is_upper, 0.88, 0.95 if crouch_blend else 0.94)
    soft_lo = mid - margin * half_range
    soft_hi = mid + margin * half_range
    qpos = np.empty((len(task), m.nq))
    jac = np.zeros((39, m.nv))
    error = np.zeros(39)
    # Position and orientation scales for pelvis (strong Z height tracking, free XY for COM balance),
    # torso, wrists, feet, then horizontal COM.
    w_stand = np.array(
        [
            1.0, 1.0, 4.0,  # pelvis pos (x, y, z)
            0.3, 0.3, 0.3,  # pelvis ori
            0.4, 0.4, 0.4,  # torso pos
            1.3, 1.3, 1.3,  # torso ori
            3.5, 3.5, 3.5,  # left wrist pos
            2.2, 2.2, 2.2,  # left wrist ori
            3.5, 3.5, 3.5,  # right wrist pos
            2.2, 2.2, 2.2,  # right wrist ori
            7.0, 7.0, 7.0,  # left foot pos
            1.4, 1.4, 1.4,  # left foot ori
            7.0, 7.0, 7.0,  # right foot pos
            1.4, 1.4, 1.4,  # right foot ori
            0.75, 0.75, 0.0,  # horizontal COM
        ],
        dtype=float,
    )
    # Sparse5 tracks torso orientation only. At low heights let the pelvis shift
    # back for balance while keeping the feet flat and both wrists on target.
    w_crouch = w_stand.copy()
    w_crouch[:12] = [0.08, 0.08, 4.0, 0.15, 0.15, 0.3, 0, 0, 0, 1.5, 1.5, 1.5]
    w_crouch[24:36] = [8, 8, 16, 6, 6, 4] * 2
    w_crouch[36:] = [2.2, 2.2, 0]
    planted = family in PLANTED_FAMILIES
    if family == "high_reach_hold":
        # High shelf reach with upright or lightly pitched torso, single or bimanual, plus optional recovery.
        both = rng.random() < .35
        x, y, h = u(.31, .43), u(.14, .24), u(.98, 1.14)
        hands = {side: reach(x, sign * y, h)}
        if both:
            hands[other] = reach(x + u(-.02, .02), -sign * y, h + u(-.02, .02))
        else:
            hands[other] = {"home": True}
        commands = [{
            "duration_s": u(1.2, 1.8), "wait_s": u(.4, 1.1),
            "pelvis_z": u(.75, .79), "torso_rpy_deg": [0, u(1, 14), u(-4, 4)],
            "hands": hands,
        }]
        if rng.random() < .45:
            commands.append({"duration_s": u(1.1, 1.6), "pelvis_z": .76,
                             "torso_rpy_deg": [0, u(1, 5), 0], "recover": True})
        return commands

    if family == "decoupled_crouch_hold":
        # SuperSONIC-inspired upper/lower decoupling: keep palm(s) fixed in O while lowering and raising the pelvis.
        both = rng.random() < .55
        x, y, h = u(.30, .39), u(.16, .24), u(.66, .82)
        hands = {side: reach(x, sign * y, h)}
        if both:
            hands[other] = reach(x, -sign * y, h)
        else:
            hands[other] = {"home": True}
        z_low = u(.57, .64)
        p_low = u(18., 27.)
        return [
            {"duration_s": u(1.0, 1.4), "wait_s": u(.2, .4), "pelvis_z": .76, "torso_rpy_deg": [0, u(4, 10), 0], "hands": deepcopy(hands)},
            {"duration_s": u(1.3, 1.8), "wait_s": u(.35, .8), "pelvis_z": z_low, "torso_rpy_deg": [0, p_low, 0], "hands": deepcopy(hands)},
            {"duration_s": u(1.2, 1.7), "wait_s": u(.35, .8), "pelvis_z": .76, "torso_rpy_deg": [0, u(3, 8), 0], "hands": deepcopy(hands)},
        ]

    if family == "walk_stop_reach_manip":
        # Walk/turn/sidestep -> stop -> accurate low, desk, or high O-frame reach + hold.
        kind = int(rng.integers(0, 3))
        if kind == 0:
            move = {"target_xy": [u(.35, .75), u(-.12, .12)], "turn_deg": u(-35, 35)}
            dur = u(1.8, 2.5)
        elif kind == 1:
            move = {"target_xy": [0., sign * u(.32, .65)], "turn_deg": 0.}
            dur = u(2.0, 2.8)
        else:
            move = {"target_xy": [0., 0.], "turn_deg": sign * u(50, 120)}
            dur = u(2.2, 3.2)
        level = int(rng.integers(0, 3))
        if level == 0:
            pz, pitch = u(.555, .615), u(23, 29)
            hx, hy, hz = u(.24, .30), sign * u(.17, .25), u(.39, .51)
            ori = pitched(u(40, 62))
        elif level == 1:
            pz, pitch = .75, u(5, 14)
            hx, hy, hz = u(.31, .41), sign * u(.15, .24), u(.76, .92)
            ori = "inward"
        else:
            pz, pitch = .77, u(2, 10)
            hx, hy, hz = u(.31, .40), sign * u(.15, .24), u(1.00, 1.13)
            ori = "inward"
        return [
            {"duration_s": dur, "wait_s": u(.25, .45), "pelvis_z": .76, "torso_rpy_deg": [0, 3, 0], "base_move": move},
            {"duration_s": u(1.3, 1.7), "wait_s": u(.5, .9), "pelvis_z": pz, "torso_rpy_deg": [0, pitch, 0],
             "hands": {side: reach(hx, hy, hz, ori)}},
        ]

    if family == "bimanual_crouch_hold":
        # A height-only fit can put the pelvis well behind the requested
        # position when both elbows fold. Constrain XY even above 70 cm.
        for weights in (w_stand, w_crouch):
            weights[:3] = [6., 6., 14.]
            weights[12:24] = [8., 8., 8., 1.5, 1.5, 1.5] * 2
            weights[36:] = [1.5, 1.5, 0.]
    elif family in ("low_reach_hold", "decoupled_crouch_hold"):
        # Limit hip drift during a stationary reach while preserving the
        # requested depth. Keep the original contact and residual filters.
        w_crouch[:3] = [2., 2., 7.]
        if family == "decoupled_crouch_hold":
            for weights in (w_stand, w_crouch):
                weights[12:24] = [7., 7., 7., 2.5, 2.5, 2.5] * 2
    elif family == "high_reach_hold":
        w_stand[:3] = [3., 3., 8.]
        w_stand[12:24] = [7., 7., 7., 3.0, 3.0, 3.0] * 2
    damping = np.eye(nv) * 0.03**2
    wrist_j_idx = [i for i, n in enumerate(spec.joint_names) if "wrist" in n]
    posture_w = np.zeros(nv)
    for idx in wrist_j_idx:
        posture_w[6 + idx] = 0.06
    posture_diag = np.diag(posture_w)
    geoms = np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    assert np.isin(m.geom_type[geoms], (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_SPHERE)).all()
    radii, half = m.geom_size[geoms, :2].T
    if mirrored is not None:
        twin = mj.MjData(m)
        twin_peak = np.zeros(2)
        mirrored = mirrored.astype(float)
        q_perm, q_sign = _mirror_map(spec.all_joint_names, velocity=False)
        v_perm, v_sign = _mirror_map(spec.joint_names, velocity=True)

    def linearize(d, target, weights):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        for j, body in enumerate(kp):
            k = j * 6
            mj.mj_jacBody(m, d, jac[k : k + 3], jac[k + 3 : k + 6], body)
            error[k : k + 3] = target[j, :3] - d.xpos[body]
            local = error[k + 3 : k + 6]
            mj.mju_subQuat(local, target[j, 3:], d.xquat[body])
            local[:] = d.xmat[body].reshape(3, 3) @ local
        mj.mj_jacSubtreeCom(m, d, jac[-3:], 1)
        error[-3:-1] = target[4:, :2].mean(0) - d.subtree_com[1, :2]
        jac[-1] = 0
        A = weights[:, None] * jac[:, :nv]
        rhs = A.T @ (weights * error)
        return A.T @ A, rhs

    def validate(d, target):
        joints = d.qpos[7:7 + spec.num_joints]
        if not np.isfinite(d.qpos).all() or (joints < lo).any() or (joints > hi).any():
            raise Reject("joint limit")
        mj.mj_fwdPosition(m, d)
        floor = d.geom_xpos[geoms, 2] - radii - half * np.abs(d.geom_xmat[geoms, 8])
        if floor.min() < -0.008:
            raise Reject("ground penetration")
        if d.ncon and d.contact.dist.min() < -0.005:
            raise Reject("self collision")
        residual = np.linalg.norm(d.xpos[kp[2:]] - target[2:, :3], axis=-1)
        peak = residual.reshape(2, 2).max(1)
        if peak[0] > 0.045 or peak[1] > 0.025:
            raise Reject("wrist residual" if peak[0] > 0.045 else "ankle residual")
        wrist_ori_deg = float(np.degrees(quat_angle_rad(target[2:4, 3:], d.xquat[kp[2:4]])).max())
        if wrist_ori_deg > 6.0:
            raise Reject("wrist ori residual")
        if abs(float(d.xpos[kp[0], 2] - target[0, 2])) > 0.025:
            raise Reject("pelvis_z residual")
        if planted:
            tilt = np.degrees(quat_angle_rad(target[1:, 3:], d.xquat[kp[1:]]))
            if tilt[0] > 8. or tilt[-2:].max() > 5.:
                raise Reject("torso or foot orientation")
            # The stationary G1+ reach keeps both feet planted. Use the inner
            # heel-to-toe segments of the soles to check static support.
            feet = kp[[4, 5, 5, 4]]
            ends = np.array([-.05, -.05, .129, .129])[:, None]
            axes = d.xmat[feet].reshape(4, 3, 3)[:, :2]
            hull = d.xpos[feet, :2] + axes[:, :, 0] * ends - .025 * axes[:, :, 2]
            edge = np.roll(hull, -1, axis=0) - hull
            offset = d.subtree_com[1, :2] - hull
            if (edge[:, 0] * offset[:, 1] < edge[:, 1] * offset[:, 0]).any():
                raise Reject("unsupported COM")
        return peak

    peak = np.zeros(2)
    stationary = np.zeros(len(task), dtype=bool)
    max_iters = 12 if crouch_blend else 10
    for t, target in enumerate(task.astype(float)):
        if t and np.array_equal(task[t], task[t - 1]):
            qpos[t] = qpos[t - 1]
            stationary[t] = True
            continue
        if crouch_blend:
            alpha = float(np.clip((0.70 - target[0, 2]) / 0.12, 0.0, 1.0))
            weights = (1.0 - alpha) * w_stand + alpha * w_crouch
        else:
            weights = w_stand
        for _ in range(max_iters):
            normal, rhs = linearize(d, target, weights)
            if mirrored is not None:
                # A single delta drives both poses. Map the second system into the
                # first pose's tangent space before averaging (native COM is asymmetric).
                twin.qpos[:] = d.qpos[q_perm] * q_sign
                other_normal, other_rhs = linearize(twin, mirrored[t], weights)
                normal = 0.5 * (normal + other_normal[v_perm[:, None], v_perm] * v_sign[:, None] * v_sign)
                rhs = 0.5 * (rhs + other_rhs[v_perm] * v_sign)
            rhs[6:] += posture_w[6:] * (q_def - joints)
            system = normal + damping + posture_diag
            delta[:nv] = np.linalg.solve(system, rhs)
            if planted:
                _refit_at_limits(system, rhs, delta[:nv], soft_lo - joints, soft_hi - joints)
            mj.mj_integratePos(m, d.qpos, delta, min(1.0, 0.14 / max(1e-8, np.abs(delta).max())))
            joints[:] = np.clip(joints, soft_lo, soft_hi)
            if np.max(np.abs(delta)) < 1e-4:
                break
        peak = np.maximum(peak, validate(d, target))
        if mirrored is not None:
            twin.qpos[:] = d.qpos[q_perm] * q_sign
            twin_peak = np.maximum(twin_peak, validate(twin, mirrored[t]))
        qpos[t] = d.qpos
    if planted:
        if np.linalg.norm(qpos[:, :2] - task[:, 0, :2], axis=1).max() > .05:
            raise Reject("pelvis drift")
        bottom = task[:, 0, 2].argmin()
        if abs(qpos[bottom, 2] - task[bottom, 0, 2]) > .016:
            raise Reject("insufficient depth")
        # A centered derivative can hide a single-frame IK branch change.
        if np.abs(np.diff(qpos[:, 7:], axis=0)).max() * FPS > 8.:
            raise Reject("joint speed")
    v = velocities(qpos, FPS, robot)
    v[stationary] = 0
    v[-1] = 0
    solutions = [(qpos, v, peak)]
    if mirrored is not None:
        perm, sign = _mirror_map(spec.all_joint_names, velocity=True)
        solutions.append((qpos[:, q_perm] * q_sign, v[:, perm] * sign, twin_peak))
    return solutions


def _save_clip(out_dir, name, arrays, info):
    out = out_dir / (name + ".npz")
    with out.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=str(out), name=name, frames=len(arrays["qpos"]), **info)


def build_one(job):
    args, i, entry = job
    rejected = Counter()
    if entry is not None:
        try:
            arrays, info = append_tail(entry, np.random.default_rng(args.seed + i), args)
        except Reject as e:
            return None, Counter([str(e)])
        name = f"hold_{i:06}_{Path(entry['path']).stem}"
        return _save_clip(args.out_dir, name, arrays, info), rejected

    robot = getattr(args, "robot", ROBOT)
    paired = getattr(args, "mirror_pairs", False)
    family_set = getattr(args, "family_set", "v5")
    cycle = FAMILY_SETS[family_set]
    family = cycle[i % len(cycle)]
    hand_profile = getattr(args, "hand_profile", "virtual_palm")
    name = f"dual_{i:06}_{family}"
    # Use the full non-overlapping seed block for the paired recovery motions.
    for attempt in range(32 if family == "rise_step_back" else 24):
        seed = SEED_BASES[family_set] + (args.seed + i) * 32 + attempt
        rng = np.random.default_rng(seed)
        commands = sample_commands(family, rng)
        try:
            task, hold = compile_task(family, commands, rng, hand_profile, robot)
            mirrored = mirror_task(task) if paired else None
            solutions = _solve_tasks(task, mirrored, family_set != "v5", robot, family=family)
        except (CommandRejectedError, Reject) as e:
            rejected[getattr(e, "reason", str(e))] += 1
            continue

        # No file is written until both paths have passed every filter.
        rows = []
        for j, (q, v, peak) in enumerate(solutions):
            target = mirrored if j else task
            arrays = pack(q, v, hold, robot=robot)
            arrays["r_task_sparse5"] = np.concatenate((target, np.repeat(target[-1:], hold, axis=0)))
            info = {
                "family": family,
                "hand_profile": hand_profile,
                "format": "s0_npz",
                "seed": seed,
                "commands": mirror_commands(commands) if j else commands,
                "subset": "agent_synth",
                "hold_frames": hold,
                "max_wrist_m": float(peak[0]),
                "max_ankle_m": float(peak[1]),
            }
            if paired:
                info.update(pair_id=name, mirrored=bool(j))
            rows.append(_save_clip(args.out_dir, name + ("_mirror" if j else ""), arrays, info))
        return (rows if paired else rows[0]), rejected
    return None, rejected


def coverage_stats(clips):
    """Measure accepted command targets in their local observation frames."""
    min_z = None
    max_roll = max_yaw = max_step_y = 0.0
    crossed = 0
    for clip in clips:
        crosses = False
        for cmd in clip["commands"]:
            roll, _, yaw = cmd.get("torso_rpy_deg", (0, 0, 0))
            max_roll = max(max_roll, abs(roll))
            max_yaw = max(max_yaw, abs(yaw))
            step_y = cmd.get("base_move", {}).get("target_xy", (0, 0))[1]
            max_step_y = max(max_step_y, abs(step_y))
            for side, hand in cmd.get("hands", {}).items():
                if hand.get("frame", "O") != "O":
                    continue
                for wp in hand.get("waypoints", ()):
                    _, y, z = wp["pos"]
                    min_z = z if min_z is None else min(min_z, z)
                    if (side == "right" and y > 0) or (side == "left" and y < 0):
                        crosses = True
        crossed += int(crosses)
    return {
        "min_O_frame_hand_z_m": min_z,
        "max_abs_explicit_torso_roll_deg": max_roll,
        "max_abs_explicit_torso_yaw_deg": max_yaw,
        "max_abs_step_y_m": max_step_y,
        "cross_midline_clips": crossed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="mode")
    tails = sub.add_parser("append-tails")
    tails.add_argument("--manifest", type=Path, required=True)
    tails.add_argument("--tail-min-s", type=float, default=3.0)
    tails.add_argument("--tail-max-s", type=float, default=8.0)
    dual = sub.add_parser("build-dual-ref")
    dual.add_argument("--num-clips", type=int, default=1500, help="Total output clips, including mirrors")
    dual.add_argument("--mirror-pairs", action="store_true", help="Require even clip count and solve in mirrored pairs")
    dual.add_argument("--hand-profile", choices=("virtual_palm", "web_pocket"), default="virtual_palm")
    dual.add_argument("--family-set", choices=tuple(FAMILY_SETS), default="v5")
    for cmd, seed in ((tails, 42), (dual, 10000)):
        cmd.add_argument("--robot", choices=(ROBOT, "unitree_g1_plus"), default=ROBOT)
        cmd.add_argument("--out-dir", type=Path, required=True)
        cmd.add_argument("--out-manifest", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=seed)
        cmd.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("expected positive workers and nonnegative seed")
    if args.mode == "append-tails":
        from s0_train.engines.partymimic.motion import parse_manifest

        if not 0 < args.tail_min_s <= args.tail_max_s:
            parser.error("expected 0 < tail-min-s <= tail-max-s")
        entries = parse_manifest(args.manifest, split="train")
    else:
        if args.num_clips < 1:
            parser.error("num-clips must be positive")
        if args.mirror_pairs and args.num_clips % 2:
            parser.error("--mirror-pairs requires an even --num-clips")
        entries = [None] * (args.num_clips // 2 if args.mirror_pairs else args.num_clips)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    summary = args.out_manifest.with_suffix(".summary.json")
    for path in (summary, args.out_manifest):
        if path.exists():
            parser.error(f"output exists: {path}")
    clips, rejected = [], Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, counts in pool.map(build_one, ((args, i, e) for i, e in enumerate(entries))):
            rejected.update(counts)
            if row:
                clips.extend(row if isinstance(row, list) else [row])
    stats = {
        "mode": args.mode,
        "seed": args.seed,
        "requested": args.num_clips if args.mode == "build-dual-ref" else len(entries),
        "accepted": len(clips),
        "rejected_attempts": rejected,
        "frames": sum(c["frames"] for c in clips),
        "families": Counter(c.get("family", "tail") for c in clips),
    }
    if args.mode == "build-dual-ref":
        stats.update(hand_profile=args.hand_profile, family_set=args.family_set, **coverage_stats(clips))
        if args.mirror_pairs:
            stats.update(mirror_pairs=True, accepted_pairs=len(clips) // 2)
    summary.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    if not clips:
        raise SystemExit("No clips passed the filters")
    manifest = {"version": 1, "robot": args.robot, "split": "train", "clips": clips}
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.mode == "build-dual-ref" and len(clips) < args.num_clips:
        raise SystemExit("Some families exhausted the retry budget. See summary.")


if __name__ == "__main__":
    main()
