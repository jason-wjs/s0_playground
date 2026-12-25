"""Build G1 training manifests with static endings or paired compiler/IK references.

Run with .venv/bin/python scripts/build_g1_hold_dataset.py {append-tails,build-dual-ref} --help.
The raw compiler reference is never projected onto the IK solution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
from s0_data.agent_synth.core.geometry import quat_from_yaw
from s0_data.agent_synth.online import (
    CommandRejectedError,
    OnlineSparse5Compiler,
    OnlineStartState,
    quat_angle_rad,
    yaw_from_quat_wxyz,
)

ROBOT = "unitree_g1"
FPS = 50
FAMILIES = ("standing", "reach", "lean", "crouch", "pull", "walk_turn", "resume", "floor_crouch", "sidestep")
TARGETED_FAMILIES = ("cross_midline", "floor_crouch_roll", "crouch_resume_fast", "long_sidestep")
ROUTE_B_FAMILIES = (
    "rb_walk_stop_turn",
    "rb_crouch_hold_resume",
    "rb_interrupt_wait_resume",
    "rb_fine_reach_long_hold",
    "rb_sidestep_carry",
)
ROUTE_D_FAMILIES = (
    "rd_turn_stop_reach",
    "rd_long_crouch_rise",
    "rd_interrupt_trim_reach",
    "rd_bimanual_carry_place",
    "rd_stationary_manip_hold",
)
ROUTE_D_V3_FAMILIES = (
    "rd_v3_crouch_level_reach",
    "rd_v3_cotilt_reach_release",
    "rd_v3_bimanual_cotilt_place",
    "rd_v3_extended_wrist_ori",
    "rd_v3_long_crouch_rise",
    "rd_v3_turn_stop_reach",
)
ROUTE_D_V4_FAMILIES = (
    "rd_v4_subpelvis_drawer",
    "rd_v4_high_far_scan",
    "rd_v4_deep_bimanual_place",
    "rd_v4_bend_stop_precision",
)
CO_TILT_FAMILIES = frozenset({
    "rd_v3_cotilt_reach_release",
    "rd_v3_bimanual_cotilt_place",
    "rd_v4_deep_bimanual_place",
})
FAMILY_SETS = {
    "v5": FAMILIES,
    "v6_targeted": TARGETED_FAMILIES,
    # Cover all 13 families before repeating, with 8 targeted clips per 17.
    "v6_full": FAMILIES[:5] + TARGETED_FAMILIES + FAMILIES[5:] + TARGETED_FAMILIES,
    # Route B 20-slot cycle: 25% walk_stop_turn, 25% crouch_hold_resume,
    # 20% interrupt_wait_resume, 20% fine_reach_long_hold, 10% sidestep_carry.
    "route_b_locomanip_v1": (
        ("rb_walk_stop_turn",) * 5
        + ("rb_crouch_hold_resume",) * 5
        + ("rb_interrupt_wait_resume",) * 4
        + ("rb_fine_reach_long_hold",) * 4
        + ("rb_sidestep_carry",) * 2
    ),
    # Route D WBP-matched 20-slot cycle: 25% turn_stop_reach, 20% long_crouch_rise (10-18s hold),
    # 25% interrupt_trim_reach (DirectWristTrim + retract), 20% bimanual_carry_place, 10% stationary_manip_hold.
    "route_d_wbp_v2": (
        ("rd_turn_stop_reach",) * 5
        + ("rd_long_crouch_rise",) * 4
        + ("rd_interrupt_trim_reach",) * 5
        + ("rd_bimanual_carry_place",) * 4
        + ("rd_stationary_manip_hold",) * 2
    ),
    # Route D WBP v3.2 autopsy-matched 20-slot cycle (explicit co-tilted pelvis/torso + level-torso crouch):
    # 20% crouch_level_reach, 20% cotilt_reach_release, 20% bimanual_cotilt_place,
    # 15% extended_wrist_ori, 15% long_crouch_rise, 10% turn_stop_reach.
    "route_d_wbp_v3": (
        ("rd_v3_crouch_level_reach",) * 4
        + ("rd_v3_cotilt_reach_release",) * 4
        + ("rd_v3_bimanual_cotilt_place",) * 4
        + ("rd_v3_extended_wrist_ori",) * 3
        + ("rd_v3_long_crouch_rise",) * 3
        + ("rd_v3_turn_stop_reach",) * 2
    ),
    # Route D v4 workspace-extension supplement (equal 25% mix across 4 targeted procedural families):
    # sub-pelvis drawer drop-in/lift, high far-forward near-midline scan, deep bimanual place+retract,
    # and large-bend stop precision.
    "route_d_wbp_v4": ROUTE_D_V4_FAMILIES,
    "route_d_cancel_v5": ("rd_v5_cancel_step",),
}
SEED_BASES = {
    "v5": 1 << 40,
    "v6_targeted": 1 << 41,
    "v6_full": 1 << 42,
    "route_b_locomanip_v1": 1 << 43,
    "route_d_wbp_v2": 1 << 44,
    "route_d_wbp_v3": 1 << 45,
    "route_d_wbp_v4": 1 << 46,
    "route_d_cancel_v5": 1 << 47,
}


class Reject(ValueError):
    """Candidate failed a dataset filter."""


@lru_cache(maxsize=1)
def model():
    spec = get_robot_spec(ROBOT)
    m = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    assert tuple(m.joint(i).name for i in range(1, m.njnt)) == spec.joint_names
    return m, np.array([m.body(name).id for name in spec.sparse5_bodies]), spec


def velocities(qpos, fps):
    """MuJoCo free-joint angular velocities are in the root frame."""
    m, _, _ = model()
    v = np.zeros((len(qpos), m.nv))
    for i in range(len(qpos)):
        a, b = max(i - 1, 0), min(i + 1, len(qpos) - 1)
        if b > a:
            mj.mj_differentiatePos(m, v[i], (b - a) / fps, qpos[a], qpos[b])
    return v


def body_arrays(qpos, qvel, body_ids):
    m, _, _ = model()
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


def pack(qpos, qvel, hold, body_names=None):
    """Compute FK once per moving frame and repeat the exact final rest state."""
    m, kp, spec = model()
    if body_names is None:
        body_names = [m.body(i).name for i in range(1, m.nbody)]
    ids = [m.body(str(n)).id for n in body_names]
    arrays = body_arrays(qpos, qvel, ids)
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
    arrays.update(fps=np.array(FPS), joint_names=np.asarray(spec.joint_names), body_names=np.asarray(body_names))
    return arrays


def stable(q):
    m, kp, _ = model()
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

    m, _, spec = model()
    path = entry["path"]
    with np.load(path) as data:
        src = dict(data)
    p, quat, joints, fps = load_clip_arrays(
        path, robot_joint_names=spec.joint_names, robot_name=ROBOT, fmt=entry["format"]
    )
    q = np.column_stack((p, quat, joints)).astype(float)
    if not len(q) or not np.isfinite(q).all() or not stable(q[-1]):
        raise Reject("unstable endpoint")
    # Preserve source order, including IsaacLab's breadth-first arrays.
    names = list(src.get("joint_names", spec.joint_names))[-len(spec.joint_names) :]
    if "joint_names" not in src and (
        entry["format"] == "echo_g1" or not np.array_equal(src.get("joint_pos", joints), joints)
    ):
        names = list(ECHO_G1_ISAACLAB_JOINTS)
    order = [spec.joint_names.index(n) for n in names]
    bodies = src.get("body_names")
    if bodies is None and names == list(ECHO_G1_ISAACLAB_JOINTS):
        bodies = ["pelvis", *(n.replace("_joint", "_link") for n in names)]
    pelvis = list(bodies).index("pelvis") if bodies is not None else 0
    v = velocities(q, fps)
    if "qvel" in src:
        v[:] = src["qvel"]
        v[:, 6:] = src["qvel"][:, 6:][:, np.argsort(order)]
    if "joint_vel" in src:
        v[:, 6:] = src["joint_vel"][:, np.argsort(order)]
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
        if not stable(tail[-1]):
            raise Reject("unstable ramp")
        q = np.concatenate((q, tail))
        v = np.concatenate((v, (1 - u[:, None]) ** 2 * v[-1]))
    else:
        v[-1] = 0
    dst = pack(q, v, hold, bodies)
    dst["fps"] = np.array(fps)
    dst["joint_names"] = np.asarray(names)
    for key, idx in (("joint_pos", 7), ("joint_vel", 6)):
        dst[key] = dst[key][:, order]
        dst["qpos" if idx == 7 else "qvel"][:, idx:] = dst[key]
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
    fmt = "roto_npz" if len(dst["joint_names"]) == m.njnt else "s0_npz"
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


def _sample_route_b(family, rng, side, sign):
    """Route B targeted loco-manipulation curriculum families (disjoint seed namespace)."""
    u = rng.uniform
    other = "right" if side == "left" else "left"

    def reach(x, y, z, ori=None, frame="O", grip="open"):
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(x), float(y), float(z)], "orientation": _sample_orientation(rng, side) if ori is None else ori}],
        }

    def pitched(deg):
        angle = np.deg2rad(deg)
        return {"normal": [0, -sign, 0], "fingers": [float(np.cos(angle)), 0.0, float(-np.sin(angle))]}

    if family == "rb_walk_stop_turn":
        dist = float(u(0.30, 0.90))
        ang = float(u(-0.55, 0.55)) if rng.random() < 0.75 else 0.0
        tx, ty = dist * math.cos(ang), dist * math.sin(ang)
        turn = float(u(-55.0, 55.0))
        cmd = {
            "duration_s": float(np.clip(dist / u(0.24, 0.38) + abs(turn) / 90.0, 1.5, 3.4)),
            "wait_s": float(u(0.15, 0.35)),
            "pelvis_z": float(u(0.74, 0.78)),
            "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
        }
        mode = rng.random()
        if mode < 0.55:
            # Walk + turn to exact world-frame O target for one hand
            ori = "inward" if rng.random() < 0.6 else pitched(u(10, 35))
            cmd["hands"] = {
                side: reach(tx + u(0.22, 0.32), ty + sign * u(0.15, 0.24), u(0.84, 1.00), ori=ori, frame="O"),
                other: {"home": True},
            }
        elif mode < 0.85:
            # Walk + turn carrying both hands in pelvis frame
            hx, hy, hz = float(u(0.30, 0.38)), float(u(0.14, 0.22)), float(u(0.10, 0.18))
            cmd["hands"] = {
                "left": reach(hx, hy, hz, ori="inward", frame="pelvis", grip="power"),
                "right": reach(hx, -hy, hz, ori="inward", frame="pelvis", grip="power"),
            }
        return [cmd]

    if family == "rb_crouch_hold_resume":
        # Deep/mid crouch + lean + static hold -> fast crisp stand-up + step-back/sidestep recovery
        bimanual = rng.random() < 0.75
        pz = float(u(0.57, 0.72))
        pitch = float(u(16.0, 28.0))
        roll = float(u(-6.0, 6.0)) if rng.random() < 0.4 else 0.0
        if bimanual:
            hx, hy, hz = float(u(0.32, 0.44)), float(u(0.16, 0.25)), float(pz + u(0.06, 0.20))
            hands = {
                "left": reach(hx, hy, hz, ori="inward"),
                "right": reach(hx, -hy, hz, ori="inward"),
            }
        else:
            hands = {
                side: reach(u(0.26, 0.40), sign * u(0.18, 0.28), max(0.36, pz - u(0.05, 0.20)), ori=pitched(u(20, 65))),
                other: {"home": True},
            }
        crouch_cmd = {
            "duration_s": float(u(1.2, 1.8)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": pz,
            "torso_rpy_deg": [roll, pitch, float(u(-6.0, 6.0))],
            "hands": hands,
        }
        resume_cmd = {
            "duration_s": float(u(0.72, 1.00)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": 0.76,
            "torso_rpy_deg": [0.0, float(u(0.0, 6.0)), 0.0],
            "base_move": {"target_xy": [-float(u(0.10, 0.24)), float(u(-0.08, 0.08))], "turn_deg": float(u(-15.0, 15.0))},
        }
        if rng.random() < 0.35:
            resume_cmd["hands"] = {side: reach(u(0.28, 0.38), sign * u(0.18, 0.25), u(0.86, 1.00), ori="inward")}
        return [crouch_cmd, resume_cmd]

    if family == "rb_interrupt_wait_resume":
        # Two-segment motion with an explicit long mid-way thinking pause (3-6 s)
        d1 = float(u(0.18, 0.42))
        a1 = float(u(-0.45, 0.45))
        t1 = float(u(-25.0, 25.0))
        d2 = float(u(0.18, 0.45))
        a2 = float(u(-0.45, 0.45))
        t2 = float(u(-30.0, 30.0))
        x1, y1 = d1 * math.cos(a1), d1 * math.sin(a1)
        x2, y2 = d2 * math.cos(a2), d2 * math.sin(a2)
        seg1 = {
            "duration_s": float(u(1.1, 1.8)),
            "pelvis_z": float(u(0.73, 0.78)),
            "base_move": {"target_xy": [x1, y1], "turn_deg": t1},
            "hands": {side: reach(x1 + u(0.24, 0.34), y1 + sign * u(0.16, 0.24), u(0.84, 0.98), ori="inward")},
        }
        seg2 = {
            "duration_s": float(u(1.1, 1.9)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": float(u(0.74, 0.78)),
            "base_move": {"target_xy": [x2, y2], "turn_deg": t2},
            "hands": {side: reach(x2 + u(0.24, 0.36), y2 + sign * u(0.16, 0.24), u(0.84, 1.00), ori="inward")},
        }
        return [seg1, seg2]

    if family == "rb_fine_reach_long_hold":
        # High-precision single or bimanual reach (low/mid/high/cross-midline) + 6-12 s stillness tail
        sub = rng.random()
        if sub < 0.35:
            # Low static reach (matching Precision-Mini low pocket)
            pz = float(u(0.56, 0.64))
            cmd = {
                "duration_s": float(u(1.2, 1.8)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, float(u(22.0, 29.0)), 0.0],
                "hands": {
                    side: reach(u(0.24, 0.34), sign * u(0.19, 0.27), u(0.36, 0.50), ori=pitched(u(35, 65))),
                    other: {"home": True},
                },
            }
        elif sub < 0.70:
            # High/mid single-arm precision reach (including cross-midline)
            cross = rng.random() < 0.3
            y_tgt = -sign * float(u(0.0, 0.14)) if cross else sign * float(u(0.15, 0.26))
            yaw_t = -sign * float(u(10.0, 24.0)) if cross else float(u(-6.0, 6.0))
            cmd = {
                "duration_s": float(u(1.2, 1.8)),
                "pelvis_z": float(u(0.75, 0.79)),
                "torso_rpy_deg": [0.0, float(u(8.0, 22.0)), yaw_t],
                "hands": {
                    side: reach(u(0.34, 0.45), y_tgt, u(0.84, 1.10), ori="inward"),
                    other: {"home": True},
                },
            }
        else:
            # Bimanual forward lean hold
            pz = float(u(0.70, 0.77))
            hx, hy, hz = float(u(0.32, 0.44)), float(u(0.16, 0.26)), float(u(0.80, 0.96))
            cmd = {
                "duration_s": float(u(1.3, 1.9)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, float(u(10.0, 25.0)), 0.0],
                "hands": {
                    "left": reach(hx, hy, hz, ori="inward"),
                    "right": reach(hx, -hy, hz, ori="inward"),
                },
            }
        return [cmd]

    assert family == "rb_sidestep_carry"
    step_y = sign * float(u(0.45, 1.10))
    hx, hy, hz = float(u(0.31, 0.39)), float(u(0.13, 0.20)), float(u(0.12, 0.20))
    carry = {
        "left": reach(hx, hy, hz, ori="inward", frame="pelvis", grip="power"),
        "right": reach(hx, -hy, hz, ori="inward", frame="pelvis", grip="power"),
    }
    return [
        {"duration_s": float(u(1.1, 1.6)), "wait_s": 0.2, "hands": carry},
        {
            "duration_s": float(np.clip(abs(step_y) / u(0.22, 0.36), 1.8, 4.2)),
            "wait_s": float(u(0.2, 0.4)),
            "base_move": {"target_xy": [float(u(-0.05, 0.05)), step_y], "turn_deg": float(u(-10.0, 10.0))},
            "hands": carry,
        },
    ]


def _sample_route_d(family, rng, side, sign):
    """Route D WBP-matched loco-manipulation families (disjoint seed namespace 1<<44)."""
    u = rng.uniform
    other = "right" if side == "left" else "left"

    def reach(x, y, z, ori=None, frame="O", grip="open"):
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(x), float(y), float(z)], "orientation": _sample_orientation(rng, side) if ori is None else ori}],
        }

    def multi_reach(pts, ori=None, frame="O", grip="open"):
        o = _sample_orientation(rng, side) if ori is None else ori
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(p[0]), float(p[1]), float(p[2])], "orientation": o} for p in pts],
        }

    def pitched(deg, sgn=None):
        s_val = sign if sgn is None else sgn
        angle = np.deg2rad(deg)
        return {"normal": [0, -s_val, 0], "fingers": [float(np.cos(angle)), 0.0, float(-np.sin(angle))]}

    if family == "rd_turn_stop_reach":
        # Multi-angle bend / large turn -> crisp stop -> world-frame precision reach (targets world_bend & R06)
        in_place = rng.random() < 0.25
        dist = 0.0 if in_place else float(u(0.25, 0.85))
        ang = float(u(-0.65, 0.65))
        tx, ty = dist * math.cos(ang), dist * math.sin(ang)
        turn_mag = float(u(25.0, 115.0))
        turn = turn_mag if rng.random() < 0.5 else -turn_mag
        dur = float(np.clip(dist / u(0.24, 0.36) + abs(turn) / 75.0, 1.4, 3.6))
        seg1 = {
            "duration_s": dur,
            "wait_s": float(u(0.15, 0.35)),
            "pelvis_z": float(u(0.74, 0.78)),
            "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
        }
        # Follow-up stationary precision reach after turn settles (in new local frame)
        ori = "inward" if rng.random() < 0.55 else pitched(u(10, 45))
        rx, ry, rz = float(u(0.30, 0.44)), sign * float(u(0.14, 0.26)), float(u(0.78, 1.04))
        seg2 = {
            "duration_s": float(u(0.9, 1.5)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": float(u(0.74, 0.78)),
            "hands": {
                side: multi_reach([[rx - 0.06, ry, min(1.08, rz + 0.07)], [rx, ry, rz]], ori=ori),
                other: {"home": True},
            },
        }
        return [seg1, seg2]

    if family == "rd_long_crouch_rise":
        # Deep/mid crouch -> 10-18s continuous hold -> crisp rise (50% pure rise, 50% rise + step-back)
        bimanual = rng.random() < 0.70
        pz = float(u(0.56, 0.71))
        pitch = float(u(14.0, 28.0))
        roll = float(u(-5.0, 5.0)) if rng.random() < 0.35 else 0.0
        if bimanual:
            hx, hy, hz = float(u(0.30, 0.43)), float(u(0.16, 0.25)), float(pz + u(0.05, 0.20))
            hands = {
                "left": reach(hx, hy, hz, ori="inward"),
                "right": reach(hx, -hy, hz, ori="inward"),
            }
        else:
            hands = {
                side: reach(u(0.26, 0.40), sign * u(0.17, 0.27), max(0.38, pz - u(0.04, 0.18)), ori=pitched(u(20, 60))),
                other: {"home": True},
            }
        crouch_cmd = {
            "duration_s": float(u(1.2, 1.8)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": pz,
            "torso_rpy_deg": [roll, pitch, float(u(-5.0, 5.0))],
            "hands": hands,
        }
        resume_cmd = {
            "duration_s": float(u(0.75, 1.15)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": 0.76,
            "torso_rpy_deg": [0.0, float(u(0.0, 5.0)), 0.0],
        }
        if rng.random() < 0.50:
            resume_cmd["base_move"] = {
                "target_xy": [-float(u(0.08, 0.22)), float(u(-0.07, 0.07))],
                "turn_deg": float(u(-12.0, 12.0)),
            }
        if rng.random() < 0.50:
            resume_cmd["hands"] = {
                side: reach(u(0.26, 0.38), sign * u(0.17, 0.25), u(0.84, 1.00), ori="inward"),
            }
        return [crouch_cmd, resume_cmd]

    if family == "rd_interrupt_trim_reach":
        # Walk/reach -> pause -> WBP DirectWristTrim-style 10-45mm sequential wrist micro-adjustments + lift retract
        x0, y0, z0 = float(u(0.32, 0.44)), sign * float(u(0.15, 0.26)), float(u(0.78, 1.00))
        ori = "inward" if rng.random() < 0.55 else pitched(u(15, 50))
        if rng.random() < 0.55:
            d1 = float(u(0.16, 0.40))
            a1 = float(u(-0.45, 0.45))
            tx, ty = d1 * math.cos(a1), d1 * math.sin(a1)
            seg1 = {
                "duration_s": float(u(1.1, 1.8)),
                "pelvis_z": float(u(0.74, 0.78)),
                "base_move": {"target_xy": [tx, ty], "turn_deg": float(u(-25.0, 25.0))},
                "hands": {side: reach(tx + x0, ty + y0, z0, ori=ori), other: {"home": True}},
            }
        else:
            seg1 = {
                "duration_s": float(u(0.9, 1.4)),
                "pelvis_z": float(u(0.73, 0.78)),
                "hands": {side: reach(x0, y0, z0, ori=ori), other: {"home": True}},
            }
        # Micro-trim step (10-45mm shift in local O frame, stationary base)
        dx1, dy1, dz1 = float(u(-0.045, 0.045)), float(u(-0.045, 0.045)), float(u(-0.045, 0.035))
        seg2 = {
            "duration_s": float(u(0.55, 0.95)),
            "wait_s": float(u(0.15, 0.25)),
            "hands": {
                side: reach(np.clip(x0 + dx1, 0.26, 0.47), y0 + dy1, np.clip(z0 + dz1, 0.70, 1.06), ori=ori),
                other: {"home": True},
            },
        }
        # Second micro-trim or clean vertical lift-retract (covers C4d left-hand lift retraction gap)
        if rng.random() < 0.50:
            seg3 = {
                "duration_s": float(u(0.65, 1.10)),
                "wait_s": float(u(0.15, 0.30)),
                "hands": {
                    side: multi_reach([
                        [np.clip(x0 + dx1, 0.26, 0.47), y0 + dy1, np.clip(z0 + dz1 + u(0.06, 0.12), 0.76, 1.10)],
                        [float(u(0.24, 0.33)), sign * float(u(0.18, 0.26)), float(u(0.84, 0.98))],
                    ], ori=ori),
                    other: {"home": True},
                },
            }
        else:
            dx2, dy2, dz2 = float(u(-0.035, 0.035)), float(u(-0.035, 0.035)), float(u(-0.035, 0.035))
            seg3 = {
                "duration_s": float(u(0.55, 0.95)),
                "wait_s": float(u(0.15, 0.30)),
                "hands": {
                    side: reach(np.clip(x0 + dx1 + dx2, 0.26, 0.47), y0 + dy1 + dy2, np.clip(z0 + dz1 + dz2, 0.70, 1.06), ori=ori),
                    other: {"home": True},
                },
            }
        return [seg1, seg2, seg3]

    if family == "rd_bimanual_carry_place":
        # Bimanual box/pot pick -> lift & carry walk/turn/sidestep -> stop -> place (targets I07/H01/H03/H07)
        pz_pick = float(u(0.62, 0.76))
        hy = float(u(0.13, 0.22))
        hx_pick = float(u(0.32, 0.42))
        hz_pick = float(pz_pick + u(0.06, 0.18))
        seg1 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": pz_pick,
            "torso_rpy_deg": [0.0, float(u(6.0, 20.0)), 0.0],
            "hands": {
                "left": reach(hx_pick, hy, hz_pick, ori="inward", grip="power"),
                "right": reach(hx_pick, -hy, hz_pick, ori="inward", grip="power"),
            },
        }
        carry_hx, carry_hz = float(u(0.30, 0.38)), float(u(0.12, 0.22))
        carry = {
            "left": reach(carry_hx, hy, carry_hz, ori="inward", frame="pelvis", grip="power"),
            "right": reach(carry_hx, -hy, carry_hz, ori="inward", frame="pelvis", grip="power"),
        }
        dist = float(u(0.30, 0.90))
        ang = float(u(-1.3, 1.3))
        tx, ty = dist * math.cos(ang), dist * math.sin(ang)
        turn = float(u(-65.0, 65.0))
        seg2 = {
            "duration_s": float(np.clip(dist / u(0.22, 0.34) + abs(turn) / 85.0, 1.6, 3.8)),
            "wait_s": float(u(0.15, 0.35)),
            "pelvis_z": float(u(0.74, 0.78)),
            "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
            "hands": carry,
        }
        place_hx, place_hz = float(u(0.34, 0.44)), float(u(0.80, 1.06))
        seg3 = {
            "duration_s": float(u(0.9, 1.4)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": float(u(0.73, 0.78)),
            "hands": {
                "left": reach(place_hx, hy, place_hz, ori="inward", grip="open"),
                "right": reach(place_hx, -hy, place_hz, ori="inward", grip="open"),
            },
        }
        return [seg1, seg2, seg3]

    assert family == "rd_stationary_manip_hold"
    # Stationary feet + drawer pull / door push / cross-midline reach + long 8-14s hold (O06/O08/I04/O03)
    ori = pitched(u(15, 55))
    y = sign * float(u(0.14, 0.25))
    z = float(u(0.72, 0.98))
    x_far = float(u(0.36, 0.46))
    x_near = float(u(0.12, 0.26))
    return [
        {
            "duration_s": float(u(0.9, 1.4)),
            "pelvis_z": float(u(0.72, 0.78)),
            "torso_rpy_deg": [0.0, float(u(4.0, 18.0)), float(u(-8.0, 8.0))],
            "hands": {side: reach(x_far, y, z, ori=ori), other: {"home": True}},
        },
        {
            "duration_s": float(u(0.8, 1.3)),
            "wait_s": float(u(0.2, 0.35)),
            "pelvis_z": float(u(0.74, 0.78)),
            "torso_rpy_deg": [0.0, float(u(0.0, 10.0)), float(u(-6.0, 6.0))],
            "hands": {side: reach(x_near, y + sign * float(u(-0.05, 0.07)), z, ori=ori, grip="power"), other: {"home": True}},
        },
    ]


def _sample_route_d_v3(family, rng, side, sign):
    """Route D v3 WBP-matched kinematic skill primitives (seed namespace 1<<45)."""
    u = rng.uniform
    other = "right" if side == "left" else "left"

    def reach(x, y, z, ori=None, frame="O", grip="open"):
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(x), float(y), float(z)], "orientation": _sample_orientation(rng, side) if ori is None else ori}],
        }

    def multi_reach(pts, ori=None, frame="O", grip="open"):
        o = _sample_orientation(rng, side) if ori is None else ori
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(p[0]), float(p[1]), float(p[2])], "orientation": o} for p in pts],
        }

    def palm_down_tilted(pitch_deg):
        a = np.deg2rad(pitch_deg)
        # Palm facing downward-back, fingers forward-down (drawer / tabletop top grasp)
        return {"normal": [float(-np.sin(a)), 0.0, float(-np.cos(a))], "fingers": [float(np.cos(a)), 0.0, float(-np.sin(a))]}

    def pitched_inward(deg):
        a = np.deg2rad(deg)
        return {"normal": [0.0, float(-sign), 0.0], "fingers": [float(np.cos(a)), 0.0, float(-np.sin(a))]}

    if family == "rd_v3_crouch_level_reach":
        # Low/mid crouch (pz=0.61-0.71) with STRICTLY LEVEL torso [0,0,0] + deep forward reach/pull/retract
        pz = float(u(0.61, 0.71))
        ori = palm_down_tilted(u(5.0, 32.0)) if rng.random() < 0.65 else pitched_inward(u(10.0, 40.0))
        y = sign * float(u(0.05, 0.24))
        z_low = float(np.clip(pz + u(0.02, 0.16), 0.64, 0.88))
        x_far = float(u(0.42, 0.54))
        x_mid = float(u(0.28, 0.38))
        seg1 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "hands": {
                side: multi_reach([[x_mid, y, min(1.02, z_low + 0.08)], [x_far, y, z_low]], ori=ori, grip="open"),
                other: {"home": True},
            },
        }
        seg2 = {
            "duration_s": float(u(0.9, 1.4)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": float(min(0.75, pz + u(0.0, 0.06))),
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "hands": {
                side: multi_reach([[x_far - float(u(0.08, 0.18)), y, z_low + float(u(0.04, 0.10))]], ori=ori, grip="power"),
                other: {"home": True},
            },
        }
        seg3 = {
            "duration_s": float(u(0.9, 1.4)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": float(u(0.73, 0.76)),
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "hands": {
                side: reach(u(0.22, 0.32), sign * u(0.16, 0.26), u(0.86, 0.98), ori=ori, grip="open"),
                other: {"home": True},
            },
        }
        return [seg1, seg2, seg3]

    if family == "rd_v3_cotilt_reach_release":
        # Co-tilted pelvis+torso (WBP pelvis_rpy_from_torso=True: pitch in [-8, +13 deg]) + precision reach + lift-retract
        pz = float(u(0.64, 0.76))
        pitch = float(u(4.0, 13.0)) if rng.random() < 0.80 else float(u(-8.0, 2.0))
        ori = palm_down_tilted(u(5.0, 25.0)) if rng.random() < 0.50 else "inward"
        x0, y0, z0 = float(u(0.36, 0.52)), sign * float(u(0.06, 0.24)), float(np.clip(pz + u(0.06, 0.28), 0.72, 1.05))
        seg1 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, pitch, 0.0],
            "hands": {side: reach(x0, y0, z0, ori=ori, grip="open"), other: {"home": True}},
        }
        seg2 = {
            "duration_s": float(u(0.7, 1.1)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, pitch, 0.0],
            "hands": {side: reach(x0 + u(-0.04, 0.04), y0 + u(-0.04, 0.04), max(0.68, z0 - u(0.04, 0.10)), ori=ori, grip="power"), other: {"home": True}},
        }
        seg3 = {
            "duration_s": float(u(0.8, 1.3)),
            "wait_s": float(u(0.20, 0.35)),
            "pelvis_z": float(min(0.76, pz + u(0.0, 0.05))),
            "torso_rpy_deg": [0.0, float(max(0.0, pitch - u(2.0, 6.0))), 0.0],
            "hands": {
                side: multi_reach([[x0, y0, min(1.08, z0 + 0.07)], [u(0.24, 0.34), sign * u(0.17, 0.25), u(0.88, 1.02)]], ori="inward", grip="open"),
                other: {"home": True},
            },
        }
        return [seg1, seg2, seg3]

    if family == "rd_v3_bimanual_cotilt_place":
        # Bimanual heavy carry -> walk/turn -> co-tilted forward-lean (+5..+12 deg) placement without pelvis Z sag -> release
        pz_carry = float(u(0.74, 0.76))
        hy = float(u(0.14, 0.22))
        hx_c, hz_c = float(u(0.30, 0.38)), float(u(0.14, 0.24))
        ori_bi = palm_down_tilted(u(0.0, 15.0)) if rng.random() < 0.45 else "inward"
        carry = {
            "left": reach(hx_c, hy, hz_c, ori=ori_bi, frame="pelvis", grip="power"),
            "right": reach(hx_c, -hy, hz_c, ori=ori_bi, frame="pelvis", grip="power"),
        }
        dist = float(u(0.25, 0.80))
        ang = float(u(-1.1, 1.1))
        tx, ty = dist * math.cos(ang), dist * math.sin(ang)
        turn = float(u(-60.0, 60.0))
        seg1 = {
            "duration_s": float(np.clip(dist / u(0.22, 0.34) + abs(turn) / 85.0, 1.5, 3.6)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": pz_carry,
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
            "hands": carry,
        }
        pz_place = float(u(0.68, 0.75))
        pitch_place = float(u(5.0, 12.0))
        hx_p, hz_p = float(u(0.36, 0.46)), float(u(0.78, 1.00))
        seg2 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.25, 0.45)),
            "pelvis_z": pz_place,
            "torso_rpy_deg": [0.0, pitch_place, 0.0],
            "hands": {
                "left": reach(hx_p, hy, hz_p, ori=ori_bi, grip="open"),
                "right": reach(hx_p, -hy, hz_p, ori=ori_bi, grip="open"),
            },
        }
        seg3 = {
            "duration_s": float(u(0.8, 1.2)),
            "wait_s": float(u(0.25, 0.40)),
            "pelvis_z": pz_place,
            "torso_rpy_deg": [0.0, float(max(0.0, pitch_place - 4.0)), 0.0],
            "hands": {
                "left": reach(hx_p - 0.06, hy + 0.03, min(1.06, hz_p + 0.08), ori=ori_bi, grip="open"),
                "right": reach(hx_p - 0.06, -(hy + 0.03), min(1.06, hz_p + 0.08), ori=ori_bi, grip="open"),
            },
        }
        return [seg1, seg2, seg3]

    if family == "rd_v3_extended_wrist_ori":
        # Extended reach (x=0.35-0.48m) with large wrist pitch/tilt sweeps (20-45 deg, targets R01/H05)
        pz = float(u(0.72, 0.76))
        y = sign * float(u(0.08, 0.26))
        z = float(u(0.84, 1.08))
        x1 = float(u(0.35, 0.45))
        x2 = float(u(0.38, 0.48))
        if rng.random() < 0.50:
            q1 = pitched_inward(u(15.0, 35.0))
            q2 = pitched_inward(u(25.0, 46.0))
        else:
            q1 = palm_down_tilted(u(8.0, 28.0))
            q2 = palm_down_tilted(u(15.0, 36.0))
        return [
            {
                "duration_s": float(u(1.0, 1.5)),
                "wait_s": float(u(0.15, 0.25)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, 0.0, 0.0],
                "hands": {side: reach(x1, y, z, ori=q1, grip="power"), other: {"home": True}},
            },
            {
                "duration_s": float(u(0.9, 1.4)),
                "wait_s": float(u(0.20, 0.35)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, 0.0, 0.0],
                "hands": {side: reach(x2, y + sign * u(-0.06, 0.06), np.clip(z + u(-0.06, 0.06), 0.80, 1.10), ori=q2, grip="power"), other: {"home": True}},
            },
        ]

    if family == "rd_v3_long_crouch_rise":
        # 50% level-torso crouch, 50% moderate forward-lean crouch -> 10-18s continuous hold -> crisp rise
        level = rng.random() < 0.50
        pz = float(u(0.58, 0.70))
        pitch = 0.0 if level else float(u(6.0, 15.0))
        bimanual = rng.random() < 0.60
        if bimanual:
            hx, hy, hz = float(u(0.30, 0.42)), float(u(0.16, 0.24)), float(pz + u(0.06, 0.18))
            hands = {"left": reach(hx, hy, hz, ori="inward"), "right": reach(hx, -hy, hz, ori="inward")}
        else:
            hands = {
                side: reach(u(0.30, 0.46), sign * u(0.10, 0.24), max(0.58, pz + u(0.02, 0.14)), ori=palm_down_tilted(u(5, 30))),
                other: {"home": True},
            }
        crouch_cmd = {
            "duration_s": float(u(1.1, 1.7)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, pitch, 0.0],
            "hands": hands,
        }
        resume_cmd = {
            "duration_s": float(u(0.75, 1.15)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": 0.75,
            "torso_rpy_deg": [0.0, 0.0, 0.0],
        }
        if rng.random() < 0.50:
            resume_cmd["base_move"] = {"target_xy": [-float(u(0.08, 0.20)), float(u(-0.06, 0.06))], "turn_deg": float(u(-12.0, 12.0))}
        return [crouch_cmd, resume_cmd]

    assert family == "rd_v3_turn_stop_reach"
    return _sample_route_d("rd_turn_stop_reach", rng, side, sign)


def _sample_route_d_v4(family, rng, side, sign):
    """Route D v4 procedural workspace-extension primitives (seed namespace 1<<46)."""
    u = rng.uniform
    other = "right" if side == "left" else "left"

    def reach(x, y, z, ori=None, frame="O", grip="open"):
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(x), float(y), float(z)], "orientation": _sample_orientation(rng, side) if ori is None else ori}],
        }

    def multi_reach(pts, ori=None, frame="O", grip="open"):
        o = _sample_orientation(rng, side) if ori is None else ori
        return {
            "frame": frame,
            "grip": grip,
            "waypoints": [{"pos": [float(p[0]), float(p[1]), float(p[2])], "orientation": o} for p in pts],
        }

    def palm_down_tilted(pitch_deg):
        a = np.deg2rad(pitch_deg)
        return {"normal": [float(-np.sin(a)), 0.0, float(-np.cos(a))], "fingers": [float(np.cos(a)), 0.0, float(-np.sin(a))]}

    def pitched_inward(deg):
        a = np.deg2rad(deg)
        return {"normal": [0.0, float(-sign), 0.0], "fingers": [float(np.cos(a)), 0.0, float(-np.sin(a))]}

    if family == "rd_v4_subpelvis_drawer":
        # Low crouch with level/slight-pitch torso: deep forward pull -> hover -> sub-pelvis drop-in -> steady lift.
        pz = float(u(0.61, 0.67))
        pitch = 0.0 if rng.random() < 0.65 else float(u(2.0, 8.0))
        y = sign * float(u(0.11, 0.22))
        x_far = float(u(0.41, 0.49))
        x_near = float(u(0.16, 0.25))
        z_handle = float(u(0.65, 0.72))
        z_sub = float(np.clip(pz - u(0.01, 0.05), 0.57, 0.64))
        ori_pull = palm_down_tilted(u(5.0, 24.0)) if rng.random() < 0.6 else pitched_inward(u(10.0, 32.0))
        ori_drop = palm_down_tilted(u(4.0, 20.0))
        seg1 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.15, 0.25)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, pitch, 0.0],
            "hands": {
                side: multi_reach([[x_far, y, z_handle], [x_near, y, z_handle]], ori=ori_pull, grip="power"),
                other: {"home": True},
            },
        }
        seg2 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.20, 0.35)),
            "pelvis_z": pz,
            "torso_rpy_deg": [0.0, pitch, 0.0],
            "hands": {
                side: multi_reach([[x_far, y, float(u(0.74, 0.80))], [x_far, y, z_sub]], ori=ori_drop, grip="power"),
                other: {"home": True},
            },
        }
        seg3 = {
            "duration_s": float(u(0.9, 1.4)),
            "wait_s": float(u(0.25, 0.45)),
            "pelvis_z": float(u(0.73, 0.76)),
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "hands": {
                side: reach(u(0.26, 0.36), sign * u(0.14, 0.22), u(0.88, 0.96), ori=ori_drop, grip="power"),
                other: {"home": True},
            },
        }
        return [seg1, seg2, seg3]

    if family == "rd_v4_high_far_scan":
        # High far-forward near-midline single-arm lateral sweep + wrist pitch/tilt hold.
        pz = float(u(0.72, 0.76))
        yaw_t = -sign * float(u(0.0, 10.0)) if rng.random() < 0.5 else 0.0
        x1 = float(u(0.40, 0.49))
        x2 = float(u(0.42, 0.52))
        y1 = sign * float(u(0.04, 0.22))
        y2 = sign * float(u(0.00, 0.18))
        z1 = float(u(1.03, 1.15))
        z2 = float(np.clip(z1 + u(-0.04, 0.04), 1.03, 1.16))
        ori1 = pitched_inward(u(8.0, 32.0)) if rng.random() < 0.55 else palm_down_tilted(u(2.0, 22.0))
        ori2 = pitched_inward(u(12.0, 38.0)) if rng.random() < 0.55 else palm_down_tilted(u(5.0, 28.0))
        return [
            {
                "duration_s": float(u(0.9, 1.4)),
                "wait_s": float(u(0.15, 0.25)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, float(u(0.0, 6.0)), yaw_t],
                "hands": {side: reach(x1, y1, z1, ori=ori1, grip="power"), other: {"home": True}},
            },
            {
                "duration_s": float(u(0.8, 1.3)),
                "wait_s": float(u(0.20, 0.35)),
                "pelvis_z": pz,
                "torso_rpy_deg": [0.0, float(u(0.0, 6.0)), yaw_t],
                "hands": {side: reach(x2, y2, z2, ori=ori2, grip="power"), other: {"home": True}},
            },
        ]

    if family == "rd_v4_deep_bimanual_place":
        # Bimanual carry -> deep forward placement (x=0.42-0.50m) -> clean vertical lift + backward open-grip retract.
        pz_carry = float(u(0.74, 0.76))
        hy = float(u(0.15, 0.21))
        hx_c, hz_c = float(u(0.30, 0.37)), float(u(0.15, 0.25))
        ori_bi = "inward" if rng.random() < 0.65 else palm_down_tilted(u(0.0, 14.0))
        carry = {
            "left": reach(hx_c, hy, hz_c, ori=ori_bi, frame="pelvis", grip="power"),
            "right": reach(hx_c, -hy, hz_c, ori=ori_bi, frame="pelvis", grip="power"),
        }
        dist = float(u(0.20, 0.70))
        ang = float(u(-0.9, 0.9))
        tx, ty = dist * math.cos(ang), dist * math.sin(ang)
        turn = float(u(-45.0, 45.0))
        seg1 = {
            "duration_s": float(np.clip(dist / u(0.22, 0.34) + abs(turn) / 85.0, 1.4, 3.4)),
            "wait_s": float(u(0.15, 0.30)),
            "pelvis_z": pz_carry,
            "torso_rpy_deg": [0.0, 0.0, 0.0],
            "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
            "hands": carry,
        }
        pz_place = float(u(0.68, 0.74))
        pitch_place = float(u(4.0, 12.0))
        hx_p, hz_p = float(u(0.42, 0.50)), float(u(0.79, 0.89))
        seg2 = {
            "duration_s": float(u(1.0, 1.5)),
            "wait_s": float(u(0.25, 0.45)),
            "pelvis_z": pz_place,
            "torso_rpy_deg": [0.0, pitch_place, 0.0],
            "hands": {
                "left": reach(hx_p, hy, hz_p, ori=ori_bi, grip="power"),
                "right": reach(hx_p, -hy, hz_p, ori=ori_bi, grip="power"),
            },
        }
        seg3 = {
            "duration_s": float(u(0.8, 1.3)),
            "wait_s": float(u(0.25, 0.45)),
            "pelvis_z": float(min(0.76, pz_place + 0.03)),
            "torso_rpy_deg": [0.0, float(max(0.0, pitch_place - 5.0)), 0.0],
            "hands": {
                "left": multi_reach([[hx_p, hy + 0.01, min(1.04, hz_p + 0.12)], [hx_p - 0.09, hy + 0.02, min(1.04, hz_p + 0.14)]], ori=ori_bi, grip="open"),
                "right": multi_reach([[hx_p, -(hy + 0.01), min(1.04, hz_p + 0.12)], [hx_p - 0.09, -(hy + 0.02), min(1.04, hz_p + 0.14)]], ori=ori_bi, grip="open"),
            },
        }
        return [seg1, seg2, seg3]

    assert family == "rd_v4_bend_stop_precision"
    # Curved walk + large turn -> crisp stop -> world-frame precision wrist reach + steady hold.
    dist = float(u(0.40, 1.00))
    ang = float(u(-0.70, 0.70))
    tx, ty = dist * math.cos(ang), dist * math.sin(ang)
    turn_mag = float(u(40.0, 115.0))
    turn = turn_mag if rng.random() < 0.5 else -turn_mag
    seg1 = {
        "duration_s": float(np.clip(dist / u(0.24, 0.36) + abs(turn) / 75.0, 1.6, 3.8)),
        "wait_s": float(u(0.25, 0.45)),
        "pelvis_z": float(u(0.74, 0.78)),
        "base_move": {"target_xy": [tx, ty], "turn_deg": turn},
    }
    rx, ry, rz = float(u(0.34, 0.46)), sign * float(u(0.12, 0.25)), float(u(0.78, 1.06))
    ori = "inward" if rng.random() < 0.5 else pitched_inward(u(10.0, 40.0))
    seg2 = {
        "duration_s": float(u(0.9, 1.4)),
        "wait_s": float(u(0.25, 0.45)),
        "pelvis_z": float(u(0.74, 0.78)),
        "hands": {side: reach(rx, ry, rz, ori=ori), other: {"home": True}},
    }
    return [seg1, seg2]


def sample_commands(family, rng):
    u = rng.uniform
    side = rng.choice(["left", "right"]).item()
    sign = 1 if side == "left" else -1

    if family in TARGETED_FAMILIES:
        return _sample_targeted(family, rng, side, sign)
    if family in ROUTE_B_FAMILIES:
        return _sample_route_b(family, rng, side, sign)
    if family in ROUTE_D_FAMILIES:
        return _sample_route_d(family, rng, side, sign)
    if family in ROUTE_D_V3_FAMILIES:
        return _sample_route_d_v3(family, rng, side, sign)
    if family in ROUTE_D_V4_FAMILIES:
        return _sample_route_d_v4(family, rng, side, sign)
    if family == "rd_v5_cancel_step":
        # Both segments are sampled before the interruption, in their own local frames.
        walk, = _sample_route_b("rb_walk_stop_turn", rng, side, sign)
        _, next_move = _sample_route_b("rb_interrupt_wait_resume", rng, side, sign)
        return [walk, next_move]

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


def hand_spec(hand_profile):
    if hand_profile == "virtual_palm":
        return get_hand_spec(ROBOT, "dex3_1")
    if hand_profile == "web_pocket":
        from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST

        pocket = DEX3_GRASP_POCKET_IN_WRIST["left"]
        return {"palm_offset_m": pocket["pos"], "palm_quat_wxyz": pocket["quat"]}
    raise ValueError(f"Unknown hand profile {hand_profile!r}")


def _cancel_target(last, command):
    """Offline equivalent of WebSimSession._hold_cancelled_step, before rate limits."""
    pose = last.copy()
    feet = pose[4:]
    shift = 0.5 * (feet[:, :2].mean(axis=0) - pose[0, :2])
    pose[:2, :2] += shift
    for idx, side in enumerate(("left", "right"), 2):
        hand = command.get("hands", {}).get(side, {})
        if not hand.get("waypoints") or hand.get("frame", "O") != "O":
            pose[idx, :2] += shift
    high = feet[np.argmax(feet[:, 2])]
    floor = feet[:, 2].min()
    if high[2] > floor + 0.001:
        high[2] = floor
        high[3:] = quat_from_yaw(yaw_from_quat_wxyz(high[3:]))
    return pose


def _cancel_settle(last, target, pause):
    """Constrain the transition to the B2 governor's 50 Hz speed limits."""
    from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig

    cfg = GovernorConfig(max_lin_vel_mps=2.5, max_ang_vel_radps=8.0, walking_forward_kp=3.0)
    governor = AgentCommandGovernor(cfg)
    target = target.copy()
    flip = (last[:, 3:] * target[:, 3:]).sum(-1) < 0
    target[flip, 3:] *= -1
    held = np.repeat(target[None], pause, axis=0)
    prev = last
    for i in range(pause):
        limited = governor._rate_limit_pair(prev, target, cfg.control_dt)
        if np.allclose(limited[:, :3], target[:, :3], rtol=0, atol=1e-7) and np.allclose(
            limited[:, 3:], target[:, 3:], rtol=0, atol=1e-6
        ):
            break
        held[i] = prev = limited
    else:
        raise Reject("no supported hold")
    return held


def compile_task(family, commands, rng, hand_profile="virtual_palm", *, cancel_info=None):
    compiler = OnlineSparse5Compiler()
    hands = hand_spec(hand_profile)
    start = OnlineStartState.from_nominal(ROBOT, hand_spec=hands, yaw_w=rng.uniform(-np.pi, np.pi))
    parts = []
    for i, cmd in enumerate(commands):
        traj = compiler.compile(start, cmd)
        raw = np.concatenate((traj.sparse5_pos_W, traj.sparse5_quat_W), axis=-1)
        if family == "rd_v5_cancel_step" and i == 0:
            # Stop during travel, including single support. Previous pause families
            # always ended the entire walk before inserting a stationary interval.
            speed = np.linalg.norm(np.diff(raw[:, 0, :2], axis=0), axis=1) * FPS
            moving = np.flatnonzero(speed >= 0.20) + 1
            moving = moving[(moving >= 12) & (moving + 10 < len(raw))]
            if not len(moving):
                raise Reject("no moving interruption")
            cut = int(rng.choice(moving))
            hold_pose = _cancel_target(raw[cut], cmd)
            pause = int(rng.integers(2 * FPS, 6 * FPS + 1))
            settle = _cancel_settle(raw[cut], hold_pose, pause)
            parts.extend((raw[:cut + 1], settle))
            hold_pose = settle[-1]
            start = OnlineStartState.from_world(ROBOT, hold_pose[:, :3], hold_pose[:, 3:], hand_spec=hands)
            if cancel_info is not None:
                cancel_info.update(cut_frame=cut, idle_frames=pause, speed_mps=float(speed[cut - 1]),
                                   swing_height_m=float(np.ptp(raw[cut, 4:, 2])))
            continue
        parts.append(raw[int(i > 0) :])
        if i + 1 < len(commands):
            if family == "resume":
                parts.append(np.repeat(raw[-1:], 3 * FPS, axis=0))
            elif family == "crouch_resume_fast":
                pause = int(rng.integers(4 * FPS, 6 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family == "rb_crouch_hold_resume":
                pause = int(rng.integers(4 * FPS, 8 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family == "rb_interrupt_wait_resume":
                pause = int(rng.integers(3 * FPS, 6 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family in ("rd_long_crouch_rise", "rd_v3_long_crouch_rise"):
                pause = int(rng.integers(10 * FPS, 18 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family in ("rd_interrupt_trim_reach", "rd_v3_crouch_level_reach", "rd_v3_cotilt_reach_release", "rd_v4_subpelvis_drawer"):
                pause = int(rng.integers(2 * FPS, 4 * FPS + 1)) if i == 0 else int(rng.integers(1 * FPS, 2 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family in ("rd_turn_stop_reach", "rd_v3_turn_stop_reach", "rd_v3_extended_wrist_ori", "rd_v4_high_far_scan", "rd_v4_bend_stop_precision"):
                pause = int(rng.integers(1 * FPS, 3 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            elif family in ("rd_bimanual_carry_place", "rd_v3_bimanual_cotilt_place", "rd_v4_deep_bimanual_place"):
                pause = int(rng.integers(1 * FPS, 2 * FPS + 1))
                parts.append(np.repeat(raw[-1:], pause, axis=0))
            start = OnlineStartState.from_world(ROBOT, raw[-1, :, :3], raw[-1, :, 3:], hand_spec=hands)
    if family == "resume":
        hold = 2 * FPS
    else:
        lo, hi = {
            "crouch_resume_fast": (2, 3),
            "long_sidestep": (2, 4),
            "rb_walk_stop_turn": (3, 5),
            "rb_crouch_hold_resume": (2, 4),
            "rb_interrupt_wait_resume": (3, 5),
            "rb_fine_reach_long_hold": (6, 12),
            "rb_sidestep_carry": (3, 5),
            "rd_turn_stop_reach": (3, 5),
            "rd_long_crouch_rise": (2, 4),
            "rd_interrupt_trim_reach": (3, 5),
            "rd_bimanual_carry_place": (2, 4),
            "rd_stationary_manip_hold": (8, 14),
            "rd_v3_crouch_level_reach": (4, 8),
            "rd_v3_cotilt_reach_release": (4, 8),
            "rd_v3_bimanual_cotilt_place": (3, 6),
            "rd_v3_extended_wrist_ori": (4, 8),
            "rd_v3_long_crouch_rise": (2, 4),
            "rd_v3_turn_stop_reach": (3, 5),
            "rd_v4_subpelvis_drawer": (4, 7),
            "rd_v4_high_far_scan": (3, 5),
            "rd_v4_deep_bimanual_place": (3, 5),
            "rd_v4_bend_stop_precision": (4, 6),
        }.get(family, (3, 6))
        hold = int(rng.integers(lo * FPS, hi * FPS + 1))
    out = np.concatenate(parts).astype(np.float32)
    if family in CO_TILT_FAMILIES or (family == "rd_v3_long_crouch_rise" and rng.random() < 0.5):
        # Mirror WBP v3.2 pelvis_rpy_from_torso=True: co-tilt pelvis quaternion with torso quaternion
        # and keep torso_pos at nominal offset rotated by co-tilted pelvis.
        nom_s = OnlineStartState.from_nominal(ROBOT, hand_spec=hands, yaw_w=0.0)
        torso_rel_nom = (nom_s.sparse5_pos_W[1] - nom_s.sparse5_pos_W[0]).astype(np.float64)
        q_cotilt = out[:, 1, 3:7].astype(np.float64)
        out[:, 0, 3:7] = q_cotilt.astype(np.float32)
        rot_t = Rotation.from_quat(q_cotilt, scalar_first=True)
        out[:, 1, :3] = (out[:, 0, :3].astype(np.float64) + rot_t.apply(torso_rel_nom)).astype(np.float32)
    return out, hold


def solve(task, *, crouch_blend=False, co_tilt=False):
    """Warm-started soft-limit DLS. Each rotation residual and its Jacobian are in the world frame."""
    m, kp, spec = model()
    d = mj.MjData(m)
    q_def = np.asarray(spec.default_joint_pos_list(), dtype=float)
    d.qpos[:] = np.r_[task[0, 0], q_def]
    lo, hi = m.jnt_range[1:].T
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
            1.3 if co_tilt else 0.3, 1.3 if co_tilt else 0.3, 1.3 if co_tilt else 0.3,  # pelvis ori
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
    w_crouch[:12] = [0.08, 0.08, 4.0, 1.2 if co_tilt else 0.15, 1.2 if co_tilt else 0.15, 1.2 if co_tilt else 0.3, 0, 0, 0, 1.5, 1.5, 1.5]
    w_crouch[24:36] = [8, 8, 16, 6, 6, 4] * 2
    w_crouch[36:] = [2.2, 2.2, 0]
    damping = np.eye(m.nv) * 0.03**2
    wrist_j_idx = [i for i, n in enumerate(spec.joint_names) if "wrist" in n]
    posture_w = np.zeros(m.nv)
    for idx in wrist_j_idx:
        posture_w[6 + idx] = 0.06
    posture_diag = np.diag(posture_w)
    geoms = np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    assert np.isin(m.geom_type[geoms], (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_SPHERE)).all()
    radii, half = m.geom_size[geoms, :2].T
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
            A = weights[:, None] * jac
            rhs = A.T @ (weights * error)
            rhs[6:] += posture_w[6:] * (q_def - d.qpos[7:])
            delta = np.linalg.solve(A.T @ A + damping + posture_diag, rhs)
            mj.mj_integratePos(m, d.qpos, delta, min(1.0, 0.14 / max(1e-8, np.abs(delta).max())))
            d.qpos[7:] = np.clip(d.qpos[7:], soft_lo, soft_hi)
            if np.max(np.abs(delta)) < 1e-4:
                break
        if not np.isfinite(d.qpos).all() or (d.qpos[7:] < lo).any() or (d.qpos[7:] > hi).any():
            raise Reject("joint limit")
        mj.mj_fwdPosition(m, d)
        floor = d.geom_xpos[geoms, 2] - radii - half * np.abs(d.geom_xmat[geoms, 8])
        if floor.min() < -0.008:
            raise Reject("ground penetration")
        if d.ncon and d.contact.dist.min() < -0.005:
            raise Reject("self collision")
        residual = np.linalg.norm(d.xpos[kp[2:]] - target[2:, :3], axis=-1)
        peak = np.maximum(peak, residual.reshape(2, 2).max(1))
        if peak[0] > 0.045 or peak[1] > 0.025:
            raise Reject("wrist residual" if peak[0] > 0.045 else "ankle residual")
        wrist_ori_deg = float(np.degrees(quat_angle_rad(target[2:4, 3:], d.xquat[kp[2:4]])).max())
        if wrist_ori_deg > 6.0:
            raise Reject("wrist ori residual")
        if abs(float(d.xpos[kp[0], 2] - target[0, 2])) > 0.025:
            raise Reject("pelvis_z residual")
        qpos[t] = d.qpos
    v = velocities(qpos, FPS)
    v[stationary] = 0
    v[-1] = 0
    return qpos, v, peak


def build_one(job):
    args, i, entry = job
    rejected = Counter()
    if entry is not None:
        try:
            arrays, info = append_tail(entry, np.random.default_rng(args.seed + i), args)
        except Reject as e:
            return None, Counter([str(e)])
        name = f"hold_{i:06}_{Path(entry['path']).stem}"
    else:
        family_set = getattr(args, "family_set", "v5")
        cycle = FAMILY_SETS[family_set]
        family = cycle[i % len(cycle)]
        hand_profile = getattr(args, "hand_profile", "virtual_palm")
        crouch_blend = family_set != "v5"
        seed_base = SEED_BASES[family_set]
        name = f"dual_{i:06}_{family}"
        for attempt in range(24):
            # v4 uses 31-bit seeds plus retry offsets (0, 10007, 20014); each family set gets its own namespace.
            seed = seed_base + (args.seed + i) * 32 + attempt
            rng = np.random.default_rng(seed)
            commands = sample_commands(family, rng)
            try:
                cancel_info = {}
                task, hold = compile_task(family, commands, rng, hand_profile, cancel_info=cancel_info)
                co_tilt = family in CO_TILT_FAMILIES or family == "rd_v3_long_crouch_rise"
                q, v, peak = solve(task, crouch_blend=crouch_blend, co_tilt=co_tilt)
            except (CommandRejectedError, Reject) as e:
                rejected[getattr(e, "reason", str(e))] += 1
                continue
            arrays = pack(q, v, hold)
            arrays["r_task_sparse5"] = np.concatenate((task, np.repeat(task[-1:], hold, axis=0)))
            info = {
                "family": family,
                "hand_profile": hand_profile,
                "format": "s0_npz",
                "seed": seed,
                "commands": commands,
                "subset": "agent_synth",
                "hold_frames": hold,
                "max_wrist_m": float(peak[0]),
                "max_ankle_m": float(peak[1]),
            }
            if cancel_info:
                info["cancel"] = cancel_info
            break
        else:
            return None, rejected
    out = args.out_dir / (name + ".npz")
    with out.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=str(out), name=name, frames=len(arrays["qpos"]), **info), rejected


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


def build_cancel_preview(manifest, output):
    """Recover the plan available *before* each interruption, never its continuation after cancel."""
    blob = manifest.read_bytes()
    source = json.loads(blob)
    if source.get("split") != "train" or any(c.get("split", "train") != "train" for c in source["clips"]):
        raise ValueError("preview requires a training manifest")
    clips = [c for c in source["clips"] if c.get("family") == "rd_v5_cancel_step"]
    if not clips:
        raise ValueError("no cancel clips")
    plans = []
    compiler = OnlineSparse5Compiler()
    for clip in clips:
        if clip.get("subset") != "agent_synth" or clip.get("format") != "s0_npz":
            raise ValueError("cancel previews require procedural clips")
        rng = np.random.default_rng(clip["seed"])
        commands = sample_commands(clip["family"], rng)
        start = OnlineStartState.from_nominal(
            ROBOT, hand_spec=hand_spec(clip["hand_profile"]), yaw_w=rng.uniform(-np.pi, np.pi)
        )
        walk = compiler.compile(start, commands[0])
        raw = np.concatenate((walk.sparse5_pos_W, walk.sparse5_quat_W), axis=-1).astype(np.float32)
        cut = clip["cancel"]["cut_frame"]
        with np.load(clip["path"], allow_pickle=False) as data:
            original = data["r_task_sparse5"][:cut + 1]
        if cut + 10 >= len(raw) or not np.allclose(original, raw[:cut + 1], rtol=0, atol=1e-6):
            raise ValueError(f"{clip['name']}: pre-cancel path differs")
        plans.append(raw[cut + 1:cut + 11])
    with output.open("xb") as stream:
        np.savez(stream, manifest_sha256=hashlib.sha256(blob).hexdigest(), names=[c["name"] for c in clips],
                 cuts=[c["cancel"]["cut_frame"] for c in clips],
                 pauses=[c["cancel"]["idle_frames"] for c in clips], plans=np.stack(plans))
    print(f"Verified original walking plans for {len(clips)} interruptions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="mode")
    preview = sub.add_parser("build-cancel-preview")
    preview.add_argument("--manifest", type=Path, required=True)
    preview.add_argument("--out", type=Path, required=True)
    tails = sub.add_parser("append-tails")
    tails.add_argument("--manifest", type=Path, required=True)
    tails.add_argument("--tail-min-s", type=float, default=3.0)
    tails.add_argument("--tail-max-s", type=float, default=8.0)
    dual = sub.add_parser("build-dual-ref")
    dual.add_argument("--num-clips", type=int, default=1500)
    dual.add_argument("--hand-profile", choices=("virtual_palm", "web_pocket"), default="virtual_palm")
    dual.add_argument("--family-set", choices=tuple(FAMILY_SETS), default="v5")
    for cmd, seed in ((tails, 42), (dual, 10000)):
        cmd.add_argument("--out-dir", type=Path, required=True)
        cmd.add_argument("--out-manifest", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=seed)
        cmd.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "build-cancel-preview":
        build_cancel_preview(args.manifest, args.out)
        return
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
        entries = [None] * args.num_clips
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
                clips.append(row)
    stats = {
        "mode": args.mode,
        "seed": args.seed,
        "requested": len(entries),
        "accepted": len(clips),
        "rejected_attempts": rejected,
        "frames": sum(c["frames"] for c in clips),
        "families": Counter(c.get("family", "tail") for c in clips),
    }
    if args.mode == "build-dual-ref":
        stats.update(hand_profile=args.hand_profile, family_set=args.family_set, **coverage_stats(clips))
    summary.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))
    if not clips:
        raise SystemExit("No clips passed the filters")
    manifest = {"version": 1, "robot": ROBOT, "split": "train", "clips": clips}
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.mode == "build-dual-ref" and len(clips) < len(entries):
        raise SystemExit("Some families exhausted the retry budget. See summary.")


if __name__ == "__main__":
    main()
