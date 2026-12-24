"""Headless CPU MuJoCo sim2sim evaluator (500 Hz physics / 50 Hz control).

Supports:
  - Fixed Coulomb friction [1.0, 0.005, 0.0001]
  - Open-chain training MJCF (default) OR closed-chain eval MJCF (--closed-chain, e.g. AgiBot A3)
  - Three command modes:
      --mode npz   : packed motion clip playback
      --mode zmq   : live Agent ZMQ stream via s0_bridge.agent_api
      --mode tier1 : automated SparseToBody Tier-1 showcase suite

Usage:
    s0-eval-sim2sim --robot agibot_a3 --policy deploy/policy.yaml --mode tier1
    s0-eval-sim2sim --robot agibot_a3 --closed-chain --pd-only --mode tier1
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from s0_assets.hands import HandSpec, apply_hand_inertia, compute_virtual_palm_pose
from s0_assets.registry import S0RobotSpec, get_robot_spec
from s0_bridge.agent_api.governor import AgentCommandGovernor
from s0_bridge.agent_api.schema import AgentFeedback
from s0_bridge.runtime.math_utils import quat_normalize, quat_slerp, tilt_angle_rad
from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_bridge.sim2sim.control import JointControl, add_control_args, control_options, install_motors
from s0_bridge.sim2sim.suite_tier1 import run_tier1_suite

GROUND_FRICTION = (1.0, 0.005, 0.0001)
PHYSICS_HZ = 500.0
CONTROL_HZ = 50.0


@dataclass
class _ParallelChain:
    """2-DoF closed-chain serial <-> motor mapping via MuJoCo rod equality constraints."""

    name: str
    serial_dof_ids: tuple[int, int]
    serial_joint_indices: tuple[int, int]  # indices into spec.joint_names
    motor_dof_ids: tuple[int, int]
    motor_act_ids: tuple[int, int]
    eq_ids: tuple[int, int]


def _build_eval_model(spec: S0RobotSpec, *, closed_chain: bool = False, neck_mode: str = "neutral_pd") -> mujoco.MjModel:
    if closed_chain:
        if spec.eval_mjcf_path is None:
            raise ValueError(f"[{spec.name}] No eval_mjcf defined in robot.yaml for --closed-chain")
        mjcf_path = spec.eval_mjcf_path
    else:
        mjcf_path = spec.mjcf_path

    mspec = mujoco.MjSpec.from_file(str(mjcf_path))
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in mspec.worldbody.geoms)
    if not has_plane:
        g = mspec.worldbody.add_geom()
        g.name = "s0_ground"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50.0, 50.0, 0.1]
        g.contype = 1
        g.conaffinity = 1
        g.friction = list(GROUND_FRICTION)
    else:
        for g in mspec.worldbody.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                g.friction = list(GROUND_FRICTION)

    if not closed_chain:
        install_motors(mspec, spec, neck_mode)

    model = mspec.compile()
    model.opt.timestep = 1.0 / PHYSICS_HZ
    # Enforce fixed Coulomb friction on ground plane(s)
    for gid in range(model.ngeom):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_friction[gid] = np.array(GROUND_FRICTION, dtype=np.float64)
    return model


def _detect_parallel_chains(model: mujoco.MjModel, spec: S0RobotSpec) -> list[_ParallelChain]:
    """Auto-detect AgiBot A3 parallel ankle / waist mechanisms in eval_closed_chain.xml."""
    jname_to_spec = {n: i for i, n in enumerate(spec.joint_names)}
    candidates = [
        (
            "left_ankle",
            ("left_ankle_pitch_joint", "left_ankle_roll_joint"),
            ("left_ankle_motor_up_joint", "left_ankle_motor_down_joint"),
            ("left_ankle_long_loop", "left_ankle_short_loop"),
        ),
        (
            "right_ankle",
            ("right_ankle_pitch_joint", "right_ankle_roll_joint"),
            ("right_ankle_motor_up_joint", "right_ankle_motor_down_joint"),
            ("right_ankle_long_loop", "right_ankle_short_loop"),
        ),
        (
            "waist",
            ("waist_roll_joint", "waist_pitch_joint"),
            ("left_waist_motor_joint", "right_waist_motor_joint"),
            ("left_waist_loop", "right_waist_loop"),
        ),
    ]
    chains: list[_ParallelChain] = []
    for name, s_names, m_names, eq_names in candidates:
        s_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in s_names]
        m_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in m_names]
        eq_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, n) for n in eq_names]
        if min(s_jids + m_jids + eq_ids) < 0:
            continue
        # Match actuators driving motor joints
        m_aids: list[int] = []
        for m_jid in m_jids:
            aid = next((a for a in range(model.nu) if model.actuator_trnid[a, 0] == m_jid), -1)
            m_aids.append(aid)
        if min(m_aids) < 0:
            continue
        chains.append(
            _ParallelChain(
                name=name,
                serial_dof_ids=(int(model.jnt_dofadr[s_jids[0]]), int(model.jnt_dofadr[s_jids[1]])),
                serial_joint_indices=(jname_to_spec[s_names[0]], jname_to_spec[s_names[1]]),
                motor_dof_ids=(int(model.jnt_dofadr[m_jids[0]]), int(model.jnt_dofadr[m_jids[1]])),
                motor_act_ids=(m_aids[0], m_aids[1]),
                eq_ids=(eq_ids[0], eq_ids[1]),
            )
        )
    return chains


def _closed_chain_serial_to_motor_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    chain: _ParallelChain,
    tau_serial: np.ndarray,
    jac1: np.ndarray,
    jac2: np.ndarray,
) -> np.ndarray:
    """Compute motor torques from serial joint torques via exact rod-constraint virtual work.

    For each connecting rod ``e`` between crank ball-joint (origin of ``body1``) and ``body2`` anchor:
        u^T (J_attach - J_rod_base) dq = 0  ==>  A dq_s = B dq_m  ==>  tau_m = (A^{-1} B)^T tau_s.
    """
    A = np.zeros((2, 2), dtype=np.float64)
    B = np.zeros((2, 2), dtype=np.float64)
    sd0, sd1 = chain.serial_dof_ids
    md0, md1 = chain.motor_dof_ids

    for row, eq_id in enumerate(chain.eq_ids):
        b1 = int(model.eq_obj1id[eq_id])
        b2 = int(model.eq_obj2id[eq_id])
        p_base = data.xpos[b1]
        a1 = model.eq_data[eq_id, 0:3]
        p_attach = data.xpos[b1] + data.xmat[b1].reshape(3, 3) @ a1
        vec = p_attach - p_base
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            return np.zeros(2, dtype=np.float64)
        u = vec / dist

        # Point Jacobian on crank (parent of rod body) and on output serial body (b2)
        crank_body = int(model.body_parentid[b1])
        mujoco.mj_jac(model, data, jac1, None, p_base, crank_body)
        mujoco.mj_jac(model, data, jac2, None, p_attach, b2)
        dg_dq = u @ (jac2 - jac1)  # (nv,)

        A[row, 0] = dg_dq[sd0]
        A[row, 1] = dg_dq[sd1]
        B[row, 0] = -dg_dq[md0]
        B[row, 1] = -dg_dq[md1]

    det = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    if abs(det) < 1e-7:
        return np.zeros(2, dtype=np.float64)
    J_ms = np.linalg.solve(A, B)  # dq_s = J_ms @ dq_m
    return J_ms.T @ tau_serial


def _resample_kp(kp: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-3 or kp.shape[0] <= 1:
        return kp.astype(np.float32)
    T_src = kp.shape[0]
    dur = (T_src - 1) / float(src_fps)
    n = max(1, int(np.floor(dur * dst_fps)) + 1)
    t = np.arange(n, dtype=np.float32) * (float(src_fps) / float(dst_fps))
    i0 = np.clip(np.floor(t).astype(np.int64), 0, T_src - 2)
    a = np.clip(t - i0.astype(np.float32), 0.0, 1.0)
    pos = kp[i0, :, :3] * (1.0 - a[:, None, None]) + kp[i0 + 1, :, :3] * a[:, None, None]
    quat = quat_slerp(kp[i0, :, 3:7], kp[i0 + 1, :, 3:7], a[:, None])
    return np.concatenate([pos, quat], axis=-1).astype(np.float32)


def _decode_str_list(arr: Any) -> list[str]:
    out: list[str] = []
    for x in np.asarray(arr).tolist():
        if isinstance(x, (bytes, bytearray, np.bytes_)):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def load_sparse5_motion_npz(
    npz_path: str | Path,
    spec: S0RobotSpec,
    *,
    target_fps: float = CONTROL_HZ,
) -> np.ndarray:
    """Load a packed motion ``.npz`` and return ``(T, 6, 7)`` world sparse5 keypoints at ``target_fps``."""
    d = np.load(str(npz_path), allow_pickle=True)
    fps = float(d["fps"].reshape(-1)[0]) if "fps" in d else target_fps

    if "sparse5_kp" in d or "ref_kp" in d:
        key = "sparse5_kp" if "sparse5_kp" in d else "ref_kp"
        kp = np.asarray(d[key], dtype=np.float32)
        if kp.ndim == 2 and kp.shape[1] == 42:
            kp = kp.reshape(-1, 6, 7)
        return _resample_kp(kp, fps, target_fps)

    if "body_pos_w" in d and "body_quat_w" in d:
        bp = np.asarray(d["body_pos_w"], dtype=np.float32)
        bq = np.asarray(d["body_quat_w"], dtype=np.float32)
        if "body_names" in d:
            names = _decode_str_list(d["body_names"])
            if all(b in names for b in spec.sparse5_bodies):
                idx = [names.index(b) for b in spec.sparse5_bodies]
                kp = np.concatenate([bp[:, idx, :], bq[:, idx, :]], axis=-1)
                return _resample_kp(kp, fps, target_fps)
        if bp.shape[1] == len(spec.tracked_bodies):
            idx = [spec.tracked_bodies.index(b) for b in spec.sparse5_bodies]
            kp = np.concatenate([bp[:, idx, :], bq[:, idx, :]], axis=-1)
            return _resample_kp(kp, fps, target_fps)
        if bp.shape[1] == 6:
            kp = np.concatenate([bp, bq], axis=-1)
            return _resample_kp(kp, fps, target_fps)

    # Fallback: compute sparse5 keypoints via MuJoCo FK from root pose + joint_pos
    if "joint_pos" not in d:
        raise KeyError(f"Unsupported npz format in {npz_path}; keys={list(d.keys())}")
    q_traj = np.asarray(d["joint_pos"], dtype=np.float64)
    if "joint_names" in d:
        src_names = _decode_str_list(d["joint_names"])
        if len(src_names) != q_traj.shape[1]:
            raise ValueError(
                f"joint_names length ({len(src_names)}) != joint_pos width ({q_traj.shape[1]}) in {npz_path}"
            )
        req_set = set(spec.joint_names)
        seen_req: set[str] = set()
        dup_req: set[str] = set()
        for jn in src_names:
            if jn in req_set:
                if jn in seen_req:
                    dup_req.add(jn)
                seen_req.add(jn)
        if dup_req:
            raise ValueError(f"[{spec.name}] Duplicate required joint_names in {npz_path}: {sorted(dup_req)}")
        missing = [j for j in spec.joint_names if j not in src_names]
        if missing:
            raise KeyError(f"[{spec.name}] Missing required joints in {npz_path}: {missing}")
        col_idx = [src_names.index(j) for j in spec.joint_names]
        q_traj = q_traj[:, col_idx]
    elif q_traj.shape[1] != spec.num_joints:
        raise ValueError(
            f"[{spec.name}] Ambiguous unnamed joint_pos width {q_traj.shape[1]} != {spec.num_joints} in {npz_path}; "
            "save joint_names to map extra/reordered joints safely."
        )
    if "root_pos" in d and "root_quat" in d:
        root_p = np.asarray(d["root_pos"], dtype=np.float64)
        root_q = np.asarray(d["root_quat"], dtype=np.float64)
    elif "body_pos_w" in d and "body_quat_w" in d:
        root_p = np.asarray(d["body_pos_w"][:, 0], dtype=np.float64)
        root_q = np.asarray(d["body_quat_w"][:, 0], dtype=np.float64)
    else:
        raise KeyError(f"Missing root pose in {npz_path}; keys={list(d.keys())}")

    m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    data = mujoco.MjData(m)
    qpos_adrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in spec.joint_names]
    kp_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.sparse5_bodies]
    T = q_traj.shape[0]
    kp = np.zeros((T, 6, 7), dtype=np.float32)
    for t in range(T):
        data.qpos[0:3] = root_p[t]
        data.qpos[3:7] = root_q[t]
        for j_i, adr in enumerate(qpos_adrs):
            data.qpos[adr] = q_traj[t, j_i]
        mujoco.mj_kinematics(m, data)
        for k_i, bid in enumerate(kp_bids):
            kp[t, k_i, :3] = data.xpos[bid]
            kp[t, k_i, 3:7] = data.xquat[bid]
    return _resample_kp(kp, fps, target_fps)


class Sim2SimEvaluator(JointControl):
    """Headless CPU MuJoCo evaluator (500 Hz physics, 50 Hz control, fixed Coulomb friction)."""

    def __init__(
        self,
        spec: S0RobotSpec,
        *,
        closed_chain: bool = False,
        control_freq_hz: float = CONTROL_HZ,
        physics_freq_hz: float = PHYSICS_HZ,
        hand_spec: HandSpec | None = None,
        object_payload_kg: float = 0.0,
        pd_source: str = "policy",
        effort_source: str = "policy",
        neck_mode: str = "neutral_pd",
        allow_cross_robot: bool = False,
    ) -> None:
        self.spec = spec
        self._localization = None
        self._loc_ticks = self._fresh_ticks = 0
        self.closed_chain = closed_chain
        self.control_freq_hz = float(control_freq_hz)
        self.physics_freq_hz = float(physics_freq_hz)
        self.decimation = max(1, int(round(self.physics_freq_hz / self.control_freq_hz)))
        self.hand_spec = hand_spec
        self.object_payload_kg = float(object_payload_kg)

        model = _build_eval_model(spec, closed_chain=closed_chain, neck_mode=neck_mode)
        super().__init__(model, spec, neck_mode=neck_mode, pd_source=pd_source,
                         effort_source=effort_source, allow_cross_robot=allow_cross_robot)
        self.model.opt.timestep = 1.0 / self.physics_freq_hz
        self.data = mujoco.MjData(self.model)
        self._base_inertia_snapshot: dict[str, np.ndarray] = {
            "body_mass": self.model.body_mass.copy(),
            "body_ipos": self.model.body_ipos.copy(),
            "body_inertia": self.model.body_inertia.copy(),
            "body_iquat": self.model.body_iquat.copy(),
        }
        self.hand_inertia_info: dict[str, Any] | None = None
        if hand_spec is not None:
            self.hand_inertia_info = apply_hand_inertia(
                self.model,
                self.data,
                spec,
                hand_spec,
                object_payload_kg=self.object_payload_kg,
            )

        self.J = spec.num_joints
        self.default_qpos = np.array(spec.default_joint_pos_list(), dtype=np.float32)
        self.j_qposadr = self.model.jnt_qposadr[self.body_ids]
        self.j_dofadr = self.model.jnt_dofadr[self.body_ids]
        self.j_act_id = self.body_act

        # Closed-chain parallel mechanisms & passive neck/head joints (if any)
        self.parallel_chains = _detect_parallel_chains(self.model, spec) if closed_chain else []
        self._jac1 = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jac2 = np.zeros((3, self.model.nv), dtype=np.float64)
        used_acts = {int(a) for a in self.j_act_id if a >= 0}
        used_acts.update(self.aux_direct)
        for ch in self.parallel_chains:
            used_acts.update(ch.motor_act_ids)
        self._extra_hold_acts: list[tuple[int, int, int]] = []
        for aid in range(self.model.nu):
            if aid not in used_acts:
                jid = int(self.model.actuator_trnid[aid, 0])
                self._extra_hold_acts.append((aid, int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid])))

        # Body & geom IDs for sparse5 observation and metrics
        self.sparse5_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.sparse5_bodies]
        self.pelvis_body_id = self.sparse5_bids[0]
        self.wrist_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.wrist_bodies]
        self.foot_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.foot_bodies]
        self.ground_gids = {
            gid for gid in range(self.model.ngeom) if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE
        }
        self.foot_body_sets = [self._subtree_bodies(bid) for bid in self.foot_bids]
        self._action_queue: deque[np.ndarray] = deque()
        self.last_step_blowup: bool = False

    @property
    def effort_limit(self):
        return self.limits

    def control_gains(self, policy):
        if policy is not self.policy:
            self.configure(policy)
        return self.kp, self.kd, self.limits

    def _subtree_bodies(self, root_bid: int) -> set[int]:
        out = {root_bid}
        for b in range(1, self.model.nbody):
            cur = b
            while cur > 0:
                if cur == root_bid:
                    out.add(b)
                    break
                cur = int(self.model.body_parentid[cur])
        return out

    def reset(
        self,
        *,
        root_pos: np.ndarray | None = None,
        root_quat: np.ndarray | None = None,
        joint_pos: np.ndarray | None = None,
    ) -> None:
        self._action_queue.clear()
        self._localization = None
        self.reset_control()
        self.last_step_blowup = False
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = self.spec.init_pos if root_pos is None else np.asarray(root_pos, dtype=np.float64)
        self.data.qpos[3:7] = (
            [1.0, 0.0, 0.0, 0.0] if root_quat is None else quat_normalize(np.asarray(root_quat, dtype=np.float32))
        )
        q_init = self.default_qpos if joint_pos is None else np.asarray(joint_pos, dtype=np.float64)
        for i in range(self.J):
            self.data.qpos[self.j_qposadr[i]] = float(q_init[i])
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._loc_origin_xy = self.data.xpos[self.pelvis_body_id, :2].copy()
        if self.closed_chain and self.model.neq > 0:
            # Project parallel closed-chain auxiliary DOFs (motor shafts & pushrods) onto loop-closure
            # constraints at the requested serial pose before the first evaluation tick.
            saved_grav = self.model.opt.gravity.copy()
            root_pose = self.data.qpos[0:7].copy()
            self.model.opt.gravity[:] = 0.0
            try:
                for _ in range(150):
                    self.data.qpos[0:7] = root_pose
                    for i in range(self.J):
                        self.data.qpos[self.j_qposadr[i]] = float(q_init[i])
                    self.data.qvel[:] *= 0.5
                    self.data.qvel[0:6] = 0.0
                    for i in range(self.J):
                        self.data.qvel[self.j_dofadr[i]] = 0.0
                    self.data.ctrl[:] = 0.0
                    mujoco.mj_step(self.model, self.data)
            finally:
                self.model.opt.gravity[:] = saved_grav
            self.data.qpos[0:7] = root_pose
            for i in range(self.J):
                self.data.qpos[self.j_qposadr[i]] = float(q_init[i])
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def get_standing_keypoints(self) -> np.ndarray:
        """Compute standing world-frame sparse5 keypoints ``(6, 7)`` at default pose."""
        self.reset()
        return self.read_sparse5_keypoints()

    def policy_step(self, policy, q, qd, attitude, gyro, ref_win, **kwargs):
        """Drive global policies through the same simulated sensor as WebSimSession."""
        if getattr(policy, "expects_global_loc", False):
            if self._localization is None:
                from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator

                self._localization = build_policy_loc_estimator(self.model, self.sparse5_bids, self.j_qposadr)
            estimator, feed = self._localization
            t = float(self.data.time)
            yaw = float(self.data.qpos[self.aux_q[1]]) if len(self.aux_q) >= 2 else 0.0
            # The legs start at XY zero while delayed packets are still in flight.
            pos = self.data.xpos[self.pelvis_body_id].copy()
            pos[:2] -= self._loc_origin_xy
            packet = feed.step(pos, neck_yaw_rad=yaw, sim_time_s=t)
            loc = estimator.step(q, attitude, ref_win[0, 0, :3], loc_packet=packet, sim_time_s=t)
            self._loc_ticks += 1
            self._fresh_ticks += int(loc[7])
            kwargs["global_loc"] = loc
        return policy.step(q, qd, attitude, gyro, ref_win, input_in_target_order=True, **kwargs)

    def metadata(self):
        out = super().metadata()
        if self._loc_ticks:
            out.update(policy_loc_mode="superodom_nominal", loc_ticks=self._loc_ticks,
                       loc_fresh_ticks=self._fresh_ticks)
        return out

    def read_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.data.qpos[self.j_qposadr].astype(np.float32)
        qd = self.data.qvel[self.j_dofadr].astype(np.float32)
        return q, qd

    def read_root_imu(self) -> tuple[np.ndarray, np.ndarray]:
        quat_wxyz = quat_normalize(self.data.xquat[self.pelvis_body_id].astype(np.float32))
        R = self.data.xmat[self.pelvis_body_id].reshape(3, 3)
        cvel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.pelvis_body_id, cvel, 0)
        angvel_w = cvel[0:3]
        angvel_b = (R.T @ angvel_w).astype(np.float32)
        return quat_wxyz, angvel_b

    def read_sparse5_keypoints(self) -> np.ndarray:
        kp = np.zeros((6, 7), dtype=np.float32)
        for k, bid in enumerate(self.sparse5_bids):
            kp[k, :3] = self.data.xpos[bid]
            kp[k, 3:7] = quat_normalize(self.data.xquat[bid].astype(np.float32))
        return kp

    def read_virtual_palm_poses(self, hand_spec: HandSpec | None = None) -> np.ndarray:
        """Return ``(2, 7)`` float32 world-frame ``[pos, quat_wxyz]`` for left/right virtual palms."""
        hs = self.hand_spec if hand_spec is None else hand_spec
        out = np.zeros((2, 7), dtype=np.float32)
        for idx, (side, wbid) in enumerate(zip(("left", "right"), self.wrist_bids)):
            p, q = compute_virtual_palm_pose(
                self.data.xpos[wbid],
                self.data.xquat[wbid],
                hs,
                side=side,  # type: ignore[arg-type]
            )
            out[idx, :3] = p.astype(np.float32)
            out[idx, 3:7] = q.astype(np.float32)
        return out

    def read_foot_contacts_and_slip(self) -> tuple[tuple[bool, bool], float]:
        in_contact = [False, False]
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in self.ground_gids else (g1 if g2 in self.ground_gids else -1)
            if other < 0:
                continue
            b_other = int(self.model.geom_bodyid[other])
            for fi, bset in enumerate(self.foot_body_sets):
                if b_other in bset:
                    in_contact[fi] = True

        slip_speeds: list[float] = []
        cvel = np.zeros(6, dtype=np.float64)
        for fi, bid in enumerate(self.foot_bids):
            if in_contact[fi]:
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, cvel, 0)
                v_xy = float(np.hypot(cvel[3], cvel[4]))
                slip_speeds.append(v_xy)
        mean_slip = float(np.mean(slip_speeds)) if slip_speeds else 0.0
        return (in_contact[0], in_contact[1]), mean_slip

    def has_self_collision(self, pen_thresh_m: float = 0.005) -> bool:
        """Return True if any non-ground robot-robot contact penetrates deeper than ``pen_thresh_m``."""
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            if float(c.dist) < -pen_thresh_m:
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 not in self.ground_gids and g2 not in self.ground_gids:
                    return True
        return False

    def _apply_pd_and_step(
        self,
        q_target: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        effort_limit: np.ndarray,
        *,
        wrist_payload_kg: float = 0.0,
        disturbance_fn: Callable[[int, mujoco.MjModel, mujoco.MjData], None] | None = None,
        step_idx: int = 0,
        action_delay_substeps: int = 0,
    ) -> float:
        """Run ``decimation`` physics substeps at 500 Hz and return torque saturation ratio."""
        sat_count = 0
        total_act_checks = 0
        payload_force_z = -float(wrist_payload_kg) * 9.81
        delay = max(0, int(action_delay_substeps))
        if delay > 0 and len(self._action_queue) != delay:
            seed_q = self.data.qpos[self.j_qposadr].astype(np.float64, copy=True)
            self._action_queue = deque(seed_q.copy() for _ in range(delay))
        elif delay == 0 and self._action_queue:
            self._action_queue.clear()

        warn_ids = (
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
        )
        warn_before = tuple(int(self.data.warning[w].number) for w in warn_ids)
        self.last_step_blowup = False

        for _ in range(self.decimation):
            self.data.xfrc_applied[:] = 0.0
            if wrist_payload_kg > 0.0:
                for bid in self.wrist_bids:
                    self.data.xfrc_applied[bid, 2] += payload_force_z
            if disturbance_fn is not None:
                disturbance_fn(step_idx, self.model, self.data)

            if delay > 0:
                self._action_queue.append(np.asarray(q_target, dtype=np.float64))
                q_cmd = self._action_queue.popleft()
            else:
                q_cmd = q_target

            q = self.data.qpos[self.j_qposadr]
            qd = self.data.qvel[self.j_dofadr]
            tau_raw = kp * (q_cmd - q) - kd * qd
            tau_clipped = np.clip(tau_raw, -effort_limit, effort_limit)

            self.data.ctrl[:] = 0.0
            # Direct serial motors
            for i in range(self.J):
                aid = int(self.j_act_id[i])
                if aid >= 0:
                    lo, hi = self.model.actuator_ctrlrange[aid]
                    self.data.ctrl[aid] = float(np.clip(tau_clipped[i], lo, hi))
                    total_act_checks += 1
                    if abs(tau_raw[i]) >= 0.99 * effort_limit[i]:
                        sat_count += 1

            # Closed-chain parallel pairs (serial torque -> motor shaft torque)
            for ch in self.parallel_chains:
                i0, i1 = ch.serial_joint_indices
                tau_m = _closed_chain_serial_to_motor_torque(
                    self.model,
                    self.data,
                    ch,
                    np.array([tau_clipped[i0], tau_clipped[i1]], dtype=np.float64),
                    self._jac1,
                    self._jac2,
                )
                for k_m, aid in enumerate(ch.motor_act_ids):
                    lo, hi = self.model.actuator_ctrlrange[aid]
                    self.data.ctrl[aid] = float(np.clip(tau_m[k_m], lo, hi))
                    total_act_checks += 1
                    if abs(tau_m[k_m]) >= 0.99 * max(abs(lo), abs(hi)):
                        sat_count += 1

            self.apply_auxiliary(self.data, tau_raw, qd)
            # Passive head/neck actuators held at 0 rad in closed-chain eval model
            for aid, qadr, dadr in self._extra_hold_acts:
                lo, hi = self.model.actuator_ctrlrange[aid]
                t_hold = -40.0 * self.data.qpos[qadr] - 4.0 * self.data.qvel[dadr]
                self.data.ctrl[aid] = float(np.clip(t_hold, lo, hi))

            mujoco.mj_step(self.model, self.data)
            if any(int(self.data.warning[w].number) > warn_before[k] for k, w in enumerate(warn_ids)):
                self.last_step_blowup = True
                break

        return float(sat_count / max(1, total_act_checks))

    def _is_fallen(self) -> tuple[bool, float]:
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            return True, 90.0
        pelvis_z = float(self.data.xpos[self.pelvis_body_id, 2])
        quat_wxyz = self.data.xquat[self.pelvis_body_id]
        tilt_deg = float(np.degrees(tilt_angle_rad(quat_wxyz)))
        fell = pelvis_z < 0.45 * self.spec.morphology.standing_pelvis_z_m or tilt_deg > 60.0
        return fell, tilt_deg

    def eval_trajectory(
        self,
        ref_traj: np.ndarray,
        *,
        policy: Sparse5RuntimePolicy | None = None,
        wrist_payload_kg: float = 0.0,
        disturbance_fn: Callable[[int, mujoco.MjModel, mujoco.MjData], None] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a ``(T, 6, 7)`` reference keypoint trajectory and compute standard metrics."""
        traj = np.asarray(ref_traj, dtype=np.float32)
        T = int(traj.shape[0])
        W = policy.W if policy is not None else 10
        kp, kd, eff = self.control_gains(policy)

        self.reset()
        if policy is not None:
            policy.reset()

        completed = 0
        fell = False
        max_tilt_deg = 0.0
        pelvis_errs: list[float] = []
        torso_ori_errs_deg: list[float] = []
        wrist_errs: list[float] = []
        ankle_errs: list[float] = []
        slip_vals: list[float] = []
        sat_vals: list[float] = []

        for t in range(T):
            idx = np.minimum(np.arange(t, t + W + 1), T - 1)
            ref_win = traj[idx]  # (W+1, 6, 7)

            if policy is not None:
                q, qd = self.read_joint_state()
                quat_wxyz, angvel_b = self.read_root_imu()
                q_target, _ = self.policy_step(policy, q, qd, quat_wxyz, angvel_b, ref_win)
            else:
                q_target = self.default_qpos

            sat = self._apply_pd_and_step(
                q_target,
                kp,
                kd,
                eff,
                wrist_payload_kg=wrist_payload_kg,
                disturbance_fn=disturbance_fn,
                step_idx=t,
            )
            sat_vals.append(sat)

            fell_now, tilt_deg = self._is_fallen()
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            cur_kp = self.read_sparse5_keypoints()
            ref_cur = ref_win[0]
            pelvis_errs.append(float(np.linalg.norm(cur_kp[0, :3] - ref_cur[0, :3])))
            q_dot = float(np.clip(abs(np.dot(cur_kp[1, 3:7], ref_cur[1, 3:7])), 0.0, 1.0))
            torso_ori_errs_deg.append(float(np.degrees(2.0 * np.arccos(q_dot))))
            wrist_errs.append(float(np.mean(np.linalg.norm(cur_kp[2:4, :3] - ref_cur[2:4, :3], axis=-1))))
            ankle_errs.append(float(np.mean(np.linalg.norm(cur_kp[4:6, :3] - ref_cur[4:6, :3], axis=-1))))
            _, slip = self.read_foot_contacts_and_slip()
            slip_vals.append(slip)

            if fell_now:
                fell = True
                break
            completed += 1

        return {
            **self.metadata(),
            **self.stats.report(),
            "completed_steps": int(completed),
            "total_steps": int(T),
            "completion_ratio": round(float(completed) / float(max(1, T)), 4),
            "fell": bool(fell),
            "max_tilt_deg": round(float(max_tilt_deg), 3),
            "pelvis_pos_err_m": round(float(np.mean(pelvis_errs)) if pelvis_errs else 0.0, 5),
            "torso_ori_err_deg": round(float(np.mean(torso_ori_errs_deg)) if torso_ori_errs_deg else 0.0, 3),
            "wrist_pos_err_m": round(float(np.mean(wrist_errs)) if wrist_errs else 0.0, 5),
            "ankle_pos_err_m": round(float(np.mean(ankle_errs)) if ankle_errs else 0.0, 5),
            "foot_slip_mps": round(float(np.mean(slip_vals)) if slip_vals else 0.0, 5),
            "torque_sat_ratio": round(float(np.mean(sat_vals)) if sat_vals else 0.0, 5),
        }

    def run_zmq_loop(
        self,
        *,
        policy: Sparse5RuntimePolicy | None = None,
        cmd_endpoint: str = "tcp://*:5555",
        feedback_endpoint: str = "tcp://*:5556",
        max_steps: int = 500,
        wrist_payload_kg: float = 0.0,
        realtime: bool = False,
    ) -> dict[str, Any]:
        """Run closed-loop sim2sim driven by live Agent ZMQ commands via ``AgentCommandGovernor``."""
        from s0_bridge.agent_api.transport import Sparse5AgentServer

        W = policy.W if policy is not None else 10
        kp, kd, eff = self.control_gains(policy)

        self.reset()
        if policy is not None:
            policy.reset()
        init_kp = self.read_sparse5_keypoints()
        governor = AgentCommandGovernor.from_robot_spec(self.spec, window_steps=W)
        governor.reset(init_kp)

        completed = 0
        fell = False
        max_tilt_deg = 0.0
        pelvis_errs: list[float] = []
        torso_ori_errs_deg: list[float] = []
        wrist_errs: list[float] = []
        ankle_errs: list[float] = []
        slip_vals: list[float] = []
        sat_vals: list[float] = []
        dt = 1.0 / self.control_freq_hz

        with Sparse5AgentServer(cmd_endpoint, feedback_endpoint) as server:
            for t in range(max_steps):
                t0 = time.monotonic()
                cmd_frame = server.poll_command(drain_latest=True)
                if cmd_frame is not None:
                    governor.ingest(cmd_frame)

                cur_kp = self.read_sparse5_keypoints()
                ref_win = governor.step(cur_kp[0, :2])

                if policy is not None:
                    q, qd = self.read_joint_state()
                    quat_wxyz, angvel_b = self.read_root_imu()
                    q_target, _ = self.policy_step(policy, q, qd, quat_wxyz, angvel_b, ref_win, hold=governor.last_hold)
                else:
                    q_target = self.default_qpos

                sat = self._apply_pd_and_step(q_target, kp, kd, eff, wrist_payload_kg=wrist_payload_kg, step_idx=t)
                sat_vals.append(sat)

                fell_now, tilt_deg = self._is_fallen()
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                post_kp = self.read_sparse5_keypoints()
                p_err = float(np.linalg.norm(post_kp[0, :3] - ref_win[0, 0, :3]))
                w_err = float(np.mean(np.linalg.norm(post_kp[2:4, :3] - ref_win[0, 2:4, :3], axis=-1)))
                a_err = float(np.mean(np.linalg.norm(post_kp[4:6, :3] - ref_win[0, 4:6, :3], axis=-1)))
                contacts, slip = self.read_foot_contacts_and_slip()
                pelvis_errs.append(p_err)
                wrist_errs.append(w_err)
                ankle_errs.append(a_err)
                slip_vals.append(slip)

                server.publish_feedback(
                    AgentFeedback(
                        keypoints=post_kp,
                        pelvis_z=float(post_kp[0, 2]),
                        tilt_rad=float(np.radians(tilt_deg)),
                        wrist_err_m=w_err,
                        ankle_err_m=a_err,
                        foot_contacts=contacts,
                        alive=not fell_now,
                        timestamp_s=time.monotonic(),
                        seq=t,
                        load_est=None if policy is None else policy.last_load_est,
                    )
                )

                if fell_now:
                    fell = True
                    break
                completed += 1
                if realtime:
                    rem = dt - (time.monotonic() - t0)
                    if rem > 0.0:
                        time.sleep(rem)

        return {
            **self.metadata(),
            **self.stats.report(),
            "completed_steps": int(completed),
            "total_steps": int(max_steps),
            "completion_ratio": round(float(completed) / float(max(1, max_steps)), 4),
            "fell": bool(fell),
            "max_tilt_deg": round(float(max_tilt_deg), 3),
            "pelvis_pos_err_m": round(float(np.mean(pelvis_errs)) if pelvis_errs else 0.0, 5),
            "wrist_pos_err_m": round(float(np.mean(wrist_errs)) if wrist_errs else 0.0, 5),
            "ankle_pos_err_m": round(float(np.mean(ankle_errs)) if ankle_errs else 0.0, 5),
            "foot_slip_mps": round(float(np.mean(slip_vals)) if slip_vals else 0.0, 5),
            "torque_sat_ratio": round(float(np.mean(sat_vals)) if sat_vals else 0.0, 5),
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Headless CPU MuJoCo sim2sim evaluator for s0_playground")
    parser.add_argument("--policy", type=Path, default=None, help="Path to exported policy .yaml")
    parser.add_argument("--robot", type=str, default=None, help="Robot name/alias (inferred from policy YAML if omitted)")
    parser.add_argument("--pd-only", action="store_true", help="Run PD standing without loading an ONNX policy")
    parser.add_argument("--closed-chain", action="store_true", help="Use eval_closed_chain.xml (e.g. AgiBot A3)")
    parser.add_argument("--mode", choices=("npz", "zmq", "tier1"), default="tier1", help="Evaluation command source")
    parser.add_argument("--motion", type=Path, default=None, help="Motion .npz clip path (required for --mode npz)")
    parser.add_argument("--cmd-endpoint", type=str, default="tcp://*:5555", help="ZMQ PULL command endpoint (--mode zmq)")
    parser.add_argument("--fb-endpoint", type=str, default="tcp://*:5556", help="ZMQ PUB feedback endpoint (--mode zmq)")
    parser.add_argument("--steps", type=int, default=500, help="Max steps for --mode zmq")
    parser.add_argument("--realtime", action="store_true", help="Pace --mode zmq at real-time 50 Hz")
    parser.add_argument("--wrist-payload-kg", type=float, default=0.0, help="Payload mass (kg) applied per wrist")
    parser.add_argument("--tasks", nargs="*", default=None, help="Subset of Tier-1 tasks to run")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if Tier-1 fails (all_passed=false) or robot falls in npz/zmq mode.",
    )
    add_control_args(parser)
    args = parser.parse_args(argv)

    policy: Sparse5RuntimePolicy | None = None
    robot_name = args.robot
    if not args.pd_only:
        if args.policy is None:
            parser.error("--policy <policy.yaml> is required unless --pd-only is set")
        cfg = Sparse5PolicyConfig.from_yaml(args.policy)
        robot_name = robot_name or cfg.robot
    elif robot_name is None:
        parser.error("--robot is required when --pd-only is set")

    spec = get_robot_spec(robot_name)
    if not args.pd_only:
        policy = Sparse5RuntimePolicy(cfg, target_joint_names=spec.joint_names)
    evaluator = Sim2SimEvaluator(spec, closed_chain=args.closed_chain, **control_options(args))

    if args.mode == "npz":
        if args.motion is None:
            parser.error("--motion <file.npz> is required for --mode npz")
        traj = load_sparse5_motion_npz(args.motion, spec, target_fps=evaluator.control_freq_hz)
        report: dict[str, Any] = evaluator.eval_trajectory(
            traj, policy=policy, wrist_payload_kg=args.wrist_payload_kg
        )
    elif args.mode == "zmq":
        report = evaluator.run_zmq_loop(
            policy=policy,
            cmd_endpoint=args.cmd_endpoint,
            feedback_endpoint=args.fb_endpoint,
            max_steps=args.steps,
            wrist_payload_kg=args.wrist_payload_kg,
            realtime=args.realtime,
        )
    else:
        report = run_tier1_suite(
            evaluator,
            policy=policy,
            wrist_payload_kg=args.wrist_payload_kg,
            task_names=args.tasks,
        )

    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.strict:
        if args.mode == "tier1" and not report.get("all_passed", False):
            raise SystemExit(1)
        if args.mode in ("npz", "zmq") and report.get("fell", False):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
