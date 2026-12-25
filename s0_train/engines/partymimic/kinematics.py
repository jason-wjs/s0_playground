"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        self.mjcf_path = robot.mjcf_path
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue  # fixed links are merged visually only; none are tracked
            jid = m.body_jntadr[b]
            if m.joint(jid).name in robot.auxiliary_joint_names:
                assert name not in tracked, f"Tracked body {name} depends on an auxiliary joint"
                continue
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                while pb not in mj_to_local:  # skip fixed parents
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )

    def pose(self, R, q, tracked: list[int]):
        """Positions relative to the root and rotations of the tracked bodies ``tracked`` (indices into tracked_idx)
        for the root rotation R (B,3,3) and joint positions q (B,J); no velocities."""
        need = set()
        for t in tracked:
            i = self.tracked_idx[t]
            while i >= 0 and i not in need:
                need.add(i)
                i = self.parent[i]
        P, Rs = {}, {}
        for i in sorted(need):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i] = torch.zeros_like(R[..., 0]), R
                continue
            R_off = mm3(Rs[par], self.off_R[i])
            P[i] = P[par] + mv3(Rs[par], self.off_p[i])
            Rs[i] = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., self.joint_idx[i]]))
        idx = [self.tracked_idx[t] for t in tracked]
        return torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3)


class SupportMargin:
    """Training proxy for nominal whole-body COM versus the footprint of two planted feet.

    No contact labels, solver forces or body states are added to observations. Fixed links
    and auxiliaries are lumped into the nearest articulated parent at the MJCF rest pose.
    """

    def __init__(self, kin: Kinematics):
        from s0_bridge.agent_api.motion_preview import _sole_points

        m = mujoco.MjModel.from_xml_path(kin.mjcf_path)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        ids = {m.body(name).id: i for i, name in enumerate(kin.body_names)}
        mass = np.zeros(kin.num_bodies)
        moment = np.zeros((kin.num_bodies, 3))
        for b in range(1, m.nbody):
            if not m.body_mass[b]:
                continue
            parent = b
            while parent and parent not in ids:
                parent = m.body_parentid[parent]
            if not parent:
                raise ValueError("support margin requires a single robot")
            i = ids[parent]
            mass[i] += m.body_mass[b]
            local = d.xmat[parent].reshape(3, 3).T @ (d.xipos[b] - d.xpos[parent])
            moment[i] += m.body_mass[b] * local
        self.tracked = torch.tensor(kin.tracked_idx, device=kin.device, dtype=torch.long)
        self.feet = [kin.body_names.index(k + "_ankle_roll_link") for k in ("left", "right")]
        self.foot_ids = torch.tensor(self.feet, device=kin.device, dtype=torch.long)

        def tensor(a):
            return torch.tensor(a, device=kin.device, dtype=torch.float32)
        self.mass = tensor(mass[:, None] / mass.sum())
        self.moment = tensor(moment / mass.sum())
        soles = [_sole_points(m, m.body(kin.body_names[i]).id) for i in self.feet]
        self.sole = tensor(np.stack([p for p, _ in soles]))
        self.radius = tensor(np.stack([r for _, r in soles]))
        theta = np.arange(32) * (2 * np.pi / 32)
        self.axes = tensor(np.stack((np.cos(theta), np.sin(theta)), axis=1))

    def com_relative(self, rel, rotation):
        return (self.mass * rel + mv3(rotation, self.moment)).sum(-2)

    @torch.no_grad()
    def plane_support(self, feet, foot_R):
        """Both soles must be near the same z=0 plane, even if per-foot clip floors say otherwise."""
        dz = (foot_R[..., 2, :].unsqueeze(-2) * self.sole).sum(-1) - self.radius
        bottom = feet[..., 2] + dz.amin(-1)
        # Allow compliance, tapering off between 4 and 8 mm. A geometry proxy, not a force test.
        return ((.008 - bottom.abs().amax(-1)) / .004).clamp(0., 1.)

    def margin(self, heading, positions, rotations):
        """Minimum clearance along 32 heading-relative directions (optimistic versus the full hull)."""
        # Keep the derivative of a fore/aft COM shift relative to both planted ankles.
        # Stopping the whole support gradient in pelvis coordinates reverses this derivative.
        # Heading picks sampling directions, not a movable feature of the footprint.
        # Keep the basis fixed for both COM and envelope in the backward pass.
        heading = heading.detach()
        origin = positions.index_select(-2, self.foot_ids).mean(-2)
        rel = positions - origin.unsqueeze(-2)
        com = mv3(heading.transpose(-1, -2), self.com_relative(rel, rotations))[..., :2]
        # Stop only the shape derivative to avoid rewarding wider or tipped feet.
        with torch.no_grad():
            feet = rel.index_select(-2, self.foot_ids)
            foot_R = rotations.index_select(-3, self.foot_ids)
            ends = feet.unsqueeze(-2) + mv3(foot_R.unsqueeze(-3), self.sole)
            local = mv3(heading.transpose(-1, -2).unsqueeze(-3), ends.flatten(-3, -2))[..., :2]
            # Minimize memory traffic by projecting all vertices once per direction.
            envelope = (local[..., 0:1] * self.axes[:, 0] + local[..., 1:2] * self.axes[:, 1]).amax(-2)
        proj = com[..., :1] * self.axes[:, 0] + com[..., 1:2] * self.axes[:, 1]
        return (envelope - proj).amin(-1)
