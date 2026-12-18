"""Left-right (sagittal-plane) mirror for world-model data augmentation and Sparse5 policy regularization.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from . import terrain
from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")
_PER_JOINT = ("kp", "kd", "armature", "damping")  # per-joint scales: the partner's value, no sign
_VEC = [1, -1, 1]
_AXIAL = [-1, 1, -1]  # angular velocity and so3_log
_ROT6 = [1, -1, -1, 1, 1, -1]  # mat_to_6d(M R M) flattens rows (00, 01, 10, 11, 20, 21)


def _swap_limbs(start: int, width: int) -> list[int]:
    """Swap LW/RW and LA/RA, preserving the coordinates within each limb."""
    return [start + limb * width + i for limb in (1, 0, 3, 2) for i in range(width)]


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        sign = list(robot.mirror_sign or sign)
        self.sign = torch.tensor(sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        # grip: scalars of the object between both hands, unchanged by the reflection
        known = {"friction", "joint_offset", "com", "payload", "grip", "terrain", "solref", "torsion", *_PER_JOINT}
        unknown = set(xi_slices) - known
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

        # MDP.obs: q - default_q - dq0, qd, w_b, g_b, a_prev, rel, [hold], kp_err.
        J = len(perm)
        self._obs_maps = []
        for hold in (0, 1):
            obs_sign = sign * 2 + _AXIAL + _VEC + sign + _ROT6 + [1] * hold
            kp = len(obs_sign)
            obs_perm = list(range(kp))
            for start in (0, J, 2 * J + 6):
                obs_perm[start : start + J] = [start + i for i in perm]
            # Four positions, four rotation vectors, then the head rotation vector.
            obs_perm += _swap_limbs(kp, 3) + _swap_limbs(kp + 12, 3) + list(range(kp + 24, kp + 27))
            obs_sign += _VEC * 4 + _AXIAL * 5
            self._obs_maps.append((torch.tensor(obs_perm, device=device), torch.tensor(obs_sign, device=device)))

        # MotionLib.goal: pelvis pose, torso rotation, then four interleaved limb poses.
        self._goal_perm = torch.tensor(list(range(15)) + _swap_limbs(15, 9), device=device)
        self._goal_sign = torch.tensor(_VEC + _ROT6 * 2 + (_VEC + _ROT6) * 4, device=device, dtype=torch.float32)

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def sparse5_obs(self, o: torch.Tensor, *, has_grip: bool = False) -> torch.Tensor:
        """Reflect each observation in (..., obs_dim) for sparse5 or joint with obs_err='kp'."""
        perm, sign = self._obs_maps[has_grip]
        if o.ndim == 0 or o.shape[-1] != perm.numel():
            raise ValueError(f"Expected sparse5 obs_dim={perm.numel()} (has_grip={has_grip}), got shape {o.shape}")
        return o.index_select(-1, perm) * sign

    def sparse5_goal(self, g: torch.Tensor, K: int) -> torch.Tensor:
        """Reflect all K future frames with the same per-frame permutation and signs."""
        width = self._goal_perm.numel()
        if K < 1 or g.ndim == 0 or g.shape[-1] != K * width:
            raise ValueError(f"Expected sparse5 goal with K={K} positive and width K * {width}, got shape {g.shape}")
        frames = g.unflatten(-1, (K, width))
        return (frames.index_select(-1, self._goal_perm) * self._goal_sign).flatten(-2)

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        for n in _PER_JOINT:
            if n in self.xi_slices:
                out[..., self.xi_slices[n]] = xi[..., self.xi_slices[n]][..., self.perm]
        if "payload" in self.xi_slices:  # left / right wrist
            out[..., self.xi_slices["payload"]] = xi[..., self.xi_slices["payload"]].flip(-1)
        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        return out
