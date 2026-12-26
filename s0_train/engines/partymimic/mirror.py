"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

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


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(robot.mirror_sign or sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        # grip: scalars of the object between both hands, unchanged by the reflection
        known = {"friction", "joint_offset", "com", "payload", "wrist_force", "grip", "terrain", "solref", "torsion", *_PER_JOINT}
        unknown = set(xi_slices) - known
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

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
        if "wrist_force" in self.xi_slices:
            sl = self.xi_slices["wrist_force"]
            ly, lz, ry, rz = xi[..., sl].unbind(-1)
            out[..., sl] = torch.stack((-ry, rz, -ly, lz), -1)
        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        return out
