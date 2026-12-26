"""Robot description shared by the motion library, FK, MDP, and simulator.

Adapts ``s0_assets.registry.S0RobotSpec`` into PartyMimic's ``RobotSpec`` so any robot
registered under ``s0_assets/<name>/robot.yaml`` works with zero hardcoded body/joint names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from mjlab.entity import EntityCfg

from s0_assets.registry import get_robot_spec, scale_upper_body_pd

from .dr import DomainRandCfg
from .sensing import SensingCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-file / action order (must equal the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    sparse5_bodies: tuple[str, ...] | None = None
    """Explicit (pelvis, torso/head, left_wrist, right_wrist, left_ankle, right_ankle) body names."""
    foot_bodies: tuple[str, ...] | None = None
    """Explicit (left_foot, right_foot) body names in tracked_bodies."""
    wrist_bodies: tuple[str, ...] | None = None
    """Explicit (left_wrist, right_wrist) body names in tracked_bodies."""
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    sensing: SensingCfg = field(default_factory=SensingCfg)
    njmax: int = 500
    nconmax: int = 128
    mirror_sign: tuple[float, ...] | None = None
    auxiliary_joint_names: tuple[str, ...] = ()

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def _load_s0_motion(path: str) -> MotionArrays:
    if path.endswith(".npz"):
        d = np.load(path)
        if "body_pos_w" in d and "body_quat_w" in d:
            p = d["body_pos_w"][:, 0]
            q = d["body_quat_w"][:, 0]
        else:
            p = d["root_pos"]
            q = d["root_quat"]
        return p, q, d["joint_pos"], float(d["fps"].reshape(-1)[0])
    # Fallback: LAFAN1 30 fps CSV (root_pos(3), root_quat_xyzw(4), joints(J))
    raw = np.loadtxt(path, delimiter=",")
    p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:]
    quat = np.concatenate((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
    return p, quat, j, 30.0


def get_robot(name: str, *, arm_pd_scale: float = 1.0, waist_pd_scale: float = 1.0,
              distal_wrist_pd_scale: float = 1.0) -> RobotSpec:
    """Resolve any robot from ``s0_assets`` into a PartyMimic ``RobotSpec``."""
    s0 = scale_upper_body_pd(
        get_robot_spec(name),
        arm_pd_scale=arm_pd_scale,
        waist_pd_scale=waist_pd_scale,
        distal_wrist_pd_scale=distal_wrist_pd_scale,
    )
    return RobotSpec(
        name=s0.name,
        mjcf_path=str(s0.mjcf_path),
        joint_names=s0.joint_names,
        auxiliary_joint_names=s0.auxiliary_joint_names,
        tracked_bodies=s0.tracked_bodies,
        sparse5_bodies=s0.sparse5_bodies,
        foot_bodies=s0.foot_bodies,
        wrist_bodies=s0.wrist_bodies,
        default_joint_pos=s0.default_joint_pos,
        action_scale=s0.action_scale,
        com_body=s0.com_body,
        com_range=s0.com_range,
        robot_cfg=s0.build_mjlab_entity_cfg,
        motion_dir="",
        motion_glob="*.npz",
        load_motion=_load_s0_motion,
        njmax=s0.njmax,
        nconmax=s0.nconmax,
    )
