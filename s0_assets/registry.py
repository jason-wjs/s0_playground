"""Single-source-of-truth RobotSpec registry for s0_playground.

Every supported robot lives under ``s0_assets/<robot_name>/robot.yaml``.
Adding a new robot requires only creating a new folder with ``robot.yaml`` and its MJCF.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mujoco
import yaml

ASSETS_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class MorphologyMeta:
    height_m: float
    standing_pelvis_z_m: float
    arm_reach_m: float
    total_mass_kg: float
    ankle_pitch_rest_offset_deg: float = 0.0
    wrist_payload_kg: float = 2.0


@dataclass(frozen=True)
class ActuatorGroup:
    pattern: str
    effort_limit: float
    armature: float
    stiffness: float
    damping: float
    velocity_limit: float = 30.0
    frictionloss: float = 0.0


@dataclass(frozen=True)
class S0RobotSpec:
    name: str
    aliases: tuple[str, ...]
    root_dir: Path
    mjcf_source: str  # "mjlab_g1" or relative path under root_dir
    eval_mjcf_path: Path | None
    joint_names: tuple[str, ...]
    hardware_joint_names: tuple[str, ...]
    tracked_bodies: tuple[str, ...]
    sparse5_bodies: tuple[str, ...]  # (pelvis, torso/head, left_wrist, right_wrist, left_ankle, right_ankle)
    foot_bodies: tuple[str, ...]
    wrist_bodies: tuple[str, ...]
    com_body: str
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    default_joint_pos: dict[str, float]
    action_scale: dict[str, float]
    actuators: tuple[ActuatorGroup, ...]
    init_pos: tuple[float, float, float]
    morphology: MorphologyMeta
    njmax: int = 500
    nconmax: int = 128
    self_collision: bool = True
    sim2real: dict[str, Any] = field(default_factory=dict)
    auxiliary_joint_names: tuple[str, ...] = ()

    @property
    def all_joint_names(self) -> tuple[str, ...]:
        return self.joint_names + self.auxiliary_joint_names

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def mjcf_path(self) -> Path:
        if self.mjcf_source == "mjlab_g1":
            from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

            return Path(G1_XML)
        return (self.root_dir / self.mjcf_source).resolve()

    def default_joint_pos_list(self) -> list[float]:
        return self._default_positions(self.joint_names)

    def default_auxiliary_joint_pos_list(self) -> list[float]:
        return self._default_positions(self.auxiliary_joint_names)

    def _default_positions(self, names: tuple[str, ...]) -> list[float]:
        out: list[float] = []
        for j in names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, j):
                    val = float(v)
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [float(self.action_scale[j]) for j in self.joint_names]

    def actuator_for_joint(self, joint_name: str) -> ActuatorGroup:
        for grp in self.actuators:
            if re.fullmatch(grp.pattern, joint_name):
                return grp
        raise KeyError(f"[{self.name}] No actuator group matches joint {joint_name!r}")

    def kp_list(self) -> list[float]:
        return [self.actuator_for_joint(j).stiffness for j in self.joint_names]

    def kd_list(self) -> list[float]:
        return [self.actuator_for_joint(j).damping for j in self.joint_names]

    def effort_limit_list(self) -> list[float]:
        return [self.actuator_for_joint(j).effort_limit for j in self.joint_names]

    def auxiliary_kp_list(self) -> list[float]:
        return [self.actuator_for_joint(j).stiffness for j in self.auxiliary_joint_names]

    def auxiliary_kd_list(self) -> list[float]:
        return [self.actuator_for_joint(j).damping for j in self.auxiliary_joint_names]

    def auxiliary_effort_limit_list(self) -> list[float]:
        return [self.actuator_for_joint(j).effort_limit for j in self.auxiliary_joint_names]

    def build_mjlab_entity_cfg(self):
        """Build an mjlab EntityCfg matching this spec (for PartyMimic / mjlab GPU sim)."""
        from mjlab.actuator import BuiltinPositionActuatorCfg
        from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

        mjcf = str(self.mjcf_path)
        acts_spec = self.actuators
        self_col = self.self_collision
        collisions = ()
        if self.mjcf_source == "mjlab_g1":
            from mjlab.asset_zoo.robots.unitree_g1.g1_constants import FULL_COLLISION

            collisions = (FULL_COLLISION,)

        def _spec_fn() -> mujoco.MjSpec:
            spec = mujoco.MjSpec.from_file(mjcf)
            for act in list(spec.actuators):
                spec.delete(act)
            # The official G1+ demo scene includes its own floor and keyframes.
            # mjlab adds a terrain and an initial keyframe from robot.yaml.
            if self.auxiliary_joint_names:
                for key in list(spec.keys):
                    spec.delete(key)
                for geom in list(spec.worldbody.geoms):
                    if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                        spec.delete(geom)
            if not self_col:
                for geom in spec.geoms:
                    if geom.contype or geom.conaffinity:
                        geom.contype, geom.conaffinity = 0, 1
            for name in self.all_joint_names:
                group = self.actuator_for_joint(name)
                if group.frictionloss > 0:
                    spec.joint(name).frictionloss = group.frictionloss
            return spec

        acts = tuple(
            BuiltinPositionActuatorCfg(
                target_names_expr=(grp.pattern,),
                stiffness=grp.stiffness,
                damping=grp.damping,
                effort_limit=grp.effort_limit,
                armature=grp.armature,
            )
            for grp in acts_spec
        )
        return EntityCfg(
            init_state=EntityCfg.InitialStateCfg(
                pos=self.init_pos,
                joint_pos=dict(self.default_joint_pos),
                joint_vel={".*": 0.0},
            ),
            collisions=collisions,
            spec_fn=_spec_fn,
            articulation=EntityArticulationInfoCfg(
                actuators=acts,
                soft_joint_pos_limit_factor=0.9,
            ),
        )


def _pd_from_armature(armature: float, freq_hz: float = 10.0, damping_ratio: float = 2.0) -> tuple[float, float]:
    wn = freq_hz * 2.0 * math.pi
    return armature * wn**2, 2.0 * damping_ratio * armature * wn


def load_robot_yaml(yaml_path: Path) -> S0RobotSpec:
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root_dir = yaml_path.parent

    joint_names = tuple(raw["joint_names"])
    auxiliary = tuple(raw.get("auxiliary_joint_names", ()))
    hw_joints = tuple(raw.get("hardware_joint_names", joint_names + auxiliary))

    act_groups: list[ActuatorGroup] = []
    for item in raw["actuators"]:
        arm = float(item["armature"])
        if "stiffness" in item and "damping" in item:
            kp, kd = float(item["stiffness"]), float(item["damping"])
        else:
            kp, kd = _pd_from_armature(
                arm,
                freq_hz=float(item.get("natural_freq_hz", 10.0)),
                damping_ratio=float(item.get("damping_ratio", 2.0)),
            )
        act_groups.append(
            ActuatorGroup(
                pattern=str(item["pattern"]),
                effort_limit=float(item["effort_limit"]),
                armature=arm,
                stiffness=kp,
                damping=kd,
                velocity_limit=float(item.get("velocity_limit", 30.0)),
                frictionloss=float(item.get("frictionloss", 0.0)),
            )
        )

    # Resolve per-joint action_scale (explicit dict or BeyondMimic formula 0.25 * effort / kp)
    raw_scale = raw.get("action_scale", "auto")
    action_scale: dict[str, float] = {}
    if raw_scale == "auto":
        for j in joint_names:
            grp = next(g for g in act_groups if re.fullmatch(g.pattern, j))
            action_scale[j] = 0.25 * grp.effort_limit / grp.stiffness
    else:
        for j in joint_names:
            val = None
            for pat, v in raw_scale.items():
                if re.fullmatch(pat, j):
                    val = float(v)
            if val is None:
                raise KeyError(f"Missing action_scale for joint {j!r} in {yaml_path}")
            action_scale[j] = val

    morph = raw["morphology"]
    eval_mjcf = raw.get("eval_mjcf")

    return S0RobotSpec(
        name=str(raw["name"]),
        aliases=tuple(raw.get("aliases", ())),
        root_dir=root_dir,
        mjcf_source=str(raw["mjcf"]),
        eval_mjcf_path=(root_dir / eval_mjcf).resolve() if eval_mjcf else None,
        joint_names=joint_names,
        auxiliary_joint_names=auxiliary,
        hardware_joint_names=hw_joints,
        tracked_bodies=tuple(raw["tracked_bodies"]),
        sparse5_bodies=tuple(raw["sparse5_bodies"]),
        foot_bodies=tuple(raw["foot_bodies"]),
        wrist_bodies=tuple(raw["wrist_bodies"]),
        com_body=str(raw["com_body"]),
        com_range=tuple(tuple(float(x) for x in r) for r in raw["com_range"]),  # type: ignore[arg-type]
        default_joint_pos={str(k): float(v) for k, v in raw["default_joint_pos"].items()},
        action_scale=action_scale,
        actuators=tuple(act_groups),
        init_pos=tuple(float(x) for x in raw["init_pos"]),  # type: ignore[arg-type]
        morphology=MorphologyMeta(
            height_m=float(morph["height_m"]),
            standing_pelvis_z_m=float(morph["standing_pelvis_z_m"]),
            arm_reach_m=float(morph["arm_reach_m"]),
            total_mass_kg=float(morph["total_mass_kg"]),
            ankle_pitch_rest_offset_deg=float(morph.get("ankle_pitch_rest_offset_deg", 0.0)),
            wrist_payload_kg=float(morph.get("wrist_payload_kg", 2.0)),
        ),
        njmax=int(raw.get("njmax", 500)),
        nconmax=int(raw.get("nconmax", 128)),
        self_collision=bool(raw.get("self_collision", True)),
        sim2real=dict(raw.get("sim2real", {})),
    )


def _discover_robots() -> dict[str, S0RobotSpec]:
    specs: dict[str, S0RobotSpec] = {}
    for yml in sorted(ASSETS_ROOT.glob("*/robot.yaml")):
        spec = load_robot_yaml(yml)
        specs[spec.name] = spec
    return specs


def list_robots() -> list[str]:
    return sorted(_discover_robots().keys())


def get_robot_spec(name: str) -> S0RobotSpec:
    specs = _discover_robots()
    if name in specs:
        return specs[name]
    for spec in specs.values():
        if name in spec.aliases:
            return spec
    raise KeyError(f"Unknown robot {name!r}. Available: {sorted(specs.keys())}")


_ARM_COMPLIANCE_RE = re.compile(r".*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint$")
_WAIST_COMPLIANCE_RE = re.compile(r"^waist_(roll|pitch)_joint$")
_DISTAL_WRIST_RE = re.compile(r"(left|right)_wrist_(pitch|yaw)_joint$")


def scale_upper_body_pd(
    spec: S0RobotSpec,
    *,
    arm_pd_scale: float = 1.0,
    waist_pd_scale: float = 1.0,
    distal_wrist_pd_scale: float = 1.0,
) -> S0RobotSpec:
    """Scale software PD (kp, kd) for arms, waist roll/pitch and distal wrists independently.

    Wrist roll belongs to the arm group. Only pitch and yaw use the distal
    multiplier. Preserve actuator ordering, action space and physical limits.
    """
    arm_s = float(arm_pd_scale)
    waist_s = float(waist_pd_scale)
    wrist_s = float(distal_wrist_pd_scale)
    if not (math.isfinite(arm_s) and arm_s > 0.0):
        raise ValueError(f"arm_pd_scale must be finite and positive, got {arm_pd_scale}")
    if not (math.isfinite(waist_s) and waist_s > 0.0):
        raise ValueError(f"waist_pd_scale must be finite and positive, got {waist_pd_scale}")
    if not (math.isfinite(wrist_s) and wrist_s > 0.0):
        raise ValueError(f"distal_wrist_pd_scale must be finite and positive, got {distal_wrist_pd_scale}")
    if arm_s == 1.0 and waist_s == 1.0 and wrist_s == 1.0:
        return spec

    scaled: list[ActuatorGroup] = []
    match_counts: dict[str, int] = {j: 0 for j in spec.all_joint_names}
    arm_scaled = 0
    waist_scaled = 0
    wrist_scaled = 0
    for grp in spec.actuators:
        matched = [j for j in spec.all_joint_names if re.fullmatch(grp.pattern, j)]
        for j in matched:
            match_counts[j] += 1
        arm_hits = [j for j in matched if _ARM_COMPLIANCE_RE.fullmatch(j)]
        waist_hits = [j for j in matched if _WAIST_COMPLIANCE_RE.fullmatch(j)]
        wrist_hits = [j for j in matched if _DISTAL_WRIST_RE.fullmatch(j)] if wrist_s != 1.0 else []
        if arm_hits and (len(arm_hits) != len(matched)):
            raise ValueError(f"Actuator group {grp.pattern!r} mixes arm-compliance and other joints: {matched}")
        if waist_hits and (len(waist_hits) != len(matched)):
            raise ValueError(f"Actuator group {grp.pattern!r} mixes waist-compliance and other joints: {matched}")
        if wrist_hits and len(wrist_hits) != len(matched):
            raise ValueError(f"Actuator group {grp.pattern!r} mixes distal wrists and other joints: {matched}")
        if arm_hits:
            arm_scaled += len(arm_hits)
            scaled.append(replace(grp, stiffness=grp.stiffness * arm_s, damping=grp.damping * arm_s))
        elif waist_hits:
            waist_scaled += len(waist_hits)
            scaled.append(replace(grp, stiffness=grp.stiffness * waist_s, damping=grp.damping * waist_s))
        elif wrist_hits:
            wrist_scaled += len(wrist_hits)
            scaled.append(replace(grp, stiffness=grp.stiffness * wrist_s, damping=grp.damping * wrist_s))
        else:
            scaled.append(grp)
    bad_cov = {j: c for j, c in match_counts.items() if c != 1}
    if bad_cov:
        raise ValueError(f"[{spec.name}] Actuator group coverage mismatch (expected 1 per joint): {bad_cov}")
    if arm_s != 1.0 and arm_scaled == 0:
        raise ValueError(f"[{spec.name}] arm_pd_scale={arm_s} matched 0 arm-compliance joints")
    if waist_s != 1.0 and waist_scaled == 0:
        raise ValueError(f"[{spec.name}] waist_pd_scale={waist_s} matched 0 waist-compliance joints")
    if wrist_s != 1.0 and wrist_scaled != 4:
        raise ValueError(f"[{spec.name}] distal_wrist_pd_scale requires pitch and yaw on both wrists")
    return replace(spec, actuators=tuple(scaled))
