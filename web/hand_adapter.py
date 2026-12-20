"""Mount articulated hands on an evaluation MjSpec without modifying training assets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco as mj
import numpy as np
import yaml

from s0_assets.hands import get_hand_spec, list_hands
from s0_assets.registry import ASSETS_ROOT, S0RobotSpec

_HANDS = ASSETS_ROOT / "hands"
_SIDES = ("left", "right")


@dataclass(frozen=True)
class RealHandManifest:
    hand_id: str
    display_name: str
    source_repo: str
    source_commit: str
    license: str
    left_xml: str
    right_xml: str
    root_body_left: str
    root_body_right: str
    supported_robots: dict[str, dict[str, Any]]
    joints_left: list[str]
    joints_right: list[str]
    pd_kp: float
    pd_kd: float
    torque_limit: float
    presets: dict[str, dict[str, dict[str, float]]]


def load_hand_manifest(hand_id: str) -> RealHandManifest:
    if not hand_id.isidentifier():
        raise ValueError(f"Invalid hand ID {hand_id!r}")
    path = _HANDS / hand_id / "hand_manifest.yaml"
    if not path.is_file():
        raise KeyError(f"Unknown hand {hand_id!r}")
    manifest = RealHandManifest(**yaml.safe_load(path.read_text(encoding="utf-8")))
    if manifest.hand_id != hand_id:
        raise ValueError(f"Hand ID mismatch in {path}")
    return manifest


def list_available_real_hands(robot: str | None = None) -> list[str]:
    ids = sorted(p.parent.name for p in _HANDS.glob("*/hand_manifest.yaml"))
    return [h for h in ids if robot is None or robot in load_hand_manifest(h).supported_robots]


def _replace_placeholder(mspec, body, mount, robot):
    mode = mount["attach_mode"]
    if mode == "replace_body" and list(body.joints):
        raise ValueError(f"Cannot replace actuated body {body.name}")
    if mode not in ("replace_body", "replace_distal"):
        raise ValueError(f"Unsupported attachment mode {mode}")
    for geom in list(body.geoms):
        # G1 has a separate wrist mesh. H2's wrist mesh includes the entire dummy hand.
        if mode == "replace_body" or "hand" in (geom.name + geom.meshname).lower() or (
            robot == "unitree_h2" and geom.meshname == body.name
        ):
            mspec.delete(geom)
    if robot == "unitree_h2":
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.029, 0.02075, 0],
            pos=[0.02075, 0, 0], quat=[1, 0, 1, 0], rgba=[0.4, 0.4, 0.4, 1],
            contype=1, conaffinity=1, friction=[1, 0.005, 0.0001],
        )
    # A3 supplies fullinertia, which otherwise overrides the new principal moments.
    body.fullinertia = [np.nan, 0, 0, 0, 0, 0]
    body.mass = mount["flange_mass_kg"]
    body.ipos = mount["flange_com_m"]
    body.iquat = [1, 0, 0, 0]
    body.inertia = mount["flange_diag_inertia"]
    body.explicitinertial = True


def configure_dex3_contacts(mspec: mj.MjSpec) -> None:
    """Fit the exposed thumb shaft without colliding its joint housing with the palm."""
    mspec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    mspec.option.impratio = 10
    for side, sign in (("left", -1), ("right", 1)):
        for body in mspec.bodies:
            if not body.name.startswith(f"{side}_hand_"):
                continue
            for geom in body.geoms:
                if not geom.contype or not geom.conaffinity:
                    continue
                # Enable the existing 5 mm torsional friction coefficient.
                geom.condim = 4
                if body.name == f"{side}_hand_thumb_1_link":
                    # Local Y spans 6..54 mm in the open hand, including rounded ends.
                    geom.type = mj.mjtGeom.mjGEOM_CAPSULE
                    geom.size = [0.010, 0.014, 0]
                    geom.pos = [-0.001, sign * 0.030, 0]
                    geom.quat = [1, -1, 0, 0]


def attach_real_hand_to_spec(
    mspec: mj.MjSpec, robot_spec: S0RobotSpec, hand_id: str
) -> dict[str, Any]:
    """Replace both distal placeholders in place. Expected mass is per side."""
    hand = load_hand_manifest(hand_id)
    if robot_spec.name not in hand.supported_robots:
        raise ValueError(f"{hand_id} is unavailable for {robot_spec.name}")
    mount = hand.supported_robots[robot_spec.name]
    meta = dict(mount, hand_id=hand_id, robot=robot_spec.name)
    meta["expected_total_distal_mass_kg"] = mount["flange_mass_kg"] + mount["expected_hand_mass_kg"]
    for side in _SIDES:
        if mspec.body(mount[f"target_body_{side}"]) is None:
            raise ValueError(f"Missing {side} mount on {robot_spec.name}")
        if mspec.site(f"{side}_virtual_palm") is not None:
            raise ValueError(f"{side} hand already attached")

    mspec.copy_during_attach = True
    for side in _SIDES:
        body = mspec.body(mount[f"target_body_{side}"])
        _replace_placeholder(mspec, body, mount, robot_spec.name)
        frame = body.add_frame(pos=mount[f"mount_pos_{side}"], quat=mount[f"mount_quat_{side}"])
        child = mj.MjSpec.from_file(str(_HANDS / hand_id / getattr(hand, f"{side}_xml")))
        child.option.timestep = mspec.option.timestep
        if mount.get("palm_profile") == "web_pocket":
            # The G1+ profile uses the grasp pocket as its virtual TCP. The
            # identity flange puts this marker directly in the wrist frame.
            child.site(f"{side}_virtual_palm").pos = mount[f"palm_offset_{side}"]
        mspec.attach(child, prefix="", frame=frame)
        joints = getattr(hand, f"joints_{side}")
        meta[f"root_body_{side}"] = getattr(hand, f"root_body_{side}")
        meta[f"{side}_joint_names"] = joints
        meta[f"{side}_actuator_names"] = [f"motor_{name}" for name in joints]
        for name in joints:
            motor = mspec.add_actuator(
                name=f"motor_{name}", target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                ctrllimited=True, ctrlrange=[-hand.torque_limit, hand.torque_limit],
            )
            motor.gainprm[0] = 1
    return meta


def _subtree(model, root):
    """MuJoCo numbers parents before their children."""
    ids = {root}
    for i in range(root + 1, model.nbody):
        if model.body_parentid[i] in ids:
            ids.add(i)
    return ids


def verify_attached_hand_invariants(
    model: mj.MjModel, robot_spec: S0RobotSpec, hand_id: str, attach_meta: dict
) -> dict[str, Any]:
    """Audit actual compiled masses, per-link contact masks and wrist-relative TCPs."""
    hand = load_hand_manifest(hand_id)
    mount = hand.supported_robots[robot_spec.name]
    if attach_meta["hand_id"] != hand_id or attach_meta["robot"] != robot_spec.name:
        raise ValueError("Attachment metadata does not match this robot and hand")
    profile = get_hand_spec(robot_spec.name, hand_id) if hand_id in list_hands(robot_spec.name) else None
    expected = (
        profile.mass_kg + profile.flange_mass_kg
        if profile else mount["expected_hand_mass_kg"] + mount["flange_mass_kg"]
    )
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    sides = {}
    active = (model.geom_contype != 0) & (model.geom_conaffinity != 0)
    for side, wrist_name in zip(_SIDES, robot_spec.wrist_bodies, strict=True):
        wrist = model.body(wrist_name).id
        target = model.body(mount[f"target_body_{side}"]).id
        palm = model.body(getattr(hand, f"root_body_{side}")).id
        if model.body_parentid[palm] != target:
            raise AssertionError(f"Incorrect {side} hand parent")
        mass = float(model.body_mass[list(_subtree(model, target))].sum())
        mass_err = 100 * abs(mass - expected) / expected
        if not mass_err <= 5:
            raise AssertionError(f"{side} distal mass {mass:.6f} kg, expected {expected:.6f} kg")
        count = 0
        for bid in _subtree(model, palm):
            n = int(np.count_nonzero(active & (model.geom_bodyid == bid)))
            if not n:
                raise AssertionError(f"No active collision geometry on {model.body(bid).name}")
            count += n
        site = data.site(f"{side}_virtual_palm")
        inverse = data.xmat[wrist].reshape(3, 3).T
        pos = inverse @ (site.xpos - data.xpos[wrist])
        ori = inverse @ site.xmat.reshape(3, 3)
        offset = profile.palm_offset_for_side(side) if profile else mount[f"palm_offset_{side}"]
        quat = profile.palm_quat_for_side(side) if profile else mount["palm_quat_wxyz"]
        reference = np.empty(9)
        mj.mju_quat2Mat(reference, np.asarray(quat, dtype=float))
        pos_err = float(1000 * np.linalg.norm(pos - offset))
        cosine = (np.sum(reference * ori.ravel()) - 1) / 2
        ori_err = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        if not (pos_err <= 2 and ori_err <= 1):
            raise AssertionError(f"{side} palm error {pos_err:.3f} mm, {ori_err:.3f} degrees")
        sides[side] = dict(
            mass_kg=mass, mass_err_pct=mass_err, active_collision_geoms=count,
            palm_pos_err_mm=pos_err, palm_ori_err_deg=ori_err,
        )
    return {
        "sides": sides,
        "expected_total_distal_mass_kg": expected,
        "active_collision_geoms": sum(s["active_collision_geoms"] for s in sides.values()),
        **{k: max(s[k] for s in sides.values())
           for k in ("mass_err_pct", "palm_pos_err_mm", "palm_ori_err_deg")},
    }


@dataclass
class _GripRamp:
    start_s: float
    initial: np.ndarray
    release_pose: np.ndarray | None


def _min_jerk(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


# Dex3 wide-open thumb_1 retraction (rad, well within +/-0.7243 hardware limit,
# zero self-collision) prevents the thumb from closing back into wide objects
# (e.g. 64 mm cans/books) during open without whipping slender objects (markers).
_DEX3_V6_OPEN_THUMB1_RAD = 0.45
# Symmetric simultaneous opening schedule across the 0.24 s post-unload extension
# phase for joint order [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1].
# Symmetric timing avoids asymmetric tipping impulses on slender upright objects.
_DEX3_V6_OPEN_START_S = np.zeros(7, dtype=np.float64)
_DEX3_V6_OPEN_SPAN_S = np.full(7, 0.24, dtype=np.float64)
_DEX3_V6_RELEASE_MODES = ("legacy", "v6")


class HandController:
    """Independent left and right joint-space PD, with torque limits in N m."""

    def __init__(
        self,
        model: mj.MjModel,
        hand_id: str,
        attach_meta: dict,
        *,
        legacy_dex3=False,
        joint_prefix="",
        release_mode: str = "legacy",
        release_mode_variant: str | None = None,
    ):
        from s0_bridge.runtime.b2_s0_adapter import RELEASE_PROFILES, resolve_release_variant

        if attach_meta["hand_id"] != hand_id:
            raise ValueError("Attachment metadata does not match the requested hand")
        resolved_mode, resolved_variant = resolve_release_variant(release_mode, release_mode_variant)
        self.model = model
        self.hand = load_hand_manifest(hand_id)
        self.smooth_grip = hand_id == "dex3_1" and not legacy_dex3
        self.release_mode = resolved_mode
        self.release_mode_variant = resolved_variant
        self._release_profile = RELEASE_PROFILES[resolved_variant]
        if self.smooth_grip:
            from harness.env_adapter import DEX3_JOINT_SUFFIXES, DEX3_PRESETS

            # Mounted XML places the middle finger before the index finger.
            # Only permute public readings, never the motor or PD arrays.
            self._public_order = {}
            self.hand.presets["lateral"] = {}
            for side in _SIDES:
                names = attach_meta[f"{side}_joint_names"]
                public = [f"{side}_hand_{suffix}_joint" for suffix in DEX3_JOINT_SUFFIXES]
                self._public_order[side] = [names.index(name) for name in public]
                self.hand.presets["lateral"][side] = dict(zip(public, DEX3_PRESETS["lateral"][side], strict=True))
            # A normal closure need not drive both fingers to the power grasp limit.
            for angles in self.hand.presets["close"].values():
                for name, angle in angles.items():
                    if "_index_" in name or "_middle_" in name:
                        angles[name] = float(np.copysign(1.15, angle))
        self._fingers = {}
        self._mounts = {}
        self._targets = {}
        self._slices = {}
        joints, actuators = [], []
        for side in _SIDES:
            names = attach_meta[f"{side}_joint_names"]
            start = len(joints)
            joints.extend(model.joint(joint_prefix + n).id for n in names)
            actuators.extend(model.actuator(n).id for n in attach_meta[f"{side}_actuator_names"])
            self._slices[side] = slice(start, len(joints))
            self._targets[side] = {
                mode: np.array([angles[side][n] for n in names])
                for mode, angles in self.hand.presets.items()
            }
            root = model.body(attach_meta[f"root_body_{side}"]).id
            self._fingers[side] = _subtree(model, root) - {root}
            self._mounts[side] = _subtree(model, model.body_parentid[root])
        self._q = model.jnt_qposadr[joints]
        self._v = model.jnt_dofadr[joints]
        self._jnt_range = model.jnt_range[joints].copy()
        self._act = np.asarray(actuators)
        self._target = np.zeros(len(joints))
        self._modes: dict[str, str] = {}
        self._ramps: dict[str, _GripRamp] = {}
        self._base_open = {side: self._targets[side]["open"].copy() for side in _SIDES}
        self.set_release_mode(resolved_mode, variant=resolved_variant)

    def set_release_mode(self, mode: str, *, variant: str | None = None) -> None:
        from s0_bridge.runtime.b2_s0_adapter import RELEASE_PROFILES, resolve_release_variant

        resolved_mode, resolved_variant = resolve_release_variant(mode, variant)
        profile = RELEASE_PROFILES[resolved_variant]
        self.release_mode = resolved_mode
        self.release_mode_variant = resolved_variant
        self._release_profile = profile
        for side in _SIDES:
            open_target = self._base_open[side].copy()
            if self.smooth_grip and resolved_mode == "v6":
                # Index 1 is {side}_hand_thumb_1_joint (+ opens right, - opens left).
                open_target[1] = profile.thumb1_open_rad if side == "right" else -profile.thumb1_open_rad
            self._targets[side]["open"] = open_target
        self.reset()

    def _monotonic_open_target(self, side: str, release_pose: np.ndarray) -> np.ndarray:
        """Compute v6 wide-open target while guaranteeing no joint drives in the closing direction."""
        sl = self._slices[side]
        lo = self._jnt_range[sl, 0]
        hi = self._jnt_range[sl, 1]
        tgt = self._targets[side]["open"].copy()
        if side == "right":
            # Right hand: thumb_1/thumb_2 open +, middle/index open -
            tgt[1] = min(float(hi[1]), max(float(release_pose[1]), float(tgt[1])))
            tgt[2] = min(float(hi[2]), max(float(release_pose[2]), float(tgt[2])))
            for k in (3, 4, 5, 6):
                tgt[k] = max(float(lo[k]), min(float(release_pose[k]), float(tgt[k])))
        else:
            # Left hand: thumb_1/thumb_2 open -, middle/index open +
            tgt[1] = max(float(lo[1]), min(float(release_pose[1]), float(tgt[1])))
            tgt[2] = max(float(lo[2]), min(float(release_pose[2]), float(tgt[2])))
            for k in (3, 4, 5, 6):
                tgt[k] = min(float(hi[k]), max(float(release_pose[k]), float(tgt[k])))
        return np.clip(tgt, lo, hi)

    def reset(self) -> None:
        self._ramps.clear()
        for side in _SIDES:
            self.set_preset(side, "open")

    def _preset(self, side: str, mode: str) -> str:
        if side not in _SIDES:
            raise ValueError(f"Invalid hand side {side!r}")
        mode = {"closed": "close", "power": "power_grasp"}.get(mode, mode)
        if mode != "hold" and mode not in self._targets[side]:
            raise ValueError(f"Unknown hand preset {mode!r}")
        return mode

    def set_preset(self, side: str, mode: str) -> None:
        """Set an immediate low-level PD reference for initialization and direct tests."""
        mode = self._preset(side, mode)
        if mode != "hold":
            self._ramps.pop(side, None)
            self._modes[side] = mode
            self._target[self._slices[side]] = self._targets[side][mode]

    def proprioception(self, data: mj.MjData, side: str, grip: str) -> dict:
        """Finger encoders relative to the nominal requested preset, independent of scene contacts.

        Note: In v6 mode, if a wide object pushes thumb_1 past the nominal +/-0.45 rad open target,
        post-unload monotonic extension holds the measured angle (within hardware limits) while
        finger_tracking_err_rad remains preset-relative against nominal open (+/-0.45 rad).
        """
        q = data.qpos[self._q[self._slices[side]]]
        target = self._targets[side][self._preset(side, grip)]
        closure = 0.0 if grip == "open" else float(q @ target / max(target @ target, 1e-6))
        reported = q[self._public_order[side]] if self.smooth_grip else q
        return {
            "finger_q_rad": reported.round(4).tolist(),
            "finger_closure": round(closure, 4),
            "finger_tracking_err_rad": round(float(np.mean(np.abs(q - target))), 4),
        }

    def compute_pd_torques(self, data: mj.MjData) -> dict[int, float]:
        """Write only the hand controls and return torques indexed by actuator ID."""
        tau = self.hand.pd_kp * (self._target - data.qpos[self._q]) - self.hand.pd_kd * data.qvel[self._v]
        tau = np.clip(tau, -self.hand.torque_limit, self.hand.torque_limit)
        data.ctrl[self._act] = tau
        return dict(zip(self._act.tolist(), tau.tolist(), strict=True))

    def apply(self, data: mj.MjData, grip: dict[str, str]) -> None:
        """Advance each hand independently, including a pending ramp on hold or omission."""
        for side, mode in grip.items():
            if not self.smooth_grip:
                self.set_preset(side, mode)
                continue
            mode = self._preset(side, mode)
            if mode == "hold" or mode == self._modes[side]:
                continue
            sl = self._slices[side]
            self._modes[side] = mode
            self._ramps[side] = _GripRamp(
                data.time, self._target[sl].copy(),
                data.qpos[self._q[sl]].copy() if mode == "open" else None,
            )

        for side in tuple(self._ramps):
            ramp = self._ramps[side]
            sl = self._slices[side]
            dt = data.time - ramp.start_s + self.model.opt.timestep
            initial = ramp.initial
            target = self._targets[side][self._modes[side]]
            duration = 0.30
            if ramp.release_pose is not None:
                if self.release_mode == "v6" and self.smooth_grip:
                    # Phase 1 (0..60 ms): smoothly ramp the position reference from the prior
                    # commanded target to the captured release pose (avoiding a reference step
                    # while actual PD torque depends on live joint position and velocity).
                    if dt < 0.06:
                        alpha = float(_min_jerk(dt / 0.06))
                        self._target[sl] = initial + (ramp.release_pose - initial) * alpha
                        continue
                    # Phase 2 (60..300 ms): post-unload monotonic wide-open extension.
                    dt_open = dt - self._release_profile.unload_s
                    dur_open = self._release_profile.total_s - self._release_profile.unload_s
                    v6_target = self._monotonic_open_target(side, ramp.release_pose)
                    if dt_open >= dur_open - 1e-12:
                        self._target[sl] = v6_target
                        del self._ramps[side]
                    else:
                        start_s = np.asarray(self._release_profile.open_start_s_xml, dtype=np.float64)
                        span_s = np.asarray(self._release_profile.open_span_s_xml, dtype=np.float64)
                        u = _min_jerk((dt_open - start_s) / span_s)
                        self._target[sl] = ramp.release_pose + (v6_target - ramp.release_pose) * u
                    continue
                # Unload the PD error against a blocked finger before extending it.
                # Starting directly from the measured angle would step the torque.
                if dt < 0.06:
                    self._target[sl] = initial + (ramp.release_pose - initial) * dt / 0.06
                    continue
                initial = ramp.release_pose
                dt -= 0.06
                duration -= 0.06
            if dt >= duration - 1e-12:
                self._target[sl] = target
                del self._ramps[side]
            else:
                self._target[sl] = initial + (target - initial) * (dt / duration)
        self.compute_pd_torques(data)

    def get_finger_contact_force(self, data: mj.MjData, side: str, exclude_body_ids=None) -> float:
        """Sum compressive normal forces in N, excluding same-hand contacts and the palm."""
        fingers = self._fingers[side]
        skip = self._mounts[side].union(() if exclude_body_ids is None else exclude_body_ids)
        wrench = np.empty(6)
        total = 0.0
        for index, contact in enumerate(data.contact):
            a, b = self.model.geom_bodyid[contact.geom]
            if (a in fingers and b not in skip) or (b in fingers and a not in skip):
                mj.mj_contactForce(self.model, data, index, wrench)
                total += max(0.0, float(wrench[0]))
        return total
