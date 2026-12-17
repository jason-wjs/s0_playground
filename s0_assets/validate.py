"""Automated MuJoCo asset validator for all robots registered under s0_assets/.

Verifies for each robot:
1. MJCF loads cleanly in MuJoCo (and eval_closed_chain.xml if declared).
2. Actuated hinge joint order matches robot.yaml exactly.
3. All tracked_bodies, sparse5_bodies, foot_bodies, wrist_bodies, and com_body exist and are moving bodies.
4. Standing pose FK check: computes standing foot sole height, pelvis height, wrist reach, and self-collision count.
5. Short PD standing simulation (100 steps @ 50 Hz = 2.0 s) verifying robot stays upright without NaN or collapse.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from s0_assets.hands import audit_hand_envelope_clearance, get_hand_spec, list_hands, mounted_hand_context
from s0_assets.registry import S0RobotSpec, get_robot_spec, list_robots


def _add_ground_and_actuators(spec_obj: S0RobotSpec) -> mujoco.MjModel:
    mspec = mujoco.MjSpec.from_file(str(spec_obj.mjcf_path))
    for act in list(mspec.actuators):
        mspec.delete(act)
    # Add flat ground plane if none exists
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in mspec.worldbody.geoms)
    if not has_plane:
        g = mspec.worldbody.add_geom()
        g.name = "s0_ground"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50.0, 50.0, 0.1]
        g.contype = 1
        g.conaffinity = 1
        g.friction = [1.0, 0.005, 0.0001]
    # Apply per-joint armature & frictionloss and add position/velocity PD actuators
    for j in mspec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE and j.name in spec_obj.all_joint_names:
            grp = spec_obj.actuator_for_joint(j.name)
            j.armature = grp.armature
            if grp.frictionloss > 0:
                j.frictionloss = grp.frictionloss
    for j in spec_obj.all_joint_names:
        grp = spec_obj.actuator_for_joint(j)
        a = mspec.add_actuator()
        a.name = f"pd_{j}"
        a.target = j
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = grp.stiffness
        a.biasprm[1] = -grp.stiffness
        a.biasprm[2] = -grp.damping
        a.forcerange = [-grp.effort_limit, grp.effort_limit]
        a.forcelimited = True
    m = mspec.compile()
    hinges = set(np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))
    passive = hinges.difference(m.actuator_trnid[:, 0])
    if passive:
        raise AssertionError(f"Passive hinges: {[m.joint(i).name for i in passive]}")
    free_jnts = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    for fj in free_jnts:
        adr = int(m.jnt_dofadr[fj])
        if np.any(m.dof_damping[adr : adr + 6] != 0.0) or np.any(m.dof_frictionloss[adr : adr + 6] != 0.0):
            raise AssertionError(
                f"[{spec_obj.name}] Free joint {m.joint(fj).name!r} has non-zero damping/frictionloss: "
                f"damping={m.dof_damping[adr : adr + 6].tolist()}, "
                f"frictionloss={m.dof_frictionloss[adr : adr + 6].tolist()}"
            )
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.timestep = 0.002
    return m


def validate_robot(name: str, sim_steps: int = 100) -> dict:
    spec = get_robot_spec(name)
    m_raw = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))

    # 1. Joint order check
    mj_hinge_joints = [
        m_raw.joint(i).name
        for i in range(m_raw.njnt)
        if m_raw.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if tuple(mj_hinge_joints) != spec.all_joint_names:
        raise AssertionError(
            f"[{spec.name}] Joint order mismatch!\n"
            f"  MJCF ({len(mj_hinge_joints)}): {mj_hinge_joints}\n"
            f"  YAML ({len(spec.all_joint_names)}): {list(spec.all_joint_names)}"
        )

    # 2. Body existence & moving-body check (required by PartyMimic Kinematics)
    moving_bodies = {
        m_raw.body(b).name for b in range(1, m_raw.nbody) if m_raw.body_jntnum[b] > 0
    }
    all_bodies = {m_raw.body(b).name for b in range(1, m_raw.nbody)}
    for group_name, body_list in (
        ("tracked_bodies", spec.tracked_bodies),
        ("sparse5_bodies", spec.sparse5_bodies),
        ("foot_bodies", spec.foot_bodies),
        ("wrist_bodies", spec.wrist_bodies),
        ("com_body", (spec.com_body,)),
    ):
        missing = [b for b in body_list if b not in moving_bodies]
        if missing:
            raise AssertionError(
                f"[{spec.name}] {group_name} not moving bodies in MJCF: {missing} "
                f"(present as fixed: {[b for b in missing if b in all_bodies]})"
            )
    if len(spec.sparse5_bodies) != 6:
        raise AssertionError(f"[{spec.name}] sparse5_bodies must have 6 entries, got {len(spec.sparse5_bodies)}")
    for b in spec.sparse5_bodies:
        if b not in spec.tracked_bodies:
            raise AssertionError(f"[{spec.name}] sparse5 body {b!r} must also be in tracked_bodies")

    # 3. FK standing check & self-collision check
    m = _add_ground_and_actuators(spec)
    d = mujoco.MjData(m)
    q0 = np.array(spec.default_joint_pos_list() + spec.default_auxiliary_joint_pos_list(), dtype=np.float64)
    d.qpos[0:3] = spec.init_pos
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7 : 7 + len(q0)] = q0
    mujoco.mj_forward(m, d)

    # Measure foot min z & settle robot onto ground plane
    foot_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.foot_bodies]
    wrist_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.wrist_bodies]
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec.sparse5_bodies[0])

    # Compute lowest geom z on foot bodies to find exact ground-contact pelvis z
    min_foot_z = float("inf")
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] in foot_ids and (m.geom_contype[gid] or m.geom_conaffinity[gid]):
            gz = float(d.geom_xpos[gid, 2])
            min_foot_z = min(min_foot_z, gz)
    foot_link_z = [float(d.xpos[fid, 2]) for fid in foot_ids]
    pelvis_z_raw = float(d.xpos[pelvis_id, 2])
    wrist_xy = [float(np.linalg.norm(d.xpos[wid, :2] - d.xpos[pelvis_id, :2])) for wid in wrist_ids]

    # Count robot-robot self-collisions at standing pose
    ground_gids = set(np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))

    def self_contacts():
        for c in d.contact:
            if c.geom1 not in ground_gids and c.geom2 not in ground_gids and c.dist < -0.005:
                g1 = m.geom(c.geom1).name or f"geom{c.geom1}"
                g2 = m.geom(c.geom2).name or f"geom{c.geom2}"
                yield g1, g2, round(float(c.dist), 4)

    initial_contacts = list(self_contacts())

    def step_checked():
        mujoco.mj_step(m, d)
        contact = next(self_contacts(), None)
        if contact:
            raise AssertionError(f"[{spec.name}] Self-collision during standing validation: {contact}")

    # 4. Run control steps (50 Hz, 10 x 2ms substeps) of PD standing
    d.ctrl[:] = q0
    max_tilt = 0.0
    for _ in range(sim_steps):
        for _ in range(10):  # 10 * 2ms = 20ms
            step_checked()
        if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
            raise RuntimeError(f"[{spec.name}] NaN/Inf during PD standing validation!")
        # Gravity projection z in pelvis frame
        R = d.xmat[pelvis_id].reshape(3, 3)
        tilt = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        max_tilt = max(max_tilt, tilt)
    final_pelvis_z = float(d.xpos[pelvis_id, 2])
    final_foot_z = [float(d.xpos[fid, 2]) for fid in foot_ids]

    # 5. Optional eval_closed_chain.xml load test
    eval_closed_chain_ok = None
    if spec.eval_mjcf_path is not None:
        m_eval = mujoco.MjModel.from_xml_path(str(spec.eval_mjcf_path))
        d_eval = mujoco.MjData(m_eval)
        mujoco.mj_forward(m_eval, d_eval)
        eval_closed_chain_ok = {
            "path": str(spec.eval_mjcf_path),
            "nq": int(m_eval.nq),
            "nu": int(m_eval.nu),
            "neq": int(m_eval.neq),
        }

    # 6. Validate declared dexterous hand inertia profiles (pure rigid-body inertia, zero geom edits)
    hands_report: dict[str, dict] = {}
    for hname in list_hands(spec.name):
        hspec = get_hand_spec(spec.name, hname)
        with mounted_hand_context(m, d, spec, hspec, object_payload_kg=hspec.default_object_payload_kg) as hinfo:
            mujoco.mj_resetData(m, d)
            d.qpos[0:3] = spec.init_pos
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[7 : 7 + len(q0)] = q0
            d.ctrl[:] = q0
            mujoco.mj_forward(m, d)
            clr = audit_hand_envelope_clearance(m, d, spec, hspec)
            if clr["collision"]:
                raise AssertionError(f"[{spec.name}] Mounted hand {hname!r} collision: {clr}")
            for _ in range(10):
                step_checked()
            if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
                raise RuntimeError(f"[{spec.name}] NaN/Inf with mounted hand {hname!r}!")
            hands_report[hname] = {
                "spec_sha256": hspec.spec_sha256,
                "mass_kg": hspec.mass_kg,
                "sides": hinfo["sides"] if hinfo and "sides" in hinfo else {},
                "nominal_clearance": clr,
            }

    total_mass = float(m_raw.body_mass.sum())
    report = {
        "robot": spec.name,
        "num_joints": spec.num_joints,
        "auxiliary_joint_names": spec.auxiliary_joint_names,
        "total_mass_kg": round(total_mass, 3),
        "init_pelvis_z": round(pelvis_z_raw, 4),
        "final_pelvis_z": round(final_pelvis_z, 4),
        "init_foot_link_z": [round(z, 4) for z in foot_link_z],
        "final_foot_link_z": [round(z, 4) for z in final_foot_z],
        "wrist_horiz_dist": [round(x, 4) for x in wrist_xy],
        "max_tilt_deg": round(float(np.degrees(max_tilt)), 2),
        "self_collisions_gt_5mm": initial_contacts,
        "eval_closed_chain": eval_closed_chain_ok,
        "hands": hands_report,
        "passed": not initial_contacts and final_pelvis_z > 0.5 * spec.morphology.standing_pelvis_z_m and max_tilt < 0.6,
    }
    if not report["passed"]:
        raise AssertionError(f"[{spec.name}] Standing validation failed: {json.dumps(report, indent=2)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate s0_assets MuJoCo models.")
    parser.add_argument("--robot", type=str, default="all", help="Robot name/alias or 'all'")
    parser.add_argument("--steps", type=int, default=50, help="Control steps (50 Hz) for PD standing check")
    args = parser.parse_args()

    targets = list_robots() if args.robot == "all" else [args.robot]
    results = []
    for r in targets:
        rep = validate_robot(r, sim_steps=args.steps)
        results.append(rep)
        print(json.dumps(rep, indent=2))
    print(f"\n[OK] All {len(results)} robot asset(s) passed validation.")


if __name__ == "__main__":
    main()
