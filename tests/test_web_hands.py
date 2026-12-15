"""Physical hand assets and live MuJoCo attachment tests."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

import s0_assets.hands as hands
from s0_assets.hands import get_hand_spec
from s0_assets.registry import ASSETS_ROOT, get_robot_spec
from web.hand_adapter import (
    HandController,
    attach_real_hand_to_spec,
    list_available_real_hands,
    load_hand_manifest,
    verify_attached_hand_invariants,
)

ASSETS = ASSETS_ROOT / "hands"
SIDES = ("left", "right")
# Per hand, without the robot's flange. Joint counts include coupled hinges.
HANDS = {
    "dex3_1": (0.680, 7, 0),
    "brainco_revo2": (0.390, 11, 5),
    "inspire_rh56": (0.580, 12, 6),
    "omnihand_std": (0.530, 16, 6),
}
PAIRS = [
    ("unitree_g1", "dex3_1", 0.085),
    ("unitree_g1", "brainco_revo2", 0.085),
    ("unitree_g1", "inspire_rh56", 0.085),
    ("agibot_a3", "omnihand_std", 0.0),
    ("unitree_h2", "inspire_rh56", 0.180),
]


def test_hand_profiles_remain_importable():
    assert Path(hands.__file__) == ASSETS_ROOT / "hands.py"
    assert not list(ASSETS.rglob("*.py"))
    assert get_hand_spec("unitree_g1", "dex3_1").mass_kg == 0.680
    assert list_available_real_hands() == sorted(HANDS)
    for robot in {r for r, _, _ in PAIRS}:
        assert list_available_real_hands(robot) == sorted(h for r, h, _ in PAIRS if r == robot)


@pytest.mark.parametrize("hand_id", HANDS)
def test_packaging(hand_id):
    folder = ASSETS / hand_id
    hand = load_hand_manifest(hand_id)
    assert (folder / "LICENSE").stat().st_size > 0
    assert (folder / "hand_manifest.yaml").is_file()
    assert hand.source_commit in (ASSETS / "PROVENANCE.md").read_text()
    files = set()
    for side in SIDES:
        xml = folder / f"{side}.xml"
        assert xml.is_file() and xml.name == getattr(hand, f"{side}_xml")
        tree = ET.parse(xml)
        meshes = {m.get("name"): m.get("file") for m in tree.findall("asset/mesh")}
        assert set(meshes) == {g.get("mesh") for g in tree.findall(".//geom[@mesh]")}
        files.update(folder / f for f in meshes.values())
    assert files == set((folder / "meshes").iterdir())


@pytest.mark.parametrize("hand_id", HANDS)
@pytest.mark.parametrize("side", SIDES)
def test_standalone_hand(hand_id, side):
    hand = load_hand_manifest(hand_id)
    model = mj.MjModel.from_xml_path(str(ASSETS / hand_id / f"{side}.xml"))
    mass, hinges, coupled = HANDS[hand_id]
    assert model.njnt == hinges and model.neq == coupled
    assert model.body_mass.sum() == pytest.approx(mass, rel=0.05)
    assert model.opt.timestep == pytest.approx(0.002)
    assert np.all(model.dof_armature >= 0.0001)
    assert np.all(model.dof_damping >= 0.05)
    active = (model.geom_contype != 0) & (model.geom_conaffinity != 0)
    assert set(model.geom_bodyid[active]) == set(range(1, model.nbody))
    assert np.allclose(model.geom_friction[active], [1, 0.005, 0.0001])
    names = getattr(hand, f"joints_{side}")
    assert names == [model.joint(i).name for i in range(hinges)]
    assert set(hand.presets) == {"open", "close", "pinch", "power_grasp", "relaxed"}
    for preset in hand.presets.values():
        assert set(preset[side]) == set(names)
        for name, angle in preset[side].items():
            low, high = model.joint(name).range
            assert low <= angle <= high

    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert data.ncon == 0
    for integrator in (mj.mjtIntegrator.mjINT_EULER, mj.mjtIntegrator.mjINT_IMPLICITFAST):
        model.opt.integrator = integrator
        mj.mj_resetData(model, data)
        mj.mj_step(model, data, nstep=100)
        assert data.time == pytest.approx(0.2)
        assert not data.warning.number.any()
        assert np.isfinite(data.qpos).all() and np.max(np.abs(data.qvel)) < 1

    # Check physical index placement and flexion independently of the virtual palm site.
    index = [name for name in names if "index" in name][-1]
    for mode in ("open", "close"):
        data.qpos[:] = [hand.presets[mode][side][name] for name in names]
        mj.mj_forward(model, data)
        pos = data.xanchor[model.joint(index).id].copy()
        if mode == "open":
            assert pos[0] > 0.12 and pos[2] > 0
            start = pos
        else:
            assert (pos[1] - start[1]) * (-1 if side == "left" else 1) > 0.015

    data.qpos[:] = [hand.presets["pinch"][side][name] for name in names]
    mj.mj_forward(model, data)
    tips = [
        [g for g in np.flatnonzero(active) if digit in model.body(model.geom_bodyid[g]).name][-1]
        for digit in ("thumb", "index")
    ]
    assert 0 <= mj.mj_geomDistance(model, data, *tips, 0.02, None) < 0.008


def _robot_spec(robot):
    spec = get_robot_spec(robot)
    path = spec.eval_mjcf_path if robot == "agibot_a3" else spec.mjcf_path
    mspec = mj.MjSpec.from_file(str(path))
    if robot != "agibot_a3":
        # The two training models get their body motors from the runtime.
        for name in spec.joint_names:
            group = spec.actuator_for_joint(name)
            mspec.joint(name).armature = group.armature
            motor = mspec.add_actuator(
                name=f"motor_{name}", target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                ctrllimited=True, ctrlrange=[-group.effort_limit, group.effort_limit],
            )
            motor.gainprm[0] = 1
    return spec, mspec


@pytest.mark.parametrize("robot,hand_id,flange", PAIRS)
def test_attached_hand(robot, hand_id, flange):
    spec, mspec = _robot_spec(robot)
    body_actuators = len(mspec.actuators)
    body_constraints = len(mspec.equalities)
    meta = attach_real_hand_to_spec(mspec, spec, hand_id)
    model = mspec.compile()
    model.opt.timestep = 0.002
    mass, hinges, coupled = HANDS[hand_id]
    assert model.nu == body_actuators + 2 * hinges
    assert model.neq == body_constraints + 2 * coupled
    if robot == "agibot_a3":
        assert model.neq > 0 and body_constraints == 6
        assert np.count_nonzero(model.eq_type == mj.mjtEq.mjEQ_CONNECT) == 6
    audit = verify_attached_hand_invariants(model, spec, hand_id, meta)
    assert audit["mass_err_pct"] <= 5
    assert audit["active_collision_geoms"] >= 2 * (1 + hinges)
    assert audit["palm_pos_err_mm"] <= 2
    assert audit["palm_ori_err_deg"] <= 1
    assert meta["expected_total_distal_mass_kg"] == pytest.approx(flange + mass)
    for side in SIDES:
        body = model.body(meta[f"target_body_{side}"])
        assert body.mass[0] == pytest.approx(flange)
        assert np.allclose(body.ipos, meta["flange_com_m"])
        assert np.allclose(body.inertia, meta["flange_diag_inertia"])
        assert audit["sides"][side]["mass_kg"] == pytest.approx(mass + flange)
        assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{side}_hand_collision") == -1

    data = mj.MjData(model)
    controller = HandController(model, hand_id, meta)
    hand = load_hand_manifest(hand_id)
    names = meta["left_joint_names"] + meta["right_joint_names"]
    joints = [model.joint(name).id for name in names]
    q, v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    actuators = [model.actuator(f"motor_{name}").id for name in names]
    assert np.array_equal(model.actuator_trnid[actuators, 0], joints)
    assert np.allclose(model.actuator_ctrlrange[actuators], [-hand.torque_limit, hand.torque_limit])
    for mode, steps in (("open", 10), ("close", 90), ("pinch", 75), ("power_grasp", 60), ("open", 75)):
        target = np.array([
            hand.presets[mode][side][n] for side in SIDES for n in meta[f"{side}_joint_names"]
        ]).reshape(2, hinges)
        for side in SIDES:
            controller.set_preset(side, mode)
        start = np.linalg.norm(data.qpos[q].reshape(2, hinges) - target, axis=1)
        for _ in range(steps):
            torques = controller.compute_pd_torques(data)
            assert set(torques) == set(actuators)
            assert np.max(np.abs(data.ctrl[actuators])) <= hand.torque_limit
            assert not data.ctrl[:body_actuators].any()
            mj.mj_step(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            assert np.max(np.abs(data.qvel[v])) < 35
        end = np.linalg.norm(data.qpos[q].reshape(2, hinges) - target, axis=1)
        if np.any(start > 0.1):
            assert np.all(end < 0.5 * start)
        if mode == "power_grasp":
            # Same-hand finger contacts must never leak into external grasp-contact force.
            assert controller.get_finger_contact_force(data, "left") == 0.0
            assert controller.get_finger_contact_force(data, "right") == 0.0
    assert data.time == pytest.approx(0.62)
    assert not data.warning.number.any()


def test_controller_contact_and_invariants():
    spec, mspec = _robot_spec("unitree_g1")
    meta = attach_real_hand_to_spec(mspec, spec, "dex3_1")
    with pytest.raises(ValueError, match="already attached"):
        attach_real_hand_to_spec(mspec, spec, "dex3_1")
    probe = mspec.worldbody.add_body(name="probe", mocap=True, pos=[0, 0, 3])
    probe.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], contype=1, conaffinity=1)
    model = mspec.compile()
    data = mj.MjData(model)
    controller = HandController(model, "dex3_1", meta)
    controller.apply(data, {"left": "closed", "right": "relaxed"})
    ctrl = data.ctrl.copy()
    controller.apply(data, {"left": "hold", "right": "hold"})
    assert np.array_equal(data.ctrl, ctrl)
    mj.mj_forward(model, data)
    assert controller.get_finger_contact_force(data, "left") == 0
    tip = model.body("left_hand_index_1_link").id
    data.mocap_pos[0] = data.xipos[tip] - 0.018 * data.xmat[tip].reshape(3, 3)[:, 1]
    mj.mj_forward(model, data)
    assert controller.get_finger_contact_force(data, "left") > 0
    assert controller.get_finger_contact_force(data, "right") == 0
    assert controller.get_finger_contact_force(data, "left", {model.body("probe").id}) == 0

    wrist = model.body(meta["target_body_left"]).id
    model.body_mass[wrist] += 0.17
    with pytest.raises(AssertionError, match="distal mass"):
        verify_attached_hand_invariants(model, spec, "dex3_1", meta)
    model.body_mass[wrist] -= 0.17
    model.site("left_virtual_palm").pos[0] += 0.003
    with pytest.raises(AssertionError, match="palm error"):
        verify_attached_hand_invariants(model, spec, "dex3_1", meta)
    model.site("left_virtual_palm").pos[0] -= 0.003
    model.geom_contype[model.geom_bodyid == tip] = 0
    with pytest.raises(AssertionError, match="collision"):
        verify_attached_hand_invariants(model, spec, "dex3_1", meta)
