"""Generate open-chain training MJCF for AgiBot A3 from official aimrt_mujoco_sim_a3 robot.xml.

Transforms the bench-calibrated closed-chain A3 model into a MuJoCo-Warp friendly 29-DoF open-chain
training model while preserving:
- Exact serial link kinematics, masses, and full inertias
- All 65 official shared collision shapes and contact exclusions
- Bench-calibrated motor armature / damping / frictionloss (PFP41/59/78/93/110)

Changes made for GPU RL training (mjlab / PartyMimic):
1. Removes the 6 auxiliary parallel-linkage motor/rod subtrees and <equality> loop constraints.
2. Locks head_yaw_joint and head_pitch_joint (head remains rigid mass on torso -> 29 body DoF,
   matching aimrt_mujoco_sim_a3 pd_stand_angles.json, sonic_for_a3, and SparseToBody Table II).
3. Applies equivalent dual-PFP78 armature (2 * 0.0085 = 0.017) and damping/frictionloss to the
   serial waist roll/pitch and ankle pitch/roll joints.
4. Strips <actuator> and <sensor> tags (mjlab EntityCfg injects BuiltinPositionActuators cleanly).
5. Sets explicit contype/conaffinity on group-3 collision geoms and removes compiler meshdir assumptions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

AUX_BODIES = {
    "left_waist_motor_Link",
    "right_waist_motor_Link",
    "left_ankle_motor_up_Link",
    "left_ankle_motor_down_Link",
    "right_ankle_motor_up_Link",
    "right_ankle_motor_down_Link",
}

LOCKED_JOINTS = {"head_yaw_joint", "head_pitch_joint"}

# Equivalent serial-joint dynamics for the 6 dual-PFP78 parallel axes (aimrt_mujoco_sim_a3/docs/ASSETS.md)
PARALLEL_EQUIV_DYNAMICS = {
    "waist_roll_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
    "waist_pitch_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
    "left_ankle_pitch_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
    "left_ankle_roll_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
    "right_ankle_pitch_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
    "right_ankle_roll_joint": {"armature": "0.017", "damping": "0.031", "frictionloss": "0.48"},
}


def _prune_body(body: ET.Element) -> None:
    for child in list(body):
        if child.tag == "body":
            if child.attrib.get("name") in AUX_BODIES:
                body.remove(child)
            else:
                _prune_body(child)
        elif child.tag == "joint":
            jname = child.attrib.get("name", "")
            if jname in LOCKED_JOINTS:
                body.remove(child)
            elif jname in PARALLEL_EQUIV_DYNAMICS:
                for k, v in PARALLEL_EQUIV_DYNAMICS[jname].items():
                    child.attrib[k] = v
        elif child.tag == "geom":
            if child.attrib.get("group") == "3":
                # Keep collision geoms active for ground/self-contact (respecting <contact><exclude>)
                child.attrib.setdefault("contype", "1")
                child.attrib.setdefault("conaffinity", "1")


def build_open_chain_mjcf(src_xml: Path, dst_xml: Path) -> None:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.attrib["model"] = "agibot_a3_open_chain"

    # Remove sections not needed in mjlab EntityCfg (actuators/sensors/equality loops)
    for tag in ("actuator", "sensor", "equality"):
        for elem in list(root.findall(tag)):
            root.remove(elem)

    # Fix collision mesh relative paths if still pointing to ../collision_meshes/
    asset = root.find("asset")
    if asset is not None:
        for mesh in asset.findall("mesh"):
            f = mesh.attrib.get("file", "")
            if f.startswith("../collision_meshes/"):
                mesh.attrib["file"] = f.replace("../collision_meshes/", "collision_meshes/", 1)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"Missing <worldbody> in {src_xml}")
    for body in worldbody.findall("body"):
        _prune_body(body)

    ET.indent(tree, space="  ")
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)


def main() -> None:
    mjcf_dir = Path(__file__).resolve().parent / "mjcf"
    src = mjcf_dir / "eval_closed_chain.xml"
    dst = mjcf_dir / "train.xml"
    build_open_chain_mjcf(src, dst)
    print(f"Generated open-chain A3 MJCF: {dst}")


if __name__ == "__main__":
    main()
