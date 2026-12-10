#!/usr/bin/env python3
"""Prepare a clean Unitree H2 MJCF for ``third_party/roto`` asset building.

Reads ``s0_assets/unitree_h2/mjcf/train.xml`` and writes
``s0_assets/unitree_h2/roto/h2_retarget.xml`` with:
- ``meshdir="../mjcf/meshes/"`` (no mesh duplication)
- stripped sites, sensors, contact excludes, and legacy collision primitives
  (``roto/tools/build_colliders.py`` rebuilds convex-hull colliders from visual meshes)
- ``<custom>`` block containing ``velocity_limit/<joint>`` numerics derived from
  the Unitree H2 motor SKUs (N7520-22: 20 rad/s, N7520-14: 32 rad/s,
  N5020: 37 rad/s, W4010: 22 rad/s — matching mjlab G1/H2 actuator tables).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_MJCF = HERE / "mjcf" / "train.xml"
OUT_DIR = HERE / "roto"
OUT_MJCF = OUT_DIR / "h2_retarget.xml"

# Unitree motor peak angular velocity (rad/s) matching g1_retarget.xml & H2 motor SKUs
_VEL_LIMIT_RULES: tuple[tuple[str, float], ...] = (
    (r".*_hip_(roll|pitch)_joint$", 20.0),    # N7520-22
    (r".*_knee_joint$", 20.0),                # N7520-22
    (r".*_hip_yaw_joint$", 32.0),             # N7520-14
    (r"^waist_yaw_joint$", 32.0),             # N7520-14
    (r".*_ankle_(roll|pitch)_joint$", 37.0),  # N5020 / dual N5020
    (r"^waist_(roll|pitch)_joint$", 37.0),    # dual N5020
    (r"^head_(pitch|yaw)_joint$", 37.0),      # N5020
    (r".*_shoulder_(pitch|roll|yaw)_joint$", 37.0),  # N5020
    (r".*_elbow_joint$", 37.0),               # N5020
    (r".*_wrist_roll_joint$", 37.0),          # N5020
    (r".*_wrist_(pitch|yaw)_joint$", 22.0),   # W4010
)


def _velocity_limit_for(joint_name: str) -> float:
    for pattern, limit in _VEL_LIMIT_RULES:
        if re.fullmatch(pattern, joint_name):
            return limit
    raise KeyError(f"No velocity limit rule for H2 joint {joint_name!r}")


def _strip_children(elem: ET.Element) -> None:
    to_remove: list[ET.Element] = []
    for child in elem:
        if child.tag in ("site", "sensor", "contact"):
            to_remove.append(child)
        else:
            _strip_children(child)
    for child in to_remove:
        elem.remove(child)


def main() -> None:
    tree = ET.parse(SRC_MJCF)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", "../mjcf/meshes/")

    # Strip sites, sensors, contact excludes, and legacy collision primitives
    _strip_children(root)

    # Restore the 2 official H2 neck hinges for 31-DoF retargeting if train.xml locked them for 29-DoF training
    _NECK_HINGES: dict[str, dict[str, str]] = {
        "head_pitch_link": {"name": "head_pitch_joint", "pos": "0 0 0", "axis": "0 1 0", "range": "-0.5236 0.83775"},
        "head_yaw_link": {"name": "head_yaw_joint", "pos": "0 0 0", "axis": "0 0 1", "range": "-1.7453 1.7453"},
    }
    for body in root.iter("body"):
        spec_j = _NECK_HINGES.get(body.attrib.get("name", ""))
        if spec_j is not None and not any(j.attrib.get("name") == spec_j["name"] for j in body.findall("joint")):
            insert_idx = 1 if len(body) > 0 and body[0].tag == "inertial" else 0
            body.insert(insert_idx, ET.Element("joint", spec_j))

    # Ensure every moving body has an explicit <inertial> (pelvis in h2.xml relied on pelvis_collision sphere)
    for body in root.iter("body"):
        if body.find("inertial") is None:
            inertial = ET.Element("inertial", pos="0 0 0", mass="2.14466", diaginertia="0.0054903 0.0054903 0.0054903")
            body.insert(0, inertial)

    # Remove old <custom> if present and append velocity_limit/<joint> numerics
    for old_custom in list(root.findall("custom")):
        root.remove(old_custom)

    hinge_names: list[str] = []
    for jnt in root.iter("joint"):
        name = jnt.attrib.get("name")
        if not name or jnt.attrib.get("type", "hinge") == "free":
            continue
        if "range" not in jnt.attrib:
            raise ValueError(f"Hinge joint {name!r} missing range attribute in {SRC_MJCF}")
        hinge_names.append(name)

    if len(hinge_names) != 31:
        raise RuntimeError(f"Expected 31 H2 retarget hinges (including 2 neck joints), got {len(hinge_names)}")
    if "head_pitch_joint" not in hinge_names or "head_yaw_joint" not in hinge_names:
        raise RuntimeError(f"Missing H2 neck hinges in generated retarget MJCF: {hinge_names}")

    custom = ET.SubElement(root, "custom")
    for name in hinge_names:
        ET.SubElement(
            custom,
            "numeric",
            name=f"velocity_limit/{name}",
            data=str(_velocity_limit_for(name)),
        )

    ET.indent(tree, space="  ")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tree.write(OUT_MJCF, encoding="utf-8", xml_declaration=False)
    print(f"[prepare_roto_mjcf] wrote {OUT_MJCF} ({len(hinge_names)} hinges)")


if __name__ == "__main__":
    main()
