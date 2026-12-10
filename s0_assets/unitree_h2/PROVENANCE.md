# Upstream Provenance: `s0_assets/unitree_h2`

- **Source Repository**: https://github.com/wbc-mjlab/wbc-mjlab-extension-h2
- **Base Commit**: `3d9a05d951b49e803d9d2c3555aed29a4b1e4b2b`
- **License**: Apache-2.0 (see [LICENSE](LICENSE))

## Local Files & Notes

- `mjcf/train.xml` and `mjcf/meshes/`: Derived from upstream `h2.xml` and visual/collision meshes, with `head_pitch_joint` and `head_yaw_joint` locked rigidly at 0.0 rad (head links retain full mass/inertia and collision geometry on `torso_link`, aligning all 3 robots to 29-DoF whole-body control).
- `robot.yaml`: Standardized `S0RobotSpec` definition (29 body DoF, reversed ankle kinematic chain where `left/right_ankle_pitch_link` is the terminal foot body).
- `build_roto_asset.sh`: Reproducible script to build a `roto`-compatible 31-DoF asset directory (`s0_assets/unitree_h2/roto/`) using `third_party/roto/tools/`; `MotionLib` maps the 31 retargeted hinges to the 29 training joints by name.
