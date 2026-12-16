# Articulated evaluation hands

Each directory contains two wrist-local MJCFs and the STL files referenced by those models. Masses are per hand, excluding the robot flange. The two counts give independent degrees of freedom and total simulated hinges. MuJoCo joint equalities retain the vendor couplings. The evaluation adapter provides a torque motor for every hinge, including followers.

| Hand | Upstream GitHub repository | Commit | License | Independent / hinges | Mass (kg) |
| --- | --- | --- | --- | ---: | ---: |
| Unitree Dex3-1 | https://github.com/unitreerobotics/unitree_ros | 42af0795621533717003885bdcbe1c88266a1ce4 | BSD-3-Clause | 7 / 7 | 0.680 |
| BrainCo Revo2 | https://github.com/BrainCoTech/revo2_description | aaba62e6ffa528140332c00cb7a4c6520e1f8332 | Apache-2.0, additional BSD notice retained | 6 / 11 | 0.390 |
| Inspire RH56 | https://github.com/unitreerobotics/unitree_ros | 42af0795621533717003885bdcbe1c88266a1ce4 | BSD-3-Clause | 6 / 12 | 0.580 |
| AgiBot OmniHand Standard | https://github.com/AgibotTech/agilink_omnihand_description | ddd053c4b09bd7eddc0ab28305d9107b49157808 | Apache-2.0 | 10 / 16 | 0.530 |

## Conversion notes

The local XML and YAML files are adaptations for S0. Mesh files are unmodified. Each XML uses a wrist-aligned root with +X distal, +Z toward the index finger and the palm facing −Y on the left or +Y on the right. Palm sites reproduce the S0 virtual frames. G1 uses the H2 palm offset for Inspire and an estimated 115 mm distal, 10 mm inward offset for Revo2. Those two G1 combinations have no training profile. A virtual frame is a reference for control and may differ from the center of a closed grasp.

- **Dex3-1** uses finger bodies and palm geometry from `robots/g1_description/g1_29dof_with_hand_rev_1_0.xml`. The companion URDF supplies the separate palm tensor because the MJCF combines wrist and palm inertias. The 0.69654614 kg source hand is normalized to the G1 profile. Open, closed, power and pinch angles follow the named joints in `harness/env_adapter.py`.
- **Revo2** uses `urdf/revo2_{left,right}_hand.urdf`, including fixed touch pads, with the G1 mounting plane at 41.5 mm. The inertial masses sum to 0.390 kg per side, also confirmed in `revo2_system/urdf` at https://github.com/BrainCoTech/brainco-description commit d93f418a5d915bd4a976cfc7c42b6ec2424ae023. The upstream LICENSE includes a Willow Garage BSD notice.
- **Inspire** uses `robots/g1_description/inspire_hand/DFQ_{left,right}_hand.urdf` and the corresponding G1 meshes. The wrist transform follows the DFQ base joint. Both hands use the H2 target mass, scaled from 0.1917971 kg left and 0.1917902 kg right. The DFQ model represents the RH56 family here. Individual link inertias after scaling are estimates.
- **OmniHand** uses `mjcf/omnihand_{left,right}.xml` and `mjcf/omnihand_asset.xml` with palm tensors from `urdf/omnihand_{left,right}.urdf`. The 48 mm mount follows the A3 wrist mesh boundary. The source combination totals 0.5184 kg before normalization. The vendor's position drives are replaced by the adapter's torque motors. Collision meshes are flattened into the same directory as visual meshes. The abduction links use their visual meshes for collision. Upstream declares Apache-2.0 in `package.xml` and provides no standalone license file. The included LICENSE is the standard Apache 2.0 text.

Where masses are normalized, each link's mass and inertia tensor share the same scale factor. Joint axes, ranges and link lengths follow the sources. Auxiliary zero-mass tip markers are omitted. Collision exclusions cover neighboring links and overlapping thumb joint housings. Friction, damping, armature, torque caps and non-Dex3 presets are simulation settings. They have not been calibrated for hardware.
