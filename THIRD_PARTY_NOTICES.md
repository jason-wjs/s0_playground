# Third-Party Notices & Upstream Provenance

`s0_playground` integrates and builds upon several open-source projects using a layered provenance model:

- **Git Submodules (`third_party/`)** for standalone toolchains with isolated runtimes.
- **Vendored & Adapted Source** for core training engines modified to support robot-agnostic `S0RobotSpec` registries.
- **Derived Robot Descriptions** retaining upstream licenses alongside reproducible conversion scripts.
- **Python Package Dependencies (`pyproject.toml`)** installed from upstream distributions without redistribution.

---

## 1. Git Submodules (`third_party/`)

### `third_party/roto` — Whole-Trajectory Motion Retargeting
- **Upstream**: [qiayuanl/roto](https://github.com/qiayuanl/roto)
- **Pinned Commit**: `1f715f3891b9ca5178818079d50aa68139ea9634`
- **License**: Apache-2.0 (see `third_party/roto/LICENSE` and `third_party/roto/THIRD_PARTY_NOTICES.md` for BLASFEO, HPIPM, UMR, PARC, and robot asset notices).
- **Integration**: Runs in its own isolated Python 3.14 / C++ environment via `s0_data/retarget/bind_g1_to_robot.py` and `s0_data/retarget/g1_to_roto.py`. Supports `unitree_g1`, `agibot_a3` (`a3_ultra_t3d0`), and `unitree_h2` (via external `--robot s0_assets/unitree_h2/roto`).

---

## 2. Vendored & Adapted Source

### `s0_train/engines/partymimic/` — PartyMimic Training Engine
- **Upstream**: [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic)
- **Base Commit**: `b8836053acb2f096477b896dd5231e498f073aa9`
- **License**: MIT License (full text in [s0_train/engines/partymimic/LICENSE](s0_train/engines/partymimic/LICENSE)).
- **Upstream Heritage**: PartyMimic is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT) and incorporates portions of [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao, MIT) and [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (ETH Zurich, Chong Zhang, MIT).
- **Local Modifications**: Generalized body/foot/wrist/joint lookup from hardcoded G1/RP1 names to `S0RobotSpec`, added SparseToBody (`arXiv:2612.09664`) Stage-2 agentic-editing post-training rewards, future repeat-pad, and keypoint perturbation hooks. See [s0_train/engines/partymimic/UPSTREAM.md](s0_train/engines/partymimic/UPSTREAM.md).

---

## 3. Derived Robot Descriptions (`s0_assets/`)

### `s0_assets/unitree_g1/`
- **Upstream**: `mjlab.asset_zoo.robots.unitree_g1` ([mujocolab/mjlab](https://github.com/mujocolab/mjlab), Unitree G1 description under BSD-3-Clause) and [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (`5fb92297ab4fe3d86629d9f0c635334791bb0d5f`).
- **Integration**: Referenced directly from the installed `mjlab` package (no meshes redistributed in this repository).

### `s0_assets/unitree_h2/`
- **Upstream**: [wbc-mjlab/wbc-mjlab-extension-h2](https://github.com/wbc-mjlab/wbc-mjlab-extension-h2)
- **Base Commit**: `3d9a05d951b49e803d9d2c3555aed29a4b1e4b2b`
- **License**: Apache-2.0 (see [s0_assets/unitree_h2/LICENSE](s0_assets/unitree_h2/LICENSE) and [s0_assets/unitree_h2/PROVENANCE.md](s0_assets/unitree_h2/PROVENANCE.md)).

### `s0_assets/agibot_a3/`
- **Upstream**: [AgibotTech/aimrt_mujoco_sim_a3](https://github.com/AgibotTech/aimrt_mujoco_sim_a3)
- **Base Commit**: `7607ed518ac17d661a6c1928b8b23ea402923a25`
- **License**: Mulan Permissive Software License v2 (Mulan PSL v2, see [s0_assets/agibot_a3/LICENSE](s0_assets/agibot_a3/LICENSE) and [s0_assets/agibot_a3/PROVENANCE.md](s0_assets/agibot_a3/PROVENANCE.md)).
- **Local Modifications**: Open-chain training MJCF (`mjcf/train.xml`) generated reproducibly from official closed-chain `mjcf/eval_closed_chain.xml` via `s0_assets/agibot_a3/build_open_chain_mjcf.py` (strips closed-chain rod subtrees/equality constraints and locks the 2 neck joints for 29-DoF whole-body training).

---

## 4. Python Dependencies & External Datasets (Not Redistributed)

- Core dependencies (`mjlab`, `mujoco`, `mujoco-warp`, `warp-lang`, `torch`, `onnx`, `onnxruntime`, `pyzmq`) are installed via `uv` under their respective upstream licenses.
- Motion capture datasets (BONES-SEED, PARC, LAFAN1, AMASS/SMPL-X) are not redistributed in this repository and remain subject to their respective upstream dataset licenses.

---

## 5. Architectural & Algorithmic References

- **SparseToBody / ParseToBody** (`arXiv:2612.09664`): Stage-2 agentic-editing post-training recipe, synthetic static/crouch/narrow-stance/single-leg clips, and Eq. (2) horizontal drift correction governor.
- **ScaleBFM** ([zengweishuai/ScaleBFM](https://github.com/zengweishuai/ScaleBFM)): Modular package separation (`assets` / `data` / `train` / `bridge`).
- **motion_tracking** ([Axellwppr/motion_tracking](https://github.com/Axellwppr/motion_tracking)): Sim2Real UDP/ONNX deployment runner pattern for Unitree G1.
- **sonic_for_a3** ([AgibotTech/sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3), `0311d712e3d6febbafd58dcb8b09417e4b2a3bb1`): AgiBot A3 T3.0 AimRT/iceoryx HAL joint mapping and standing PD reference.
