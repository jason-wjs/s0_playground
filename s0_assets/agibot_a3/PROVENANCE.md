# Upstream Provenance: `s0_assets/agibot_a3`

- **Source Repository**: https://github.com/AgibotTech/aimrt_mujoco_sim_a3
- **Base Commit**: `7607ed518ac17d661a6c1928b8b23ea402923a25`
- **License**: Mulan Permissive Software License v2 (see [LICENSE](LICENSE))

## Local Files & Rebuild

- `mjcf/eval_closed_chain.xml` and `mjcf/{meshes,collision_meshes}/`: Official closed-chain A3 T3.0 MuJoCo model (31 serial axes + 6 closed-chain rod loops).
- `mjcf/train.xml`: Open-chain 29-DoF training model (strips closed-chain rod subtrees/equality constraints and locks the 2 neck joints), generated reproducibly by:
  ```bash
  uv run python s0_assets/agibot_a3/build_open_chain_mjcf.py
  ```
- For whole-trajectory retargeting, `s0_data` uses `third_party/roto`'s built-in `a3_ultra_t3d0` asset and maps its 31 hinges to the 29 training joints by name in `s0_train/engines/partymimic/motion.py` (`MotionLib`) and `scripts/render_teaser.py`.
