# Upstream Provenance: `s0_train/engines/partymimic`

- **Source Repository**: https://github.com/Roboparty/PartyMimic
- **Base Commit**: `b8836053acb2f096477b896dd5231e498f073aa9`
- **License**: MIT License (see [LICENSE](LICENSE))

## Summary of Local Modifications

1. **Robot-Agnostic `S0RobotSpec` Integration**: Removed hardcoded `unitree_g1` / `rp1` body names (`_FEET`, `sparse5_bodies`, `"_wrist_"` heuristics) across `train.py`, `motion.py`, `env.py`, `dr.py`, and `mdp.py`, reading all body/joint/PD metadata from `s0_assets.registry.S0RobotSpec`.
2. **SparseToBody (`arXiv:2612.09664`) Stage-2 Post-Training**: Added configurable tracking weight scaling (`w_body_scale`, `w_root_xy_scale`), ankle 6D tracking (`w_ankle`, `w_ankle_ori`), stance-foot anti-slip (`w_foot_slip`), tracking-gated stillness damping (`w_stillness`), future repeat-pad (`future_pad_prob`), and online keypoint perturbation (`kp_perturb_pos`, `kp_perturb_ori`).
3. **Training Guardrails**: Added `kp_steps > 0` guard for zero-perturbation configs and unified CLI dispatch through `s0_train.cli`.
