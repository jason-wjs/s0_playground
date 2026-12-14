# s0_data — Physically Feasible Retargeting & Loco-Manipulation Synthesis

`s0_data` builds multi-embodiment humanoid training libraries across **Unitree G1 (29 DoF)**, **AgiBot A3 (29 DoF body)**, and **Unitree H2 (29 DoF body, locked neck)** with verified physical feasibility and zero-leakage train/held-out splits.

<p align="center">
  <img src="assets/retarget_feasibility_3x4.webp" width="100%" alt="Physically feasible whole-trajectory SQP retargeting across G1, A3, and H2">
</p>

<p align="center">
  <img src="assets/agent_synth_3x8.webp" width="100%" alt="Data-driven agent_synth v3 Loco-Manipulation synthesis (8 families) across G1, A3, and H2">
</p>

## 1. Whole-Trajectory SQP Retargeting (`s0_data/retarget`)

Uses [`third_party/roto`](../third_party/roto) (exterior visual-mesh 426-slot surface binding + C++ BLASFEO/HPIPM whole-trajectory SQP) enforcing hard joint-range, joint-velocity, ground-clearance (`z ≥ 0`), and self-collision constraints with Froude $\sqrt{s}$ time scaling.

| Robot | Scale vs G1 | Stationary Train Clips (`30 Hz`) | Held-Out Chunks (`258` Captures) | Self-Collision (p50 / p95 / p99) | Floor Penetration (p50 / p95 / p99) |
|---|---:|---:|---:|---:|---:|
| **Unitree G1** (29 DoF) | `1.000×` | `322,967` (`1,196.6 h`) | `481` | `0.0 / 0.0 / 0.0 mm` | `0.0 / 0.0 / 0.0 mm` |
| **AgiBot A3** (29 DoF) | `1.313×` | `324,128` (`1,374.3 h`) | `481` | `0.0 / 0.0 / 0.0 mm` | `0.0 / 0.0 / 0.0 mm` |
| **Unitree H2** (29 DoF) | `1.387×` | `328,447` (`1,435.7 h`) | `481` | `0.0 / 0.0 / 0.0 mm` | `0.0 / 0.0 / 0.0 mm` |

### Build Surface Bindings & Zero-Leakage Splits

```bash
# 1. Build exterior visual-mesh G1 -> target robot bindings (426 surface slots)
(cd third_party/roto && uv run python ../../s0_data/retarget/bind_g1_to_robot.py --all)

# 2. Generate zero-leakage capture/SHA-256 stratified train & held-out splits
uv run s0-splits \
  --catalog /path/to/dataset_catalog.csv \
  --output-dir /path/to/splits --seed 42

# 3. Sharded whole-trajectory SQP retargeting (crash/timeout isolated, resumable)
third_party/roto/.venv/bin/python s0_data/retarget/g1_to_roto.py \
  --robot agibot_a3 \
  --split-json /path/to/splits/train.json \
  --data-root /path/to/source_motions \
  --output-dir /path/to/out/agibot_a3 \
  --subsets lafan1,100style,bones_seed,augmentation,motion_decode \
  --workers 20 --shard-id 0 --num-shards 10 --clip-timeout 360
```

## 2. Data-Driven Object-Centric Loco-Manipulation Synthesis (`s0_data/agent_synth` v3)

Synthesizes physically verified `sparse5` loco-manipulation trajectories across **8 families / 29 stages** using a unified continuous-gait & arm-intent core (`core/`) parameterized by per-robot `s0_assets/<robot>/motion_prior.json` (mined from retargeted MoCap via `s0_data/agent_synth/mining/fit_prior.py`) and solved via `roto`'s 18-slot 6D SQP solver (`0.00 mm` max self-collision, floor penetration, and joint-limit violation across all `4,662` accepted clips):

| Robot | Requested | Solved (`roto` SQP) | Train / Held-Out Split | Max Self-Coll / Floor Pen / Limit Viol |
|---|---:|---:|---:|---:|
| **Unitree G1** | `1,600` (`200 × 8`) | `1,600` (`100.0%`) | `1,440` / `160` | `0.00 mm` / `0.00 mm` / `0.00°` |
| **AgiBot A3** | `1,600` (`200 × 8`) | `1,586` (`99.1%`) | `1,428` / `158` | `0.00 mm` / `0.00 mm` / `0.00°` |
| **Unitree H2** | `1,600` (`200 × 8`) | `1,476` (`92.3%`) | `1,328` / `148` | `0.00 mm` / `0.00 mm` / `0.00°` |

- **`loco_stop`** (5): `walk_to_stop`, `turn_in_place`, `step_adjust`, `micro_shuffle`, `lateral_sidestep`
- **`crouch_reach`** (4): `crouch_pick_place`, `torso_lean_reach`, `floor_crouch_lift`, `overhead_high_reach`
- **`bimanual_carry`** (3): `bimanual_carry_walk`, `lift_and_hold`, `bimanual_carry_turn`
- **`articulated_interact`** (4): `linear_slide_pull_push`, `hinge_arc_open`, `hinge_arc_vert`, `retreat_pull_interact`
- **`dexterous_bimanual`** (2): `bimanual_asymmetric_stabilize`, `wrist_reorient_place`
- **`push_loco`** (2): `bimanual_push_walk`, `one_hand_door_pass`
- **`static_balance`** (4): `static_hold_bimanual`, `narrow_stance_reach`, `single_leg_balance`, `handover_wait_receive`
- **`composite_task`** (5): `walk_adjust_pick_carry`, `walk_drawer_handover`, `turn_walk_lift_turn`, `walk_door_walk`, `adjust_pick_carry_hold`

```bash
uv run s0-synth \
  --robot agibot_a3 \
  --output-dir work/synth_v3/agibot_a3 \
  --families loco_stop crouch_reach bimanual_carry articulated_interact dexterous_bimanual push_loco static_balance composite_task \
  --num-clips-per-type 200 --workers 48 --heldout-fraction 0.10
```

Outputs disjoint `train/` & `heldout/` clip directories alongside `train_synth_manifest.json`, `heldout_synth_manifest.json`, and `synth_summary.json`.

## 3. Teaser Rendering

```bash
MUJOCO_GL=egl uv run python scripts/render_teaser.py \
  --mode retarget --config retarget_cfg.json --out s0_data/assets/retarget_feasibility_3x4.webp
```
