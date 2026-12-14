# s0_playground

System-0 Playground: a unified, modular whole-body humanoid controller suite built for **agentic loco-manipulation**, physically feasible retargeting, and Sim2Real deployment across multiple humanoid embodiments.

> **s0_playground** unifies whole-trajectory SQP retargeting ([`roto`](https://github.com/qiayuanl/roto)), data-driven 8-family Object-Centric Loco-Manipulation synthesis ([SparseToBody](https://chongyang-99.github.io/SparseToBody/) + per-robot `motion_prior.json` + `roto` 6D-slot SQP), differentiable world-model BPTT tracking ([`PartyMimic`](https://github.com/Roboparty/PartyMimic)), 5-dimension Sim2Sim evaluation, and zero-PyTorch ONNX / Sim2Real deployment under a single morphology-agnostic **`sparse5`** (51D/frame) 6D keypoint interface — supporting **Unitree G1 (29 DoF)**, **AgiBot A3 (29 DoF body, open + closed-chain)**, and **Unitree H2 (29 DoF body, locked neck)**.

<p align="center">
  <img src="https://img.shields.io/badge/Robots-G1_%7C_A3_%7C_H2_(29_DoF)-1f5fbf?style=flat-square" alt="Supported robots">
  <img src="https://img.shields.io/badge/Retarget-roto_SQP-2e7d32?style=flat-square" alt="roto SQP retargeter">
  <img src="https://img.shields.io/badge/Engine-PartyMimic_(MuJoCo--Warp)-c62828?style=flat-square" alt="PartyMimic engine">
  <img src="https://img.shields.io/badge/Interface-sparse5_6D_Keypoints-6a1b9a?style=flat-square" alt="sparse5 interface">
</p>

---

## Cross-Embodiment 5D Held-Out Benchmark (Real ONNX · CPU MuJoCo Sim2Sim)

Evaluated end-to-end with exported ONNX policies in headless CPU MuJoCo (`scripts/eval_benchmark.py --eval-5d`) across `481` held-out chunks (`258` zero-leakage source captures across 100STYLE, BONES-SEED, LAFAN1, and MotionDecode) plus `148–160` unseen `agent_synth_v3` (8-family / 29-stage) loco-manipulation tasks for Stage-2 v3 (and `91–102` v2 tasks for Stage-1 reference). AgiBot A3 open-chain policies are evaluated zero-shot on the full **Closed-Chain** (`eval_closed_chain.xml`) parallel-bar linkage model:

| Robot & Policy | Physics Chain | Mean Err (mm / %H) | Comp (%) | LAFAN1 (%) | MotionDecode (%) | Still Slip (mm/s) | ActRate (rad/s) / HF>8Hz | 20 ms Lat / Disturb | Unseen Loco-Manip (Comp / Body / KP / Ori) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Unitree G1** `Stage-1` | MuJoCo-Open | **19.6** / `1.52%` | **98.3%** | **95.0%** | `99.2%` | 27.09 | **1.78** / `0.41%` | **100%** / **100%** | `100%` / `18.2 mm` / `18.7 mm` / `3.91°` |
| **Unitree G1** `Stage-2 v3` | MuJoCo-Open | **20.0** / `1.55%` | **98.7%** | **95.0%** | **99.6%** | **1.52** | **1.96** / `0.56%` | **100%** / **100%** | **`100%` (160) / `5.8 mm` / `4.9 mm` / `1.75°`** |
| **AgiBot A3** `Stage-1` | **MuJoCo-Closed** | **23.3** / `1.34%` | **95.2%** | **83.8%** | `98.8%` | **0.53** | **1.67** / `0.35%` | **100%** / **100%** | `100%` / `17.5 mm` / — / `2.45°` |
| **AgiBot A3** `Stage-2 v3` | **MuJoCo-Closed** | **25.2** / `1.45%` | **94.1%** | **81.2%** | **98.8%** | **0.74** | **1.96** / `0.62%` | `87.5%` / **100%** | **`100%` (158) / `7.8 mm` / `5.8 mm` / `1.37°`** |
| **Unitree H2** `Stage-1` | MuJoCo-Open | 27.7 / `1.51%` | 94.8% | 80.0% | `99.2%` | 1.00 | **2.71** / `1.12%` | **100%** / **100%** | `100%` / `18.3 mm` / `15.2 mm` / `2.06°` |
| **Unitree H2** `Stage-2 v3` | MuJoCo-Open | **26.5** / `1.45%` | **96.2%** | **88.8%** | `98.8%` | **0.82** | **3.38** / `1.88%` | `87.5%` / **100%** | **`100%` (148) / `9.1 mm` / `6.8 mm` / `1.55°`** |

*(All six deployed ONNX policies achieve `<= 0.49%` torque saturation, `<= 0.17%` self-collision, `100%` disturbance recovery under morphology-scaled wrist payload + lateral push, `100%` unseen 8-family loco-manipulation completion (`466/466` Stage-2 v3 held-out tasks across G1/A3/H2), and `<= 1.6e-5` PyTorch-to-ONNX numerical parity.)*

---

## Modules

### `s0_data` — Physically Feasible Retargeting & Loco-Manipulation Synthesis

- **`s0_data/retarget`**: Whole-trajectory SQP retargeting via [`third_party/roto`](third_party/roto) (`bind_g1_to_robot.py` exterior visual-mesh 426-slot binding + `g1_to_roto.py` sharded cluster pipeline + `splits.py` zero-leakage capture/SHA-256 stratified splitting), enforcing hard joint-range, joint-velocity, ground-clearance (`z ≥ 0`), and self-collision constraints with Froude $\sqrt{s}$ time scaling.
- **`s0_data/agent_synth` (v3)**: Data-driven Object-Centric Loco-Manipulation synthesizer sharing a unified continuous-gait & arm-intent core (`core/`) between offline synthesis (`dsl.py`) and real-time LLM/agent compilation (`online.py`), parameterized by per-robot `s0_assets/<robot>/motion_prior.json` mined from retargeted MoCap (`mining/`). Covers **8 task families / 29 stages** (`loco_stop`, `crouch_reach`, `bimanual_carry`, `articulated_interact`, `dexterous_bimanual`, `push_loco`, `static_balance`, `composite_task`) compiled via `roto`'s 18-slot 6D SQP solver (`4,662 / 4,800` clips solved across G1/A3/H2 with `0.00 mm` max self-collision and floor penetration) and disjoint train/held-out manifests.

See **[s0_data/README.md](s0_data/README.md)** for full dataset preparation, cluster sharding, synthesis, and visualization commands.

<p align="center">
  <img src="s0_data/assets/retarget_feasibility_3x4.webp" width="100%" alt="Physically feasible whole-trajectory SQP retargeting across Unitree G1, AgiBot A3, and Unitree H2">
</p>

<p align="center">
  <img src="s0_data/assets/agent_synth_3x8.webp" width="100%" alt="Data-driven agent_synth v3 Loco-Manipulation synthesis (8 families) across Unitree G1, AgiBot A3, and Unitree H2">
</p>

### `s0_train` — Sparse-Keypoint Whole-Body Control

- Trains morphology-agnostic `sparse5` policies via [`PartyMimic`](https://github.com/Roboparty/PartyMimic) (MuJoCo-Warp + Differentiable World Model + 32-step BPTT) with a lossless pure-`float32` compact `MotionLib` (`154 B/frame` ≈ 30–34 GB VRAM for `> 1,100 h` corpora) and streaming flat-binary disk caches.
- **Stage 1 (`60k iters`, ~`2.0 h` on 2×H100)**: Large-scale MoCap pretraining with complete cosine LR decay (`--lr_decay_iters == --iterations`), morphology-calibrated `--wrist_payload` (`1.5 / 2.0 / 3.0 kg`), contact rewards, and actuator/contact domain randomization.
- **Stage 2 (`15k iters`, ~`0.6 h` on 2×H100)**: Balanced loco-manipulation post-training with dual-pool `agent_synth` mixing (`--synth_ratio 0.12`), body/root retention (`w_body_scale=0.70`, `w_root_xy_scale=0.65`), online 6D keypoint perturbations (`1.2 cm / 0.04 rad`), Future Repeat-Pad (`0.25`), stance-foot anti-slip, and tracking-gated stillness damping.

See **[s0_train/README.md](s0_train/README.md)** for training, cache pre-warming, and 5D benchmark commands.

<p align="center">
  <img src="s0_train/assets/tracking_sparse5_3x4.webp" width="100%" alt="Closed-loop MuJoCo Sim2Sim sparse5 tracking across Unitree G1, AgiBot A3 (Closed-Chain), and Unitree H2">
</p>

### `s0_bridge` — ONNX Runtime, Sim2Sim & Sim2Real Deployment

- Self-contained ONNX + YAML export (`s0-export-onnx`) with automatic PyTorch vs ONNX Runtime parity verification.
- Zero-PyTorch runtime (`s0_bridge/runtime/`), live ZMQ `agent_api` with Eq. (2) drift control, headless CPU MuJoCo Sim2Sim (`s0-eval-sim2sim`, open-chain and AgiBot A3 closed-chain), and fail-closed hardware runners for **Unitree G1** (SDK2/UDP) and **AgiBot A3** (AimRT/iceoryx T3.0 HAL).

See **[s0_bridge/README.md](s0_bridge/README.md)** for export, Sim2Sim, and hardware runner instructions.

---

## Repository Layout & Quick Start

```text
s0_playground/
├── s0_assets/    # SSOT robot.yaml + motion_prior.json + MJCFs + exterior-projected roto bindings (G1, A3, H2)
├── s0_data/      # retarget (roto SQP + zero-leakage splits) + agent_synth v3 (prior mining, unified core/, 8-family DSL)
├── s0_train/     # sparse5 interface + two-stage curricula + lossless compact-float32 PartyMimic engine
├── s0_bridge/    # ONNX export + zero-PyTorch runtime + ZMQ agent_api + Sim2Sim + Sim2Real runners
├── scripts/      # eval_benchmark.py (5D evaluator) + render_teaser.py (multi-cell WebP renderer)
├── tests/        # Asset, compact MotionLib, bridge safety, retarget, agent_synth, and renderer tests
└── third_party/
    └── roto/     # git submodule (isolated Python 3.14 + C++ BLASFEO/HPIPM SQP retargeter)
```

```bash
# 1. Install main training/deployment env (Python 3.12) + isolated roto SQP env (Python 3.14)
uv sync --python 3.12
git submodule update --init third_party/roto && (cd third_party/roto && uv sync)

# 2. Validate all 3 robot assets in MuJoCo (joint order, FK, self-collision, PD standing)
uv run s0-validate-assets --robot all

# 3. Run unit & integration test suites
uv run pytest tests/test_compact_motion.py tests/test_bridge_safety.py tests/test_agent_synth_v2.py tests/test_motion_prior.py
MUJOCO_GL=egl uv run pytest tests/test_render_teaser.py
```

## Adding a New Robot

1. Create `s0_assets/<robot_name>/robot.yaml` and `mjcf/train.xml` (plus optional `mjcf/eval_closed_chain.xml`).
2. Build its `roto` surface binding at `s0_assets/<robot_name>/roto/` (`bind_g1_to_robot.py`).
3. Verify with `uv run s0-validate-assets --robot <robot_name>`.
4. Run the standard `s0_data → s0_train → s0_bridge` pipeline with zero core code changes.

## Upstream Provenance & Licenses

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for pinned upstream commits, licenses, and integration boundaries (`roto`, `PartyMimic`, `mjlab`, `wbc-mjlab-extension-h2`, `aimrt_mujoco_sim_a3`).
