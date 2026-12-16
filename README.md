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

Evaluated end-to-end with exported ONNX policies in headless CPU MuJoCo (`scripts/eval_benchmark.py --eval-5d`) across `481` held-out chunks (`258` zero-leakage source captures across 100STYLE, BONES-SEED, LAFAN1, and MotionDecode) plus `160` unseen `agent_synth_v3` tasks for Unitree G1 Stage-2 v3, `159` (A3) and `155` (H2) unseen `agent_synth_v4` tasks for paired Stage-2 v3 & v4 evaluations (and `91–102` v2 tasks for Stage-1 reference). AgiBot A3 open-chain policies are evaluated zero-shot on the full **Closed-Chain** (`eval_closed_chain.xml`) parallel-bar linkage model:

| Robot & Policy | Physics Chain | Mean Err (mm / %H) | Comp (%) | LAFAN1 (%) | MotionDecode (%) | Still Slip (mm/s) | ActRate (rad/s) / HF>8Hz | 20 ms Lat / Disturb | Unseen Loco-Manip (Comp / Body / KP / Ori) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Unitree G1** `Stage-1` | MuJoCo-Open | **19.6** / `1.52%` | **98.3%** | **95.0%** | `99.2%` | 27.09 | **1.78** / `0.41%` | **100%** / **100%** | `100%` / `18.2 mm` / `18.7 mm` / `3.91°` |
| **Unitree G1** `Stage-2 v3` | MuJoCo-Open | **20.0** / `1.55%` | **98.7%** | **95.0%** | **99.6%** | **1.52** | **1.96** / `0.56%` | **100%** / **100%** | **`100%` (160) / `5.8 mm` / `4.9 mm` / `1.75°`** |
| **AgiBot A3** `Stage-1` | **MuJoCo-Closed** | **23.3** / `1.34%` | **95.2%** | **83.8%** | `98.8%` | **0.53** | **1.67** / `0.35%` | **100%** / **100%** | `100%` / `17.5 mm` / — / `2.45°` |
| **AgiBot A3** `Stage-2 v3` | **MuJoCo-Closed** | **25.2** / `1.45%` | **94.1%** | **81.2%** | **98.8%** | **0.74** | **1.96** / `0.62%` | `87.5%` / **100%** | **`100%` (159) / `7.8 mm` / `5.7 mm` / `1.50°`** |
| **AgiBot A3** `Stage-2 v4` *(RC)* | **MuJoCo-Closed** | **24.4** / `1.40%` | `93.9%` | `80.0%` | `98.4%` | **0.56** | `2.41` / `0.90%` | **100%** / **100%** | **`100%` (159) / `6.8 mm` / `4.6 mm` / `1.27°`** |
| **Unitree H2** `Stage-1` | MuJoCo-Open | 27.7 / `1.51%` | 94.8% | 80.0% | `99.2%` | 1.00 | **2.71** / `1.12%` | **100%** / **100%** | `100%` / `18.3 mm` / `15.2 mm` / `2.06°` |
| **Unitree H2** `Stage-2 v3` | MuJoCo-Open | `26.5` / `1.45%` | **96.2%** | **88.8%** | **98.8%** | **0.82** | `3.38` / `1.88%` | `87.5%` / **100%** | **`100%` (155) / `11.3 mm` / `7.7 mm` / `2.08°`** |
| **Unitree H2** `Stage-2 v4` *(RC)* | MuJoCo-Open | **25.5** / `1.39%` | **96.1%** | `87.5%` | **98.8%** | `1.09` | **2.25** / **`0.99%`** | **100%** / **100%** | **`100%` (155) / `8.8 mm` / `6.0 mm` / `1.56°`** |

*(All deployed ONNX policies achieve `<= 0.50%` torque saturation, `<= 0.15%` self-collision, `100%` disturbance recovery under morphology-scaled wrist payload + lateral push, `0.00%` palm-envelope self-collision across `agent_synth_v4` held-out clips, and `<= 1.6e-5` PyTorch-to-ONNX numerical parity. `Stage-2 v4 (RC)` bundles are archived separately alongside retained `v3` defaults after one-shot `s0-dev` L2 paired evaluation: A3 `v4` cut mounted-hand + 1 kg arrival deficit from `-10.70 pp` to `-0.63 pp` (`+15.1 pp` loaded `@25mm` to `71.7%`), and H2 `v4` flipped 5D HardGates `6/7 -> 7/7` while cutting `ActRate` `-33.4%` and `HF>8Hz` `-47.3%`; see [docs/development/v4_case_study.md](docs/development/v4_case_study.md) for full `s0-dev` verdicts and remaining Dex gates.)*

---

## Modules

### `s0_data` — Physically Feasible Retargeting & Loco-Manipulation Synthesis

- **`s0_data/retarget`**: Whole-trajectory SQP retargeting via [`third_party/roto`](third_party/roto) (`bind_g1_to_robot.py` exterior visual-mesh 426-slot binding + `g1_to_roto.py` sharded cluster pipeline + `splits.py` zero-leakage capture/SHA-256 stratified splitting), enforcing hard joint-range, joint-velocity, ground-clearance (`z ≥ 0`), and self-collision constraints with Froude $\sqrt{s}$ time scaling.
- **`s0_data/agent_synth` (v4)**: Data-driven Object-Centric Loco-Manipulation synthesizer sharing a unified continuous-gait & arm-intent core (`core/`) between offline synthesis (`dsl.py`) and real-time LLM/agent compilation (`online.py`), parameterized by per-robot `s0_assets/<robot>/motion_prior.json` mined from retargeted MoCap (`mining/`). Covers **8 task families / 29 stages** (`loco_stop`, `crouch_reach`, `bimanual_carry`, `articulated_interact`, `dexterous_bimanual`, `push_loco`, `static_balance`, `composite_task`) compiled via `roto`'s 18-slot 6D SQP solver with $C^2$-smooth free-wrist palm-envelope clearance (`4,706 / 4,800 = 98.04%` solved across G1/A3/H2 with `0.00%` hand-envelope collision and `0.00 mm` floor penetration) and deterministic disjoint train / dev / held-out manifests.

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
  <img src="s0_train/assets/locomanip_agent_synth_2x2.webp" width="100%" alt="Closed-loop LocoManiLab task rollouts on Unitree G1 with Dex3 hands tracking online agent_synth Sparse5 targets">
</p>

*Selected closed-loop LocoManiLab simulation rollouts on Unitree G1 with Dex3 hands (`can`, `fridge`, `apple`, `drawer`). A scripted public-tool controller generates online `agent_synth` Sparse5 targets tracked by the Stage-2 v3 ONNX policy with relaxed idle hands (`0` self-collisions). These examples demonstrate the closed-loop interface available to frontier LLM agents.*

### `s0_bridge` — ONNX Runtime, Sim2Sim & Sim2Real Deployment

- Self-contained ONNX + YAML export (`s0-export-onnx`) with automatic PyTorch vs ONNX Runtime parity verification.
- Zero-PyTorch runtime (`s0_bridge/runtime/`), live ZMQ `agent_api` with Eq. (2) drift control, headless CPU MuJoCo Sim2Sim (`s0-eval-sim2sim`, open-chain and AgiBot A3 closed-chain), and fail-closed hardware runners for **Unitree G1** (SDK2/UDP) and **AgiBot A3** (AimRT/iceoryx T3.0 HAL).

See **[s0_bridge/README.md](s0_bridge/README.md)** for export, Sim2Sim, and hardware runner instructions.

### `harness` — Frontier Agent Execution & LocoManiLab MCP Harness

- Dual-clock 50 Hz execution session (`harness/session.py`) connecting `OnlineSparse5Compiler` → `AgentCommandGovernor` → `Sparse5RuntimePolicy` → `NativeLocoManiLabEnv` (supporting both deterministic `paused=True` and real-time 50 Hz `paused=False` idle-hold modes).
- Zero-leakage 5-tool UNIX-socket broker & stdio MCP server (`harness/broker.py`, `harness/mcp_server.py`: `robot_observe`, `robot_perceive`, `robot_perceive_region`, `robot_execute`, `robot_finish`), plus opt-in non-blocking `StreamingSession` (`harness/streaming.py`: `check`, `chain`, `dispatch`, `status`, `replace`, `stop`).
- Internal `relaxed` Dex3 idle/walking hand posture (`relaxed_idle_hands=True` by default, legacy `open` selectable via `relaxed_idle_hands=False`) with compiler arm-intent gating, smooth pre-grasp auto-opening, ramp cancellation on interruption, and strict protection of active grasps and explicit `grip` commands.
- Layered offline/native episode verifier & Fast-RUA SFT exporter (`harness/verifier.py`, `harness/cli.py`). Simulator imports remain lazy so the package imports cleanly without LocoManiLab installed; pass `S0_POLICY_YAML=/path/to/policy_s2.yaml` (e.g. Stage-2 v3) and `S0_LOCOMANILAB_ROOT` when running native simulation tasks.

### `s0_dev` — Development Harness V1

- Controlled, ledger-backed policy development CLI (`s0-dev preflight / run / status / compare`) enforcing strict train/dev/held-out split isolation (canonical capture ancestry, SHA-256, and symlink resolution), bounded training overrides (including 3D Steiner distal wrist-payload DR `--wrist_payload_offset` and `--w_action_rate`), GPU/wall-clock budgeting with PGID orphan recovery, and fail-closed paired L2 acceptance gates.
- See **[docs/development/workflow.md](docs/development/workflow.md)**, **[docs/development/skills/](docs/development/skills/)** (`robot_motion_data.md`, `motion_diagnosis.md`, `policy_development.md`), and **[docs/development/v4_case_study.md](docs/development/v4_case_study.md)**.

### `web` — Interactive Viser Playground & Real Vendor Hands

- Interactive browser simulator (`s0-web`) pairing `OnlineSparse5Compiler` + `Sparse5RuntimePolicy` + 4 real vendor dexterous hand MJCFs (`dex3_1`, `brainco_revo2`, `inspire_rh56`, `omnihand_std`) across 8 physical MuJoCo tabletop/loco-manipulation scenes (`8/8` physical Oracles passing, `0/92` false positives) and multi-driver agent execution (`llm_api`, `cli_agent`, `scripted`).

---

## Repository Layout & Quick Start

```text
s0_playground/
├── s0_assets/    # SSOT robot.yaml + motion_prior.json + hands.yaml + 4 vendor hand MJCFs + roto bindings (G1, A3, H2)
├── s0_data/      # retarget (roto SQP + zero-leakage splits) + agent_synth v4 (palm-envelope clearance, core/, dsl.py, online.py)
├── s0_train/     # sparse5 interface + two-stage curricula + 3D Steiner wrist DR + compact-float32 PartyMimic engine
├── s0_bridge/    # ONNX export + zero-PyTorch runtime + ZMQ agent_api + Sim2Sim + Dex suite + Sim2Real runners
├── s0_dev/       # Development Harness V1 (preflight, serial ledger runner, fail-closed paired compare, CLI)
├── web/          # Interactive Viser playground, 8 MuJoCo scenes, B-Web-1/2 benchmarks, multi-driver agent layer
├── harness/      # Dual-clock LocoManiLab execution session, zero-leakage MCP broker, opt-in streaming, verifier
├── docs/         # Development Harness V1 workflow, domain skills, job templates, and v4 case study
├── scripts/      # eval_benchmark.py (5D evaluator) + render_teaser.py (multi-cell WebP renderer)
├── tests/        # Asset, compact MotionLib, bridge safety, s0_dev, agent_synth, web, harness, and renderer tests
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
MUJOCO_GL=egl uv run pytest tests/test_s0_dev.py tests/test_distal_payload_dr.py tests/test_agent_synth_clearance.py tests/test_compact_motion.py tests/test_bridge_safety.py tests/test_agent_synth_v2.py tests/test_motion_prior.py tests/test_hand_spec_and_dex_eval.py tests/test_harness_online_dsl.py tests/test_web_core.py tests/test_web_hands.py tests/test_web_scenes.py tests/test_web_drivers.py tests/test_web_integration.py
MUJOCO_GL=egl uv run pytest tests/test_render_teaser.py

# 4. (Optional, inside a LocoManiLab Python 3.11 env) Run native harness & streaming contract tests
S0_POLICY_YAML=/path/to/unitree_g1_s2_v3/policy_s2.yaml MUJOCO_GL=egl \
  pytest tests/test_harness_contracts.py tests/test_harness_streaming.py
```

## Adding a New Robot

1. Create `s0_assets/<robot_name>/robot.yaml` and `mjcf/train.xml` (plus optional `mjcf/eval_closed_chain.xml`).
2. Build its `roto` surface binding at `s0_assets/<robot_name>/roto/` (`bind_g1_to_robot.py`).
3. Verify with `uv run s0-validate-assets --robot <robot_name>`.
4. Run the standard `s0_data → s0_train → s0_bridge` pipeline with zero core code changes.

## Upstream Provenance & Licenses

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for pinned upstream commits, licenses, and integration boundaries (`roto`, `PartyMimic`, `mjlab`, `wbc-mjlab-extension-h2`, `aimrt_mujoco_sim_a3`).
