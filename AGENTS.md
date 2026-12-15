# AGENTS.md

Operating constraints for coding agents working in `s0_playground`.

## Frozen Contracts

- **Single Source of Truth (`s0_assets/<robot>/robot.yaml`)**: All supported robots (`unitree_g1`, `agibot_a3`, `unitree_h2`) expose a unified 29-DoF `S0RobotSpec`. Actuators, PD gains, reflected armatures, joint frictionloss, and morphology metadata must stay consistent across GPU training (`registry.py`), asset validation (`validate.py`), and CPU MuJoCo Sim2Sim (`runner.py`).
- **`sparse5` 51D Interface**: Fixed 6-body order `(pelvis, torso/head, left_wrist, right_wrist, left_ankle, right_ankle)` with `W=10` future window and `H=10` history at 50 Hz.
- **Standalone Deployment Bundle (`policy.onnx` + `policy.yaml`)**: `s0_bridge/runtime/` must remain zero-PyTorch and pass CPU MuJoCo Sim2Sim (including AgiBot A3 `--closed-chain`).
- **Isolated `roto` & Lazy Simulator Imports**: `s0_data/agent_synth/dsl.py`, `s0_data/agent_synth/__init__.py`, and `harness/__init__.py` must stay lazy with zero `roto`, `mujoco`, `robosuite`, or `locomanilab` imports at module import time.
- **Public Harness Boundary & Logical Grip State**: Keep the 5-tool MCP schema, `obs["hands"][side]` keys, and public `grip` enum (`open`, `closed`, `power`, `pinch`, `lateral`) strictly zero-leakage and backward-compatible. `relaxed` is an internal idle/walking Dex3 posture only; public `grip="open"` denotes the logical commanded grasp state, never overrides active grasps or explicit `grip="open"`, and stays selectable via `relaxed_idle_hands`.

## Module Boundaries

- `s0_assets/`: Robot specs, `motion_prior.json`, `hands.yaml`, MJCFs (`train.xml`, `eval_closed_chain.xml`), `roto` bindings, asset validator.
- `s0_data/`: `retarget/` (`roto` whole-trajectory SQP + zero-leakage splits) and `agent_synth/` (data-driven 8-family Object-Centric Loco-Manipulation DSL, unified `core/`, `online.py` compiler, and `roto` 6D-slot SQP).
- `s0_train/`: `sparse5` interface, curricula presets, and lossless compact-float32 PartyMimic engine.
- `s0_bridge/`: ONNX export, zero-PyTorch runtime, ZMQ `agent_api`, headless MuJoCo Sim2Sim, and fail-closed Sim2Real hardware runners.
- `harness/`: Dual-clock 50 Hz LocoManiLab execution session (`session.py`), opt-in non-blocking streaming (`streaming.py`), zero-leakage MCP broker/server (`broker.py`, `mcp_server.py`), verifier (`verifier.py`), and CLI (`cli.py`).

## Verification Gates

Run before committing changes:

```bash
# Main env (Python 3.12, offline & MuJoCo assets)
uv run s0-validate-assets --robot all
uv run pytest tests/test_compact_motion.py tests/test_bridge_safety.py tests/test_agent_synth_v2.py tests/test_motion_prior.py tests/test_hand_spec_and_dex_eval.py tests/test_harness_online_dsl.py
MUJOCO_GL=egl uv run pytest tests/test_render_teaser.py

# LocoManiLab env (Python 3.11, native harness & streaming contracts; pin Stage-2 v3 policy explicitly)
S0_POLICY_YAML=/path/to/unitree_g1_s2_v3/policy_s2.yaml MUJOCO_GL=egl \
  pytest tests/test_harness_contracts.py tests/test_harness_streaming.py
```

For policy changes, evaluate real exported ONNX bundles in CPU MuJoCo (`scripts/eval_benchmark.py --eval-5d`; pass `--closed-chain` for `agibot_a3`). Never weaken evaluator thresholds or drop held-out subsets to pass a candidate.

## Development Harness

Start with [the workflow](docs/development/workflow.md) and `uv run s0-dev --help`.
Freeze the job, split manifests, parent bundle and gates before trials.
Keep evaluators, assets, runtime, teachers and accepted policies unchanged.
Never tune on held-out data. Local comparisons do not authorize deployment or release.
