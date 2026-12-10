# AGENTS.md

Operating constraints for coding agents working in `s0_playground`.

## Frozen Contracts

- **Single Source of Truth (`s0_assets/<robot>/robot.yaml`)**: All supported robots (`unitree_g1`, `agibot_a3`, `unitree_h2`) expose a unified 29-DoF `S0RobotSpec`. Actuators, PD gains, reflected armatures, joint frictionloss, and morphology metadata must stay consistent across GPU training (`registry.py`), asset validation (`validate.py`), and CPU MuJoCo Sim2Sim (`runner.py`).
- **`sparse5` 51D Interface**: Fixed 6-body order `(pelvis, torso/head, left_wrist, right_wrist, left_ankle, right_ankle)` with `W=10` future window and `H=10` history at 50 Hz.
- **Standalone Deployment Bundle (`policy.onnx` + `policy.yaml`)**: `s0_bridge/runtime/` must remain zero-PyTorch and pass CPU MuJoCo Sim2Sim (including AgiBot A3 `--closed-chain`).
- **Isolated `roto` Environment**: `s0_data/agent_synth/dsl.py` and `s0_data/agent_synth/__init__.py` must stay lazy with zero `roto`, `mujoco`, or eager `numpy`/`scipy` imports before BLAS pinning.

## Module Boundaries

- `s0_assets/`: Robot specs, MJCFs (`train.xml`, `eval_closed_chain.xml`), `roto` bindings, asset validator.
- `s0_data/`: `retarget/` (`roto` whole-trajectory SQP + zero-leakage splits) and `agent_synth/` (6-family Object-Centric Loco-Manipulation DSL + `roto` 6D-slot SQP).
- `s0_train/`: `sparse5` interface, curricula presets, and lossless compact-float32 PartyMimic engine.
- `s0_bridge/`: ONNX export, zero-PyTorch runtime, ZMQ `agent_api`, headless MuJoCo Sim2Sim, and fail-closed Sim2Real hardware runners.

## Verification Gates

Run before committing changes:

```bash
uv run s0-validate-assets --robot all
uv run pytest tests/test_compact_motion.py tests/test_bridge_safety.py tests/test_agent_synth_v2.py
MUJOCO_GL=egl uv run pytest tests/test_render_teaser.py
```

For policy changes, evaluate real exported ONNX bundles in CPU MuJoCo (`scripts/eval_benchmark.py --eval-5d`; pass `--closed-chain` for `agibot_a3`). Never weaken evaluator thresholds or drop held-out subsets to pass a candidate.
