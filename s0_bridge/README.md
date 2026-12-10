# s0_bridge — Unified ONNX Runtime, Sim2Sim & Sim2Real Deployment

`s0_bridge` exports trained `s0_train` checkpoints into self-contained, zero-PyTorch ONNX deployment bundles (`policy.onnx` + `policy.yaml`), verifies them in headless CPU MuJoCo Sim2Sim (open-chain and AgiBot A3 closed-chain `eval_closed_chain.xml`), exposes a live ZMQ `agent_api` with Eq. (2) drift control, and provides fail-closed Sim2Real hardware runners.

## Export & Sim2Sim Verification

```bash
# Export ONNX + YAML deployment bundle with automatic PyTorch vs ONNX Runtime parity check
uv run s0-export-onnx \
  --ckpt logs/unitree_g1_s2/last.pt \
  --out deploy/unitree_g1/policy.onnx

# Headless CPU MuJoCo Sim2Sim (Tier-1 stillness/disturbance suite, NPZ replay, or ZMQ agent)
uv run s0-eval-sim2sim --policy deploy/unitree_g1/policy.yaml --mode tier1

# AgiBot A3 official closed-chain Sim2Sim verification (< 0.5 mm loop-closure reset)
uv run s0-eval-sim2sim --policy deploy/agibot_a3/policy.yaml --mode tier1 --closed-chain --strict
```

## Hardware Runners (Sim2Real)

- **Unitree G1** ([sim2real/unitree_g1/README.md](sim2real/unitree_g1/README.md)): 29-slot `g1_bridge.yaml` wire order, ULDP v1 SDK2/UDP bridge, fail-closed freshness & posture guards.
- **AgiBot A3** ([sim2real/agibot_a3/README.md](sim2real/agibot_a3/README.md)): AimRT/iceoryx T3.0 HAL `joint_msgs.msg.Command` 4-group bridge, parallel-mechanism MIT clamping, fail-closed freshness & damping latch.
