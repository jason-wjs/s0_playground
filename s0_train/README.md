# s0_train — Sparse-Keypoint Whole-Body Control

`s0_train` wraps [`PartyMimic`](https://github.com/Roboparty/PartyMimic) (MuJoCo-Warp + Differentiable World Model + 32-step BPTT) with robot-agnostic `sparse5` curricula and a lossless pure-`float32` compact `MotionLib`.

## Lossless Pure-`float32` Compact `MotionLib`

At corpus scale (`~325k` clips / `> 2.15e8` frames @ 50 Hz = `1,200–1,435 h`), storing precomputed rotation matrices and velocities requires ~80 GB VRAM per GPU. With `PM_COMPACT_MOTION=1` (auto-enabled above 10M frames):

- **Resident state**: `root_p (N,3) fp32` + `root_quat (N,4) fp32` + `q (N,J) fp32` + `clip_id (N,) int32` + `frame_bin (N,) int32` + `ref_contact (N,F) uint8` + per-clip `ref_floor (C,F) fp32` = **154.3 B/frame** (**~30–34 GB** per H100).
- **Exact parity**: `root_R`, `root_v`, `root_w`, `qd`, `root_v_local`, `root_w_local`, and `root_gz` are computed on-the-fly on indexed training batches with `< 4e-7` parity under `torch.compile(fullgraph=True)`.
- **Fast binary cache**: Pass `--motion-cache <dir>` to stream-build an atomic, full-fingerprint flat-binary cache for fast 2×H100 startup.

## Two-Stage Training Commands (`2×H100 --pipeline`)

```bash
# Stage 1: MoCap Pretraining (60k iters, ~2.0 h on 2xH100; auto sets --lr_decay_iters 60000 & morphology --wrist_payload)
PM_COMPACT_MOTION=1 PM_LAZY_FK=1 TORCHINDUCTOR_COMPILE_THREADS=8 \
uv run s0-train --robot unitree_g1 --interface sparse5 --stage 1 \
  --motion-dir /path/to/motion_data/unitree_g1 \
  --motion-manifest /path/to/motion_data/unitree_g1/train_manifest_s1.json \
  --motion-cache /path/to/motion_data/caches/unitree_g1_s1 \
  --log-dir runs/unitree_g1_s1 --iterations 60000 --pipeline

# Stage 2: Balanced Loco-Manipulation Post-Training (15k iters, ~0.6 h on 2xH100; --synth_ratio 0.12)
PM_COMPACT_MOTION=1 PM_LAZY_FK=1 TORCHINDUCTOR_COMPILE_THREADS=8 \
uv run s0-train --robot unitree_g1 --interface sparse5 --stage 2 \
  --init runs/unitree_g1_s1/last.pt \
  --motion-dir /path/to/motion_data/unitree_g1 \
  --motion-manifest /path/to/motion_data/unitree_g1/train_manifest_s2.json \
  --motion-cache /path/to/motion_data/caches/unitree_g1_s2 \
  --log-dir runs/unitree_g1_s2 --iterations 15000 --pipeline
```

## 5-Dimension Held-Out Benchmark & Sim2Sim Evaluation

```bash
# Full 5D evaluation on exported ONNX (add --closed-chain for agibot_a3, --fast-proxy for quick screening)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
uv run python scripts/eval_benchmark.py \
  --robot agibot_a3 --closed-chain \
  --manifest /path/to/motion_data/agibot_a3/heldout_manifest.json \
  --synth-dir /path/to/motion_data/agibot_a3/agent_synth \
  --checkpoints A3-S2=runs/deploy/agibot_a3/policy_s2.onnx \
  --tier1 --eval-5d --out-dir runs/eval/agibot_a3_5d
```

Produces `benchmark.json`, `benchmark_table.md`, `wall_clock_vs_error.png`, and failure contact sheets covering 5 evaluation dimensions: MoCap tracking + LAFAN1 generalization, stillness & hardware safety (`TorqueSat`, `SelfColl`, `ActRate`, `HF>8Hz`, `FootYaw`), `0/10/20 ms` control-latency sweeps, morphology-scaled wrist payload + lateral push disturbance recovery, and zero-leakage `agent_synth` loco-manipulation accuracy.

## Closed-Loop Task Rollouts (Unitree G1 + Dex3, Online `agent_synth`)

<p align="center">
  <img src="assets/locomanip_agent_synth_2x2.webp" width="100%" alt="Closed-loop LocoManiLab task rollouts on Unitree G1 with Dex3 hands tracking online agent_synth Sparse5 targets">
</p>

*Selected closed-loop LocoManiLab simulation rollouts on Unitree G1 with Dex3 hands (`can`, `fridge`, `apple`, `drawer`). A scripted public-tool controller generates online `agent_synth` Sparse5 targets tracked by the Stage-2 v3 ONNX policy with relaxed idle hands (`0` self-collisions). These examples demonstrate the interface available to frontier LLM agents.*

## Cross-Embodiment 5D ONNX Sim2Sim Benchmark

| Robot & Policy | Physics Chain | Mean Err (mm / %H) | Comp (%) | KP Pos / Ori | Still Slip (mm/s) | ActRate / HF>8Hz | 100STYLE | BONES-SEED | LAFAN1 | MotionDecode | Unseen Loco-Manip (Comp / KP / Ori) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Unitree G1** `S1-60k` | MuJoCo-Open | **19.6** / `1.52%` | **98.3%** | 21.9 / 3.54° | 27.09 | **1.78** / `0.41%` | 21.2 / 100% | 15.2 / 99.1% | 26.2 / 95.0% | 15.7 / 99.2% | `100%` / `18.7 mm` / `3.91°` |
| **Unitree G1** `S2-v3-15k` | MuJoCo-Open | **20.0** / `1.55%` | **98.7%** | **19.9** / **3.79°** | **1.52** | **1.96** / `0.56%` | 22.7 / 100% | **15.8 / 100%** | **26.1 / 95.0%** | **15.5** / 99.6% | **`100%` (160) / `4.9 mm` / `1.75°`** |
| **AgiBot A3** `S1-60k` | **MuJoCo-Closed** | **23.3** / `1.34%` | **95.2%** | 26.4 / 3.57° | **0.53** | **1.67** / `0.35%` | 23.4 / 100% | 19.5 / 98.1% | 39.0 / 83.8% | **11.4** / 98.8% | `100%` / — / `2.45°` |
| **AgiBot A3** `S2-v3-15k` | **MuJoCo-Closed** | **25.2** / `1.45%` | **94.1%** | **24.9** / 3.92° | **0.74** | **1.96** / `0.62%` | 26.6 / 100% | 22.1 / 96.2% | **39.0** / 81.2% | 13.2 / **98.8%** | **`100%` (158) / `5.8 mm` / `1.37°`** |
| **Unitree H2** `S1-60k` | MuJoCo-Open | 27.7 / `1.51%` | 94.8% | 32.6 / 4.36° | 1.00 | **2.71** / `1.12%` | 25.1 / 100% | 24.9 / 100% | 48.4 / 80.0% | 12.5 / 99.2% | `100%` / `15.2 mm` / `2.06°` |
| **Unitree H2** `S2-v3-15k` | MuJoCo-Open | **26.5** / `1.45%` | **96.2%** | **28.0** / **4.10°** | **0.82** | **3.38** / `1.88%` | 26.6 / 100% | **24.7** / 97.1% | **41.7 / 88.8%** | 12.8 / 98.8% | **`100%` (148) / `6.8 mm` / `1.55°`** |

*(All six deployed ONNX policies achieve `100%` completion under wrist-payload + lateral-push disturbances, `100%` Stage-2 v3 synthetic reference-tracking completion across all `466/466` held-out 8-family clips—distinct from closed-loop object-task or autonomous LLM success—`<= 0.49%` torque saturation, and `<= 0.17%` self-collision.)*
