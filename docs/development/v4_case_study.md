# Stage-2 v4 Case Study (AgiBot A3 & Unitree H2 under `s0-dev`)

Summary of the first end-to-end production campaign executed under [Development Harness V1](workflow.md) (`s0-dev`), combining `agent_synth_v4` palm-envelope clearance, 3D Steiner distal wrist-payload DR (`--wrist_payload_offset`), and configurable action-rate damping (`--w_action_rate`). All training ran serially on a single H100 (`--gpus 1`, total `5.24 GPU-h` across 6 trials) followed by one-shot paired L2 held-out evaluation (`481` MoCap + `155–159` unseen `agent_synth_v4` clips).

## 1. Upstream Data Fix: `agent_synth_v4` (Zero Training Required)

Adding $C^2$-smooth free-wrist palm-envelope clearance and deterministic `train / dev / heldout` splits eliminated mounted-hand self-collisions across all three embodiments without relaxing SQP feasibility:

| Robot | Hand Profile | Solved Clips | Solve Rate | Hand-Envelope Coll | Floor Pen |
|---|---|---:|---:|---:|---:|
| Unitree G1 | `dex3_1` | 1,587 / 1,600 | 99.19% | **0.00%** | 0.00 mm |
| AgiBot A3 | `omnihand_std` | 1,575 / 1,600 | 98.44% | **0.00%** | 0.00 mm |
| Unitree H2 | `inspire_rh56` | 1,544 / 1,600 | 96.50% | **0.00%** | 0.00 mm |

## 2. AgiBot A3 (`a3_s2_v4_r2`, Closed-Chain `eval_closed_chain.xml` + `omnihand_std`)

- **Budget used**: `2.84 / 3.00 GPU-h` (`3/3` training trials, `1/1` final L2 eval, `0` interruptions).
- **L1 causal isolation (`t1 / t2 / t3`)**:
  - `t1` (`wrist_frame=world`, `1.8 / 0.032`, `wrist_payload=1.6 @ 0.105 m`) eliminated loaded arrival degradation (`d_obj -16.66 -> -4.16 pp` on dev); checkpoint `t1_08k` strictly dominated `t1_12k` on closed-chain jitter (`3.124` vs `3.785 mm`), droop (`5.90` vs `6.44 mm`), and 5D error (`33.17` vs `41.30 mm`).
  - `t2` (`2.2 / 0.026`, `w_action_rate=-0.18`) revealed that sharper wrist kernels under `act_lag=1,4` induce a delayed-feedback limit cycle (`jitter 3.771 mm`, `ScC rec 10.16 mm`).
  - `t3` (`wrist_frame=pelvis`, `1.4 / 0.036`, `w_action_rate=-0.15`) confirmed the mechanism by cutting closed-chain jitter to `2.579 mm` and `ActRate` to `2.237`, while trading off pelvis-frame Z-droop (`8.87 mm`).
- **One-shot L2 paired held-out (`t1_08k` vs retained `v3_prior`, 481 MoCap + 159 synth)**:

| Metric | `v3_prior` (Parent) | `v4` (`t1_08k`) | Delta |
|---|---:|---:|---:|
| `paired_delta_obj_vs_bare_arrival_25mm_pp` | -10.70 pp | **-0.63 pp** | **+10.07 pp** |
| `hand_plus_obj @25mm` / `@15mm` | 56.60% / 26.42% | **71.70% / 39.62%** | **+15.10 / +13.20 pp** |
| `bare_wrist @25mm` / `hand_empty @25mm` | 67.30% / 68.55% | **72.33%** / 68.55% | +5.03 / 0.00 pp |
| `hand_empty world_palm` / `anchor_palm` | 16.34 / 8.71 mm | **15.51 / 6.28 mm** | -0.83 / -2.43 mm |
| `hand_empty Z-droop` / `ori` / `jitter` | 6.00 mm / 1.24° / **2.83 mm** | **5.90 mm** / **1.06°** / 3.12 mm | -0.10 mm / -0.18° / +0.29 mm |
| `5D mean_body_pos_err_mm` / `20ms latency` | 25.25 mm / 87.5% | **24.37 mm / 100.0%** | **-0.88 mm / +12.5 pp** |
| `5D mean_completion_pct` / `LAFAN1` | **94.06%** / **81.25%** | 93.88% / 80.00% | -0.18 / -1.25 pp |
| `5D action_rate_rms` / `stillness_slip` | **1.962** / 0.74 mm/s | 2.407 / **0.56 mm/s** | +0.445 / -0.18 mm/s |
| `agent_synth kp_pos_err` / `Env Coll` | 5.72 mm / 0.00% | **4.57 mm / 0.00%** | **-1.15 mm** |

- **`s0-dev compare --final` verdict**: `REJECT` (fail-closed on `mean_completion_pct 93.88% < 94.0%` [1 clip], `ActRate 2.407 > 2.20`, `Z-droop 5.90 > 4.8 mm`, `jitter 3.12 > 3.0 mm`). `v3_prior` remains the untouched default; `v4` is archived separately for loaded-manipulation tasks.

## 3. Unitree H2 (`h2_s2_v4_r2`, Open-Chain + `inspire_rh56`)

- **Budget used**: `2.40 / 5.00 GPU-h` (`3/3` training trials, `1/1` final L2 eval, `0` interruptions).
- **L1 causal isolation (`t1 / t2 / t3`)**:
  - `t1` (`w_action_rate=-0.18`, `w_root_xy_scale=1.25`, `world 2.0/0.032`) cut dev `ActRate` `-45.0%` (`5.331 -> 2.932`) and eliminated pelvis Z sag (`+4.83 -> -1.71 mm`).
  - `t2` (warm-started from `t1`, `w_action_rate=-0.24`, `w_root_xy_scale=1.60`, `world 2.4/0.025`, `ori 1.8/0.18`) achieved `14/16` DexGates (`ori 1.81° -> 0.73°`, all `6/6` wrench gates passing, `ScB @25mm 12.5 -> 33.3%`).
  - `t3` (fresh Stage-2 from `unitree_h2_s1_pdcal`, `15k` iters) achieved the lowest dev `ActRate` (`2.512`, `HF 1.06%`) but re-developed left-arm droop (`12.47 mm`), proving H2's L/R droop asymmetry (`zL 7.78` vs `zR 3.97 mm` in `t2`) originates in the training corpus and `kp=40` elbow gravity compliance rather than `v3` initialization.
- **One-shot L2 paired held-out (`t2_v4_precise` vs retained `v3`, 481 MoCap + 155 synth)**:

| Metric | `v3` (Parent) | `v4` (`t2_v4_precise`) | Delta |
|---|---:|---:|---:|
| `5D HardGates` | 6/7 FAIL (`err 26.47`) | **7/7 ALL PASSED** | **PASS** |
| `5D mean_body_pos_err_mm` / `20ms latency` | 26.47 mm / 87.5% | **25.50 mm / 100.0%** | **-0.97 mm / +12.5 pp** |
| `5D action_rate_rms` / `HF>8Hz` | 3.381 / 1.88% | **2.252 / 0.99%** | **-33.4% / -47.3%** |
| `5D mean_completion_pct` / `LAFAN1` | 96.17% / 88.75% | 96.10% / 87.50% | -0.07 / -1.25 pp |
| `agent_synth kp_pos_err` / `body_err` | 7.74 / 11.31 mm | **6.00 / 8.80 mm** | **-22.5% / -22.2%** |
| `ScA ori` (`empty / obj`) | 1.81° / 1.58° | **0.73° / 0.63°** | **-1.08° / -0.95°** |
| `ScA Z-droop` (`empty / obj`) | 9.72 / 10.43 mm | **7.78 / 8.54 mm** | **-1.94 / -1.89 mm** |
| `ScB @25mm` (`bare / empty / obj`) | 30.3 / 30.3 / 29.7% | **34.8 / 34.2 / 33.6%** | **+4.5 / +3.9 / +3.9 pp** |
| `ScB obj @15mm` / `anchor_palm_err` | 14.19% / 13.56 mm | **27.10% / 8.20 mm** | **+12.91 pp / -39.5%** |

- **`s0-dev compare --final` verdict**: `REJECT` (fail-closed on stretch Dex thresholds `hand_empty_25mm < 65%`, `world_palm > 18 mm`, `Z-droop 7.78 > 5.0 mm`). `v3` remains intact; `v4` is archived separately.

## 4. Cross-Line Real-Vendor-Hand Validation (`web` `B-Web-1`)

Real articulated vendor-hand MJCF benchmarks (`web/session.py`, `0.00%` self-collision across all 5 pairs):
- **Unitree G1 (`v3`)**: `4/4 PASS` across all three vendor hands (`dex3_1`, `brainco_revo2` `neq=10`, `inspire_rh56` `neq=12`), `0.00%` torque saturation.
- **AgiBot A3 (`v4 × omnihand_std`, closed-chain `neq=18`)**: `4/4 PASS`, `0.00%` saturation; `1_walk_turn_90` pelvis/palm error cut `25.0/18.3 -> 13.9/7.3 mm` (`-44% / -60%`), `2_crouch` pelvis `46.4 -> 37.1 mm`.
- **Unitree H2 (`v4 × inspire_rh56`, `neq=12`)**: `3/4 PASS`, `0.26%` saturation (`4_hold` `pel=2.3 mm / r_palm=8.3 mm`, `2_crouch` `r_palm=28.6 mm`; `3_stepback_arc_pull` under-steps backward by `114 mm` under `-0.24` damping).

## 5. High-Leverage Directions for Stage-2 v5

1. **Decouple world-Z gravity compensation from XY stiffness**: Add a dedicated vertical wrist/palm Z term (or mild gravity feedforward / bilateral mirror augmentation) rather than tightening isotropic `wrist_std`, which avoids delayed-lag limit-cycle jitter on A3 closed-chain while driving both A3 (`5.90 mm`) and H2 (`7.78 mm`) Z-droop strictly below `4.8 mm`.
2. **H2 elbow/shoulder PD calibration & single-leg world-XY lock**: H2's `kp=40` elbow and `single_leg_balance` stepping drift account for most of the remaining `36.4 mm` world-palm error (while `anchor_palm` is already `8.20 mm`).
3. **Closed-chain fine-tuning / residual adaptation for A3**: Incorporating a short closed-chain or impedance-matched adaptation phase removes the `+1.2 mm` open-to-closed jitter amplification.
