# G1+ Sparse5 sequence stability

Run on a compute host with the standard S0 environment. Keep one BLAS thread per worker and size the pool against the cgroup. Leave `outputs/deploy` unchanged.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disabled
policy=outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml
limits=docs/development/stability_limits.json
out=runs/stability
python -m s0_dev.stability --policy "$policy" --split smoke --out "$out/parent" --workers 4 --limits "$limits" --traces
python -m s0_dev.stability --policy "$candidate" --split smoke --out "$out/test" --workers 4 --limits "$limits"
python -m s0_dev.stability_compare "$out/parent" "$out/test" --out "$out/comparison.json"
```

For tracker isolation run both policies with `--fixed "$out/parent/traces"` and fresh output directories. The tape includes the 25 settle ticks, post-governor preview windows, stage boundaries and original endpoints. Rejections, interrupted simulation and missing references count as failures. Missing inputs and evaluator exceptions invalidate a comparison. Keep operator-side traces private from the controller.

## Reference generation

For a paired end-to-end experiment, run the same command and policy in different directories with each of these settings.

| CLI flag | G1+ behavior |
|---|---|
| `--reference baseline` | Current compiler without additional conditioning (default) |
| `--reference flow` | Bound stride length, ease lateral sway, time the weight transfer when backing out of a crouch, blend command transitions and land the swing foot on a stream interruption |
| `--reference flow_odom` | Add short-horizon position feedback using joint encoders, the tracker’s pelvis attitude and sole geometry, plus a bounded lead in future samples during a rapid rise and retreat |

The two experimental modes are also available via `WebSimSession(reference_mode=...)`. Both run before the safety governor and disable its simulator XY feedback. Here B2 refers to the Precision-Mini motion evaluation. Harness V3 has a separate B2 controller and sensor contract that needs independent integration and validation. The motion experiments preserve 29 actions, the 10-tick preview, the original DSL goal and the clock. An interrupted stream can use only the preview already received. The odometry estimate assumes a level floor, accurate attitude and at least one stance foot. It cannot measure simultaneous slip of both feet. Use measured simulation poses for scoring.

Rapid retreat timing applies to a short, predominantly backward automatic step while the torso straightens. Explicit footsteps, world-fixed hand commands, long walks and upright retreats keep their previous gait. For an implicit raised carry, a retreat of more than 11 cm retains its swing clearance even if both feet travel 14 cm or less. Allow at least 340 ms per footfall on a rising carry. Other shuffles keep their minimum transfer time. All speed limits and the original scoring deadline still apply.

Preview lead ramps up over 400 ms and preserves the current sample. The pelvis, torso and both wrists receive the same horizontal lead. Only the relative swing of the two feet changes independently.

When both wrists start above the pelvis and the robot rises while stepping back, the generator also considers the requested rise in pelvis height. It can lift the closing foot up to 3 cm higher. For motions under one second it releases some of the initial delay during transfer. The compiler recomputes that release after retiming and passes it to the preview. These changes require automatic timing, default or higher ankle and base speed limits, and no explicit arm targets.

After a paired inward reach, `flow_odom` can counter the residual lean on the rise with up to 6° of torso pitch and 18 mm of wrist lift. The palms do not rotate with that correction. A rising retreat can begin settling the stance during the commanded wait once all six preview positions are still. Scoring continues to use the original goal and deadline.

For a stationary two-handed descent below 70 cm and more than 4 cm down, the flow compiler lets the shoulders brake earlier. Both hands must have a single inward waypoint in O more than 4 cm above the requested pelvis. The body and hands follow the same phase `u + a u (1 − u)` for normalized time `u`. The advance factor `a` fades from 0.30 at 200 ms of wait to zero at 400 ms. This preserves the endpoints, wait and total duration. Strict timing, explicit waypoint times, recovery and explicit feet bypass the change. If the advance would exceed a speed limit, the compiler retries with the original phase before considering a stretch.

During a stationary single-hand reach in O with the other wrist within 20 cm of its nominal offset, the hips can share up to half the requested forward torso pitch, capped at 12°. The contribution rises smoothly from zero at a requested pelvis height of 63 cm to full strength at 57 cm. This reduces ankle flexion while preserving torso orientation, palm targets and pelvis travel. Explicit ankle commands and two-hand reaches retain their original posture. On recovery the pelvis levels with the torso even when height is omitted.

On a level floor, a stationary hand return to `home` or a recovery eases each planted sole to level (within 3 cm of nominal ankle height). Ankle positions and final headings stay fixed. This prevents a transient tilt at command start from becoming a persistent target during the following hold. Explicit ankle paths, locomotion and a plain wait bypass this adjustment.

In `flow_odom`, a new stationary reach, posture change or recovery can rebalance the pelvis and torso. The controller estimates ankle positions from encoders and pelvis attitude. The ankles must start within 3 cm of each other in height. When the pelvis is more than 20 mm behind their midpoint, the preview eases the body forward. During this correction it can also take out up to 10 mm of lateral offset beyond a 15 mm deadband. The whole correction is limited to 15 mm and 0.85 mm per 50 Hz tick. Neither hand nor foot receives this shift.

When a moving stream pauses, the body and swing foot follow the horizontal path of the last received preview through its tenth future tick (200 ms). The swing foot lowers toward the support plane and rotates toward a level sole. The original stream resumes at its next unconsumed sample. The transition uses only samples already received.

After a pause landing or the end of an automatic walk, idle ticks can ease the reference foot separation toward measured separation. This reduces persistent knee oscillation after short turns. Each foot moves by at most 2 mm per horizontal axis per tick and their midpoint stays fixed. Explicit footstep plans bypass this adjustment, including during a pause. Automatic turns can omit `target_xy`. Pure waits and gaze-only commands preserve the corrections. A new movement splices from the corrected preview once. Both adjustments precede the governor and leave the raw targets and scoring unchanged.

For a stationary crouch below 74 cm with two single-waypoint `inward` targets in O, keeping both wrists high can prevent full knee flexion. In `flow_odom` the height feedback gain rises from 2.5 to 8 as both reference wrists rise from pelvis level to 8 cm above it. Downward compensation is bounded by 9 cm and the existing minimum height.

The planned crouch sets a local pitch adjustment of up to 6° for the torso and wrists at 67 cm. When both reference wrists rise from 18 to 24 cm above the pelvis, the wrist limit increases smoothly to 9°. Both adjustments change by at most 0.264° per tick. Tilted palm goals, home commands and explicit steps bypass the wrist adjustment. Score the original command, including palm orientation.

On the first two ticks of an automatic rising retreat after that crouch, the measured pelvis may be well above the preceding compensated reference. With more than 5 cm of downward compensation, ease the pelvis and torso transition across gaps of 8–10 cm. Hand and foot timing stays unchanged.

For automatic side steps with a requested duration, both flow modes start with two lead–trail pairs. For displacements up to 56 cm, allow additional pairs only if there are at least 375 ms per footfall. For longer shifts, aim for one pair every 0.75 s. This applies to lateral travel above 34 cm with less than 8° of turn and a fore-aft displacement below a quarter of the lateral displacement. Mean translation speed must stay within 30% of the base speed limit and 20% of the ankle speed limit. Strict timing, explicit foot placements and world-frame hand paths retain their original plan.

The planner limits the centre increment to 35 cm and caps the pair count to avoid short shuffles. With three or more pairs, it redistributes up to 30% of the last stride across earlier pairs to brake before the stop. The earlier pairs have a mean translation speed cap of 0.42 m/s at the default limits. Tightening the base or ankle limit reduces both the cadence and this cap. A wrist speed constraint can lengthen the motion and trigger replanning. A gait speed constraint freezes the step count so each step gets more time. The wait interval does not buy extra movement time. The final target stays unchanged.

On these timed sidesteps only the final closing foot gains clearance. The extra lift increases smoothly from zero at 17.5 cm of swing travel to 3.8 cm at 11 cm or less. Reduce the lift below 380 ms per step, reaching zero extra lift at 320 ms. The foothold and speed limits stay fixed.

For a two-hand side carry, both hands must have one untimed waypoint in the pelvis frame, with automatic or carry arm mode. The automatic gait guard reserves enough transfer time for 0.40 m/s mean translation if the command budget allows it. This uses the normal speed margin and retains the planned footholds. Report the resulting duration separately and score arrival at the original deadline.

In `flow_odom` the upper body and hands can sway beyond the final lateral goal while the closing foot lands. For shifts longer than 56 cm, the preview eases only that excess toward a 25 mm bound after 60% of the requested displacement. Shorter shifts retain the full weight transfer to avoid dragging the closing foot. The effect fades as estimated lag along the issued heading increases from 20 to 45 mm. The two feet, absolute hand targets and final centre stay unchanged.

Both flow modes condition timed automatic forward walks with auto-slow enabled and no world-frame hand path. Mean speed must be within 30% of the base limit and 15% of the ankle limit. The turn must be under 26° and lateral travel under 30% of forward travel.

On a two-stride route, the trailing foot moves directly from its measured starting position to its final foothold. When this swing exceeds 70% of the standing pelvis-to-ankle height, use three strides and a closing step. On turns with a requested displacement over 60% of that height, reduce the threshold by 22 percentage points per radian down to a minimum of 63%. Skip this adjustment when the trailing foot already starts at least 3.5 cm ahead of the lead foot. Require at least two seconds of movement, excluding the wait. On an inside arc, apply the turn adjustment only with at least 2.4 s for the move. Lower base and ankle speed limits reduce the time available for this decision proportionally. Endpoints, deadlines and speed checks stay unchanged.

With at least three strides and a nearly square stance, the left foot can lead so the right leg supports the first swing. The lateral increment must be at most 5 cm per stride. The feet must straddle the pelvis by more than 6 cm on each side and differ by at most 4 cm along the forward axis, with their midpoint within 4 cm of the pelvis along that axis.

Pass the same `--reference` to the historical regression suites. The B-Hold latency field measures the DSL compiler. Measure the 50 Hz control loop separately.

```bash
python scripts/eval_precision_v2.py --policy "$policy" --split dev --feedback b2 --reference flow_odom --workers 4 --out "$out/precision.json"
python scripts/eval_b_hold.py --policy-yaml "$policy" --robot unitree_g1_plus --mode fast --reference flow_odom --output "$out/hold.json"
```

Fixed playback consumes the recorded governor output verbatim. Omit `--reference` for both playback runs, even when recording from `flow_odom`. Check the paired reference hashes and the source run before attributing a difference to the tracker. The `governor_delta_mm` diagnostic includes any conditioning between compiler and governor output.

## Reproducing a policy average

Use two or more training replicas with different seeds, the same initial checkpoint, recipe and training step. Verify the original training arguments and parent file hash before mixing. Export the averaged `pi` once for single-policy inference. The script checks the shared initialization path, policy settings and frozen tensors (including normalization and the keypoint mapping). It records the source hashes and coefficients in the output. The resulting file has no critic, world model or optimizer and cannot resume training.

```bash
python scripts/average_g1_plus_policy.py "$seed0/last.pt" "$seed101/last.pt" --out "$out/mean.pt"
python -m s0_bridge.export_onnx --ckpt "$out/mean.pt" --out "$out/policy_s2.onnx" \
  --robot unitree_g1_plus --interface sparse5
```

Weights default to equal shares. For a three-seed mean with half the mass on the parent seed, append `--weights .5 .25 .25` after the three paths. Evaluate the exported bundle under the full regression suite before selection.

## Stationary training references

For a paired crouch with both hands reaching at table height, generate a separate training manifest on a compute host.

```bash
python scripts/build_g1_hold_dataset.py build-dual-ref --robot unitree_g1_plus --hand-profile web_pocket \
  --family-set v10_g1plus_bimanual --mirror-pairs --num-clips 2400 --seed 605000 --workers 6 \
  --out-dir "$out/v11_reach" --out-manifest "$out/v11_reach.json"
```

The task stream keeps the issued palms and pelvis. The IK fit weights horizontal pelvis error throughout the descent, including above 70 cm. Both mirrored poses must meet the existing joint, wrist, stance and depth filters. The clips contain no object. Check the resulting policy in closed loop before drawing conclusions about stability.

## Protocol

- [Dojo motion mapping](dojo_motion.csv) covers the motion semantics and lists omitted interactions. S1–S8 denote reach, walk/stop, crouch, turn, bimanual, height change, interruption and chain. S7 adds an unannounced stream pause to a carry motion. Transfer uses six named LocoManiLab sequences in `s0_dev/stability_cases.py`. No task object or reward enters the simulator.
- Smoke has 32 requests. Dev, final and transfer have 256, 960 and 240. Each full geometry repeats with 0, right, left and both hands loaded. Vary heading ±20° and upper joints ±1° before warmup. The wrist load is uniform box inertia (150 × 80 × 45 mm) at each Dex3 grasp pocket, additional to the mounted hand. Core mass is 0.5 kg per loaded wrist. Diagnose larger loads with `--mass 1` or `--mass 1.5` on dev. Use `--neck sweep` for active-neck stress.
- Precision-Mini B2 disables simulated XY feedback for every governor call. Each DSL request starts in its local ground frame. Freeze the requested endpoint at issue. S7 pauses halfway through a movement, holds for 1, 2 or 5 seconds, then resumes its original suffix. Exclude that mandated pause from the active duration ratio.
- Schema v5 uses the requested 50 Hz intervals for both the deadline and duration budget. The compiler emits an extra initial sample at t=0. That sample consumes a tick and grants no extra time. A 0.8 s command with a 0.2 s wait is scored after 50 active ticks even when it executes 51 or more. Re-run both policies on v5 before comparing them. Earlier v4 pilot scores used the sample count.
- Precision-Mini applies the chosen feedback before the 25 reset ticks, including for the offline IK comparison. The second governor reset discards warmup telemetry. Older baseline B2 reports that enabled simulator XY during warmup need a matched rerun.
- Historical Precision-Mini keeps the original actual-arrival fields. Its `timepoints` also reports the requested deadline and 1, 2 and 3 s after completion when observed. Use `executed_ticks / requested_ticks` for the physical 110% check. The legacy `duration_stretch_ratio` counts the initial sample. For the wrench regression the hold clock starts at release. Count interrupted commands from the final restart. `resume_1s_ok` and `resume_2s_ok` count from recovery onset, while `resume_final_ok` measures the end of the hold. These three use the original 25 mm position criterion for both palms and the pelvis. For precision at multiple times check each active palm against the same issued goal, including orientation.
- The separate `--split onset` diagnostic pauses at 15%, 35%, 65% and 85% of the requested walking duration, excluding wait time. Repeat each timing at all four loads. The 256 requests share 16 independent starting geometries. Exclude them from the primary and transfer results.
- The `--split return` diagnostic repeats long reaches before releasing the grip, returning the arm home, holding for 5 s and walking again. Report peak pelvis displacement during the hold (`hold_peak_mm` in the home stage), the issued endpoint errors and the subsequent walk independently. These 12 geometries × 4 loads are development probes. No object or grasp outcome is involved.
- `--split handoff` reuses the six side steps and six rising retreats from Precision-Mini Dev with four physical wrist mass settings. Each pair follows the same setup and motion with a forward carry, either immediately or after five seconds. The second stage records both palms and the pelvis at the requested deadline and completion, plus 1, 2 and 5 s after completion on the delayed branch. The second stage also reports peak 3D pelvis displacement during the hold in `hold_peak_mm`, zero for an immediate handoff. Check the subsequent walk separately and use the whole sequence for dynamic events. The 96 requests are diagnostic and stay out of the primary comparison. Their loads and perturbed resets differ from historical Precision-Mini.
- A sequence passes only when every stage meets 50 mm and 15° for active palms, 50 mm and 15° for the pelvis, 15° torso attitude, ≥90% progress and ≤110% of requested duration. Score at the requested deadline or earlier completion. Progress measures horizontal projection, signed unwrapped turn or vertical travel for height changes ≥80 mm. Assess recovery at 1 s, 2 s and completion separately.
- Stage goals use the measured pose when each command was issued. To check cumulative drift, `route_xy_mm` and `route_yaw_deg` compose the original planar commands from the sequence's starting pose, without resetting at stage boundaries. They compare measured and planned pose at the same deadlines and are diagnostic only.
- Check severe self-collision at 50 Hz (≥60 ms continuous or ≥2% total), torque saturation at 500 Hz (≥100 ms continuous), and loaded support slip (>30 mm). Estimate slip by integrating the load-weighted horizontal contact velocity above 20 N at 50 Hz, bridging gaps below 100 ms. Final body speed must settle within 1.5 s of a two-second hold and remain bounded.
- [Frozen event limits](stability_limits.json) distinguish 50 Hz target jumps (rad), measured 500 Hz per-joint speed RMS (rad/s) above 8 Hz in worst 0.2 s and 1 s windows and 3–8 Hz over 1 s. Score stops over the last 0.2 s of each stage. Moving, stationary and interrupted stages have different tolerances. The neck contributes to velocity and saturation checks. Exclude the commanded scan from body settling. The thresholds are empirical simulation criteria, with no hardware safety guarantee.
- For diagnosis, `rate200_rad_s` and `acc200_rad_s2` give the largest single-joint RMS over 200 ms for target rate and measured acceleration, with the joint and window start. `boundary_peaks` records the largest target jump and acceleration within 100 ms on each side of a command change, pause or restart. The initial reset has no preceding sample. These fields do not change the pass criteria.

## Decision

`dynamics_passed` counts complete runs free from dynamic events. `motion_passed` counts complete runs meeting the motion, timing and tracking requirements, including the peak wrist error bound. Both use all requests as the denominator. Only their intersection counts toward SMCR. These motion checks do not establish success at grasping or completing object-interaction tasks.

Use the same code, clock, gains, torque limits, case hashes and thresholds on both sides. Freeze the finalists before opening either final split. Compare equal-weight family SMCR with 10,000 paired bootstrap draws stratified by family, keeping the four loads together. Require a positive lower 95% bound. Below 70% baseline require +15 percentage points, from 70% to below 90% require +10 points or 40% fewer failures, and from 90% require 30% fewer failures. Keep transfer, stress and historical regressions separate. A statistical improvement alone cannot authorize a policy release.
