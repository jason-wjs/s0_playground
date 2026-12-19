# Development Harness V1

Use one job per approved question on one host. A diagnosis ends with a reproducible failure, exclusions and the cheapest discriminating experiment. An optimization ends with a locked candidate or a decision to retain the parent. Neither grants hardware or publication approval.

## Reproduce a G1 control failure

Use a [development motion probe](examples/g1_crouch.json) before starting a training job.
This example replays the accepted commands through the first oscillating hold of a Web floor pickup.
Run from the repository root with a local G1 v5 bundle.

```bash
uv run s0-dev probe docs/development/examples/g1_crouch.json \
  --policy outputs/deploy/unitree_g1_s2_v5/policy_s2.yaml --legacy-dex3
```

The original Web hand profile exhibits about 6.2 mm of palm motion at 5 Hz on step 3.
Omit `--legacy-dex3` to check the current grasp pocket. It rejects step 2 at the reach limit.
For a separate counterfactual, change only the step 2 right waypoint X from 0.30 to 0.28 m in a copy.
Keep rejected commands and falls in the denominator.

**Exchange with humanoid-robot-dev.** HRD owns native resets, object contacts, task replay and data admission.
S0 reissues the supplied commands from a fresh G1 Dex3 reset in an empty Web sandbox. The command compiler
uses the evolving measured pose, so compiled references and execution lengths can differ between policies.
This diagnostic cannot establish task success, reconstruct contacts or qualify a policy for release.

- Export only development data. Use `schema=s0.motion_probe.v1`, `split=dev`, `robot=unitree_g1` or `unitree_g1_plus`,
  `hand=dex3_1`, `control_hz=50`, `clock` (`paused` or `unpaused`), integer `seed` and a source
  `stack_lock` with `stack_id`, `policy_onnx_sha256` and `policy_yaml_sha256`. Keep the full native lock
  upstream. Use `--candidate` only for a deliberate bundle change. Compare the case hash, hand profile,
  runtime file digests and simulator versions before attributing a change to weights.
- Each step contains the original DSL `command` and `idle_ticks` **after** execution. Count physics control
  ticks from telemetry. Keep explicit `wait_s` inside the command. The runner disables the wall clock and
  advances each idle tick explicitly. Paused cases require zero idle ticks.
- Optional `initial_idle_ticks` defaults to zero. Optional `observe_at` counts idle ticks from the start of
  the **preceding** gap until capture of the observation frame, defaulting to dispatch time. Supply the
  prefix from reset. A probe cannot reference observations from before the preceding command.
- In the [G1+ B2 example](examples/g1_plus_replan.json), `command.observe_at` contains **fractions**
  within an action. A planned stop at the first view advances the recorded idle gap before the next step.
  The next step's own `observe_at: 0` uses the view captured at the beginning of that gap.
  Run with `--feedback-mode b2 --pd-source robot --effort-source robot`. Check actual execution ticks
  for speed limiting. A fixed reference isolates the tracker and governor. Use episode replay for a
  full check including gaze, the changing hand targets and odometry.
- JSON output includes end-of-command position errors. For holds of at least 150 ticks, `tail_3s` measures
  the largest single-axis excursion of either palm and the dominant non-DC frequency on that axis.
  A frequency alone cannot establish oscillation. Exit 0 means completed, 1 means interrupted or rejected,
  and 2 indicates a CLI or input error. The formal B-Hold gates remain separate.

## Check a G1+ RGB-D exposure

The single-client development session below renders a snapshot on a worker while the
50 Hz owner keeps stepping. Only the caller waits for pixels. The regular Web session
still renders synchronously. Run from the checkout with the G1+ YAML and ONNX side by side.

```python
from pathlib import Path
from s0_dev.live_capture import LiveCaptureSession
from s0_dev.palm_feedback import palm_deltas_mm

with LiveCaptureSession(
    robot="unitree_g1_plus", hand_id="dex3_1", scene="g1p_close_floor_pick", seed=414,
    policy_yaml=Path("outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"),
    feedback_mode="b2", neck_mode="neutral_pd", gaze_capability="stabilize",
    pd_source="robot", effort_source="robot", paused=True,
) as bench:
    bench.observe()  # Prepare the camera before starting the clock.
    bench.set_paused(False)
    view = bench.observe()
    hit = bench.perceive([{"x": 500, "y": 500}], view["observation_id"])
    print(view["exposure_sim_step"], palm_deltas_mm(view, hit))
```

The example samples the image center. Each result is a visible surface point minus
the measured grasp pocket in that exposure's frame O, in millimeters. Missing depth
produces `None`. A surface sample alone cannot establish object center or grasp success.
Use inputs from the same session and reset. IDs can repeat across resets. The helper
is for local analysis and leaves all five MCP methods unchanged.

Use numeric waypoints and observe at command boundaries. This session rejects mid-command
captures and measurement references. Log the exposure tick separately from receipt time.
Compare live and paused rollouts on separate matched seeds, with calls, wall time and
failed attempts included in the cost of each qualified trajectory.

## Freeze the question

Start from [A3](examples/a3_s2_v4_job.yaml) or [H2](examples/h2_s2_v4_job.yaml). Copy it locally and replace example paths and proposed thresholds before approval. Run from the repository root. Job paths resolve from the working directory, clip paths from the manifest directory or its `data_root`. Supply the actual parent YAML and matching ONNX. Training from weights also needs a trusted `.pt`.

- Set numeric `allowed_changes` ranges, positive GPU and wall hours, training attempts and paired final evaluations. The serial runner counts allocated GPUs times elapsed hours. Wall time starts at preflight. Failed attempts count.
- Define each target as a positive minimum improvement. Completion and arrival rise, error, slip, saturation, collision and action rate fall. Tolerances bound regressions. Percentages use percentage points for differences. Floors and ceilings apply to candidate values. Every named metric needs evidence on both sides.
- Use explicit train/dev/heldout JSON files with lists of records, `clips`, or `train` and `eval` containers. Use `path` or `motion`, a canonical capture ID shared by mirrors and segments, and content SHA-256 where available. Keep synthetic dev and heldout manifests separate too. Include training synthesis explicitly in the train manifest. Directory scans are excluded.
- Preflight checks files and intersections by resolved path, reported capture IDs and reported hashes. It fingerprints the manifests and parent files, without rehashing the full clip corpus. Audit missing provenance, generation seeds and mirror groups upstream. Historical regression samples already used for tuning cannot establish independent generalization.

## Run and decide

The following example assumes a locally prepared A3 job with the example ID and paths. Run each level only after reviewing the previous one.

**L0 — inputs and baseline.** Check [assets and data](skills/robot_motion_data.md). Reproduce v3 with the original evaluators. Use [motion diagnosis](skills/motion_diagnosis.md) to choose one variable and a falsifiable prediction.

```bash
uv run s0-dev preflight data/a3_job.yaml
R=runs/development/a3_s2_v4
uv run s0-dev run "$R" base eval_5d --with-dex \
  --hypothesis "Reproduce paired arrival deficit" --primary-change baseline
```

**L1 — development.** Read [policy development](skills/policy_development.md). Use `--fast-proxy` only for matched development screening. Confirm full development results before locking a candidate. A3 always uses closed-chain physics. Dex reads a trial-local `heldout_synth_manifest.json` containing only the chosen split's absolute clip paths, even in dev mode.

```bash
uv run s0-dev run "$R" t1 train --parent-trial base --gpus 1 \
  --checkpoint checkpoints/agibot_a3_s2_v3/last.pt --set iterations=1000 --set synth_ratio=0.15 \
  --hypothesis "More manipulation samples improve loaded arrival" --primary-change synth_ratio
uv run s0-dev run "$R" e1 export_onnx --parent-trial t1 --checkpoint "$R/trials/t1/last.pt" \
  --hypothesis "Export preserves outputs" --primary-change export
uv run s0-dev run "$R" d1 eval_5d --parent-trial e1 --policy "$R/trials/e1/policy.yaml" --with-dex \
  --hypothesis "Loaded arrival improves without bare regression" --primary-change policy
uv run s0-dev compare "$R" d1 --parent-trial base
```

**L2 — independent acceptance.** The owner controls the clean checkout, locked bundle and heldout data. One final trial runs parent and candidate sequentially on heldout, including both suites when requested. Same-workspace runs remain self-tests. A final flag alone cannot establish independence.

```bash
uv run s0-dev run "$R" f1 eval_5d --mode final --with-dex --parent-trial d1 \
  --policy "$R/trials/e1/policy.yaml" --hypothesis "Locked candidate generalizes" --primary-change policy
uv run s0-dev compare "$R" f1 --final
```

Review `compare_report.json` and `compare_report.md`. In order, incomparable or missing evidence gives `INSUFFICIENT_EVIDENCE`, failed hard or protection gates give `REJECT`, missed primary targets or diagnosis give `KEEP_PARENT`, and meeting every criterion gives `PASS`. Only PASS returns exit code 0. Review raw failures and denominators as well.

## Handoff and stopping

Run `uv run s0-dev status "$R"` to reconstruct `decision.md` from `ledger.jsonl`. Read the frozen job and hashes, then each relevant trial's arguments, hypothesis, log, artifacts and exit code. Recover dead or foreign supervisor PIDs as interruptions, charging at least the estimated GPU reservation. Verify any surviving worker processes before restarting. Never reuse a trial ID or edit a snapshot.

Stop when resources cannot cover the next experiment, the approved scope must change, or two unproductive trials yield no new evidence. Stop after final evaluation. Never optimize against individual heldout failures. Archive the selected weights, deployment bundle, evidence, hashes, limitations and license locally. Keep the parent intact.
