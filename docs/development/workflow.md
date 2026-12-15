# Development Harness V1

Use one job per approved question on one host. A diagnosis ends with a reproducible failure, exclusions and the cheapest discriminating experiment. An optimization ends with a locked candidate or a decision to retain the parent. Neither grants hardware or publication approval.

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
