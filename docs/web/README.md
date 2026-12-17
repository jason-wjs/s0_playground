# S0 Web Playground

Run from the repository root with MuJoCo, Viser and mjviser installed.

```bash
MUJOCO_GL=egl uv run s0-web --port 8080
```

Open <http://127.0.0.1:8080>. On a headless server, run the same command there and forward the port from your laptop with `ssh -N -L 8080:127.0.0.1:8080 tele3`. Keep the default loopback host. All clients share one session, controls and credentials.

## Choose a world

Expand **Session Setup**, select **Robot**, **Hand**, **Tracker**, **Scene**, **Seed** and **Clock**, then click **Load / Reset World**. This discards unsaved motion and restores the scene's default goal. Save first if you need the current episode.

| Robot | Physical hands |
| --- | --- |
| `unitree_g1` | `dex3_1`, `brainco_revo2`, `inspire_rh56` |
| `agibot_a3` | `omnihand_std` with closed-chain body |
| `unitree_h2` | `inspire_rh56` |

Every robot also supports `none` for bare wrists. With bare wrists, manual grip commands record intent only. Live Agent rejects requests to close the fingers. Select a physical hand and reload the world before running a grasping task. **PD standing only** balances the robot and drives the fingers. Select an ONNX tracker for walking and reaching.

The launcher searches `outputs/deploy` for policy YAML files and their ONNX models. Select a specific bundle by its relative path or use **Custom YAML**. Use `--deploy-root` or `S0_DEPLOY_ROOT` for another directory.

```bash
# Local G1
MUJOCO_GL=egl uv run s0-web --robot unitree_g1 --hand dex3_1 --scene empty_sandbox \
  --policy-yaml outputs/deploy/unitree_g1_s2_pdcal/policy_s2.yaml

# tele3 with v3/v4 bundles
S0_DEPLOY_ROOT=/data_sjy/sjy/s0_playground/runs/deploy MUJOCO_GL=egl uv run s0-web --port 8080
```

## Manual Sandbox

1. Under **Quick primitives**, enter a walk offset or turn and click **Build walk / crouch**. For a reach, enable **Transform gizmos**, align them to the robot, drag the pelvis or palms in 3D, choose **Reach** and **Grip**, then click **Build from gizmos**.
2. Edit the generated **Sparse5Command** JSON if needed. **Preview agent_synth** compiles the path without moving the robot. **Execute on Tracker** runs it. Green markers show targets and blue markers show measurements.
3. Try **Push Perturbation** in **Session Setup**. Inspect **Head RGB**, tracking errors and **Check verifier** in **Replay & Inspector**.

**Paused** freezes simulation between commands. **Unpaused 50Hz** keeps balancing during editing and model inference, so observations can become stale. Observe again after drift. Web preview and execution reject explicit torso pitches outside the loaded waist limits. A reachable angle alone does not guarantee a stable hold. Step closer before reaching and bring the unused arm home when possible.

### G1 with Dex3-1

The Web DSL, palm gizmos, tracking errors and observations use the grasp pocket shared with the native harness. In wrist coordinates its center is 115 mm forward and 47 mm inward. The asset's virtual palm site remains at 110 mm forward and 10 mm inward for the training profile. For a wrap grasp, aim the pocket at the object center. Allow about 30 mm for the gap between the pocket and the palm surface. The open thumb extends about 60 mm past the pocket. `thumb_dir_O` reports its distal link direction.

Use `closed` for a moderate wrap, `power` for maximum curl and `pinch` for a small edge. Each change takes 0.30 s of **simulation** time from `grip_at`. Opening unloads finger pressure for the first 60 ms. Give an end-of-motion grip at least 0.4 s of `wait_s` before lifting or withdrawing. Pausing also pauses an unfinished transition. The reported grip is the command. Check the image before moving a load.

The inspector flags a sustained loss of external finger pressure during idle. The warning needs 100 ms above 0.1 N followed by 100 ms below or at that threshold. It cannot distinguish a dropped item from a supported one. The scene verifier still evaluates the physical outcome.

The Web Dex3 model uses an elliptic friction cone with `impratio=10` for the whole world, torsional friction on the hands and rounded proximal thumb collisions. No changes to the training XML, palm sites, tracker, motor limits or sliding friction are needed.

## Live Agent

Choose a driver and check its availability indicator. Manual actions are locked during a run.

- **codex** uses the Codex CLI subscription. Install the CLI on the server and run `codex login`.
- **agy** uses the Antigravity CLI subscription. Install and sign in to `agy` on the server. For either CLI, choose a suggested model or type one and select reasoning effort. Support for effort depends on the driver.
- **openai_compat** works without either CLI. Supply a multimodal Chat Completions endpoint supporting tool calls, a **Model** and an optional **API Key**. For local vLLM or a Student VLM, try `http://127.0.0.1:8000/v1` and the served model name. The endpoint must be reachable from the simulation server.

Prefer server environment variables `S0_LLM_URL`, `S0_LLM_MODEL` and `S0_LLM_KEY`. The key field is shared plaintext and clears on launch. The app keeps API settings in memory and excludes them from turn logs. Keep credentials out of goals and model names.

Edit **Custom Goal**, set **Max Calls** (default 20), then click **Run Agent**. Watch **Turn Log** or click **Stop Agent** to interrupt motion or inference. The finish call is free. Check the physical verifier separately from the driver's completion status. Driver events, tool turns and private images go under `runs/web/agent_<timestamp>/`.

## Save and replay

**Save Episode** writes `manifest.json`, `commands.jsonl`, `trajectory.npz` and `metrics.json` to `runs/web/<ep>/`. In **Replay & Inspector**, click **Load replay**, scrub **Frame**, then **Return to live**. The timeline uses recorded frames, including interrupted motions.

For headless command replay, keep the original tracker files available. Recordings without the `legacy_dex3` field replay with the original physics and palm frame. Completed and cancelled episodes both replay deterministically (cancelled commands replay their exact recorded `steps_executed` prefix with the original future window).

```bash
uv run python -c 'import sys; from web.recording import replay_episode_headless; print(replay_episode_headless(sys.argv[1]))' 'runs/web/<ep>'
```

## Headless benchmarks

```bash
export MUJOCO_GL=egl
uv run s0-web --headless-parity --hand none --hold-s 5 --output runs/web/baselines/b_web0_bare_parity.json
uv run s0-web --headless-parity --hand dex3_1 --output runs/web/baselines/b_web0_dex3.json
uv run s0-web --headless-hands --output runs/web/baselines/b_web1_hands.json
uv run s0-web --headless-scenes --output runs/web/baselines/b_web2_scenes.json
```

- **B-Web-0** runs four B1 tracking scenarios. Use bare wrists for comparison with the G1 harness baseline.
- **B-Web-1** checks five robot/hand pairs. `onnx_tracker` reports the four original B1 gates and worst per-scenario collision and saturation percentages. `pd_standing_no_local_onnx` checks attachment invariants, standing and a two-hand preset sweep. Its collision and saturation percentages cover the sweep. It makes no B1 tracking claim.
- **B-Web-2** runs the scene solvability oracles when installed. The original commands were calibrated with PDCal and the old palm frame. Use `--headless-scenes --legacy-dex3` to reproduce that baseline. The default runs the same commands with current Web physics. Inspect the profile flag in each report before comparing results.
