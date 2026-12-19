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
| `unitree_g1_plus` | `dex3_1` with independent neck PD |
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

## G1+ execution candidate

Select the native G1+ policy explicitly. Place the YAML, its referenced ONNX model and any sidecars together. The example assumes the T9 bundle is already available locally. The public checkout does not supply the weights.

```bash
export POLICY="$PWD/outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
export MUJOCO_GL=egl
uv run s0-web --robot unitree_g1_plus --hand dex3_1 --feedback-mode b2 \
  --policy-yaml "$POLICY" --scene g1p_bilateral_can_search --port 8080
```

| Mode | Agent feedback | Online control |
| --- | --- | --- |
| `b0` (default) | Historical tracking and simulation metrics | Simulator root pose |
| `b1` | Encoders, gyro, kinematics and head RGB-D | Historical controller, including simulator root pose |
| `b2` | Same public sensor interface | Estimated root pose and forward kinematics |

The mode stays fixed when reloading a world. B1 and B2 require G1+ with a native tracker. B2 also changes the online gait, hand stabilization and timing, so a B1/B2 comparison includes more than a change in sensors. Use the same ONNX and declared PD sources for paired runs. The 29-joint tracker still consumes Sparse5. Gaze and finger commands drive separate controllers. In Web, locking the gaze holds the neck at zero by PD. It does not remove its mass or joints.

**Coordinate frame.** Each observation defines a local frame O on the floor below the pelvis, with X forward, Y left and Z up. Every point in a command refers to that exposure. Refresh the view after travel. The simulation judge separately fixes the physical goal at exposure and never recentres it at arrival.

**Experimental B2 receipt.** Add `--motion-receipt` to the interactive B2 command above to request `motion_estimate` in `robot_execute` replies. This requires a valid input observation, at least one executed tick and a new exposure. The option defaults to off. Consumers with a fixed B2 response schema, including HRD Iter8, must explicitly support the extension before using it.

- `delta_xy_m` and `delta_yaw_deg` estimate the change from the input view to the returned view, including any intervening idle motion.
- `pelvis_error_m`, `yaw_error_deg` and each reported `{side}_palm_error_m` are the estimated pose minus the compiled reference at the last executed tick. Palm errors apply only to explicit O-frame waypoints. All vectors use the input O axes. After a turn, measure the target again in the new view before moving.
- For a gaze target, `aim_clamped` reports whether aiming at the target at exposure would hit a neck limit. `gaze_offset_deg` gives the angle from the camera axis when the direction is defined. `neck_moving` indicates either joint is moving faster than 5°/s. `stretched` indicates that the compiler lengthened the motion.

The estimate uses encoders, the IMU and the plan. Check the new image for contact and object motion. Odometry drift can make a small estimated error misleading.

B1 reports a reason and a recovery suggestion for reach, speed and duration rejections. Only the private log retains the compiler's numeric diagnostics because they depend on simulator pose. B2 computes those diagnostics from the estimated pose and can return them to the agent.

**State estimate.** B1 and B2 start upright and use the pelvis gyro and accelerometer at 500 Hz plus joint encoders at 50 Hz. The estimator infers translation from near-ground sole points. It compares integrated acceleration with changes in displacement to distinguish tilt from walking. It estimates yaw rate bias only during quiet double support. This assumes a level surface and continuous support. Common foot slip, a moving floor, sensor offsets or prolonged turning can still cause drift. These simulation checks do not establish hardware accuracy.

G1+ Dex3 in B1 and B2 supports `open`, `closed`, `power`, `pinch` and `lateral`. The seven values in `finger_q_rad` follow the native harness order, with three thumb joints, two index joints and two middle joints. Finger closure reports encoder motion relative to the requested preset. Check the image for contact or object retention. Web's `closed` is a moderate wrap. Use `power` to request full closure on both Web and HRD.

**Grasp approach.** For a stationary base without ankle commands, B2 shapes two kinds of open Dex3 reaches in frame O. An upward reach with a closing grip at the end lifts the fingertips earlier on the first segment. When the grip stays explicitly open, a final inward descent that overshoots in X can delay the forward approach by up to 20 mm. Both changes preserve waypoint positions, times and derivatives. They use the commanded grip and path geometry alone. Check clearance around shelves, table edges and other obstacles in the observation.

**Standing with a load.** In B2, request `pelvis_z` and repeat the current non-open grip in the moving frame on each carrying hand. With automatic arms, this turns the measured palm offset at command start into a pelvis-relative waypoint. The normal reach and speed limits apply. An explicit waypoint still takes priority. Omit the hand for an in-place rise that keeps the hand at contact height.

After releasing a low object, keeping the hands low can prevent the legs from straightening. When the hands are clear, specify `"home": true` on each free hand in the rise command. If a hand must stay in contact, check that the shoulder can reach the contact through the entire move.

B2 enables the online balance adjustment for stationary reaches. For two simultaneous O-frame reaches, it uses both feet to estimate the available support and limits rearward hip travel to the remaining arm reach. Both requested palm paths stay fixed. To reproduce the Web settings with `scripts/eval_b_hold.py`, pass `--feedback-mode b2 --online-com-guard`. The unguarded ablation keeps the second flag off.

```json
{"pelvis_z": 0.75, "duration_s": 1.4, "hands": {"right": {"frame": "pelvis", "grip": "power"}}}
```

**Shared hand and gaze targets.** With B1 or B2, use a point from the latest `robot_perceive` result or supply the normalized pixel directly. Either object below can replace an O-frame hand waypoint's `pos` or a spatial `gaze.target_O`.

```json
{"measurement_id": "ID_FROM_THE_LATEST_VIEW", "offset_O": [-0.09, 0, 0.06]}
```
```json
{"norm_xy": [510, 620], "offset_O": [-0.09, 0, 0.06]}
```

Pixels use a 0–1000 scale. Offsets are in metres along O axes. To look at a surface while reaching near it, reuse the pixel for both targets with `offset_O: [0, 0, 0]` for the gaze. This samples one depth in one image. With `stabilize: true` the neck tracks that location during the command. It does not follow a moving object.

A visible surface can differ from the object's centre. An updated depth check can reject a changed surface during a wait. It cannot distinguish objects at the same depth. Reobserve after a stale point.

For physical replay on a harness without point references, use the numeric command in the private episode record. For RUA training, preserve the original public request and the views seen by the agent. Replacing a pixel reference with its resolved 3D coordinates would give the student a target computed from a depth measurement it never received. Keep traces from different tool profiles separate.

**Time and interrupts.** In B2, `duration_s` plus `wait_s` counts 20 ms intervals after the initial pose. Check `planned_steps` for stretching. Give body commands 0.4–8 s. A gaze-only request can take 0.1–10 s. A short request samples the moving neck and does not guarantee it has reached its target.

Allow at least one control tick per hand or ankle segment. Only the final waypoint may specify `t_frac=1`. With `auto_slow`, the compiler can redistribute short segments across the motion and check speeds again. A segment that still cannot fit is rejected before motion. Use `wait_s` for a separate hold after the motion.

Use `observe_at` for intermediate views. Fractions must map to increasing, distinct ticks before the last tick. A request that rounds onto the final tick is rejected before motion, so it cannot accidentally trigger a terminal grip. Set `pause_after_observe: true` to end the command at the first requested view and plan again. In Unpaused mode the simulator keeps balancing between calls, even after a replan stop. Read `exposure_sim_step` on the returned image. Do not replay the rest of the interrupted command from the old O frame.

In B2 the neck starts braking before a planned replan view. This preserves the exposure tick and limits changes to the neck setpoint. An early stop can cover less angle than a continuous sweep. To sample a moving scan, omit `pause_after_observe`. After a surprise cancellation or a stop requested while already turning, the neck may still coast. Use the captured neck velocity and refresh the view before a precise reach.

When auditing a saved run, `manifest.json` records the pause switch at save time. Use `metrics.json` for `unpaused_ticks` and `unpaused_idle_ticks`. The per-frame `clock_paused` and `wall_elapsed_s` arrays in `trajectory.npz` show the simulation mode and elapsed wall time after initial settling. A paused command can still advance the robot. Cold replay uses recorded tick counts independently of wall time.

When loading a B2 scene with **Unpaused 50Hz**, Web prepares RGB-D before starting the clock. Python clients using vision should construct a paused session and call `session.set_paused(False, warm_camera=True)`. This initial draw consumes no simulation ticks, observation IDs or noise samples. A physics-only session can start with `paused=False` without allocating a renderer. Its first image request will include graphics setup time.

### Verify the G1+ handoff

To reproduce a mid-stride view, a three-second inference gap and a new command in the captured frame, run the T9 development probe. It advances the specified idle ticks as fast as possible. Use a live run for wall-clock latency. A planned stop has a hold report but no arrival score for the abandoned endpoint. A terminal stop without a new request remains incomplete.

```bash
uv run s0-dev probe docs/development/examples/g1_plus_replan.json \
  --policy "$POLICY" --feedback-mode b2 --pd-source robot --effort-source robot
```

The following smoke checks use the policy above and write outside the source tree. The four-way comparison requires a separately installed HRD Iter 8 environment with `hrd.g1plus`, `hrd.verify`, and LocoManiLab. Set `HRD_PYTHON` to its interpreter. Make the matching HRD source and LocoManiLab packages importable there. Run sequentially, using a fresh output directory and the same clean S0 revision for all arms.

```bash
OUT=$(mktemp -d)
uv run s0-web --headless-parity --robot unitree_g1_plus --hand dex3_1 \
  --policy-yaml "$POLICY" --feedback-mode b2 --output "$OUT/tracking.json"
for arm in web mcp; do
  uv run python scripts/check_g1_plus_interface.py "$arm" --out "$OUT" --policy "$POLICY"
done
for arm in hrd lab compare; do
  "$HRD_PYTHON" scripts/check_g1_plus_interface.py "$arm" --out "$OUT" --policy "$POLICY"
done
```

`web` runs direct S0 calls and `mcp` uses the tool broker. `hrd` runs HRD's own controller. `lab` mounts S0 on HRD's isolated EmptyEnv. The comparison maps the first intermediate view to HRD's stop convention, supplies HRD budget fields to its validator, and checks commands, step counts, public fields and Web/MCP physics. It also checks each logged request against the command and exposure ID, validates the turn against the B2 schema, and compares the logged response and JPEG with what the agent received over stdio.

Inspect `comparison.json` for the pose and camera differences. This test uses explicit wait ticks with a paused clock. It establishes neither wall-clock performance nor downstream task success. Save complete episodes for cold replay. Keep trajectories, command diagnostics, verifier output and simulator measurements out of the model's conversation.

**Native H3 logs.** Add the HRD Iter 8 checkout root to the import path alongside its `src` directory so that `experiments.frontier.play` is importable. Run from the S0 root with the same `OUT`, interpreter and bundle as the completed `lab` and `hrd` probes.

```bash
"$HRD_PYTHON" -m scripts.check_g1_plus_h3 --out "$OUT" --policy "$POLICY"
"$HRD_PYTHON" -m scripts.check_g1_plus_h3 --out "$OUT" --policy "$POLICY" --live
```

These probes run HRD's FrontierBroker on the S0-controlled EmptyEnv. The adapter reads the native step budget, stops at the first requested exposure and leaves idle accounting to HRD. Its five common tools use numeric targets. Segmentation and Web measurement IDs are outside this check. HRD's B2 auditor reads the original turns. The check compares JPEGs and replies with what the caller received and accounts for every tick through finish. The paused run also compares S0 physics and sensors with `lab` and action timing and stop reasons with `hrd`. The live run uses two three-second wall-clock delays.

Gaze angles use `frame="torso"` and a spatial `target_O` uses `frame="O"`. The frame is optional. `max_rate_deg_s` requests a per-axis speed for the new gaze goal, in the range (0, 360]. S0 caps the setpoint speed at 120°/s and changes velocity by at most 8°/s per 20 ms tick, including when slowing down from a higher rate. The neck continues toward the commanded goal during holds. A new gaze command without a rate restores the default. For cross-stack commands keep yaw within ±110°, spatial target distance within 0.10–8 m, and use `stabilize` only with a spatial target.

Inspect `h3/verification.json` and `h3_live/verification.json`. The `audit` field covers the public turns. The separate `runtime_audit` applies HRD's runtime rules. Iter 8 rejects the default S0 profile because its governor uses estimated horizontal displacement and its stabilized gaze follows a fixed point in the odometry frame. Both rely on IMU and encoder estimates.

To check HRD's stricter configuration on the same sequence, run the following additional probes.

```bash
"$HRD_PYTHON" scripts/check_g1_plus_interface.py lab_rotation --out "$OUT" --policy "$POLICY"
"$HRD_PYTHON" -m scripts.check_g1_plus_h3 --rotation-only --out "$OUT" --policy "$POLICY"
"$HRD_PYTHON" -m scripts.check_g1_plus_h3 --rotation-only --live --out "$OUT" --policy "$POLICY"
```

In these probes the governor runs without drift correction from the first settle tick. Stabilized gaze compensates only for rotation of the torso after the target direction is set. The camera pose returned at exposure still uses current sensors. Both audits must pass. The paused probe compares the entire joint trace with `lab_rotation` and checks runtime flags, timing and stops against `hrd`. Results are in `h3_rotation/verification.json` and `h3_rotation_live/verification.json`. The S0 motion compiler, wrist correction and state estimator still differ from the native HRD implementation.

All H3 probes identify the caller as `scripted_probe` and explicitly finish without claiming task success. Keep these separate from training trajectories. Generic Web logs use a different wire format and cannot be submitted directly as H3 conversations.

The MCP probe launches the stdio server on a private Unix socket and saves the advertised tool list in `mcp/tools.json`. The comparison checks the JPEG received over MCP against the Web image and the logged JPEG for each observation ID and exposure tick. It records the tool list digest in `comparison.json`. Use the same renderer and JPEG encoder for Web and MCP. If the GPU renderer varies by a pixel between runs, repeat both arms on a deterministic renderer such as single-threaded Mesa llvmpipe and report the original mismatch. The check requires identical bytes.

To include HumanoidDojo, add the Full40 bundle's `python` directory to the HRD import path. Set `DOJO_SCENE` to a local scene directory containing `task.json` and the matching `model.mjb`, then run the following in the same output directory.

```bash
for arm in dojo compare; do
  "$HRD_PYTHON" scripts/check_g1_plus_interface.py "$arm" --out "$OUT" \
    --policy "$POLICY" --dojo-scene "$DOJO_SCENE"
done
```

This probe uses the HRD G1+ conversion, the scene camera and the stricter of native and policy body effort limits. The fixed motion starts from the policy stance at the scene's default base placement and heading. It skips task randomization, teachers and task scoring. The comparison checks the model digest and adapter revision. Expect different fields of view and body motion across scenes. A passing interface check does not certify HRD's state estimator or physical tracking accuracy.

The Full40 conversion retains the G1 shoulder and wrist dimensions. At each tick, the probe maps the governed wrist references into the G1+ tracker's skeleton using the two fixed link offsets and the current encoder rotations. It holds those rotations constant over the tracker's short lookahead. The native model, command targets and measurements stay in their original frames.

## Manual Sandbox

1. Under **Quick primitives**, enter a walk offset or turn and click **Build walk / crouch**. For a reach, enable **Transform gizmos**, align them to the robot, drag the pelvis or palms in 3D, choose **Reach** and **Grip**, then click **Build from gizmos**.
2. Edit the generated **Sparse5Command** JSON if needed. **Preview agent_synth** compiles the path without moving the robot. **Execute on Tracker** runs it. Green markers show targets and blue markers show measurements.
3. Try **Push Perturbation** in **Session Setup**. Inspect **Head RGB**, tracking errors and **Check verifier** in **Replay & Inspector**.

In B2, **Align gizmos to robot** and the motion preview use the same estimated pose as the command compiler. Blue markers and the rendered robot show the physical simulation. A gap between the two can reflect odometry drift. The inspector and scene view are for the operator only.

**Paused** freezes simulation between commands. **Unpaused 50Hz** keeps balancing during editing and model inference, so observations can become stale. Observe again after drift. Web preview and execution reject explicit torso pitches outside the loaded waist limits. A reachable angle alone does not guarantee a stable hold. Step closer before reaching and bring the unused arm home when possible.

### G1 with Dex3-1

The Web DSL, palm gizmos, tracking errors and observations use the grasp pocket shared with the native harness. In wrist coordinates its center is 115 mm forward and 47 mm inward. The asset's virtual palm site remains at 110 mm forward and 10 mm inward for the training profile. For a wrap grasp, aim the pocket at the object center. Allow about 30 mm for the gap between the pocket and the palm surface. The open thumb extends about 60 mm past the pocket. `thumb_dir_O` reports its distal link direction.

Use `closed` for a moderate wrap, `power` for maximum curl and `pinch` for a small edge. Each change takes 0.30 s of **simulation** time from `grip_at`. Opening unloads finger pressure for the first 60 ms. Give an end-of-motion grip at least 0.4 s of `wait_s` before lifting or withdrawing. Pausing also pauses an unfinished transition. The reported grip is the command. Check the image before moving a load.

G1+ Web sessions with fingers in B1/B2 can open the hand at a named waypoint. Check the active MCP schema for the supported `grip_at` values. For example, `grip="open", grip_at="waypoint_2"` begins opening at the second planned waypoint of that hand. Count from 1. This uses the first control sample at or after the waypoint, even when the body lags. A speed adjustment also retimes the release. Stopping before it cancels it. No extra hold or contact detection is implied.

HRD Iter 8's H3 validator accepts `start` and `end` only. For a shared sequence, use `grip="open", grip_at="end"` on the placement, allow the fingers to open, inspect the returned view, and request withdrawal separately. A pocket waypoint specifies the hand pose. The centre of a grasped object can sit off that point and can move again as the fingers open.

Use a combined move only when the support height and exit path are clear. For example, in a 3 s motion place at `t_frac=0.5`, repeat the same pose at `0.64` for 0.42 s of opening time, then move away from the palm surface and slightly back along the finger axis. Otherwise, separate placement and withdrawal to inspect the result in between.

The inspector flags a sustained loss of external finger pressure during idle. The warning needs 100 ms above 0.1 N followed by 100 ms below or at that threshold. It cannot distinguish a dropped item from a supported one. The scene verifier still evaluates the physical outcome.

The Web Dex3 model uses an elliptic friction cone with `impratio=10` for the whole world, torsional friction on the hands and rounded proximal thumb collisions. No changes to the training XML, palm sites, tracker, motor limits or sliding friction are needed.

## Live Agent

Choose a driver and check its availability indicator. Manual actions are locked during a run.

- **codex** uses the Codex CLI subscription. Install the CLI on the server and run `codex login`.
- **agy** uses the Antigravity CLI subscription. Install and sign in to `agy` on the server. For either CLI, choose a suggested model or type one and select reasoning effort. Support for effort depends on the driver.
- **openai_compat** works without either CLI. Supply a multimodal Chat Completions endpoint supporting tool calls, a **Model** and an optional **API Key**. For local vLLM or a Student VLM, try `http://127.0.0.1:8000/v1` and the served model name. The endpoint must be reachable from the simulation server.

Prefer server environment variables `S0_LLM_URL`, `S0_LLM_MODEL` and `S0_LLM_KEY`. The key field is shared plaintext and clears on launch. The app keeps API settings in memory and excludes them from turn logs. Keep credentials out of goals and model names.

Edit **Custom Goal**, set **Max Calls** (default 20), then click **Run Agent**. Watch **Turn Log** or click **Stop Agent** to interrupt motion or inference. The finish call is free. Check the physical verifier separately from the driver's completion status. Driver events, tool turns and private images go under `runs/web/agent_<timestamp>/`.

Live Agent saves the advertised MCP schemas in `tools.json` next to `agent_turns.jsonl`. Check each turn's `request` against the `inputSchema` for `robot_<op>` from that run before using it as a tool example. For instance, `points` takes objects such as `[{"x":450,"y":620}]`. A successful Python call or a clean privacy audit alone does not establish schema validity. The task verdict and visual grounding also need independent checks.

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
