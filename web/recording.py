"""Frozen 50 Hz episode snapshots and command-level cold replay."""

import json
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

from s0_data.agent_synth.online import ObsFrameO, resolve_measured_waypoints, se2_from_pelvis

from .registry import ROOT

FIELDS = (
    "sim_time_s",
    "clock_paused",
    "wall_elapsed_s",
    "qpos",
    "qvel",
    "sparse5_ref_pos",
    "sparse5_ref_quat",
    "sparse5_meas_pos",
    "sparse5_meas_quat",
    "ctrl",
    "torque_sat",
    "self_coll",
    "idle_ticks",
    "idle_touch_loss_s",
    "fell",
)
ERRORS = ("pelvis_pos_err_m", "pelvis_yaw_err_deg", "left_palm_err_m", "right_palm_err_m")


def digest(path):
    if path is None:
        return None
    with Path(path).open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
        return h.hexdigest()


def _snapshot(session):
    world = session.world
    onnx = session.policy.cfg.model_path if session.policy else None
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "robot": session.robot,
        "hand": world.hand_id,
        "legacy_dex3": world.legacy_dex3,
        "scene_id": world.scene.scene_id,
        "scene_role": world.scene.role,
        "closed_chain": world.closed_chain,
        "neck_mode": world.neck_mode,
        "feedback_mode": session.feedback_mode,
        "governor_drift_feedback": bool(session.governor.cfg.enable_drift_feedback),
        "neck_rotation_only": bool(getattr(session, "neck_rotation_only", False)),
        "strict_b2_contract": bool(getattr(session, "strict_b2_contract", False)),
        "sim_time_budget_s": getattr(session, "sim_time_budget_s", None),
        "waypoint_release": bool(session.compiler.waypoint_release),
        "release_mode": getattr(session, "release_mode", "legacy"),
        "release_mode_variant": getattr(session, "release_mode_variant", None),
        "reference_mode": getattr(session, "reference_mode", "baseline"),
        "g1_plus_flow": bool(getattr(session, "g1_plus_flow", False)),
        "manifest_format": "v7_adapter_provenance" if getattr(session, "adapter_manifest", None) is not None else None,
        "adapter_manifest": getattr(session, "adapter_manifest", None),
        **(
            {
                "policy_loc_mode": getattr(session, "_effective_policy_loc_mode", None),
                "policy_loc_sensor": session.loc_estimator.cfg.to_dict(),
            }
            if getattr(session, "loc_estimator", None) is not None
            else {}
        ),
        "runtime_meta": session.runtime_meta,
        "gaze_capability": session.gaze_capability,
        "neck_locked": session.body.neck_locked,
        "encoder_noise_std_rad": session.encoder_noise_std_rad,
        "pd_source": session.body.pd_source,
        "effort_source": session.body.effort_source,
        "allow_cross_robot": session.body.allow_cross_robot,
        "seed": session.seed,
        "paused": session.paused,
        "tracker_yaml": str(session.policy_yaml) if session.policy_yaml else None,
        "tracker_onnx": str(onnx) if onnx else None,
        "tracker_sha256": session.tracker_sha256,
        "tracker_yaml_sha256": session.yaml_sha256,
    }
    metrics = {
        **session._metrics(),
        "verifier": world.scene.verify(session.model, session.data, session.history),
    }
    initial_state = {
        "initial_qpos": session._initial_qpos.copy(),
        "initial_qvel": session._initial_qvel.copy(),
    }
    return manifest, session.commands.copy(), session.frames.copy(), session.snapshot, metrics, initial_state


def save_episode(session, episode_dir=None):
    manifest, commands, frames, sample, metrics, initial_state = session._call(lambda: _snapshot(session))
    folder = Path(episode_dir) if episode_dir else ROOT / "runs/web" / uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Episode directory must be empty: {folder}")
    arrays = {
        key: np.array([f[key] for f in frames]) if frames else np.empty((0, *np.shape(sample[key])))
        for key in FIELDS
    }
    for key in ERRORS:
        arrays[key] = np.array([f["cmd_vs_measured"][key] for f in frames])
    arrays.update(initial_state)
    # The operator may pause before saving a live run. Keep the manifest's
    # final switch position separate from the actual clock at each tick.
    live = ~arrays["clock_paused"].astype(bool)
    metrics["unpaused_ticks"] = int(live.sum())
    metrics["unpaused_idle_ticks"] = int(np.diff(arrays["idle_ticks"], prepend=0)[live].sum())
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    (folder / "commands.jsonl").write_text("".join(json.dumps(cmd) + "\n" for cmd in commands))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def replay_episode_headless(episode_dir, *, policy_yaml=None):
    from .session import WebSimSession

    folder = Path(episode_dir)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported episode schema")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        recorded = z["qpos"]
        idle = z["idle_ticks"]
    if recorded.ndim != 2 or not np.isfinite(recorded).all() or idle.shape != recorded.shape[:1]:
        raise ValueError("Invalid recorded trajectory")
    commands = [json.loads(line) for line in (folder / "commands.jsonl").read_text().splitlines()]
    rec_adapter_manifest = manifest.get("adapter_manifest")
    replay_adapter = None
    if isinstance(rec_adapter_manifest, dict) and "policy_loc_mode" in rec_adapter_manifest:
        from s0_bridge.runtime.route_b_adapter import RouteBAdapterConfig

        pl_sensor = rec_adapter_manifest.get("policy_loc_sensor") or {}
        replay_adapter = RouteBAdapterConfig(
            adapter_id=str(rec_adapter_manifest.get("adapter_id", "g1plus_b2_s0_adapter_v1")),
            release_mode_variant=str(rec_adapter_manifest.get("release_mode_variant", manifest.get("release_mode_variant") or "v6.2")),
            reference_mode=str(rec_adapter_manifest.get("reference_mode", manifest.get("reference_mode", "baseline"))),
            g1_plus_flow=rec_adapter_manifest.get("g1_plus_flow", manifest.get("g1_plus_flow")),
            policy_yaml=str(policy_yaml or manifest["tracker_yaml"]),
            global_feedback=rec_adapter_manifest.get("global_feedback"),
            policy_loc_mode=str(rec_adapter_manifest["policy_loc_mode"]),
            policy_loc_freshness_ms=float(pl_sensor.get("loc_freshness_ms", 100.0)),
            policy_loc_seed_offset=int(pl_sensor.get("loc_seed_offset", 0)),
            policy_loc_delay_ticks_override=pl_sensor.get("loc_delay_ticks_override"),
            policy_loc_xy_scale_override_m=pl_sensor.get("loc_xy_scale_override_m"),
            policy_loc_yaw_bias_deg_override=pl_sensor.get("loc_yaw_bias_deg_override"),
        )
    elif isinstance(rec_adapter_manifest, dict) and rec_adapter_manifest.get("global_feedback") is not None:
        from s0_bridge.runtime.route_a_adapter import RouteAAdapterConfig

        replay_adapter = RouteAAdapterConfig(
            adapter_id=str(rec_adapter_manifest.get("adapter_id", "g1plus_b2_s0_adapter_v1")),
            release_mode_variant=str(rec_adapter_manifest.get("release_mode_variant", manifest.get("release_mode_variant") or "v6.2")),
            reference_mode=str(rec_adapter_manifest.get("reference_mode", manifest.get("reference_mode", "baseline"))),
            g1_plus_flow=rec_adapter_manifest.get("g1_plus_flow", manifest.get("g1_plus_flow")),
            policy_yaml=str(policy_yaml or manifest["tracker_yaml"]),
            global_feedback=rec_adapter_manifest.get("global_feedback"),
        )
    replay_policy_loc_mode = None
    replay_policy_loc_sensor = None
    if replay_adapter is None and manifest.get("policy_loc_mode") is not None:
        replay_policy_loc_mode = str(manifest["policy_loc_mode"])
        if isinstance(manifest.get("policy_loc_sensor"), dict):
            from s0_bridge.agent_api.global_feedback import GlobalFeedbackConfig

            replay_policy_loc_sensor = GlobalFeedbackConfig.from_dict(manifest["policy_loc_sensor"])
    with WebSimSession(
        robot=manifest["robot"],
        hand_id=manifest["hand"],
        legacy_dex3=manifest.get("legacy_dex3", True),
        scene=manifest["scene_id"],
        closed_chain=manifest["closed_chain"],
        neck_mode=manifest.get("neck_mode", "neutral_pd"),
        feedback_mode=manifest.get("feedback_mode", "b0"),
        governor_drift_feedback=manifest.get("governor_drift_feedback", True),
        neck_rotation_only=manifest.get("neck_rotation_only", False),
        strict_b2_contract=manifest.get("strict_b2_contract", False),
        sim_time_budget_s=manifest.get("sim_time_budget_s"),
        waypoint_release=manifest.get("waypoint_release"),
        release_mode=manifest.get("release_mode", "legacy"),
        release_mode_variant=manifest.get("release_mode_variant"),
        reference_mode=manifest.get("reference_mode", "baseline"),
        g1_plus_flow=manifest.get("g1_plus_flow"),
        b2_s0_adapter=replay_adapter,
        policy_loc_mode=replay_policy_loc_mode,
        policy_loc_sensor_config=replay_policy_loc_sensor,
        gaze_capability=(
            "full" if manifest.get("neck_mode") in ("sweep", "step") and not manifest.get("neck_locked")
            else manifest.get("gaze_capability", "full")
        ),
        encoder_noise_std_rad=manifest.get("encoder_noise_std_rad", 0.0),
        pd_source=manifest.get("pd_source", "policy"),
        effort_source=manifest.get("effort_source", "policy"),
        allow_cross_robot=manifest.get("allow_cross_robot", False),
        policy_yaml=policy_yaml or manifest["tracker_yaml"],
        seed=manifest["seed"],
        paused=True,
    ) as s:
        if s.tracker_sha256 != manifest["tracker_sha256"] or s.yaml_sha256 != manifest.get(
            "tracker_yaml_sha256", s.yaml_sha256
        ):
            raise ValueError("Tracker checksum mismatch")
        requires_adapter_manifest = (
            manifest.get("manifest_format") == "v7_adapter_provenance"
            or "reference_mode" in manifest
            or "g1_plus_flow" in manifest
            or manifest.get("release_mode_variant") is not None
            or "adapter_manifest" in manifest
        )
        if requires_adapter_manifest:
            if manifest.get("manifest_format") == "v7_adapter_provenance" and manifest.get("tracker_yaml") is None:
                raise ValueError("V7 provenance manifest is missing tracker_yaml")
            if s.adapter_manifest is not None or manifest.get("adapter_manifest") is not None:
                from s0_bridge.runtime.route_b_adapter import verify_route_b_manifest

                verify_route_b_manifest(manifest.get("adapter_manifest"), s.adapter_manifest)
        if recorded.shape[1] != s.model.nq:
            raise ValueError("Recorded trajectory does not match the plant")
        first_step, initial = s._seq, s.snapshot
        # Reconstruct unique exposure events at their exact simulation ticks so
        # mid-idle SLAM relocalization jumps and reused observations match live execution bit-for-bit.
        pending_exposures: dict[int, list[float]] = {}
        if s.global_fb is not None or s.loc_estimator is not None:
            for entry in commands:
                if "exposure_sim_step" in entry and "frame" in entry:
                    et = int(entry["exposure_sim_step"]) - first_step
                    if et not in pending_exposures:
                        pending_exposures[et] = list(entry["frame"][0][:2])

            def _maybe_fire_exposure():
                cur = len(s.frames)
                if cur in pending_exposures:
                    ref_xy = pending_exposures.pop(cur)
                    if s.global_fb is not None:
                        s.global_fb.on_exposure(ref_xy)
                    if s.loc_estimator is not None:
                        ep_frame = s._episode_world_frame
                        yaw_off = (
                            float(ep_frame.yaw_w)
                            if (s.feedback_mode == "b0" and ep_frame is not None)
                            else 0.0
                        )
                        s.loc_estimator.on_exposure(
                            ref_xy,
                            q_29=s.data.qpos[s.body.q],
                            attitude=s._control_pose[0, 3:],
                            frame_yaw_offset_rad=yaw_off,
                        )

            _orig_tick = s._tick

            def _replay_tick(window, settle=False, *, idle=False):
                _orig_tick(window, settle, idle=idle)
                if not settle:
                    _maybe_fire_exposure()

            s._tick = _replay_tick
            s._call(_maybe_fire_exposure)

        def advance(tick):
            missing = tick - len(s.frames)
            # The final clock mode says nothing about earlier unpaused gaps.
            # Each missing frame must be an actual idle tick in the recording.
            if missing < 0 or tick > len(recorded) or not np.array_equal(
                idle[len(s.frames):tick], s.idle_ticks + np.arange(1, missing + 1)
            ):
                raise ValueError("Command timing does not match the recorded trajectory")
            for _ in range(missing):
                s._idle()

        for entry in commands:
            if entry["status"] not in ("ok", "stopped", "cancelled", "paused_for_replan"):
                continue
            steps_executed = entry.get("steps_executed")
            if entry["status"] == "cancelled" and not steps_executed:
                continue
            s._call(partial(advance, entry["start_tick"]))
            if entry.get("operation") == "push":
                push_steps = entry.get("steps_executed")
                if push_steps == 0:
                    continue
                push_cmd = dict(entry["command"])
                if push_steps is not None:
                    push_cmd["duration_s"] = push_steps * 0.02
                s.apply_push(**push_cmd)
            else:
                if "requested_command" in entry:
                    numeric, used = resolve_measured_waypoints(
                        entry["requested_command"], entry["points_O"], observation_id=entry["observation_id"]
                    )
                    if (numeric != entry["command"] or used != entry["points_O"]
                            or any(not key.startswith(entry["observation_id"] + "/") for key in used)):
                        raise ValueError("Measured command replay mismatch")
                frame = ObsFrameO(*entry["frame"])
                judge = None
                if s.feedback_mode == "b2":
                    # The physical anchor affects the score but not the controls.
                    # Rebuild it at exposure: a shifted anchor can replay identical qpos.
                    tick = (entry["exposure_sim_step"] - first_step
                            if "exposure_sim_step" in entry else entry["start_tick"])
                    if not 0 <= tick <= len(s.frames):
                        raise ValueError("Invalid exposure tick")
                    exposure = s.frames[tick - 1] if tick else initial
                    judge = se2_from_pelvis(exposure["sparse5_meas_pos"][0], exposure["sparse5_meas_quat"][0])
                    if entry.get("judge_frame") != [judge.origin_w.tolist(), judge.yaw_w]:
                        raise ValueError("Physical scoring frame mismatch at exposure")
                if (s.global_fb is not None or s.loc_estimator is not None) and "exposure_sim_step" in entry:
                    s._replay_has_exposure_anchor = True
                max_steps = int(steps_executed) if entry["status"] == "cancelled" else None
                result = s._call(
                    partial(
                        s._execute,
                        entry["command"],
                        None,
                        entry["source"],
                        False,
                        False,
                        frame,
                        max_steps,
                        judge,
                    )
                )
                if result["status"] != entry["status"]:
                    raise ValueError("Command replay status mismatch")
                if result["steps_executed"] != steps_executed:
                    raise ValueError("Command duration mismatch")
        s._call(lambda: advance(len(recorded)))
        if not np.array_equal(idle, [f["idle_ticks"] for f in s.frames]):
            raise ValueError("Idle ticks do not match the replay")
        diff = 0.0
        for f, row in zip(s.frames, recorded, strict=True):
            if not np.isfinite(f["qpos"]).all():
                raise ValueError("Non-finite qpos in replay")
            diff = max(diff, float(np.max(abs(f["qpos"] - row))))
        return {**s.finish(), "max_qpos_diff": diff, "frames": len(s.frames)}
