"""Frozen 50 Hz episode snapshots and command-level cold replay."""

import json
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

from s0_data.agent_synth.online import ObsFrameO, resolve_measured_waypoints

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
    return manifest, session.commands.copy(), session.frames.copy(), session.snapshot, metrics


def save_episode(session, episode_dir=None):
    manifest, commands, frames, sample, metrics = session._call(lambda: _snapshot(session))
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
    commands = [json.loads(line) for line in (folder / "commands.jsonl").read_text().splitlines()]
    with WebSimSession(
        robot=manifest["robot"],
        hand_id=manifest["hand"],
        legacy_dex3=manifest.get("legacy_dex3", True),
        scene=manifest["scene_id"],
        closed_chain=manifest["closed_chain"],
        neck_mode=manifest.get("neck_mode", "neutral_pd"),
        feedback_mode=manifest.get("feedback_mode", "b0"),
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
                s.apply_push(**entry["command"])
            else:
                if "requested_command" in entry:
                    numeric, used = resolve_measured_waypoints(
                        entry["requested_command"], entry["points_O"], observation_id=entry["observation_id"]
                    )
                    if (numeric != entry["command"] or used != entry["points_O"]
                            or any(not key.startswith(entry["observation_id"] + "/") for key in used)):
                        raise ValueError("Measured command replay mismatch")
                frame = ObsFrameO(*entry["frame"])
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
                        ObsFrameO(*entry["judge_frame"]) if "judge_frame" in entry else None,
                    )
                )
                if result["status"] != entry["status"]:
                    raise ValueError("Command replay status mismatch")
        s._call(lambda: advance(len(recorded)))
        diff = max(
            (float(np.max(abs(f["qpos"] - row))) for f, row in zip(s.frames, recorded, strict=True)),
            default=0.0,
        )
        return {**s.finish(), "max_qpos_diff": diff, "frames": len(s.frames)}
