"""Offline B2 contract, exposure-FK, pure-tool witness, and SuperSONIC 3-layer error audit.

Read-only offline diagnostics. Never imported by online agents and never mutates
public turn logs or runtime metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from harness.env_adapter import (
    DEX3_GRASP_POCKET_IN_WRIST,
    DEX3_JOINT_SUFFIXES,
    norm_to_pixel,
    unproject_pixel_to_O,
)
from s0_bridge.agent_api.gaze import G1_PLUS_CAMERA, camera_pose
from s0_data.agent_synth.online import (
    ObsFrameO,
    palm_axes_from_quat,
    se2_from_pelvis,
    wrist_to_palm_pose,
)
from web.composer import BodyControl, compose_world

DT = 0.02
SIDES = ("left", "right")
FIVE_TOOL_NAMES = (
    "robot_observe",
    "robot_perceive",
    "robot_perceive_region",
    "robot_execute",
    "robot_finish",
)


def _canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _judge_transform(frame_pair: list, judge_pair: list) -> ObsFrameO:
    frame = ObsFrameO(np.asarray(frame_pair[0], dtype=float), float(frame_pair[1]))
    judge = ObsFrameO(np.asarray(judge_pair[0], dtype=float), float(judge_pair[1]))
    rot = ObsFrameO(np.zeros(3), judge.yaw_w - frame.yaw_w)
    return ObsFrameO(judge.origin_w - rot.O_to_world_vec(frame.origin_w), rot.yaw_w)


def _palm_offset_for_side(side: str) -> tuple[np.ndarray, np.ndarray]:
    pocket = DEX3_GRASP_POCKET_IN_WRIST[side]
    return np.asarray(pocket["pos"], dtype=float), np.asarray(pocket["quat"], dtype=float)


def _verify_jpeg_file(path: Path) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    raw = path.read_bytes()
    if not (raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")):
        return False, None
    try:
        with Image.open(path) as im:
            if im.format != "JPEG":
                return False, None
            im.load()
    except Exception:
        return False, None
    return True, hashlib.sha256(raw).hexdigest()


def _expects_image(turn: dict[str, Any]) -> bool:
    op = turn.get("op")
    resp = turn.get("response") or {}
    status = resp.get("status")
    if op in ("observe", "perceive", "perceive_region") and status == "ok":
        return True
    if op == "execute" and status not in ("rejected", "error", "cancelled"):
        return True
    return False


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_finite_vec(val: Any, length: int) -> bool:
    return isinstance(val, list) and len(val) == length and all(_is_finite_num(x) for x in val)


def _requested_norm_xy(entry: Any) -> tuple[float, float, str | None]:
    if isinstance(entry, dict):
        if "xy" in entry:
            xy = entry["xy"]
            return float(xy[0]), float(xy[1]), entry.get("label")
        return float(entry["x"]), float(entry["y"]), entry.get("label")
    return float(entry[0]), float(entry[1]), None


def audit_exposure_fk(
    turns: list[dict[str, Any]],
    replay_dir: str | Path,
    *,
    first_step: int = 25,
    atol_pos_m: float = 0.015,
    atol_dir: float = 0.03,
    atol_deg: float = 1.5,
    atol_finger_rad: float = 2e-3,
    atol_perceive_m: float = 0.015,
) -> dict[str, Any]:
    """Verify exposure monotonicity, unique IDs, full 3D pixel unprojection, and MuJoCo FK at EVERY exposure.

    Fails closed on empty histories, zero exposures, reused observation_ids, missing replay evidence
    (including initial_qpos/initial_qvel at tick 25), spoofed camera/neck/palms/fingers, or displaced
    perceive 3D points (lateral, vertical, or axial).
    """
    issues: list[str] = []
    if not turns:
        return {"passed": False, "issues": ["empty turn history"], "num_exposures": 0, "fk_checked": 0}

    rdir = Path(replay_dir)
    mpath = rdir / "manifest.json"
    tpath = rdir / "trajectory.npz"
    if not mpath.is_file() or not tpath.is_file():
        return {
            "passed": False,
            "issues": ["missing replay manifest.json or trajectory.npz"],
            "num_exposures": 0,
            "fk_checked": 0,
        }

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    encoder_noise_deg = math.degrees(float(manifest.get("encoder_noise_std_rad", 0.0)))
    with np.load(tpath, allow_pickle=False) as z:
        qpos_arr = np.asarray(z["qpos"], dtype=float)
        qvel_arr = np.asarray(z["qvel"], dtype=float)
        init_qpos = np.asarray(z["initial_qpos"], dtype=float) if "initial_qpos" in z.files else None
        init_qvel = np.asarray(z["initial_qvel"], dtype=float) if "initial_qvel" in z.files else None

    world = compose_world(
        manifest["robot"],
        manifest["hand"],
        manifest["scene_id"],
        manifest["seed"],
        manifest.get("closed_chain", False),
        legacy_dex3=manifest.get("legacy_dex3", False),
        neck_mode=manifest.get("neck_mode", "neutral_pd"),
    )
    model = world.model
    data = mj.MjData(model)
    body_ctrl = BodyControl(
        world,
        pd_source=manifest.get("pd_source", "policy"),
        effort_source=manifest.get("effort_source", "policy"),
        allow_cross_robot=manifest.get("allow_cross_robot", False),
        neck_locked=manifest.get("neck_locked", False),
    )
    bids = [model.body(b).id for b in world.robot_spec.sparse5_bodies]
    finger_q_idx: dict[str, np.ndarray] = {}
    if manifest["hand"] == "dex3_1" and not manifest.get("legacy_dex3", False):
        for side in SIDES:
            finger_q_idx[side] = np.array(
                [model.jnt_qposadr[model.joint(f"{side}_hand_{suf}_joint").id] for suf in DEX3_JOINT_SUFFIXES],
                dtype=int,
            )

    seen_oids: set[str] = set()
    cam_ctx_by_oid: dict[str, dict[str, Any]] = {}
    last_oid: str | None = None
    last_step: int | None = None
    exposure_steps: list[int] = []
    fk_checked = 0
    perceive_checked = 0

    for idx, turn in enumerate(turns, 1):
        op = turn.get("op")
        req = turn.get("request") or {}
        resp = turn.get("response") or {}
        status = resp.get("status")
        if op in ("perceive", "perceive_region", "execute") and status not in ("rejected", "error"):
            oid = req.get("observation_id")
            if oid != last_oid:
                issues.append(f"turn[{idx}]: {op} used stale/unknown observation_id {oid!r} != {last_oid!r}")

        # Full 3D pixel ray unprojection check bound to the ORIGINAL requested pixels!
        if op == "perceive" and status == "ok":
            ctx = cam_ctx_by_oid.get(str(last_oid))
            if ctx is None:
                issues.append(f"turn[{idx}]: perceive without verified exposure camera context")
            else:
                req_pts = req.get("points") or []
                resp_pts = resp.get("points") or []
                if len(req_pts) != len(resp_pts):
                    issues.append(f"turn[{idx}]: perceive point count {len(resp_pts)} != requested {len(req_pts)}")
                for p_i, (req_pt, pt) in enumerate(zip(req_pts, resp_pts)):
                    try:
                        rx, ry, rlabel = _requested_norm_xy(req_pt)
                    except (KeyError, IndexError, TypeError, ValueError):
                        issues.append(f"turn[{idx}].points[{p_i}]: malformed requested point")
                        continue
                    expected_nxy = [round(rx, 1), round(ry, 1)]
                    if pt.get("norm_xy") != expected_nxy:
                        issues.append(
                            f"turn[{idx}].points[{p_i}]: returned norm_xy {pt.get('norm_xy')} != requested {expected_nxy}"
                        )
                    if rlabel is not None and pt.get("label") != rlabel:
                        issues.append(
                            f"turn[{idx}].points[{p_i}]: returned label {pt.get('label')!r} != requested {rlabel!r}"
                        )
                    if not pt.get("valid"):
                        continue
                    if not _is_finite_num(pt.get("depth_m")) or float(pt["depth_m"]) <= 0.0:
                        issues.append(f"turn[{idx}].points[{p_i}]: valid=true with invalid depth_m={pt.get('depth_m')!r}")
                        continue
                    if not _is_finite_vec(pt.get("pos_O"), 3):
                        issues.append(f"turn[{idx}].points[{p_i}]: valid=true with invalid pos_O={pt.get('pos_O')!r}")
                        continue
                    u, v = norm_to_pixel(rx, ry, ctx["width"], ctx["height"])
                    expected_p_o = unproject_pixel_to_O(
                        u,
                        v,
                        float(pt["depth_m"]),
                        width=ctx["width"],
                        height=ctx["height"],
                        fovy_deg=ctx["fovy_deg"],
                        cam_pos_w=ctx["cam_pos_w"],
                        cam_rot_w=ctx["cam_rot_w"],
                        obs_frame=ctx["obs_frame"],
                    )
                    actual_p_o = np.asarray(pt["pos_O"], dtype=float)
                    err_m = float(np.linalg.norm(actual_p_o - expected_p_o))
                    if not (math.isfinite(err_m) and err_m <= atol_perceive_m):
                        issues.append(
                            f"turn[{idx}].points[{p_i}]: 3D unprojection mismatch "
                            f"(err={err_m * 1000:.1f} mm, actual={actual_p_o.round(4).tolist()}, "
                            f"expected={expected_p_o.round(4).tolist()})"
                        )
                        continue
                    perceive_checked += 1

        obs = resp if (op == "observe" and status == "ok") else (
            resp.get("observation") if (op == "execute" and isinstance(resp.get("observation"), dict)) else None
        )
        if op == "execute" and status not in ("rejected", "error", "cancelled") and obs is None:
            issues.append(f"turn[{idx}]: execute with status={status!r} missing required observation")
            continue
        if obs is None:
            continue

        oid = obs.get("observation_id")
        step = obs.get("exposure_sim_step")
        if not isinstance(oid, str) or not oid:
            issues.append(f"turn[{idx}]: missing observation_id")
            continue
        if oid in seen_oids:
            issues.append(f"turn[{idx}]: reused observation_id {oid!r}")
        if obs.get("obs_audit_mode") != "B2":
            issues.append(f"turn[{idx}]: obs_audit_mode={obs.get('obs_audit_mode')!r} != 'B2'")
        if type(step) is not int or step < 0:
            issues.append(f"turn[{idx}]: invalid exposure_sim_step={step!r}")
            continue
        if last_step is not None and step < last_step:
            issues.append(f"turn[{idx}]: non-monotonic exposure_sim_step {step} < {last_step}")
        if "sim_time_s" in obs and abs(round(float(obs["sim_time_s"]) / DT) - step) > 0:
            issues.append(
                f"turn[{idx}]: sim_time_s={obs['sim_time_s']} disagrees with exposure_sim_step={step}"
            )
        if "sim_time_budget_s" in obs and "steps_remaining" in obs:
            expected_max = round(float(obs["sim_time_budget_s"]) / DT) + first_step
            expected_left = max(0, expected_max - step)
            if obs["steps_remaining"] != expected_left:
                issues.append(
                    f"turn[{idx}]: steps_remaining={obs['steps_remaining']} != expected {expected_left}"
                )
        if op == "execute" and status == "ok" and last_step is not None:
            steps_exec = resp.get("steps_executed", 0)
            if step - last_step < steps_exec:
                issues.append(
                    f"turn[{idx}]: exposure delta {step - last_step} < steps_executed {steps_exec}"
                )

        # Select exact MuJoCo state for EVERY exposure, including initial exposure at tick 25!
        frame_idx = step - first_step - 1
        if frame_idx == -1:
            if init_qpos is None or init_qvel is None:
                issues.append(f"turn[{idx}]: missing initial_qpos/initial_qvel in trajectory.npz for tick {step}")
                q_row = v_row = None
            else:
                q_row, v_row = init_qpos, init_qvel
        elif 0 <= frame_idx < len(qpos_arr):
            q_row, v_row = qpos_arr[frame_idx], qvel_arr[frame_idx]
        else:
            issues.append(f"turn[{idx}]: exposure_sim_step={step} out of trajectory bounds (len={len(qpos_arr)})")
            q_row = v_row = None

        if q_row is not None and v_row is not None:
            fk_checked += 1
            data.qpos[:] = q_row
            data.qvel[:] = v_row
            mj.mj_forward(model, data)

            neck = obs.get("neck_state") or {}
            cam = obs.get("cam_pose_O") or {}
            pelvis_z = obs.get("pelvis_z_m")
            torso_rpy = obs.get("torso_rpy_deg")

            # 1. Neck encoders & velocities
            neck_tol = max(atol_deg, 5.0 * encoder_noise_deg)
            true_pitch_deg = math.degrees(float(data.qpos[body_ctrl.aux_q[0]]))
            true_yaw_deg = math.degrees(float(data.qpos[body_ctrl.aux_q[1]]))
            if not _is_finite_num(neck.get("pitch_deg")) or not (abs(float(neck["pitch_deg"]) - true_pitch_deg) <= neck_tol):
                issues.append(f"turn[{idx}]: neck pitch mismatch ({neck.get('pitch_deg')!r} vs {true_pitch_deg:.3f})")
            if not _is_finite_num(neck.get("yaw_deg")) or not (abs(float(neck["yaw_deg"]) - true_yaw_deg) <= neck_tol):
                issues.append(f"turn[{idx}]: neck yaw mismatch ({neck.get('yaw_deg')!r} vs {true_yaw_deg:.3f})")
            true_vp = math.degrees(float(data.qvel[body_ctrl.aux_v[0]]))
            true_vy = math.degrees(float(data.qvel[body_ctrl.aux_v[1]]))
            if (
                not _is_finite_num(neck.get("pitch_vel_deg_s"))
                or not _is_finite_num(neck.get("yaw_vel_deg_s"))
                or not (abs(float(neck["pitch_vel_deg_s"]) - true_vp) <= 0.5)
                or not (abs(float(neck["yaw_vel_deg_s"]) - true_vy) <= 0.5)
            ):
                issues.append(f"turn[{idx}]: neck velocity mismatch vs trajectory qvel")

            # 2. Pelvis-grounded frame O FK for camera, torso, and palms
            frame_o = se2_from_pelvis(data.xpos[bids[0]], data.xquat[bids[0]])
            torso_rot_w = data.xmat[bids[1]].reshape(3, 3)
            c_local, c_rot_local = camera_pose(
                math.radians(true_pitch_deg),
                math.radians(true_yaw_deg),
                mount=G1_PLUS_CAMERA,
            )
            cam_pos_w = data.xpos[bids[1]] + torso_rot_w @ c_local
            cam_rot_w = torso_rot_w @ c_rot_local
            cam_pos_o = frame_o.world_to_O_point(cam_pos_w)
            cam_fwd_o = frame_o.world_to_O_vec(-cam_rot_w[:, 2])
            if not _is_finite_vec(cam.get("pos"), 3) or not (float(np.linalg.norm(np.asarray(cam["pos"], dtype=float) - cam_pos_o)) <= atol_pos_m):
                issues.append(f"turn[{idx}]: cam_pose_O.pos FK mismatch ({cam.get('pos')!r})")
            if not _is_finite_vec(cam.get("forward"), 3) or not (float(np.linalg.norm(np.asarray(cam["forward"], dtype=float) - cam_fwd_o)) <= atol_dir):
                issues.append(f"turn[{idx}]: cam_pose_O.forward FK mismatch ({cam.get('forward')!r})")
            if not _is_finite_num(pelvis_z) or not (abs(float(pelvis_z) - float(data.xpos[bids[0], 2])) <= 0.03):
                issues.append(f"turn[{idx}]: pelvis_z_m FK mismatch ({pelvis_z!r} vs {data.xpos[bids[0], 2]:.4f})")
            _, torso_q_o = frame_o.world_to_O_pose(data.xpos[bids[1]], data.xquat[bids[1]])
            true_rpy = Rotation.from_quat(np.roll(torso_q_o, -1)).as_euler("xyz", degrees=True)
            if not _is_finite_vec(torso_rpy, 3) or not (float(np.max(np.abs(np.asarray(torso_rpy, dtype=float) - true_rpy))) <= max(3.0, atol_deg)):
                issues.append(f"turn[{idx}]: torso_rpy_deg FK mismatch ({torso_rpy!r} vs {true_rpy.round(2).tolist()})")

            # Store verified camera geometry for subsequent perceive turns on this exposure
            camera_meta = obs.get("camera") or {}
            cam_ctx_by_oid[oid] = {
                "width": int(camera_meta.get("width", 480)),
                "height": int(camera_meta.get("height", 360)),
                "fovy_deg": float(camera_meta.get("fovy_deg", 76.0)),
                "cam_pos_w": cam_pos_w.copy(),
                "cam_rot_w": cam_rot_w.copy(),
                "obs_frame": frame_o,
            }

            # 3. Left & right palm poses and finger encoders
            for side_i, side in enumerate(SIDES, 2):
                h_obs = (obs.get("hands") or {}).get(side) or {}
                off_p, off_q = _palm_offset_for_side(side)
                pw, qw = wrist_to_palm_pose(data.xpos[bids[side_i]], data.xquat[bids[side_i]], off_p, off_q)
                p_o, q_o = frame_o.world_to_O_pose(pw, qw)
                if not _is_finite_vec(h_obs.get("palm_pos_O"), 3) or not (float(np.linalg.norm(np.asarray(h_obs["palm_pos_O"], dtype=float) - p_o)) <= atol_pos_m):
                    issues.append(f"turn[{idx}]: {side} palm_pos_O FK mismatch ({h_obs.get('palm_pos_O')!r})")
                norm_o, fing_o, _ = palm_axes_from_quat(q_o, side)
                if not _is_finite_vec(h_obs.get("palm_normal_O"), 3) or not (float(np.linalg.norm(np.asarray(h_obs["palm_normal_O"], dtype=float) - norm_o)) <= atol_dir):
                    issues.append(f"turn[{idx}]: {side} palm_normal_O FK mismatch")
                if not _is_finite_vec(h_obs.get("fingers_dir_O"), 3) or not (float(np.linalg.norm(np.asarray(h_obs["fingers_dir_O"], dtype=float) - fing_o)) <= atol_dir):
                    issues.append(f"turn[{idx}]: {side} fingers_dir_O FK mismatch")
                if side in finger_q_idx:
                    q_true = data.qpos[finger_q_idx[side]]
                    if not _is_finite_vec(h_obs.get("finger_q_rad"), len(q_true)) or not (float(np.max(np.abs(np.asarray(h_obs["finger_q_rad"], dtype=float) - q_true))) <= atol_finger_rad):
                        issues.append(f"turn[{idx}]: {side} finger_q_rad encoder mismatch")

        seen_oids.add(oid)
        last_oid = oid
        last_step = step
        exposure_steps.append(step)

    if not exposure_steps:
        issues.append("zero exposures recorded")
    elif fk_checked != len(exposure_steps):
        issues.append(f"only {fk_checked}/{len(exposure_steps)} exposures verified by MuJoCo FK")

    return {
        "passed": not issues,
        "issues": issues,
        "num_exposures": len(exposure_steps),
        "fk_checked": fk_checked,
        "perceive_checked": perceive_checked,
        "exposure_steps": exposure_steps,
    }


def decompose_supersonic_errors(replay_dir: str | Path, *, first_step: int = 25) -> dict[str, Any]:
    """Decompose executed commands into intent -> compiled_ref -> actual_exec in exposure frame O.

    Separates completed commands (final commanded waypoint vs end_tick - 1 endpoint) from
    incomplete/truncated commands and explicitly reports any skipped records. In B2 mode,
    missing planned_steps is treated as incomplete (never assumed completed).
    """
    folder = Path(replay_dir)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    commands = [
        json.loads(line)
        for line in (folder / "commands.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        ref_pos = np.asarray(z["sparse5_ref_pos"], dtype=float)
        ref_quat = np.asarray(z["sparse5_ref_quat"], dtype=float)
        meas_pos = np.asarray(z["sparse5_meas_pos"], dtype=float)
        meas_quat = np.asarray(z["sparse5_meas_quat"], dtype=float)

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    use_dex3_pocket = manifest.get("hand") == "dex3_1" and not manifest.get("legacy_dex3", False)
    is_b2 = manifest.get("feedback_mode") == "b2"

    for cmd_idx, entry in enumerate(commands):
        steps = int(entry.get("steps_executed") or 0)
        if steps <= 0:
            if entry.get("status") != "rejected":
                skipped.append({"command_index": cmd_idx, "reason": "zero_steps_executed", "status": entry.get("status")})
            continue
        start_tick = int(entry["start_tick"])
        end_tick = start_tick + steps
        if start_tick < 0 or end_tick > len(ref_pos):
            skipped.append(
                {
                    "command_index": cmd_idx,
                    "reason": "trajectory_bounds_exceeded",
                    "start_tick": start_tick,
                    "end_tick": end_tick,
                    "trajectory_len": len(ref_pos),
                }
            )
            continue

        frame_pair = entry.get("frame")
        judge_pair = entry.get("judge_frame")
        if not frame_pair:
            skipped.append({"command_index": cmd_idx, "reason": "missing_frame"})
            continue
        if is_b2 and not judge_pair:
            skipped.append({"command_index": cmd_idx, "reason": "missing_judge_frame_in_b2"})
            continue
        judge_pair = judge_pair or frame_pair
        judge_O = ObsFrameO(np.asarray(judge_pair[0], dtype=float), float(judge_pair[1]))
        to_world = _judge_transform(frame_pair, judge_pair) if is_b2 else ObsFrameO(np.zeros(3), 0.0)

        planned_steps = entry.get("planned_steps")
        cmd = entry.get("command") or {}
        if is_b2:
            is_completed = bool(
                entry.get("status") == "ok"
                and isinstance(planned_steps, int)
                and steps == planned_steps
            )
        else:
            min_expected = None
            if "duration_s" in cmd:
                min_expected = round((float(cmd["duration_s"]) + float(cmd.get("wait_s", 0.0))) / DT)
            is_completed = bool(
                entry.get("status") == "ok"
                and (planned_steps is None or steps == int(planned_steps))
                and (min_expected is None or steps >= min_expected)
            )

        exposure_step = entry.get("exposure_sim_step")
        exposure_age_ticks = (
            (start_tick + first_step) - int(exposure_step)
            if isinstance(exposure_step, int)
            else None
        )

        ref_jump_mm = None
        if start_tick > 0:
            ref_jump_mm = [
                round(float(1000.0 * np.linalg.norm(ref_pos[start_tick, k] - ref_pos[start_tick - 1, k])), 3)
                for k in range(6)
            ]

        end_i = end_tick - 1
        ref_w_pos, ref_w_quat = to_world.O_to_world_pose(ref_pos[end_i], ref_quat[end_i])
        meas_w_pos, meas_w_quat = meas_pos[end_i], meas_quat[end_i]

        hand_metrics: dict[str, Any] = {}
        for side_idx, side in enumerate(SIDES, 2):
            hspec = (cmd.get("hands") or {}).get(side)
            if not isinstance(hspec, dict):
                continue
            wps = hspec.get("waypoints")
            if not wps or hspec.get("frame", "O") != "O":
                continue
            target_pos = wps[-1].get("pos")
            if not isinstance(target_pos, list) or len(target_pos) != 3:
                continue
            intent_O = np.asarray(target_pos, dtype=float)
            if use_dex3_pocket:
                off_p, off_q = _palm_offset_for_side(side)
                r_palm_w, _ = wrist_to_palm_pose(ref_w_pos[side_idx], ref_w_quat[side_idx], off_p, off_q)
                m_palm_w, _ = wrist_to_palm_pose(meas_w_pos[side_idx], meas_w_quat[side_idx], off_p, off_q)
            else:
                r_palm_w, m_palm_w = ref_w_pos[side_idx], meas_w_pos[side_idx]
            ref_O = judge_O.world_to_O_point(r_palm_w)
            actual_O = judge_O.world_to_O_point(m_palm_w)
            hand_metrics[side] = {
                "scope": "final_waypoint_vs_command_end",
                "num_waypoints": len(wps),
                "intent_O": [round(float(x), 5) for x in intent_O],
                "compiled_ref_O": [round(float(x), 5) for x in ref_O],
                "actual_exec_O": [round(float(x), 5) for x in actual_O],
                "compile_dev_mm": round(float(1000.0 * np.linalg.norm(ref_O - intent_O)), 3),
                "track_err_mm": round(float(1000.0 * np.linalg.norm(actual_O - ref_O)), 3),
                "task_err_mm": round(float(1000.0 * np.linalg.norm(actual_O - intent_O)), 3),
            }

        base_metrics = None
        bm = cmd.get("base_move")
        if isinstance(bm, dict) and isinstance(bm.get("target_xy"), list) and len(bm["target_xy"]) == 2:
            intent_xy = np.asarray(bm["target_xy"], dtype=float)
            ref_xy = judge_O.world_to_O_point(ref_w_pos[0])[:2]
            actual_xy = judge_O.world_to_O_point(meas_w_pos[0])[:2]
            base_metrics = {
                "scope": "target_xy_vs_command_end",
                "intent_xy_O": [round(float(x), 5) for x in intent_xy],
                "compiled_ref_xy_O": [round(float(x), 5) for x in ref_xy],
                "actual_exec_xy_O": [round(float(x), 5) for x in actual_xy],
                "compile_dev_mm": round(float(1000.0 * np.linalg.norm(ref_xy - intent_xy)), 3),
                "track_err_mm": round(float(1000.0 * np.linalg.norm(actual_xy - ref_xy)), 3),
                "task_err_mm": round(float(1000.0 * np.linalg.norm(actual_xy - intent_xy)), 3),
            }

        row = {
            "command_index": cmd_idx,
            "completed": is_completed,
            "status": entry.get("status"),
            "start_tick": start_tick,
            "end_tick": end_tick,
            "steps_executed": steps,
            "planned_steps": planned_steps,
            "exposure_sim_step": exposure_step,
            "exposure_age_ticks": exposure_age_ticks,
            "ref_jump_t0_mm": ref_jump_mm,
            "hands": hand_metrics,
            "base_move": base_metrics,
        }
        if is_completed:
            rows.append(row)
        else:
            incomplete.append(row)

    hand_compile = [m["compile_dev_mm"] for r in rows for m in r["hands"].values()]
    hand_track = [m["track_err_mm"] for r in rows for m in r["hands"].values()]
    hand_task = [m["task_err_mm"] for r in rows for m in r["hands"].values()]
    base_task = [r["base_move"]["task_err_mm"] for r in rows if r["base_move"] is not None]

    def _med(vals: list[float]) -> float | None:
        return None if not vals else round(float(np.median(vals)), 3)

    return {
        "feedback_mode": manifest.get("feedback_mode"),
        "governor_drift_feedback": manifest.get("governor_drift_feedback"),
        "scope": "completed_final_waypoint_endpoints_only",
        "commands_analyzed": len(rows),
        "incomplete_command_count": len(incomplete),
        "skipped_command_count": len(skipped),
        "summary": {
            "hand_waypoint_count": len(hand_task),
            "hand_compile_dev_median_mm": _med(hand_compile),
            "hand_track_err_median_mm": _med(hand_track),
            "hand_task_err_median_mm": _med(hand_task),
            "base_move_count": len(base_task),
            "base_task_err_median_mm": _med(base_task),
        },
        "commands": rows,
        "incomplete_commands": incomplete,
        "skipped_commands": skipped,
    }


def audit_tool_schemas(record_dir: str | Path) -> dict[str, Any]:
    """Validate recorded turn requests against tools.json, separating rejected agent errors."""
    import jsonschema

    folder = Path(record_dir)
    tools = json.loads((folder / "tools.json").read_text(encoding="utf-8"))
    validators = {
        t["name"]: jsonschema.Draft202012Validator(t["inputSchema"])
        for t in tools
    }
    turns = [
        json.loads(line)
        for line in (folder / "agent_turns.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    accepted_errors: list[dict[str, Any]] = []
    rejected_agent_errors: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns, 1):
        tool_name = f"robot_{turn['op']}"
        validator = validators.get(tool_name)
        if validator is None:
            accepted_errors.append({"turn": idx, "op": turn["op"], "error": f"undeclared tool {tool_name}"})
            continue
        errs = [e.message for e in validator.iter_errors(turn["request"])]
        if not errs:
            continue
        item = {"turn": idx, "op": turn["op"], "status": turn["response"].get("status"), "errors": errs[:3]}
        if turn["response"].get("status") in ("rejected", "error"):
            rejected_agent_errors.append(item)
        else:
            accepted_errors.append(item)
    return {
        "passed": not accepted_errors and len(turns) > 0,
        "turns_checked": len(turns),
        "accepted_schema_errors": accepted_errors,
        "rejected_agent_schema_errors": rejected_agent_errors,
    }


def _verify_rpc_witness(
    rpc_file: Path,
    tools: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    image_digests: dict[int, str],
    issues: list[str],
) -> int:
    if not rpc_file.is_file():
        issues.append(f"missing RPC wire witness {rpc_file.name}")
        return 0
    rpc_rows = [json.loads(line) for line in rpc_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rpc_rows or "schemas" not in rpc_rows[0]:
        issues.append("rpc.jsonl missing initial schema header")
        return 0
    if tools and rpc_rows[0]["schemas"] != _canonical_sha(tools):
        issues.append("rpc.jsonl schema digest does not match tools.json")
    call_rows = [r for r in rpc_rows[1:] if "tool" in r]
    if len(call_rows) != len(turns):
        issues.append(f"rpc.jsonl call count {len(call_rows)} != turns count {len(turns)}")
    checked = 0
    for i, (r, t) in enumerate(zip(call_rows, turns), 1):
        checked += 1
        if r.get("tool") != f"robot_{t['op']}":
            issues.append(f"rpc[{i}]: tool {r.get('tool')!r} != robot_{t['op']!r}")
        if r.get("args") != _canonical_sha(t["request"]):
            issues.append(f"rpc[{i}]: args digest missing or mismatch")
        resp_clean = {k: v for k, v in t["response"].items() if k != "image_mime"}
        if r.get("text") != _canonical_sha(resp_clean):
            issues.append(f"rpc[{i}]: response digest missing or mismatch")
        if i in image_digests:
            if r.get("image") != image_digests[i]:
                issues.append(f"rpc[{i}]: JPEG digest missing or mismatch")
        elif "image" in r:
            issues.append(f"rpc[{i}]: unexpected JPEG digest for image-free turn")
    return checked


def audit_transport_witness(
    record_dir: str | Path,
    *,
    expected_tools: list[dict[str, Any]] | None = None,
    driver_kind: str = "openai_compat",
    events_path: str | Path | None = None,
    rpc_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed pure 5-tool passthrough and RPC/event witness audit.

    Requires:
      - Exact 5-tool schema identity (`tools.json`).
      - Non-empty turns (`>= 1`) with PIL-verified JPEG for EVERY image-returning turn.
      - Strict chronological call -> result ordering and argument/response equality.
      - For `mcp_rpc` and `agy`, cryptographic `rpc.jsonl` witness verifying every call's
        tool name, args digest, response digest, and JPEG digest.
    """
    folder = Path(record_dir)
    issues: list[str] = []

    tools_file = folder / "tools.json"
    if not tools_file.is_file():
        issues.append("missing tools.json")
        tools = []
    else:
        tools = json.loads(tools_file.read_text(encoding="utf-8"))
        if tuple(t.get("name") for t in tools) != FIVE_TOOL_NAMES:
            issues.append(f"unexpected tools list: {[t.get('name') for t in tools]}")
        if expected_tools is not None and tools != expected_tools:
            issues.append("tools.json does not match expected tool schema")

    turns_file = folder / "agent_turns.jsonl"
    if not turns_file.is_file():
        return {"passed": False, "unwrapped": False, "wrappers": 0, "issues": [*issues, "missing agent_turns.jsonl"]}
    turns = [json.loads(line) for line in turns_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not turns:
        return {"passed": False, "unwrapped": False, "wrappers": 0, "issues": [*issues, "empty agent_turns.jsonl"]}

    # Verify EVERY image-bearing turn has an authentic JPEG on disk
    image_digests: dict[int, str] = {}
    expected_images = 0
    for i, t in enumerate(turns, 1):
        rel = t.get("image_rel_path")
        need_img = _expects_image(t)
        if need_img:
            expected_images += 1
            if not isinstance(rel, str) or not rel:
                issues.append(f"turn[{i}]: missing required image_rel_path for {t.get('op')}")
                continue
        if rel is not None:
            ok, dig = _verify_jpeg_file(folder / rel)
            if not ok or dig is None:
                issues.append(f"turn[{i}]: missing or invalid JPEG at {rel!r}")
            else:
                image_digests[i] = dig

    rpc_file = Path(rpc_path) if rpc_path is not None else (folder / "rpc.jsonl")
    rpc_checked = 0
    if rpc_file.is_file() or driver_kind in ("mcp_rpc", "agy"):
        rpc_checked = _verify_rpc_witness(rpc_file, tools, turns, image_digests, issues)

    wrappers = 0
    matched_calls = 0
    forbidden_tools: list[str] = []

    if driver_kind == "mcp_rpc":
        matched_calls = rpc_checked
    else:
        ev_file = Path(events_path) if events_path is not None else (folder / f"{driver_kind}_events.jsonl")
        if not ev_file.is_file():
            issues.append(f"missing event stream {ev_file.name}")
        else:
            raw_lines = [line for line in ev_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not raw_lines:
                issues.append("empty event stream")
            else:
                parsed = []
                for ln, line in enumerate(raw_lines, 1):
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        issues.append(f"events[{ln}]: invalid JSON")
                        continue
                    if not isinstance(rec, dict):
                        issues.append(f"events[{ln}]: non-object event")
                        continue
                    parsed.append(rec)

                if driver_kind == "openai_compat":
                    # Strict chronological state machine: tool_call[i] MUST precede tool_result[i]!
                    allowed_kinds = {"status", "assistant", "tool_call", "tool_result", "error", "done"}
                    turn_idx = 0
                    pending_call = None
                    for idx, rec in enumerate(parsed, 1):
                        kind = rec.get("kind")
                        if kind not in allowed_kinds:
                            issues.append(f"events[{idx}]: unsupported openai_compat event kind {kind!r}")
                            continue
                        if kind == "tool_call":
                            if pending_call is not None:
                                issues.append(f"events[{idx}]: overlapping tool_call before prior tool_result")
                            pending_call = rec.get("payload") or {}
                        elif kind == "tool_result":
                            if pending_call is None:
                                issues.append(f"events[{idx}]: tool_result arrived without preceding tool_call")
                                continue
                            if turn_idx >= len(turns):
                                issues.append(f"events[{idx}]: extra tool_result beyond turns length")
                                pending_call = None
                                continue
                            t = turns[turn_idx]
                            turn_idx += 1
                            res_p = rec.get("payload") or {}
                            if pending_call.get("op") != t["op"] or pending_call.get("request") != t["request"]:
                                issues.append(f"openai_compat[{turn_idx}]: tool_call mismatch vs turn")
                            resp_no_img = {k: v for k, v in (res_p.get("response") or {}).items() if k != "image_mime"}
                            turn_no_img = {k: v for k, v in t["response"].items() if k != "image_mime"}
                            if res_p.get("op") != t["op"] or resp_no_img != turn_no_img:
                                issues.append(f"openai_compat[{turn_idx}]: tool_result mismatch vs turn")
                            matched_calls += 1
                            pending_call = None
                    if pending_call is not None:
                        issues.append("dangling tool_call without tool_result")
                    if turn_idx != len(turns):
                        issues.append(f"openai_compat matched {turn_idx} calls != {len(turns)} turns")

                elif driver_kind == "codex":
                    mcp_evs = []
                    for idx, rec in enumerate(parsed, 1):
                        rtype = rec.get("type")
                        if rtype not in {"thread.started", "turn.started", "turn.completed", "item.started", "item.completed"}:
                            issues.append(f"codex[{idx}]: unsupported event type {rtype!r}")
                            continue
                        if rtype != "item.completed":
                            continue
                        item = rec.get("item") or {}
                        itype = item.get("type")
                        if itype == "tool_call" and item.get("tool") == "exec":
                            wrappers += 1
                        elif itype == "mcp_tool_call":
                            if item.get("server") != "s0_robot" or item.get("tool") not in FIVE_TOOL_NAMES:
                                forbidden_tools.append(f"{item.get('server')}:{item.get('tool')}")
                            else:
                                mcp_evs.append(item)
                        elif itype not in {"agent_message", "reasoning"}:
                            forbidden_tools.append(str(itype))
                    if len(mcp_evs) != len(turns):
                        issues.append(f"codex mcp_tool_call count {len(mcp_evs)} != turns {len(turns)}")
                    for i, (ev, t) in enumerate(zip(mcp_evs, turns), 1):
                        if ev.get("tool") != f"robot_{t['op']}" or ev.get("arguments") != t["request"]:
                            issues.append(f"codex[{i}]: mcp arguments mismatch")
                        content = (ev.get("result") or {}).get("content") or []
                        turn_clean = {k: v for k, v in t["response"].items() if k != "image_mime"}
                        if not content or json.loads(content[0].get("text", "null")) != turn_clean:
                            issues.append(f"codex[{i}]: mcp response payload mismatch")
                        matched_calls += 1

                elif driver_kind == "agy":
                    mcp_calls = 0
                    for idx, rec in enumerate(parsed, 1):
                        ev_name = rec.get("event")
                        if ev_name not in {"init", "step_update", "result"}:
                            issues.append(f"agy[{idx}]: unsupported event {ev_name!r}")
                            continue
                        if ev_name == "step_update":
                            su = rec.get("step_update") or {}
                            if su.get("step_type") == "tool" and su.get("state") == "DONE":
                                tname = str(su.get("tool_name", ""))
                                if tname == "call_mcp_tool":
                                    mcp_calls += 1
                                else:
                                    forbidden_tools.append(tname)
                    if mcp_calls != len(turns):
                        issues.append(f"agy mcp call count {mcp_calls} != turns {len(turns)}")
                    # AGY requires rpc.jsonl cryptographic verification (checked above!)
                    matched_calls = min(mcp_calls, rpc_checked)

                else:
                    issues.append(f"unsupported driver_kind {driver_kind!r}")

    if forbidden_tools:
        issues.append(f"forbidden non-robot tools used: {forbidden_tools}")
    if matched_calls < 1:
        issues.append("zero verified tool calls")

    passed = not issues
    unwrapped = bool(passed and wrappers == 0 and matched_calls == len(turns))
    return {
        "passed": passed,
        "unwrapped": unwrapped,
        "driver_kind": driver_kind,
        "turns_checked": len(turns),
        "matched_calls": matched_calls,
        "rpc_checked": rpc_checked,
        "expected_images": expected_images,
        "images_verified": len(image_digests),
        "wrappers": wrappers,
        "forbidden_tools": forbidden_tools,
        "issues": issues,
    }


def audit_hrd_iter8_b2(turns: list[dict[str, Any]], runtime_meta: dict[str, Any]) -> dict[str, Any]:
    """Run frozen HRD Iter8 audit_b2_turns(..., require_runtime_meta=True)."""
    from hrd.verify.obs_audit import audit_b2_turns

    return audit_b2_turns(turns, runtime_meta=runtime_meta, require_runtime_meta=True)
