"""Key allowlists for the public visual robot tools and their JSON turn logs.

A dict describes named children, a one-element list describes repeated records,
and a tuple denotes alternatives. Leaf fields never accept nested containers.
"""

from .mcp_server import tools_for_gaze


def _fields(names):
    return dict.fromkeys(names.split())


_VECTOR = [float]
_OPTIONAL_VECTOR = (_VECTOR, type(None))
_IMAGE = _fields("image_mime image_jpeg_b64")
_BUDGET = _fields("sim_time_budget_s sim_time_remaining_s steps_remaining")
_HAND = {
    "grip": None,
    "finger_q_rad": _VECTOR,
    "finger_closure": float,
    "finger_tracking_err_rad": float,
    **dict.fromkeys(("palm_pos_O", "palm_normal_O", "fingers_dir_O", "thumb_dir_O"), _VECTOR),
}
_SENSOR_OBSERVATION = {
    **_fields("observation_id task_prompt sim_time_s pelvis_z_m upright fell exposure_sim_step"),
    **_BUDGET,
    "torso_rpy_deg": _VECTOR,
    "hands": {"left": _HAND, "right": _HAND},
    "obs_audit_mode": str,
    "cam_pose_O": {"pos": _VECTOR, "forward": _VECTOR},
    "neck_state": {
        "mode": str, "pitch_deg": float, "yaw_deg": float,
        "pitch_vel_deg_s": float, "yaw_vel_deg_s": float,
    },
    "camera": {
        **_fields("width height fovy_deg"),
        "coord_range": _VECTOR,
    },
}
_OBSERVATION = {
    **_SENSOR_OBSERVATION,
    "camera": {**_SENSOR_OBSERVATION["camera"], "intrinsics": _VECTOR},
    "neck": {
        "pitch_deg": float,
        "yaw_deg": float,
        "locked": bool,
        "pitch_limits_deg": _VECTOR,
        "yaw_limits_deg": _VECTOR,
        "cam_pose_O": {"pos": _VECTOR, "forward": _VECTOR},
    },
}
_TRACKING = {
    **_fields(
        "pelvis_pos_err_m pelvis_yaw_cmd_deg pelvis_yaw_meas_deg pelvis_yaw_err_deg "
        "left_palm_err_m right_palm_err_m"
    ),
    **{
        f"{part}_{kind}_O": _VECTOR
        for part in ("pelvis", "left_palm", "right_palm")
        for kind in ("cmd", "meas")
    },
    "grip": _fields("left right"),
}
_SENSOR_RECEIPT = {
    **_fields("stop_reason steps_executed planned_steps duration_s fell idle_ticks sim_time_s"),
    **_BUDGET,
    "proprio_receipt": {
        "grip": _fields("left right"),
        "upright": bool,
        **dict.fromkeys((
            "neck_pitch_deg", "neck_yaw_deg", "pelvis_z_m",
            "left_finger_closure", "right_finger_closure",
            "left_finger_tracking_err_rad", "right_finger_tracking_err_rad",
        ), float),
    },
    "observation": _SENSOR_OBSERVATION,
    "intermediate_observations": [{**_SENSOR_OBSERVATION, **_IMAGE}],
}
_RECEIPT = {
    **_SENSOR_RECEIPT,
    "observation": _OBSERVATION,
    "intermediate_observations": [{**_OBSERVATION, **_IMAGE}],
    **_fields(
        "stretched stretched_duration_s episode_budget_exhausted idle_grip_drop idle_pelvis_drift_m "
        "idle_palm_drift_m torque_sat_pct self_coll_pct total_ticks min_pelvis_z_m"
    ),
    "cmd_vs_measured": _TRACKING,
}
_COMMON = {
    **_fields(
        "status reason message observation_id expected_observation_id calls_remaining calls_used max_calls"
    ),
    **_IMAGE,
    "details": {
        **_fields(
            "field value min max side t_s dist_m max_reach_m excess_m waypoint_index "
            "frame_index duration_s wait_s total_duration_s max_duration_s needed_duration_s "
            "min_gait_duration_s max_xy_drift_m max_yaw_drift_deg"
        ),
        "bounds": _VECTOR,
        "wrist_pos_O": _VECTOR,
        "shoulder_pos_O": _VECTOR,
    },
}
_LEGACY_DETAILS = {**_COMMON["details"], **_fields("xy_drift_m yaw_drift_deg")}
_B1_DETAILS = {
    **_fields("field value min max side waypoint_index max_duration_s max_reach_m max_xy_drift_m max_yaw_drift_deg"),
    "bounds": _VECTOR,
}
_RESPONSES = {
    "observe": _OBSERVATION,
    "execute": _RECEIPT,
    "perceive": {
        "points": [
            {
                **_fields("index label valid depth_m"),
                "measurement_id": str,
                "norm_xy": _VECTOR,
                "pixel_xy": _VECTOR,
                "pos_O": _OPTIONAL_VECTOR,
            }
        ]
    },
    "perceive_region": {
        "regions": [
            {
                **_fields("index label valid n_valid_pixels"),
                "box_norm": _VECTOR,
                **dict.fromkeys(
                    ("median_O", "center_O", "bbox_min_O", "bbox_max_O", "size_m"), _OPTIONAL_VECTOR
                ),
            }
        ]
    },
    "finish": _fields("finished reported_status"),
}


def _request_keys(schema):
    """Reuse MCP's nested command keys. Command validity belongs to the compiler."""
    if "properties" in schema:
        return {k: _request_keys(v) for k, v in schema["properties"].items()}
    if "items" in schema:
        return [_request_keys(schema["items"])]
    if "oneOf" in schema:  # Palm orientation also accepts a quaternion array.
        return (*map(_request_keys, schema["oneOf"]), _VECTOR)
    return {"number": float, "boolean": bool}.get(schema.get("type"))


_REQUESTS = {
    tool["name"].removeprefix("robot_"): _request_keys(tool["inputSchema"])
    for tool in tools_for_gaze("full", measurement_refs=True)
}
# The broker also accepts flat commands and normalized coordinate arrays.
_REQUESTS["execute"].update(_REQUESTS["execute"]["command"])
_REQUESTS["perceive"]["points"] = [({"label": None, "x": float, "y": float, "xy": _VECTOR}, _VECTOR)]
_REQUESTS["perceive_region"]["boxes"] = [
    ({**_fields("label x1 y1 x2 y2"), "box": _VECTOR, "xyxy": _VECTOR}, _VECTOR)
]
_DROP = object()


def _project(value, schema):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            return _DROP
        return {
            key: child
            for key, item in value.items()
            if key in schema and (child := _project(item, schema[key])) is not _DROP
        }
    if isinstance(schema, list):
        if not isinstance(value, list):
            return _DROP
        result = [_project(item, schema[0]) for item in value]
        return _DROP if _DROP in result else result
    if isinstance(schema, tuple):
        for option in schema:
            child = _project(value, option)
            if child is not _DROP:
                return child
        return _DROP
    if schema is float:
        return value if type(value) in (float, int) else _DROP
    if schema is not None:
        return value if isinstance(value, schema) else _DROP
    return value if value is None or isinstance(value, (str, int, float)) else _DROP


def _collect_public_subkeys(schema, out):
    """Collect leaf/nested field schemas already declared in a public tool's request schema."""
    if isinstance(schema, dict):
        for key, sub in schema.items():
            if key not in out:
                out[key] = sub
            elif out[key] != sub:
                prev = list(out[key]) if isinstance(out[key], tuple) else [out[key]]
                if sub not in prev:
                    prev.append(sub)
                out[key] = tuple(prev)
            _collect_public_subkeys(sub, out)
    elif isinstance(schema, (list, tuple)):
        for item in schema:
            _collect_public_subkeys(item, out)


def _rejected_request_schema(op):
    base = dict(_REQUESTS[op])
    subkeys = {}
    _collect_public_subkeys(base, subkeys)
    # Only allow misplaced keys that are already declared public fields of this tool.
    merged = {**subkeys, **base}
    if op == "execute" and isinstance(base.get("command"), dict):
        merged["command"] = {**subkeys, **base["command"]}
    return merged


_REJECTED_REQUESTS = {op: _rejected_request_schema(op) for op in _REQUESTS}

# B1 still compiles from simulator poses. A rejected command can reveal
# the pose through both the structured fields and numbers in the message.
_B1_ADVICE = {
    "UNREACHABLE_WRIST": "Wrist out of reach. Step closer or change the torso pose and observe again.",
    "SPEED_LIMIT": "Motion too fast. Increase the duration or shorten the move.",
    "DURATION_LIMIT": "Motion too long. Split the command or reduce the wait.",
}


def _response_fields(op, feedback_mode):
    # Select by the trusted session, never by a tool argument or response label.
    if feedback_mode in ("b1", "b2"):
        if op == "execute":
            fields = _SENSOR_RECEIPT
        elif op == "observe":
            fields = _SENSOR_OBSERVATION
        else:
            fields = _RESPONSES[op]
        return {**fields, "details": _B1_DETAILS} if feedback_mode == "b1" else fields
    if feedback_mode == "b0":
        return {**_RESPONSES[op], "details": _LEGACY_DETAILS}
    raise ValueError(f"Unknown feedback mode: {feedback_mode!r}")


def public_response(response, op=None, *, feedback_mode="b0"):
    fields = _response_fields(op, feedback_mode) if op else {
        k: v for name in _RESPONSES for k, v in _response_fields(name, feedback_mode).items()
    }
    if not isinstance(response, dict):
        return {}
    out = _project(response, {**_COMMON, **fields})
    if feedback_mode == "b1" and out.get("reason") in _B1_ADVICE:
        out["message"] = _B1_ADVICE[out["reason"]]
        out.pop("details", None)
    if feedback_mode != "b0" and out.get("status") == "error":
        # Broker exceptions can include private simulator diagnostics.
        out["message"] = "Robot tool error. Check the run log."
        out.pop("details", None)
    return out


def public_turn(turn, *, feedback_mode="b0"):
    if not isinstance(turn, dict) or not isinstance(turn.get("op"), str) or turn["op"] not in _REQUESTS:
        return False
    op = turn["op"]
    resp = turn.get("response")
    if isinstance(resp, dict) and resp.get("status") in ("error", "rejected"):
        if public_response(resp, op, feedback_mode=feedback_mode) != resp:
            return False
    schema = {
        **_fields(
            "turn_index timestamp_s elapsed_ms op calls_used image_rel_path interface "
            "tool_surface perception_mode actor_type"
        ),
        "request": _REQUESTS[op],
        "response": {**_COMMON, **_response_fields(op, feedback_mode)},
    }
    if _project(turn, schema) == turn:
        return True
    # When the broker rejects a misplaced public argument (e.g. 'grip_at' placed at top-level
    # command instead of hands.<side>), allow ONLY keys and value types already declared in
    # that tool's public request schema while keeping strict allowlist validation everywhere.
    if isinstance(resp, dict) and resp.get("status") == "rejected" and resp.get("reason") == "INVALID_SCHEMA":
        relaxed = {**schema, "request": _REJECTED_REQUESTS[op]}
        return _project(turn, relaxed) == turn
    return False
