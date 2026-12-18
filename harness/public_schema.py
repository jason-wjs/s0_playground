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
    **dict.fromkeys(("palm_pos_O", "palm_normal_O", "fingers_dir_O", "thumb_dir_O"), _VECTOR),
}
_OBSERVATION = {
    **_fields("observation_id task_prompt sim_time_s pelvis_z_m upright fell"),
    **_BUDGET,
    "torso_rpy_deg": _VECTOR,
    "hands": {"left": _HAND, "right": _HAND},
    "camera": {
        **_fields("width height fovy_deg"),
        "coord_range": _VECTOR,
        "intrinsics": _VECTOR,
    },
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
_RECEIPT = {
    **_fields(
        "stop_reason steps_executed duration_s stretched stretched_duration_s fell "
        "episode_budget_exhausted idle_ticks idle_grip_drop sim_time_s idle_pelvis_drift_m "
        "idle_palm_drift_m torque_sat_pct self_coll_pct total_ticks min_pelvis_z_m"
    ),
    **_BUDGET,
    "cmd_vs_measured": _TRACKING,
    "observation": _OBSERVATION,
    "intermediate_observations": [{**_OBSERVATION, **_IMAGE}],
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
            "min_gait_duration_s xy_drift_m yaw_drift_deg max_xy_drift_m max_yaw_drift_deg"
        ),
        "bounds": _VECTOR,
        "wrist_pos_O": _VECTOR,
        "shoulder_pos_O": _VECTOR,
    },
}
_RESPONSES = {
    "observe": _OBSERVATION,
    "execute": _RECEIPT,
    "perceive": {
        "points": [
            {
                **_fields("index label valid depth_m"),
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
    tool["name"].removeprefix("robot_"): _request_keys(tool["inputSchema"]) for tool in tools_for_gaze("full")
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


_PRIVILEGED_REQUEST_KEYS = frozenset({
    "qpos",
    "qvel",
    "cam_pos_w",
    "pos_W",
    "item_xy",
    "target_pose_W",
    "gt_pose",
    "object_pose_O",
    "object_name",
    "look_at_object",
    "world_pose",
    "sim_state",
    "image_jpeg_b64",
})


def _has_privileged_key(value) -> bool:
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str) or k in _PRIVILEGED_REQUEST_KEYS or k.endswith(("_W", "_w")):
                return True
            if _has_privileged_key(v):
                return True
        return False
    if isinstance(value, list):
        return any(_has_privileged_key(item) for item in value)
    return False


def public_response(response, op=None):
    fields = _RESPONSES[op] if op else {k: v for fields in _RESPONSES.values() for k, v in fields.items()}
    return _project(response, {**_COMMON, **fields}) if isinstance(response, dict) else {}


def public_turn(turn):
    if not isinstance(turn, dict) or not isinstance(turn.get("op"), str) or turn["op"] not in _REQUESTS:
        return False
    op = turn["op"]
    schema = {
        **_fields(
            "turn_index timestamp_s elapsed_ms op calls_used image_rel_path interface "
            "tool_surface perception_mode actor_type"
        ),
        "request": _REQUESTS[op],
        "response": {**_COMMON, **_RESPONSES[op]},
    }
    if _project(turn, schema) == turn:
        return True
    # A broker-rejected client schema typo (e.g. misplaced argument key) is not a
    # simulator leak as long as top-level metadata and the full response stay strictly
    # within the public schema and the rejected request carries no privileged keys.
    resp = turn.get("response")
    req = turn.get("request")
    if (
        isinstance(resp, dict)
        and resp.get("status") == "rejected"
        and resp.get("reason") in ("INVALID_SCHEMA", "INVALID_COMMAND")
        and isinstance(req, dict)
        and not _has_privileged_key(req)
    ):
        non_req_schema = {k: v for k, v in schema.items() if k != "request"}
        non_req_turn = {k: v for k, v in turn.items() if k != "request"}
        return _project(non_req_turn, non_req_schema) == non_req_turn
    return False
