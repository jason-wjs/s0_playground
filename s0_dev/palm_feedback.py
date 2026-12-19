"""Development-only view of B2 point measurements, derived after public projection."""

import math


def _xyz(value):
    if not (
        isinstance(value, list)
        and len(value) == 3
        and all(type(x) in (int, float) and math.isfinite(x) for x in value)
    ):
        raise ValueError("Expected three finite coordinates in O")
    return value


def palm_deltas_mm(observation: dict, perception: dict) -> dict[str, list]:
    """Return surface minus grasp pocket, in O, for each point in input order.

    Supply the latest public B2 observation and its robot_perceive response.
    Invalid depth leaves a null entry. There is no estimate of object identity,
    center, contact or motion after exposure.
    """
    if not isinstance(observation, dict) or not isinstance(perception, dict):
        raise ValueError("Expected a B2 observation and perception response")
    oid = observation.get("observation_id")
    if (
        observation.get("obs_audit_mode") != "B2"
        or not isinstance(oid, str)
        or not oid
        or perception.get("observation_id") != oid
        or perception.get("status") != "ok"
    ):
        raise ValueError("Expected a successful measurement from this B2 exposure")
    try:
        palms = {side: _xyz(observation["hands"][side]["palm_pos_O"]) for side in ("left", "right")}
    except (KeyError, TypeError) as exc:
        raise ValueError("Expected two measured grasp pockets") from exc
    points = perception.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= 16:
        raise ValueError("Expected 1 to 16 measured points")
    result = {side: [] for side in palms}
    for point in points:
        if not isinstance(point, dict) or type(point.get("valid")) is not bool:
            raise ValueError("Expected a depth validity flag")
        pos = _xyz(point.get("pos_O")) if point["valid"] else None
        for side, palm in palms.items():
            delta = None if pos is None else [round((x - y) * 1000) for x, y in zip(pos, palm, strict=True)]
            result[side].append(delta)
    return result
