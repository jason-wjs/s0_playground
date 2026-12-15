"""Mounted hand geometry shared by the DSL and isolated offline solver."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .geometry import quat_mul_wxyz, quat_normalize_wxyz, quat_rotate_vec


@dataclass(frozen=True)
class PalmEnvelope:
    name: str
    palm_offset_m: tuple[float, ...]
    palm_quat_wxyz: tuple[float, ...]
    palm_envelope_half_extents_m: tuple[float, ...]
    mirror_right_y: bool

    def transform(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        offset = np.array(self.palm_offset_m)
        quat = np.array(self.palm_quat_wxyz)
        if side == "right" and self.mirror_right_y:
            offset[1] *= -1
            quat[[1, 3]] *= -1
        return offset, quat_normalize_wxyz(quat)


@cache
def load_palm_envelope(robot: str) -> PalmEnvelope:
    """Read the sole default profile's inline numeric lists and boolean without PyYAML."""
    path = Path(__file__).resolve().parents[3] / "s0_assets" / robot / "hands.yaml"
    names = []
    fields = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].rstrip()
        key, sep, value = line.strip().partition(":")
        if not sep:
            continue
        if len(line) - len(line.lstrip()) == 2 and not value:
            names.append(key)
        elif key.startswith("palm_") or key == "mirror_right_y":
            fields[key] = value.strip()
    if len(names) != 1:
        raise ValueError(f"Expected one default hand in {path}, found {names}")

    def vector(key: str, length: int) -> tuple[float, ...]:
        values = tuple(map(float, ast.literal_eval(fields[key])))
        if len(values) != length or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} in {path}")
        return values

    offset = vector("palm_offset_m", 3)
    quat = vector("palm_quat_wxyz", 4)
    half = vector("palm_envelope_half_extents_m", 3)
    mirror = fields.get("mirror_right_y", "true").lower()
    if min(half) <= 0 or np.linalg.norm(quat) < 1e-12 or mirror not in ("true", "false"):
        raise ValueError(f"Invalid palm envelope in {path}")
    return PalmEnvelope(names[0], offset, quat, half, mirror == "true")


def palm_poses(robot, side, wrist_pos, wrist_quat):
    offset, local_quat = load_palm_envelope(robot).transform(side)
    center = wrist_pos + quat_rotate_vec(wrist_quat, offset)
    rotation = quat_matrices(quat_mul_wxyz(wrist_quat, local_quat))
    return center, rotation


def quat_matrices(quats: np.ndarray) -> np.ndarray:
    """Convert (..., 4) wxyz unit quaternions to (..., 3, 3) rotation matrices."""
    q = quat_normalize_wxyz(quats)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)
    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 = 2.0 * (yz - wx)
    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (xx + yy)
    return np.stack(
        [
            np.stack([m00, m01, m02], axis=-1),
            np.stack([m10, m11, m12], axis=-1),
            np.stack([m20, m21, m22], axis=-1),
        ],
        axis=-2,
    )
