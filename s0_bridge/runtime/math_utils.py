"""NumPy quaternion and SO(3) utilities (wxyz convention, matching PartyMimic)."""

from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-8, norm, 1.0)
    out = q / safe
    # Fallback to identity quaternion if degenerate
    if q.ndim == 1:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) if norm.item() <= 1e-8 else out
    bad = (norm <= 1e-8)[..., 0]
    if np.any(bad):
        out = out.copy()
        out[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return out


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    ).astype(np.float32)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        axis=-1,
    )
    return m.reshape(q.shape[:-1] + (3, 3)).astype(np.float32)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = np.sqrt(np.maximum(1.0 + m00 + m11 + m22, 1e-10)) * 0.5
    qx = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-10)) * 0.5
    qy = np.sqrt(np.maximum(1.0 - m00 + m11 - m22, 1e-10)) * 0.5
    qz = np.sqrt(np.maximum(1.0 - m00 - m11 + m22, 1e-10)) * 0.5
    cands = np.stack(
        (
            np.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), axis=-1),
            np.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), axis=-1),
            np.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), axis=-1),
            np.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), axis=-1),
        ),
        axis=-2,
    )
    idx = np.argmax(np.stack((qw, qx, qy, qz), axis=-1), axis=-1)
    q = np.take_along_axis(cands, idx[..., None, None], axis=-2)[..., 0, :]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-10)
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0)
    return (q * sign).astype(np.float32)


def projected_gravity_b(quat_wxyz: np.ndarray) -> np.ndarray:
    """World gravity unit vector [0, 0, -1] expressed in body frame: R^T @ [0, 0, -1] = -R[2, :]."""
    R = quat_to_mat(quat_wxyz)
    return (-R[..., 2, :]).astype(np.float32)


def tilt_angle_rad(quat_wxyz: np.ndarray) -> float:
    """Angle in radians between body +Z axis and world +Z axis."""
    R = quat_to_mat(quat_wxyz)
    return float(np.arccos(np.clip(float(R[2, 2]), -1.0, 1.0)))


def yaw_mat(R: np.ndarray) -> np.ndarray:
    """Heading (yaw-only) rotation matrix from projected x-axis (matches PartyMimic)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = np.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o = np.zeros_like(c)
    one = np.ones_like(c)
    return np.stack((c, -s, o, s, c, o, o, o, one), axis=-1).reshape(R.shape[:-2] + (3, 3)).astype(np.float32)


def quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = np.abs(np.sum(q0 * q1, axis=-1))
    return (2.0 * np.arccos(np.clip(dot, -1.0, 1.0))).astype(np.float32)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    t = np.asarray(alpha, dtype=np.float32)
    if t.ndim < q0.ndim:
        t = t[..., None]
    w0 = np.where(sin_t < 1e-6, 1.0 - t, np.sin((1.0 - t) * theta) / (sin_t + 1e-12))
    w1 = np.where(sin_t < 1e-6, t, np.sin(t * theta) / (sin_t + 1e-12))
    return quat_normalize(w0 * q0 + w1 * q1)


def axis_angle_to_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float32)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    u = axis / norm
    half = 0.5 * float(angle_rad)
    return np.array([np.cos(half), *(u * np.sin(half))], dtype=np.float32)
