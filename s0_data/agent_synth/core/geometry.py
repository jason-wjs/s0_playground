"""Sparse5 frame and quaternion operations (scalar first)."""

import numpy as np


def quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, 1e-12)


def quat_continuity_wxyz(q: np.ndarray) -> np.ndarray:
    """Vectorized temporal sign continuity along axis 0."""
    arr = np.asarray(q, dtype=np.float64).copy()
    if arr.shape[0] <= 1:
        return arr
    dots = np.einsum("...i,...i->...", arr[:-1], arr[1:])
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0), axis=0)
    arr[1:] *= flips[..., None]
    return arr


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    arr = quat_normalize_wxyz(q)
    out = arr.copy()
    out[..., 1:4] = -out[..., 1:4]
    return out


def quat_from_euler_xyz(euler: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    e = np.asarray(euler, dtype=np.float64)
    shape = e.shape[:-1]
    xyzw = Rotation.from_euler("xyz", e.reshape(-1, 3), degrees=False).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, 0:3]], axis=-1)
    return quat_normalize_wxyz(wxyz.reshape(*shape, 4))


def quat_from_yaw(yaw: np.ndarray | float) -> np.ndarray:
    y = np.asarray(yaw, dtype=np.float64)
    half = 0.5 * y
    zeros = np.zeros_like(half)
    return np.stack([np.cos(half), zeros, zeros, np.sin(half)], axis=-1)


def rot_z_2d(yaw: np.ndarray | float, xy: np.ndarray) -> np.ndarray:
    """Rotate 2D or 3D local vector(s) around +Z by yaw."""
    c = np.cos(yaw)
    s = np.sin(yaw)
    x = xy[..., 0]
    y = xy[..., 1]
    rx = c * x - s * y
    ry = s * x + c * y
    if xy.shape[-1] == 2:
        return np.stack([rx, ry], axis=-1)
    return np.stack([rx, ry, np.broadcast_to(xy[..., 2], rx.shape)], axis=-1)


def quat_rotate_vec(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) v by unit quaternion(s) q_wxyz."""
    q = quat_normalize_wxyz(q_wxyz)
    v = np.asarray(v)
    if v.shape[-1] != 3:
        raise ValueError("Expected 3D vectors")
    # t = 2 * cross(q.xyz, v). Fixed XYZ axes avoid two axis permutations
    # and intermediate vector arrays at every wrist and shoulder transform.
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a, b, c = v[..., 0], v[..., 1], v[..., 2]
    tx = 2.0 * (y * c - z * b)
    ty = 2.0 * (z * a - x * c)
    tz = 2.0 * (x * b - y * a)
    return np.stack(
        (a + w * tx + (y * tz - z * ty), b + w * ty + (z * tx - x * tz), c + w * tz + (x * ty - y * tx)),
        axis=-1,
    )


def min_jerk(tau: np.ndarray) -> np.ndarray:
    """C^2 quintic minimum-jerk polynomial s(tau) with zero 1st & 2nd derivatives at 0 and 1."""
    t = np.clip(tau, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
