"""G1+ neck kinematics in torso coordinates and a 50 Hz PD setpoint generator."""

import math
from typing import NamedTuple

import numpy as np

PITCH_LIMITS_DEG = (-25.0, 36.0)
YAW_LIMITS_DEG = (-115.0, 115.0)
# Intersect the public limits with the rounded joint stops in train.xml.
_LO = np.maximum(np.radians([-25, -115]), [-0.43633, -2.0071])
_HI = np.minimum(np.radians([36, 115]), [0.62832, 2.0071])
PITCH_ORIGIN = np.array([0.01356, 0.025298, 0.29421])
_YAW = np.array([0.0, -0.0253, 0.08285])
_CAMERA = np.array([0.049922, 0.028719, 0.072513])
_TILT = 2 * math.atan2(0.385101, 0.922875)
# Camera columns in the reference site frame are -Y, +Z, -X.
SITE_FROM_CAMERA = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


def _ry(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class CameraMount(NamedTuple):
    """Fixed optical centre and rotation in the G1+ head link."""

    pos: np.ndarray
    rot: np.ndarray


G1_PLUS_CAMERA = CameraMount(_CAMERA, _ry(_TILT) @ SITE_FROM_CAMERA)


def camera_pose(pitch_rad, yaw_rad, *, mount=G1_PLUS_CAMERA):
    """Return optical center and MuJoCo camera rotation relative to torso_link."""
    pitch = _ry(pitch_rad)
    head = pitch @ _rz(yaw_rad)
    return PITCH_ORIGIN + pitch @ _YAW + head @ mount.pos, head @ mount.rot


def forward_kinematics(pitch_rad, yaw_rad, *, mount=G1_PLUS_CAMERA):
    pos, rot = camera_pose(pitch_rad, yaw_rad, mount=mount)
    return pos, -rot[:, 2]


def _seeds(target, mount):
    # Undo pitch. The y component is invariant, and before yaw the ray is
    # camera + distance * forward. Its squared XZ radius gives a quadratic
    # in distance, including the vertical offset from pitch to yaw.
    x, y, z = target - PITCH_ORIGIN
    y -= _YAW[1]
    center = mount.pos + [0, 0, _YAW[2]]
    forward = -mount.rot[:, 2]
    b = center @ forward
    disc = b * b + x * x + y * y + z * z - center @ center
    root = math.sqrt(max(0, disc))
    for distance in (-b + root, -b - root):
        if distance < 0 and root:
            continue
        u, v, w = center + max(0, distance) * forward
        lateral = math.sqrt(max(0, u * u + v * v - y * y))
        # Both signs matter near and beyond 90 degrees of yaw.
        for a in (lateral, -lateral):
            pitch = math.atan2(w, a) - math.atan2(z, x)
            yaw = math.atan2(y, a) - math.atan2(v, u)
            yield (np.array([pitch, yaw]) + np.pi) % math.tau - np.pi


def _residual(q, target, mount):
    pos, forward = forward_kinematics(*q, mount=mount)
    delta = target - pos
    distance = np.linalg.norm(delta)
    return forward - delta / max(distance, 1e-12)


def look_at(target_O, torso_pos_O=(0, 0, 0), torso_rot_O=None, *, mount=G1_PLUS_CAMERA):
    """Aim at a metric point in O. With identity torso pose, O is torso_link."""
    target = np.asarray(target_O, dtype=float) - torso_pos_O
    if torso_rot_O is not None:
        target = np.asarray(torso_rot_O).T @ target
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Expected a finite 3D target")
    # At astronomical distances the optical center is negligible. Preserve
    # direction without overflowing the quadratic or the residual norm.
    scale = np.max(abs(target))
    if scale > 1e100:
        target = (target / scale) * 1e100
    best = math.inf
    for seed in _seeds(target, mount):
        q = np.clip(seed, _LO, _HI)
        for _ in range(6):
            residual = _residual(q, target, mount)
            error = np.linalg.norm(residual)
            if error < best:
                best, solution = error, q
            if error < 1e-10:
                break
            jac = np.column_stack(
                [(_residual(q + axis, target, mount) - residual) / 1e-6 for axis in np.eye(2) * 1e-6]
            )
            h = jac.T @ jac + 1e-5 * np.eye(2)
            g = jac.T @ residual
            step = np.linalg.solve(h, -g)
            # Refit the free axis when the other hits a stop.
            for i in range(2):
                bound = np.clip(q[i] + step[i], _LO[i], _HI[i]) - q[i]
                if abs(bound - step[i]) > 1e-10:
                    j = 1 - i
                    step[i] = bound
                    step[j] = -(g[j] + h[j, i] * bound) / h[j, j]
                    break
            q = np.clip(q + step, _LO, _HI)
        if best < 1e-10:
            break
    angle = math.degrees(2 * math.asin(min(1.0, best / 2)))
    pitch, yaw = solution
    return {
        "pitch_rad": float(pitch),
        "yaw_rad": float(yaw),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
        "reachable": angle < 0.1,
        "angular_error_deg": angle,
        "clamped": bool(np.any((solution <= _LO) | (solution >= _HI))),
    }


class GazeController:
    """Per-axis slew limits, including braking and reversals between commands."""

    def __init__(self, max_vel_deg_s=120.0, max_acc_deg_s2=400.0):
        self.max_vel = math.radians(max_vel_deg_s)
        self.requested_rate = math.inf
        self.max_acc = math.radians(max_acc_deg_s2)
        self.stop_in_ticks = 0
        self.goal = np.zeros(2)
        self.position = np.zeros(2)
        self.velocity = np.zeros(2)

    def hold(self, angles, *, smooth=False):
        """Hold the observed viewpoint. B2 retains the PD setpoint and braking ramp."""
        self.stop_in_ticks = 0
        self.goal[:] = np.clip(angles, _LO, _HI)
        if not smooth:
            self.position[:] = self.goal
            self.velocity.fill(0)

    def step(self, dt=0.02):
        delta = np.clip(self.goal, _LO, _HI) - self.position
        dv = self.max_acc * dt
        # Sum the discrete braking ramp v, v-dv, ... to stop exactly on goal.
        n = np.maximum(1, np.ceil((np.sqrt(1 + 8 * abs(delta) / (dv * dt)) - 1) / 2))
        speed = abs(delta) / (n * dt) + (n - 1) * dv / 2
        limit = min(self.max_vel, self.requested_rate)
        if self.stop_in_ticks:
            # A view that ends a command has a fixed deadline. Reserve enough
            # deceleration to reach zero setpoint speed on the exposure tick.
            self.stop_in_ticks -= 1
            limit = min(limit, self.stop_in_ticks * dv)
        desired = np.sign(delta) * np.minimum(limit, speed)
        self.velocity += np.clip(desired - self.velocity, -dv, dv)
        self.position = np.clip(self.position + self.velocity * dt, _LO, _HI)
        return self.position
