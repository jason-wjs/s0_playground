"""Short-horizon flat-ground odometry for G1+ commands.

An upright reset defines the local origin and heading. Only robot encoders and
pelvis IMU samples enter the estimate. The scratch data is for forward
kinematics only. No live body transforms, contact labels or scene state.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np


def _sole_points(model, foot):
    """Sole contact primitives in the ankle frame, including Full40 spheres."""
    shape = model.geom_type
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    supported = (shape == mj.mjtGeom.mjGEOM_CAPSULE) | (shape == mj.mjtGeom.mjGEOM_SPHERE)
    ids = np.flatnonzero((model.geom_bodyid == foot) & collides & supported)
    if not len(ids):
        raise ValueError("G1+ odometry requires capsule or sphere soles")
    capsules = ids[shape[ids] == mj.mjtGeom.mjGEOM_CAPSULE]
    spheres = ids[shape[ids] == mj.mjtGeom.mjGEOM_SPHERE]
    axis = np.empty((len(capsules), 3))
    for v, quat in zip(axis, model.geom_quat[capsules]):
        mj.mju_rotVecQuat(v, [0., 0., 1.], quat)
    delta = axis * model.geom_size[capsules, 1:2]
    centers = model.geom_pos[capsules]
    points = np.vstack((centers + delta, centers - delta, model.geom_pos[spheres]))
    return points, model.geom_size[np.concatenate((capsules, capsules, spheres)), 0]


class _ImuDrift:
    """Estimate slow gyro drift without treating walking acceleration as tilt.

    The change between two adjacent one-second displacements is acceleration
    integrated against a triangular window. Apply that same window to specific
    force, then subtract the displacement change to isolate gravity. The foot
    baseline gives a heading constraint only in quiet double support.
    """

    def __init__(self):
        self.bias = np.zeros(3)
        self.correction = np.zeros(3)
        self._time = 0.0
        self._acc = np.zeros(3)
        self._moment = np.zeros(3)
        self._angle = np.zeros(3)
        self._position = self._previous = self._tilt = None
        self._correct_tilt = False
        self._joints = []
        self._yaw_rates = []

    def sample(self, attitude, gyro, accel, dt):
        dv = np.empty(3)
        mj.mju_rotVecQuat(dv, accel, attitude)
        dv *= dt
        self._acc += dv
        self._moment += self._time * dv
        self._angle += gyro * dt
        self._time += dt

    def observe(self, position, rotation, feet, gaps, joints):
        if self._position is not None:
            if not self._time:
                return
            self._joints.append(joints.copy())
            if self._time < 1.0 - 1e-8:
                return
        left, right = feet
        heading = np.arctan2(right[0] - left[0], left[1] - right[1])
        if self._position is None:
            self._position, self._heading = position, heading
            return

        delta = position - self._position
        angle = (heading - self._heading + np.pi) % (2 * np.pi) - np.pi
        self._position, self._heading = position, heading
        previous = self._previous
        self._previous = self._moment + delta
        current = self._acc - self._moment - delta
        still = (
            np.linalg.norm(self._angle) < 0.02
            and np.max(np.ptp(self._joints, axis=0)) < 0.015
            and gaps.min(axis=1).max() < 0.003
        )
        self._time = 0.0
        self._joints.clear()
        self._moment.fill(0)
        self._angle.fill(0)
        self._acc.fill(0)
        if previous is None:
            return

        gx, gy, gz = previous + current
        self.correction.fill(0)
        tilt = np.array([gy, -gx, 0.0]) / 9.81
        if abs(gz - 9.81) > 0.055 or np.linalg.norm(tilt) > 0.15:
            self._yaw_rates.clear()
            self._tilt = None
            return
        # Require two consistent estimates before applying any tilt correction.
        if self._tilt is not None and self._tilt @ tilt > 0.0016 ** 2:
            self._correct_tilt = True
        self._tilt = tilt
        up = rotation[2]
        if self._correct_tilt:
            # The window is centered one second in the past. Use damped
            # proportional and integral gains to avoid oscillating at rest.
            error = tilt @ rotation
            self.bias -= 0.07 * error
            self.correction = np.clip(0.38 * error, -0.008, 0.008)
        if still:
            self._yaw_rates = (self._yaw_rates + [angle + self.bias @ up])[-3:]
            if len(self._yaw_rates) == 3 and np.ptp(self._yaw_rates) < 0.00048:
                rate = np.mean(self._yaw_rates)
                if abs(rate) > 0.00055:
                    self.bias += (rate - self.bias @ up) * up
        else:
            self._yaw_rates.clear()
        np.clip(self.bias, -0.005, 0.005, out=self.bias)


class G1Odometry:
    """Estimate a Sparse5 pose from a 500 Hz pelvis IMU and 50 Hz joint samples.

    Assumes continuous ground support on a level floor. Like other leg odometry
    it cannot observe common-mode foot slip. Refresh O at each observation.
    """

    def __init__(self, model, bodies, *, prefix=""):
        self._model = model
        self._fk = mj.MjData(model)
        self._bodies = np.asarray(bodies)
        pelvis, *_, left, right = bodies
        accel = model.sensor(prefix + "imu-pelvis-linear-acceleration").id
        self._imu_offset = model.site_pos[model.sensor_objid[accel]]
        # In RoboSuite the physical pelvis is welded to a raised support.
        # Locate the free joint on the root of *that* tree, not on the mount.
        root = model.body_rootid[pelvis]
        joint = model.body_jntadr[root]
        if joint < 0 or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("G1+ odometry requires a floating base")
        robot = model.body_rootid[model.jnt_bodyid] == root
        hinges = model.jnt_type == mj.mjtJoint.mjJNT_HINGE
        self.encoders = model.jnt_qposadr[robot & hinges]
        self._root = model.jnt_qposadr[joint]
        self._feet = np.array([left, right])
        soles, radii = zip(*(_sole_points(model, foot) for foot in self._feet))
        self._soles = np.stack(soles)
        self._radii = np.stack(radii)
        self.reset()

    def reset(self):
        self._imu = _ImuDrift()
        self.attitude = np.array([1., 0., 0., 0.])
        self.position = np.zeros(3)
        self._last = None

    def angular_velocity(self, gyro):
        """The policy sees a calibrated rate, without the attitude correction."""
        return gyro - self._imu.bias

    def integrate(self, gyro, accel, dt):
        """Use specific force at the interval start and gyro at its end."""
        self._imu.sample(self.attitude, gyro, accel, dt)
        mj.mju_quatIntegrate(self.attitude, self.angular_velocity(gyro) + self._imu.correction, dt)

    def update(self, joints):
        fk = self._fk
        fk.qpos[self._root:self._root + 3] = 0
        fk.qpos[self._root + 3:self._root + 7] = self.attitude
        fk.qpos[self.encoders] = joints
        mj.mj_kinematics(self._model, fk)
        rotations = fk.xmat[self._feet].reshape(2, 3, 3)
        centers = fk.xpos[self._feet, None, :] + self._soles @ rotations.transpose(0, 2, 1)
        heights = centers[:, :, 2] - self._radii
        self.position[2] = -heights.min()
        gap = heights + self.position[2]
        if self._last is not None:
            prev, prev_gap, prev_up = self._last
            # Only points near the ground at BOTH samples constrain displacement.
            # Rotate the previous lower surface point too, accounting for toe roll.
            separation = np.maximum(gap, prev_gap)
            weights = np.exp((separation.min() - separation) / 0.00025)
            roll = (rotations @ prev_up[:, :, None])[:, None, :2, 0]
            delta = centers[:, :, :2] - prev[:, :, :2] - self._radii[:, :, None] * roll
            self.position[:2] -= np.einsum("ij,ijk->k", weights, delta) / weights.sum()
        self._last = centers, gap, rotations[:, 2, :]
        rotation = self.body_rotation(self._bodies[0])
        self._imu.observe(self.position + rotation @ self._imu_offset, rotation,
                          fk.xpos[self._feet], gap, joints)
        return np.column_stack((fk.xpos[self._bodies] + self.position, fk.xquat[self._bodies]))

    def body_rotation(self, body):
        return self._fk.xmat[body].reshape(3, 3)
