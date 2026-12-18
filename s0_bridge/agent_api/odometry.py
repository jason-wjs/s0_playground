"""Short-horizon flat-ground odometry for G1+ commands.

An upright reset defines the local origin and heading. Only robot encoders and
pelvis-frame angular rates enter the estimate. The scratch data is for forward
kinematics only. No live body transforms, contact labels or scene state.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np


def _sole_points(model, foot):
    """Endpoints of each sole capsule axis in the ankle frame."""
    ids = np.flatnonzero(
        (model.geom_bodyid == foot) & (model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
    )
    if not len(ids):
        raise ValueError("G1+ odometry requires capsule soles")
    axis = np.empty((len(ids), 3))
    for v, quat in zip(axis, model.geom_quat[ids]):
        mj.mju_rotVecQuat(v, [0., 0., 1.], quat)
    delta = axis * model.geom_size[ids, 1:2]
    centers = model.geom_pos[ids]
    return np.vstack((centers + delta, centers - delta)), np.tile(model.geom_size[ids, 0], 2)


class G1Odometry:
    """Estimate a Sparse5 pose from high-rate gyro and 50 Hz joint samples.

    Assumes continuous ground support on a level floor. Like other leg odometry
    it cannot observe common-mode foot slip. Refresh O at each observation.
    """

    def __init__(self, model, bodies):
        self._model = model
        self._fk = mj.MjData(model)
        self._bodies = np.asarray(bodies)
        pelvis, *_, left, right = bodies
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
        self.attitude = np.array([1., 0., 0., 0.])
        self.position = np.zeros(3)
        self._last = None

    def integrate(self, gyro, dt):
        """Pelvis IMU angular velocity in rad/s over one sample interval."""
        mj.mju_quatIntegrate(self.attitude, gyro, dt)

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
        return np.column_stack((fk.xpos[self._bodies] + self.position, fk.xquat[self._bodies]))

    def body_rotation(self, body):
        return self._fk.xmat[body].reshape(3, 3)
