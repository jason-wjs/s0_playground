"""Batched equivalent of s0_assets.hands.audit_hand_envelope_clearance for roto.

Only the offline solver imports this module. Replay on the 29-DoF training
MJCF, since roto has its own collision meshes and may have extra neck joints.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .palm import load_palm_envelope, palm_poses


def _box_gap(c1, r1, h1, c2, r2, h2):
    """15-axis OBB SAT, with each rotation's local axes stored in its columns."""
    a, b = r1.transpose(0, 2, 1), r2.transpose(0, 2, 1)
    cross = np.cross(a[:, :, None], b[:, None, :]).reshape(-1, 9, 3)
    norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    axes = np.concatenate((a, b, cross / np.maximum(norm, 1e-9)), axis=1)
    distance = np.abs(np.einsum("tij,tj->ti", axes, c2 - c1))
    gap = distance - (np.abs(axes @ r1) @ h1 + np.abs(axes @ r2) @ h2)
    gap[:, 6:][norm[..., 0] <= 1e-9] = -np.inf
    return gap.max(axis=1)


def _point_gap(point, half):
    q = np.abs(point) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def _segment_gap(a, b, half):
    """Match the reference slab intersection, nine interior samples and 36 exterior iterations."""
    delta = b - a
    parallel = np.abs(delta) < 1e-15
    denom = np.where(parallel, 1.0, delta)
    t1, t2 = (-half - a) / denom, (half - a) / denom
    enter = np.maximum(0.0, np.where(parallel, -np.inf, np.minimum(t1, t2)).max(axis=1))
    leave = np.minimum(1.0, np.where(parallel, np.inf, np.maximum(t1, t2)).min(axis=1))
    inside = (enter <= leave) & ~np.any(parallel & (np.abs(a) > half), axis=1)
    degenerate = np.sum(delta * delta, axis=1) < 1e-18
    result = _point_gap(a, half)
    hits = inside & ~degenerate
    if hits.any():
        u = np.linspace(enter[hits], leave[hits], 9)
        result[hits] = _point_gap(a[hits] + u[..., None] * delta[hits], half).min(axis=0)
    outside = ~inside & ~degenerate
    if outside.any():
        start, step = a[outside], delta[outside]
        lo, hi = np.zeros(len(start)), np.ones(len(start))
        phi = 0.5 * (5.0**0.5 - 1.0)
        for _ in range(36):
            c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
            left = _point_gap(start + c[:, None] * step, half) < _point_gap(start + d[:, None] * step, half)
            lo, hi = np.where(left, lo, c), np.where(left, d, hi)
        result[outside] = np.minimum(result[outside], _point_gap(b[outside], half))
        for u in (hi - phi * (hi - lo), lo + phi * (hi - lo)):
            result[outside] = np.minimum(result[outside], _point_gap(start + u[:, None] * step, half))
    return result


def _body_geoms(model):
    excluded = ("shoulder", "elbow", "wrist", "hand", "arm", "floor", "ground")
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        name = model.body(model.geom_bodyid[g]).name.lower()
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and not any(tok in name for tok in excluded):
            yield g


def _geom_gap(model, g, center, rotation, half, pos, mat, bound):
    kind = model.geom_type[g]
    size = model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return _box_gap(center, rotation, half, pos, mat, size)
    if kind == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] >= 0:
        mesh = model.geom_dataid[g]
        first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        if count:
            verts = model.mesh_vert[first : first + count]
            low, high = verts.min(axis=0), verts.max(axis=0)
            pos = pos + mat @ (0.5 * (low + high))
            return _box_gap(center, rotation, half, pos, mat, 0.5 * (high - low))

    def local(point):
        return np.einsum("tji,tj->ti", rotation, point - center)

    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        axis = mat[:, :, 2] * size[1]
        return _segment_gap(local(pos - axis), local(pos + axis), half) - size[0]
    radius = size[0] if kind == mujoco.mjtGeom.mjGEOM_SPHERE else bound
    return _point_gap(local(pos), half) - radius


def palm_clearance_m(model, profile, qpos):
    """Per-frame unrounded minimum over both hands and all eligible body geoms."""
    data = mujoco.MjData(model)
    wrists = [model.body(name).id for name in profile.wrist_bodies]
    geoms = list(_body_geoms(model))
    wrist_pos = np.empty((len(qpos), 2, 3))
    wrist_quat = np.empty((len(qpos), 2, 4))
    geom_pos = np.empty((len(qpos), len(geoms), 3))
    geom_mat = np.empty((len(qpos), len(geoms), 3, 3))
    for t, frame in enumerate(qpos):
        data.qpos[:] = frame
        mujoco.mj_forward(model, data)
        wrist_pos[t], wrist_quat[t] = data.xpos[wrists], data.xquat[wrists]
        geom_pos[t] = data.geom_xpos[geoms]
        geom_mat[t] = data.geom_xmat[geoms].reshape(-1, 3, 3)

    half = np.array(load_palm_envelope(profile.name).palm_envelope_half_extents_m)
    palms = [
        palm_poses(profile.name, side, wrist_pos[:, i], wrist_quat[:, i]) for i, side in enumerate(("left", "right"))
    ]
    inter = _box_gap(*palms[0], half, *palms[1], half)
    body = np.full(len(qpos), np.inf)
    for i, g in enumerate(geoms):
        bound = model.geom_rbound[g]
        if bound <= 0:
            bound = np.linalg.norm(model.geom_size[g])
        for center, rotation in palms:
            broad = np.linalg.norm(center - geom_pos[:, i], axis=1) - (np.linalg.norm(half) + bound)
            keep = broad < body
            if keep.any():
                gap = _geom_gap(
                    model, g, center[keep], rotation[keep], half, geom_pos[keep, i], geom_mat[keep, i], bound
                )
                body[keep] = np.minimum(body[keep], gap)
    return np.minimum(inter, body)
