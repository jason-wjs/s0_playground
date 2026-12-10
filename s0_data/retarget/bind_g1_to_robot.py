"""Bind a target robot's 426 canonical SOMA slots onto Unitree G1 rigid body frames.

Maps each target robot's 426 SOMA slots (``retarget_slots.npz`` + ``soma_targets.npz`` +
``third_party/roto/tests/data/soma_rig.npz``) onto ``unitree_g1``'s rigid bodies at G1's bind
T-pose:
1. Computes a smooth per-``part_id`` regularized affine 3D initial estimate on G1 in bind pose.
2. Projects each initial estimate onto the exact nearest point of an eligible outward-facing
   G1 visual-mesh triangle belonging to the G1 bodies of that ``part_id`` (derived from G1's
   ``retarget_slots.npz`` body-to-part mapping), and takes the carrier ``g1_body_name`` from
   that triangle.
3. Expresses each projected surface point and target bind-pose outward normal in the carrier G1
   body frame, verifies ``< 0.5 mm`` mesh distance and ``min_normal_cos == 1.0``, and writes
   ``g1_targets.npz`` (including ``binding_sha256``, ``target_slot_ids``, ``target_part_ids``)
   atomically via NFS-safe unique temp files.

Run inside ``third_party/roto``'s Python environment, e.g.::

    uv --directory third_party/roto run python \\
        ../../s0_data/retarget/bind_g1_to_robot.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np
import roto

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOMA_RIG = REPO_ROOT / "third_party" / "roto" / "tests" / "data" / "soma_rig.npz"
DEFAULT_TARGETS: dict[str, tuple[str, Path]] = {
    "agibot_a3": (
        "a3_ultra_t3d0",
        REPO_ROOT / "s0_assets" / "agibot_a3" / "roto" / "g1_targets.npz",
    ),
    "unitree_h2": (
        str(REPO_ROOT / "s0_assets" / "unitree_h2" / "roto"),
        REPO_ROOT / "s0_assets" / "unitree_h2" / "roto" / "g1_targets.npz",
    ),
    "unitree_g1": (
        "unitree_g1",
        REPO_ROOT / "s0_assets" / "unitree_g1" / "roto" / "g1_targets.npz",
    ),
}

MAX_MESH_DIST_TOL_MM = 0.5

_BINDING_HASH_KEYS: tuple[str, ...] = (
    "slot_ids",
    "part_ids",
    "target_slot_ids",
    "target_part_ids",
    "g1_body_names",
    "g1_local_pos",
    "g1_local_normals",
    "scale",
    "g1_foot_bodies",
    "g1_toe_local_pos",
    "g1_heel_local_pos",
)


def compute_binding_sha256(fields: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical binding payload arrays."""
    h = hashlib.sha256()
    for key in _BINDING_HASH_KEYS:
        if key not in fields:
            raise KeyError(f"Missing required binding key for sha256: {key!r}")
        arr = np.asarray(fields[key])
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\0")
        if arr.dtype.kind in ("U", "S", "O"):
            joined = "\0".join(str(x) for x in arr.reshape(-1).tolist())
            h.update(b"str\0")
            h.update(joined.encode("utf-8"))
        else:
            canon = np.ascontiguousarray(arr, dtype=np.float64 if arr.dtype.kind == "f" else np.int64)
            h.update(str(canon.dtype).encode("utf-8"))
            h.update(b"\0")
            h.update(canon.tobytes())
        h.update(b"\n")
    return h.hexdigest()


def _canonical_soma_points(rig: dict[str, np.ndarray], soma_fields: dict[str, np.ndarray]) -> np.ndarray:
    """(K, 3) canonical SOMA template slot positions rotated into the retarget frame (x fwd, y left, z up)."""
    faces = rig["faces"]
    verts = np.asarray(rig["template_vertices"], dtype=np.float64)
    slot_faces = np.asarray(soma_fields["slot_face_ids"], dtype=np.int64)
    bary = np.asarray(soma_fields["slot_bary"], dtype=np.float64)
    rot = np.asarray(soma_fields["soma_to_retarget"], dtype=np.float64)
    pts_soma = np.einsum("kcx,kc->kx", verts[faces[slot_faces]], bary)
    return pts_soma @ rot.T


def extract_visual_mesh_triangles_by_body(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extract world-space visual mesh triangles per weld-root body at the pose in ``data``.

    Returns ``{body_name: (tris (F,3,3), unit_normals (F,3), centroids (F,3), radii (F,))}``.
    Matches ``third_party/roto/tools/bind_robot.py`` visual geom selection (non-colliding mesh geoms
    not on worldbody and off group 3).
    """
    raw_tris: dict[str, list[np.ndarray]] = {}
    raw_nrms: dict[str, list[np.ndarray]] = {}

    for g, v_local in roto.kin.visual_meshes(model):
        if int(model.geom_bodyid[g]) == 0 or int(model.geom_group[g]) == 3:
            continue
        mid = int(model.geom_dataid[g])
        f_local = model.mesh_face[model.mesh_faceadr[mid] : model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
        if len(f_local) == 0:
            continue
        rg = data.geom_xmat[g].reshape(3, 3)
        pg = data.geom_xpos[g]
        v_world = np.asarray(v_local, dtype=np.float64) @ rg.T + pg
        tri = v_world[f_local]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(fn, axis=1)
        valid = area2 > 1e-14
        if not np.any(valid):
            continue
        tri = tri[valid]
        fn = fn[valid] / area2[valid, None]
        weld_bid = int(model.body_weldid[model.geom_bodyid[g]])
        bname = model.body(weld_bid).name
        raw_tris.setdefault(bname, []).append(tri)
        raw_nrms.setdefault(bname, []).append(fn)

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for bname, t_list in raw_tris.items():
        tris = np.concatenate(t_list, axis=0)
        nrms = np.concatenate(raw_nrms[bname], axis=0)
        cen = tris.mean(axis=1)
        rad = np.linalg.norm(tris - cen[:, None, :], axis=-1).max(axis=1)
        out[bname] = (tris, nrms, cen, rad)
    return out


def _closest_points_on_triangles(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact closest point on each triangle in ``tris`` (N, 3, 3) to point ``p`` (3,) (Ericson §5.1.5)."""
    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    ab = b - a
    ac = c - a
    ap = p[None, :] - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Face interior region (default)
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-30, denom, 1.0)
    v_face = vb / safe_denom
    w_face = vc / safe_denom
    out = a + v_face[:, None] * ab + w_face[:, None] * ac

    # Edge BC region
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = num + (d5[m_bc] - d6[m_bc])
        w = np.where(den > 1e-30, num / np.where(den > 1e-30, den, 1.0), 0.0)
        out[m_bc] = b[m_bc] + w[:, None] * (c[m_bc] - b[m_bc])

    # Edge AC region
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        den = d2[m_ac] - d6[m_ac]
        w = np.where(den > 1e-30, d2[m_ac] / np.where(den > 1e-30, den, 1.0), 0.0)
        out[m_ac] = a[m_ac] + w[:, None] * ac[m_ac]

    # Edge AB region
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        den = d1[m_ab] - d3[m_ab]
        v = np.where(den > 1e-30, d1[m_ab] / np.where(den > 1e-30, den, 1.0), 0.0)
        out[m_ab] = a[m_ab] + v[:, None] * ab[m_ab]

    # Vertex C region
    m_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        out[m_c] = c[m_c]

    # Vertex B region
    m_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        out[m_b] = b[m_b]

    # Vertex A region
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        out[m_a] = a[m_a]

    return out


def closest_point_on_triangle_set(
    point: np.ndarray,
    tris: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
    *,
    seed_k: int = 64,
) -> tuple[np.ndarray, float, int]:
    """Provably exact nearest point on ``tris`` (F, 3, 3) to ``point`` (3,).

    Uses triangle-inequality lower bound ``||p - c|| - r <= dist(p, tri)`` to prune triangles
    without approximation. Returns ``(closest_point, distance, tri_index)``.
    """
    n_tris = len(tris)
    if n_tris == 0:
        raise ValueError("Cannot project onto an empty triangle set")

    d_cen = np.linalg.norm(centroids - point[None, :], axis=-1)
    lower = np.maximum(0.0, d_cen - radii)

    k = min(seed_k, n_tris)
    if k < n_tris:
        seed_idx = np.argpartition(lower, k - 1)[:k]
    else:
        seed_idx = np.arange(n_tris, dtype=np.int64)

    seed_cp = _closest_points_on_triangles(point, tris[seed_idx])
    seed_d2 = np.sum((seed_cp - point[None, :]) ** 2, axis=-1)
    best_local = int(np.argmin(seed_d2))
    best_dist = float(np.sqrt(seed_d2[best_local]))
    best_cp = seed_cp[best_local]
    best_idx = int(seed_idx[best_local])

    if k == n_tris:
        return best_cp, best_dist, best_idx

    # Evaluate every triangle whose bounding-sphere lower bound can beat or tie best_dist.
    cand_mask = lower <= best_dist + 1e-12
    cand_mask[seed_idx] = False
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) > 0:
        cand_cp = _closest_points_on_triangles(point, tris[cand_idx])
        cand_d2 = np.sum((cand_cp - point[None, :]) ** 2, axis=-1)
        c_local = int(np.argmin(cand_d2))
        c_dist = float(np.sqrt(cand_d2[c_local]))
        if c_dist < best_dist:
            best_dist = c_dist
            best_cp = cand_cp[c_local]
            best_idx = int(cand_idx[c_local])

    return best_cp, best_dist, best_idx


def _foot_toe_heel_local(model: mujoco.MjModel, foot_body_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, 3) local toe (front-sole) and heel (rear-sole) points in each G1 foot body frame."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    meshes = roto.kin.visual_meshes(model)
    toes: list[np.ndarray] = []
    heels: list[np.ndarray] = []
    for fname in foot_body_names:
        bid = model.body(str(fname)).id
        rb = data.xmat[bid].reshape(3, 3)
        pb = data.xpos[bid]
        body_pts: list[np.ndarray] = []
        for g, v in meshes:
            if model.geom_bodyid[g] == bid:
                rg = data.geom_xmat[g].reshape(3, 3)
                pg = data.geom_xpos[g]
                pw = v @ rg.T + pg
                body_pts.append((pw - pb) @ rb)
        if not body_pts:
            toes.append(np.array([0.14, 0.0, -0.035], dtype=np.float64))
            heels.append(np.array([-0.06, 0.0, -0.035], dtype=np.float64))
            continue
        pts = np.concatenate(body_pts, axis=0)
        z_min = float(pts[:, 2].min())
        toes.append(np.array([float(pts[:, 0].max()), 0.0, z_min], dtype=np.float64))
        heels.append(np.array([float(pts[:, 0].min()), 0.0, z_min], dtype=np.float64))
    return np.stack(toes, axis=0), np.stack(heels, axis=0)


def _make_ray_occluder(occ_tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 26 exterior directions and occluder triangle arrays for fast visibility tests."""
    dirs = np.array(
        [
            (dx, dy, dz)
            for dx in (-1.0, 0.0, 1.0)
            for dy in (-1.0, 0.0, 1.0)
            for dz in (-1.0, 0.0, 1.0)
            if (dx, dy, dz) != (0.0, 0.0, 0.0)
        ],
        dtype=np.float64,
    )
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    v0 = occ_tris[:, 0]
    e1 = occ_tris[:, 1] - v0
    e2 = occ_tris[:, 2] - v0
    occ_cen = occ_tris.mean(axis=1)
    occ_rad = np.sqrt(np.max(np.sum((occ_tris - occ_cen[:, None, :]) ** 2, axis=-1), axis=1) + 1e-10)
    return dirs, v0, e1, e2, occ_cen, occ_rad


def _is_point_exterior(
    point: np.ndarray,
    normal: np.ndarray,
    occluder: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    eps: float = 1e-4,
) -> bool:
    """Return True if ``point + eps * normal`` sees infinity along at least one of 26 directions."""
    dirs, v0, e1, e2, occ_cen, occ_rad = occluder
    if len(v0) == 0:
        return True
    o = point + eps * normal
    order = np.argsort(-(dirs @ normal))
    rel = occ_cen - o
    rel_len2 = np.sum(rel * rel, axis=-1)
    occ_rad2 = occ_rad * occ_rad
    for d_idx in order:
        d = dirs[d_idx]
        proj = rel @ d
        perp2 = rel_len2 - proj * proj
        hit_cand = (proj > -occ_rad) & (perp2 <= occ_rad2)
        if not np.any(hit_cand):
            return True
        idx = np.flatnonzero(hit_cand)
        e1_s = e1[idx]
        e2_s = e2[idx]
        h = np.cross(d[None, :], e2_s)
        a = np.einsum("ij,ij->i", e1_s, h)
        valid = np.abs(a) > 1e-12
        if not np.any(valid):
            return True
        idx = idx[valid]
        a = a[valid]
        h = h[valid]
        e1_s = e1_s[valid]
        e2_s = e2_s[valid]
        f = 1.0 / a
        s = o[None, :] - v0[idx]
        u = f * np.einsum("ij,ij->i", s, h)
        m = (u >= -1e-7) & (u <= 1.0 + 1e-7)
        if not np.any(m):
            return True
        q = np.cross(s[m], e1_s[m])
        v = f[m] * (q @ d)
        m2 = (v >= -1e-7) & (u[m] + v <= 1.0 + 1e-7)
        if not np.any(m2):
            return True
        t = f[m][m2] * np.einsum("ij,ij->i", e2_s[m][m2], q[m2])
        if not np.any(t > eps * 0.5):
            return True
    return False


def _closest_exterior_point_on_triangles(
    point: np.ndarray,
    tris: np.ndarray,
    nrms: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    occluder: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    max_checks: int = 256,
) -> tuple[np.ndarray, float, int] | None:
    """Find the nearest exterior visual-mesh point in ``tris`` to ``point``."""
    if len(tris) == 0:
        return None
    lower = np.linalg.norm(centers - point[None, :], axis=-1) - radii
    k = min(len(tris), max_checks)
    cand_idx = np.argpartition(lower, k - 1)[:k]
    cps = _closest_points_on_triangles(point, tris[cand_idx])
    dists = np.linalg.norm(cps - point[None, :], axis=-1)
    order = np.argsort(dists)
    for ord_i in order:
        tri_i = int(cand_idx[ord_i])
        cp = cps[ord_i]
        if _is_point_exterior(cp, nrms[tri_i], occluder):
            return cp, float(dists[ord_i]), tri_i
    return None


def _atomic_savez(out_path: Path, **arrays: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.stem}.", suffix=".tmp.npz")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_g1_binding(
    target_robot: str | Path,
    *,
    g1_robot: str | Path = "unitree_g1",
    soma_rig_path: Path = DEFAULT_SOMA_RIG,
    ridge_lambda: float = 1e-4,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute G1 -> target robot 426-slot exterior visual-mesh binding arrays and verification metrics."""
    g1 = roto.load_robot(g1_robot)
    tgt = roto.load_robot(target_robot)

    g1_pids = np.asarray(g1.slots["part_ids"], dtype=np.int32)
    tgt_pids = np.asarray(tgt.slots["part_ids"], dtype=np.int32)
    tgt_slot_ids = np.asarray(tgt.slots["slot_ids"], dtype=np.int32)
    g1_part_set = set(np.unique(g1_pids).tolist())
    tgt_part_set = set(np.unique(tgt_pids).tolist())
    if g1_part_set != tgt_part_set:
        raise ValueError(
            f"part_id mismatch between unitree_g1 ({sorted(g1_part_set)}) and target ({sorted(tgt_part_set)})"
        )

    is_identity = (
        Path(tgt.model_path).resolve() == Path(g1.model_path).resolve()
        and Path(tgt.asset_dir).resolve() == Path(g1.asset_dir).resolve()
    )

    g1_bind_world_pos = np.asarray(g1.slots["bind_world_pos"], dtype=np.float64)
    g1_slot_bodies = np.asarray(g1.slots["body_names"]).astype(str)
    tgt_bind_world_pos = np.asarray(tgt.slots["bind_world_pos"], dtype=np.float64)
    tgt_bind_world_normals = np.asarray(tgt.slots["bind_world_normals"], dtype=np.float64)
    tgt_bind_world_normals = tgt_bind_world_normals / np.linalg.norm(
        tgt_bind_world_normals, axis=-1, keepdims=True
    )

    # Evaluate G1 rigid body poses and extract G1 visual mesh triangles at G1's bind pose
    g1_model = roto.kin.load_model(g1.model_path)
    g1_data = mujoco.MjData(g1_model)
    roto.kin.forward(g1_model, g1_data, g1.bind_qpos)
    tris_by_body = extract_visual_mesh_triangles_by_body(g1_model, g1_data)

    n_slots = len(tgt_pids)
    if is_identity:
        # Identity G1 -> G1 binding: use G1's exact built-in retarget_slots.npz directly.
        g1_body_names = g1_slot_bodies.copy()
        g1_local_pos = np.asarray(g1.slots["local_pos"], dtype=np.float64).copy()
        raw_local_normals = np.asarray(g1.slots["local_normals"], dtype=np.float64)
        g1_local_normals = raw_local_normals / np.linalg.norm(raw_local_normals, axis=-1, keepdims=True)
        mapped_g1_world_pos = g1_bind_world_pos.copy()
        affine_proj_shift_mm = np.zeros(n_slots, dtype=np.float64)
    else:
        if not soma_rig_path.is_file():
            raise FileNotFoundError(f"SOMA rig not found: {soma_rig_path}")

        with np.load(soma_rig_path) as z:
            rig = {k: z[k] for k in z.files}

        p_soma_g1 = _canonical_soma_points(rig, g1.soma)
        p_soma_tgt = _canonical_soma_points(rig, tgt.soma)

        all_g1_tris = np.concatenate([v[0] for v in tris_by_body.values()], axis=0)
        occluder = _make_ray_occluder(all_g1_tris)

        mapped_g1_world_pos = np.empty((n_slots, 3), dtype=np.float64)
        mapped_g1_bodies = np.empty(n_slots, dtype=object)
        affine_proj_shift_mm = np.empty(n_slots, dtype=np.float64)

        reg = float(ridge_lambda) * np.eye(3, dtype=np.float64)
        for pid in sorted(tgt_part_set):
            mg = g1_pids == pid
            mt = tgt_pids == pid
            tgt_indices = np.flatnonzero(mt)

            xg = p_soma_g1[mg]
            yg = g1_bind_world_pos[mg]
            xt = p_soma_tgt[mt]
            part_bodies = sorted(set(g1_slot_bodies[mg].tolist()))

            # Step 1: Smooth per-part regularized affine map -> initial 3D estimate on G1 bind pose
            mx = xg.mean(axis=0)
            my = yg.mean(axis=0)
            xc = xg - mx
            yc = yg - my
            affine = np.linalg.solve(xc.T @ xc + reg, xc.T @ yc)
            init_est = (xt - mx) @ affine + my

            # Step 2: Gather eligible G1 visual-mesh triangles belonging to G1 bodies of this part_id
            p_tris_list: list[np.ndarray] = []
            p_nrms_list: list[np.ndarray] = []
            p_cen_list: list[np.ndarray] = []
            p_rad_list: list[np.ndarray] = []
            p_body_list: list[np.ndarray] = []
            for bname in part_bodies:
                if bname not in tris_by_body:
                    continue
                b_tris, b_nrms, b_cen, b_rad = tris_by_body[bname]
                p_tris_list.append(b_tris)
                p_nrms_list.append(b_nrms)
                p_cen_list.append(b_cen)
                p_rad_list.append(b_rad)
                p_body_list.append(np.full(len(b_tris), bname, dtype=object))

            if not p_tris_list:
                raise RuntimeError(f"No visual mesh triangles found on G1 bodies {part_bodies} for part_id={pid}")

            part_tris = np.concatenate(p_tris_list, axis=0)
            part_nrms = np.concatenate(p_nrms_list, axis=0)
            part_cen = np.concatenate(p_cen_list, axis=0)
            part_rad = np.concatenate(p_rad_list, axis=0)
            part_tri_bodies = np.concatenate(p_body_list, axis=0)

            # Project each slot onto the nearest exterior, outward-facing visual-mesh triangle of this part_id
            for local_i, slot_k in enumerate(tgt_indices):
                p_est = init_est[local_i]
                n_tgt = tgt_bind_world_normals[slot_k]
                outward = (part_nrms @ n_tgt) > 0.0
                res = None
                if np.any(outward):
                    out_idx = np.flatnonzero(outward)
                    found = _closest_exterior_point_on_triangles(
                        p_est,
                        part_tris[out_idx],
                        part_nrms[out_idx],
                        part_cen[out_idx],
                        part_rad[out_idx],
                        occluder,
                    )
                    if found is not None:
                        cp, dist_m, sub_i = found
                        res = (cp, dist_m, int(out_idx[sub_i]))
                if res is None:
                    res = _closest_exterior_point_on_triangles(
                        p_est, part_tris, part_nrms, part_cen, part_rad, occluder
                    )
                if res is None:
                    cp, dist_m, win_tri_idx = closest_point_on_triangle_set(
                        p_est, part_tris, part_cen, part_rad
                    )
                else:
                    cp, dist_m, win_tri_idx = res
                mapped_g1_world_pos[slot_k] = cp
                mapped_g1_bodies[slot_k] = str(part_tri_bodies[win_tri_idx])
                affine_proj_shift_mm[slot_k] = dist_m * 1000.0

        g1_body_names = mapped_g1_bodies.astype(str)

        g1_local_pos = np.empty((n_slots, 3), dtype=np.float64)
        g1_local_normals = np.empty((n_slots, 3), dtype=np.float64)
        for k in range(n_slots):
            bid = g1_model.body(str(g1_body_names[k])).id
            p_body = g1_data.xpos[bid]
            r_body = g1_data.xmat[bid].reshape(3, 3)
            g1_local_pos[k] = r_body.T @ (mapped_g1_world_pos[k] - p_body)
            n_loc = r_body.T @ tgt_bind_world_normals[k]
            g1_local_normals[k] = n_loc / np.linalg.norm(n_loc)

    g1_height = float(g1.soma["robot_height"])
    tgt_height = float(tgt.soma["robot_height"])
    scale = 1.0 if is_identity else (tgt_height / g1_height)
    g1_foot_bodies = np.asarray(g1.slots["foot_body_names"]).astype(str)
    g1_bind_floor_z = float(mapped_g1_world_pos[:, 2].min())
    tgt_bind_floor_z = float(tgt_bind_world_pos[:, 2].min())
    g1_toe_local_pos, g1_heel_local_pos = _foot_toe_heel_local(g1_model, g1_foot_bodies)

    # Self-checks at G1 bind pose
    recon_pos = np.empty_like(mapped_g1_world_pos)
    recon_nrm = np.empty_like(tgt_bind_world_normals)
    mesh_dist_mm = np.empty(n_slots, dtype=np.float64)
    for k in range(n_slots):
        bname = str(g1_body_names[k])
        bid = g1_model.body(bname).id
        p_body = g1_data.xpos[bid]
        r_body = g1_data.xmat[bid].reshape(3, 3)
        recon_pos[k] = p_body + r_body @ g1_local_pos[k]
        recon_nrm[k] = r_body @ g1_local_normals[k]
        b_tris, _, b_cen, b_rad = tris_by_body[bname]
        _, d_m, _ = closest_point_on_triangle_set(recon_pos[k], b_tris, b_cen, b_rad)
        mesh_dist_mm[k] = d_m * 1000.0

    fk_roundtrip_mm = float(np.linalg.norm(recon_pos - mapped_g1_world_pos, axis=-1).max() * 1000.0)
    max_mesh_dist_mm = float(mesh_dist_mm.max())
    cos_sim = np.sum(recon_nrm * tgt_bind_world_normals, axis=-1)
    min_normal_cos = float(cos_sim.min())
    if fk_roundtrip_mm > 1e-6:
        raise RuntimeError(f"G1 bind-pose FK round-trip failed: {fk_roundtrip_mm:.6f} mm")
    if max_mesh_dist_mm >= MAX_MESH_DIST_TOL_MM:
        raise RuntimeError(
            f"G1 visual-mesh surface projection check failed: max_mesh_dist_mm={max_mesh_dist_mm:.6f} mm "
            f">= {MAX_MESH_DIST_TOL_MM} mm"
        )
    if min_normal_cos < 1.0 - 1e-10:
        raise RuntimeError(f"Normal transport cosine similarity failed: min={min_normal_cos:.12f}")

    # Floor-aligned scaled comparison against target bind_world_pos
    g1_scaled = (recon_pos - np.array([0.0, 0.0, g1_bind_floor_z])) * scale
    tgt_aligned = tgt_bind_world_pos - np.array([0.0, 0.0, tgt_bind_floor_z])
    slot_err_mm = np.linalg.norm(g1_scaled - tgt_aligned, axis=-1) * 1000.0
    med_err_mm = float(np.median(slot_err_mm))
    max_err_mm = float(slot_err_mm.max())

    if not (np.isfinite(g1_local_pos).all() and np.isfinite(g1_local_normals).all()):
        raise RuntimeError("Non-finite values in G1 binding arrays")
    if med_err_mm > 100.0 or max_err_mm > 250.0:
        raise RuntimeError(
            f"Unexpectedly large bind-pose discrepancy: median={med_err_mm:.1f} mm, max={max_err_mm:.1f} mm"
        )

    fields: dict[str, np.ndarray] = {
        "slot_ids": tgt_slot_ids,
        "part_ids": tgt_pids,
        "target_slot_ids": tgt_slot_ids.copy(),
        "target_part_ids": tgt_pids.copy(),
        "part_names": np.asarray(tgt.slots["part_names"]).astype(str),
        "g1_body_names": g1_body_names,
        "g1_local_pos": g1_local_pos,
        "g1_local_normals": g1_local_normals,
        "g1_bind_world_pos": mapped_g1_world_pos,
        "scale": np.float64(scale),
        "g1_robot_height": np.float64(g1_height),
        "tgt_robot_height": np.float64(tgt_height),
        "g1_foot_bodies": g1_foot_bodies,
        "g1_bind_floor_z": np.float64(g1_bind_floor_z),
        "tgt_bind_floor_z": np.float64(tgt_bind_floor_z),
        "g1_toe_local_pos": g1_toe_local_pos,
        "g1_heel_local_pos": g1_heel_local_pos,
        "ridge_lambda": np.float64(ridge_lambda),
    }
    fields["binding_sha256"] = np.asarray(compute_binding_sha256(fields))

    stats = {
        "scale": scale,
        "median_bind_err_mm": med_err_mm,
        "max_bind_err_mm": max_err_mm,
        "max_mesh_dist_mm": max_mesh_dist_mm,
        "median_affine_proj_mm": float(np.median(affine_proj_shift_mm)),
        "max_affine_proj_mm": float(affine_proj_shift_mm.max()),
        "min_normal_cos": min_normal_cos,
        "fk_roundtrip_mm": fk_roundtrip_mm,
        "n_slots": float(n_slots),
        "n_foot_slots": float(np.isin(g1_body_names, g1_foot_bodies).sum()),
    }
    return fields, stats


def bind_and_save(
    target_robot: str | Path,
    out_path: Path,
    *,
    g1_robot: str | Path = "unitree_g1",
    soma_rig_path: Path = DEFAULT_SOMA_RIG,
    ridge_lambda: float = 1e-4,
) -> dict[str, float]:
    """Build and atomically save ``g1_targets.npz`` for ``target_robot``."""
    fields, stats = build_g1_binding(
        target_robot,
        g1_robot=g1_robot,
        soma_rig_path=soma_rig_path,
        ridge_lambda=ridge_lambda,
    )
    _atomic_savez(out_path, **fields)
    return stats


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Bind target robot 426 SOMA slots onto Unitree G1 visual mesh frames (g1_targets.npz)."
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Generate g1_targets.npz for all default targets (agibot_a3, unitree_h2, unitree_g1).",
    )
    ap.add_argument(
        "--robot",
        type=str,
        default=None,
        help="Target robot name (agibot_a3, unitree_h2, unitree_g1, a3_ultra_t3d0) or roto asset directory.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output g1_targets.npz path (required for custom --robot dirs).",
    )
    ap.add_argument(
        "--g1-robot",
        type=str,
        default="unitree_g1",
        help="Source G1 roto robot name or asset dir (default: unitree_g1).",
    )
    ap.add_argument(
        "--soma-rig",
        type=Path,
        default=DEFAULT_SOMA_RIG,
        help=f"Path to soma_rig.npz (default: {DEFAULT_SOMA_RIG}).",
    )
    ap.add_argument(
        "--ridge-lambda",
        type=float,
        default=1e-4,
        help="Ridge regularization strength for per-part affine map (default: 1e-4).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    targets: list[tuple[str, str | Path, Path]] = []

    if args.all or args.robot is None:
        for name, (roto_arg, out_path) in DEFAULT_TARGETS.items():
            targets.append((name, roto_arg, out_path))
    else:
        if args.robot in DEFAULT_TARGETS:
            roto_arg, default_out = DEFAULT_TARGETS[args.robot]
            targets.append((args.robot, roto_arg, args.output or default_out))
        else:
            if args.output is None:
                raise SystemExit("ERROR: --output is required when --robot is not agibot_a3, unitree_h2, or unitree_g1.")
            targets.append((str(args.robot), args.robot, args.output))

    for label, roto_arg, out_path in targets:
        stats = bind_and_save(
            roto_arg,
            out_path.expanduser().resolve(),
            g1_robot=args.g1_robot,
            soma_rig_path=args.soma_rig.expanduser().resolve(),
            ridge_lambda=args.ridge_lambda,
        )
        print(
            f"[bind_g1_to_robot] {label} -> {out_path} | "
            f"scale={stats['scale']:.4f} "
            f"mesh_max={stats['max_mesh_dist_mm']:.6f}mm "
            f"med={stats['median_bind_err_mm']:.1f}mm max={stats['max_bind_err_mm']:.1f}mm "
            f"cos_min={stats['min_normal_cos']:.8f} foot_slots={int(stats['n_foot_slots'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
