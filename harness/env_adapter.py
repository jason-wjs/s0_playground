"""Native LocoManiLab environment adapter, Dex3 PD controller, and RGB-D visual utilities.

Pure stdlib + numpy + scipy + yaml + PIL at module import time.
All MuJoCo / robosuite / robocasa / locomanilab imports are strictly lazy inside
runtime methods so Python 3.12 offline tests work without simulator packages.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from PIL import Image, ImageDraw

from s0_data.agent_synth.online import ObsFrameO, quat_to_mat_wxyz

# ---------------------------------------------------------------------------
# Constants & Hardware Specs (Empirically Verified on Native G1FloatingBody)
# ---------------------------------------------------------------------------

DEFAULT_LOCOMANILAB_ROOT = Path(
    os.environ.get(
        "S0_LOCOMANILAB_ROOT",
        Path(__file__).resolve().parents[2] / "_s0_refs/locomanilab",
    )
)
DEFAULT_POLICY_YAML = Path(
    os.environ.get(
        "S0_POLICY_YAML",
        Path(__file__).resolve().parents[1]
        / "outputs/deploy/unitree_g1_s2_pdcal/policy_s2.yaml",
    )
)

_FIXTURE_UUID_PREFIX_RE = re.compile(r"^([A-Za-z0-9]+_[0-9a-fA-F]{16,}_\d+)_")
_FIXTURE_SPLIT_TOKEN_RE = re.compile(
    r"_(?:Mesh|DrawerMesh|joint|door\d*|drawer\d*|lid|flap|hinge|slide|left|right)\b",
    re.IGNORECASE,
)

_SUPPORT_ROLE_TOKENS: tuple[str, ...] = (
    "placemat",
    "plate",
    "basket",
    "box",
    "sink",
    "stove",
    "trash",
    "coaster",
    "tray",
    "mat",
    "receptacle",
)

_PLACEMENT_PROMPT_DEST_RE = re.compile(
    r"\b(?:put|place|drop|set|pack|move|add|swap)\b(?P<src>.*?)"
    r"\b(?:on(?:to)?|into|in|inside(?:\s+of)?|to|between)\s+"
    r"(?:the\s+|a\s+|an\s+|two\s+)?(?P<dest>[a-z0-9_ -]{2,48})",
    re.IGNORECASE,
)

_PROMPT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "to",
        "into",
        "onto",
        "inside",
        "from",
        "with",
        "beside",
        "near",
        "front",
        "behind",
        "you",
        "it",
        "its",
        "then",
        "and",
        "up",
        "down",
        "out",
        "back",
        "two",
    }
)


def _tokenize_identifier(text: str) -> set[str]:
    raw_toks = re.split(r"[^a-z0-9]+", str(text or "").lower())
    out: set[str] = set()
    for t in raw_toks:
        if not t or t in _PROMPT_STOPWORDS or t.isdigit():
            continue
        out.add(t)
        if len(t) > 3 and t.endswith("s"):
            out.add(t[:-1])
    return out


def _key_matches_support_token(key: str) -> bool:
    k_low = str(key or "").lower()
    toks = _tokenize_identifier(k_low)
    for st in _SUPPORT_ROLE_TOKENS:
        if st in toks:
            return True
        if len(st) >= 4 and any(st in tok for tok in toks):
            return True
    return False


def classify_task_object_roles(
    obj_keys: Sequence[str],
    prompt: str = "",
    *,
    explicit_sources: Sequence[str] = (),
    explicit_dests: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Disambiguate moved source objects vs destination/support receptacles cleanly.

    Never misclassifies a destination/support (e.g. ``placemat``, ``plate``, ``basket``, ``box``)
    as a source when another object is the moved item, while preserving single-object tasks
    like ``LiftBasket`` where ``basket`` is the sole target object.
    """
    keys = [str(k) for k in obj_keys]
    if not keys:
        return [], []

    explicit_src_set = {str(k) for k in explicit_sources if str(k) in keys}
    dest_keys: list[str] = []
    for k in explicit_dests:
        ks = str(k)
        if ks in keys and ks not in explicit_src_set and ks not in dest_keys:
            dest_keys.append(ks)

    if len(keys) >= 2:
        p_low = str(prompt or "").strip().lower()
        dest_phrase_toks: set[str] = set()
        src_phrase_toks: set[str] = set()
        for m in _PLACEMENT_PROMPT_DEST_RE.finditer(p_low):
            dest_phrase_toks |= _tokenize_identifier(m.group("dest"))
            src_phrase_toks |= _tokenize_identifier(m.group("src"))
        is_placement_prompt = bool(dest_phrase_toks) or bool(
            re.search(r"\b(?:put|place|drop|pack|swap|set)\b", p_low)
        )

        non_support_keys = [k for k in keys if not _key_matches_support_token(k)]
        auto_dests: list[str] = []
        for k in keys:
            if k in explicit_src_set or k in dest_keys:
                continue
            k_toks = _tokenize_identifier(k)
            matches_dest_phrase = bool(k_toks & dest_phrase_toks) and not bool(
                k_toks & src_phrase_toks
            )
            matches_support = is_placement_prompt and _key_matches_support_token(k) and (
                len(non_support_keys) > 0 or len(explicit_src_set) > 0
            )
            if matches_dest_phrase or matches_support:
                auto_dests.append(k)

        for k in auto_dests:
            if k not in dest_keys:
                dest_keys.append(k)

        # Guard: never leave zero sources if auto-classification consumed every object
        if len(dest_keys) >= len(keys) and auto_dests:
            for k in reversed(auto_dests):
                if k in dest_keys:
                    dest_keys.remove(k)
                    if len(dest_keys) < len(keys):
                        break

    primary_keys: list[str] = [
        str(k) for k in explicit_sources if str(k) in keys and str(k) not in dest_keys
    ]
    if not primary_keys:
        primary_keys = [k for k in keys if k not in dest_keys]
    if not primary_keys:
        primary_keys = list(keys)
    return primary_keys, dest_keys


def extract_fixture_prefix(joint_name: str) -> str:
    """Extract the shared fixture identifier prefix from an articulated joint name.

    For iTHOR/ProcTHOR UUID fixtures (e.g. ``refrigerator_<32hex>_1_6_0_Mesh...``),
    returns ``refrigerator_<32hex>_1`` so sibling doors/drawers on the same fixture
    group together without matching other fixtures of the same category.
    """
    name = str(joint_name or "").strip()
    if not name:
        return ""
    m = _FIXTURE_UUID_PREFIX_RE.match(name)
    if m is not None:
        return m.group(1)
    m_split = _FIXTURE_SPLIT_TOKEN_RE.search(name)
    if m_split is not None and m_split.start() > 0:
        cand = name[: m_split.start()].rstrip("_")
        # Strip trailing numeric part-index triples like _1_6_0 if preceded by another token
        cand = re.sub(r"(?:_\d+){2,}$", "", cand)
        if cand:
            return cand
    parts = [p for p in name.split("_") if p]
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return name

HEAD_CAMERA_NAME = "robot0_head_camera"

# Exact allowlist of pure-navigation (no manipulation target) task environment names.
PURE_NAVIGATION_ENVS: frozenset[str] = frozenset(
    {
        "EmptyEnv",
        "IThorBedroomApproachBed",
        "IThorKitchenApproachFridge",
        "IThorLivingRoomApproachSofa",
        "IThorBathroomApproachToilet",
        "HolodeckApproachDesk",
    }
)

# Dex3-1 hand/wrist geom/body name tokens for strict causal contact checks.
_DEX3_HAND_BODY_TOKENS: tuple[str, ...] = (
    "hand_palm",
    "hand_thumb",
    "hand_index",
    "hand_middle",
    "wrist_yaw",
)

# Official Dex3-1 joint order (7 DoF per hand):
DEX3_JOINT_SUFFIXES: tuple[str, ...] = (
    "thumb_0",
    "thumb_1",
    "thumb_2",
    "index_0",
    "index_1",
    "middle_0",
    "middle_1",
)

DEX3_KP: np.ndarray = np.array([2.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5], dtype=np.float32)
DEX3_KD: np.ndarray = np.array([0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)

# Official Dex3 presets matching native G1FloatingBody MJCF joint signs:
DEX3_PRESETS: dict[str, dict[str, tuple[float, ...]]] = {
    "open": {
        "left": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "right": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    },
    # Internal natural idle/walking posture: tucked thumb clears the hip while fingers relax.
    "relaxed": {
        "left": (0.0, 0.724, 1.05, -0.25, -0.25, -0.25, -0.25),
        "right": (0.0, -0.724, -1.05, 0.25, 0.25, 0.25, 0.25),
    },
    "closed": {
        "left": (0.0, 0.724, 1.05, -1.5, -1.5, -1.5, -1.5),
        "right": (0.0, -0.724, -1.05, 1.5, 1.5, 1.5, 1.5),
    },
    "power": {
        "left": (0.0, 0.724, 1.05, -1.5, -1.5, -1.5, -1.5),
        "right": (0.0, -0.724, -1.05, 1.5, 1.5, 1.5, 1.5),
    },
    "pinch": {
        "left": (0.0, 0.55, 0.85, -1.1, -1.1, -0.3, -0.3),
        "right": (0.0, -0.55, -0.85, 1.1, 1.1, 0.3, 0.3),
    },
    "lateral": {
        "left": (0.5, 0.65, 0.90, -1.3, -1.3, -1.3, -1.3),
        "right": (-0.5, -0.65, -0.90, 1.3, 1.3, 1.3, 1.3),
    },
}

# Measured closed Dex3 grasp pocket in wrist_yaw_link local frame (+X fingers, -Y left / +Y right palm normal):
DEX3_GRASP_POCKET_IN_WRIST: dict[str, dict[str, np.ndarray]] = {
    "left": {
        "pos": np.array([0.115, -0.047, 0.0], dtype=np.float64),
        "quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    },
    "right": {
        "pos": np.array([0.115, 0.047, 0.0], dtype=np.float64),
        "quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    },
}

_SPARSE5_NON_PELVIS_BODIES: tuple[str, ...] = (
    "robot0_torso_link",
    "robot0_left_wrist_yaw_link",
    "robot0_right_wrist_yaw_link",
    "robot0_left_ankle_roll_link",
    "robot0_right_ankle_roll_link",
)


def get_dex3_preset(mode: str, side: str) -> np.ndarray:
    """Return 7-DoF Dex3 joint targets (float32) for ``mode`` and ``side``."""
    m = str(mode).strip().lower()
    s = str(side).strip().lower()
    if m not in DEX3_PRESETS:
        raise ValueError(f"Unknown Dex3 preset {mode!r}; expected one of {sorted(DEX3_PRESETS)}")
    if s not in ("left", "right"):
        raise ValueError(f"Unknown hand side {side!r}; expected 'left' or 'right'")
    return np.array(DEX3_PRESETS[m][s], dtype=np.float32)


# ---------------------------------------------------------------------------
# Pure NumPy / PIL Depth Unprojection & Visual Annotation Helpers
# ---------------------------------------------------------------------------


def camera_intrinsics(width: int, height: int, fovy_deg: float) -> tuple[float, float, float, float]:
    """Compute MuJoCo pinhole camera intrinsics ``(fx, fy, cx, cy)``.

    Matches OpenGL/MuJoCo pixel-center convention: ``cx = (W - 1) / 2.0 == W / 2.0 - 0.5``.
    """
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions ({w}, {h})")
    fovy = float(fovy_deg)
    if not (0.0 < fovy < 180.0):
        raise ValueError(f"Invalid fovy_deg={fovy_deg}")
    fy = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    fx = fy
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    return float(fx), float(fy), float(cx), float(cy)


def norm_to_pixel(x_norm: float, y_norm: float, width: int, height: int) -> tuple[float, float]:
    """Map normalized ``[0, 1000]`` image coordinates to pixel coordinates ``(u, v)``."""
    xn = float(np.clip(float(x_norm), 0.0, 1000.0))
    yn = float(np.clip(float(y_norm), 0.0, 1000.0))
    u = (xn / 1000.0) * float(max(int(width) - 1, 1))
    v = (yn / 1000.0) * float(max(int(height) - 1, 1))
    return u, v


def unproject_pixel_to_world(
    u: float,
    v: float,
    depth_m: float,
    *,
    width: int,
    height: int,
    fovy_deg: float,
    cam_pos_w: np.ndarray,
    cam_rot_w: np.ndarray,
) -> np.ndarray:
    """Unproject pixel ``(u, v)`` with positive MuJoCo metric depth ``depth_m`` into world ``W``.

    MuJoCo camera frame convention: ``+X`` right, ``+Y`` up, ``-Z`` forward (into scene).
    """
    z = float(depth_m)
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError(f"depth_m must be positive finite, got {depth_m!r}")
    fx, fy, cx, cy = camera_intrinsics(width, height, fovy_deg)
    p_cam_mj = np.array(
        [
            (float(u) - cx) * z / fx,
            -(float(v) - cy) * z / fy,
            -z,
        ],
        dtype=np.float64,
    )
    pos = np.asarray(cam_pos_w, dtype=np.float64).reshape(3)
    rot = np.asarray(cam_rot_w, dtype=np.float64).reshape(3, 3)
    return pos + rot @ p_cam_mj


def unproject_pixel_to_O(
    u: float,
    v: float,
    depth_m: float,
    *,
    width: int,
    height: int,
    fovy_deg: float,
    cam_pos_w: np.ndarray,
    cam_rot_w: np.ndarray,
    obs_frame: ObsFrameO,
) -> np.ndarray:
    """Unproject pixel ``(u, v)`` with metric depth ``depth_m`` into observation frame ``O``."""
    p_world = unproject_pixel_to_world(
        u,
        v,
        depth_m,
        width=width,
        height=height,
        fovy_deg=fovy_deg,
        cam_pos_w=cam_pos_w,
        cam_rot_w=cam_rot_w,
    )
    return obs_frame.world_to_O_point(p_world)


def _extract_point_entry(entry: Any, idx: int) -> tuple[str, float, float]:
    if isinstance(entry, dict):
        label = str(entry.get("label") or f"p{idx + 1}")
        if "xy" in entry:
            xy = entry["xy"]
            return label, float(xy[0]), float(xy[1])
        return label, float(entry["x"]), float(entry["y"])
    if isinstance(entry, (list, tuple, np.ndarray)) and len(entry) == 2:
        return f"p{idx + 1}", float(entry[0]), float(entry[1])
    raise ValueError(f"Invalid point specification at index {idx}: {entry!r}")


def _extract_box_entry(entry: Any, idx: int) -> tuple[str, float, float, float, float]:
    if isinstance(entry, dict):
        label = str(entry.get("label") or f"r{idx + 1}")
        if "box" in entry:
            b = entry["box"]
            return label, float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if "xyxy" in entry:
            b = entry["xyxy"]
            return label, float(b[0]), float(b[1]), float(b[2]), float(b[3])
        return label, float(entry["x1"]), float(entry["y1"]), float(entry["x2"]), float(entry["y2"])
    if isinstance(entry, (list, tuple, np.ndarray)) and len(entry) == 4:
        return f"r{idx + 1}", float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3])
    raise ValueError(f"Invalid box specification at index {idx}: {entry!r}")


def perceive_points_in_O(
    depth_img: np.ndarray,
    points_0_1000: Sequence[Any],
    *,
    fovy_deg: float,
    cam_pos_w: np.ndarray,
    cam_rot_w: np.ndarray,
    obs_frame: ObsFrameO,
    patch_radius: int = 2,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
) -> list[dict[str, Any]]:
    """Unproject normalized ``[0, 1000]`` image points into 3D coordinates in frame ``O``."""
    depth = np.asarray(depth_img, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"depth_img must be 2D (H, W), got {depth.shape}")
    h, w = depth.shape
    results: list[dict[str, Any]] = []
    rad = max(0, int(patch_radius))

    for idx, entry in enumerate(points_0_1000):
        label, xn, yn = _extract_point_entry(entry, idx)
        u, v = norm_to_pixel(xn, yn, w, h)
        ui = int(round(u))
        vi = int(round(v))
        y0 = max(0, vi - rad)
        y1 = min(h, vi + rad + 1)
        x0 = max(0, ui - rad)
        x1 = min(w, ui + rad + 1)
        patch = depth[y0:y1, x0:x1]
        valid_mask = np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)
        if not np.any(valid_mask):
            results.append(
                {
                    "index": idx + 1,
                    "label": label,
                    "norm_xy": [round(xn, 1), round(yn, 1)],
                    "pixel_xy": [ui, vi],
                    "valid": False,
                    "depth_m": None,
                    "pos_O": None,
                }
            )
            continue

        z_med = float(np.median(patch[valid_mask]))
        p_O = unproject_pixel_to_O(
            u,
            v,
            z_med,
            width=w,
            height=h,
            fovy_deg=fovy_deg,
            cam_pos_w=cam_pos_w,
            cam_rot_w=cam_rot_w,
            obs_frame=obs_frame,
        )
        results.append(
            {
                "index": idx + 1,
                "label": label,
                "norm_xy": [round(xn, 1), round(yn, 1)],
                "pixel_xy": [ui, vi],
                "valid": True,
                "depth_m": round(z_med, 4),
                "pos_O": [round(float(c), 4) for c in p_O],
            }
        )
    return results


def perceive_regions_in_O(
    depth_img: np.ndarray,
    boxes_0_1000: Sequence[Any],
    *,
    fovy_deg: float,
    cam_pos_w: np.ndarray,
    cam_rot_w: np.ndarray,
    obs_frame: ObsFrameO,
    stride: int = 2,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
) -> list[dict[str, Any]]:
    """Unproject pixels inside ``[x1, y1, x2, y2]`` (0-1000) boxes into robust 3D bounds in ``O``."""
    depth = np.asarray(depth_img, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"depth_img must be 2D (H, W), got {depth.shape}")
    h, w = depth.shape
    fx, fy, cx, cy = camera_intrinsics(w, h, fovy_deg)
    cam_pos = np.asarray(cam_pos_w, dtype=np.float64).reshape(3)
    cam_rot = np.asarray(cam_rot_w, dtype=np.float64).reshape(3, 3)
    step = max(1, int(stride))
    results: list[dict[str, Any]] = []

    for idx, entry in enumerate(boxes_0_1000):
        label, x1n, y1n, x2n, y2n = _extract_box_entry(entry, idx)
        xa, xb = min(x1n, x2n), max(x1n, x2n)
        ya, yb = min(y1n, y2n), max(y1n, y2n)
        u0, v0 = norm_to_pixel(xa, ya, w, h)
        u1, v1 = norm_to_pixel(xb, yb, w, h)
        xi0 = max(0, int(math.floor(u0)))
        xi1 = min(w, int(math.ceil(u1)) + 1)
        yi0 = max(0, int(math.floor(v0)))
        yi1 = min(h, int(math.ceil(v1)) + 1)

        ys = np.arange(yi0, yi1, step, dtype=np.int64)
        xs = np.arange(xi0, xi1, step, dtype=np.int64)
        if ys.size == 0 or xs.size == 0:
            results.append(
                {
                    "index": idx + 1,
                    "label": label,
                    "box_norm": [round(xa, 1), round(ya, 1), round(xb, 1), round(yb, 1)],
                    "valid": False,
                    "n_valid_pixels": 0,
                    "median_O": None,
                    "center_O": None,
                    "bbox_min_O": None,
                    "bbox_max_O": None,
                    "size_m": None,
                }
            )
            continue

        uu, vv = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
        zz = depth[np.ix_(ys, xs)]
        mask = np.isfinite(zz) & (zz >= min_depth_m) & (zz <= max_depth_m)
        n_valid = int(np.count_nonzero(mask))
        if n_valid == 0:
            results.append(
                {
                    "index": idx + 1,
                    "label": label,
                    "box_norm": [round(xa, 1), round(ya, 1), round(xb, 1), round(yb, 1)],
                    "valid": False,
                    "n_valid_pixels": 0,
                    "median_O": None,
                    "center_O": None,
                    "bbox_min_O": None,
                    "bbox_max_O": None,
                    "size_m": None,
                }
            )
            continue

        u_v = uu[mask]
        v_v = vv[mask]
        z_v = zz[mask]
        p_cam = np.stack([(u_v - cx) * z_v / fx, -(v_v - cy) * z_v / fy, -z_v], axis=-1)
        p_world = cam_pos[None, :] + p_cam @ cam_rot.T
        p_O = obs_frame.world_to_O_point(p_world)

        p_lo = np.percentile(p_O, 10.0, axis=0)
        p_hi = np.percentile(p_O, 90.0, axis=0)
        p_med = np.median(p_O, axis=0)
        p_ctr = 0.5 * (p_lo + p_hi)
        size = np.maximum(p_hi - p_lo, 0.0)
        results.append(
            {
                "index": idx + 1,
                "label": label,
                "box_norm": [round(xa, 1), round(ya, 1), round(xb, 1), round(yb, 1)],
                "valid": True,
                "n_valid_pixels": n_valid,
                "median_O": [round(float(c), 4) for c in p_med],
                "center_O": [round(float(c), 4) for c in p_ctr],
                "bbox_min_O": [round(float(c), 4) for c in p_lo],
                "bbox_max_O": [round(float(c), 4) for c in p_hi],
                "size_m": [round(float(c), 4) for c in size],
            }
        )
    return results


def add_axis_ticks(rgb: np.ndarray) -> np.ndarray:
    """Overlay clean 0-1000 coordinate rulers/ticks on a copy of an RGB uint8 image."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {arr.shape}")
    h, w, _ = arr.shape
    img = Image.fromarray(arr.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Subtle ruler strips along top and left edges
    ticks = (0, 200, 400, 600, 800, 1000)
    for t in ticks:
        u, _ = norm_to_pixel(t, 0, w, h)
        ui = int(round(u))
        draw.line([(ui, 0), (ui, 8)], fill=(255, 255, 0), width=1)
        tx = min(max(ui - 10, 2), max(w - 28, 2))
        if t in (200, 400, 600, 800):
            draw.rectangle([tx - 1, 9, tx + 22, 20], fill=(0, 0, 0))
            draw.text((tx, 9), str(t), fill=(255, 255, 0))

        _, v = norm_to_pixel(0, t, w, h)
        vi = int(round(v))
        draw.line([(0, vi), (8, vi)], fill=(255, 255, 0), width=1)
        ty = min(max(vi - 5, 2), max(h - 14, 2))
        if t in (200, 400, 600, 800):
            draw.rectangle([9, ty - 1, 32, ty + 10], fill=(0, 0, 0))
            draw.text((10, ty), str(t), fill=(255, 255, 0))

    # Faint 200-step inner cross ticks (tiny + marks at grid intersections, unobtrusive)
    for tx_n in (200, 400, 600, 800):
        for ty_n in (200, 400, 600, 800):
            u, v = norm_to_pixel(tx_n, ty_n, w, h)
            ui, vi = int(round(u)), int(round(v))
            draw.line([(ui - 3, vi), (ui + 3, vi)], fill=(255, 255, 0), width=1)
            draw.line([(ui, vi - 3), (ui, vi + 3)], fill=(255, 255, 0), width=1)

    return np.asarray(img, dtype=np.uint8)


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _place_non_overlapping_badge(
    anchor_u: int,
    anchor_v: int,
    badge_w: int,
    badge_h: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
    avoid_points: Sequence[tuple[int, int]] = (),
) -> tuple[int, int, int, int]:
    """Pick a compact offset rectangle for a number badge that avoids other badges & pins."""
    candidates = [
        (10, -badge_h - 6),
        (-badge_w - 10, -badge_h - 6),
        (10, 8),
        (-badge_w - 10, 8),
        (14, -badge_h // 2),
        (-badge_w - 14, -badge_h // 2),
        (-badge_w // 2, -badge_h - 14),
        (-badge_w // 2, 14),
        (22, -badge_h - 12),
        (-badge_w - 22, -badge_h - 12),
        (22, 16),
        (-badge_w - 22, 16),
        (30, -badge_h // 2),
        (-badge_w - 30, -badge_h // 2),
        (-badge_w // 2, -badge_h - 28),
        (-badge_w // 2, 28),
    ]
    min_x, max_x = 2, max(2, img_w - badge_w - 2)
    min_y, max_y = 2, max(2, img_h - badge_h - 2)

    best_box: tuple[int, int, int, int] | None = None
    best_pen = 10**9
    for dx, dy in candidates:
        x0 = int(min(max(anchor_u + dx, min_x), max_x))
        y0 = int(min(max(anchor_v + dy, min_y), max_y))
        box = (x0, y0, x0 + badge_w, y0 + badge_h)
        pen = 0
        for other in placed:
            if _boxes_overlap(box, other, pad=2):
                pen += 100
        for pu, pv in avoid_points:
            if (box[0] - 4) <= pu <= (box[2] + 4) and (box[1] - 4) <= pv <= (box[3] + 4):
                pen += 50
        if pen == 0:
            placed.append(box)
            return box
        if pen < best_pen:
            best_pen = pen
            best_box = box

    assert best_box is not None
    placed.append(best_box)
    return best_box


def render_marked_rgb(
    rgb: np.ndarray,
    points_0_1000: Sequence[Any],
    *,
    boxes_0_1000: Sequence[Any] | None = None,
) -> np.ndarray:
    """Render clean numbered pins (1, 2, 3, ...) with non-overlapping offset badges on ``add_axis_ticks(rgb)``."""
    base = add_axis_ticks(rgb)
    h, w, _ = base.shape
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    palette = [
        (255, 64, 64),
        (64, 255, 128),
        (64, 192, 255),
        (255, 192, 64),
        (255, 96, 255),
        (128, 255, 255),
    ]

    placed_badges: list[tuple[int, int, int, int]] = []
    parsed_pts: list[tuple[int, int, tuple[int, int, int], str]] = []
    for idx, entry in enumerate(points_0_1000):
        _label, xn, yn = _extract_point_entry(entry, idx)
        u, v = norm_to_pixel(xn, yn, w, h)
        ui, vi = int(round(u)), int(round(v))
        col = palette[idx % len(palette)]
        parsed_pts.append((ui, vi, col, str(idx + 1)))
    all_pin_coords = [(ui, vi) for ui, vi, _, _ in parsed_pts]

    if boxes_0_1000:
        for idx, entry in enumerate(boxes_0_1000):
            _label, x1n, y1n, x2n, y2n = _extract_box_entry(entry, idx)
            u0, v0 = norm_to_pixel(min(x1n, x2n), min(y1n, y2n), w, h)
            u1, v1 = norm_to_pixel(max(x1n, x2n), max(y1n, y2n), w, h)
            col = palette[idx % len(palette)]
            draw.rectangle([u0, v0, u1, v1], outline=col, width=2)
            tag = str(idx + 1)
            bw = max(14, len(tag) * 7 + 6)
            bh = 13
            bx0, by0, bx1, by1 = _place_non_overlapping_badge(
                int(round(u0)),
                int(round(v0)),
                bw,
                bh,
                w,
                h,
                placed_badges,
                avoid_points=all_pin_coords,
            )
            draw.rectangle([bx0, by0, bx1, by1], fill=(15, 15, 15), outline=col, width=1)
            draw.text((bx0 + 4, by0 + 1), tag, fill=col)

    for ui, vi, col, tag in parsed_pts:
        # Clean compact pin: small outer ring + precise center dot (never obscures handle surface)
        r = 4
        draw.ellipse([ui - r, vi - r, ui + r, vi + r], outline=(0, 0, 0), width=2)
        draw.ellipse([ui - r + 1, vi - r + 1, ui + r - 1, vi + r - 1], outline=col, width=1)
        draw.ellipse([ui - 1, vi - 1, ui + 1, vi + 1], fill=col)

        bw = max(14, len(tag) * 7 + 6)
        bh = 13
        bx0, by0, bx1, by1 = _place_non_overlapping_badge(
            ui,
            vi,
            bw,
            bh,
            w,
            h,
            placed_badges,
            avoid_points=all_pin_coords,
        )
        # Subtle leader line from pin edge to badge center
        bc_x = (bx0 + bx1) // 2
        bc_y = (by0 + by1) // 2
        draw.line([(ui, vi), (bc_x, bc_y)], fill=(0, 0, 0), width=2)
        draw.line([(ui, vi), (bc_x, bc_y)], fill=col, width=1)
        # Re-draw crisp pin dot on top of leader start
        draw.ellipse([ui - 2, vi - 2, ui + 2, vi + 2], fill=col, outline=(0, 0, 0))
        # Compact opaque number badge
        draw.rectangle([bx0, by0, bx1, by1], fill=(15, 15, 15), outline=col, width=1)
        draw.text((bx0 + 4, by0 + 1), tag, fill=(255, 255, 255))

    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Pure-YAML Benchmark Task Spec Loader
# ---------------------------------------------------------------------------


def load_benchmark_task_spec(
    task_id: str,
    locomanilab_root: Path = DEFAULT_LOCOMANILAB_ROOT,
) -> dict[str, Any]:
    """Load task metadata for ``EmptyEnv`` or any task in ``LocoManiLab/benchmark/tasks.yaml``."""
    tid = str(task_id).strip()
    if tid == "EmptyEnv":
        return {
            "task_id": "EmptyEnv",
            "env": "EmptyEnv",
            "scene_id": None,
            "type": "sandbox",
            "split": "empty",
            "prompt": "freely execute whole-body locomotion and manipulation commands on flat ground",
            "max_steps": 5000,
            "genuine_min_steps": 0,
            "episodes": 1,
            "robot": "G1FloatingBody",
            "scene_seed": 0,
            "reset_jitter": 0.0,
            "reset_object_jitter": 0.0,
            "jitter_seed": 0,
            "is_empty": True,
        }

    tasks_yaml = (
        Path(locomanilab_root)
        / "src"
        / "LocoManiLab"
        / "src"
        / "locomanilab"
        / "benchmark"
        / "tasks.yaml"
    )
    if not tasks_yaml.is_file():
        raise FileNotFoundError(f"LocoManiLab tasks.yaml not found at {tasks_yaml}")
    raw = yaml.safe_load(tasks_yaml.read_text(encoding="utf-8")) or {}
    defaults = dict(raw.get("defaults") or {})
    tasks = raw.get("tasks") or {}
    if tid not in tasks:
        # Also allow matching by exact env class name if unambiguous
        matches = [k for k, v in tasks.items() if v.get("env") == tid]
        if len(matches) == 1:
            tid = matches[0]
        else:
            raise KeyError(f"Unknown task_id {task_id!r} (not 'EmptyEnv' and not in {tasks_yaml})")
    merged = {**defaults, **tasks[tid]}
    merged["task_id"] = tid
    merged["is_empty"] = False
    return merged


# ---------------------------------------------------------------------------
# Lazy-Registered CompositeController: "S0_SPARSE5_PD" (500 Hz Body + Dex3 PD)
# ---------------------------------------------------------------------------

_CONTROLLER_REGISTERED = False


def _ensure_s0_controller_registered() -> None:
    """Register ``S0_SPARSE5_PD`` composite controller in robosuite (lazy import)."""
    global _CONTROLLER_REGISTERED
    if _CONTROLLER_REGISTERED:
        return

    from collections import OrderedDict

    import mujoco
    from robosuite.controllers.composite.composite_controller import (
        REGISTERED_COMPOSITE_CONTROLLERS_DICT,
        CompositeController,
        register_composite_controller,
    )

    if "S0_SPARSE5_PD" in REGISTERED_COMPOSITE_CONTROLLERS_DICT:
        _CONTROLLER_REGISTERED = True
        return

    @register_composite_controller
    class S0Sparse5PDController(CompositeController):
        """500 Hz torque PD controller for native G1FloatingBody (29 body + 14 Dex3 joints)."""

        name = "S0_SPARSE5_PD"

        def __init__(self, sim, robot_model, grippers):
            super().__init__(sim, robot_model, grippers)
            self.joint_names_29: tuple[str, ...] = ()
            self.default_qpos_29: np.ndarray = np.zeros(0, dtype=np.float32)
            self.qadr: list[int] = []
            self.vadr: list[int] = []
            self.body_act_ids: list[int] = []
            self.body_ctrl_lo: np.ndarray = np.zeros(0, dtype=np.float32)
            self.body_ctrl_hi: np.ndarray = np.zeros(0, dtype=np.float32)

            self.hand_qadr: dict[str, list[int]] = {"left": [], "right": []}
            self.hand_vadr: dict[str, list[int]] = {"left": [], "right": []}
            self.hand_act_ids: dict[str, list[int]] = {"left": [], "right": []}
            self.hand_ctrl_lo: dict[str, np.ndarray] = {}
            self.hand_ctrl_hi: dict[str, np.ndarray] = {}

            self.target_q_29: np.ndarray = np.zeros(0, dtype=np.float32)
            self.kp_29: np.ndarray = np.zeros(0, dtype=np.float32)
            self.kd_29: np.ndarray = np.zeros(0, dtype=np.float32)
            self.hand_target_7: dict[str, np.ndarray] = {
                "left": np.zeros(7, dtype=np.float32),
                "right": np.zeros(7, dtype=np.float32),
            }
            self.hand_kp_7: np.ndarray = DEX3_KP.copy()
            self.hand_kd_7: np.ndarray = DEX3_KD.copy()

            # Per-50Hz-step substep saturation diagnostics (body 29 DoF vs Dex3 hand 14 DoF)
            self._substep_sat_sum: float = 0.0
            self._substep_max_ratio: float = 0.0
            self._substep_hand_sat_sum: float = 0.0
            self._substep_hand_max_ratio: float = 0.0
            self._substep_count: int = 0
            self.last_body_torques: np.ndarray = np.zeros(0, dtype=np.float32)
            self.last_hand_torques: dict[str, np.ndarray] = {
                "left": np.zeros(7, dtype=np.float32),
                "right": np.zeros(7, dtype=np.float32),
            }

        def load_controller_config(
            self, part_controller_config, composite_controller_specific_config=None
        ):
            cfg = composite_controller_specific_config or {}
            self.composite_controller_specific_config = cfg
            self.part_controller_config = part_controller_config or {}
            self.part_controllers = OrderedDict()
            self._action_split_indexes = OrderedDict()

            self.joint_names_29 = tuple(cfg["joint_names_29"])
            self.default_qpos_29 = np.asarray(cfg["default_qpos_29"], dtype=np.float32).reshape(-1)
            self.kp_29 = np.asarray(cfg["kp_29"], dtype=np.float32).reshape(-1)
            self.kd_29 = np.asarray(cfg["kd_29"], dtype=np.float32).reshape(-1)
            self.target_q_29 = self.default_qpos_29.copy()
            self.hand_target_7 = {
                "left": get_dex3_preset("open", "left"),
                "right": get_dex3_preset("open", "right"),
            }

            m = self.sim.model._model
            prefix = self.robot_model.naming_prefix

            # Exact name lookup for all 29 body joints + actuators
            qadr, vadr, act_ids, lo, hi = [], [], [], [], []
            for jname in self.joint_names_29:
                full_j = prefix + jname
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, full_j)
                if jid < 0:
                    raise RuntimeError(f"S0_SPARSE5_PD: missing body joint {full_j!r}")
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, full_j)
                if aid < 0:
                    aid = mujoco.mj_name2id(
                        m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + jname.replace("_joint", "")
                    )
                if aid < 0:
                    raise RuntimeError(f"S0_SPARSE5_PD: missing body actuator for {full_j!r}")
                qadr.append(int(m.jnt_qposadr[jid]))
                vadr.append(int(m.jnt_dofadr[jid]))
                act_ids.append(int(aid))
                lo.append(float(m.actuator_ctrlrange[aid, 0]))
                hi.append(float(m.actuator_ctrlrange[aid, 1]))

            self.qadr = qadr
            self.vadr = vadr
            self.body_act_ids = act_ids
            self.body_ctrl_lo = np.asarray(lo, dtype=np.float32)
            self.body_ctrl_hi = np.asarray(hi, dtype=np.float32)
            self.last_body_torques = np.zeros(len(act_ids), dtype=np.float32)

            # Exact name lookup for all 14 native Dex3 hand joints + actuators
            for side in ("left", "right"):
                hq, hv, ha, hlo, hhi = [], [], [], [], []
                for suf in DEX3_JOINT_SUFFIXES:
                    full_j = f"{prefix}{side}_hand_{suf}_joint"
                    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, full_j)
                    if jid < 0:
                        raise RuntimeError(f"S0_SPARSE5_PD: missing Dex3 joint {full_j!r}")
                    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, full_j)
                    if aid < 0:
                        aid = mujoco.mj_name2id(
                            m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{side}_hand_{suf}"
                        )
                    if aid < 0:
                        raise RuntimeError(f"S0_SPARSE5_PD: missing Dex3 actuator for {full_j!r}")
                    hq.append(int(m.jnt_qposadr[jid]))
                    hv.append(int(m.jnt_dofadr[jid]))
                    ha.append(int(aid))
                    hlo.append(float(m.actuator_ctrlrange[aid, 0]))
                    hhi.append(float(m.actuator_ctrlrange[aid, 1]))
                self.hand_qadr[side] = hq
                self.hand_vadr[side] = hv
                self.hand_act_ids[side] = ha
                self.hand_ctrl_lo[side] = np.asarray(hlo, dtype=np.float32)
                self.hand_ctrl_hi[side] = np.asarray(hhi, dtype=np.float32)

            self.reset_substep_stats()

        def spawn_joint_targets(self):
            return list(
                zip(
                    self.qadr,
                    self.vadr,
                    [float(v) for v in self.default_qpos_29],
                    strict=True,
                )
            )

        def set_pd_targets(
            self,
            q_des_29: np.ndarray,
            kp_29: np.ndarray,
            kd_29: np.ndarray,
            hand_left_7: np.ndarray,
            hand_right_7: np.ndarray,
        ) -> None:
            self.target_q_29 = np.asarray(q_des_29, dtype=np.float32).reshape(len(self.qadr))
            self.kp_29 = np.asarray(kp_29, dtype=np.float32).reshape(len(self.qadr))
            self.kd_29 = np.asarray(kd_29, dtype=np.float32).reshape(len(self.qadr))
            self.hand_target_7["left"] = np.asarray(hand_left_7, dtype=np.float32).reshape(7)
            self.hand_target_7["right"] = np.asarray(hand_right_7, dtype=np.float32).reshape(7)

        def reset_substep_stats(self) -> None:
            self._substep_sat_sum = 0.0
            self._substep_max_ratio = 0.0
            self._substep_hand_sat_sum = 0.0
            self._substep_hand_max_ratio = 0.0
            self._substep_count = 0

        def consume_substep_stats(self) -> tuple[float, float, float, float, int]:
            n = max(self._substep_count, 1)
            body_sat_frac = float(self._substep_sat_sum / n)
            body_max_ratio = float(self._substep_max_ratio)
            hand_sat_frac = float(self._substep_hand_sat_sum / n)
            hand_max_ratio = float(self._substep_hand_max_ratio)
            cnt = self._substep_count
            self.reset_substep_stats()
            return body_sat_frac, body_max_ratio, hand_sat_frac, hand_max_ratio, cnt

        def run_controller(self, enabled_parts=None):
            data = self.sim.data._data
            q_b = data.qpos[self.qadr].astype(np.float32)
            qd_b = data.qvel[self.vadr].astype(np.float32)
            raw_tau_b = self.kp_29 * (self.target_q_29 - q_b) - self.kd_29 * qd_b
            tau_b = np.clip(raw_tau_b, self.body_ctrl_lo, self.body_ctrl_hi)
            data.ctrl[self.body_act_ids] = tau_b
            self.last_body_torques = tau_b

            # Track 29 body actuator saturation against ctrlrange limits
            lim = np.maximum(np.abs(self.body_ctrl_hi), np.abs(self.body_ctrl_lo))
            ratio = np.abs(raw_tau_b) / np.maximum(lim, 1e-6)
            self._substep_sat_sum += float(np.mean(ratio >= 0.98))
            self._substep_max_ratio = max(self._substep_max_ratio, float(np.max(ratio)))

            # 14 native Dex3 hand joints PD on every 500 Hz substep + separate hand saturation telemetry
            hand_ratios: list[np.ndarray] = []
            for side in ("left", "right"):
                q_h = data.qpos[self.hand_qadr[side]].astype(np.float32)
                qd_h = data.qvel[self.hand_vadr[side]].astype(np.float32)
                raw_tau_h = (
                    self.hand_kp_7 * (self.hand_target_7[side] - q_h) - self.hand_kd_7 * qd_h
                )
                tau_h = np.clip(raw_tau_h, self.hand_ctrl_lo[side], self.hand_ctrl_hi[side])
                data.ctrl[self.hand_act_ids[side]] = tau_h
                self.last_hand_torques[side] = tau_h
                hlim = np.maximum(np.abs(self.hand_ctrl_hi[side]), np.abs(self.hand_ctrl_lo[side]))
                hand_ratios.append(np.abs(raw_tau_h) / np.maximum(hlim, 1e-6))

            if hand_ratios:
                all_h_ratio = np.concatenate(hand_ratios, axis=0)
                self._substep_hand_sat_sum += float(np.mean(all_h_ratio >= 0.98))
                self._substep_hand_max_ratio = max(
                    self._substep_hand_max_ratio, float(np.max(all_h_ratio))
                )

            self._substep_count += 1
            return {}

        # Required robosuite CompositeController stubs
        def setup_action_split_idx(self):
            pass

        def set_goal(self, all_action):
            pass

        def update_state(self):
            return

        @property
        def action_limits(self):
            return np.array([0.0]), np.array([0.0])

        def create_action_vector(self, action_dict):
            return np.zeros(1)

        def create_action_dict_from_action_vector(self, action_vector):
            return {}

    _CONTROLLER_REGISTERED = True


# ---------------------------------------------------------------------------
# Native LocoManiLab Environment Wrapper
# ---------------------------------------------------------------------------


def _normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return arr / n


class NativeLocoManiLabEnv:
    """Thin, zero-modification wrapper around native LocoManiLab ``G1FloatingBody`` tasks."""

    def __init__(
        self,
        task_id: str,
        record_dir: str | Path,
        *,
        seed: int = 0,
        episode: int = 0,
        policy_yaml: str | Path = DEFAULT_POLICY_YAML,
        locomanilab_root: str | Path = DEFAULT_LOCOMANILAB_ROOT,
        ignore_step_budget: bool = False,
        step_budget_multiplier: float = 1.0,
    ) -> None:
        self.task_id = str(task_id)
        self.record_dir = Path(record_dir).resolve()
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.episode = int(episode)
        self.policy_yaml = Path(policy_yaml).resolve()
        self.locomanilab_root = Path(locomanilab_root).resolve()
        self.ignore_step_budget = bool(ignore_step_budget)
        self.step_budget_multiplier = max(1.0, float(step_budget_multiplier))

        # Load policy YAML for exact 29-joint ordering & default stance
        raw_pol = yaml.safe_load(self.policy_yaml.read_text(encoding="utf-8"))
        self.joint_names_29: tuple[str, ...] = tuple(raw_pol["joint_names"])
        self.default_qpos_29 = np.asarray(raw_pol["default_joint_pos"], dtype=np.float32)
        self.default_kp_29 = np.asarray(raw_pol["joint_kp"], dtype=np.float32)
        self.default_kd_29 = np.asarray(raw_pol["joint_kd"], dtype=np.float32)

        self.task_spec = load_benchmark_task_spec(self.task_id, self.locomanilab_root)
        self.is_empty = bool(self.task_spec.get("is_empty", False))
        self.prompt = str(self.task_spec.get("prompt", ""))
        self.max_steps = int(self.task_spec.get("max_steps", 5000))
        self.effective_max_steps = int(round(self.max_steps * self.step_budget_multiplier))
        self.genuine_min_steps = int(self.task_spec.get("genuine_min_steps", 0))

        # Ensure LocoManiLab source paths are importable if not already in sys.path
        for cand in (
            self.locomanilab_root / "src" / "LocoManiLab" / "src",
            self.locomanilab_root / "src" / "humanoid_benchmark",
            self.locomanilab_root / "src" / "humanoid_benchmark" / "robosuite_src",
        ):
            if cand.is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))

        import mujoco
        import robocasa  # noqa: F401 - registers EmptyEnv & benchmark envs
        import robosuite
        from robocasa.utils.env_utils import settle_robot_spawn
        from robosuite.controllers import load_composite_controller_config

        self._mujoco = mujoco
        _ensure_s0_controller_registered()

        env_name = str(self.task_spec["env"])
        scene_id = self.task_spec.get("scene_id")
        applied_overrides: list[str] = []
        if not self.is_empty:
            from locomanilab.runtime.sim_client import (
                _apply_reset_jitter,
                _fix_scene_z_fighting,
                apply_task_overrides,
            )

            applied_overrides = list(apply_task_overrides(env_name, scene_id))
        else:
            _apply_reset_jitter = None
            _fix_scene_z_fighting = None

        ctrl_cfg = load_composite_controller_config(robot="G1FloatingBody")
        ctrl_cfg["type"] = "S0_SPARSE5_PD"
        ctrl_cfg["composite_controller_specific_configs"] = {
            "joint_names_29": list(self.joint_names_29),
            "default_qpos_29": [float(x) for x in self.default_qpos_29],
            "kp_29": [float(x) for x in self.default_kp_29],
            "kd_29": [float(x) for x in self.default_kd_29],
        }

        scene_kwargs: dict[str, Any] = {}
        if not self.is_empty:
            if scene_id is not None:
                scene_kwargs["scene_ids"] = int(scene_id)
            scene_kwargs["fixed_scene_seed"] = int(self.task_spec.get("scene_seed", 0))

        # Serialize robosuite.make + reset across parallel processes because robocasa's
        # preprocess_scene_xml() rewrites <scene>.robocasa.xml in-place non-atomically.
        import fcntl

        lock_path = self.locomanilab_root / ".scene_init.lock"
        try:
            lock_fh = open(lock_path, "a+")
        except OSError:
            lock_fh = open("/tmp/s0_locomanilab_scene_init.lock", "a+")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            self.env = robosuite.make(
                env_name=env_name,
                robots="G1FloatingBody",
                controller_configs=ctrl_cfg,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                control_freq=50,
                ignore_done=True,
                seed=self.seed,
                **scene_kwargs,
            )
            self.base = getattr(self.env, "unwrapped", self.env)
            obs = self.env.reset()
        finally:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()

        # Ensure spawn pose + floor snap on EmptyEnv as well as IThor/Holodeck scenes
        if self.is_empty:
            settle_robot_spawn(self.base)
        else:
            if env_name.startswith("Holodeck") and scene_id == 117 and _fix_scene_z_fighting is not None:
                _fix_scene_z_fighting(self.base)
            if _apply_reset_jitter is not None:
                jitter_args = types.SimpleNamespace(
                    reset_jitter=float(self.task_spec.get("reset_jitter", 0.05)),
                    reset_object_jitter=float(self.task_spec.get("reset_object_jitter", 0.02)),
                    jitter_seed=int(self.task_spec.get("jitter_seed", 0)),
                )
                _apply_reset_jitter(self.env, self.base, jitter_args, obs, episode=self.episode)

        # Prompt from task_spec or env metadata
        if not self.prompt and hasattr(self.base, "get_ep_meta"):
            self.prompt = str((self.base.get_ep_meta() or {}).get("lang") or env_name)

        self.controller = self.env.robots[0].composite_controller
        self._zero_ac = np.zeros(self.env.action_dim, dtype=np.float64)
        self._model = self.base.sim.model._model
        self._data = self.base.sim.data._data
        mujoco.mj_forward(self._model, self._data)

        # Resolve TRUE physical pelvis body (parent of robot0_waist_yaw_link, NOT empty robot0_pelvis!)
        waist_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, "robot0_waist_yaw_link"
        )
        if waist_id < 0:
            raise RuntimeError("Could not find body 'robot0_waist_yaw_link'")
        self.phys_pelvis_id: int = int(self._model.body_parentid[waist_id])
        self.sparse5_body_ids: tuple[int, ...] = (
            self.phys_pelvis_id,
            *[
                int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name))
                for name in _SPARSE5_NON_PELVIS_BODIES
            ],
        )
        if any(bid < 0 for bid in self.sparse5_body_ids):
            raise RuntimeError(f"Failed to resolve sparse5 body IDs: {self.sparse5_body_ids}")

        # Resolve robot0_floating_base_joint addresses
        fj_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_JOINT, "robot0_floating_base_joint"
        )
        if fj_id < 0:
            # Fallback to first freejoint on robot
            for j in range(self._model.njnt):
                if int(self._model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    jname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                    if jname.startswith("robot0"):
                        fj_id = j
                        break
        if fj_id < 0:
            raise RuntimeError("Could not find robot0_floating_base_joint")
        self.root_qadr: int = int(self._model.jnt_qposadr[fj_id])
        self.root_vadr: int = int(self._model.jnt_dofadr[fj_id])

        # Resolve camera IDs
        self.head_cam_id: int = int(
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, HEAD_CAMERA_NAME)
        )
        if self.head_cam_id < 0:
            raise RuntimeError(f"Missing native camera {HEAD_CAMERA_NAME!r}")

        # Build geom & body sets for self-collision, task-specific target resolution, contact, and speed
        self.step_count: int = 0
        self.first_success_step: int | None = None
        self.achieved_success: bool = False
        self.achieved_success_at_1x: bool = False
        self.first_success_step_at_1x: int | None = None
        self._recent_active_target_speeds: collections.deque[float] = collections.deque(maxlen=25)
        self._recent_all_target_speeds: collections.deque[float] = collections.deque(maxlen=25)
        self._recent_all_hinge_angvels: collections.deque[float] = collections.deque(maxlen=25)
        self._peak_fixture_joint_qpos: dict[str, float] = {}
        self._fixture_joint_extrema: dict[str, dict[str, Any]] = {}
        self._closed: bool = False

        self._build_collision_and_object_sets()

        # Lazy MuJoCo offscreen renderers keyed by (thread_id, width, height) for EGL thread affinity
        self._renderers: dict[tuple[int, int, int], Any] = {}
        self._vis_opt = mujoco.MjvOption()
        self._vis_opt.geomgroup[0] = 0
        self._vis_opt.geomgroup[1] = 1
        self._vis_opt.geomgroup[2] = 1

        # Write private records strictly inside record_dir
        self._write_private_startup_files(applied_overrides)

    @property
    def _steps(self) -> int:
        return self.step_count

    @_steps.setter
    def _steps(self, value: int) -> None:
        self.step_count = int(value)

    @property
    def _first_success_step(self) -> int | None:
        return self.first_success_step

    @_first_success_step.setter
    def _first_success_step(self, value: int | None) -> None:
        self.first_success_step = value

    # ------------------------------------------------------------------
    # Internal Setup & Private Diagnostics
    # ------------------------------------------------------------------

    def _collect_subtree_bodies(self, root_bid: int) -> set[int]:
        m = self._model
        out: set[int] = set()
        if root_bid <= 0 or root_bid >= m.nbody:
            return out
        for bid in range(1, m.nbody):
            cur = bid
            while cur > 0:
                if cur == root_bid:
                    out.add(bid)
                    break
                cur = int(m.body_parentid[cur])
        return out

    def _resolve_env_object_body_id(self, obj_key: str, obj_val: Any) -> int | None:
        mujoco = self._mujoco
        m = self._model
        obj_body_id = getattr(self.base, "obj_body_id", None)
        if isinstance(obj_body_id, dict) and obj_key in obj_body_id:
            bid = int(obj_body_id[obj_key])
            if 0 < bid < m.nbody:
                return bid
        root_body = getattr(obj_val, "root_body", None)
        if isinstance(root_body, str) and root_body:
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_body))
            if bid > 0:
                return bid
        for cand in (f"{obj_key}_main", obj_key):
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand))
            if bid > 0:
                return bid
        return None

    def _fixture_root_body(self, bid: int) -> int:
        m = self._model
        cur = int(bid)
        if cur <= 0 or cur >= m.nbody:
            return 0
        while True:
            parent = int(m.body_parentid[cur])
            if parent <= 0:
                return cur
            cur = parent

    def _is_object_on_floor(self, body_id: int, geom_ids: frozenset[int]) -> bool:
        d = self._data
        pos_z = float(d.xpos[body_id, 2])
        if pos_z < 0.10:
            return True
        if geom_ids and self._true_floor_geom_ids:
            for i in range(int(d.ncon)):
                c = d.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in geom_ids and g2 in self._true_floor_geom_ids) or (
                    g2 in geom_ids and g1 in self._true_floor_geom_ids
                ):
                    if pos_z < 0.30:
                        return True
        return False

    def _resolve_task_targets(self) -> None:
        """Deterministically resolve task-specific target & destination bodies/geoms (no clutter)."""
        mujoco = self._mujoco
        m = self._model
        d = self._data

        target_bodies: set[int] = set()
        dest_bodies: set[int] = set()
        self._target_joint_name: str | None = None
        self._target_joint_id: int | None = None
        self._target_joint_qadr: int | None = None
        self._target_joint_vadr: int | None = None
        self._target_joint_type: int | None = None
        self._target_joint_init_qpos: float | None = None
        self._target_disp_is_angular: bool = False
        self._target_free_objects: list[dict[str, Any]] = []
        self._target_fixture_joints: list[dict[str, Any]] = []
        self._task_objects_info: list[dict[str, Any]] = []

        movable_by_bid = {obj["body_id"]: obj for obj in self._movable_objects}

        # Always inspect task-specific env objects dict (even when target_joint is set, for hybrid tasks!)
        env_objects = getattr(self.base, "objects", None)
        if not isinstance(env_objects, dict) or not env_objects:
            env_objects = getattr(self.env, "objects", None)

        primary_keys: list[str] = []
        dest_keys: list[str] = []
        if isinstance(env_objects, dict) and len(env_objects) > 0:
            explicit_sources: list[str] = []
            for attr in ("SOURCE_NAME", "TARGET_NAME", "OBJECT_NAME", "ITEM_NAME"):
                for owner in (self.base, self.env):
                    k = getattr(owner, attr, None)
                    if isinstance(k, str) and k in env_objects and k not in explicit_sources:
                        explicit_sources.append(k)
            for k in ("item", "source", "target"):
                if k in env_objects and k not in explicit_sources:
                    explicit_sources.append(k)

            explicit_dests: list[str] = []
            for attr in (
                "RECEPTACLE_NAME",
                "DEST_NAME",
                "DESTINATION_NAME",
                "TARGET_RECEPTACLE",
                "SUPPORT_NAME",
                "PLACEMAT_NAME",
                "PLATE_NAME",
            ):
                for owner in (self.base, self.env):
                    rk = getattr(owner, attr, None)
                    if isinstance(rk, str) and rk in env_objects and rk not in explicit_dests:
                        explicit_dests.append(rk)
            if "receptacle" in env_objects and "receptacle" not in explicit_dests:
                explicit_dests.append("receptacle")

            primary_keys, dest_keys = classify_task_object_roles(
                list(env_objects.keys()),
                self.prompt,
                explicit_sources=explicit_sources,
                explicit_dests=explicit_dests,
            )

            for k, obj_val in env_objects.items():
                bid = self._resolve_env_object_body_id(str(k), obj_val)
                if bid is None or bid in self._robot_body_ids:
                    continue
                sub = self._collect_subtree_bodies(bid)
                obj_geoms = frozenset(
                    gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in sub
                )
                role = (
                    "receptacle"
                    if k in dest_keys
                    else ("source" if k in primary_keys else "object")
                )
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or str(k)
                qadr = None
                vadr = None
                if bid in movable_by_bid:
                    qadr = movable_by_bid[bid]["qadr"]
                    vadr = movable_by_bid[bid]["vadr"]
                else:
                    for sb in sub:
                        if sb in movable_by_bid:
                            qadr = movable_by_bid[sb]["qadr"]
                            vadr = movable_by_bid[sb]["vadr"]
                            break
                self._task_objects_info.append(
                    {
                        "name": str(k),
                        "role": role,
                        "body_id": bid,
                        "body_name": bname,
                        "subtree_body_ids": frozenset(sub),
                        "geom_ids": obj_geoms,
                        "qadr": qadr,
                        "vadr": vadr,
                        "init_pos_w": d.xpos[bid].copy(),
                        "init_quat_wxyz": _normalize_quat_wxyz(d.xquat[bid]),
                    }
                )

        # 1. Articulated task target_joint takes priority for native _target_body_ids (never scan clutter!)
        target_joint = getattr(self.base, "target_joint", None)
        if not target_joint:
            target_joint = getattr(self.env, "target_joint", None)
        if isinstance(target_joint, str) and target_joint.strip():
            jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, target_joint.strip()))
            if jid >= 0:
                jbid = int(m.jnt_bodyid[jid])
                if jbid not in self._robot_body_ids:
                    target_bodies |= self._collect_subtree_bodies(jbid)
                    self._target_joint_name = target_joint.strip()
                    self._target_joint_id = jid
                    self._target_joint_qadr = int(m.jnt_qposadr[jid])
                    self._target_joint_vadr = int(m.jnt_dofadr[jid])
                    self._target_joint_type = int(m.jnt_type[jid])
                    self._target_joint_init_qpos = float(d.qpos[self._target_joint_qadr])
                    self._target_disp_is_angular = (
                        self._target_joint_type == int(mujoco.mjtJoint.mjJNT_HINGE)
                    )

                    # Match ALL sibling articulated joints belonging to the same fixture/prefix
                    target_prefix = extract_fixture_prefix(self._target_joint_name)
                    target_root = self._fixture_root_body(jbid)
                    same_root = [
                        j
                        for j in self._articulated_joints
                        if target_root > 0 and self._fixture_root_body(int(j["body_id"])) == target_root
                    ]
                    use_root = 0 < len(same_root) <= 16
                    fixture_jnts: list[dict[str, Any]] = []
                    seen_jnames: set[str] = set()
                    for j in self._articulated_joints:
                        jname = str(j["name"])
                        match = (jname == self._target_joint_name)
                        if (not match) and target_prefix:
                            match = extract_fixture_prefix(jname) == target_prefix
                        if (not match) and use_root:
                            match = self._fixture_root_body(int(j["body_id"])) == target_root
                        if match and jname not in seen_jnames:
                            seen_jnames.add(jname)
                            fixture_jnts.append(j)
                    self._target_fixture_joints = fixture_jnts
                    self._attach_semantic_joint_endpoints()
                    self._peak_fixture_joint_qpos = {}
                    self._fixture_joint_extrema = {}
                    for j in fixture_jnts:
                        jn = str(j["name"])
                        q0 = float(d.qpos[int(j["qadr"])])
                        j["init_qpos"] = q0
                        self._peak_fixture_joint_qpos[jn] = abs(q0)
                        self._fixture_joint_extrema[jn] = {
                            "init_q": q0,
                            "min_q": q0,
                            "min_q_step": 0,
                            "max_q": q0,
                            "max_q_step": 0,
                            "min_abs_q": abs(q0),
                            "min_abs_step": 0,
                            "max_abs_q": abs(q0),
                            "max_abs_step": 0,
                            "post_min_max_abs_q": abs(q0),
                            "post_min_max_abs_step": 0,
                            "peak_delta_from_init": 0.0,
                            "peak_delta_step": 0,
                        }
        else:
            # 2. Task-specific manipulable objects dict (e.g. item/source/target + receptacle)
            if isinstance(env_objects, dict) and len(env_objects) > 0:
                for k in primary_keys:
                    bid = self._resolve_env_object_body_id(k, env_objects[k])
                    if bid is not None and bid not in self._robot_body_ids:
                        sub = self._collect_subtree_bodies(bid)
                        target_bodies |= sub
                        if bid in movable_by_bid:
                            info = dict(movable_by_bid[bid])
                            info["init_pos_w"] = d.xpos[bid].copy()
                            self._target_free_objects.append(info)
                        else:
                            # Check if any subtree body has a freejoint
                            found_free = False
                            for sb in sub:
                                if sb in movable_by_bid:
                                    info = dict(movable_by_bid[sb])
                                    info["init_pos_w"] = d.xpos[sb].copy()
                                    self._target_free_objects.append(info)
                                    found_free = True
                            if not found_free:
                                self._target_free_objects.append(
                                    {
                                        "name": str(k),
                                        "body_id": bid,
                                        "qadr": None,
                                        "vadr": None,
                                        "init_pos_w": d.xpos[bid].copy(),
                                    }
                                )

                for k in dest_keys:
                    bid = self._resolve_env_object_body_id(k, env_objects[k])
                    if bid is not None and bid not in self._robot_body_ids:
                        dest_bodies |= self._collect_subtree_bodies(bid)

        self._target_body_ids: frozenset[int] = frozenset(target_bodies)
        self._target_geom_ids: frozenset[int] = frozenset(
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in target_bodies
        )
        self._dest_body_ids: frozenset[int] = frozenset(dest_bodies)
        self._dest_geom_ids: frozenset[int] = frozenset(
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in dest_bodies
        )

        # Superset semantic target bodies/geoms: includes sibling fixture joints & all task objects
        sem_bodies: set[int] = set(target_bodies)
        for j in self._target_fixture_joints:
            sem_bodies |= self._collect_subtree_bodies(int(j["body_id"]))
        for obj in self._task_objects_info:
            sem_bodies |= set(obj["subtree_body_ids"])
        self._semantic_target_body_ids: frozenset[int] = frozenset(sem_bodies)
        self._semantic_target_geom_ids: frozenset[int] = frozenset(
            self._target_geom_ids
            | {gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in sem_bodies}
        )

        env_name = str(self.task_spec.get("env") or self.task_id)
        self._is_navigation_only: bool = bool(
            (env_name in PURE_NAVIGATION_ENVS)
            and (self._target_joint_name is None)
            and (len(self._target_body_ids) == 0)
        )
        self._attach_semantic_joint_endpoints()

    def _extract_semantic_joint_endpoints(self) -> dict[str, tuple[float, float]]:
        """Extract explicit ``(closed_qpos, open_qpos)`` from LocoManiLab/RoboCasa fixture metadata."""
        endpoints: dict[str, tuple[float, float]] = {}

        def _record(jname: Any, c_val: Any, o_val: Any) -> None:
            if not isinstance(jname, str) or not jname.strip():
                return
            try:
                cq = float(c_val)
                oq = float(o_val)
            except (TypeError, ValueError):
                return
            if math.isfinite(cq) and math.isfinite(oq) and abs(oq - cq) > 1e-4:
                endpoints[jname.strip()] = (cq, oq)

        def _inspect_joint_obj(jobj: Any) -> None:
            if jobj is None:
                return
            jname = getattr(jobj, "name", None) or getattr(jobj, "joint_name", None)
            cq = getattr(jobj, "closed_qpos", None)
            oq = getattr(jobj, "open_qpos", None)
            if cq is not None and oq is not None:
                _record(jname, cq, oq)

        def _inspect_fixture(fix: Any) -> None:
            if fix is None:
                return
            jmap = getattr(fix, "joints", None)
            if isinstance(jmap, dict):
                for jv in jmap.values():
                    _inspect_joint_obj(jv)
            elif isinstance(jmap, (list, tuple)):
                for jv in jmap:
                    _inspect_joint_obj(jv)
            jnames = getattr(fix, "joint_names", None)
            sj_fn = getattr(fix, "semantic_joint", None)
            if callable(sj_fn) and isinstance(jnames, (list, tuple)):
                for jn in jnames:
                    try:
                        _inspect_joint_obj(sj_fn(jn))
                    except Exception:
                        continue

        for host in (self.env, self.base):
            if host is None:
                continue
            _inspect_joint_obj(getattr(host, "target_semantic_joint", None))
            _inspect_fixture(getattr(host, "target_fixture", None))
            frefs = getattr(host, "fixture_refs", None)
            if isinstance(frefs, dict):
                for fix in frefs.values():
                    _inspect_fixture(fix)
            # Spec dicts carrying explicit closed_qpos / open_qpos alongside joint name
            for attr, jkeys in (
                ("laptop_spec", ("joint", "target_joint", "laptop_joint")),
                ("laptop_task_spec", ("joint", "target_joint", "laptop_joint")),
                ("drawer_task_spec", ("joint", "target_joint", "drawer_joint")),
                ("task_spec", ("joint", "target_joint")),
            ):
                spec = getattr(host, attr, None)
                if not isinstance(spec, dict):
                    continue
                if "closed_qpos" in spec and "open_qpos" in spec:
                    jname = None
                    for jk in jkeys:
                        if isinstance(spec.get(jk), str) and spec[jk].strip():
                            jname = spec[jk].strip()
                            break
                    if jname is None and attr.startswith("laptop"):
                        lj = getattr(host, "laptop_joint", None)
                        if isinstance(lj, str) and lj.strip():
                            jname = lj.strip()
                        elif isinstance(self._target_joint_name, str) and self._target_joint_name:
                            jname = self._target_joint_name
                    elif jname is None and isinstance(self._target_joint_name, str) and self._target_joint_name:
                        jname = self._target_joint_name
                    if jname is not None:
                        _record(jname, spec["closed_qpos"], spec["open_qpos"])

        # Fallback for target_joint when env defines CLOSED_QPOS and joint has a valid MuJoCo range
        if (
            isinstance(self._target_joint_name, str)
            and self._target_joint_name
            and self._target_joint_name not in endpoints
        ):
            cq_attr = getattr(self.env, "CLOSED_QPOS", getattr(self.base, "CLOSED_QPOS", None))
            if cq_attr is not None:
                try:
                    cq = float(cq_attr)
                except (TypeError, ValueError):
                    cq = float("nan")
                if math.isfinite(cq):
                    for j in self._articulated_joints:
                        if str(j["name"]) == self._target_joint_name:
                            rng = j.get("range")
                            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                                lo_r, hi_r = float(rng[0]), float(rng[1])
                                oq = hi_r if abs(hi_r - cq) >= abs(lo_r - cq) else lo_r
                                _record(self._target_joint_name, cq, oq)
                            break
        return endpoints

    def _attach_semantic_joint_endpoints(self) -> None:
        endpoints = self._extract_semantic_joint_endpoints()
        if not endpoints:
            return
        for jlist in (self._articulated_joints, self._target_fixture_joints):
            for j in jlist:
                ep = endpoints.get(str(j["name"]))
                if ep is not None:
                    j["closed_qpos"] = round(float(ep[0]), 5)
                    j["open_qpos"] = round(float(ep[1]), 5)

    def _build_collision_and_object_sets(self) -> None:
        mujoco = self._mujoco
        m = self._model

        # Collect all bodies descended from robot0_pelvis (or named robot0_* / manipulator_mount)
        robot_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_pelvis")
        robot_bodies: set[int] = set()
        for bid in range(1, m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            cur = bid
            is_robot = bname.startswith("robot0") or bid == self.phys_pelvis_id
            while cur > 0 and not is_robot:
                if cur == robot_root or cur == self.phys_pelvis_id:
                    is_robot = True
                    break
                cur = int(m.body_parentid[cur])
            if is_robot:
                robot_bodies.add(bid)

        self._robot_body_ids = frozenset(robot_bodies)

        # Adjacent body pairs (parent-child, grandparent-grandchild, or shared parent) excluded from self-collision
        excluded_pairs: set[tuple[int, int]] = set()
        for b in robot_bodies:
            p = int(m.body_parentid[b])
            if p in robot_bodies:
                excluded_pairs.add((min(b, p), max(b, p)))
                gp = int(m.body_parentid[p])
                if gp in robot_bodies:
                    excluded_pairs.add((min(b, gp), max(b, gp)))
        # Also exclude siblings under the same parent (e.g., thumb/index/middle bases on same palm)
        children_by_parent: dict[int, list[int]] = {}
        for b in robot_bodies:
            children_by_parent.setdefault(int(m.body_parentid[b]), []).append(b)
        for kids in children_by_parent.values():
            for i in range(len(kids)):
                for j in range(i + 1, len(kids)):
                    excluded_pairs.add((min(kids[i], kids[j]), max(kids[i], kids[j])))
        self._excluded_self_coll_pairs = frozenset(excluded_pairs)

        robot_geoms: set[int] = set()
        left_hand_geoms: set[int] = set()
        right_hand_geoms: set[int] = set()
        floor_geoms: set[int] = set()
        true_floor_geoms: set[int] = set()

        for gid in range(m.ngeom):
            bid = int(m.geom_bodyid[gid])
            gname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if bid in robot_bodies:
                robot_geoms.add(gid)
                is_dex3_part = any(tok in bname or tok in gname for tok in _DEX3_HAND_BODY_TOKENS)
                if is_dex3_part and ("left_" in bname or "left_" in gname):
                    left_hand_geoms.add(gid)
                if is_dex3_part and ("right_" in bname or "right_" in gname):
                    right_hand_geoms.add(gid)
            elif "floor" in gname or "ground" in gname or bid == 0:
                floor_geoms.add(gid)
                if "floor" in gname or "ground" in gname or (
                    bid == 0 and float(self._data.geom_xpos[gid, 2]) < 0.05
                ):
                    true_floor_geoms.add(gid)

        self._robot_geom_ids = frozenset(robot_geoms)
        self._left_hand_geom_ids = frozenset(left_hand_geoms)
        self._right_hand_geom_ids = frozenset(right_hand_geoms)
        self._floor_geom_ids = frozenset(floor_geoms)
        self._true_floor_geom_ids = frozenset(true_floor_geoms)

        # Track non-robot movable freejoint objects (for idle object retention & scene_targets)
        movable_objs: list[dict[str, Any]] = []
        for jid in range(m.njnt):
            bid = int(m.jnt_bodyid[jid])
            if bid in robot_bodies:
                continue
            jtype = int(m.jnt_type[jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                sub = self._collect_subtree_bodies(bid)
                obj_geoms = frozenset(
                    gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in sub
                )
                movable_objs.append(
                    {
                        "name": bname,
                        "body_id": bid,
                        "qadr": int(m.jnt_qposadr[jid]),
                        "vadr": int(m.jnt_dofadr[jid]),
                        "geom_ids": obj_geoms,
                    }
                )
        self._movable_objects = movable_objs

        # Track non-robot articulated joints (drawers, doors, lids, etc.)
        articulated_jnts: list[dict[str, Any]] = []
        for jid in range(m.njnt):
            bid = int(m.jnt_bodyid[jid])
            if bid in robot_bodies:
                continue
            jtype = int(m.jnt_type[jid])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"jnt_{jid}"
                lo = float(m.jnt_range[jid, 0])
                hi = float(m.jnt_range[jid, 1])
                jtype_str = "hinge" if jtype == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"
                articulated_jnts.append(
                    {
                        "jid": int(jid),
                        "name": jname,
                        "body_id": bid,
                        "qadr": int(m.jnt_qposadr[jid]),
                        "vadr": int(m.jnt_dofadr[jid]),
                        "jnt_type": jtype_str,
                        "range": [round(lo, 5), round(hi, 5)],
                    }
                )
        self._articulated_joints = articulated_jnts

        # Deterministically resolve task-specific targets (never unrelated clutter!)
        self._resolve_task_targets()

    def _compute_geom_set_world_aabb(
        self,
        geom_ids: Sequence[int] | frozenset[int],
        fallback_body_id: int | None = None,
    ) -> tuple[list[float], list[float]] | None:
        """Compute approximate world-frame AABB ``(bbox_min_w, bbox_max_w)`` over MuJoCo geoms."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        lo = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
        hi = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float64)
        found = False
        for gid in geom_ids:
            try:
                g = int(gid)
                c = np.asarray(d.geom_xpos[g], dtype=np.float64).reshape(3)
                R = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
                gtype = int(m.geom_type[g])
                sz = np.asarray(m.geom_size[g], dtype=np.float64).reshape(3)
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    he = np.abs(R) @ sz
                    g_lo, g_hi = c - he, c + he
                elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                    r = float(sz[0])
                    g_lo, g_hi = c - r, c + r
                elif gtype in (
                    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                ):
                    r = float(sz[0])
                    hz = float(sz[1]) + (r if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
                    he = np.abs(R) @ np.array([r, r, hz], dtype=np.float64)
                    g_lo, g_hi = c - he, c + he
                elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(m.geom_dataid[g])
                    if 0 <= mid < int(m.nmesh):
                        vadr = int(m.mesh_vertadr[mid])
                        vnum = int(m.mesh_vertnum[mid])
                        if vnum > 0:
                            verts = np.asarray(m.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
                            wverts = verts @ R.T + c[None, :]
                            g_lo = np.min(wverts, axis=0)
                            g_hi = np.max(wverts, axis=0)
                        else:
                            r = max(float(m.geom_rbound[g]), 0.02)
                            g_lo, g_hi = c - r, c + r
                    else:
                        r = max(float(m.geom_rbound[g]), 0.02)
                        g_lo, g_hi = c - r, c + r
                else:
                    r = float(m.geom_rbound[g])
                    if not math.isfinite(r) or r <= 0.0:
                        r = 0.02
                    g_lo, g_hi = c - r, c + r
                lo = np.minimum(lo, g_lo)
                hi = np.maximum(hi, g_hi)
                found = True
            except Exception:
                continue
        if not found and fallback_body_id is not None and 0 < int(fallback_body_id) < int(m.nbody):
            c = np.asarray(d.xpos[int(fallback_body_id)], dtype=np.float64).reshape(3)
            lo = c - 0.03
            hi = c + 0.03
            found = True
        if not found or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return None
        return [round(float(x), 5) for x in lo], [round(float(x), 5) for x in hi]

    @staticmethod
    def _box_aabb_from_center_half_yaw(
        center: Any, half_size: Any, yaw: float = 0.0
    ) -> tuple[list[float], list[float]] | None:
        try:
            c = np.asarray(center, dtype=np.float64).reshape(3)
            hs = np.abs(np.asarray(half_size, dtype=np.float64).reshape(3))
            if not (np.all(np.isfinite(c)) and np.all(np.isfinite(hs))):
                return None
            cy = abs(math.cos(float(yaw)))
            sy = abs(math.sin(float(yaw)))
            hx = cy * float(hs[0]) + sy * float(hs[1])
            hy = sy * float(hs[0]) + cy * float(hs[1])
            hz = max(float(hs[2]), 0.02)
            ext = np.array([hx, hy, hz], dtype=np.float64)
            lo = c - ext
            hi = c + ext
            return [round(float(x), 5) for x in lo], [round(float(x), 5) for x in hi]
        except Exception:
            return None

    def _extract_dest_regions(self) -> list[dict[str, Any]]:
        """Extract destination/support world AABBs from receptacle objects, region_refs, and fixture_refs."""
        mujoco = self._mujoco
        m = self._model
        sim_obj = getattr(self.base, "sim", None)
        regions_by_name: dict[str, dict[str, Any]] = {}

        # 1. Receptacle / support task objects (e.g. placemat, plate, basket, box)
        for obj in self._task_objects_info:
            if obj["role"] != "receptacle":
                continue
            aabb = self._compute_geom_set_world_aabb(obj["geom_ids"], fallback_body_id=int(obj["body_id"]))
            if aabb is not None:
                regions_by_name[str(obj["name"])] = {
                    "name": str(obj["name"]),
                    "kind": "receptacle_object",
                    "bbox_min_w": aabb[0],
                    "bbox_max_w": aabb[1],
                }

        _non_dest_region_prefixes = (
            "source",
            "work_surface",
            "task_surface",
            "lift_surface",
            "laptop_surface",
            "drawer_contents",
            "table_support",
            "low_table",
            "approach",
        )
        _dest_region_tokens = (
            "receptacle",
            "sink",
            "stove",
            "trash",
            "dest",
            "target",
            "success",
            "apple_surface",
            "cabinet",
            "fridge",
            "drawer_receptacle",
            "interior",
            "place",
        )

        def _is_dest_region_key(name: str) -> bool:
            nl = str(name or "").strip().lower()
            if not nl or nl == "support":
                return False
            if any(nl.startswith(pref) for pref in _non_dest_region_prefixes):
                return False
            return any(tok in nl for tok in _dest_region_tokens)

        def _add_semantic_region(rname: str, reg: Any) -> None:
            if reg is None or rname in regions_by_name:
                return
            if not hasattr(reg, "world_pose") or not hasattr(reg, "half_size"):
                return
            try:
                center, yaw = reg.world_pose(sim_obj)
            except Exception:
                try:
                    center, yaw = reg.world_pose()
                except Exception:
                    return
            aabb = self._box_aabb_from_center_half_yaw(center, reg.half_size, float(yaw))
            if aabb is not None:
                regions_by_name[rname] = {
                    "name": rname,
                    "kind": str(getattr(reg, "kind", "region") or "region"),
                    "bbox_min_w": aabb[0],
                    "bbox_max_w": aabb[1],
                }

        # 2. Explicit region_refs & direct destination SemanticRegion attributes
        region_refs = getattr(self.base, "region_refs", None)
        if isinstance(region_refs, dict):
            for rname, reg in region_refs.items():
                if _is_dest_region_key(str(rname)):
                    _add_semantic_region(str(rname), reg)

        for attr_name in (
            "drawer_receptacle_region",
            "sink_region",
            "trash_region",
            "cabinet_receptacle_region",
            "destination_region",
            "target_region",
            "success_region",
            "apple_region",
        ):
            reg = getattr(self.base, attr_name, None)
            if reg is not None:
                _add_semantic_region(attr_name, reg)

        # 3. Destination fixture_refs (only when no more-specific region already covers that name)
        _dest_fixture_tokens = (
            "sink",
            "stove",
            "trash",
            "destination",
            "target_desk",
            "place_box_on_desk",
            "target_cabinet",
            "target_fridge",
            "target_shelf",
            "placemat",
        )
        fixture_refs = getattr(self.base, "fixture_refs", None)
        if isinstance(fixture_refs, dict):
            for fname, fix in fixture_refs.items():
                fn = str(fname)
                fl = fn.lower()
                if fl.startswith(("approach", "source")) or fn in regions_by_name:
                    continue
                if not any(tok in fl for tok in _dest_fixture_tokens):
                    continue
                if any(fl in existing.lower() or existing.lower() in fl for existing in regions_by_name):
                    continue
                aabb: tuple[list[float], list[float]] | None = None
                if hasattr(fix, "world_center") and hasattr(fix, "half_size"):
                    try:
                        ctr = fix.world_center(sim_obj)
                        yaw = float(getattr(fix, "yaw", 0.0))
                        aabb = self._box_aabb_from_center_half_yaw(ctr, fix.half_size, yaw)
                    except Exception:
                        aabb = None
                if aabb is None:
                    bname = getattr(fix, "body_name", None)
                    if isinstance(bname, str) and bname:
                        bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
                        if bid > 0:
                            sub = self._collect_subtree_bodies(bid)
                            gids = frozenset(
                                gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) in sub
                            )
                            aabb = self._compute_geom_set_world_aabb(gids, fallback_body_id=bid)
                if aabb is not None:
                    regions_by_name[fn] = {
                        "name": fn,
                        "kind": "fixture",
                        "bbox_min_w": aabb[0],
                        "bbox_max_w": aabb[1],
                    }

        return [regions_by_name[k] for k in sorted(regions_by_name.keys())]

    def _snapshot_scene_targets(self) -> dict[str, Any]:
        mujoco = self._mujoco
        m = self._model
        objects_state: dict[str, Any] = {}
        for obj in self._movable_objects:
            bid = obj["body_id"]
            objects_state[obj["name"]] = {
                "pos_w": [round(float(x), 5) for x in self._data.xpos[bid]],
                "quat_wxyz": [round(float(x), 5) for x in self._data.xquat[bid]],
            }
        joints_state: dict[str, float] = {}
        joint_ranges: dict[str, Any] = {}
        for j in self._articulated_joints:
            joints_state[j["name"]] = round(float(self._data.qpos[j["qadr"]]), 5)
            jr_entry: dict[str, Any] = {
                "range": list(j.get("range", [0.0, 0.0])),
                "jnt_type": str(j.get("jnt_type", "slide")),
            }
            if j.get("closed_qpos") is not None and j.get("open_qpos") is not None:
                jr_entry["closed_qpos"] = float(j["closed_qpos"])
                jr_entry["open_qpos"] = float(j["open_qpos"])
            joint_ranges[j["name"]] = jr_entry
        target_fixture_joints: dict[str, Any] = {}
        for j in self._target_fixture_joints:
            tfj_entry: dict[str, Any] = {
                "qpos": round(float(self._data.qpos[j["qadr"]]), 5),
                "range": list(j.get("range", [0.0, 0.0])),
                "jnt_type": str(j.get("jnt_type", "slide")),
            }
            if j.get("closed_qpos") is not None and j.get("open_qpos") is not None:
                tfj_entry["closed_qpos"] = float(j["closed_qpos"])
                tfj_entry["open_qpos"] = float(j["open_qpos"])
            target_fixture_joints[j["name"]] = tfj_entry
        task_objects: dict[str, Any] = {}
        for obj in self._task_objects_info:
            bid = int(obj["body_id"])
            up_cos = float(self._data.xmat[bid].reshape(3, 3)[2, 2])
            obj_entry: dict[str, Any] = {
                "role": obj["role"],
                "body_name": obj["body_name"],
                "pos_w": [round(float(x), 5) for x in self._data.xpos[bid]],
                "quat_wxyz": [round(float(x), 5) for x in self._data.xquat[bid]],
                "upright_cos": round(up_cos, 5),
                "on_floor": bool(self._is_object_on_floor(bid, obj["geom_ids"])),
            }
            aabb = self._compute_geom_set_world_aabb(obj["geom_ids"], fallback_body_id=bid)
            if aabb is not None:
                obj_entry["bbox_min_w"] = aabb[0]
                obj_entry["bbox_max_w"] = aabb[1]
            task_objects[obj["name"]] = obj_entry
        dest_regions = self._extract_dest_regions()
        target_body_names = sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in self._target_body_ids
        )
        target_geom_names = sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in self._target_geom_ids
        )
        dest_body_names = sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in self._dest_body_ids
        )
        dest_geom_names = sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in self._dest_geom_ids
        )
        return {
            "task_id": self.task_id,
            "env": self.task_spec["env"],
            "step": self.step_count,
            "is_navigation_only": bool(self._is_navigation_only),
            "target_joint": self._target_joint_name,
            "target_disp_is_angular": bool(self._target_disp_is_angular),
            "target_body_names": target_body_names,
            "target_geom_names": target_geom_names,
            "dest_body_names": dest_body_names,
            "dest_geom_names": dest_geom_names,
            "dest_regions": dest_regions,
            "movable_objects": objects_state,
            "articulated_joints": joints_state,
            "articulated_joint_ranges": joint_ranges,
            "target_fixture_joints": target_fixture_joints,
            "task_objects": task_objects,
        }

    def _write_private_startup_files(self, applied_overrides: list[str]) -> None:
        # 1. scene.xml
        try:
            xml_str = self.base.model.get_xml()
            (self.record_dir / "scene.xml").write_text(xml_str, encoding="utf-8")
        except Exception:
            pass

        # 2. native_manifest.json
        pos_w, quat_w = self.read_sparse5_world()
        manifest = {
            "task_id": self.task_id,
            "env": self.task_spec["env"],
            "scene_id": self.task_spec.get("scene_id"),
            "type": self.task_spec.get("type"),
            "split": self.task_spec.get("split"),
            "prompt": self.prompt,
            "seed": self.seed,
            "episode": self.episode,
            "max_steps": self.max_steps,
            "effective_max_steps": self.effective_max_steps,
            "step_budget_multiplier": self.step_budget_multiplier,
            "genuine_min_steps": self.genuine_min_steps,
            "ignore_step_budget": self.ignore_step_budget,
            "policy_yaml": str(self.policy_yaml),
            "applied_overrides": applied_overrides,
            "head_camera": {
                "name": HEAD_CAMERA_NAME,
                "fovy_deg": float(self._model.cam_fovy[self.head_cam_id]),
            },
            "phys_pelvis_body_id": self.phys_pelvis_id,
            "phys_pelvis_body_name": self._mujoco.mj_id2name(
                self._model, self._mujoco.mjtObj.mjOBJ_BODY, self.phys_pelvis_id
            ),
            "spawn_pelvis_pos_w": [round(float(x), 5) for x in pos_w[0]],
            "spawn_pelvis_quat_wxyz": [round(float(x), 5) for x in quat_w[0]],
            "num_body_actuators": len(self.controller.body_act_ids),
            "num_hand_actuators": len(self.controller.hand_act_ids["left"])
            + len(self.controller.hand_act_ids["right"]),
        }
        (self.record_dir / "native_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        # 3. scene_targets.json (strictly private!)
        (self.record_dir / "scene_targets.json").write_text(
            json.dumps(self._snapshot_scene_targets(), indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # State Readers
    # ------------------------------------------------------------------

    def read_proprio(self) -> dict[str, np.ndarray]:
        """Read 29-DoF body proprioception + 14-DoF Dex3 hand state."""
        d = self._data
        q_29 = d.qpos[self.controller.qadr].astype(np.float32).copy()
        qd_29 = d.qvel[self.controller.vadr].astype(np.float32).copy()
        root_quat = _normalize_quat_wxyz(d.xquat[self.phys_pelvis_id]).astype(np.float32)
        root_angvel_b = d.qvel[self.root_vadr + 3 : self.root_vadr + 6].astype(np.float32).copy()
        hl_q = d.qpos[self.controller.hand_qadr["left"]].astype(np.float32).copy()
        hr_q = d.qpos[self.controller.hand_qadr["right"]].astype(np.float32).copy()
        hl_qd = d.qvel[self.controller.hand_vadr["left"]].astype(np.float32).copy()
        hr_qd = d.qvel[self.controller.hand_vadr["right"]].astype(np.float32).copy()
        return {
            "q_29": q_29,
            "qd_29": qd_29,
            "root_quat_wxyz": root_quat,
            "root_angvel_b": root_angvel_b,
            "hand_left_q_7": hl_q,
            "hand_right_q_7": hr_q,
            "hand_left_qd_7": hl_qd,
            "hand_right_qd_7": hr_qd,
        }

    def read_sparse5_world(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pos_W (6,3), quat_W (6,4) wxyz)`` using true physical pelvis as index 0."""
        d = self._data
        pos = np.empty((6, 3), dtype=np.float64)
        quat = np.empty((6, 4), dtype=np.float64)
        for i, bid in enumerate(self.sparse5_body_ids):
            pos[i] = d.xpos[bid]
            quat[i] = _normalize_quat_wxyz(d.xquat[bid])
        return pos, quat

    def get_head_camera_state(self, width: int = 480, height: int = 360) -> dict[str, Any]:
        """Return world extrinsics & intrinsics of native ``robot0_head_camera``."""
        cam_pos = np.asarray(self._data.cam_xpos[self.head_cam_id], dtype=np.float64).copy()
        cam_rot = np.asarray(self._data.cam_xmat[self.head_cam_id], dtype=np.float64).reshape(3, 3).copy()
        fovy = float(self._model.cam_fovy[self.head_cam_id])
        return {
            "camera_name": HEAD_CAMERA_NAME,
            "width": int(width),
            "height": int(height),
            "fovy_deg": fovy,
            "cam_pos_w": cam_pos,
            "cam_rot_w": cam_rot,
        }

    # ------------------------------------------------------------------
    # Photorealistic Rendering (geomgroup[0]=0, geomgroup[1]=1, geomgroup[2]=1)
    # ------------------------------------------------------------------

    def _get_renderer(self, width: int, height: int):
        key = (threading.get_ident(), int(width), int(height))
        ren = self._renderers.get(key)
        if ren is None:
            ren = self._mujoco.Renderer(self._model, height=key[2], width=key[1])
            self._renderers[key] = ren
        return ren

    def render_head_rgbd(
        self, width: int = 480, height: int = 360
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Render clean visual RGB + metric depth from native ``robot0_head_camera``."""
        ren = self._get_renderer(width, height)
        ren.disable_depth_rendering()
        ren.update_scene(self._data, camera=HEAD_CAMERA_NAME, scene_option=self._vis_opt)
        rgb = np.ascontiguousarray(ren.render(), dtype=np.uint8)

        ren.enable_depth_rendering()
        ren.update_scene(self._data, camera=HEAD_CAMERA_NAME, scene_option=self._vis_opt)
        depth = np.ascontiguousarray(ren.render(), dtype=np.float32)
        ren.disable_depth_rendering()

        cam_state = self.get_head_camera_state(width=width, height=height)
        return rgb, depth, cam_state

    def render_overview_rgb(
        self, width: int = 480, height: int = 360, camera_name: str = "agentview"
    ) -> np.ndarray:
        """Render clean overview RGB (geomgroup[0]=0) for video/diagnostics."""
        mujoco = self._mujoco
        ren = self._get_renderer(width, height)
        ren.disable_depth_rendering()

        cam_arg: Any = None
        for cand in (camera_name, "frontview", "sideview", HEAD_CAMERA_NAME):
            cid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, cand)
            if cid >= 0:
                cam_arg = cand
                break
        if cam_arg is None:
            cam_arg = HEAD_CAMERA_NAME

        ren.update_scene(self._data, camera=cam_arg, scene_option=self._vis_opt)
        return np.ascontiguousarray(ren.render(), dtype=np.uint8)

    def render_third_person_rgb(self, width: int = 480, height: int = 360) -> np.ndarray:
        """Render a wall-free indoor 3/4 third-person view via ``mj_ray``-clamped ``MjvCamera``."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        ren = self._get_renderer(width, height)
        ren.disable_depth_rendering()

        pel_pos = np.asarray(d.xpos[self.phys_pelvis_id], dtype=np.float64).copy()
        pel_xmat = np.asarray(d.xmat[self.phys_pelvis_id], dtype=np.float64).reshape(3, 3)
        pel_yaw = math.atan2(float(pel_xmat[1, 0]), float(pel_xmat[0, 0]))
        fwd_xy = np.array([math.cos(pel_yaw), math.sin(pel_yaw), 0.0], dtype=np.float64)

        # Anchor lookat between pelvis and nearby semantic target bodies (if within 2.5 m)
        target_pts: list[np.ndarray] = []
        for bid in self._semantic_target_body_ids:
            pt = np.asarray(d.xpos[bid], dtype=np.float64)
            if float(np.linalg.norm(pt - pel_pos)) <= 2.5:
                target_pts.append(pt)
        if target_pts:
            tgt_center = np.mean(np.stack(target_pts, axis=0), axis=0)
            lookat = 0.55 * (pel_pos + np.array([0.0, 0.0, 0.12])) + 0.45 * tgt_center
        else:
            lookat = pel_pos + 0.45 * fwd_xy + np.array([0.0, 0.0, 0.12])
        lookat[2] = float(np.clip(lookat[2], 0.35, 1.55))

        # Test 3/4 behind/side indoor angles (camera looking along ~pel_yaw +/- delta toward robot & target)
        # In MuJoCo MjvCamera: forward = [cos(el)*cos(az), cos(el)*sin(az), sin(el)], cam_pos = lookat - dist * forward.
        nominal_dist = 1.85
        elev_deg = -22.0
        elev_rad = math.radians(elev_deg)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        geomid_out = np.zeros(1, dtype=np.int32)

        best_az_deg = math.degrees(pel_yaw) + 35.0
        best_dist = 0.0
        for delta_deg in (35.0, -35.0, 55.0, -55.0, 20.0, -20.0, 80.0, -80.0):
            az_deg = math.degrees(pel_yaw) + delta_deg
            az_rad = math.radians(az_deg)
            # Unit ray from lookat toward camera position (-forward)
            ray_dir = np.array(
                [
                    -math.cos(elev_rad) * math.cos(az_rad),
                    -math.cos(elev_rad) * math.sin(az_rad),
                    -math.sin(elev_rad),
                ],
                dtype=np.float64,
            )
            ray_dir /= max(float(np.linalg.norm(ray_dir)), 1e-8)

            # Raycast from lookat toward camera, stepping past any robot geoms so only room walls/furniture clamp
            origin = lookat.astype(np.float64).copy()
            traveled = 0.0
            wall_dist = -1.0
            for _ in range(6):
                hit_d = float(
                    mujoco.mj_ray(
                        m,
                        d,
                        origin,
                        ray_dir,
                        geomgroup,
                        1,
                        -1,
                        geomid_out,
                    )
                )
                if hit_d < 0.0:
                    break
                total_d = traveled + hit_d
                hit_gid = int(geomid_out[0])
                if hit_gid in self._robot_geom_ids and total_d < nominal_dist:
                    step_fwd = hit_d + 0.04
                    origin = origin + ray_dir * step_fwd
                    traveled += step_fwd
                    continue
                wall_dist = total_d
                break

            if wall_dist > 0.0:
                clamped = max(0.55, min(nominal_dist, wall_dist - 0.18))
            else:
                clamped = nominal_dist
            if clamped > best_dist:
                best_dist = clamped
                best_az_deg = az_deg

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = float(max(0.55, best_dist))
        cam.azimuth = float(best_az_deg)
        cam.elevation = float(elev_deg)

        ren.update_scene(self._data, camera=cam, scene_option=self._vis_opt)
        return np.ascontiguousarray(ren.render(), dtype=np.uint8)

    # ------------------------------------------------------------------
    # Safety, Contacts, Visibility & Scoring
    # ------------------------------------------------------------------

    def check_self_collision(self, pen_thresh_m: float = -0.002) -> tuple[bool, list[tuple[str, str]]]:
        """Check non-adjacent robot-to-robot interpenetration."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        pairs: list[tuple[str, str]] = []
        for i in range(int(d.ncon)):
            c = d.contact[i]
            if float(c.dist) >= pen_thresh_m:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 not in self._robot_geom_ids or g2 not in self._robot_geom_ids:
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 == b2:
                continue
            key = (min(b1, b2), max(b1, b2))
            if key in self._excluded_self_coll_pairs:
                continue
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or f"b{b2}"
            pairs.append((n1, n2))
        return len(pairs) > 0, pairs

    def check_hand_target_contact(self) -> dict[str, Any]:
        """Detect Dex3 hand/palm/finger/wrist_yaw contacts specifically with resolved task target geoms."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        left_hit = False
        right_hit = False
        objects: set[str] = set()
        if not self._target_geom_ids:
            return {"left": False, "right": False, "any": False, "objects": []}
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for hand_g, other_g in ((g1, g2), (g2, g1)):
                if other_g not in self._target_geom_ids:
                    continue
                if hand_g in self._left_hand_geom_ids:
                    left_hit = True
                    ob = int(m.geom_bodyid[other_g])
                    objects.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or f"b{ob}")
                elif hand_g in self._right_hand_geom_ids:
                    right_hit = True
                    ob = int(m.geom_bodyid[other_g])
                    objects.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or f"b{ob}")
        return {
            "left": left_hit,
            "right": right_hit,
            "any": left_hit or right_hit,
            "objects": sorted(objects),
        }

    def check_hand_object_contacts(self) -> dict[str, Any]:
        """Alias for ``check_hand_target_contact`` (strictly scoped to resolved task target geoms)."""
        return self.check_hand_target_contact()

    def check_hand_semantic_target_contact(self) -> dict[str, Any]:
        """Detect Dex3 hand contacts with ANY semantic target geom (sibling fixture joints + task objects)."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        left_hit = False
        right_hit = False
        objects: set[str] = set()
        if not self._semantic_target_geom_ids:
            return {"left": False, "right": False, "any": False, "objects": []}
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for hand_g, other_g in ((g1, g2), (g2, g1)):
                if other_g not in self._semantic_target_geom_ids:
                    continue
                if hand_g in self._left_hand_geom_ids:
                    left_hit = True
                    ob = int(m.geom_bodyid[other_g])
                    objects.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or f"b{ob}")
                elif hand_g in self._right_hand_geom_ids:
                    right_hit = True
                    ob = int(m.geom_bodyid[other_g])
                    objects.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or f"b{ob}")
        return {
            "left": left_hit,
            "right": right_hit,
            "any": left_hit or right_hit,
            "objects": sorted(objects),
        }

    def compute_semantic_target_speed_mps(self) -> float:
        """Max LINEAR speed (m/s) across resolved slide joints and movable/task objects."""
        mujoco = self._mujoco
        max_v = 0.0
        if not self._target_disp_is_angular:
            max_v = self.compute_target_speed_mps()
        for j in self._target_fixture_joints:
            if j.get("jnt_type") == "slide":
                max_v = max(max_v, abs(float(self._data.qvel[int(j["vadr"])])))
        for obj in self._task_objects_info:
            vadr = obj.get("vadr")
            if vadr is not None:
                spd = float(np.linalg.norm(self._data.qvel[int(vadr) : int(vadr) + 3]))
            else:
                vel6 = np.zeros(6, dtype=np.float64)
                mujoco.mj_objectVelocity(
                    self._model, self._data, mujoco.mjtObj.mjOBJ_BODY, int(obj["body_id"]), vel6, 0
                )
                spd = float(np.linalg.norm(vel6[3:6]))
            if spd > max_v:
                max_v = spd
        return max_v

    def compute_semantic_target_angvel_radps(self) -> float:
        """Max ANGULAR speed (rad/s) across resolved hinge fixture joints."""
        max_w = 0.0
        if self._target_disp_is_angular and self._target_joint_vadr is not None:
            max_w = max(max_w, abs(float(self._data.qvel[self._target_joint_vadr])))
        for j in self._target_fixture_joints:
            if j.get("jnt_type") == "hinge":
                max_w = max(max_w, abs(float(self._data.qvel[int(j["vadr"])])))
        return max_w

    def compute_target_displacement_m(self) -> float:
        """Displacement of resolved task target from reset (joint delta or 3D object displacement)."""
        if self._target_joint_qadr is not None and self._target_joint_init_qpos is not None:
            return abs(float(self._data.qpos[self._target_joint_qadr]) - self._target_joint_init_qpos)
        max_disp = 0.0
        for obj in self._target_free_objects:
            bid = int(obj["body_id"])
            disp = float(np.linalg.norm(self._data.xpos[bid] - obj["init_pos_w"]))
            if disp > max_disp:
                max_disp = disp
        return max_disp

    def compute_semantic_target_displacement_m(self) -> float:
        """Max displacement across ALL target fixture joints and non-receptacle task objects from reset."""
        max_disp = self.compute_target_displacement_m()
        for j in self._target_fixture_joints:
            init_q = float(j.get("init_qpos", 0.0))
            disp = abs(float(self._data.qpos[int(j["qadr"])]) - init_q)
            if disp > max_disp:
                max_disp = disp
        for obj in self._task_objects_info:
            if obj["role"] == "receptacle":
                continue
            bid = int(obj["body_id"])
            disp = float(np.linalg.norm(self._data.xpos[bid] - obj["init_pos_w"]))
            if disp > max_disp:
                max_disp = disp
        return max_disp

    def compute_target_speed_mps(self) -> float:
        """Actual linear speed of resolved task target (NOT unrelated scene clutter!)."""
        mujoco = self._mujoco
        max_v = 0.0
        if self._target_joint_vadr is not None and self._target_joint_id is not None:
            if self._target_joint_type == int(mujoco.mjtJoint.mjJNT_SLIDE):
                max_v = max(max_v, abs(float(self._data.qvel[self._target_joint_vadr])))
            else:
                vel6 = np.zeros(6, dtype=np.float64)
                for bid in self._target_body_ids:
                    mujoco.mj_objectVelocity(
                        self._model, self._data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0
                    )
                    spd = float(np.linalg.norm(vel6[3:6]))
                    if spd > max_v:
                        max_v = spd
            return max_v

        for obj in self._target_free_objects:
            vadr = obj.get("vadr")
            if vadr is not None:
                v = self._data.qvel[int(vadr) : int(vadr) + 3]
                spd = float(np.linalg.norm(v))
            else:
                vel6 = np.zeros(6, dtype=np.float64)
                mujoco.mj_objectVelocity(
                    self._model,
                    self._data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(obj["body_id"]),
                    vel6,
                    0,
                )
                spd = float(np.linalg.norm(vel6[3:6]))
            if spd > max_v:
                max_v = spd
        return max_v

    def max_movable_object_speed_mps(self) -> float:
        """Backward-compatible alias returning resolved target speed (anti-throw guard)."""
        return self.compute_target_speed_mps()

    def find_held_movable_object(
        self,
        side: str,
        palm_pos_w: np.ndarray,
        palm_quat_w: np.ndarray,
        proximity_m: float = 0.04,
    ) -> dict[str, Any] | None:
        """Identify a movable freejoint object currently held by ``side`` hand (contact or <= 4 cm)."""
        if not self._movable_objects:
            return None
        hand_geoms = self._left_hand_geom_ids if side == "left" else self._right_hand_geom_ids
        d = self._data
        contacted_geoms: set[int] = set()
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in hand_geoms:
                contacted_geoms.add(g2)
            elif g2 in hand_geoms:
                contacted_geoms.add(g1)

        palm_p = np.asarray(palm_pos_w, dtype=np.float64).reshape(3)
        R_palm = quat_to_mat_wxyz(palm_quat_w)
        best: dict[str, Any] | None = None
        best_dist = float("inf")

        for obj in self._movable_objects:
            bid = int(obj["body_id"])
            obj_geoms = obj.get("geom_ids") or frozenset()
            in_contact = bool(contacted_geoms & obj_geoms)
            obj_pos = d.xpos[bid].copy()
            dist = float(np.linalg.norm(obj_pos - palm_p))
            # Also check closest geom center on this movable object
            for gid in obj_geoms:
                gd = float(np.linalg.norm(d.geom_xpos[gid] - palm_p))
                if gd < dist:
                    dist = gd
            if in_contact or dist <= float(proximity_m):
                if dist < best_dist:
                    best_dist = dist
                    rel_palm = R_palm.T @ (obj_pos - palm_p)
                    best = {
                        "body_id": bid,
                        "name": obj["name"],
                        "geom_ids": obj_geoms,
                        "init_rel_pos_palm": rel_palm,
                        "had_contact": in_contact,
                    }
        return best

    def check_held_object_dropped(
        self,
        held_info: dict[str, Any],
        side: str,
        palm_pos_w: np.ndarray,
        palm_quat_w: np.ndarray,
        slip_thresh_m: float = 0.06,
    ) -> bool:
        """Return True if a previously held movable object slipped > 6 cm from palm or dropped to floor."""
        d = self._data
        bid = int(held_info["body_id"])
        obj_geoms = held_info.get("geom_ids") or frozenset()
        palm_p = np.asarray(palm_pos_w, dtype=np.float64).reshape(3)
        R_palm = quat_to_mat_wxyz(palm_quat_w)
        cur_rel_palm = R_palm.T @ (d.xpos[bid] - palm_p)
        slip_m = float(np.linalg.norm(cur_rel_palm - held_info["init_rel_pos_palm"]))
        if slip_m > float(slip_thresh_m):
            return True

        hand_geoms = self._left_hand_geom_ids if side == "left" else self._right_hand_geom_ids
        has_hand_contact = False
        has_floor_contact = False
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for og, other_g in ((g1, g2), (g2, g1)):
                if og not in obj_geoms:
                    continue
                if other_g in hand_geoms:
                    has_hand_contact = True
                if other_g in self._floor_geom_ids:
                    has_floor_contact = True
        if has_floor_contact and not has_hand_contact:
            return True
        return False

    def check_target_visibility_los(self, width: int = 480, height: int = 360) -> dict[str, Any]:
        """Check whether resolved task target bodies/geoms are inside ``robot0_head_camera`` FOV + LOS."""
        mujoco = self._mujoco
        m = self._model
        d = self._data
        if self._is_navigation_only or (not self._target_body_ids and not self._target_geom_ids):
            return {"applicable": False, "in_fov": False, "los_clear": False, "visible_targets": []}

        # Sample ONLY resolved target geoms & target bodies (never unrelated clutter!)
        sample_points: list[tuple[str, int, np.ndarray]] = []
        for gid in sorted(self._target_geom_ids):
            bid = int(m.geom_bodyid[gid])
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            sample_points.append((gname, bid, d.geom_xpos[gid].copy()))
        for bid in sorted(self._target_body_ids):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            sample_points.append((bname, bid, d.xpos[bid].copy()))

        if not sample_points:
            return {"applicable": False, "in_fov": False, "los_clear": False, "visible_targets": []}

        cam = self.get_head_camera_state(width=width, height=height)
        fx, fy, cx, cy = camera_intrinsics(width, height, cam["fovy_deg"])
        cam_pos = cam["cam_pos_w"]
        cam_rot = cam["cam_rot_w"]
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        geomid_out = np.zeros(1, dtype=np.int32)

        in_fov_any = False
        los_any = False
        visible: list[str] = []
        for name, bid, pt_w in sample_points:
            vec_w = pt_w - cam_pos
            dist = float(np.linalg.norm(vec_w))
            if dist < 1e-4 or dist > 6.0:
                continue
            p_cam = cam_rot.T @ vec_w
            if p_cam[2] >= -0.05:  # behind camera
                continue
            z = -float(p_cam[2])
            u = fx * float(p_cam[0]) / z + cx
            v = -fy * float(p_cam[1]) / z + cy
            if not (0.0 <= u <= width - 1 and 0.0 <= v <= height - 1):
                continue
            in_fov_any = True
            ray_dir = vec_w / dist
            hit_dist = float(
                mujoco.mj_ray(
                    m,
                    d,
                    cam_pos.astype(np.float64),
                    ray_dir.astype(np.float64),
                    geomgroup,
                    1,
                    -1,
                    geomid_out,
                )
            )
            hit_gid = int(geomid_out[0])
            if hit_gid >= 0 and (
                hit_gid in self._target_geom_ids
                or int(m.geom_bodyid[hit_gid]) in self._target_body_ids
            ):
                los_any = True
                visible.append(name)
            elif hit_dist < 0.0 or hit_dist >= dist - 0.08:
                los_any = True
                visible.append(name)

        return {
            "applicable": True,
            "in_fov": in_fov_any,
            "los_clear": los_any,
            "visible_targets": visible,
        }

    def check_target_visibility(self, width: int = 480, height: int = 360) -> dict[str, Any]:
        """Alias for ``check_target_visibility_los``."""
        return self.check_target_visibility_los(width=width, height=height)

    def step_pd(
        self,
        q_des_29: np.ndarray,
        kp_29: np.ndarray,
        kd_29: np.ndarray,
        hand_left_7: np.ndarray,
        hand_right_7: np.ndarray,
        *,
        is_idle: bool = False,
    ) -> dict[str, Any]:
        """Advance one 50 Hz control step (10 x 500 Hz physics substeps) with PD targets.

        Strictly freezes physics stepping once ``step_count >= effective_max_steps`` (unless ``ignore_step_budget``).
        """
        pel_pos = self._data.xpos[self.phys_pelvis_id]
        pel_z = float(pel_pos[2])
        pel_xmat = self._data.xmat[self.phys_pelvis_id].reshape(3, 3)
        upright_cos = float(pel_xmat[2, 2])

        if (not self.ignore_step_budget) and (self.step_count >= self.effective_max_steps):
            return {
                "step_count": self.step_count,
                "sim_time_s": float(self._data.time),
                "substeps": 0,
                "torque_sat_frac": 0.0,
                "max_torque_ratio": 0.0,
                "hand_torque_sat_frac": 0.0,
                "max_hand_torque_ratio": 0.0,
                "self_collision": False,
                "self_collision_pairs": [],
                "hand_obj_contact_left": False,
                "hand_obj_contact_right": False,
                "hand_target_contact": False,
                "hand_semantic_target_contact": False,
                "contact_object_names": [],
                "object_max_speed_mps": 0.0,
                "target_speed_mps": 0.0,
                "target_disp_m": self.compute_target_displacement_m(),
                "semantic_target_disp_m": self.compute_semantic_target_displacement_m(),
                "pelvis_z": pel_z,
                "upright_cos": upright_cos,
                "task_success": self.achieved_success,
                "budget_exhausted": True,
                "step_budget_exhausted": True,
                "stepped": False,
            }

        self.controller.set_pd_targets(q_des_29, kp_29, kd_29, hand_left_7, hand_right_7)
        self.controller.reset_substep_stats()
        self.env.step(self._zero_ac)
        self.step_count += 1

        (
            body_sat_frac,
            body_max_ratio,
            hand_sat_frac,
            hand_max_ratio,
            n_sub,
        ) = self.controller.consume_substep_stats()
        self_coll, coll_pairs = self.check_self_collision()
        hand_contacts = self.check_hand_target_contact()
        sem_contacts = self.check_hand_semantic_target_contact()
        target_spd = self.compute_target_speed_mps()
        sem_spd = self.compute_semantic_target_speed_mps()
        sem_angvel = self.compute_semantic_target_angvel_radps()
        target_disp = self.compute_target_displacement_m()
        sem_disp = self.compute_semantic_target_displacement_m()

        # Update semantic tail linear & angular speed buffers (actual final 25 ticks including idle!)
        self._recent_all_target_speeds.append(float(sem_spd))
        self._recent_all_hinge_angvels.append(float(sem_angvel))
        if not is_idle:
            self._recent_active_target_speeds.append(float(sem_spd))
        for j in self._target_fixture_joints:
            jn = str(j["name"])
            q_val = float(self._data.qpos[int(j["qadr"])])
            cur_abs = abs(q_val)
            if cur_abs > self._peak_fixture_joint_qpos.get(jn, 0.0):
                self._peak_fixture_joint_qpos[jn] = cur_abs
            ex = self._fixture_joint_extrema.get(jn)
            if ex is None:
                init_q0 = float(j.get("init_qpos", q_val))
                delta0 = abs(q_val - init_q0)
                ex = {
                    "init_q": init_q0,
                    "min_q": q_val,
                    "min_q_step": self.step_count,
                    "max_q": q_val,
                    "max_q_step": self.step_count,
                    "min_abs_q": cur_abs,
                    "min_abs_step": self.step_count,
                    "max_abs_q": cur_abs,
                    "max_abs_step": self.step_count,
                    "post_min_max_abs_q": cur_abs,
                    "post_min_max_abs_step": self.step_count,
                    "peak_delta_from_init": delta0,
                    "peak_delta_step": self.step_count,
                }
                self._fixture_joint_extrema[jn] = ex
            else:
                delta_from_init = abs(q_val - float(ex["init_q"]))
                if delta_from_init > float(ex.get("peak_delta_from_init", 0.0)):
                    ex["peak_delta_from_init"] = delta_from_init
                    ex["peak_delta_step"] = self.step_count
                if q_val < ex["min_q"]:
                    ex["min_q"] = q_val
                    ex["min_q_step"] = self.step_count
                if q_val > ex["max_q"]:
                    ex["max_q"] = q_val
                    ex["max_q_step"] = self.step_count
                if cur_abs < ex["min_abs_q"]:
                    ex["min_abs_q"] = cur_abs
                    ex["min_abs_step"] = self.step_count
                    ex["post_min_max_abs_q"] = cur_abs
                    ex["post_min_max_abs_step"] = self.step_count
                elif cur_abs > ex.get("post_min_max_abs_q", cur_abs):
                    ex["post_min_max_abs_q"] = cur_abs
                    ex["post_min_max_abs_step"] = self.step_count
                if cur_abs > ex["max_abs_q"]:
                    ex["max_abs_q"] = cur_abs
                    ex["max_abs_step"] = self.step_count

        pel_pos = self._data.xpos[self.phys_pelvis_id]
        pel_z = float(pel_pos[2])
        pel_xmat = self._data.xmat[self.phys_pelvis_id].reshape(3, 3)
        upright_cos = float(pel_xmat[2, 2])

        task_success = False
        if not self.is_empty:
            try:
                task_success = bool(self.base._check_success())
            except Exception:
                task_success = False
            if task_success and (self.ignore_step_budget or self.step_count <= self.effective_max_steps):
                self.achieved_success = True
                if self.first_success_step is None:
                    self.first_success_step = self.step_count
            if task_success and self.step_count <= self.max_steps:
                self.achieved_success_at_1x = True
                if self.first_success_step_at_1x is None:
                    self.first_success_step_at_1x = self.step_count

        exhausted = (not self.ignore_step_budget) and (self.step_count >= self.effective_max_steps)
        return {
            "step_count": self.step_count,
            "sim_time_s": float(self._data.time),
            "substeps": n_sub,
            "torque_sat_frac": body_sat_frac,
            "max_torque_ratio": body_max_ratio,
            "hand_torque_sat_frac": hand_sat_frac,
            "max_hand_torque_ratio": hand_max_ratio,
            "self_collision": self_coll,
            "self_collision_pairs": coll_pairs,
            "hand_obj_contact_left": hand_contacts["left"],
            "hand_obj_contact_right": hand_contacts["right"],
            "hand_target_contact": hand_contacts["any"],
            "hand_semantic_target_contact": sem_contacts["any"],
            "contact_object_names": hand_contacts["objects"],
            "object_max_speed_mps": target_spd,
            "target_speed_mps": target_spd,
            "target_disp_m": target_disp,
            "semantic_target_disp_m": sem_disp,
            "pelvis_z": pel_z,
            "upright_cos": upright_cos,
            "task_success": task_success,
            "budget_exhausted": exhausted,
            "step_budget_exhausted": exhausted,
            "stepped": True,
        }

    def _compute_final_tail_metrics(self) -> dict[str, Any]:
        # ALWAYS use actual final 25 ticks (INCLUDING idle ticks — never mask idle instability!)
        speeds = list(self._recent_all_target_speeds)
        tail_max_spd = round(float(max(speeds)), 5) if speeds else 0.0
        final5 = speeds[-5:] if speeds else []
        tail_final5_mean = round(float(np.mean(final5)), 5) if final5 else 0.0
        tail_final_spd = round(float(speeds[-1]), 5) if speeds else 0.0

        angvels = list(self._recent_all_hinge_angvels)
        has_hinges = bool(
            self._target_disp_is_angular
            or any(j.get("jnt_type") == "hinge" for j in self._target_fixture_joints)
        )
        tail_max_angvel = round(float(max(angvels)), 5) if (angvels and has_hinges) else None
        ang_f5 = angvels[-5:] if (angvels and has_hinges) else []
        tail_final5_angvel = round(float(np.mean(ang_f5)), 5) if ang_f5 else None
        tail_final_angvel = round(float(angvels[-1]), 5) if (angvels and has_hinges) else None

        has_source_objs = any(o["role"] != "receptacle" for o in self._task_objects_info)
        tail_is_angular = bool(has_hinges and not has_source_objs)

        # Check whether any primary/source task object (or target free object) is on floor
        target_on_floor = False
        primary_objs = [o for o in self._task_objects_info if o["role"] != "receptacle"]
        if primary_objs:
            target_on_floor = any(
                self._is_object_on_floor(int(o["body_id"]), o["geom_ids"]) for o in primary_objs
            )
        elif self._target_free_objects:
            for obj in self._target_free_objects:
                bid = int(obj["body_id"])
                geoms = obj.get("geom_ids") or frozenset()
                if self._is_object_on_floor(bid, geoms):
                    target_on_floor = True
                    break

        # Receptacle uprightness (minimum upright_cos across receptacles; None if none)
        rec_cos_vals: list[float] = []
        rec_objs = [o for o in self._task_objects_info if o["role"] == "receptacle"]
        if rec_objs:
            for o in rec_objs:
                bid = int(o["body_id"])
                rec_cos_vals.append(float(self._data.xmat[bid].reshape(3, 3)[2, 2]))
        elif self._dest_body_ids:
            for bid in sorted(self._dest_body_ids):
                rec_cos_vals.append(float(self._data.xmat[bid].reshape(3, 3)[2, 2]))
        final_rec_up = round(float(min(rec_cos_vals)), 5) if rec_cos_vals else None

        final_hand_contact = bool(self.check_hand_semantic_target_contact()["any"])
        peak_jnts = {k: round(float(v), 5) for k, v in self._peak_fixture_joint_qpos.items()}
        joint_extrema: dict[str, dict[str, Any]] = {}
        for j in self._target_fixture_joints:
            jn = str(j["name"])
            final_q = float(self._data.qpos[int(j["qadr"])])
            ex = self._fixture_joint_extrema.get(jn)
            if ex is None:
                init_q = float(j.get("init_qpos", final_q))
                delta_f = abs(final_q - init_q)
                joint_extrema[jn] = {
                    "init_q": round(init_q, 5),
                    "min_q": round(min(init_q, final_q), 5),
                    "min_q_step": 0 if init_q <= final_q else self.step_count,
                    "max_q": round(max(init_q, final_q), 5),
                    "max_q_step": 0 if init_q >= final_q else self.step_count,
                    "min_abs_q": round(min(abs(init_q), abs(final_q)), 5),
                    "min_abs_step": 0 if abs(init_q) <= abs(final_q) else self.step_count,
                    "max_abs_q": round(max(abs(init_q), abs(final_q)), 5),
                    "max_abs_step": 0 if abs(init_q) >= abs(final_q) else self.step_count,
                    "peak_delta_from_init": round(delta_f, 5),
                    "peak_delta_step": 0 if delta_f <= 1e-9 else int(self.step_count),
                    "final_q": round(final_q, 5),
                    "final_step": int(self.step_count),
                }
            else:
                peak_delta = max(
                    float(ex.get("peak_delta_from_init", 0.0)),
                    abs(final_q - float(ex["init_q"])),
                )
                joint_extrema[jn] = {
                    "init_q": round(float(ex["init_q"]), 5),
                    "min_q": round(float(ex["min_q"]), 5),
                    "min_q_step": int(ex["min_q_step"]),
                    "max_q": round(float(ex["max_q"]), 5),
                    "max_q_step": int(ex["max_q_step"]),
                    "min_abs_q": round(float(ex["min_abs_q"]), 5),
                    "min_abs_step": int(ex["min_abs_step"]),
                    "max_abs_q": round(float(ex["max_abs_q"]), 5),
                    "max_abs_step": int(ex["max_abs_step"]),
                    "post_min_max_abs_q": round(float(ex.get("post_min_max_abs_q", abs(final_q))), 5),
                    "post_min_max_abs_step": int(ex.get("post_min_max_abs_step", self.step_count)),
                    "peak_delta_from_init": round(peak_delta, 5),
                    "peak_delta_step": int(ex.get("peak_delta_step", self.step_count)),
                    "final_q": round(final_q, 5),
                    "final_step": int(self.step_count),
                }
        return {
            "tail_max_target_speed_mps": tail_max_spd,
            "tail_final5_mean_speed_mps": tail_final5_mean,
            "tail_final_speed_mps": tail_final_spd,
            "tail_max_hinge_angvel_radps": tail_max_angvel,
            "tail_final5_mean_hinge_angvel_radps": tail_final5_angvel,
            "tail_final_hinge_angvel_radps": tail_final_angvel,
            "tail_is_angular": tail_is_angular,
            "final_target_on_floor": bool(target_on_floor),
            "final_receptacle_upright_cos": final_rec_up,
            "final_hand_target_contact": final_hand_contact,
            "peak_fixture_joint_qpos": peak_jnts,
            "fixture_joint_extrema": joint_extrema,
        }

    def score(self) -> dict[str, Any]:
        """Evaluate native benchmark success/genuine/upright and write ``benchmark_result.json``."""
        pel_z = float(self._data.xpos[self.phys_pelvis_id][2])
        upright_cos = float(self._data.xmat[self.phys_pelvis_id].reshape(3, 3)[2, 2])
        upright = (pel_z >= 0.45) and (upright_cos >= 0.80)

        final_success = False
        if not self.is_empty:
            try:
                final_success = bool(self.base._check_success())
            except Exception:
                final_success = False
            if final_success and (self.ignore_step_budget or self.step_count <= self.effective_max_steps):
                self.achieved_success = True
                if self.first_success_step is None:
                    self.first_success_step = self.step_count
            if final_success and self.step_count <= self.max_steps:
                self.achieved_success_at_1x = True
                if self.first_success_step_at_1x is None:
                    self.first_success_step_at_1x = self.step_count

        achieved_success = bool(self.achieved_success or final_success)
        genuine = bool(
            self.first_success_step is not None
            and self.first_success_step >= self.genuine_min_steps
        )

        result = {
            "task_id": self.task_id,
            "env": self.task_spec["env"],
            "scene_id": self.task_spec.get("scene_id"),
            "seed": self.seed,
            "episode": self.episode,
            "steps": self.step_count,
            "max_steps": self.max_steps,
            "effective_max_steps": self.effective_max_steps,
            "step_budget_multiplier": self.step_budget_multiplier,
            "genuine_min_steps": self.genuine_min_steps,
            "sim_time_s": round(float(self._data.time), 4),
            "success": bool(final_success),
            "achieved_success": achieved_success,
            "achieved_success_at_1x": bool(self.achieved_success_at_1x),
            "first_success_step_at_1x": self.first_success_step_at_1x,
            "genuine": genuine,
            "first_success_step": self.first_success_step,
            "upright": upright,
            "final_pelvis_z": round(pel_z, 4),
            "final_upright_cos": round(upright_cos, 4),
            "final_tail_metrics": self._compute_final_tail_metrics(),
        }
        (self.record_dir / "benchmark_result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        # Update final private scene targets snapshot
        (self.record_dir / "scene_targets_final.json").write_text(
            json.dumps(self._snapshot_scene_targets(), indent=2), encoding="utf-8"
        )
        return result

    def close_current_thread_renderers(self) -> None:
        """Close and remove ONLY EGL renderers created on the current thread."""
        cur_tid = threading.get_ident()
        for key in list(self._renderers.keys()):
            if isinstance(key, tuple) and len(key) >= 1 and key[0] != cur_tid:
                continue
            ren = self._renderers.pop(key, None)
            if ren is not None:
                try:
                    ren.close()
                except Exception:
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.close_current_thread_renderers()
        try:
            self.env.close()
        except Exception:
            pass
