"""Task-agnostic semantic physics evaluator and independent blind VLM judge.

Strictly lightweight top-level imports (stdlib + numpy + PIL) so both Python 3.12
and Python 3.11 runtimes can import cleanly without MuJoCo / robosuite / robocasa.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from harness.env_adapter import classify_task_object_roles, extract_fixture_prefix
from s0_data.agent_synth.online import quat_to_mat_wxyz

JUDGE_SCHEMA_VERSION: str = "v3"


def compute_judge_cache_fingerprint(
    task_prompt: str,
    montage_path: str | Path | None,
    *,
    model: str,
    reasoning_effort: str,
    schema_version: str = JUDGE_SCHEMA_VERSION,
) -> tuple[str, str]:
    """Compute deterministic ``(cache_fingerprint, montage_sha256)`` for blind VLM judge caching."""
    montage_sha256 = ""
    if montage_path is not None:
        mp = Path(montage_path)
        if mp.is_file() and mp.stat().st_size > 0:
            montage_sha256 = hashlib.sha256(mp.read_bytes()).hexdigest()
    payload = json.dumps(
        {
            "task_prompt": str(task_prompt or "").strip(),
            "montage_sha256": montage_sha256,
            "model": str(model or ""),
            "reasoning_effort": str(reasoning_effort or ""),
            "schema_version": str(schema_version or JUDGE_SCHEMA_VERSION),
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), montage_sha256

_MANIP_VERB_RE = re.compile(
    r"\b(open|close|lift|pick|put|place|take|pack|stand|pull|move|drop|swap|remove|add)\b",
    re.IGNORECASE,
)
_OPEN_VERB_RE = re.compile(r"\b(open|remove\s+the\s+\w*\s*lid)\b", re.IGNORECASE)
_CLOSE_VERB_RE = re.compile(r"\b(close|put\s+the\s+lid\s+back)\b", re.IGNORECASE)
_PLACE_VERB_RE = re.compile(
    r"\b(put|place|pack|drop|add|swap|move\s+.*?\s+(?:to|onto|into|in|on))\b",
    re.IGNORECASE,
)
_TAKE_OUT_RE = re.compile(r"\b(take\s+out|take\s+the)\b", re.IGNORECASE)
_LIFT_VERB_RE = re.compile(r"\b(lift|pick\s+up)\b", re.IGNORECASE)
_UPRIGHT_RE = re.compile(r"\b(upright|stand\s+.*?\s+upright)\b", re.IGNORECASE)
_FLOOR_TARGET_RE = re.compile(
    r"\b(?:(?:place|put|set|drop)\s+.*?\s+on(?:to)?\s+the\s+(?:floor|ground)|floor\s+box)\b",
    re.IGNORECASE,
)
_EXPLICIT_HEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m|meter|meters)\b", re.IGNORECASE)


def _extract_prompt(
    episode_meta: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    scene_targets_init: dict[str, Any] | None,
    fallback_prompt: str = "",
    native_manifest: dict[str, Any] | None = None,
) -> str:
    for src in (episode_meta or {}, bench or {}, native_manifest or {}, scene_targets_init or {}):
        for k in ("task_prompt", "prompt"):
            val = src.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return str(fallback_prompt or "").strip()


def _upright_cos_from_quat(quat_wxyz: Any) -> float | None:
    if not isinstance(quat_wxyz, (list, tuple, np.ndarray)) or len(quat_wxyz) != 4:
        return None
    try:
        R = quat_to_mat_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
        return float(R[2, 2])
    except Exception:
        return None


def infer_task_family(
    prompt: str,
    scene_targets_init: dict[str, Any] | None = None,
    scene_targets_final: dict[str, Any] | None = None,
) -> str:
    """Infer coarse semantic task family ONLY from ``prompt`` and ``scene_targets``."""
    st = scene_targets_init or scene_targets_final or {}
    p = str(prompt or "").strip().lower()

    if st.get("is_navigation_only") is True:
        return "navigation"
    if p and not _MANIP_VERB_RE.search(p):
        if "approach" in p or "walk" in p or "navigate" in p or "freely" in p:
            return "navigation"

    if _UPRIGHT_RE.search(p):
        return "upright"

    has_open = bool(_OPEN_VERB_RE.search(p))
    has_close = bool(_CLOSE_VERB_RE.search(p))
    has_place = bool(_PLACE_VERB_RE.search(p))
    has_take = bool(_TAKE_OUT_RE.search(p))
    has_lift = bool(_LIFT_VERB_RE.search(p))
    has_joint = bool(st.get("target_joint") or (st.get("target_fixture_joints") or {}))
    task_objs = st.get("task_objects") or {}
    has_objs = len(task_objs) > 0 or len(st.get("target_body_names") or []) > 0

    # Hybrid articulation + manipulation (open+close, or articulation + object take/place/move)
    if has_open and has_close:
        return "hybrid_articulation_manip"
    if (has_open or has_close) and (has_place or has_take):
        return "hybrid_articulation_manip"
    if has_joint and len(task_objs) > 0 and (has_place or has_take or has_lift):
        return "hybrid_articulation_manip"

    if has_open:
        return "articulation_open"
    if has_close:
        return "articulation_close"

    # Lift vs place_in_receptacle
    if has_place:
        return "place_in_receptacle"
    if has_lift:
        return "lift"

    # Pull chair / generic displacement or receptacle placement
    if "pull" in p and not has_joint:
        return "place_in_receptacle"
    if has_joint:
        return "articulation_open"
    if has_objs and (st.get("dest_body_names") or any(
        isinstance(v, dict) and v.get("role") == "receptacle" for v in task_objs.values()
    )):
        return "place_in_receptacle"
    if has_objs:
        return "lift"
    return "navigation"


def _resolve_fixture_joints_state(
    st_init: dict[str, Any] | None,
    st_final: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    npz_data: dict[str, np.ndarray] | None,
) -> dict[str, dict[str, Any]]:
    """Build per-joint ``{init, final, peak, range, stroke, jnt_type}`` for target fixture joints.

    Works on BOTH new episodes (with ``target_fixture_joints`` and ``peak_fixture_joint_qpos``)
    and legacy dev episodes (inferring siblings via shared fixture prefix in ``articulated_joints``).
    """
    init_d = st_init or {}
    final_d = st_final or {}
    tail = (bench or {}).get("final_tail_metrics") or {}
    peak_map = tail.get("peak_fixture_joint_qpos") or {}
    extrema_map = tail.get("fixture_joint_extrema") or {}
    ranges_map = init_d.get("articulated_joint_ranges") or final_d.get("articulated_joint_ranges") or {}

    tfj_init = init_d.get("target_fixture_joints") or {}
    tfj_final = final_d.get("target_fixture_joints") or {}
    art_init = init_d.get("articulated_joints") or {}
    art_final = final_d.get("articulated_joints") or {}

    target_joint = init_d.get("target_joint") or final_d.get("target_joint")
    is_angular_default = bool(init_d.get("target_disp_is_angular", False))

    joint_names: list[str] = []
    if tfj_init or tfj_final:
        joint_names = sorted(set(tfj_init.keys()) | set(tfj_final.keys()))
    elif isinstance(target_joint, str) and target_joint.strip():
        tj = target_joint.strip()
        pref = extract_fixture_prefix(tj)
        all_art_keys = sorted(set(art_init.keys()) | set(art_final.keys()))
        matched = [
            k for k in all_art_keys if k == tj or (pref and extract_fixture_prefix(k) == pref)
        ]
        joint_names = matched if matched else [tj]

    max_disp_npz = 0.0
    if npz_data and "target_disp_m" in npz_data and npz_data["target_disp_m"].size > 0:
        max_disp_npz = float(np.max(npz_data["target_disp_m"]))

    out: dict[str, dict[str, Any]] = {}
    for jn in joint_names:
        info_i = tfj_init.get(jn) if isinstance(tfj_init.get(jn), dict) else {}
        info_f = tfj_final.get(jn) if isinstance(tfj_final.get(jn), dict) else {}
        rng_info = ranges_map.get(jn) if isinstance(ranges_map.get(jn), dict) else {}

        init_q = float(info_i.get("qpos", art_init.get(jn, 0.0)))
        final_q = float(info_f.get("qpos", art_final.get(jn, init_q)))

        jrange = info_i.get("range") or info_f.get("range") or rng_info.get("range")
        stroke: float | None = None
        if isinstance(jrange, (list, tuple)) and len(jrange) == 2:
            span = abs(float(jrange[1]) - float(jrange[0]))
            if span > 1e-4:
                stroke = span

        jtype = str(
            info_i.get("jnt_type")
            or info_f.get("jnt_type")
            or rng_info.get("jnt_type")
            or ("hinge" if is_angular_default else "slide")
        ).lower()
        if jtype not in ("hinge", "slide"):
            jtype = "hinge" if is_angular_default else "slide"

        ex_info = extrema_map.get(jn) if isinstance(extrema_map.get(jn), dict) else None
        if jn in peak_map:
            peak_abs = float(peak_map[jn])
        else:
            peak_abs = max(abs(init_q), abs(final_q))
            if jn == target_joint and max_disp_npz > 0.0:
                peak_abs = max(peak_abs, abs(init_q) + max_disp_npz)
        if ex_info is not None:
            for ek in ("min_q", "max_q", "max_abs_q", "final_q", "init_q"):
                if ek in ex_info and ex_info[ek] is not None:
                    try:
                        peak_abs = max(peak_abs, abs(float(ex_info[ek])))
                    except Exception:
                        pass

        peak_delta_from_init: float | None = None
        if ex_info is not None and ex_info.get("peak_delta_from_init") is not None:
            try:
                peak_delta_from_init = abs(float(ex_info["peak_delta_from_init"]))
            except Exception:
                peak_delta_from_init = None
        if (
            peak_delta_from_init is None
            and ex_info is not None
            and (
                ("min_q" in ex_info and ex_info["min_q"] is not None)
                or ("max_q" in ex_info and ex_info["max_q"] is not None)
            )
        ):
            delta_cands = [abs(final_q - init_q)]
            for ek in ("min_q", "max_q", "final_q"):
                if ek in ex_info and ex_info[ek] is not None:
                    try:
                        delta_cands.append(abs(float(ex_info[ek]) - init_q))
                    except Exception:
                        pass
            peak_delta_from_init = max(delta_cands)
        if peak_delta_from_init is None:
            peak_delta_from_init = max(abs(final_q - init_q), abs(peak_abs - abs(init_q)))
        peak_delta_from_init = max(float(peak_delta_from_init), abs(final_q - init_q))

        closed_qpos: float | None = None
        open_qpos: float | None = None
        for src_d in (info_i, info_f, rng_info):
            if closed_qpos is None and src_d.get("closed_qpos") is not None:
                try:
                    v_c = float(src_d["closed_qpos"])
                    if math.isfinite(v_c):
                        closed_qpos = v_c
                except (TypeError, ValueError):
                    pass
            if open_qpos is None and src_d.get("open_qpos") is not None:
                try:
                    v_o = float(src_d["open_qpos"])
                    if math.isfinite(v_o):
                        open_qpos = v_o
                except (TypeError, ValueError):
                    pass
        if (
            closed_qpos is not None
            and open_qpos is not None
            and abs(open_qpos - closed_qpos) > 1e-4
        ):
            if stroke is None:
                stroke = abs(open_qpos - closed_qpos)
        else:
            closed_qpos = None
            open_qpos = None

        out[jn] = {
            "init_q": init_q,
            "final_q": final_q,
            "peak_abs": peak_abs,
            "peak_delta_from_init": peak_delta_from_init,
            "range": jrange,
            "stroke": stroke,
            "jnt_type": jtype,
            "closed_qpos": closed_qpos,
            "open_qpos": open_qpos,
            "extrema": ex_info,
        }
    return out


def _as_vec3(val: Any) -> np.ndarray | None:
    if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 3:
        arr = np.asarray(val, dtype=np.float64)
        if np.all(np.isfinite(arr)):
            return arr
    return None


def _resolve_dest_regions(
    st_init: dict[str, Any] | None,
    st_final: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    raw = (st_final or {}).get("dest_regions")
    if not isinstance(raw, list) or not raw:
        raw = (st_init or {}).get("dest_regions")
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        bmin = _as_vec3(item.get("bbox_min_w"))
        bmax = _as_vec3(item.get("bbox_max_w"))
        if bmin is None or bmax is None:
            continue
        out.append(
            {
                "name": str(item.get("name") or "dest"),
                "kind": str(item.get("kind") or "region"),
                "bbox_min": np.minimum(bmin, bmax),
                "bbox_max": np.maximum(bmin, bmax),
            }
        )
    return out


def _resolve_objects_state(
    st_init: dict[str, Any] | None,
    st_final: dict[str, Any] | None,
    prompt: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(source_objects, receptacle_objects)`` with init/final world poses, AABBs & flags."""
    init_d = st_init or {}
    final_d = st_final or {}
    sources: list[dict[str, Any]] = []
    receptacles: list[dict[str, Any]] = []

    to_init = init_d.get("task_objects") or {}
    to_final = final_d.get("task_objects") or {}
    if isinstance(to_init, dict) and (to_init or to_final):
        all_names = sorted(set(to_init.keys()) | set(to_final.keys()))
        # If no object was explicitly tagged as receptacle, disambiguate support/destination roles via prompt/name
        has_explicit_rec = any(
            str((to_final.get(n) or to_init.get(n) or {}).get("role") or "") == "receptacle"
            for n in all_names
        )
        inferred_dests: set[str] = set()
        if not has_explicit_rec and len(all_names) >= 2:
            _pkeys, dkeys = classify_task_object_roles(all_names, prompt)
            inferred_dests = set(dkeys)

        for name in all_names:
            oi = to_init.get(name) or {}
            of = to_final.get(name) or oi
            role = str(of.get("role") or oi.get("role") or "object")
            if name in inferred_dests:
                role = "receptacle"
            pi = oi.get("pos_w")
            pf = of.get("pos_w")
            if not (isinstance(pi, (list, tuple)) and len(pi) == 3 and isinstance(pf, (list, tuple)) and len(pf) == 3):
                continue
            qi = oi.get("quat_wxyz")
            qf = of.get("quat_wxyz")
            up_i = oi.get("upright_cos")
            if up_i is None:
                up_i = _upright_cos_from_quat(qi)
            up_f = of.get("upright_cos")
            if up_f is None:
                up_f = _upright_cos_from_quat(qf)
            ibmin = _as_vec3(oi.get("bbox_min_w"))
            ibmax = _as_vec3(oi.get("bbox_max_w"))
            fbmin = _as_vec3(of.get("bbox_min_w"))
            fbmax = _as_vec3(of.get("bbox_max_w"))
            if fbmin is None and ibmin is not None:
                fbmin = ibmin
            if fbmax is None and ibmax is not None:
                fbmax = ibmax
            entry = {
                "name": name,
                "role": role,
                "body_name": str(of.get("body_name") or oi.get("body_name") or name),
                "init_pos": np.asarray(pi, dtype=np.float64),
                "final_pos": np.asarray(pf, dtype=np.float64),
                "init_bbox_min": ibmin,
                "init_bbox_max": ibmax,
                "final_bbox_min": fbmin,
                "final_bbox_max": fbmax,
                "init_upright_cos": None if up_i is None else float(up_i),
                "final_upright_cos": None if up_f is None else float(up_f),
                "init_on_floor": bool(oi.get("on_floor", float(pi[2]) < 0.10)),
                "final_on_floor": bool(of.get("on_floor", float(pf[2]) < 0.10)),
            }
            if role == "receptacle":
                receptacles.append(entry)
            else:
                sources.append(entry)
        return sources, receptacles

    # Legacy fallback: match target_body_names & dest_body_names inside movable_objects
    mov_i = init_d.get("movable_objects") or {}
    mov_f = final_d.get("movable_objects") or {}
    target_names = list(init_d.get("target_body_names") or final_d.get("target_body_names") or [])
    dest_names = list(init_d.get("dest_body_names") or final_d.get("dest_body_names") or [])

    def _pack_legacy(bname: str, role: str) -> dict[str, Any] | None:
        oi = mov_i.get(bname)
        of = mov_f.get(bname) or oi
        if not (isinstance(oi, dict) and isinstance(of, dict)):
            return None
        pi = oi.get("pos_w")
        pf = of.get("pos_w")
        if not (isinstance(pi, (list, tuple)) and len(pi) == 3 and isinstance(pf, (list, tuple)) and len(pf) == 3):
            return None
        init_z = float(pi[2])
        final_z = float(pf[2])
        return {
            "name": bname,
            "role": role,
            "body_name": bname,
            "init_pos": np.asarray(pi, dtype=np.float64),
            "final_pos": np.asarray(pf, dtype=np.float64),
            "init_bbox_min": None,
            "init_bbox_max": None,
            "final_bbox_min": None,
            "final_bbox_max": None,
            "init_upright_cos": _upright_cos_from_quat(oi.get("quat_wxyz")),
            "final_upright_cos": _upright_cos_from_quat(of.get("quat_wxyz")),
            "init_on_floor": init_z < 0.10,
            "final_on_floor": (final_z < 0.10) or (init_z >= 0.35 and final_z < 0.16),
        }

    for bn in target_names:
        e = _pack_legacy(bn, "source")
        if e is not None:
            sources.append(e)
    for bn in dest_names:
        e = _pack_legacy(bn, "receptacle")
        if e is not None:
            receptacles.append(e)
    return sources, receptacles


def _joint_open_threshold(jinfo: dict[str, Any]) -> float:
    is_slide = jinfo["jnt_type"] == "slide"
    stroke = jinfo.get("stroke")
    if stroke is not None and stroke > 1e-4:
        floor_min = 0.03 if is_slide else math.radians(10.0)
        return max(0.30 * float(stroke), floor_min)
    return 0.08 if is_slide else math.radians(25.0)


def _joint_close_threshold(jinfo: dict[str, Any]) -> float:
    is_slide = jinfo["jnt_type"] == "slide"
    stroke = jinfo.get("stroke")
    if stroke is not None and stroke > 1e-4:
        return 0.20 * float(stroke)
    return 0.03 if is_slide else math.radians(12.0)


def _signed_open_distance(q: float, closed_qpos: float, open_qpos: float) -> float:
    sign = 1.0 if (open_qpos - closed_qpos) > 0.0 else -1.0
    return float((q - closed_qpos) * sign)


def _peak_open_distance_from_metadata(ji: dict[str, Any], closed_qpos: float, open_qpos: float) -> float:
    init_q = float(ji["init_q"])
    final_q = float(ji["final_q"])
    cands = [
        _signed_open_distance(init_q, closed_qpos, open_qpos),
        _signed_open_distance(final_q, closed_qpos, open_qpos),
    ]
    ex = ji.get("extrema")
    if isinstance(ex, dict):
        for ek in ("min_q", "max_q", "final_q", "init_q"):
            if ex.get(ek) is not None:
                try:
                    cands.append(_signed_open_distance(float(ex[ek]), closed_qpos, open_qpos))
                except (TypeError, ValueError):
                    pass
    return max(cands)


def _check_any_joint_opened(joints: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    best_name: str | None = None
    best_ratio = 0.0
    per_joint: dict[str, Any] = {}
    any_ok = False
    for jn, ji in joints.items():
        init_q = float(ji["init_q"])
        final_q = float(ji["final_q"])
        closed_qpos = ji.get("closed_qpos")
        open_qpos = ji.get("open_qpos")
        has_meta_dir = (
            closed_qpos is not None
            and open_qpos is not None
            and abs(float(open_qpos) - float(closed_qpos)) > 1e-4
        )
        if has_meta_dir:
            cq, oq = float(closed_qpos), float(open_qpos)
            thresh = _joint_open_threshold({**ji, "stroke": abs(oq - cq)})
            d_init = _signed_open_distance(init_q, cq, oq)
            d_final = _signed_open_distance(final_q, cq, oq)
            d_peak = _peak_open_distance_from_metadata(ji, cq, oq)
            opened_enough = (d_final >= thresh) and ((d_final - d_init) >= 0.25 * thresh)
            no_rebound = (d_peak <= 1e-6) or (d_final >= 0.80 * d_peak)
            ok = bool(opened_enough and no_rebound)
            ratio = d_final / max(thresh, 1e-6)
            per_joint[jn] = {
                "jnt_type": ji["jnt_type"],
                "init_q": round(init_q, 4),
                "final_q": round(final_q, 4),
                "closed_qpos": round(cq, 4),
                "open_qpos": round(oq, 4),
                "open_dist_init": round(d_init, 4),
                "open_dist_final": round(d_final, 4),
                "open_dist_peak": round(d_peak, 4),
                "threshold": round(thresh, 4),
                "no_rebound": no_rebound,
                "opened_ok": ok,
            }
        else:
            # Strict conventional directionality (closed_qpos == 0.0) when fixture metadata is absent
            thresh = _joint_open_threshold(ji)
            init_abs = abs(init_q)
            final_abs = abs(final_q)
            peak_abs = max(float(ji["peak_abs"]), final_abs)
            opened_enough = (final_abs >= thresh) and ((final_abs - init_abs) >= 0.25 * thresh)
            no_rebound = (peak_abs <= 1e-6) or (final_abs >= 0.80 * peak_abs)
            ok = bool(opened_enough and no_rebound)
            ratio = final_abs / max(thresh, 1e-6)
            per_joint[jn] = {
                "jnt_type": ji["jnt_type"],
                "init_q": round(init_q, 4),
                "final_q": round(final_q, 4),
                "peak_abs": round(peak_abs, 4),
                "threshold": round(thresh, 4),
                "no_rebound": no_rebound,
                "opened_ok": ok,
            }
        if ratio > best_ratio:
            best_ratio = ratio
            best_name = jn
        if ok:
            any_ok = True
    return any_ok, {"best_joint": best_name, "joints": per_joint}


def _check_any_joint_closed(joints: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    per_joint: dict[str, Any] = {}
    any_ok = False
    for jn, ji in joints.items():
        init_q = float(ji["init_q"])
        final_q = float(ji["final_q"])
        closed_qpos = ji.get("closed_qpos")
        open_qpos = ji.get("open_qpos")
        has_meta_dir = (
            closed_qpos is not None
            and open_qpos is not None
            and abs(float(open_qpos) - float(closed_qpos)) > 1e-4
        )
        if has_meta_dir:
            cq, oq = float(closed_qpos), float(open_qpos)
            close_thresh = _joint_close_threshold({**ji, "stroke": abs(oq - cq)})
            d_init = _signed_open_distance(init_q, cq, oq)
            d_final = _signed_open_distance(final_q, cq, oq)
            moved_toward = (d_init - d_final) >= 0.30 * max(d_init, 1e-4)
            ended_closed = abs(final_q - cq) <= close_thresh
            ok = bool((d_init > close_thresh * 0.5) and moved_toward and ended_closed)
            per_joint[jn] = {
                "jnt_type": ji["jnt_type"],
                "init_q": round(init_q, 4),
                "final_q": round(final_q, 4),
                "closed_qpos": round(cq, 4),
                "open_qpos": round(oq, 4),
                "open_dist_init": round(d_init, 4),
                "open_dist_final": round(d_final, 4),
                "close_threshold": round(close_thresh, 4),
                "moved_toward": moved_toward,
                "ended_closed": ended_closed,
                "closed_ok": ok,
            }
        else:
            # Strict conventional directionality (closed_qpos == 0.0) when fixture metadata is absent
            close_thresh = _joint_close_threshold(ji)
            init_abs = abs(init_q)
            final_abs = abs(final_q)
            moved_toward = (init_abs - final_abs) >= 0.30 * max(init_abs, 1e-4)
            ended_closed = final_abs <= close_thresh
            ok = bool((init_abs > close_thresh * 0.5) and moved_toward and ended_closed)
            per_joint[jn] = {
                "jnt_type": ji["jnt_type"],
                "init_q": round(init_q, 4),
                "final_q": round(final_q, 4),
                "close_threshold": round(close_thresh, 4),
                "moved_toward": moved_toward,
                "ended_closed": ended_closed,
                "closed_ok": ok,
            }
        if ok:
            any_ok = True
    return any_ok, {"joints": per_joint}


def _extract_joint_abs_extrema(ji: dict[str, Any]) -> dict[str, Any]:
    """Derive sign-aware open/close absolute extrema and step indices from ``fixture_joint_extrema``."""
    init_q = float(ji["init_q"])
    final_q = float(ji["final_q"])
    peak_abs = max(float(ji["peak_abs"]), abs(final_q))
    ex = ji.get("extrema")
    if not isinstance(ex, dict):
        return {
            "has_extrema": False,
            "min_abs": min(abs(init_q), abs(final_q)),
            "min_abs_step": 0 if abs(init_q) <= abs(final_q) else 1,
            "max_abs": peak_abs,
            "max_abs_step": 0 if abs(init_q) >= peak_abs else 1,
            "final_abs": abs(final_q),
            "final_step": 1,
        }

    final_step = int(ex.get("final_step", 0))
    if "min_abs_q" in ex and "max_abs_q" in ex and "min_abs_step" in ex and "max_abs_step" in ex:
        final_abs = abs(float(ex.get("final_q", final_q)))
        return {
            "has_extrema": True,
            "min_abs": abs(float(ex["min_abs_q"])),
            "min_abs_step": int(ex["min_abs_step"]),
            "max_abs": abs(float(ex["max_abs_q"])),
            "max_abs_step": int(ex["max_abs_step"]),
            "post_min_max_abs": abs(float(ex.get("post_min_max_abs_q", final_abs))),
            "post_min_max_step": int(ex.get("post_min_max_abs_step", final_step)),
            "final_abs": final_abs,
            "final_step": final_step,
        }

    min_q = float(ex.get("min_q", min(init_q, final_q)))
    max_q = float(ex.get("max_q", max(init_q, final_q)))
    min_q_step = int(ex.get("min_q_step", 0))
    max_q_step = int(ex.get("max_q_step", 0))
    if abs(min_q) > abs(max_q):
        # Negative-opening joint (e.g. range [-1.57, 0.0]): min_q is most open, max_q is closest to 0
        max_abs = abs(min_q)
        max_abs_step = min_q_step
        min_abs = 0.0 if (min_q <= 0.0 <= max_q) else abs(max_q)
        min_abs_step = max_q_step
    else:
        max_abs = abs(max_q)
        max_abs_step = max_q_step
        min_abs = 0.0 if (min_q <= 0.0 <= max_q) else abs(min_q)
        min_abs_step = min_q_step
    return {
        "has_extrema": True,
        "min_abs": float(min_abs),
        "min_abs_step": int(min_abs_step),
        "max_abs": float(max_abs),
        "max_abs_step": int(max_abs_step),
        "final_abs": abs(float(ex.get("final_q", final_q))),
        "final_step": final_step,
    }


def _check_any_joint_open_then_close(joints: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    any_ok = False
    pj: dict[str, Any] = {}
    for jn, ji in joints.items():
        o_th = _joint_open_threshold(ji)
        c_th = _joint_close_threshold(ji)
        ex = _extract_joint_abs_extrema(ji)
        if ex["has_extrema"]:
            opened_before_end = (ex["max_abs"] >= o_th) and (ex["max_abs_step"] < ex["final_step"])
            ended_closed = ex["final_abs"] <= c_th
            ok = bool(opened_before_end and ended_closed)
        else:
            opened_before_end = float(ji["peak_abs"]) >= o_th
            ended_closed = abs(ji["final_q"]) <= c_th
            ok = bool(opened_before_end and ended_closed)
        pj[jn] = {
            "jnt_type": ji["jnt_type"],
            "init_q": round(float(ji["init_q"]), 4),
            "final_q": round(float(ji["final_q"]), 4),
            "max_abs": round(float(ex["max_abs"]), 4),
            "max_abs_step": int(ex["max_abs_step"]),
            "final_step": int(ex["final_step"]),
            "open_thresh": round(o_th, 4),
            "close_thresh": round(c_th, 4),
            "has_extrema": bool(ex["has_extrema"]),
            "open_then_close_ok": ok,
        }
        if ok:
            any_ok = True
    return any_ok, {"mode": "open_then_close", "joints": pj}


def _check_any_joint_close_then_open(joints: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    any_ok = False
    pj: dict[str, Any] = {}
    for jn, ji in joints.items():
        o_th = _joint_open_threshold(ji)
        c_th = _joint_close_threshold(ji)
        ex = _extract_joint_abs_extrema(ji)
        if ex["has_extrema"]:
            closed_first = (ex["min_abs"] <= c_th) and (ex["min_abs_step"] < ex["final_step"])
            post_peak = max(
                float(ex["final_abs"]),
                float(ex.get("post_min_max_abs", ex["final_abs"])),
            )
            ended_open = (ex["final_abs"] >= o_th) and (
                post_peak <= 1e-6 or ex["final_abs"] >= 0.80 * post_peak
            )
            ok = bool(closed_first and ended_open)
        else:
            # Fail-closed without temporal extrema unless joint started closed and opened
            started_closed = abs(float(ji["init_q"])) <= c_th
            ended_open = abs(float(ji["final_q"])) >= o_th
            ok = bool(started_closed and ended_open)
        pj[jn] = {
            "jnt_type": ji["jnt_type"],
            "init_q": round(float(ji["init_q"]), 4),
            "final_q": round(float(ji["final_q"]), 4),
            "min_abs": round(float(ex["min_abs"]), 4),
            "min_abs_step": int(ex["min_abs_step"]),
            "max_abs": round(float(ex["max_abs"]), 4),
            "max_abs_step": int(ex["max_abs_step"]),
            "final_step": int(ex["final_step"]),
            "open_thresh": round(o_th, 4),
            "close_thresh": round(c_th, 4),
            "has_extrema": bool(ex["has_extrema"]),
            "close_then_open_ok": ok,
        }
        if ok:
            any_ok = True
    return any_ok, {"mode": "close_then_open", "joints": pj}


def _check_objects_placed_in_destinations(
    sources: list[dict[str, Any]],
    receptacles: list[dict[str, Any]],
    dest_regions: list[dict[str, Any]],
    *,
    floor_ok: bool,
    receptacle_upright_ok: bool,
    min_disp_m: float = 0.04,
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify every source object moved and ended cleanly inside a receptacle or dest region (XY + Z)."""
    per_obj: list[dict[str, Any]] = []
    all_ok = True

    def _eval_bbox_match(
        pos: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
        *,
        xy_margin: float = 0.04,
        z_lo_margin: float = 0.02,
        z_hi_margin: float = 0.20,
    ) -> tuple[bool, bool, float]:
        ctr_xy = 0.5 * (bmin[:2] + bmax[:2])
        xy_dist = float(np.linalg.norm(pos[:2] - ctr_xy))
        in_xy = bool(
            (float(bmin[0]) - xy_margin) <= float(pos[0]) <= (float(bmax[0]) + xy_margin)
            and (float(bmin[1]) - xy_margin) <= float(pos[1]) <= (float(bmax[1]) + xy_margin)
        )
        in_z = bool((float(bmin[2]) - z_lo_margin) <= float(pos[2]) <= (float(bmax[2]) + z_hi_margin))
        strict_xy = (
            float(bmin[0]) <= float(pos[0]) <= float(bmax[0])
            and float(bmin[1]) <= float(pos[1]) <= float(bmax[1])
        )
        return bool(in_xy and in_z), bool(strict_xy and in_z), xy_dist

    for src in sources:
        p_init = src["init_pos"]
        p_final = src["final_pos"]
        disp_m = float(np.linalg.norm(p_final - p_init))

        matched_dest_name: str | None = None
        best_xy = float("inf")
        in_any_dest = False
        strictly_in_dest = False
        started_strictly_inside = False
        dest_up_ok = True

        # Check movable/static receptacle objects
        for rec in receptacles:
            rec_up = (
                True
                if rec["final_upright_cos"] is None
                else float(rec["final_upright_cos"]) >= 0.85
            )
            if rec.get("final_bbox_min") is not None and rec.get("final_bbox_max") is not None:
                in_d, strict_d, xy_d = _eval_bbox_match(
                    p_final, rec["final_bbox_min"], rec["final_bbox_max"]
                )
                ibmin = rec.get("init_bbox_min")
                ibmax = rec.get("init_bbox_max")
                if ibmin is not None and ibmax is not None:
                    _, init_strict, _ = _eval_bbox_match(p_init, ibmin, ibmax)
                else:
                    _, init_strict, _ = _eval_bbox_match(
                        p_init, rec["final_bbox_min"], rec["final_bbox_max"]
                    )
            else:
                xy_d = float(np.linalg.norm(p_final[:2] - rec["final_pos"][:2]))
                in_xy = xy_d <= 0.14
                in_z = (float(rec["final_pos"][2]) - 0.08) <= float(p_final[2]) <= (
                    float(rec["final_pos"][2]) + 0.22
                )
                in_d = bool(in_xy and in_z)
                strict_d = bool((xy_d <= 0.08) and in_z)
                init_xy_d = float(np.linalg.norm(p_init[:2] - rec["init_pos"][:2]))
                init_z_ok = (float(rec["init_pos"][2]) - 0.08) <= float(p_init[2]) <= (
                    float(rec["init_pos"][2]) + 0.22
                )
                init_strict = bool((init_xy_d <= 0.08) and init_z_ok)

            if xy_d < best_xy:
                best_xy = xy_d
                matched_dest_name = rec["name"]
                dest_up_ok = rec_up
            if in_d and rec_up:
                in_any_dest = True
                matched_dest_name = rec["name"]
                best_xy = xy_d
                dest_up_ok = rec_up
                if strict_d:
                    strictly_in_dest = True
            if init_strict:
                started_strictly_inside = True

        # Check fixture/region destination AABBs (sink, stove, trash_can, desk, drawer, cabinet)
        for reg in dest_regions:
            in_d, strict_d, xy_d = _eval_bbox_match(p_final, reg["bbox_min"], reg["bbox_max"])
            _, init_strict, _ = _eval_bbox_match(p_init, reg["bbox_min"], reg["bbox_max"])
            if init_strict:
                started_strictly_inside = True
            if xy_d < best_xy and not in_any_dest:
                best_xy = xy_d
                matched_dest_name = reg["name"]
            if in_d:
                in_any_dest = True
                matched_dest_name = reg["name"]
                best_xy = min(best_xy, xy_d)
                if strict_d:
                    strictly_in_dest = True

        moved_ok = bool(
            (disp_m >= float(min_disp_m))
            or (disp_m >= 0.02 and strictly_in_dest and (not started_strictly_inside))
        )
        placed_ok = bool(moved_ok and in_any_dest and floor_ok and dest_up_ok and receptacle_upright_ok)
        per_obj.append(
            {
                "object": src["name"],
                "destination": matched_dest_name,
                "disp_m": round(disp_m, 4),
                "xy_dist_m": None if not math.isfinite(best_xy) else round(best_xy, 4),
                "moved_ok": moved_ok,
                "in_destination": in_any_dest,
                "receptacle_upright_ok": dest_up_ok,
                "placed_ok": placed_ok,
            }
        )
        if not placed_ok:
            all_ok = False
    return bool(all_ok and receptacle_upright_ok and floor_ok), per_obj


def _compute_tail_stability(
    bench: dict[str, Any] | None,
    npz_data: dict[str, np.ndarray] | None,
    scene_targets_init: dict[str, Any] | None,
    family: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate final 0.5 s stability over the ACTUAL final 25 ticks (INCLUDING idle ticks!)."""
    tail = (bench or {}).get("final_tail_metrics") or {}
    bench_max = (
        float(tail["tail_max_target_speed_mps"])
        if tail.get("tail_max_target_speed_mps") is not None
        else None
    )
    bench_f5 = (
        float(tail["tail_final5_mean_speed_mps"])
        if tail.get("tail_final5_mean_speed_mps") is not None
        else bench_max
    )

    npz_max: float | None = None
    npz_f5: float | None = None
    npz_tail25: np.ndarray | None = None
    if npz_data:
        spd = npz_data.get("target_speed_mps")
        if spd is None or spd.size == 0:
            spd = npz_data.get("object_max_speed_mps")
        if spd is not None and spd.size > 0:
            # ALWAYS use ACTUAL final 25 ticks (INCLUDING idle ticks — never filter out is_idle!)
            npz_tail25 = np.asarray(spd[-25:], dtype=np.float64)
            npz_max = float(np.max(npz_tail25))
            npz_f5 = float(np.mean(npz_tail25[-5:]))

    tail_max_speed = max(
        0.0 if bench_max is None else bench_max,
        0.0 if npz_max is None else npz_max,
    )
    tail_final5_mean = max(
        0.0 if bench_f5 is None else bench_f5,
        0.0 if npz_f5 is None else npz_f5,
    )

    if npz_tail25 is not None and npz_tail25.size >= 10 and (npz_max or 0.0) >= tail_max_speed - 1e-4:
        first5_mean = float(np.mean(npz_tail25[:5]))
        last5_mean = float(np.mean(npz_tail25[-5:]))
        accelerating = bool((last5_mean > first5_mean + 0.03) and (last5_mean >= 0.08))
    else:
        accelerating = bool((tail_max_speed >= 0.08) and (tail_final5_mean >= 0.90 * tail_max_speed))

    # Separate hinge angular velocity metrics (rad/s) when recorded by env_adapter
    has_sep_angvel = (tail.get("tail_max_hinge_angvel_radps") is not None) or (
        tail.get("tail_final5_mean_hinge_angvel_radps") is not None
    )
    ang_max = (
        float(tail["tail_max_hinge_angvel_radps"])
        if tail.get("tail_max_hinge_angvel_radps") is not None
        else 0.0
    )
    ang_f5 = (
        float(tail["tail_final5_mean_hinge_angvel_radps"])
        if tail.get("tail_final5_mean_hinge_angvel_radps") is not None
        else ang_max
    )
    ang_accelerating = bool((ang_max >= 0.35) and (ang_f5 >= 0.90 * ang_max))

    if "tail_is_angular" in tail:
        tail_is_angular = bool(tail["tail_is_angular"])
    else:
        tail_is_angular = bool(
            (scene_targets_init or {}).get("target_disp_is_angular", False) and (not sources)
        )

    if family == "navigation":
        speed_stable_ok = True
    elif has_sep_angvel:
        linear_ok = bool(
            (not accelerating)
            and (tail_final5_mean < 0.20)
            and ((tail_max_speed < 0.08) or (tail_final5_mean <= 0.50 * tail_max_speed))
        )
        angular_ok = bool(
            (not ang_accelerating)
            and (ang_f5 < 0.35)
            and ((ang_max < 0.35) or (ang_f5 <= 0.50 * ang_max))
        )
        # Pure angular hinge tasks with no movable source objects check angular + any linear residual
        speed_stable_ok = bool(linear_ok and angular_ok)
    elif tail_is_angular:
        speed_stable_ok = bool(
            (not accelerating)
            and (tail_final5_mean < 0.35)
            and ((tail_max_speed < 0.35) or (tail_final5_mean <= 0.50 * tail_max_speed))
        )
    else:
        speed_stable_ok = bool(
            (not accelerating)
            and (tail_final5_mean < 0.20)
            and ((tail_max_speed < 0.08) or (tail_final5_mean <= 0.50 * tail_max_speed))
        )

    return {
        "tail_max_speed": tail_max_speed,
        "tail_final5_mean": tail_final5_mean,
        "tail_max_hinge_angvel_radps": round(ang_max, 5) if has_sep_angvel else None,
        "tail_final5_mean_hinge_angvel_radps": round(ang_f5, 5) if has_sep_angvel else None,
        "tail_is_angular": tail_is_angular,
        "accelerating": accelerating or (ang_accelerating if has_sep_angvel else False),
        "speed_stable_ok": speed_stable_ok,
    }


def evaluate_semantic_physics(
    episode_meta: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    scene_targets_init: dict[str, Any] | None,
    scene_targets_final: dict[str, Any] | None,
    npz_data: dict[str, np.ndarray] | None,
    *,
    prompt_override: str = "",
    native_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Task-agnostic functional physics evaluation + mandatory final stability invariant."""
    prompt = _extract_prompt(
        episode_meta,
        bench,
        scene_targets_init,
        fallback_prompt=prompt_override,
        native_manifest=native_manifest,
    )
    family = infer_task_family(prompt, scene_targets_init, scene_targets_final)
    floor_is_target = bool(_FLOOR_TARGET_RE.search(prompt))

    joints = _resolve_fixture_joints_state(scene_targets_init, scene_targets_final, bench, npz_data)
    sources, receptacles = _resolve_objects_state(scene_targets_init, scene_targets_final, prompt=prompt)
    dest_regions = _resolve_dest_regions(scene_targets_init, scene_targets_final)

    tail_metrics = (bench or {}).get("final_tail_metrics") or {}
    tail_stab = _compute_tail_stability(bench, npz_data, scene_targets_init, family, sources)
    tail_max_speed = float(tail_stab["tail_max_speed"])
    tail_final5_mean = float(tail_stab["tail_final5_mean"])
    tail_is_angular = bool(tail_stab["tail_is_angular"])
    speed_stable_ok = bool(tail_stab["speed_stable_ok"])

    # Robot uprightness check
    pel_z_arr = (npz_data or {}).get("pelvis_z")
    up_cos_arr = (npz_data or {}).get("upright_cos")
    final_pel_z = float(
        (bench or {}).get(
            "final_pelvis_z",
            float(pel_z_arr[-1]) if (pel_z_arr is not None and pel_z_arr.size > 0) else 0.0,
        )
    )
    final_up_cos = float(
        (bench or {}).get(
            "final_upright_cos",
            float(up_cos_arr[-1]) if (up_cos_arr is not None and up_cos_arr.size > 0) else 0.0,
        )
    )
    min_pel_z = float(np.min(pel_z_arr)) if (pel_z_arr is not None and pel_z_arr.size > 0) else final_pel_z
    robot_upright_ok = bool((final_pel_z >= 0.45) and (final_up_cos >= 0.80) and (min_pel_z >= 0.42))

    # Floor fall check
    if "final_target_on_floor" in tail_metrics:
        any_target_on_floor = bool(tail_metrics["final_target_on_floor"])
    else:
        any_target_on_floor = any(o["final_on_floor"] for o in sources)
    floor_ok = True if floor_is_target else (not any_target_on_floor)

    # Receptacle uprightness check
    rec_up_cos: float | None = tail_metrics.get("final_receptacle_upright_cos")
    if rec_up_cos is None:
        rec_vals = [o["final_upright_cos"] for o in receptacles if o["final_upright_cos"] is not None]
        rec_up_cos = min(rec_vals) if rec_vals else None
    receptacle_upright_ok = True if rec_up_cos is None else (float(rec_up_cos) >= 0.85)

    # Mandatory Final Stability Invariant (all non-navigation tasks)
    if family == "navigation":
        final_stable_ok = bool(robot_upright_ok)
    else:
        final_stable_ok = bool(speed_stable_ok and floor_ok and receptacle_upright_ok and robot_upright_ok)

    # Functional goal rules per coarse family
    physics_functional_ok = False
    family_details: dict[str, Any] = {}

    if family == "articulation_open":
        if joints:
            physics_functional_ok, family_details = _check_any_joint_opened(joints)
        elif sources:
            # Articulated lid modeled as freejoint object (e.g. jar lid)
            disps = [float(np.linalg.norm(o["final_pos"] - o["init_pos"])) for o in sources]
            dzs = [float(o["final_pos"][2] - o["init_pos"][2]) for o in sources]
            max_disp = max(disps) if disps else 0.0
            max_dz = max(dzs) if dzs else 0.0
            physics_functional_ok = bool((max_disp >= 0.05 or max_dz >= 0.04) and floor_ok)
            family_details = {"free_lid_max_disp_m": round(max_disp, 4), "free_lid_max_dz_m": round(max_dz, 4)}
        else:
            physics_functional_ok = False
            family_details = {"reason": "no_fixture_joints_or_objects"}

    elif family == "articulation_close":
        if joints:
            physics_functional_ok, family_details = _check_any_joint_closed(joints)
        else:
            physics_functional_ok = False
            family_details = {"reason": "no_fixture_joints"}

    elif family == "lift":
        m_h = _EXPLICIT_HEIGHT_RE.search(prompt)
        explicit_height_m = float(m_h.group(1)) if m_h is not None else None
        if sources:
            dz_list = [float(o["final_pos"][2] - o["init_pos"][2]) for o in sources]
            max_dz = max(dz_list)
            # Clean functional lift off initial support (not on floor)
            physics_functional_ok = bool((max_dz >= 0.06) and (not any_target_on_floor))
            family_details = {
                "max_lift_dz_m": round(max_dz, 4),
                "explicit_height_req_m": explicit_height_m,
                "met_explicit_height_req": (
                    None if explicit_height_m is None else bool(max_dz >= explicit_height_m)
                ),
            }
        else:
            physics_functional_ok = False
            family_details = {"reason": "no_lift_target_object", "explicit_height_req_m": explicit_height_m}

    elif family == "place_in_receptacle":
        if sources and (receptacles or dest_regions):
            physics_functional_ok, per_obj = _check_objects_placed_in_destinations(
                sources,
                receptacles,
                dest_regions,
                floor_ok=floor_ok,
                receptacle_upright_ok=receptacle_upright_ok,
                min_disp_m=0.04,
            )
            family_details = {"placements": per_obj}
        elif sources:
            # Placement onto an unannotated surface or pulling chair (source objects only!)
            disps = [float(np.linalg.norm(o["final_pos"] - o["init_pos"])) for o in sources]
            min_disp = min(disps)
            physics_functional_ok = bool((min_disp >= 0.08) and floor_ok)
            family_details = {"min_object_disp_m": round(min_disp, 4)}
        else:
            physics_functional_ok = bool((bench or {}).get("success", False))
            family_details = {"reason": "no_task_objects_fallback_native"}

    elif family == "hybrid_articulation_manip":
        p_low = prompt.lower()
        has_open = bool(_OPEN_VERB_RE.search(p_low))
        has_close = bool(_CLOSE_VERB_RE.search(p_low))
        m_open = _OPEN_VERB_RE.search(p_low)
        m_close = _CLOSE_VERB_RE.search(p_low)
        open_pos = m_open.start() if m_open is not None else -1
        close_pos = m_close.start() if m_close is not None else -1

        joint_ok = True
        joint_details: dict[str, Any] = {}
        if joints:
            if has_open and has_close:
                if close_pos < open_pos:
                    joint_ok, joint_details = _check_any_joint_close_then_open(joints)
                else:
                    joint_ok, joint_details = _check_any_joint_open_then_close(joints)
            elif has_close:
                joint_ok, joint_details = _check_any_joint_closed(joints)
                joint_details["mode"] = "close"
            else:
                joint_ok, joint_details = _check_any_joint_opened(joints)
                joint_details["mode"] = "open"
        elif has_open or has_close:
            # E.g. jar lid modeled as movable object
            joint_ok = True

        obj_ok = True
        obj_details: dict[str, Any] = {}
        needs_obj = bool(_PLACE_VERB_RE.search(p_low) or _TAKE_OUT_RE.search(p_low) or _LIFT_VERB_RE.search(p_low))
        if sources and (needs_obj or not joints):
            if receptacles or dest_regions:
                obj_ok, per_obj = _check_objects_placed_in_destinations(
                    sources,
                    receptacles,
                    dest_regions,
                    floor_ok=floor_ok,
                    receptacle_upright_ok=receptacle_upright_ok,
                    min_disp_m=0.06,
                )
                obj_details = {"placements": per_obj}
            else:
                disps = [float(np.linalg.norm(o["final_pos"] - o["init_pos"])) for o in sources]
                moved_ok = all(d >= 0.06 for d in disps)
                obj_ok = bool(moved_ok and floor_ok and receptacle_upright_ok)
                obj_details = {
                    "object_disps_m": [round(d, 4) for d in disps],
                    "moved_ok": moved_ok,
                }
        elif needs_obj and not sources:
            obj_ok = False
            obj_details = {"reason": "missing_expected_task_objects"}

        physics_functional_ok = bool(joint_ok and obj_ok)
        family_details = {"joint": joint_details, "objects": obj_details}

    elif family == "upright":
        if sources:
            best_up = max(
                (float(o["final_upright_cos"]) for o in sources if o["final_upright_cos"] is not None),
                default=-1.0,
            )
            init_up = min(
                (float(o["init_upright_cos"]) for o in sources if o["init_upright_cos"] is not None),
                default=1.0,
            )
            physics_functional_ok = bool(
                (best_up >= 0.85)
                and (not any_target_on_floor)
                and (best_up >= init_up + 0.15 or init_up < 0.85)
            )
            family_details = {
                "init_upright_cos": round(init_up, 4),
                "final_upright_cos": round(best_up, 4),
            }
        else:
            physics_functional_ok = False
            family_details = {"reason": "no_upright_target_object"}

    else:  # navigation
        l2 = (npz_data or {}).get("l2_measured_kp")
        pel_disp = 0.0
        if l2 is not None and l2.ndim == 3 and l2.shape[0] >= 2:
            pel_disp = float(np.linalg.norm(l2[-1, 0, :2] - l2[0, 0, :2]))
        physics_functional_ok = bool(robot_upright_ok and ((bench or {}).get("success", False) or pel_disp >= 0.25))
        family_details = {"pelvis_xy_disp_m": round(pel_disp, 4)}

    return {
        "task_family": family,
        "physics_functional_ok": bool(physics_functional_ok),
        "final_stable_ok": bool(final_stable_ok),
        "details": {
            "prompt": prompt,
            "floor_is_target": floor_is_target,
            "tail_max_target_speed_mps": round(tail_max_speed, 5),
            "tail_final5_mean_speed_mps": round(tail_final5_mean, 5),
            "tail_is_angular": tail_is_angular,
            "tail_accelerating": bool(tail_stab["accelerating"]),
            "speed_stable_ok": bool(speed_stable_ok),
            "final_target_on_floor": bool(any_target_on_floor),
            "floor_ok": bool(floor_ok),
            "final_receptacle_upright_cos": (
                None if rec_up_cos is None else round(float(rec_up_cos), 4)
            ),
            "receptacle_upright_ok": bool(receptacle_upright_ok),
            "robot_upright_ok": bool(robot_upright_ok),
            "family": family_details,
        },
    }


# ---------------------------------------------------------------------------
# Legacy Montage Builder & Independent Blind VLM Judge
# ---------------------------------------------------------------------------


def is_degenerate_audit_montage(img_path: str | Path) -> bool:
    """Return True if ``img_path`` is a 2x2 montage whose TR, BL, and BR panels are near-identical."""
    p = Path(img_path)
    if not p.is_file() or p.stat().st_size <= 0:
        return False
    try:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[2] != 3:
        return False
    h, w, _ = arr.shape
    if h < 120 or w < 160:
        return False
    ratio = float(w) / float(h)
    is_dual_2x2 = (w == 1280 and h == 480) or (2.40 <= ratio <= 2.95)
    is_single_2x2 = (1.20 <= ratio <= 1.45) and (h >= 240)
    if not (is_dual_2x2 or is_single_2x2):
        return False
    ph = h // 2
    pw = w // 2
    if ph <= 28 or pw <= 8:
        return False
    tr = arr[24:ph, pw : 2 * pw, :]
    bl = arr[ph + 24 : 2 * ph, 0:pw, :]
    br = arr[ph + 24 : 2 * ph, pw : 2 * pw, :]
    diff_tr_br = float(np.mean(np.abs(tr - br)))
    diff_bl_br = float(np.mean(np.abs(bl - br)))
    return bool((diff_tr_br < 1.5) and (diff_bl_br < 1.5))


def _turn_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m is not None else 0, path.name)


def _turn_number_label(path: Path, fallback_idx: int) -> str:
    m = re.search(r"(\d+)", path.stem)
    return str(int(m.group(1))) if m is not None else str(fallback_idx)


def _extract_third_person_tend_from_legacy_montage(montage_path: Path | None) -> Image.Image | None:
    """Extract the clean 3rd-person right half of the bottom-right ``t_end`` quadrant from a 2x2 dual-view montage."""
    if montage_path is None or not montage_path.is_file() or montage_path.stat().st_size <= 0:
        return None
    try:
        with Image.open(montage_path) as im:
            lw, lh = im.size
            if lw >= 640 and lh >= 240 and abs((float(lw) / float(lh)) - (8.0 / 3.0)) < 0.25:
                # Bottom-right quadrant is (lw//2, lh//2, lw, lh); its right half is the 3rd-person t_end view
                return im.crop((lw * 3 // 4, lh // 2, lw, lh)).convert("RGB").copy()
    except Exception:
        return None
    return None


def _build_v3_storyboard_from_turns(
    turn_jpgs: list[Path],
    *,
    out_path: Path,
    legacy_montage: Path | None = None,
) -> Path | None:
    """Assemble a 6-panel (3x2) chronological progression storyboard from ``turn_images``."""
    ordered = sorted(turn_jpgs, key=_turn_sort_key)
    n = len(ordered)
    if n < 3:
        return None

    tp_tend = _extract_third_person_tend_from_legacy_montage(legacy_montage)
    panels: list[tuple[str, Image.Image]] = []
    if tp_tend is not None:
        idxs = [int(round(x)) for x in np.linspace(0, n - 1, 5)]
        stage_names = ("start", "early", "mid", "late", "final ego")
        for stage, idx in zip(stage_names, idxs):
            p = ordered[idx]
            try:
                with Image.open(p) as im:
                    panels.append((f"{stage} (turn {_turn_number_label(p, idx)})", im.convert("RGB").copy()))
            except Exception:
                continue
        if len(panels) == 5:
            panels.append(("t_end (3rd-person)", tp_tend))
    if len(panels) < 6:
        panels = []
        idxs = [int(round(x)) for x in np.linspace(0, n - 1, 6)]
        stage_names6 = ("start", "early", "mid", "mid-late", "penultimate", "final")
        for stage, idx in zip(stage_names6, idxs):
            p = ordered[idx]
            try:
                with Image.open(p) as im:
                    panels.append((f"{stage} (turn {_turn_number_label(p, idx)})", im.convert("RGB").copy()))
            except Exception:
                continue
    if not panels:
        return None
    while len(panels) < 6:
        panels.append((panels[-1][0], panels[-1][1].copy()))

    w, h = panels[0][1].size
    canvas = Image.new("RGB", (w * 3, h * 2), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    coords = [(0, 0), (w, 0), (w * 2, 0), (0, h), (w, h), (w * 2, h)]
    for (label, im), (ox, oy) in zip(panels[:6], coords):
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        canvas.paste(im, (ox, oy))
        box_w = max(130, min(w - 8, len(label) * 7 + 14))
        draw.rectangle([ox + 4, oy + 4, ox + box_w, oy + 20], fill=(0, 0, 0))
        draw.text((ox + 8, oy + 6), label, fill=(255, 255, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="JPEG", quality=85)
    return out_path


def _is_valid_image_file(path: Path) -> bool:
    """Return True ONLY if ``path`` exists, is non-empty, and decodes cleanly with PIL."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            return bool(w >= 16 and h >= 16)
    except Exception:
        return False


def resolve_audit_montage_path(
    ep_dir: str | Path,
    *,
    allow_write: bool = True,
    fallback_temp_dir: str | Path | None = None,
) -> tuple[Path | None, str]:
    """Resolve the best non-degenerate, decodable audit montage for ``ep_dir`` without overwriting ``audit_keyframes.jpg``.

    When ``allow_write=False``, NEVER writes to disk. When ``allow_write=True`` and ``ep_dir`` is
    read-only, falls back to writing ``audit_keyframes_v3.jpg`` inside ``fallback_temp_dir`` if given.
    """
    rec = Path(ep_dir).resolve()
    existing = rec / "audit_keyframes.jpg"
    existing_decodable = _is_valid_image_file(existing)
    existing_corrupt = existing.is_file() and existing.stat().st_size > 0 and (not existing_decodable)
    existing_degenerate = existing_decodable and is_degenerate_audit_montage(existing)

    if existing_decodable and not existing_degenerate:
        return existing, "audit_keyframes"

    v3_existing = rec / "audit_keyframes_v3.jpg"
    if _is_valid_image_file(v3_existing) and (not allow_write):
        return v3_existing, "audit_keyframes_v3"

    tdir = rec / "turn_images"
    turn_jpgs = sorted(tdir.glob("turn_*.jpg"), key=_turn_sort_key) if tdir.is_dir() else []
    if allow_write and len(turn_jpgs) >= 3:
        legacy_for_tp = existing if existing_decodable else None
        dest_candidates = [v3_existing]
        if fallback_temp_dir is not None:
            dest_candidates.append(Path(fallback_temp_dir).resolve() / "audit_keyframes_v3.jpg")
        for dest in dest_candidates:
            try:
                built = _build_v3_storyboard_from_turns(
                    turn_jpgs,
                    out_path=dest,
                    legacy_montage=legacy_for_tp,
                )
            except OSError:
                built = None
            except Exception:
                built = None
            if built is not None and _is_valid_image_file(built):
                if existing_degenerate:
                    src = "audit_keyframes_v3_from_degenerate"
                elif existing_corrupt:
                    src = "audit_keyframes_v3_from_corrupt"
                else:
                    src = "audit_keyframes_v3_from_turns"
                return built, src

    if _is_valid_image_file(v3_existing):
        return v3_existing, "audit_keyframes_v3"

    if existing_decodable:
        return existing, "audit_keyframes_degenerate_fallback"

    return None, "corrupt" if existing_corrupt else "missing"


def build_legacy_audit_montage(
    ep_dir: str | Path,
    out_path: str | Path | None = None,
) -> Path | None:
    """Return non-degenerate audit montage or synthesize a 6-panel (v3) / 2x2 montage from legacy artifacts."""
    rec = Path(ep_dir).resolve()
    existing = rec / "audit_keyframes.jpg"
    if out_path is None:
        resolved, _src = resolve_audit_montage_path(rec)
        if resolved is not None:
            return resolved

    tdir = rec / "turn_images"
    turn_jpgs = sorted(tdir.glob("turn_*.jpg"), key=_turn_sort_key) if tdir.is_dir() else []
    if len(turn_jpgs) >= 3:
        dest_v3 = Path(out_path).resolve() if out_path is not None else (rec / "audit_keyframes_v3.jpg")
        built = _build_v3_storyboard_from_turns(
            turn_jpgs,
            out_path=dest_v3,
            legacy_montage=existing if (existing.is_file() and existing.stat().st_size > 0) else None,
        )
        if built is not None:
            return built

    frames: list[Image.Image] = []
    # 1. Try animated rollout.webp
    webp = rec / "rollout.webp"
    if webp.is_file() and webp.stat().st_size > 0:
        try:
            with Image.open(webp) as im:
                n_frames = int(getattr(im, "n_frames", 1))
                idxs = [0, n_frames // 2, max(0, n_frames - 13), max(0, n_frames - 1)]
                for idx in idxs:
                    im.seek(min(idx, max(0, n_frames - 1)))
                    frames.append(im.convert("RGB").copy())
        except Exception:
            frames = []

    used_turn_images = False
    turn_labels: list[str] = []
    # 2. Fallback to turn_images/turn_*.jpg (1-2 images)
    if not frames and turn_jpgs:
        used_turn_images = True
        n = len(turn_jpgs)
        idxs = [0, n // 2, max(0, n - 2), n - 1]
        stage_names = ("start", "mid", "penultimate", "final")
        for stage, idx in zip(stage_names, idxs):
            p = turn_jpgs[idx]
            try:
                with Image.open(p) as im:
                    frames.append(im.convert("RGB").copy())
                    turn_labels.append(f"{stage} (turn {_turn_number_label(p, idx)})")
            except Exception:
                pass

    if not frames:
        return None
    while len(frames) < 4:
        frames.append(frames[-1].copy())
        if used_turn_images and turn_labels:
            turn_labels.append(turn_labels[-1])

    w, h = frames[0].size
    canvas = Image.new("RGB", (w * 2, h * 2), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    labels = (
        tuple(turn_labels[:4])
        if used_turn_images and len(turn_labels) >= 4
        else ("t=0", "mid", "t_end - 0.5s", "t_end")
    )
    coords = [(0, 0), (w, 0), (0, h), (w, h)]
    for im, label, (ox, oy) in zip(frames[:4], labels, coords):
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        canvas.paste(im, (ox, oy))
        box_w = max(140, min(w - 8, len(label) * 7 + 14))
        draw.rectangle([ox + 4, oy + 4, ox + box_w, oy + 20], fill=(0, 0, 0))
        draw.text((ox + 8, oy + 6), label, fill=(255, 255, 0))

    dest = Path(out_path).resolve() if out_path is not None else existing
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(dest), format="JPEG", quality=85)
    return dest


_BLIND_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "confidence", "reason", "observed_subtask", "hindsight_label"],
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reason": {"type": "string"},
        "observed_subtask": {"type": "string"},
        "hindsight_label": {"type": "string"},
    },
}


def build_blind_judge_prompt(task_prompt: str) -> str:
    """Build zero-leakage prompt for the independent blind VLM judge (task prompt + image ONLY)."""
    return (
        "You are a strict, independent visual evaluator auditing a humanoid robot rollout.\n"
        f"TASK GOAL: {task_prompt.strip()}\n\n"
        "The attached image is a chronological progression storyboard (4-panel or 6-panel grid, "
        "read left-to-right, top-to-bottom) from the start of the episode (top-left) through early, "
        "mid/peak-progress, and late/penultimate stages to the final state (bottom-right). "
        "Individual panels may show a dual view (ego head camera on left | 3rd-person camera on right), "
        "ego head views across turns, or a dedicated final 3rd-person view in the bottom-right panel.\n\n"
        "EVALUATION RULES:\n"
        "1. PASS ONLY if the final panel(s) clearly show the FULL task goal functionally completed "
        "with all manipulated objects/doors cleanly settled and stably supported at rest. Use the "
        "penultimate and final panels together as progression and stability context: if the final "
        "action finished between them, accept when the final panel clearly shows the object/door "
        "cleanly resting in the goal state (not mid-air, not falling, not rebounding closed).\n"
        "2. MULTI-STAGE TASKS: For multi-stage instructions (e.g., open -> place/take -> close, "
        "open -> close, or close -> open), verify BOTH that intermediate stage(s) visibly occurred "
        "in the early/mid panels AND that the required final goal state and stability hold in the "
        "final panel(s). Do NOT assume an unshown intermediate stage occurred.\n"
        "3. STRICTLY REJECT (FAIL) mid-air drops, objects still falling or bouncing, objects "
        "knocked off tables/desks onto the floor (unless the goal explicitly asks to place on the "
        "floor), objects still outside the target destination/receptacle, tipped-over receptacles, "
        "fallen robot, or any uncompleted step of a multi-step instruction.\n"
        "4. ACCEPT (PASS) functionally completed goals regardless of which symmetric door/drawer on "
        "the target fixture was opened, or minor hand hover near the placed object/handle after "
        "completion.\n"
        "5. Set `observed_subtask` to a short factual description of what the robot actually accomplished.\n"
        "6. If `verdict` is `FAIL` AND the robot cleanly and stably completed a meaningful partial "
        "subtask (e.g., walking up to the desk, opening a drawer, picking up an item), set "
        "`hindsight_label` to a concise imperative task instruction describing that completed "
        "subtask; otherwise set `hindsight_label` to \"\".\n"
        "Return ONLY JSON matching the output schema."
    )


def run_blind_vlm_judge(
    montage_path: str | Path,
    task_prompt: str,
    *,
    model: str = "gpt-6.1-sol",
    reasoning_effort: str = "high",
    codex_bin: str = "codex",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run an isolated, zero-leakage blind VLM judge via ``codex exec`` on ``montage_path``."""
    img_path = Path(montage_path).resolve()
    clean_prompt = str(task_prompt or "").strip()
    cache_fp, montage_sha = compute_judge_cache_fingerprint(
        clean_prompt,
        img_path if img_path.is_file() else None,
        model=model,
        reasoning_effort=reasoning_effort,
        schema_version=JUDGE_SCHEMA_VERSION,
    )
    meta_fields = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "schema_version": JUDGE_SCHEMA_VERSION,
        "task_prompt": clean_prompt,
        "montage_sha256": montage_sha,
        "cache_fingerprint": cache_fp,
    }
    if not img_path.is_file() or img_path.stat().st_size <= 0:
        return {
            "status": "error",
            "verdict": "FAIL",
            "confidence": 0.0,
            "reason": f"Missing or empty audit montage: {img_path.name}",
            "observed_subtask": "",
            "hindsight_label": "",
            **meta_fields,
        }

    tmp_workspace = Path(tempfile.mkdtemp(prefix="s0_judge_ws_"))
    tmp_codex_home = Path(tempfile.mkdtemp(prefix="s0_judge_home_"))
    os.chmod(tmp_workspace, 0o700)
    os.chmod(tmp_codex_home, 0o700)

    try:
        user_auth = Path.home() / ".codex" / "auth.json"
        if user_auth.is_file():
            shutil.copy2(user_auth, tmp_codex_home / "auth.json")
            os.chmod(tmp_codex_home / "auth.json", 0o600)

        # Copy montage under a neutral filename inside temp workspace so zero host paths leak
        neutral_img = tmp_workspace / "keyframes.jpg"
        shutil.copy2(img_path, neutral_img)

        schema_file = tmp_codex_home / "judge_schema.json"
        schema_file.write_text(json.dumps(_BLIND_JUDGE_SCHEMA, indent=2), encoding="utf-8")
        out_file = tmp_codex_home / "judge_out.json"

        prompt = build_blind_judge_prompt(clean_prompt)
        cmd = [
            str(codex_bin),
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "-m",
            str(model),
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "features.shell_tool=false",
            "-c",
            "features.apps=false",
            "-c",
            "features.multi_agent=false",
            "-i",
            str(neutral_img),
            "--output-schema",
            str(schema_file),
            "-o",
            str(out_file),
            "--",
            prompt,
        ]
        env = os.environ.copy()
        env["CODEX_HOME"] = str(tmp_codex_home)

        proc = subprocess.run(
            cmd,
            cwd=str(tmp_workspace),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
        if proc.returncode != 0 or not out_file.is_file():
            err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            return {
                "status": "error",
                "verdict": "FAIL",
                "confidence": 0.0,
                "reason": f"Judge process failed (rc={proc.returncode}): {err_tail}",
                "observed_subtask": "",
                "hindsight_label": "",
                **meta_fields,
            }

        raw_out = out_file.read_text(encoding="utf-8").strip()
        parsed = json.loads(raw_out)
        verdict = str(parsed.get("verdict", "")).strip().upper()
        if verdict not in ("PASS", "FAIL"):
            return {
                "status": "error",
                "verdict": "FAIL",
                "confidence": 0.0,
                "reason": f"Judge returned invalid verdict: {parsed.get('verdict')!r}",
                "observed_subtask": "",
                "hindsight_label": "",
                **meta_fields,
            }
        conf_raw = float(parsed.get("confidence", 0.0))
        if not math.isfinite(conf_raw):
            raise ValueError(f"Non-finite judge confidence: {conf_raw!r}")
        conf = float(np.clip(conf_raw, 0.0, 1.0))
        return {
            "status": "ok",
            "verdict": verdict,
            "confidence": round(conf, 4),
            "reason": str(parsed.get("reason", "")).strip(),
            "observed_subtask": str(parsed.get("observed_subtask", "")).strip(),
            "hindsight_label": str(parsed.get("hindsight_label", "")).strip(),
            **meta_fields,
        }
    except Exception as exc:
        return {
            "status": "error",
            "verdict": "FAIL",
            "confidence": 0.0,
            "reason": f"{type(exc).__name__}: {exc}",
            "observed_subtask": "",
            "hindsight_label": "",
            **meta_fields,
        }
    finally:
        shutil.rmtree(tmp_workspace, ignore_errors=True)
        shutil.rmtree(tmp_codex_home, ignore_errors=True)
