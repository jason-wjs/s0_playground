"""Isolated single-entry B2 + multi-S0 runtime adapter for G1+ (WebSimSession & HRD).

Unifies:
  1. Explicit configurable V6 Dex3 release control (`legacy`, `v6.0`, `v6.1`, `v6.2`) so
     release-mode choices are never confounded with S0 tracker or reference-mode ablations.
  2. Pluggable S0 trackers (`T9`, `864238e AB_wise` `M2_MB4_50`, and future WBC `C4` candidates)
     paired with B2-compliant `G1PlusPreview` reference conditioning (`baseline`, `flow`,
     `flow_odom`, `flow_palm`) and opt-in `g1_plus_flow` compilation.
  3. Cryptographic provenance (`adapter_id`, `release_mode_variant`, `reference_mode`,
     `g1_plus_flow`, `policy_onnx_sha256`, `policy_yaml_sha256`, `preview_code_sha256`,
     `adapter_code_sha256`, `s0_fingerprint`) written strictly to private manifests without
     mutating public observations or frozen `B2_RUNTIME_META`.

Zero modifications to frozen default T9 paths, frozen assets/verifiers, or `src/hrd/`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import mujoco as mj
import numpy as np

ADAPTER_ID = "g1plus_b2_s0_adapter_v1"
ENV_ADAPTER_SPEC = "HRD_B2_S0_ADAPTER_SPEC"
REFERENCE_MODES = (
    "baseline", "flow", "flow_odom", "flow_palm", "flow_palm_v2", "flow_palm_v3", "flow_palm_v4"
)
FLOW_COMPILER_DEFAULT_MODES = ("flow", "flow_odom", "flow_palm", "flow_palm_v3", "flow_palm_v4")


@dataclass(frozen=True)
class ReleaseProfile:
    """Explicit immutable Dex3 release + pure-grip smoothing profile."""

    variant: str
    thumb1_open_rad: float
    # Public order: [thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1]
    open_start_s_public: tuple[float, ...]
    open_span_s_public: tuple[float, ...]
    # Web XML order: [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]
    open_start_s_xml: tuple[float, ...]
    open_span_s_xml: tuple[float, ...]
    unload_s: float = 0.06
    total_s: float = 0.30
    smooth_pure_grip: bool = False
    smooth_open_only: bool = False


RELEASE_PROFILES: dict[str, ReleaseProfile] = {
    "legacy": ReleaseProfile(
        variant="legacy",
        thumb1_open_rad=0.0,
        open_start_s_public=(0.0,) * 7,
        open_span_s_public=(0.24,) * 7,
        open_start_s_xml=(0.0,) * 7,
        open_span_s_xml=(0.24,) * 7,
        smooth_pure_grip=False,
        smooth_open_only=False,
    ),
    "v6.0": ReleaseProfile(
        variant="v6.0",
        thumb1_open_rad=0.65,
        open_start_s_public=(0.03, 0.00, 0.00, 0.03, 0.00, 0.03, 0.00),
        open_span_s_public=(0.21, 0.20, 0.14, 0.21, 0.14, 0.21, 0.14),
        open_start_s_xml=(0.03, 0.00, 0.00, 0.03, 0.00, 0.03, 0.00),
        open_span_s_xml=(0.21, 0.20, 0.14, 0.21, 0.14, 0.21, 0.14),
        smooth_pure_grip=True,
        smooth_open_only=False,
    ),
    "v6.1": ReleaseProfile(
        variant="v6.1",
        thumb1_open_rad=0.45,
        open_start_s_public=(0.0,) * 7,
        open_span_s_public=(0.24,) * 7,
        open_start_s_xml=(0.0,) * 7,
        open_span_s_xml=(0.24,) * 7,
        smooth_pure_grip=True,
        smooth_open_only=False,
    ),
    "v6.2": ReleaseProfile(
        variant="v6.2",
        thumb1_open_rad=0.45,
        open_start_s_public=(0.0,) * 7,
        open_span_s_public=(0.24,) * 7,
        open_start_s_xml=(0.0,) * 7,
        open_span_s_xml=(0.24,) * 7,
        smooth_pure_grip=True,
        smooth_open_only=True,
    ),
}
RELEASE_MODE_VARIANTS = tuple(RELEASE_PROFILES.keys())


def resolve_release_variant(
    release_mode: str | None = None,
    release_mode_variant: str | None = None,
    *,
    strict_b2_contract: bool = False,
) -> tuple[str, str]:
    """Resolve canonical `(release_mode, release_mode_variant)` pair fail-closed.

    Backward compatible with V6 (`release_mode="v6"` -> `("v6", "v6.2")`,
    `release_mode="legacy"` -> `("legacy", "legacy")`). Rejects conflicting pairs.
    """
    if release_mode is not None and release_mode not in ("legacy", "v6"):
        raise ValueError(f"Unknown release_mode {release_mode!r}; expected 'legacy' or 'v6'")
    if release_mode_variant is not None and release_mode_variant not in RELEASE_PROFILES:
        raise ValueError(
            f"Unknown release_mode_variant {release_mode_variant!r}; expected one of {RELEASE_MODE_VARIANTS}"
        )
    if release_mode_variant is not None:
        implied_mode = "legacy" if release_mode_variant == "legacy" else "v6"
        if release_mode is not None and release_mode != implied_mode:
            raise ValueError(
                f"Conflicting release_mode={release_mode!r} and release_mode_variant={release_mode_variant!r}"
            )
        return implied_mode, release_mode_variant
    resolved_mode = ("v6" if strict_b2_contract else "legacy") if release_mode is None else release_mode
    resolved_variant = "legacy" if resolved_mode == "legacy" else "v6.2"
    return resolved_mode, resolved_variant


def sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Expected file for SHA256 fingerprint: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _resolve_policy_paths(policy_yaml: str | Path | None) -> tuple[Path | None, Path | None]:
    if policy_yaml is None:
        return None, None
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig

    yaml_path = Path(policy_yaml).resolve()
    cfg = Sparse5PolicyConfig.from_yaml(yaml_path)
    onnx_path = Path(cfg.model_path).resolve()
    return yaml_path, onnx_path


@dataclass(frozen=True)
class B2S0AdapterConfig:
    """Explicit, serializable configuration for the single-entry B2 + S0 runtime adapter."""

    release_mode_variant: str = "v6.2"
    reference_mode: str = "baseline"
    g1_plus_flow: bool | None = None
    policy_yaml: str | None = None
    adapter_id: str = ADAPTER_ID
    expected_s0_fingerprint: str | None = None
    global_feedback: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.adapter_id != ADAPTER_ID:
            raise ValueError(f"Unsupported adapter_id {self.adapter_id!r}; expected {ADAPTER_ID!r}")
        if self.release_mode_variant not in RELEASE_PROFILES:
            raise ValueError(
                f"Unknown release_mode_variant {self.release_mode_variant!r}; expected {RELEASE_MODE_VARIANTS}"
            )
        if self.reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Unknown reference_mode {self.reference_mode!r}; expected {REFERENCE_MODES}")
        if self.g1_plus_flow is not None and type(self.g1_plus_flow) is not bool:
            raise ValueError("g1_plus_flow must be a bool or None")
        if self.g1_plus_flow is None:
            object.__setattr__(self, "g1_plus_flow", self.reference_mode in FLOW_COMPILER_DEFAULT_MODES)
        if self.policy_yaml is not None and not isinstance(self.policy_yaml, (str, Path)):
            raise ValueError("policy_yaml must be a path string or None")
        if self.policy_yaml is not None:
            object.__setattr__(self, "policy_yaml", str(Path(self.policy_yaml).expanduser().resolve()))
        if self.expected_s0_fingerprint is not None:
            fp = str(self.expected_s0_fingerprint).strip().lower()
            if len(fp) != 64 or any(c not in "0123456789abcdef" for c in fp):
                raise ValueError(f"Invalid expected_s0_fingerprint {self.expected_s0_fingerprint!r}")
            object.__setattr__(self, "expected_s0_fingerprint", fp)
        if self.global_feedback is not None:
            from s0_bridge.agent_api.global_feedback import GlobalFeedbackConfig

            gf_cfg = (
                self.global_feedback
                if isinstance(self.global_feedback, GlobalFeedbackConfig)
                else GlobalFeedbackConfig.from_dict(self.global_feedback)
            )
            object.__setattr__(self, "global_feedback", gf_cfg.to_dict())

    @property
    def profile(self) -> ReleaseProfile:
        return RELEASE_PROFILES[self.release_mode_variant]

    @property
    def release_mode(self) -> str:
        return "legacy" if self.release_mode_variant == "legacy" else "v6"

    @property
    def resolved_g1_plus_flow(self) -> bool:
        if self.g1_plus_flow is not None:
            return bool(self.g1_plus_flow)
        return self.reference_mode in FLOW_COMPILER_DEFAULT_MODES

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "adapter_id": self.adapter_id,
            "release_mode_variant": self.release_mode_variant,
            "reference_mode": self.reference_mode,
            "g1_plus_flow": self.resolved_g1_plus_flow,
            "policy_yaml": str(Path(self.policy_yaml).resolve()) if self.policy_yaml is not None else None,
        }
        if self.expected_s0_fingerprint is not None:
            out["expected_s0_fingerprint"] = self.expected_s0_fingerprint
        if self.global_feedback is not None:
            out["global_feedback"] = dict(self.global_feedback)
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> B2S0AdapterConfig:
        if not isinstance(data, dict):
            raise ValueError("Expected adapter config dict")
        allowed = {
            "adapter_id",
            "release_mode_variant",
            "reference_mode",
            "g1_plus_flow",
            "policy_yaml",
            "expected_s0_fingerprint",
            "global_feedback",
        }
        extra = set(data) - allowed
        if extra:
            raise ValueError(f"Unknown adapter config fields: {sorted(extra)}")
        return cls(
            adapter_id=str(data.get("adapter_id", ADAPTER_ID)),
            release_mode_variant=str(data.get("release_mode_variant", "v6.2")),
            reference_mode=str(data.get("reference_mode", "baseline")),
            g1_plus_flow=data.get("g1_plus_flow"),
            policy_yaml=data.get("policy_yaml"),
            expected_s0_fingerprint=data.get("expected_s0_fingerprint"),
            global_feedback=data.get("global_feedback"),
        )

    @classmethod
    def from_json(cls, raw: str) -> B2S0AdapterConfig:
        text = raw.strip()
        if text.startswith("@"):
            text = Path(text[1:]).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_env(cls, env_var: str = ENV_ADAPTER_SPEC) -> B2S0AdapterConfig | None:
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            return None
        return cls.from_json(raw)

    def manifest_metadata(self, *, policy_yaml_override: str | Path | None = None) -> dict[str, Any]:
        """Private cryptographic provenance manifest (never exposed in public B2 observations)."""
        eff_yaml = policy_yaml_override if policy_yaml_override is not None else self.policy_yaml
        if (
            policy_yaml_override is not None
            and self.policy_yaml is not None
            and Path(policy_yaml_override).resolve() != Path(self.policy_yaml).resolve()
        ):
            raise ValueError(
                f"Adapter policy_yaml lock mismatch: config={Path(self.policy_yaml).resolve()} "
                f"vs session={Path(policy_yaml_override).resolve()}"
            )
        yaml_path, onnx_path = _resolve_policy_paths(eff_yaml)
        yaml_sha = sha256_file(yaml_path) if yaml_path is not None else None
        onnx_sha = sha256_file(onnx_path) if onnx_path is not None else None
        repo_root = Path(__file__).resolve().parents[2]
        preview_sha = sha256_file(repo_root / "s0_bridge" / "agent_api" / "motion_preview.py")
        adapter_sha = sha256_file(Path(__file__).resolve())
        compiler_sha = sha256_file(repo_root / "s0_data" / "agent_synth" / "online.py")
        locomotion_sha = sha256_file(repo_root / "s0_data" / "agent_synth" / "core" / "locomotion.py")
        fp_payload: dict[str, Any] = {
            "adapter_id": self.adapter_id,
            "release_mode_variant": self.release_mode_variant,
            "reference_mode": self.reference_mode,
            "g1_plus_flow": self.resolved_g1_plus_flow,
            "policy_yaml_sha256": yaml_sha,
            "policy_onnx_sha256": onnx_sha,
            "preview_code_sha256": preview_sha,
            "adapter_code_sha256": adapter_sha,
            "compiler_code_sha256": compiler_sha,
            "locomotion_code_sha256": locomotion_sha,
        }
        if self.global_feedback is not None:
            gf_path = repo_root / "s0_bridge" / "agent_api" / "global_feedback.py"
            fp_payload["global_feedback"] = dict(self.global_feedback)
            fp_payload["global_feedback_code_sha256"] = sha256_file(gf_path)
            fp_payload["localization_mode"] = str(self.global_feedback["localization_mode"])
            fp_payload["deployable_b2_loc"] = bool(
                self.global_feedback["localization_mode"] != "oracle_sim"
            )
        fp = _canonical_sha256(fp_payload)
        if self.expected_s0_fingerprint is not None and fp != self.expected_s0_fingerprint:
            raise ValueError(
                f"Expected s0_fingerprint mismatch: expected={self.expected_s0_fingerprint} vs live={fp}"
            )
        return {
            **fp_payload,
            "policy_yaml": str(yaml_path) if yaml_path is not None else None,
            "policy_onnx": str(onnx_path) if onnx_path is not None else None,
            "s0_fingerprint": fp,
        }


_FINGERPRINT_FIELDS = (
    "adapter_id",
    "release_mode_variant",
    "reference_mode",
    "g1_plus_flow",
    "policy_yaml_sha256",
    "policy_onnx_sha256",
    "preview_code_sha256",
    "adapter_code_sha256",
    "compiler_code_sha256",
    "locomotion_code_sha256",
)


def verify_adapter_manifest(recorded: dict[str, Any] | None, live: dict[str, Any] | None) -> None:
    """Strictly verify recorded vs live adapter provenance and recompute canonical `s0_fingerprint`."""
    if not isinstance(recorded, dict) or not isinstance(live, dict):
        raise ValueError("Missing adapter_manifest for replay verification")
    missing = [k for k in (*_FINGERPRINT_FIELDS, "s0_fingerprint") if k not in recorded]
    if missing:
        raise ValueError(f"Incomplete recorded adapter_manifest; missing {missing}")
    rec_payload = {k: recorded[k] for k in _FINGERPRINT_FIELDS}
    for opt_k in ("global_feedback", "global_feedback_code_sha256", "localization_mode", "deployable_b2_loc"):
        if opt_k in recorded:
            rec_payload[opt_k] = recorded[opt_k]
    recomputed = _canonical_sha256(rec_payload)
    if recomputed != recorded.get("s0_fingerprint"):
        raise ValueError("Recorded adapter_manifest s0_fingerprint does not match payload digest")
    live_payload = {k: live.get(k) for k in rec_payload}
    if rec_payload != live_payload or recorded.get("s0_fingerprint") != live.get("s0_fingerprint"):
        raise ValueError("Adapter s0_fingerprint mismatch")


def compute_s0_fingerprint(
    *,
    policy_yaml: str | Path | None,
    release_mode_variant: str = "v6.2",
    reference_mode: str = "baseline",
    g1_plus_flow: bool | None = None,
) -> dict[str, Any]:
    """Convenience helper returning the full private manifest dictionary + `s0_fingerprint`."""
    return B2S0AdapterConfig(
        release_mode_variant=release_mode_variant,
        reference_mode=reference_mode,
        g1_plus_flow=g1_plus_flow,
        policy_yaml=str(policy_yaml) if policy_yaml is not None else None,
    ).manifest_metadata()


def write_adapter_manifest(path: str | Path, metadata: dict[str, Any]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return dst


# ---------------------------------------------------------------------------
# Shared B2-compliant Dex3 release + pure-grip smoothing math
# ---------------------------------------------------------------------------


def min_jerk(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def quat_slerp_vec_wxyz(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Vectorized unit-quaternion slerp over u of shape (N,) -> (N, 4)."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 = q0 / max(1e-12, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-12, float(np.linalg.norm(q1)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    u_col = np.asarray(u, dtype=np.float64)[:, None]
    if dot > 0.9995:
        out = (1.0 - u_col) * q0[None, :] + u_col * q1[None, :]
        return out / np.maximum(1e-12, np.linalg.norm(out, axis=-1, keepdims=True))
    theta = math.acos(min(1.0, max(-1.0, dot)))
    return (np.sin((1.0 - u_col) * theta) * q0[None, :] + np.sin(u_col * theta) * q1[None, :]) / math.sin(theta)


def monotonic_open_target_public(
    side: str,
    release_pose: np.ndarray,
    jnt_lo: np.ndarray,
    jnt_hi: np.ndarray,
    thumb1_open_rad: float,
) -> np.ndarray:
    """Monotonic wide-open Dex3 target in public joint order (never drives in closing direction).

    Joint order: [thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1].
    """
    rp = np.asarray(release_pose, dtype=np.float64)
    lo = np.asarray(jnt_lo, dtype=np.float64)
    hi = np.asarray(jnt_hi, dtype=np.float64)
    tgt = np.zeros(7, dtype=np.float64)
    tgt[1] = float(thumb1_open_rad) if side == "right" else -float(thumb1_open_rad)
    if side == "right":
        tgt[1] = min(float(hi[1]), max(float(rp[1]), float(tgt[1])))
        tgt[2] = min(float(hi[2]), max(float(rp[2]), float(tgt[2])))
        for k in (3, 4, 5, 6):
            tgt[k] = max(float(lo[k]), min(float(rp[k]), float(tgt[k])))
    else:
        tgt[1] = max(float(lo[1]), min(float(rp[1]), float(tgt[1])))
        tgt[2] = max(float(lo[2]), min(float(rp[2]), float(tgt[2])))
        for k in (3, 4, 5, 6):
            tgt[k] = min(float(hi[k]), max(float(rp[k]), float(tgt[k])))
    return np.clip(tgt, lo, hi).astype(np.float32)


def eval_v6_open_ramp(
    dt_s: float,
    initial: np.ndarray,
    release_pose: np.ndarray,
    v6_target: np.ndarray,
    profile: ReleaseProfile,
) -> tuple[np.ndarray, bool]:
    """Evaluate 2-phase min-jerk Dex3 release target at elapsed time `dt_s` -> `(q7, done)`."""
    initial_arr = np.asarray(initial, dtype=np.float64)
    rp = np.asarray(release_pose, dtype=np.float64)
    tgt = np.asarray(v6_target, dtype=np.float64)
    if dt_s < profile.unload_s:
        alpha = float(min_jerk(dt_s / max(profile.unload_s, 1e-6)))
        return (initial_arr + (rp - initial_arr) * alpha).astype(np.float32), False
    dt_open = dt_s - profile.unload_s
    dur_open = profile.total_s - profile.unload_s
    if dt_open >= dur_open - 1e-12:
        return tgt.astype(np.float32), True
    start_s = np.asarray(profile.open_start_s_public, dtype=np.float64)
    span_s = np.asarray(profile.open_span_s_public, dtype=np.float64)
    u = min_jerk((dt_open - start_s) / span_s)
    return (rp + (tgt - rp) * u).astype(np.float32), False


def is_pure_grip_command(
    body: Any,
    *,
    open_only: bool = False,
    waypoint_release: bool = False,
) -> bool:
    """True iff canonical parsed `Sparse5Command` only changes grip in place."""
    from s0_data.agent_synth.online import CommandRejectedError, Sparse5Command, parse_command

    if not isinstance(body, (dict, Sparse5Command)):
        return False
    try:
        cmd = parse_command(body, waypoint_release=waypoint_release)
    except (CommandRejectedError, ValueError, TypeError):
        return False
    if (
        cmd.base_move is not None
        or cmd.pelvis_z is not None
        or cmd.torso_rpy_deg is not None
        or cmd.ankles is not None
        or cmd.recover
        or cmd.arm_mode != "auto"
        or not cmd.hands
    ):
        return False
    if open_only:
        return all(
            (not hand.waypoints) and (not hand.home) and (hand.grip == "open")
            for hand in cmd.hands.values()
        )
    return all(
        (not hand.waypoints) and (not hand.home) and (hand.grip is not None)
        for hand in cmd.hands.values()
    )


def smooth_pure_grip_trajectory(
    compiler: Any,
    governor: Any,
    traj: Any,
    body: Any,
    start: Any,
    *,
    palm_offsets: list[tuple[np.ndarray, np.ndarray]] | None = None,
    origin_shift: np.ndarray | None = None,
) -> Any:
    """Rewrite a pure-grip trajectory smoothly from governed pose to compiled rest pose.

    When `origin_shift` is supplied (from `G1PlusPreview` in `flow_palm` mode), reconciles
    `governor._last_safe_frame` back into the unshifted compile frame before interpolating so
    accumulated odometric rebasing never leaks into speed limits or body drift.
    """
    from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST
    from s0_data.agent_synth.core.geometry import quat_continuity_wxyz, quat_rotate_vec
    from s0_data.agent_synth.online import (
        CommandRejectedError,
        _measure_peak_speeds,
        _shoulder_offset_in_torso,
        parse_command,
        quat_angle_rad,
        wrist_reach_limit,
        wrist_to_palm_pose,
    )

    p0_raw = getattr(governor, "_last_safe_frame", None)
    if p0_raw is None:
        return traj

    fps = float(compiler.fps)
    wp_rel = bool(getattr(compiler, "waypoint_release", False))
    cmd = parse_command(body, waypoint_release=wp_rel)
    use_auto_slow = bool(compiler.auto_slow) if cmd.auto_slow is None else bool(cmd.auto_slow)

    p0_w = np.asarray(p0_raw, dtype=np.float64).copy()
    if origin_shift is not None:
        shift_xy = np.asarray(origin_shift, dtype=np.float64).reshape(2)
        if np.any(shift_xy):
            p0_w[:, :2] -= shift_xy
    p1_pos_w = np.asarray(traj.sparse5_pos_W[-1], dtype=np.float64)
    p1_quat_w = np.asarray(traj.sparse5_quat_W[-1], dtype=np.float64)
    n_wait = int(round(cmd.wait_s * fps)) if cmd.wait_s > 0.0 else 0
    wait_dur_s = n_wait / fps
    n_motion = max(2, len(traj.sparse5_pos_W) - n_wait)
    motion_dur_s = (n_motion - 1) / fps
    max_motion_dur = float(compiler.max_duration_s) - wait_dur_s
    stretched = bool(traj.notes.get("stretched", False))
    stretched_duration_s = traj.notes.get("stretched_duration_s")

    for _iter in range(7):
        u = np.linspace(0.0, 1.0, n_motion, dtype=np.float64)
        s_u = min_jerk(u)
        pos_m_w = np.empty((n_motion, 6, 3), dtype=np.float64)
        quat_m_w = np.empty((n_motion, 6, 4), dtype=np.float64)
        for idx in range(6):
            pos_m_w[:, idx, :] = p0_w[idx, :3][None, :] + s_u[:, None] * (p1_pos_w[idx] - p0_w[idx, :3])[None, :]
            quat_m_w[:, idx, :] = quat_slerp_vec_wxyz(p0_w[idx, 3:], p1_quat_w[idx], s_u)
        quat_m_w = quat_continuity_wxyz(quat_m_w)
        pos_m_O, quat_m_O = start.obs_frame.world_to_O_pose(pos_m_w, quat_m_w)
        quat_m_O = quat_continuity_wxyz(quat_m_O)

        speeds, _, _ = _measure_peak_speeds(pos_m_O, quat_m_O, cmd, fps)
        for w_idx in (2, 3):
            w_lin_w = float(np.linalg.norm(np.diff(pos_m_O[:, w_idx], axis=0), axis=-1).max() * fps)
            w_ang_w = float(quat_angle_rad(quat_m_O[:-1, w_idx], quat_m_O[1:, w_idx]).max() * fps)
            speeds["max_wrist_speed_mps"] = max(speeds["max_wrist_speed_mps"], w_lin_w)
            speeds["max_wrist_ang_speed_radps"] = max(speeds["max_wrist_ang_speed_radps"], w_ang_w)

        ratio = max(
            speeds["max_wrist_speed_mps"] / max(float(compiler.max_wrist_speed_mps), 1e-6),
            speeds["max_wrist_ang_speed_radps"] / max(float(compiler.max_wrist_ang_speed_radps), 1e-6),
            speeds["max_base_speed_mps"] / max(float(compiler.max_base_speed_mps), 1e-6),
            speeds["max_base_yaw_speed_radps"] / max(float(compiler.max_base_yaw_speed_radps), 1e-6),
            speeds["max_ankle_speed_mps"] / max(float(compiler.max_ankle_speed_mps), 1e-6),
        )
        if ratio <= 1.0 + 1e-3:
            break

        raw_needed = motion_dur_s * ratio
        needed_dur = max(motion_dur_s, raw_needed * 1.03)
        if needed_dur > max_motion_dur + 1e-6 and raw_needed <= max_motion_dur + 1e-6:
            needed_dur = max_motion_dur
        if not use_auto_slow or _iter == 6 or needed_dur > max_motion_dur + 1e-6:
            raise CommandRejectedError(
                "SPEED_LIMIT",
                f"Pure-grip smooth transition exceeds compiler velocity limits ("
                f"wrist={speeds['max_wrist_speed_mps']:.2f}/{float(compiler.max_wrist_speed_mps):.2f} m/s, "
                f"wrist_ang={speeds['max_wrist_ang_speed_radps']:.2f}/{float(compiler.max_wrist_ang_speed_radps):.2f} rad/s, "
                f"base={speeds['max_base_speed_mps']:.2f}/{float(compiler.max_base_speed_mps):.2f} m/s, "
                f"base_yaw={speeds['max_base_yaw_speed_radps']:.2f}/{float(compiler.max_base_yaw_speed_radps):.2f} rad/s, "
                f"ankle={speeds['max_ankle_speed_mps']:.2f}/{float(compiler.max_ankle_speed_mps):.2f} m/s; "
                f"needs {needed_dur:.2f} s, budget={max_motion_dur:.2f} s, auto_slow={use_auto_slow}).",
                {
                    **{k: round(v, 4) for k, v in speeds.items()},
                    "needed_duration_s": round(needed_dur, 4),
                    "max_motion_dur_s": round(max_motion_dur, 4),
                    "auto_slow": use_auto_slow,
                },
            )
        n_motion = max(n_motion + 1, int(math.ceil(needed_dur * fps)) + 1)
        if (n_motion - 1) / fps > max_motion_dur + 1e-6:
            n_motion = max(2, int(math.floor(max_motion_dur * fps + 1e-6)) + 1)
        motion_dur_s = (n_motion - 1) / fps
        stretched = True
        stretched_duration_s = round(motion_dur_s, 4)

    if motion_dur_s + wait_dur_s > float(compiler.max_duration_s) + 1e-6:
        raise CommandRejectedError(
            "DURATION_LIMIT",
            f"Compiled duration {motion_dur_s + wait_dur_s:.2f} s exceeds max_duration_s={float(compiler.max_duration_s):.2f} s.",
            {
                "motion_duration_s": round(motion_dur_s, 4),
                "wait_s": round(wait_dur_s, 4),
                "max_duration_s": round(float(compiler.max_duration_s), 4),
            },
        )

    prof = start.profile
    max_reach = wrist_reach_limit(prof)
    torso_pos = pos_m_O[:, 1]
    torso_quat = quat_m_O[:, 1]
    for side, w_idx in (("left", 2), ("right", 3)):
        sh_local = np.broadcast_to(_shoulder_offset_in_torso(prof, side), (n_motion, 3))
        shoulder_pos = torso_pos + quat_rotate_vec(torso_quat, sh_local)
        dists = np.linalg.norm(pos_m_O[:, w_idx] - shoulder_pos, axis=-1)
        allowed = max(max_reach, float(dists[0]) + 1e-4)
        worst_idx = int(np.argmax(dists))
        if float(dists[worst_idx]) > allowed:
            raise CommandRejectedError(
                "UNREACHABLE_WRIST",
                f"{side} wrist at smoothed frame {worst_idx} is {dists[worst_idx]:.3f} m from shoulder "
                f"(limit {allowed:.3f} m).",
                {
                    "side": side,
                    "frame_index": worst_idx,
                    "dist_m": round(float(dists[worst_idx]), 4),
                    "max_reach_m": round(max_reach, 4),
                },
            )

    finger_schedule: list[tuple[int, str, str]] = []
    for side in ("left", "right"):
        hcmd = cmd.hands.get(side)
        if hcmd is not None and hcmd.grip is not None:
            f_idx = 0 if hcmd.grip_at == "start" else (n_motion - 1)
            finger_schedule.append((f_idx, side, hcmd.grip))
    finger_schedule.sort(key=lambda item: (item[0], item[1]))

    if n_wait > 0:
        pos_w = np.concatenate([pos_m_w, np.repeat(pos_m_w[-1:], n_wait, axis=0)], axis=0)
        quat_w = np.concatenate([quat_m_w, np.repeat(quat_m_w[-1:], n_wait, axis=0)], axis=0)
        pos_O = np.concatenate([pos_m_O, np.repeat(pos_m_O[-1:], n_wait, axis=0)], axis=0)
        quat_O = np.concatenate([quat_m_O, np.repeat(quat_m_O[-1:], n_wait, axis=0)], axis=0)
    else:
        pos_w, quat_w, pos_O, quat_O = pos_m_w, quat_m_w, pos_m_O, quat_m_O

    if palm_offsets is None:
        offsets = [
            (
                np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["pos"], dtype=np.float64),
                np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["quat"], dtype=np.float64),
            )
            for side in ("left", "right")
        ]
    else:
        offsets = palm_offsets

    palm_pos_w = {}
    palm_quat_w = {}
    for i, side in enumerate(("left", "right"), 2):
        pp, pq = wrist_to_palm_pose(pos_w[:, i, :], quat_w[:, i, :], *offsets[i - 2])
        palm_pos_w[side] = pp.astype(np.float32)
        palm_quat_w[side] = quat_continuity_wxyz(pq).astype(np.float32)

    n_total = pos_w.shape[0]
    notes = {
        **traj.notes,
        "duration_s": round((n_total - 1) / fps, 4),
        "motion_duration_s": round(motion_dur_s, 4),
        "wait_s": round(n_wait / fps, 4),
        "stretched": stretched,
        "stretched_duration_s": stretched_duration_s,
        "num_frames": n_total,
        "max_wrist_speed_mps": round(speeds["max_wrist_speed_mps"], 4),
        "max_wrist_ang_speed_radps": round(speeds["max_wrist_ang_speed_radps"], 4),
        "max_base_speed_mps": round(speeds["max_base_speed_mps"], 4),
        "max_base_yaw_speed_radps": round(speeds["max_base_yaw_speed_radps"], 4),
        "max_ankle_speed_mps": round(speeds["max_ankle_speed_mps"], 4),
        "pure_grip_smooth": True,
    }
    return replace(
        traj,
        sparse5_pos_W=pos_w.astype(np.float32),
        sparse5_quat_W=quat_w.astype(np.float32),
        sparse5_pos_O=pos_O.astype(np.float32),
        sparse5_quat_O=quat_O.astype(np.float32),
        palm_target_pos_W=palm_pos_w,
        palm_target_quat_W=palm_quat_w,
        finger_schedule=finger_schedule,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# B2-compliant G1PlusPreview factory (WebSimSession, LML, Dojo)
# ---------------------------------------------------------------------------


def _resolve_prefixed_joint_qposadr(model: mj.MjModel, joint_names: list[str] | tuple[str, ...]) -> np.ndarray:
    for prefix in ("robot0_", "g1_", ""):
        addrs = []
        ok = True
        for name in joint_names:
            try:
                jid = model.joint(prefix + name).id
            except KeyError:
                ok = False
                break
            addrs.append(int(model.jnt_qposadr[jid]))
        if ok and len(addrs) == len(joint_names):
            return np.asarray(addrs, dtype=int)
    raise ValueError("Could not resolve 29 body joint encoder qpos addresses for G1PlusPreview")


def _resolve_sparse5_body_ids(env: Any, cfg: Any) -> tuple[int, ...]:
    raw = getattr(env, "sparse5_body_ids", None)
    if raw is None:
        raw = getattr(env, "body_ids", None)
    if raw is not None and len(raw) == 6:
        return tuple(int(b) for b in raw)
    model = env._model
    for prefix in ("robot0_", "g1_", ""):
        ids = []
        ok = True
        for name in cfg.sparse5_bodies:
            try:
                ids.append(int(model.body(prefix + name).id))
            except KeyError:
                ok = False
                break
        if ok and len(ids) == 6:
            return tuple(ids)
    raise ValueError("Could not resolve 6 Sparse5 body IDs for G1PlusPreview")


def build_g1_plus_preview(
    model: mj.MjModel,
    bodies: list[int] | tuple[int, ...],
    encoders: np.ndarray | list[int],
    *,
    reference_mode: str,
    window: int,
    palm_offsets: list[tuple[np.ndarray, np.ndarray]] | None = None,
):
    """Build a B2-compliant `G1PlusPreview` instance or return `None` for `'baseline'`."""
    if reference_mode not in REFERENCE_MODES:
        raise ValueError(f"Unknown reference_mode {reference_mode!r}; expected {REFERENCE_MODES}")
    if reference_mode == "baseline":
        return None
    if int(window) != 10:
        raise ValueError(f"G1PlusPreview requires a 10-tick Sparse5 preview, got window={window}")
    bodies_t = tuple(int(b) for b in bodies)
    enc_arr = np.asarray(encoders, dtype=int)
    if len(bodies_t) != 6 or len(enc_arr) != 29:
        raise ValueError(f"Expected 6 Sparse5 bodies and 29 encoders, got {len(bodies_t)} and {len(enc_arr)}")
    root_body = int(model.body_rootid[bodies_t[0]])
    root_jnt = int(model.body_jntadr[root_body])
    if root_jnt < 0 or int(model.jnt_type[root_jnt]) != int(mj.mjtJoint.mjJNT_FREE):
        raise ValueError(f"G1PlusPreview root body {root_body} has no floating free joint")

    from s0_bridge.agent_api.motion_preview import G1PlusPreview

    return G1PlusPreview(
        model,
        bodies_t,
        enc_arr,
        odometry=reference_mode in ("flow_odom", "flow_palm", "flow_palm_v2", "flow_palm_v3", "flow_palm_v4"),
        palm_feedback=reference_mode in ("flow_palm", "flow_palm_v2", "flow_palm_v3", "flow_palm_v4"),
        palm_offsets=palm_offsets,
        palm_v2=reference_mode == "flow_palm_v2",
        palm_v3=reference_mode == "flow_palm_v3",
        palm_v4=reference_mode == "flow_palm_v4",
    )


def _dex3_joint_ranges_public(env: Any, side: str) -> tuple[np.ndarray, np.ndarray]:
    from harness.env_adapter import DEX3_JOINT_SUFFIXES

    model = env._model
    lo = np.full(7, -1.75, dtype=np.float64)
    hi = np.full(7, 1.75, dtype=np.float64)
    for i, sfx in enumerate(DEX3_JOINT_SUFFIXES):
        for prefix in ("robot0_", "g1_", ""):
            try:
                jid = model.joint(f"{prefix}{side}_hand_{sfx}_joint").id
                lo[i] = float(model.jnt_range[jid, 0])
                hi[i] = float(model.jnt_range[jid, 1])
                break
            except KeyError:
                continue
    return lo, hi


def _hrd_env_encoders(env: Any, cfg: Any) -> np.ndarray:
    model = env._model
    resolved = _resolve_prefixed_joint_qposadr(model, cfg.joint_names)
    adapter = getattr(env, "adapter", None)
    if adapter is not None and hasattr(adapter, "qa") and len(adapter.qa) >= 29:
        qa_29 = np.asarray(adapter.qa[:29], dtype=int)
        if not np.array_equal(qa_29, resolved):
            raise ValueError("Dojo adapter joint qpos order differs from Sparse5PolicyConfig.joint_names")
    return resolved


def get_session_adapter_manifest(session: Any) -> dict[str, Any] | None:
    """Return the private adapter provenance manifest attached to a Web or HRD session."""
    manifest = getattr(session, "adapter_manifest", None)
    if manifest is not None:
        return dict(manifest)
    manifest = getattr(session, "_b2_s0_adapter_manifest", None)
    if manifest is not None:
        return dict(manifest)
    return None


# ---------------------------------------------------------------------------
# Single-entry HRD (LML + Dojo) adapter activation (zero edits to src/hrd/)
# ---------------------------------------------------------------------------

_HRD_STATS: dict[str, int] = {
    "v6_open_triggers": 0,
    "pure_grip_smooth_triggers": 0,
    "preview_begin_calls": 0,
    "preview_condition_ticks": 0,
    "preview_idle_ticks": 0,
}


def get_hrd_adapter_stats() -> dict[str, int]:
    return dict(_HRD_STATS)


def reset_hrd_adapter_stats() -> None:
    for key in _HRD_STATS:
        _HRD_STATS[key] = 0


_ACTIVE_HRD_ADAPTER: B2S0AdapterConfig | None = None
_LAST_HRD_TRAJECTORY_DIGEST: dict[str, Any] | None = None


def get_last_hrd_trajectory_digest() -> dict[str, Any] | None:
    """Return the per-tick trajectory qpos/qvel SHA256 digest from the last closed HRD session."""
    return dict(_LAST_HRD_TRAJECTORY_DIGEST) if _LAST_HRD_TRAJECTORY_DIGEST is not None else None


@contextmanager
def activate_hrd_b2_s0_adapter(config: B2S0AdapterConfig):
    """Context manager activating V6 release + B2-compliant `G1PlusPreview` on HRD G1+ sessions.

    Supports both `G1PlusHarnessSession` (LocoManiLab) and `DojoG1PlusSession` (HumanoidDojo)
    in live and fresh-process cold replay with zero edits to `src/hrd/`.
    """
    global _ACTIVE_HRD_ADAPTER
    if not isinstance(config, B2S0AdapterConfig):
        raise TypeError(f"Expected B2S0AdapterConfig, got {type(config).__name__}")
    if _ACTIVE_HRD_ADAPTER is not None:
        raise RuntimeError(
            f"HRD B2+S0 adapter is already active ({_ACTIVE_HRD_ADAPTER.to_json()}); nested activation is forbidden"
        )
    profile = config.profile

    # Clear any pending lazy sitecustomize/env finders BEFORE importing
    # `hrd.g1plus.session` so direct context-manager activation (including
    # `run_hrd_cold_replay_verified`) can never trigger a lazy global install
    # mid-import and double-patch the HRD classes.
    _clear_lazy_hrd_finders()

    import inspect
    from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST
    from harness.session import HarnessSession
    from hrd.g1plus.session import _G1PlusControl, _G1PlusRuntime, _GazeCompiler
    from hrd.verify.isolation import IsolationError, validate_public_command
    from s0_data.agent_synth.online import (
        CommandRejectedError,
        OnlineSparse5Compiler,
        Sparse5Command,
        parse_command,
        se2_from_pelvis,
    )

    verify_import_provenance()
    if "waypoint_release" not in inspect.signature(parse_command).parameters:
        raise RuntimeError(
            "Inconsistent s0_playground import root: parse_command lacks waypoint_release; "
            "ensure PYTHONPATH resolves the V7 s0_playground checkout before older checkouts"
        )
    if config.resolved_g1_plus_flow and "g1_plus_flow" not in OnlineSparse5Compiler.__dataclass_fields__:
        raise RuntimeError(
            "Inconsistent s0_playground import root: OnlineSparse5Compiler lacks g1_plus_flow"
        )

    orig_init_policy = _G1PlusRuntime._init_policy
    orig_initial_hold = _G1PlusRuntime._initial_hold
    orig_prepare_motion = _G1PlusRuntime._prepare_motion
    orig_runtime_step_single_tick = _G1PlusRuntime.__dict__.get("_step_single_tick")
    orig_close_impl = _G1PlusRuntime.__dict__.get("_close_impl")
    orig_step_single_tick = _G1PlusControl._step_single_tick
    orig_apply_grip = HarnessSession._apply_grip
    orig_advance_ramps = HarnessSession._advance_hand_ramps
    orig_ensure_posture = HarnessSession._ensure_hand_posture
    orig_gaze_compile = _GazeCompiler.compile

    dex3_palm_offsets = [
        (
            np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["pos"], dtype=np.float64),
            np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["quat"], dtype=np.float64),
        )
        for side in ("left", "right")
    ]

    def _validate_and_attach_manifest(sess: Any) -> dict[str, Any]:
        manifest = config.manifest_metadata(policy_yaml_override=sess.policy_yaml)
        sess._b2_s0_adapter_cfg = config
        sess._b2_s0_adapter_manifest = manifest
        rec_dir = getattr(sess, "record_dir", None)
        if rec_dir is not None:
            rec_path = Path(rec_dir)
            if rec_path.is_dir():
                write_adapter_manifest(rec_path / "adapter_manifest.json", manifest)
        return manifest

    def _hrd_hold_pose(sess: Any) -> np.ndarray:
        preview = getattr(sess, "_b2_s0_preview", None)
        if preview is not None and preview.landing is not None and preview.previous is not None:
            pose = preview.previous[0].copy()
            if preview.palm_feedback and np.any(preview.origin_shift):
                pose[:, :2] -= preview.origin_shift
            return pose
        return sess._hold_kp_6x7

    def patched_init_policy(self):
        if getattr(self, "obs_audit_mode", "B0") != "B2":
            raise ValueError(
                f"B2+S0 adapter requires obs_audit_mode='B2', got {getattr(self, 'obs_audit_mode', None)!r}"
            )
        if getattr(self, "tool_profile", "h3") != "h3":
            raise ValueError(
                f"B2+S0 adapter requires tool_profile='h3', got {getattr(self, 'tool_profile', None)!r}; "
                "H2 bypasses _GazeCompiler pure-grip smoothing"
            )
        cfg = orig_init_policy(self)
        _validate_and_attach_manifest(self)
        self._b2_s0_preview = None
        self._b2_s0_global_fb = None
        self._b2_s0_episode_world_frame = None
        self._b2_s0_last_q_des_29 = None
        self._b2_s0_last_compiled = None
        self._b2_s0_compiling_preview = False
        self._b2_s0_pending_idle = None
        self._b2_s0_initial_hold_calls = 0
        self._b2_s0_traj_qpos_hash = hashlib.sha256()
        self._b2_s0_traj_qvel_hash = hashlib.sha256()
        self._b2_s0_traj_ticks = 0
        self._b2_s0_last_qpos_sha256 = None
        self._b2_s0_last_qvel_sha256 = None
        self._b2_s0_trajectory_digest = None
        if config.resolved_g1_plus_flow:
            if not hasattr(self.compiler, "g1_plus_flow"):
                raise RuntimeError(
                    "g1_plus_flow=True requires s0_playground with OnlineSparse5Compiler.g1_plus_flow"
                )
            self.compiler.g1_plus_flow = True
        elif hasattr(self.compiler, "g1_plus_flow"):
            self.compiler.g1_plus_flow = False
        if config.reference_mode == "flow_palm_v2":
            if not hasattr(self.compiler, "g1_plus_flow_stance"):
                raise RuntimeError(
                    "reference_mode='flow_palm_v2' requires s0_playground with "
                    "OnlineSparse5Compiler.g1_plus_flow_stance"
                )
            self.compiler.g1_plus_flow_stance = True
        elif hasattr(self.compiler, "g1_plus_flow_stance"):
            self.compiler.g1_plus_flow_stance = False
        if config.reference_mode == "flow_palm_v3":
            if not hasattr(self.compiler, "g1_plus_flow_turn_preserve"):
                raise RuntimeError(
                    "reference_mode='flow_palm_v3' requires s0_playground with "
                    "OnlineSparse5Compiler.g1_plus_flow_turn_preserve"
                )
            self.compiler.g1_plus_flow_turn_preserve = True
        elif hasattr(self.compiler, "g1_plus_flow_turn_preserve"):
            self.compiler.g1_plus_flow_turn_preserve = False
        if config.reference_mode == "flow_palm_v4":
            if not hasattr(self.compiler, "g1_plus_flow_diag_preserve"):
                raise RuntimeError(
                    "reference_mode='flow_palm_v4' requires s0_playground with "
                    "OnlineSparse5Compiler.g1_plus_flow_diag_preserve"
                )
            self.compiler.g1_plus_flow_diag_preserve = True
        elif hasattr(self.compiler, "g1_plus_flow_diag_preserve"):
            self.compiler.g1_plus_flow_diag_preserve = False
        return cfg

    def _init_preview_post_settle(sess: Any) -> None:
        bodies = _resolve_sparse5_body_ids(sess._env, sess._policy.cfg)
        encoders = _hrd_env_encoders(sess._env, sess._policy.cfg)
        if config.reference_mode == "baseline":
            sess._b2_s0_preview = None
        else:
            preview = build_g1_plus_preview(
                sess._env._model,
                bodies,
                encoders,
                reference_mode=config.reference_mode,
                window=int(sess._policy.W),
                palm_offsets=dex3_palm_offsets,
            )
            if preview is not None:
                preview.reset()
            sess._b2_s0_preview = preview
        if config.global_feedback is not None:
            from s0_bridge.agent_api.global_feedback import build_global_feedback

            gfb = build_global_feedback(
                sess._env._model,
                bodies,
                encoders,
                config=config.global_feedback,
                palm_offsets=dex3_palm_offsets,
            )
            if gfb is not None:
                ep_seed = int(getattr(sess, "seed", getattr(sess, "episode_index", 0)) or 0)
                gfb.reset(seed=ep_seed)
            sess._b2_s0_global_fb = gfb
            pos_w, quat_w = sess._env.read_sparse5_world()
            sess._b2_s0_episode_world_frame = se2_from_pelvis(pos_w[0], quat_w[0])
            sess._b2_s0_last_q_des_29 = None
        else:
            sess._b2_s0_global_fb = None
            sess._b2_s0_episode_world_frame = None
            sess._b2_s0_last_q_des_29 = None

    def patched_initial_hold(self):
        hold = orig_initial_hold(self)
        calls = int(getattr(self, "_b2_s0_initial_hold_calls", 0)) + 1
        self._b2_s0_initial_hold_calls = calls
        # Both G1PlusHarnessSession (LML) and DojoG1PlusSession (Dojo) call
        # _initial_hold() exactly twice during _init_runtime_on_owner_thread:
        # #1 before the 25 settle ticks, #2 immediately after settle finishes.
        if calls == 2:
            _init_preview_post_settle(self)
        return hold

    def patched_apply_grip(self, side: str, mode: str) -> None:
        if profile.variant == "legacy" or getattr(self, "obs_audit_mode", "B0") != "B2" or mode != "open":
            return orig_apply_grip(self, side, mode)
        prev_mode = self._grip_mode.get(side, "open")
        postures = getattr(self, "_hand_posture", None)
        ramps = getattr(self, "_hand_ramps", None)
        if prev_mode == "open":
            active = ramps.get(side) if ramps is not None else None
            if (active is not None and active.get("kind") == "v6_open") or (
                postures is None or postures.get(side) == "open"
            ):
                return
            return orig_apply_grip(self, side, mode)
        initial = self._get_hand_target_7(side).copy()
        proprio = self._env.read_proprio()
        release_pose = np.asarray(proprio[f"hand_{side}_q_7"], dtype=np.float64).copy()
        jlo, jhi = _dex3_joint_ranges_public(self._env, side)
        v6_tgt = monotonic_open_target_public(side, release_pose, jlo, jhi, profile.thumb1_open_rad)
        self._grip_mode[side] = "open"
        if postures is not None:
            postures[side] = "transitioning"
        if ramps is None:
            self._hand_ramps = {"left": None, "right": None}
            ramps = self._hand_ramps
        total_ticks = max(1, int(round(profile.total_s * 50.0)))
        ramps[side] = {
            "kind": "v6_open",
            "initial": initial,
            "release_pose": release_pose,
            "v6_target": v6_tgt,
            "elapsed_s": 0.0,
            "start": initial,
            "target": v6_tgt,
            "posture": "open",
            "step": 0,
            "total": total_ticks,
        }
        _HRD_STATS["v6_open_triggers"] += 1
        self._last_grip_change_step = self._env.step_count

    def patched_ensure_posture(self, side: str, posture: str, *, ticks: int) -> None:
        if profile.variant != "legacy":
            ramps = getattr(self, "_hand_ramps", None)
            active = ramps.get(side) if ramps is not None else None
            # Defer automatic open/relaxed transitions until an unfinished 15-tick
            # V6 release ramp completes. Explicit replacement grips bypass this hook
            # via _apply_grip and remain immediately honored.
            if active is not None and active.get("kind") == "v6_open" and posture in ("open", "relaxed"):
                return
        return orig_ensure_posture(self, side, posture, ticks=ticks)

    def patched_advance_ramps(self) -> None:
        if profile.variant == "legacy":
            return orig_advance_ramps(self)
        ramps = getattr(self, "_hand_ramps", None)
        if not ramps:
            return
        postures = getattr(self, "_hand_posture", None)
        non_v6_present = False
        for side in ("left", "right"):
            ramp = ramps.get(side)
            if ramp is None:
                continue
            if ramp.get("kind") != "v6_open":
                non_v6_present = True
                continue
            ramp["step"] = int(ramp.get("step", 0)) + 1
            ramp["elapsed_s"] = float(ramp["elapsed_s"]) + 0.02
            q7, done = eval_v6_open_ramp(
                ramp["elapsed_s"],
                ramp["initial"],
                ramp["release_pose"],
                ramp["v6_target"],
                profile,
            )
            self._set_hand_target_7(side, q7)
            if done:
                if postures is not None:
                    postures[side] = str(ramp["posture"])
                ramps[side] = None
        if non_v6_present:
            saved = {}
            for side in ("left", "right"):
                if ramps.get(side) is not None and ramps[side].get("kind") == "v6_open":
                    saved[side] = ramps[side]
                    ramps[side] = None
            try:
                orig_advance_ramps(self)
            finally:
                for side, r in saved.items():
                    ramps[side] = r

    def patched_gaze_compile(self, start, command, **kwargs):
        if not isinstance(command, dict):
            raise CommandRejectedError("INVALID_SCHEMA", "Expected a command object")
        try:
            body = validate_public_command(command)
        except IsolationError as exc:
            raise CommandRejectedError("INVALID_SCHEMA", str(exc)) from exc
        is_dry_preview = bool(getattr(self.session, "_b2_s0_compiling_preview", False))
        gaze = body.pop("gaze", None)
        fractions = body.pop("observe_at", [])
        pure_gaze = gaze is not None and body.keys() <= {"duration_s"}
        if pure_gaze:
            hold = _hrd_hold_pose(self.session)
            p, q = hold[:, :3], hold[:, 3:]
            po, qo = start.obs_frame.world_to_O_pose(p, q)
            start = replace(start, sparse5_pos_W=p, sparse5_quat_W=q, sparse5_pos_O=po, sparse5_quat_O=qo)
            body_compiled = Sparse5Command(duration_s=body.get("duration_s", 0.6))
        else:
            body_compiled = body

        traj = OnlineSparse5Compiler.compile(self, start, body_compiled, **kwargs)

        did_smooth = False
        if (
            profile.smooth_pure_grip
            and not pure_gaze
            and getattr(self.session, "obs_audit_mode", "B0") == "B2"
            and traj.notes.get("motion_duration_s", 0.0) > 0
            and getattr(self.session._governor, "_last_safe_frame", None) is not None
            and is_pure_grip_command(body, open_only=profile.smooth_open_only)
        ):
            preview = getattr(self.session, "_b2_s0_preview", None)
            origin_shift = preview.origin_shift if (preview is not None and preview.palm_feedback) else None
            traj = smooth_pure_grip_trajectory(
                self,
                self.session._governor,
                traj,
                body,
                start,
                palm_offsets=dex3_palm_offsets,
                origin_shift=origin_shift,
            )
            did_smooth = True

        if gaze is not None:
            if is_dry_preview:
                if getattr(self.session._env.neck, "neck_locked", False):
                    raise CommandRejectedError("INVALID_GAZE", "NECK_LOCKED")
            else:
                try:
                    self.session._env.neck.command(gaze, start.obs_frame)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise CommandRejectedError("INVALID_GAZE", str(exc)) from exc
        if did_smooth and not is_dry_preview:
            _HRD_STATS["pure_grip_smooth_triggers"] += 1
        if pure_gaze:
            traj.sparse5_pos_W[:] = p
            traj.sparse5_quat_W[:] = q

        total = len(traj.sparse5_pos_W) - 1
        stop = max(1, round(total * fractions[0])) if fractions else total
        if stop < total and not is_dry_preview:
            self.lookahead = np.concatenate((traj.sparse5_pos_W[1:], traj.sparse5_quat_W[1:]), axis=-1)
            self.tick = 0
        window = slice(1, stop + 1)
        out = replace(
            traj,
            sparse5_pos_W=traj.sparse5_pos_W[window],
            sparse5_quat_W=traj.sparse5_quat_W[window],
            sparse5_pos_O=traj.sparse5_pos_O[window],
            sparse5_quat_O=traj.sparse5_quat_O[window],
            palm_target_pos_W={k: v[window] for k, v in traj.palm_target_pos_W.items()},
            palm_target_quat_W={k: v[window] for k, v in traj.palm_target_quat_W.items()},
            finger_schedule=[(max(0, i - 1), side, grip) for i, side, grip in traj.finger_schedule if i <= stop],
        )
        if not is_dry_preview:
            self.session._b2_s0_last_compiled = (
                {} if pure_gaze else dict(body),
                dict(out.notes),
                float(start.obs_frame.yaw_w),
                bool(did_smooth),
            )
        return out

    def patched_prepare_motion(self, command_dict, observation_id, *, preview=False):
        prev_flag = getattr(self, "_b2_s0_compiling_preview", False)
        self._b2_s0_compiling_preview = bool(preview)
        self._b2_s0_last_compiled = None
        try:
            prepared = orig_prepare_motion(self, command_dict, observation_id, preview=preview)
            if (
                not preview
                and isinstance(prepared, tuple)
                and getattr(self, "obs_audit_mode", "B0") == "B2"
            ):
                meta = self._b2_s0_last_compiled
                if meta is not None:
                    body_cmd, notes, start_yaw, did_smooth = meta
                else:
                    body_cmd = command_dict if isinstance(command_dict, dict) else {}
                    notes = dict(prepared[1].notes)
                    start_yaw = float(prepared[0].obs_frame.yaw_w)
                    did_smooth = False
                if getattr(self, "_b2_s0_preview", None) is not None:
                    self._b2_s0_preview.begin(
                        body_cmd,
                        retreat_rise=float(notes.get("retreat_rise", 0.0)),
                        carry_release=notes.get("carry_release"),
                        side_carry=bool(notes.get("side_carry", False)),
                        yaw=start_yaw,
                        preserve_palm_corr=not did_smooth,
                    )
                    _HRD_STATS["preview_begin_calls"] += 1
                if getattr(self, "_b2_s0_global_fb", None) is not None:
                    self._b2_s0_global_fb.begin(body_cmd, use_exposure_anchor=False)
            return prepared
        finally:
            self._b2_s0_compiling_preview = prev_flag
            self._b2_s0_last_compiled = None

    def patched_runtime_step_single_tick(self, ref_win, **kwargs):
        # Capture the caller's true `is_idle` flag BEFORE DojoSparse5Session's
        # MRO override replaces it with `is_idle=False` for telemetry suppression.
        prev_idle = getattr(self, "_b2_s0_pending_idle", None)
        if "is_idle" in kwargs:
            self._b2_s0_pending_idle = bool(kwargs["is_idle"])
        try:
            if orig_runtime_step_single_tick is not None:
                return orig_runtime_step_single_tick(self, ref_win, **kwargs)
            return super(_G1PlusRuntime, self)._step_single_tick(ref_win, **kwargs)
        finally:
            self._b2_s0_pending_idle = prev_idle

    def patched_step_single_tick(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False):
        preview = getattr(self, "_b2_s0_preview", None)
        gfb = getattr(self, "_b2_s0_global_fb", None)
        pending_idle = getattr(self, "_b2_s0_pending_idle", None)
        eff_idle = bool(is_idle) if pending_idle is None else bool(pending_idle)
        if (
            (preview is not None or gfb is not None)
            and getattr(self, "obs_audit_mode", "B0") == "B2"
            and not self._budget_exhausted()
        ):
            proprio = self._env.read_proprio()
            attitude = self._heading.world_to_O_quat(proprio["root_quat_wxyz"])
            if preview is not None:
                ref_win = preview.condition(ref_win, proprio["q_29"], attitude, idle=eff_idle)
                _HRD_STATS["preview_condition_ticks"] += 1
                if eff_idle:
                    _HRD_STATS["preview_idle_ticks"] += 1
            if gfb is not None:
                pos_w, _ = self._env.read_sparse5_world()
                ep_frame = getattr(self, "_b2_s0_episode_world_frame", None)
                true_p_o = (
                    ep_frame.world_to_O_point(pos_w[0])
                    if ep_frame is not None
                    else self._heading.world_to_O_point(pos_w[0])
                )
                neck_q = getattr(self._env, "neck", None)
                neck_yaw = float(neck_q.current_angles_rad()[1]) if (neck_q is not None and hasattr(neck_q, "current_angles_rad")) else 0.0
                sim_t = float(self._env._data.time)
                q_des_prev = getattr(self, "_b2_s0_last_q_des_29", None)
                ref_win = gfb.condition(
                    ref_win,
                    proprio["q_29"],
                    attitude,
                    idle=eff_idle,
                    true_pelvis_pos_O=true_p_o,
                    neck_yaw_rad=neck_yaw,
                    sim_time_s=sim_t,
                    q_des_prev=q_des_prev,
                )
        info = orig_step_single_tick(
            self,
            ref_win,
            is_idle=is_idle,
            record_telemetry=record_telemetry,
            check_visibility=check_visibility,
        )
        if gfb is not None and hasattr(self, "_telemetry"):
            qdes_list = self._telemetry.get("q_des_29")
            if qdes_list:
                self._b2_s0_last_q_des_29 = np.asarray(qdes_list[-1], dtype=np.float64)
        if isinstance(info, dict) and info.get("stepped", True):
            qh = getattr(self, "_b2_s0_traj_qpos_hash", None)
            vh = getattr(self, "_b2_s0_traj_qvel_hash", None)
            data = getattr(getattr(self, "_env", None), "_data", None)
            if qh is not None and vh is not None and data is not None and hasattr(data, "qpos") and hasattr(data, "qvel"):
                qb = np.ascontiguousarray(data.qpos, dtype=np.float64).tobytes()
                vb = np.ascontiguousarray(data.qvel, dtype=np.float64).tobytes()
                qh.update(qb)
                vh.update(vb)
                self._b2_s0_traj_ticks = int(getattr(self, "_b2_s0_traj_ticks", 0)) + 1
                self._b2_s0_last_qpos_sha256 = hashlib.sha256(qb).hexdigest()
                self._b2_s0_last_qvel_sha256 = hashlib.sha256(vb).hexdigest()
        return info

    def _seal_trajectory_digest(sess: Any) -> dict[str, Any] | None:
        global _LAST_HRD_TRAJECTORY_DIGEST
        manifest = getattr(sess, "_b2_s0_adapter_manifest", None)
        qh = getattr(sess, "_b2_s0_traj_qpos_hash", None)
        vh = getattr(sess, "_b2_s0_traj_qvel_hash", None)
        if manifest is None or qh is None or vh is None:
            return None
        digest_payload = {
            "adapter_id": manifest["adapter_id"],
            "s0_fingerprint": manifest["s0_fingerprint"],
            "stepped_ticks": int(getattr(sess, "_b2_s0_traj_ticks", 0)),
            "trajectory_qpos_sha256": qh.hexdigest(),
            "trajectory_qvel_sha256": vh.hexdigest(),
            "final_qpos_sha256": getattr(sess, "_b2_s0_last_qpos_sha256", None),
            "final_qvel_sha256": getattr(sess, "_b2_s0_last_qvel_sha256", None),
        }
        sess._b2_s0_trajectory_digest = digest_payload
        _LAST_HRD_TRAJECTORY_DIGEST = dict(digest_payload)
        rec_dir = getattr(sess, "record_dir", None)
        if rec_dir is not None:
            rec_path = Path(rec_dir)
            if rec_path.is_dir():
                write_adapter_manifest(rec_path / "adapter_trajectory_digest.json", digest_payload)
        return digest_payload

    def patched_close_impl(self):
        _seal_trajectory_digest(self)
        if orig_close_impl is not None:
            return orig_close_impl(self)
        return super(_G1PlusRuntime, self)._close_impl()

    _ACTIVE_HRD_ADAPTER = config
    _G1PlusRuntime._init_policy = patched_init_policy
    _G1PlusRuntime._initial_hold = patched_initial_hold
    _G1PlusRuntime._prepare_motion = patched_prepare_motion
    _G1PlusRuntime._step_single_tick = patched_runtime_step_single_tick
    _G1PlusRuntime._close_impl = patched_close_impl
    _G1PlusControl._step_single_tick = patched_step_single_tick
    HarnessSession._apply_grip = patched_apply_grip
    HarnessSession._advance_hand_ramps = patched_advance_ramps
    HarnessSession._ensure_hand_posture = patched_ensure_posture
    _GazeCompiler.compile = patched_gaze_compile
    try:
        yield config
    finally:
        _ACTIVE_HRD_ADAPTER = None
        _G1PlusRuntime._init_policy = orig_init_policy
        _G1PlusRuntime._initial_hold = orig_initial_hold
        _G1PlusRuntime._prepare_motion = orig_prepare_motion
        if orig_runtime_step_single_tick is not None:
            _G1PlusRuntime._step_single_tick = orig_runtime_step_single_tick
        elif hasattr(_G1PlusRuntime, "_step_single_tick"):
            delattr(_G1PlusRuntime, "_step_single_tick")
        if orig_close_impl is not None:
            _G1PlusRuntime._close_impl = orig_close_impl
        elif hasattr(_G1PlusRuntime, "_close_impl"):
            delattr(_G1PlusRuntime, "_close_impl")
        _G1PlusControl._step_single_tick = orig_step_single_tick
        HarnessSession._apply_grip = orig_apply_grip
        HarnessSession._advance_hand_ramps = orig_advance_ramps
        HarnessSession._ensure_hand_posture = orig_ensure_posture
        _GazeCompiler.compile = orig_gaze_compile


_INSTALLED_HRD_CONFIG: B2S0AdapterConfig | None = None
_INSTALLED_HRD_CTX: Any = None


def _clear_lazy_hrd_finders() -> None:
    """Remove any pending lazy HRD meta_path finders (prevents re-entrancy)."""
    sys.meta_path[:] = [
        finder for finder in sys.meta_path if not getattr(finder, "_is_hrd_b2_s0_lazy_finder", False)
    ]


def install_hrd_b2_s0_adapter_global(config: B2S0AdapterConfig) -> None:
    """Install the B2+S0 adapter process-wide (used by subprocess `sitecustomize.py` hooks)."""
    global _INSTALLED_HRD_CONFIG, _INSTALLED_HRD_CTX
    if _INSTALLED_HRD_CONFIG == config:
        _clear_lazy_hrd_finders()
        return
    if _INSTALLED_HRD_CONFIG is not None:
        raise RuntimeError(
            f"HRD B2+S0 adapter already installed with {_INSTALLED_HRD_CONFIG.to_json()}, "
            f"cannot switch to {config.to_json()}"
        )
    # Remove any registered lazy sitecustomize/env finders BEFORE activating so
    # importing `hrd.g1plus.session` inside `activate_hrd_b2_s0_adapter` cannot
    # re-enter `install_hrd_b2_s0_adapter_global`.
    _clear_lazy_hrd_finders()
    ctx = activate_hrd_b2_s0_adapter(config)
    ctx.__enter__()
    _INSTALLED_HRD_CTX = ctx
    _INSTALLED_HRD_CONFIG = config


def install_hrd_b2_s0_adapter_from_env(env_var: str = ENV_ADAPTER_SPEC) -> B2S0AdapterConfig | None:
    """Install a lazy zero-overhead `sys.meta_path` hook when `HRD_B2_S0_ADAPTER_SPEC` is set.

    Guarantees identical live and fresh-subprocess cold-replay execution for both LML and Dojo
    without adding startup overhead to helper subprocesses that never import `hrd.g1plus.session`.
    """
    config = B2S0AdapterConfig.from_env(env_var)
    if config is None:
        return None
    if _INSTALLED_HRD_CONFIG == config:
        _clear_lazy_hrd_finders()
        return config
    if "hrd.g1plus.session" in sys.modules:
        install_hrd_b2_s0_adapter_global(config)
        return config

    class _PostImportLoader(importlib.abc.Loader):
        def __init__(self, orig_loader: Any, cfg: B2S0AdapterConfig):
            self._orig = orig_loader
            self._cfg = cfg

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            _clear_lazy_hrd_finders()
            install_hrd_b2_s0_adapter_global(self._cfg)

    class _LazyFinder(importlib.abc.MetaPathFinder):
        _is_hrd_b2_s0_lazy_finder = True

        def __init__(self, cfg: B2S0AdapterConfig):
            self._cfg = cfg
            self._active = False

        def find_spec(self, fullname, path, target=None):
            if fullname != "hrd.g1plus.session" or self._active:
                return None
            self._active = True
            try:
                for finder in list(sys.meta_path):
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        # Remove on exec_module (or explicit install), not on
                        # find_spec(), so importlib.util.find_spec() never
                        # silently disarms the lazy hook.
                        spec.loader = _PostImportLoader(spec.loader, self._cfg)
                        return spec
                return None
            finally:
                self._active = False

    for finder in sys.meta_path:
        if getattr(finder, "_is_hrd_b2_s0_lazy_finder", False) and getattr(finder, "_cfg", None) == config:
            return config
    _clear_lazy_hrd_finders()
    sys.meta_path.insert(0, _LazyFinder(config))
    return config


def verify_import_provenance() -> None:
    """Verify imported compiler, locomotion, and preview modules match the exact files hashed in s0_fingerprint."""
    import inspect
    import s0_bridge.agent_api.motion_preview as mp_mod
    import s0_data.agent_synth.core.locomotion as loco_mod
    import s0_data.agent_synth.online as online_mod

    repo_root = Path(__file__).resolve().parents[2]
    expected = {
        "s0_bridge.agent_api.motion_preview": (mp_mod, repo_root / "s0_bridge" / "agent_api" / "motion_preview.py"),
        "s0_data.agent_synth.online": (online_mod, repo_root / "s0_data" / "agent_synth" / "online.py"),
        "s0_data.agent_synth.core.locomotion": (loco_mod, repo_root / "s0_data" / "agent_synth" / "core" / "locomotion.py"),
    }
    for name, (mod, exp_path) in expected.items():
        actual = Path(inspect.getfile(mod)).resolve()
        target = exp_path.resolve()
        if actual != target:
            raise RuntimeError(
                f"Import provenance mismatch for {name}: imported {actual} != hashed checkout {target}. "
                "Ensure PYTHONPATH resolves the V7 s0_playground checkout before older checkouts."
            )


def load_and_lock_hrd_replay_config(
    replay_dir: str | Path,
    *,
    policy_yaml_override: str | Path | None = None,
    expected_config: B2S0AdapterConfig | None = None,
) -> tuple[B2S0AdapterConfig, dict[str, Any]]:
    """Load, verify, and fingerprint-lock an HRD recording's private `adapter_manifest.json` sidecar.

    Fails closed if the sidecar is missing, corrupted, inconsistent with `expected_config`, or
    does not match the live policy ONNX/YAML and adapter/preview/compiler/locomotion code digests.
    """
    sidecar_path = Path(replay_dir) / "adapter_manifest.json"
    if not sidecar_path.is_file():
        raise ValueError(f"Missing required HRD provenance sidecar: {sidecar_path}")
    try:
        recorded = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable HRD provenance sidecar {sidecar_path}: {exc}") from exc
    if not isinstance(recorded, dict):
        raise ValueError(f"Expected dict in HRD provenance sidecar {sidecar_path}")
    if "s0_fingerprint" not in recorded or not isinstance(recorded["s0_fingerprint"], str):
        raise ValueError(f"HRD provenance sidecar {sidecar_path} lacks s0_fingerprint")

    eff_yaml = policy_yaml_override if policy_yaml_override is not None else recorded.get("policy_yaml")
    if eff_yaml is None:
        raise ValueError(f"HRD provenance sidecar {sidecar_path} lacks policy_yaml and no override was given")

    locked_cfg = B2S0AdapterConfig(
        adapter_id=str(recorded.get("adapter_id", ADAPTER_ID)),
        release_mode_variant=str(recorded["release_mode_variant"]),
        reference_mode=str(recorded["reference_mode"]),
        g1_plus_flow=bool(recorded["g1_plus_flow"]),
        policy_yaml=str(Path(eff_yaml).expanduser().resolve()),
        expected_s0_fingerprint=recorded["s0_fingerprint"],
    )
    if expected_config is not None:
        if not isinstance(expected_config, B2S0AdapterConfig):
            raise TypeError(f"Expected B2S0AdapterConfig, got {type(expected_config).__name__}")
        if expected_config.release_mode_variant != locked_cfg.release_mode_variant:
            raise ValueError(
                f"HRD replay release_mode_variant mismatch: expected={expected_config.release_mode_variant!r} "
                f"vs recorded={locked_cfg.release_mode_variant!r}"
            )
        if expected_config.reference_mode != locked_cfg.reference_mode:
            raise ValueError(
                f"HRD replay reference_mode mismatch: expected={expected_config.reference_mode!r} "
                f"vs recorded={locked_cfg.reference_mode!r}"
            )
        if expected_config.resolved_g1_plus_flow != locked_cfg.resolved_g1_plus_flow:
            raise ValueError(
                f"HRD replay g1_plus_flow mismatch: expected={expected_config.resolved_g1_plus_flow!r} "
                f"vs recorded={locked_cfg.resolved_g1_plus_flow!r}"
            )
        if expected_config.policy_yaml is not None:
            exp_yaml = Path(expected_config.policy_yaml).expanduser().resolve()
            if exp_yaml != Path(locked_cfg.policy_yaml).resolve():
                raise ValueError(
                    f"HRD replay policy_yaml mismatch: expected={exp_yaml} vs recorded={locked_cfg.policy_yaml}"
                )
        if (
            expected_config.expected_s0_fingerprint is not None
            and expected_config.expected_s0_fingerprint != locked_cfg.expected_s0_fingerprint
        ):
            raise ValueError(
                f"HRD replay expected_s0_fingerprint mismatch: expected={expected_config.expected_s0_fingerprint} "
                f"vs recorded={locked_cfg.expected_s0_fingerprint}"
            )

    verify_import_provenance()
    live_manifest = locked_cfg.manifest_metadata()
    verify_adapter_manifest(recorded, live_manifest)
    return locked_cfg, live_manifest


def _load_trajectory_digest(directory: Path) -> dict[str, Any]:
    path = directory / "adapter_trajectory_digest.json"
    if not path.is_file():
        raise ValueError(f"Missing required HRD trajectory digest sidecar: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable HRD trajectory digest sidecar {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in HRD trajectory digest sidecar {path}")
    required = (
        "adapter_id",
        "s0_fingerprint",
        "stepped_ticks",
        "trajectory_qpos_sha256",
        "trajectory_qvel_sha256",
        "final_qpos_sha256",
        "final_qvel_sha256",
    )
    for key in required:
        if key not in data or data[key] is None:
            raise ValueError(f"HRD trajectory digest {path} missing required field {key!r}")
    if not isinstance(data["stepped_ticks"], int) or isinstance(data["stepped_ticks"], bool) or data["stepped_ticks"] <= 0:
        raise ValueError(f"HRD trajectory digest {path} has invalid stepped_ticks={data['stepped_ticks']!r}")
    return data


def _verify_trajectory_digest_equal(recorded: dict[str, Any], replayed: dict[str, Any], result: Any = None) -> None:
    fields = (
        "adapter_id",
        "s0_fingerprint",
        "stepped_ticks",
        "trajectory_qpos_sha256",
        "trajectory_qvel_sha256",
        "final_qpos_sha256",
        "final_qvel_sha256",
    )
    for key in fields:
        if recorded.get(key) != replayed.get(key):
            raise ValueError(
                f"HRD cold replay trajectory divergence on {key}: recorded={recorded.get(key)!r} "
                f"vs replayed={replayed.get(key)!r}"
            )
    if isinstance(result, dict):
        for key in ("final_qpos_sha256", "final_qvel_sha256"):
            if key in result and result[key] != recorded[key]:
                raise ValueError(
                    f"HRD cold replay return digest divergence on {key}: recorded={recorded[key]!r} "
                    f"vs result={result[key]!r}"
                )


def run_hrd_cold_replay_verified(
    replay_dir: str | Path,
    *,
    backend: str = "lml",
    expected_config: B2S0AdapterConfig | None = None,
    policy_yaml_override: str | Path | None = None,
    **replay_kwargs: Any,
) -> Any:
    """Adapter-owned fail-closed HRD cold-replay entry point for LML and Dojo (zero edits to `src/hrd/`).

    Reads and cryptographically verifies `<replay_dir>/adapter_manifest.json` AND
    `<replay_dir>/adapter_trajectory_digest.json` BEFORE initializing the simulator, locks
    `expected_s0_fingerprint`, activates the exact recorded adapter config, enforces strict
    dispatch arguments (`dojo_g1_plus`/B2/H3, exact `source`/`replay_dir`/`policy_yaml`), and
    asserts bit-exact per-tick `qpos`/`qvel` trajectory digest equality after replay completes.
    """
    global _LAST_HRD_TRAJECTORY_DIGEST
    if backend not in ("lml", "dojo"):
        raise ValueError(f"Unknown HRD replay backend {backend!r}; expected 'lml' or 'dojo'")
    replay_path = Path(replay_dir).resolve()
    locked_cfg, _ = load_and_lock_hrd_replay_config(
        replay_path,
        policy_yaml_override=policy_yaml_override,
        expected_config=expected_config,
    )
    recorded_digest = _load_trajectory_digest(replay_path)
    if recorded_digest["s0_fingerprint"] != locked_cfg.expected_s0_fingerprint:
        raise ValueError(
            f"HRD trajectory digest s0_fingerprint mismatch: digest={recorded_digest['s0_fingerprint']} "
            f"vs manifest={locked_cfg.expected_s0_fingerprint}"
        )

    out_dir: Path | None = None
    if backend == "lml":
        if "policy_yaml" in replay_kwargs:
            arg_py = replay_kwargs["policy_yaml"]
            if arg_py is None or Path(arg_py).expanduser().resolve() != Path(locked_cfg.policy_yaml).resolve():
                raise ValueError(
                    f"LML policy_yaml conflict: argument={arg_py!r} vs recorded={locked_cfg.policy_yaml}"
                )
        if "obs_audit_mode" in replay_kwargs and replay_kwargs["obs_audit_mode"] not in (None, "B2"):
            raise ValueError(
                f"LML verified replay requires obs_audit_mode='B2', got {replay_kwargs['obs_audit_mode']!r}"
            )
        replay_kwargs["replay_dir"] = replay_path
        replay_kwargs["policy_yaml"] = locked_cfg.policy_yaml
        replay_kwargs["obs_audit_mode"] = "B2"
        if replay_kwargs.get("record_dir") is not None:
            out_dir = Path(replay_kwargs["record_dir"]).expanduser().resolve()
    else:
        if "source" in replay_kwargs:
            arg_src = replay_kwargs["source"]
            if arg_src is None or Path(arg_src).expanduser().resolve() != replay_path:
                raise ValueError(
                    f"Dojo source conflict: argument={arg_src!r} vs verified={replay_path}"
                )
        args = replay_kwargs.get("args")
        if args is None:
            raise ValueError("Dojo backend requires `args` (with condition, policy_yaml, obs_audit_mode, tool_profile)")
        if getattr(args, "condition", None) != "dojo_g1_plus":
            raise ValueError(
                f"Dojo verified replay requires args.condition='dojo_g1_plus', got {getattr(args, 'condition', None)!r}"
            )
        if getattr(args, "obs_audit_mode", None) != "B2":
            raise ValueError(
                f"Dojo verified replay requires args.obs_audit_mode='B2', got {getattr(args, 'obs_audit_mode', None)!r}"
            )
        if getattr(args, "tool_profile", None) != "h3":
            raise ValueError(
                f"Dojo verified replay requires args.tool_profile='h3', got {getattr(args, 'tool_profile', None)!r}"
            )
        args_yaml = getattr(args, "policy_yaml", None)
        if args_yaml is None or Path(args_yaml).expanduser().resolve() != Path(locked_cfg.policy_yaml).resolve():
            raise ValueError(
                f"Dojo replay args.policy_yaml mismatch: {args_yaml!r} vs recorded {locked_cfg.policy_yaml}"
            )
        replay_kwargs["source"] = replay_path
        if replay_kwargs.get("path") is not None:
            out_dir = Path(replay_kwargs["path"]).expanduser().resolve()

    if out_dir is not None and out_dir == replay_path:
        raise ValueError(
            f"HRD replay output directory cannot alias source replay_dir: {out_dir}"
        )

    _LAST_HRD_TRAJECTORY_DIGEST = None

    def _dispatch_replay() -> Any:
        if backend == "lml":
            from hrd.g1plus.session import cold_replay

            return cold_replay(**replay_kwargs)
        from hrd.dojo.runner import _play

        return _play(**replay_kwargs)

    if _ACTIVE_HRD_ADAPTER is not None:
        # Process already has a globally installed adapter (e.g. sitecustomize hook
        # already fired). Check structural compatibility first, then verify live
        # s0_fingerprint equality; fail closed with RuntimeError on any conflict.
        conflict = (
            _ACTIVE_HRD_ADAPTER.adapter_id != locked_cfg.adapter_id
            or _ACTIVE_HRD_ADAPTER.release_mode_variant != locked_cfg.release_mode_variant
            or _ACTIVE_HRD_ADAPTER.reference_mode != locked_cfg.reference_mode
            or _ACTIVE_HRD_ADAPTER.resolved_g1_plus_flow != locked_cfg.resolved_g1_plus_flow
            or (
                _ACTIVE_HRD_ADAPTER.policy_yaml is not None
                and Path(_ACTIVE_HRD_ADAPTER.policy_yaml).resolve() != Path(locked_cfg.policy_yaml).resolve()
            )
        )
        if not conflict:
            try:
                active_fp = _ACTIVE_HRD_ADAPTER.manifest_metadata(
                    policy_yaml_override=locked_cfg.policy_yaml
                )["s0_fingerprint"]
                conflict = active_fp != locked_cfg.expected_s0_fingerprint
            except ValueError:
                conflict = True
        if conflict:
            raise RuntimeError(
                f"Cannot run verified HRD cold replay: active global HRD adapter "
                f"({_ACTIVE_HRD_ADAPTER.to_json()}) conflicts with recorded locked config ({locked_cfg.to_json()})"
            )
        _clear_lazy_hrd_finders()
        result = _dispatch_replay()
    else:
        with activate_hrd_b2_s0_adapter(locked_cfg):
            result = _dispatch_replay()

    if _LAST_HRD_TRAJECTORY_DIGEST is None:
        raise ValueError(
            "HRD cold replay completed without sealing a fresh in-memory trajectory digest; "
            "cannot verify 0.0 trajectory equality"
        )
    replayed_digest = dict(_LAST_HRD_TRAJECTORY_DIGEST)
    if out_dir is not None and (out_dir / "adapter_trajectory_digest.json").is_file():
        disk_digest = _load_trajectory_digest(out_dir)
        if disk_digest != replayed_digest:
            raise ValueError("HRD replay trajectory digest on disk conflicts with in-memory sealed digest")

    _verify_trajectory_digest_equal(recorded_digest, replayed_digest, result=result)
    return result


__all__ = [
    "ADAPTER_ID",
    "ENV_ADAPTER_SPEC",
    "REFERENCE_MODES",
    "RELEASE_MODE_VARIANTS",
    "RELEASE_PROFILES",
    "B2S0AdapterConfig",
    "ReleaseProfile",
    "activate_hrd_b2_s0_adapter",
    "build_g1_plus_preview",
    "compute_s0_fingerprint",
    "eval_v6_open_ramp",
    "get_hrd_adapter_stats",
    "get_last_hrd_trajectory_digest",
    "get_session_adapter_manifest",
    "install_hrd_b2_s0_adapter_from_env",
    "install_hrd_b2_s0_adapter_global",
    "is_pure_grip_command",
    "load_and_lock_hrd_replay_config",
    "min_jerk",
    "monotonic_open_target_public",
    "quat_slerp_vec_wxyz",
    "reset_hrd_adapter_stats",
    "resolve_release_variant",
    "run_hrd_cold_replay_verified",
    "sha256_file",
    "smooth_pure_grip_trajectory",
    "verify_adapter_manifest",
    "verify_import_provenance",
    "write_adapter_manifest",
]
