"""Route B: Global-Aware Sparse5 (T10) runtime localization estimator & B2-Loc adapter.

Zero modifications to frozen V7 `b2_s0_adapter.py`. Layers cleanly on top of
`RouteAAdapterConfig` / `B2S0AdapterConfig` and reuses Route A's packet-only
`SimulatedLocalizationFeed` and `_StanceOdometry` fusion geometry.

Key invariant: `GlobalLocEstimator` consumes ONLY validated `LocalizationPacket`
objects, 29-DoF joint encoders, and IMU attitude. Simulator world pelvis truth
stays strictly on the simulator side of the runtime boundary (`web/session.py`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from s0_bridge.agent_api.global_feedback import (
    DT,
    GlobalFeedbackConfig,
    LocalizationPacket,
    SimulatedLocalizationFeed,
    _packet_is_valid_fresh,
    _rot2d,
    _wrap_angle,
)
from s0_bridge.agent_api.motion_preview import _StanceOdometry
from s0_bridge.runtime.b2_s0_adapter import (
    ADAPTER_ID,
    B2S0AdapterConfig,
    ENV_ADAPTER_SPEC,
    _FINGERPRINT_FIELDS,
    _canonical_sha256,
    sha256_file,
)
from s0_bridge.runtime.route_a_adapter import (
    RouteAAdapterConfig,
    _ROUTE_A_EXTRA_FIELDS,
    make_adapter_config,
    verify_route_a_manifest,
)

POLICY_LOC_MODES = (
    "none",
    "relocate",
    "oracle_sim",
    "superodom_nominal",
    "superodom_stress",
    "superodom_dropout",
    "superodom_jump",
)


def _feed_mode(policy_loc_mode: str) -> str:
    if policy_loc_mode in ("none", "relocate"):
        return "none"
    return policy_loc_mode


def build_policy_loc_config(
    policy_loc_mode: str = "superodom_nominal",
    *,
    freshness_ms: float = 100.0,
    seed_offset: int = 0,
    delay_ticks_override: int | None = None,
    xy_scale_override_m: float | None = None,
    yaw_bias_deg_override: float | None = None,
) -> GlobalFeedbackConfig:
    """Build a `GlobalFeedbackConfig` carrying localization sensor parameters for Route B."""
    if policy_loc_mode not in POLICY_LOC_MODES:
        raise ValueError(f"Unknown policy_loc_mode {policy_loc_mode!r}; expected {POLICY_LOC_MODES}")
    return GlobalFeedbackConfig(
        localization_mode=_feed_mode(policy_loc_mode),
        enable_root_feedback=False,
        enable_wrist_feedback=False,
        loc_freshness_ms=float(freshness_ms),
        loc_seed_offset=int(seed_offset),
        loc_delay_ticks_override=delay_ticks_override,
        loc_xy_scale_override_m=xy_scale_override_m,
        loc_yaw_bias_deg_override=yaw_bias_deg_override,
    )


class GlobalLocEstimator:
    """Packet-only 50 Hz localization estimator producing `global_loc [9]` for DeploySparse5.

    Output vector `global_loc` (in the command/reference frame of `ref_kp`):
        [0:3] p_est:        command-anchored fused pelvis XYZ (m)
        [3:6] v_est:        jump-immune smoothed pelvis linear velocity (m/s)
        [6]   yaw_err_rad:  fused localization yaw error minus IMU yaw (rad)
        [7]   loc_valid:    1.0 when fresh & active, 0.0 during dropout or Re-locate
        [8]   loc_age_norm: clip(age_ms / freshness_ms, 0, 1) when valid, else 1.0
    """

    def __init__(
        self,
        model: mj.MjModel,
        bodies: list[int] | tuple[int, ...],
        encoders: np.ndarray | list[int],
        *,
        policy_loc_mode: str = "superodom_nominal",
        config: GlobalFeedbackConfig | None = None,
    ) -> None:
        if policy_loc_mode not in POLICY_LOC_MODES:
            raise ValueError(f"Unknown policy_loc_mode {policy_loc_mode!r}; expected {POLICY_LOC_MODES}")
        self.policy_loc_mode = policy_loc_mode
        self.cfg = config if config is not None else build_policy_loc_config(policy_loc_mode)
        self.odom = _StanceOdometry(model, bodies, encoders)
        self.reset()

    @property
    def fused_pos_xy(self) -> np.ndarray | None:
        return None if self._fused_pos is None else self._fused_pos[:2].copy()

    def reset(self, seed: int = 0) -> None:
        del seed
        self.odom.reset()
        self._fused_pos: np.ndarray | None = None
        self._prev_fused_pos: np.ndarray | None = None
        self._fused_yaw_err: float = 0.0
        self._prev_leg_pos: np.ndarray | None = None
        self._vel_filt = np.zeros(3, dtype=np.float64)
        self._leg_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=64)
        self._last_loc_seq: int = -1
        self._loc_fresh: bool = False

        self._exposure_ref_xy: np.ndarray | None = None
        self._exposure_loc_xy: np.ndarray | None = None
        self._cmd_ref_origin_xy: np.ndarray | None = None
        self._cmd_loc_origin_xy: np.ndarray | None = None
        self._cum_jump_xy = np.zeros(2, dtype=np.float64)
        self._needs_cmd_anchor: bool = True

        self.stats: dict[str, Any] = {
            "ticks": 0,
            "loc_fresh_ticks": 0,
            "loc_dropout_ticks": 0,
            "loc_jump_clamps": 0,
            "max_loc_innovation_mm": 0.0,
            "max_e_root_mm": 0.0,
        }

    def _leg_pos_in_ep_frame(
        self, q_29: np.ndarray, attitude: np.ndarray, frame_yaw_offset_rad: float
    ) -> np.ndarray:
        """Compute stance-odometry pelvis position expressed in the episode frame O."""
        leg_pos = self.odom.update(q_29, attitude).copy()
        if abs(frame_yaw_offset_rad) > 1e-9:
            leg_pos[:2] = _rot2d(-frame_yaw_offset_rad) @ leg_pos[:2]
        return leg_pos

    def on_exposure(
        self,
        ref_pelvis_xy: np.ndarray | None = None,
        *,
        q_29: np.ndarray | None = None,
        attitude: np.ndarray | None = None,
        frame_yaw_offset_rad: float = 0.0,
    ) -> None:
        if self._fused_pos is not None:
            loc_xy = self._fused_pos[:2].copy()
            # Advance fused_pos by post-physics leg-FK delta if exposure occurs right after b.step()
            # so loc_xy and ref_pelvis_xy are sampled at the exact same physical instant (no 1-tick skew).
            if q_29 is not None and attitude is not None and self._prev_leg_pos is not None:
                cur_leg = self.odom.update(q_29, attitude).copy()
                if abs(frame_yaw_offset_rad) > 1e-9:
                    cur_leg[:2] = _rot2d(-frame_yaw_offset_rad) @ cur_leg[:2]
                loc_xy = loc_xy + (cur_leg[:2] - self._prev_leg_pos[:2])
            self._exposure_loc_xy = loc_xy
            self._exposure_ref_xy = (
                None if ref_pelvis_xy is None else np.asarray(ref_pelvis_xy, dtype=np.float64).copy()
            )

    def set_exposure_anchor(
        self,
        loc_xy: np.ndarray | None,
        ref_xy: np.ndarray | None,
        *,
        jump_xy_at_exposure: np.ndarray | None = None,
    ) -> None:
        if loc_xy is None:
            self._exposure_loc_xy = None
        else:
            adj = np.asarray(loc_xy, dtype=np.float64).copy()
            if jump_xy_at_exposure is not None:
                adj = adj + (self._cum_jump_xy - np.asarray(jump_xy_at_exposure, dtype=np.float64))
            self._exposure_loc_xy = adj
        self._exposure_ref_xy = None if ref_xy is None else np.asarray(ref_xy, dtype=np.float64).copy()

    def begin(self, command: dict[str, Any], *, use_exposure_anchor: bool = False) -> bool:
        """Return True when a new XY origin supersedes policy-side bias estimates."""
        cmd = command if isinstance(command, dict) else {}
        pure_gaze = (
            cmd.get("gaze") is not None
            and set(cmd.keys()) <= {"gaze", "duration_s", "wait_s", "observe_at", "pause_after_observe"}
        )
        if pure_gaze:
            return False
        if use_exposure_anchor and self._exposure_loc_xy is not None:
            self._cmd_loc_origin_xy = self._exposure_loc_xy.copy()
            self._cmd_ref_origin_xy = (
                None if self._exposure_ref_xy is None else self._exposure_ref_xy.copy()
            )
            self._needs_cmd_anchor = self._cmd_ref_origin_xy is None
            self._exposure_loc_xy = None
            self._exposure_ref_xy = None
        else:
            self._cmd_loc_origin_xy = None
            self._cmd_ref_origin_xy = None
            self._needs_cmd_anchor = True
        return True

    def _leg_pos_at_time(self, timestamp_s: float, fallback: np.ndarray) -> np.ndarray:
        if not self._leg_hist:
            return fallback
        best_pos = fallback
        best_dt = float("inf")
        for t_h, p_h in self._leg_hist:
            dt = abs(t_h - timestamp_s)
            if dt < best_dt:
                best_dt = dt
                best_pos = p_h
        return best_pos

    def step(
        self,
        q_29: np.ndarray,
        attitude: np.ndarray,
        ref_pelvis_xyz: np.ndarray,
        *,
        loc_packet: LocalizationPacket,
        sim_time_s: float = 0.0,
        frame_yaw_offset_rad: float = 0.0,
    ) -> np.ndarray:
        """Advance fusion by one 50 Hz tick and return `global_loc` (9,) float32."""
        self.stats["ticks"] += 1
        ref_p = np.asarray(ref_pelvis_xyz, dtype=np.float64).reshape(3)

        # Pure Re-locate / disabled mode: emit strict loc_valid=0.0, age=1.0
        if self.policy_loc_mode in ("none", "relocate"):
            self.stats["loc_dropout_ticks"] += 1
            out = np.zeros(9, dtype=np.float32)
            out[0:3] = ref_p.astype(np.float32)
            out[7] = 0.0
            out[8] = 1.0
            return out

        leg_pos = self._leg_pos_in_ep_frame(q_29, attitude, frame_yaw_offset_rad)
        self._leg_hist.append((float(sim_time_s), leg_pos.copy()))

        fresh = _packet_is_valid_fresh(loc_packet, self.cfg.loc_freshness_ms)
        was_fresh = self._loc_fresh
        self._loc_fresh = fresh

        if self._fused_pos is None:
            if fresh:
                self._fused_pos = loc_packet.pos_O.copy()
                self._fused_yaw_err = float(loc_packet.yaw_err_rad)
                self._last_loc_seq = loc_packet.seq
            else:
                self._fused_pos = leg_pos.copy()
                self._fused_yaw_err = 0.0
            self._prev_fused_pos = self._fused_pos.copy()
            self._prev_leg_pos = leg_pos.copy()
            vel_raw = np.zeros(3, dtype=np.float64)
        else:
            assert self._prev_leg_pos is not None
            d_leg = leg_pos - self._prev_leg_pos
            self._fused_pos[:2] += d_leg[:2]
            self._fused_pos[2] = leg_pos[2]
            self._prev_leg_pos = leg_pos.copy()
            vel_raw = d_leg / DT

        if fresh:
            self.stats["loc_fresh_ticks"] += 1
            is_new_packet = loc_packet.seq != self._last_loc_seq
            if self.policy_loc_mode == "oracle_sim":
                prev_f = self._fused_pos.copy() if self._prev_fused_pos is None else self._prev_fused_pos
                self._fused_pos = loc_packet.pos_O.copy()
                self._fused_yaw_err = 0.0
                self._last_loc_seq = loc_packet.seq
                vel_raw = (self._fused_pos - prev_f) / DT
            elif is_new_packet:
                leg_at_pkt = self._leg_pos_at_time(loc_packet.timestamp_s, leg_pos)
                d_leg_since_pkt = leg_pos[:2] - leg_at_pkt[:2]
                pred_pos_now = loc_packet.pos_O.copy()
                pred_pos_now[:2] += d_leg_since_pkt

                innov = pred_pos_now - self._fused_pos
                innov_xy_mm = float(np.linalg.norm(innov[:2]) * 1000.0)
                if innov_xy_mm > self.stats["max_loc_innovation_mm"]:
                    self.stats["max_loc_innovation_mm"] = round(innov_xy_mm, 3)

                if was_fresh and innov_xy_mm > 30.0:
                    # SLAM relocalization frame jump: absorb into command/exposure anchors
                    self.stats["loc_jump_clamps"] += 1
                    self._cum_jump_xy = self._cum_jump_xy + innov[:2]
                    self._fused_pos[:2] = pred_pos_now[:2].copy()
                    if self._cmd_loc_origin_xy is not None:
                        self._cmd_loc_origin_xy = self._cmd_loc_origin_xy + innov[:2]
                    if self._exposure_loc_xy is not None:
                        self._exposure_loc_xy = self._exposure_loc_xy + innov[:2]
                else:
                    step_xy = self.cfg.loc_alpha * innov[:2]
                    step_norm = float(np.linalg.norm(step_xy))
                    if step_norm > self.cfg.loc_max_jump_step_m:
                        step_xy *= self.cfg.loc_max_jump_step_m / step_norm
                        self.stats["loc_jump_clamps"] += 1
                    self._fused_pos[:2] += step_xy
                    self._fused_pos[2] += float(np.clip(0.25 * innov[2], -0.002, 0.002))

                dyaw = _wrap_angle(float(loc_packet.yaw_err_rad) - self._fused_yaw_err)
                dyaw_step = float(
                    np.clip(
                        self.cfg.loc_yaw_alpha * dyaw,
                        -self.cfg.loc_max_yaw_step_rad,
                        self.cfg.loc_max_yaw_step_rad,
                    )
                )
                self._fused_yaw_err = _wrap_angle(self._fused_yaw_err + dyaw_step)
                self._last_loc_seq = loc_packet.seq
        else:
            self.stats["loc_dropout_ticks"] += 1
            self._fused_yaw_err *= 0.96

        self._prev_fused_pos = self._fused_pos.copy()
        alpha_v = 1.0 if self.policy_loc_mode == "oracle_sim" else 0.5
        self._vel_filt += alpha_v * (np.clip(vel_raw, -3.0, 3.0) - self._vel_filt)

        if self._needs_cmd_anchor or self._cmd_ref_origin_xy is None or self._cmd_loc_origin_xy is None:
            self._cmd_ref_origin_xy = ref_p[:2].copy()
            if self._cmd_loc_origin_xy is None:
                self._cmd_loc_origin_xy = self._fused_pos[:2].copy()
            self._needs_cmd_anchor = False

        # Express fused pelvis position & velocity in the exact orientation frame of `ref_kp`
        delta_loc_xy = self._fused_pos[:2] - self._cmd_loc_origin_xy
        vel_frame = self._vel_filt.copy()
        if abs(frame_yaw_offset_rad) > 1e-9:
            R2 = _rot2d(frame_yaw_offset_rad)
            delta_loc_xy = R2 @ delta_loc_xy
            vel_frame[:2] = R2 @ vel_frame[:2]

        p_est = np.array(
            [
                self._cmd_ref_origin_xy[0] + delta_loc_xy[0],
                self._cmd_ref_origin_xy[1] + delta_loc_xy[1],
                self._fused_pos[2],
            ],
            dtype=np.float64,
        )
        e_mm = float(np.linalg.norm(p_est - ref_p) * 1000.0)
        if fresh and e_mm > self.stats["max_e_root_mm"]:
            self.stats["max_e_root_mm"] = round(e_mm, 3)

        loc_valid = 1.0 if fresh else 0.0
        age_norm = (
            float(np.clip(loc_packet.age_ms / max(self.cfg.loc_freshness_ms, 1e-3), 0.0, 1.0))
            if fresh
            else 1.0
        )

        out = np.empty(9, dtype=np.float32)
        out[0:3] = p_est.astype(np.float32)
        out[3:6] = np.clip(vel_frame, -3.0, 3.0).astype(np.float32)
        out[6] = float(self._fused_yaw_err)
        out[7] = float(loc_valid)
        out[8] = float(age_norm)
        return out


@dataclass(frozen=True)
class RouteBAdapterConfig(RouteAAdapterConfig):
    """Frozen-V7-compatible adapter config extended with Route B policy-internal global localization."""

    policy_loc_mode: str = "superodom_nominal"
    policy_loc_freshness_ms: float = 100.0
    policy_loc_seed_offset: int = 0
    policy_loc_delay_ticks_override: int | None = None
    policy_loc_xy_scale_override_m: float | None = None
    policy_loc_yaw_bias_deg_override: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.policy_loc_mode not in POLICY_LOC_MODES:
            raise ValueError(
                f"Unknown policy_loc_mode {self.policy_loc_mode!r}; expected {POLICY_LOC_MODES}"
            )
        if not (math.isfinite(self.policy_loc_freshness_ms) and self.policy_loc_freshness_ms > 0.0):
            raise ValueError("policy_loc_freshness_ms must be finite positive")
        if self.policy_loc_delay_ticks_override is not None and (
            not isinstance(self.policy_loc_delay_ticks_override, int)
            or isinstance(self.policy_loc_delay_ticks_override, bool)
            or self.policy_loc_delay_ticks_override < 0
        ):
            raise ValueError("policy_loc_delay_ticks_override must be a non-negative integer")
        if self.policy_loc_xy_scale_override_m is not None and (
            not math.isfinite(self.policy_loc_xy_scale_override_m) or self.policy_loc_xy_scale_override_m < 0.0
        ):
            raise ValueError("policy_loc_xy_scale_override_m must be finite non-negative")
        if self.policy_loc_yaw_bias_deg_override is not None and (
            not math.isfinite(self.policy_loc_yaw_bias_deg_override) or self.policy_loc_yaw_bias_deg_override < 0.0
        ):
            raise ValueError("policy_loc_yaw_bias_deg_override must be finite non-negative")

    @property
    def policy_loc_sensor_config(self) -> GlobalFeedbackConfig:
        return build_policy_loc_config(
            self.policy_loc_mode,
            freshness_ms=self.policy_loc_freshness_ms,
            seed_offset=self.policy_loc_seed_offset,
            delay_ticks_override=self.policy_loc_delay_ticks_override,
            xy_scale_override_m=self.policy_loc_xy_scale_override_m,
            yaw_bias_deg_override=self.policy_loc_yaw_bias_deg_override,
        )

    @property
    def deployable_b2_loc(self) -> bool:
        if not self.policy_loc_sensor_config.deployable_b2_loc:
            return False
        if self.global_feedback is not None:
            return GlobalFeedbackConfig.from_dict(self.global_feedback).deployable_b2_loc
        return True

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["policy_loc_mode"] = self.policy_loc_mode
        out["policy_loc_freshness_ms"] = self.policy_loc_freshness_ms
        out["policy_loc_seed_offset"] = self.policy_loc_seed_offset
        if self.policy_loc_delay_ticks_override is not None:
            out["policy_loc_delay_ticks_override"] = self.policy_loc_delay_ticks_override
        if self.policy_loc_xy_scale_override_m is not None:
            out["policy_loc_xy_scale_override_m"] = self.policy_loc_xy_scale_override_m
        if self.policy_loc_yaw_bias_deg_override is not None:
            out["policy_loc_yaw_bias_deg_override"] = self.policy_loc_yaw_bias_deg_override
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> B2S0AdapterConfig:
        if not isinstance(data, dict):
            raise ValueError("Expected adapter config dict")
        if "policy_loc_mode" not in data:
            return RouteAAdapterConfig.from_dict(data)
        allowed = {
            "adapter_id",
            "release_mode_variant",
            "reference_mode",
            "g1_plus_flow",
            "policy_yaml",
            "expected_s0_fingerprint",
            "global_feedback",
            "policy_loc_mode",
            "policy_loc_freshness_ms",
            "policy_loc_seed_offset",
            "policy_loc_delay_ticks_override",
            "policy_loc_xy_scale_override_m",
            "policy_loc_yaw_bias_deg_override",
        }
        extra = set(data) - allowed
        if extra:
            raise ValueError(f"Unknown Route B adapter config fields: {sorted(extra)}")
        return cls(
            adapter_id=str(data.get("adapter_id", ADAPTER_ID)),
            release_mode_variant=str(data.get("release_mode_variant", "v6.2")),
            reference_mode=str(data.get("reference_mode", "baseline")),
            g1_plus_flow=data.get("g1_plus_flow"),
            policy_yaml=data.get("policy_yaml"),
            expected_s0_fingerprint=data.get("expected_s0_fingerprint"),
            global_feedback=data.get("global_feedback"),
            policy_loc_mode=str(data["policy_loc_mode"]),
            policy_loc_freshness_ms=float(data.get("policy_loc_freshness_ms", 100.0)),
            policy_loc_seed_offset=int(data.get("policy_loc_seed_offset", 0)),
            policy_loc_delay_ticks_override=data.get("policy_loc_delay_ticks_override"),
            policy_loc_xy_scale_override_m=data.get("policy_loc_xy_scale_override_m"),
            policy_loc_yaw_bias_deg_override=data.get("policy_loc_yaw_bias_deg_override"),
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
        base_cfg = RouteAAdapterConfig(
            adapter_id=self.adapter_id,
            release_mode_variant=self.release_mode_variant,
            reference_mode=self.reference_mode,
            g1_plus_flow=self.g1_plus_flow,
            policy_yaml=self.policy_yaml,
            expected_s0_fingerprint=None,
            global_feedback=self.global_feedback,
        )
        base_meta = base_cfg.manifest_metadata(policy_yaml_override=policy_yaml_override)
        fp_payload: dict[str, Any] = {k: base_meta[k] for k in _FINGERPRINT_FIELDS}
        if self.global_feedback is not None:
            for k in _ROUTE_A_EXTRA_FIELDS:
                if k in base_meta:
                    fp_payload[k] = base_meta[k]
        fp_payload["policy_loc_mode"] = self.policy_loc_mode
        fp_payload["policy_loc_sensor"] = self.policy_loc_sensor_config.to_dict()
        fp_payload["route_b_adapter_code_sha256"] = sha256_file(Path(__file__).resolve())
        fp_payload["deployable_b2_loc"] = bool(self.deployable_b2_loc)
        fp = _canonical_sha256(fp_payload)
        if self.expected_s0_fingerprint is not None and fp != self.expected_s0_fingerprint:
            raise ValueError(
                f"Expected Route B s0_fingerprint mismatch: expected={self.expected_s0_fingerprint} vs live={fp}"
            )
        return {
            **fp_payload,
            "policy_yaml": base_meta["policy_yaml"],
            "policy_onnx": base_meta["policy_onnx"],
            "s0_fingerprint": fp,
        }


def verify_route_b_manifest(recorded: dict[str, Any] | None, live: dict[str, Any] | None) -> None:
    """Verify V7, Route A, or Route B adapter manifest with strict canonical SHA256 digest checks."""
    if not isinstance(recorded, dict) or not isinstance(live, dict):
        raise ValueError("Missing adapter_manifest for replay verification")
    if "policy_loc_mode" not in recorded and "policy_loc_mode" not in live:
        verify_route_a_manifest(recorded, live)
        return
    rb_fields = ("policy_loc_mode", "policy_loc_sensor", "route_b_adapter_code_sha256", "deployable_b2_loc")
    extra_ra = tuple(k for k in _ROUTE_A_EXTRA_FIELDS if k in recorded or k in live)
    payload_keys = (*_FINGERPRINT_FIELDS, *extra_ra, *rb_fields)
    # Deduplicate preserving order (deployable_b2_loc may appear in both)
    seen: set[str] = set()
    ordered_keys: list[str] = []
    for k in payload_keys:
        if k not in seen:
            seen.add(k)
            ordered_keys.append(k)
    missing = [k for k in (*ordered_keys, "s0_fingerprint") if k not in recorded]
    if missing:
        raise ValueError(f"Incomplete Route B adapter_manifest; missing {missing}")
    rec_payload = {k: recorded[k] for k in ordered_keys}
    recomputed = _canonical_sha256(rec_payload)
    if recomputed != recorded.get("s0_fingerprint"):
        raise ValueError("Recorded Route B adapter_manifest s0_fingerprint mismatch")
    live_payload = {k: live.get(k) for k in ordered_keys}
    if rec_payload != live_payload or recorded.get("s0_fingerprint") != live.get("s0_fingerprint"):
        raise ValueError("Route B adapter s0_fingerprint mismatch")


def resolve_eval_adapter(
    *,
    policy_yaml: str | Path | None = None,
    reference_mode: str = "baseline",
    route_a_arm: str | None = None,
    policy_loc_mode: str | None = None,
    b2_adapter_json: str | None = None,
) -> B2S0AdapterConfig:
    """Centralized fail-closed adapter resolver for Route A & Route B eval scripts.

    Rejects conflicting `b2_adapter_json` + (`route_a_arm` / `policy_loc_mode`) flags,
    and preserves `A0+` -> `flow_palm_v4` reference conditioning even when `policy_loc_mode` is set.
    """
    pol_str = None if policy_yaml is None else str(Path(policy_yaml).expanduser().resolve())
    if b2_adapter_json:
        if route_a_arm is not None or policy_loc_mode is not None:
            raise ValueError(
                "Cannot combine --b2-adapter-json with --route-a-arm or --policy-loc-mode; specify one source."
            )
        cfg = RouteBAdapterConfig.from_json(b2_adapter_json)
        if cfg.policy_yaml is None and pol_str is not None:
            cfg = replace(cfg, policy_yaml=pol_str)
        return cfg
    if policy_loc_mode is not None:
        base_cfg = make_adapter_config(
            arm=route_a_arm,
            policy_yaml=pol_str,
            reference_mode=reference_mode,
        )
        return RouteBAdapterConfig(
            adapter_id=base_cfg.adapter_id,
            release_mode_variant=base_cfg.release_mode_variant,
            reference_mode=base_cfg.reference_mode,
            g1_plus_flow=base_cfg.g1_plus_flow,
            policy_yaml=base_cfg.policy_yaml,
            global_feedback=getattr(base_cfg, "global_feedback", None),
            policy_loc_mode=policy_loc_mode,
        )
    return make_adapter_config(
        arm=route_a_arm,
        policy_yaml=pol_str,
        reference_mode=reference_mode,
    )


def build_policy_loc_estimator(
    model: mj.MjModel,
    bodies: list[int] | tuple[int, ...],
    encoders: np.ndarray | list[int],
    *,
    policy_loc_mode: str = "superodom_nominal",
    config: GlobalFeedbackConfig | None = None,
) -> tuple[GlobalLocEstimator, SimulatedLocalizationFeed]:
    cfg = config if config is not None else build_policy_loc_config(policy_loc_mode)
    est = GlobalLocEstimator(model, bodies, encoders, policy_loc_mode=policy_loc_mode, config=cfg)
    feed = SimulatedLocalizationFeed(cfg)
    return est, feed


def make_route_b_adapter(
    *,
    policy_loc_mode: str = "superodom_nominal",
    policy_yaml: str | Path | None = None,
    reference_mode: str = "baseline",
    global_feedback: dict[str, Any] | None = None,
    delay_ticks_override: int | None = None,
    xy_scale_override_m: float | None = None,
    yaw_bias_deg_override: float | None = None,
) -> RouteBAdapterConfig:
    pol_str = None if policy_yaml is None else str(Path(policy_yaml).expanduser().resolve())
    return RouteBAdapterConfig(
        release_mode_variant="v6.2",
        reference_mode=reference_mode,
        policy_yaml=pol_str,
        global_feedback=global_feedback,
        policy_loc_mode=policy_loc_mode,
        policy_loc_delay_ticks_override=delay_ticks_override,
        policy_loc_xy_scale_override_m=xy_scale_override_m,
        policy_loc_yaw_bias_deg_override=yaw_bias_deg_override,
    )
