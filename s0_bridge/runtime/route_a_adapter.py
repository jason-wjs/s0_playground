"""Isolated Route A B2-Loc adapter layered on top of byte-identical frozen V7 `b2_s0_adapter.py`.

When `global_feedback=None`, `make_adapter_config(...)` returns a plain frozen
`B2S0AdapterConfig` so `A0` (`649f64e1...`) and `A0+` (`cbf0ba49...`) keep 100%
byte-identical V7 provenance and `s0_fingerprint` without modifying `b2_s0_adapter.py`.

When `global_feedback` is enabled, `RouteAAdapterConfig` extends provenance with
`global_feedback`, `global_feedback_code_sha256`, `route_a_adapter_code_sha256`,
`localization_mode`, `deployable_b2_loc`, and `sim_sensor_boundary` metadata, and
wraps HRD `_G1PlusRuntime` (zero edits to `src/hrd/`) with:
  - Runtime-boundary `SimulatedLocalizationFeed` (packet-only controller boundary)
  - Direct `policy.step` target capture so anti-windup works even when Dojo sets `record_telemetry=False`
  - Pre-settle `_heading` frame alignment and live `neck.state()["yaw_deg"]` coupling
  - Deterministic per-episode noise seeding from episode/trial/initial-state provenance
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from s0_bridge.agent_api.global_feedback import (
    GlobalFeedbackConfig,
    build_global_feedback,
    build_localization_feed,
    route_a_arm_config,
)
from s0_bridge.runtime.b2_s0_adapter import (
    ADAPTER_ID,
    B2S0AdapterConfig,
    ENV_ADAPTER_SPEC,
    _FINGERPRINT_FIELDS,
    _canonical_sha256,
    activate_hrd_b2_s0_adapter,
    install_hrd_b2_s0_adapter_global,
    sha256_file,
    verify_adapter_manifest,
)

ROUTE_A_ADAPTER_ID = "g1plus_b2_s0_route_a_v1"
_ROUTE_A_EXTRA_FIELDS = (
    "global_feedback",
    "global_feedback_code_sha256",
    "route_a_adapter_code_sha256",
    "localization_mode",
    "deployable_b2_loc",
)


@dataclass(frozen=True)
class RouteAAdapterConfig(B2S0AdapterConfig):
    """Frozen-V7-compatible adapter config extended with Route A global localization feedback."""

    global_feedback: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.global_feedback is not None:
            gf = (
                self.global_feedback
                if isinstance(self.global_feedback, GlobalFeedbackConfig)
                else GlobalFeedbackConfig.from_dict(self.global_feedback)
            )
            object.__setattr__(self, "global_feedback", gf.to_dict())

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        if self.global_feedback is not None:
            out["global_feedback"] = dict(self.global_feedback)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> B2S0AdapterConfig:
        if not isinstance(data, dict):
            raise ValueError("Expected adapter config dict")
        if data.get("global_feedback") is None:
            clean = {k: v for k, v in data.items() if k != "global_feedback"}
            return B2S0AdapterConfig.from_dict(clean)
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
            raise ValueError(f"Unknown Route A adapter config fields: {sorted(extra)}")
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
        if self.global_feedback is None:
            return super().manifest_metadata(policy_yaml_override=policy_yaml_override)
        # Build base V7 provenance without triggering V7's expected_s0_fingerprint check first
        base_cfg = B2S0AdapterConfig(
            adapter_id=self.adapter_id,
            release_mode_variant=self.release_mode_variant,
            reference_mode=self.reference_mode,
            g1_plus_flow=self.g1_plus_flow,
            policy_yaml=self.policy_yaml,
            expected_s0_fingerprint=None,
        )
        base_meta = base_cfg.manifest_metadata(policy_yaml_override=policy_yaml_override)
        repo_root = Path(__file__).resolve().parents[2]
        gf_cfg = GlobalFeedbackConfig.from_dict(self.global_feedback)
        fp_payload: dict[str, Any] = {k: base_meta[k] for k in _FINGERPRINT_FIELDS}
        fp_payload["global_feedback"] = gf_cfg.to_dict()
        fp_payload["global_feedback_code_sha256"] = sha256_file(
            repo_root / "s0_bridge" / "agent_api" / "global_feedback.py"
        )
        fp_payload["route_a_adapter_code_sha256"] = sha256_file(Path(__file__).resolve())
        fp_payload["localization_mode"] = str(gf_cfg.localization_mode)
        fp_payload["deployable_b2_loc"] = bool(gf_cfg.deployable_b2_loc)
        fp = _canonical_sha256(fp_payload)
        if self.expected_s0_fingerprint is not None and fp != self.expected_s0_fingerprint:
            raise ValueError(
                f"Expected Route A s0_fingerprint mismatch: expected={self.expected_s0_fingerprint} vs live={fp}"
            )
        return {
            **fp_payload,
            "policy_yaml": base_meta["policy_yaml"],
            "policy_onnx": base_meta["policy_onnx"],
            "s0_fingerprint": fp,
        }


def make_adapter_config(
    *,
    arm: str | None = None,
    policy_yaml: str | Path | None = None,
    reference_mode: str = "baseline",
    b2_adapter_json: str | None = None,
) -> B2S0AdapterConfig:
    """Build either a byte-identical frozen `B2S0AdapterConfig` (`A0`/`A0+`) or `RouteAAdapterConfig`."""
    pol_str = None if policy_yaml is None else str(Path(policy_yaml).expanduser().resolve())
    if b2_adapter_json:
        cfg = RouteAAdapterConfig.from_json(b2_adapter_json)
        if cfg.policy_yaml is None and pol_str is not None:
            cfg = replace(cfg, policy_yaml=pol_str)
        return cfg
    if arm is None:
        return B2S0AdapterConfig(
            release_mode_variant="v6.2",
            reference_mode=reference_mode,
            policy_yaml=pol_str,
        )
    key = arm.strip().lower()
    if key in ("a0+", "a0_plus"):
        return B2S0AdapterConfig(
            release_mode_variant="v6.2",
            reference_mode="flow_palm_v4",
            policy_yaml=pol_str,
        )
    gf_cfg = route_a_arm_config(arm)
    if gf_cfg is None:
        return B2S0AdapterConfig(
            release_mode_variant="v6.2",
            reference_mode=reference_mode,
            policy_yaml=pol_str,
        )
    return RouteAAdapterConfig(
        release_mode_variant="v6.2",
        reference_mode=reference_mode,
        policy_yaml=pol_str,
        global_feedback=gf_cfg.to_dict(),
    )


def verify_route_a_manifest(recorded: dict[str, Any] | None, live: dict[str, Any] | None) -> None:
    """Verify either a frozen V7 manifest or a Route A manifest with strict digest checks."""
    if not isinstance(recorded, dict) or not isinstance(live, dict):
        raise ValueError("Missing adapter_manifest for replay verification")
    if "global_feedback" not in recorded and "global_feedback" not in live:
        verify_adapter_manifest(recorded, live)
        return
    required = (*_FINGERPRINT_FIELDS, *_ROUTE_A_EXTRA_FIELDS, "s0_fingerprint")
    missing = [k for k in required if k not in recorded]
    if missing:
        raise ValueError(f"Incomplete Route A adapter_manifest; missing {missing}")
    rec_payload = {k: recorded[k] for k in (*_FINGERPRINT_FIELDS, *_ROUTE_A_EXTRA_FIELDS)}
    recomputed = _canonical_sha256(rec_payload)
    if recomputed != recorded.get("s0_fingerprint"):
        raise ValueError("Recorded Route A adapter_manifest s0_fingerprint mismatch")
    live_payload = {k: live.get(k) for k in rec_payload}
    if rec_payload != live_payload or recorded.get("s0_fingerprint") != live.get("s0_fingerprint"):
        raise ValueError("Route A adapter s0_fingerprint mismatch")


def _hrd_episode_seed(sess: Any) -> int:
    """Derive a deterministic per-episode sensor seed from HRD session state."""
    for attr in ("seed", "episode_index", "episode", "_episode", "trial"):
        val = getattr(sess, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val != 0:
            return int(val)
    # Fallback: hash initial simulator qpos so distinct Dojo episodes get distinct sensor noise
    data = getattr(getattr(sess, "_env", None), "_data", None)
    if data is not None and hasattr(data, "qpos"):
        digest = hashlib.sha256(np.ascontiguousarray(data.qpos, dtype=np.float64).tobytes()).digest()
        return int.from_bytes(digest[:4], "little") % 100000
    return 0


def _hrd_neck_yaw_rad(sess: Any) -> float:
    neck = getattr(sess, "_neck", None) or getattr(getattr(sess, "_env", None), "neck", None)
    if neck is not None and hasattr(neck, "state"):
        try:
            st = neck.state()
            if isinstance(st, dict) and "yaw_deg" in st:
                return math.radians(float(st["yaw_deg"]))
        except Exception:
            pass
    return 0.0


@contextmanager
def activate_route_a_hrd_adapter(config: B2S0AdapterConfig) -> Iterator[B2S0AdapterConfig]:
    """Activate frozen V7 HRD adapter + Route A global feedback hooks (zero edits to `src/hrd/`)."""
    if not isinstance(config, RouteAAdapterConfig) or config.global_feedback is None:
        with activate_hrd_b2_s0_adapter(config) as active:
            yield active
        return

    with activate_hrd_b2_s0_adapter(config):
        import hrd.g1plus.session as gs
        from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST
        from s0_bridge.runtime.b2_s0_adapter import (
            _hrd_env_encoders,
            _resolve_sparse5_body_ids,
        )
        from s0_data.agent_synth.online import ObsFrameO

        runtime_cls = gs._G1PlusRuntime
        control_cls = gs._G1PlusControl
        orig_initial_hold = runtime_cls._initial_hold
        orig_prepare_motion = runtime_cls._prepare_motion
        orig_extend_obs = getattr(runtime_cls, "_extend_observation", None)
        orig_ctrl_step = control_cls._step_single_tick

        dex3_palm_offsets = [
            (
                np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["pos"], dtype=np.float64),
                np.asarray(DEX3_GRASP_POCKET_IN_WRIST[side]["quat"], dtype=np.float64),
            )
            for side in ("left", "right")
        ]

        def _init_route_a_post_settle(sess: Any) -> None:
            bodies = _resolve_sparse5_body_ids(sess._env, sess._policy.cfg)
            encoders = _hrd_env_encoders(sess._env, sess._policy.cfg)
            gfb = build_global_feedback(
                sess._env._model,
                bodies,
                encoders,
                config=config.global_feedback,
                palm_offsets=dex3_palm_offsets,
            )
            feed = build_localization_feed(config.global_feedback)
            ep_seed = _hrd_episode_seed(sess)
            if gfb is not None:
                gfb.reset(seed=ep_seed)
            if feed is not None:
                feed.reset(seed=ep_seed)
            sess._b2_s0_global_fb = gfb
            sess._b2_s0_loc_feed = feed
            sess._b2_s0_last_q_des_29 = None
            # Anchor episode origin to post-settle position with exact pre-settle `_heading` yaw
            pos_w, _ = sess._env.read_sparse5_world()
            sess._b2_s0_ep_frame = (
                ObsFrameO(np.asarray(pos_w[0], dtype=np.float64).copy(), float(sess._heading.yaw_w))
                if hasattr(sess, "_heading")
                else None
            )

            # Wrap policy.step directly so q_des_29 (SDK 29-joint order) is ALWAYS captured
            # even when Dojo passes record_telemetry=False.
            pol = getattr(sess, "_policy", None)
            if pol is not None and not getattr(pol, "_route_a_qdes_wrapped", False):
                orig_pol_step = pol.step

                def wrapped_pol_step(*a, **kw):
                    desired, action = orig_pol_step(*a, **kw)
                    sess._b2_s0_last_q_des_29 = np.asarray(desired, dtype=np.float64).copy()
                    return desired, action

                pol.step = wrapped_pol_step
                pol._route_a_qdes_wrapped = True

        def patched_initial_hold(self):
            hold = orig_initial_hold(self)
            # Both G1PlusHarnessSession (LML) and DojoG1PlusSession (Dojo) call
            # _initial_hold() twice during _init_runtime_on_owner_thread:
            # #1 before the 25 settle ticks, #2 immediately after settle finishes.
            calls = int(getattr(self, "_b2_s0_initial_hold_calls", 0))
            if calls == 2 and getattr(self, "obs_audit_mode", "B0") == "B2":
                _init_route_a_post_settle(self)
            return hold

        def patched_extend_observation(self, obs, *args, **kwargs):
            out = orig_extend_obs(self, obs, *args, **kwargs)
            gfb = getattr(self, "_b2_s0_global_fb", None)
            if gfb is not None and getattr(self, "obs_audit_mode", "B0") == "B2":
                ref_xy = None
                hold_kp = getattr(self, "_hold_kp_6x7", None)
                if hold_kp is not None:
                    ref_xy = np.asarray(hold_kp[0, :2], dtype=np.float64)
                gfb.on_exposure(ref_xy)
            return out

        def patched_prepare_motion(self, command_dict, observation_id, *, preview=False):
            # Capture V7's _b2_s0_last_compiled before orig_prepare_motion clears it in finally!
            saved_meta: list[Any] = []
            compiler = getattr(self, "_compiler", None)
            orig_compile = getattr(compiler, "compile", None) if (compiler is not None and not preview) else None
            if orig_compile is not None:
                def capture_compile(*a, **kw):
                    res = orig_compile(*a, **kw)
                    if getattr(self, "_b2_s0_last_compiled", None) is not None:
                        saved_meta.append(self._b2_s0_last_compiled)
                    return res

                compiler.compile = capture_compile
            try:
                prepared = orig_prepare_motion(self, command_dict, observation_id, preview=preview)
            finally:
                if orig_compile is not None:
                    compiler.compile = orig_compile
            gfb = getattr(self, "_b2_s0_global_fb", None)
            if (
                not preview
                and isinstance(prepared, tuple)
                and gfb is not None
                and getattr(self, "obs_audit_mode", "B0") == "B2"
            ):
                if saved_meta:
                    body_cmd, _notes, _yaw, did_smooth = saved_meta[-1]
                else:
                    body_cmd = command_dict if isinstance(command_dict, dict) else {}
                    did_smooth = False
                gfb.begin(
                    body_cmd if body_cmd else (command_dict if isinstance(command_dict, dict) else {}),
                    use_exposure_anchor=observation_id is not None,
                    preserve_wrist_corr=not bool(did_smooth),
                )
            return prepared

        def patched_ctrl_step(self, ref_win, *, is_idle, record_telemetry=True, check_visibility=False):
            gfb = getattr(self, "_b2_s0_global_fb", None)
            feed = getattr(self, "_b2_s0_loc_feed", None)
            pending_idle = getattr(self, "_b2_s0_pending_idle", None)
            eff_idle = bool(is_idle) if pending_idle is None else bool(pending_idle)
            if (
                gfb is not None
                and feed is not None
                and getattr(self, "obs_audit_mode", "B0") == "B2"
                and not self._budget_exhausted()
            ):
                ep_frame = getattr(self, "_b2_s0_ep_frame", None)
                proprio = self._env.read_proprio()
                attitude = self._heading.world_to_O_quat(proprio["root_quat_wxyz"])
                pos_w, _ = self._env.read_sparse5_world()
                true_p_o = (
                    ep_frame.world_to_O_point(pos_w[0])
                    if ep_frame is not None
                    else self._heading.world_to_O_point(pos_w[0])
                )
                sim_t = float(self._env._data.time)
                pkt = feed.step(
                    true_p_o,
                    neck_yaw_rad=_hrd_neck_yaw_rad(self),
                    sim_time_s=sim_t,
                )
                ref_win = gfb.condition(
                    ref_win,
                    proprio["q_29"],
                    attitude,
                    idle=eff_idle,
                    loc_packet=pkt,
                    sim_time_s=sim_t,
                    q_des_prev=getattr(self, "_b2_s0_last_q_des_29", None),
                )
            return orig_ctrl_step(
                self,
                ref_win,
                is_idle=is_idle,
                record_telemetry=record_telemetry,
                check_visibility=check_visibility,
            )

        runtime_cls._initial_hold = patched_initial_hold
        runtime_cls._prepare_motion = patched_prepare_motion
        control_cls._step_single_tick = patched_ctrl_step
        if orig_extend_obs is not None:
            runtime_cls._extend_observation = patched_extend_observation
        try:
            yield config
        finally:
            runtime_cls._initial_hold = orig_initial_hold
            runtime_cls._prepare_motion = orig_prepare_motion
            control_cls._step_single_tick = orig_ctrl_step
            if orig_extend_obs is not None:
                runtime_cls._extend_observation = orig_extend_obs


_ACTIVE_ROUTE_A_CTX: Any = None


def install_route_a_hrd_adapter_global(config: B2S0AdapterConfig) -> B2S0AdapterConfig:
    """Process-lifetime activation used by `hrd_env_hook.py`."""
    global _ACTIVE_ROUTE_A_CTX
    if not isinstance(config, RouteAAdapterConfig) or config.global_feedback is None:
        return install_hrd_b2_s0_adapter_global(config)
    if _ACTIVE_ROUTE_A_CTX is not None:
        _ACTIVE_ROUTE_A_CTX.__exit__(None, None, None)
        _ACTIVE_ROUTE_A_CTX = None
    ctx = activate_route_a_hrd_adapter(config)
    active = ctx.__enter__()
    _ACTIVE_ROUTE_A_CTX = ctx
    return active
