"""Route B packet delivery inside the frozen HRD runtime, after physics settle."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s0_bridge.runtime.b2_s0_adapter import (
    _hrd_env_encoders, _resolve_sparse5_body_ids, sha256_file, write_adapter_manifest,
)
from s0_bridge.runtime.route_a_adapter import _hrd_neck_yaw_rad, activate_route_a_hrd_adapter
from s0_bridge.runtime.route_b_adapter import RouteBAdapterConfig, build_policy_loc_estimator
from s0_data.agent_synth.online import ObsFrameO

_ACTIVE = None


def _attach(session, cfg):
    env, policy = session._env, session._policy
    if not policy.expects_global_loc:
        raise ValueError("Route B localization requires a global_loc ONNX input")
    estimator, feed = build_policy_loc_estimator(
        env._model, _resolve_sparse5_body_ids(env, policy.cfg), _hrd_env_encoders(env, policy.cfg),
        policy_loc_mode=cfg.policy_loc_mode, config=cfg.policy_loc_sensor_config,
    )
    seed = int(getattr(session, "episode", 0))
    feed.reset(seed=seed)
    estimator.reset(seed=seed)
    session._rb_estimator = estimator
    pos, _ = env.read_sparse5_world()
    frame = ObsFrameO(np.asarray(pos[0], dtype=np.float64).copy(), float(session._heading.yaw_w))
    step = policy.step

    def localized_step(q, qd, root, gyro, governed, **kwargs):
        # World position is private to the simulated sensor. Only its delayed
        # packet, joint encoders, IMU and commanded reference reach fusion.
        pos_w, _ = env.read_sparse5_world()
        now = float(env._data.time)
        pkt = feed.step(frame.world_to_O_point(pos_w[0]),
                        neck_yaw_rad=_hrd_neck_yaw_rad(session), sim_time_s=now)
        loc = estimator.step(q, root, governed[0, 0, :3], loc_packet=pkt, sim_time_s=now)
        return step(q, qd, root, gyro, governed, global_loc=loc, **kwargs)

    policy.step = localized_step


@contextmanager
def activate_route_b_hrd_adapter(cfg: RouteBAdapterConfig):
    with activate_route_a_hrd_adapter(cfg):
        from hrd.g1plus.session import _G1PlusRuntime as runtime

        hold, prepare = runtime._initial_hold, runtime._prepare_motion
        extend, close = runtime._extend_observation, runtime._close_impl

        def initial_hold(self):
            result = hold(self)
            if self._b2_s0_initial_hold_calls == 2:
                _attach(self, cfg)
            return result

        def observe(self, obs, *args, **kwargs):
            result = extend(self, obs, *args, **kwargs)
            if hasattr(self, "_rb_estimator"):
                proprio = self._env.read_proprio()
                self._rb_estimator.on_exposure(
                    self._hold_kp_6x7[0, :2], q_29=proprio["q_29"],
                    attitude=self._heading.world_to_O_quat(proprio["root_quat_wxyz"]),
                )
            return result

        def prepare_motion(self, command_dict, observation_id, *, preview=False):
            result = prepare(self, command_dict, observation_id, preview=preview)
            if not preview and isinstance(result, tuple):
                if self._rb_estimator.begin(command_dict, use_exposure_anchor=observation_id is not None):
                    self._policy.reset_localization()
            return result

        def close_impl(self):
            if getattr(self, "record_dir", None) is not None and hasattr(self, "_rb_estimator"):
                write_adapter_manifest(Path(self.record_dir) / "policy_loc.json", {
                    "mode": cfg.policy_loc_mode, "hook_sha256": sha256_file(Path(__file__)),
                    **self._rb_estimator.stats,
                })
            return close(self)

        with (patch.object(runtime, "_initial_hold", initial_hold),
              patch.object(runtime, "_extend_observation", observe),
              patch.object(runtime, "_prepare_motion", prepare_motion),
              patch.object(runtime, "_close_impl", close_impl)):
            yield cfg


def install_route_b_hrd_adapter_global(raw: str):
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.__exit__(None, None, None)
        _ACTIVE = None
    ctx = activate_route_b_hrd_adapter(RouteBAdapterConfig.from_json(raw))
    ctx.__enter__()
    _ACTIVE = ctx
