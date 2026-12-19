"""Opt-in RGB-D capture for a single numeric B2 client on the G1+ development bench."""

import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import mujoco as mj

from harness.env_adapter import add_axis_ticks
from s0_data.agent_synth.online import CommandRejectedError
from web.session import WebSimSession, render_rgbd


class LiveCaptureSession(WebSimSession):
    """Keep the owner stepping while the caller waits for its exact exposure.

    One immutable model, one render worker, at most one copy of MjData in flight.
    Only ordinary and end-of-command images are supported. A delayed reply still
    names its original sensor tick. Numeric clients must account for that age.
    """

    def __init__(self, **kwargs):
        world = kwargs.get("world")
        robot = world.robot_spec.name if world is not None else kwargs.get("robot")
        if (robot, kwargs.get("feedback_mode")) != ("unitree_g1_plus", "b2"):
            raise ValueError("Live capture requires the G1+ B2 development profile")
        super().__init__(**kwargs)
        self._client = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s0-camera")
        self._camera = None
        self._pending = None

    @property
    def agent_prompt_options(self):
        return {**super().agent_prompt_options, "measurement_refs": False}

    def _draw(self, data):
        if self._camera is None:
            self._camera = mj.Renderer(self.model, height=360, width=480)
        return render_rgbd(self._camera, data, self.world.head_cam_name)

    def _render_camera(self):
        # Explicit paused warmup must create the context on the render thread too.
        return self._pool.submit(self._draw, copy(self.data)).result()

    def _observe(self):
        # Owner only. B2 uses the encoder/FK sample from this very tick.
        observation, exposure = self._sample_observation()
        self.latest_observation_id = None
        self._pending = exposure, self._pool.submit(self._draw, copy(self.data))
        return observation

    def _complete(self, observation):
        # Never block the simulation owner on the camera future.
        exposure, future = self._pending
        self._pending = None
        rgb, depth = future.result()
        observation["rgb"] = add_axis_ticks(rgb)
        self._call(lambda: self._publish_observation(observation["observation_id"], exposure, rgb, depth))
        return observation

    def observe(self):
        with self._client:
            return self._complete(super().observe())

    def _resolve(self, command, observation_id):
        if not isinstance(command, dict):
            raise CommandRejectedError("INVALID_SCHEMA", "Expected a command object.")
        if command.get("observe_at") or command.get("pause_after_observe"):
            raise CommandRejectedError("INVALID_SCHEMA", "Capture only at command boundaries.")
        numeric, points = super()._resolve(command, observation_id)
        if points:
            raise CommandRejectedError("INVALID_SCHEMA", "Use numeric coordinates from the last observation.")
        return numeric, points

    def perceive(self, points_px, observation_id=None):
        result = super().perceive(points_px, observation_id)
        for point in result.get("points", []):
            point.pop("measurement_id", None)
        return result

    def execute(self, command_dict, observation_id=None, **kwargs):
        with self._client:
            result = super().execute(command_dict, observation_id, **kwargs)
            if "observation" in result:
                self._complete(result["observation"])
            return result

    def reset(self, seed=None):
        with self._client:
            return super().reset(seed)

    def close(self):
        super().close()
        with self._client:
            try:
                if self._camera is not None:
                    self._pool.submit(self._camera.close).result()
            finally:
                self._camera = None
                self._pool.shutdown()
