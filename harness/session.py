"""Dual-clock whole-body execution session connecting online.py -> Governor -> Sparse5 ONNX -> LocoManiLab.

Supports:
  - ``paused=True``: deterministic synchronous stepping only during ``execute()`` (0 idle ticks).
  - ``paused=False`` (``--unpaused``): 1:1 real-time 50 Hz physics/EGL owner thread that continuously
    holds the last 6-keypoint pose + active Dex3 finger targets while the agent thinks, marshaling all
    ``observe()``, ``perceive()``, ``perceive_region()``, ``execute()``, and ``close()`` calls safely
    onto the single MuJoCo/EGL owning thread.
"""

from __future__ import annotations

import collections
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from harness.env_adapter import (
    DEFAULT_LOCOMANILAB_ROOT,
    DEFAULT_POLICY_YAML,
    DEX3_GRASP_POCKET_IN_WRIST,
    NativeLocoManiLabEnv,
    add_axis_ticks,
    get_dex3_preset,
    perceive_points_in_O,
    perceive_regions_in_O,
    render_marked_rgb,
)
from s0_data.agent_synth.online import (
    CommandRejectedError,
    ObsFrameO,
    OnlineSparse5Compiler,
    OnlineStartState,
    palm_axes_from_quat,
    quat_angle_rad,
    quat_to_mat_wxyz,
    se2_from_pelvis,
    wrist_to_palm_pose,
    yaw_from_quat_wxyz,
)

_FALL_PELVIS_Z_M = 0.42
_SETTLE_TICKS = 25  # 0.5 s at 50 Hz
_RELAXED_INIT_RAMP_TICKS = 15  # 0.30 s smooth settle into relaxed posture
_RELAXED_OPEN_RAMP_TICKS = 10  # 0.20 s smooth pre-grasp transition to open
_RELAXED_CLOSE_RAMP_TICKS = 12  # 0.24 s smooth return to relaxed posture


def _pack_kp_6x7(pos_w: np.ndarray, quat_w: np.ndarray) -> np.ndarray:
    out = np.empty((6, 7), dtype=np.float32)
    out[:, :3] = np.asarray(pos_w, dtype=np.float32).reshape(6, 3)
    out[:, 3:7] = np.asarray(quat_w, dtype=np.float32).reshape(6, 4)
    return out


def _rpy_deg_from_quat_wxyz(q_wxyz: np.ndarray) -> list[float]:
    R = quat_to_mat_wxyz(q_wxyz)
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [
        round(math.degrees(roll), 2),
        round(math.degrees(pitch), 2),
        round(math.degrees(yaw), 2),
    ]


@dataclass
class _ObsSnapshot:
    observation_id: str
    sim_time_s: float
    obs_frame: ObsFrameO
    pelvis_pos_w: np.ndarray
    pelvis_yaw_w: float
    rgb: np.ndarray
    rgb_ticked: np.ndarray
    depth: np.ndarray
    cam_state: dict[str, Any]
    public_state: dict[str, Any]


@dataclass
class _OwnerRequest:
    fn: Callable[[], Any]
    event: threading.Event
    result: Any = None
    error: BaseException | None = None


class HarnessSession:
    """Interactive dual-clock session over ``NativeLocoManiLabEnv`` + ``Sparse5RuntimePolicy``."""

    def __init__(
        self,
        task_id: str,
        record_dir: str | Path,
        *,
        seed: int = 0,
        episode: int = 0,
        paused: bool = True,
        policy_yaml: str | Path = DEFAULT_POLICY_YAML,
        locomanilab_root: str | Path = DEFAULT_LOCOMANILAB_ROOT,
        record_video: bool = False,
        max_duration_s: float = 10.0,
        ignore_step_budget: bool = False,
        step_budget_multiplier: float = 1.0,
        head_width: int = 480,
        head_height: int = 360,
        relaxed_idle_hands: bool = True,
        governor_drift_feedback: bool = True,
    ) -> None:
        self.task_id = str(task_id)
        self.record_dir = Path(record_dir).resolve()
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.episode = int(episode)
        self.paused = bool(paused)
        self.policy_yaml = Path(policy_yaml).resolve()
        self.locomanilab_root = Path(locomanilab_root).resolve()
        self.record_video = bool(record_video)
        self.max_duration_s = float(max_duration_s)
        self.ignore_step_budget = bool(ignore_step_budget)
        self.step_budget_multiplier = max(1.0, float(step_budget_multiplier))
        self.head_width = int(head_width)
        self.head_height = int(head_height)
        self.relaxed_idle_hands = bool(relaxed_idle_hands)
        self.governor_drift_feedback = bool(governor_drift_feedback)

        self.compiler = OnlineSparse5Compiler(fps=50.0, max_duration_s=self.max_duration_s)

        # Runtime objects (owned strictly by physics/EGL thread when paused=False)
        self._env: NativeLocoManiLabEnv | None = None
        self._policy: Any = None
        self._governor: Any = None

        # Active hold targets & Dex3 grip state
        self._hold_kp_6x7: np.ndarray | None = None
        self._hand_left_7: np.ndarray = get_dex3_preset("open", "left")
        self._hand_right_7: np.ndarray = get_dex3_preset("open", "right")
        self._grip_mode: dict[str, str] = {"left": "open", "right": "open"}
        self._hand_posture: dict[str, str] = {"left": "open", "right": "open"}
        self._hand_ramps: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        if self.relaxed_idle_hands:
            self._start_hand_ramp("left", "relaxed", ticks=_RELAXED_INIT_RAMP_TICKS)
            self._start_hand_ramp("right", "relaxed", ticks=_RELAXED_INIT_RAMP_TICKS)
        self._seq: int = 0

        # Observation cache (keyed by observation_id)
        self._obs_counter: int = 0
        self._latest_obs_id: str | None = None
        self._obs_cache: dict[str, _ObsSnapshot] = {}

        # Idle-hold metrics (for paused=False real-time verification)
        self._idle_ticks: int = 0
        self._idle_seg_active: bool = False
        self._idle_seg_ticks: int = 0
        self._idle_seg_start_pelvis_w: np.ndarray | None = None
        self._idle_seg_start_palms_w: dict[str, np.ndarray] | None = None
        self._idle_seg_hand_baseline_err: dict[str, float] = {}
        self._idle_seg_held_objects: dict[str, dict[str, Any]] = {}
        self._idle_max_pelvis_drift_m: float = 0.0
        self._idle_max_palm_drift_m: float = 0.0
        self._idle_drift_30s_pelvis_m: float | None = None
        self._idle_drift_30s_palm_m: float | None = None
        self._idle_drift_60s_pelvis_m: float | None = None
        self._idle_drift_60s_palm_m: float | None = None
        self._idle_grip_drop: bool = False
        self._last_grip_change_step: int = -1000

        # Triple-track 50 Hz telemetry buffers
        self._telemetry: dict[str, list[Any]] = {
            "l1_nominal_kp": [],
            "l2_dispatched_kp": [],
            "l2_measured_kp": [],
            "q_des_29": [],
            "raw_action_29": [],
            "q_meas_29": [],
            "qd_meas_29": [],
            "hand_cmd_14": [],
            "hand_meas_14": [],
            "torque_sat_frac": [],
            "max_torque_ratio": [],
            "hand_torque_sat_frac": [],
            "max_hand_torque_ratio": [],
            "self_collision": [],
            "pelvis_z": [],
            "upright_cos": [],
            "hand_obj_contact_left": [],
            "hand_obj_contact_right": [],
            "hand_object_contact": [],
            "hand_semantic_target_contact": [],
            "object_max_speed_mps": [],
            "target_speed_mps": [],
            "target_disp_m": [],
            "semantic_target_disp_m": [],
            "is_idle": [],
            "sim_time_s": [],
            "wall_time_s": [],
            "vis_measured": [],
            "vis_in_fov": [],
            "vis_los_clear": [],
        }
        self._video_frames: list[np.ndarray] = []
        self._video_path: Path | None = None
        # Private 6-keyframe dual-view audit montage buffers (never exposed to agent!)
        self._kf_t0: np.ndarray | None = None
        self._kf_contact_best: np.ndarray | None = None
        self._kf_contact_best_disp: float = -1.0
        self._kf_contact_best_tick: int = -1
        self._kf_last_contact_tick: int = -100
        self._kf_peak_disp_frame: np.ndarray | None = None
        self._kf_peak_disp_val: float = -1.0
        self._kf_peak_disp_tick: int = -1
        self._kf_last_peak_disp_tick: int = -100
        self._kf_mid_ring: list[np.ndarray] = []
        self._kf_progress_ring: list[tuple[int, float, np.ndarray]] = []
        self._kf_tail_ring: collections.deque[tuple[int, np.ndarray]] = collections.deque(maxlen=24)
        self._kf_tend: np.ndarray | None = None
        self._last_audit_panel_ticks: list[int] = []
        self._active_tick_counter: int = 0
        self._total_tick_counter: int = 0
        self._fell: bool = False
        self._native_terminal_reached: bool = False
        self._closed: bool = False
        self._t0_wall: float = time.monotonic()

        # Background physics/EGL owner thread for paused=False
        self._cmd_queue: queue.Queue[_OwnerRequest | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._owner_dead = threading.Event()
        self._owner_error: BaseException | None = None
        self._owner_thread: threading.Thread | None = None

        if self.paused:
            self._init_runtime_on_owner_thread()
        else:
            ready = threading.Event()
            init_err: list[BaseException] = []

            def _owner_loop() -> None:
                try:
                    self._init_runtime_on_owner_thread()
                except BaseException as exc:
                    init_err.append(exc)
                    self._owner_error = RuntimeError(f"Physics owner thread crashed during init: {exc}")
                    self._owner_error.__cause__ = exc
                    self._owner_dead.set()
                    ready.set()
                    return
                ready.set()
                self._run_unpaused_loop()

            self._owner_thread = threading.Thread(
                target=_owner_loop, name="s0-physics-egl-owner", daemon=True
            )
            self._owner_thread.start()
            ready.wait()
            if init_err:
                raise init_err[0]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def task_prompt(self) -> str:
        return self._call_owner(lambda: self._env.prompt if self._env is not None else "")

    @property
    def latest_observation_id(self) -> str | None:
        return self._latest_obs_id

    @property
    def max_steps(self) -> int:
        return self._call_owner(lambda: self._env.max_steps if self._env is not None else 5000)

    @property
    def effective_max_steps(self) -> int:
        return self._call_owner(
            lambda: int(
                getattr(self._env, "effective_max_steps", self._env.max_steps)
            )
            if self._env is not None
            else 5000
        )

    # ------------------------------------------------------------------
    # Owner Thread Marshaling & Real-Time 50 Hz Loop
    # ------------------------------------------------------------------

    def _fail_queued_requests(self, err: BaseException) -> None:
        while True:
            try:
                req = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if req is not None:
                req.error = err
                req.event.set()

    def _call_owner(self, fn: Callable[[], Any], timeout_s: float = 60.0) -> Any:
        if self.paused or self._owner_thread is None or threading.current_thread() is self._owner_thread:
            return fn()
        if self._closed:
            raise RuntimeError("HarnessSession is already closed")
        if self._owner_dead.is_set():
            raise self._owner_error or RuntimeError("Physics owner thread has exited")
        req = _OwnerRequest(fn=fn, event=threading.Event())
        self._cmd_queue.put(req)
        deadline = time.monotonic() + float(timeout_s)
        while not req.event.wait(timeout=0.05):
            if self._owner_dead.is_set():
                raise self._owner_error or RuntimeError("Physics owner thread crashed while waiting for request")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for physics owner thread")
        if req.error is not None:
            raise req.error
        return req.result

    def _init_runtime_on_owner_thread(self) -> None:
        import importlib.util
        import sys
        import types

        # s0_bridge.agent_api.__init__ eagerly imports transport.py (pyzmq), which is
        # not needed for in-process governor/schema usage and may be absent in locomanilab/.venv.
        if (
            "s0_bridge.agent_api" not in sys.modules
            and importlib.util.find_spec("zmq") is None
        ):
            import s0_bridge  # noqa: F401

            pkg_dir = Path(__file__).resolve().parents[1] / "s0_bridge" / "agent_api"
            pkg = types.ModuleType("s0_bridge.agent_api")
            pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            pkg.__package__ = "s0_bridge.agent_api"
            sys.modules["s0_bridge.agent_api"] = pkg

        from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig
        from s0_bridge.agent_api.schema import Sparse5Frame
        from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy

        self._Sparse5Frame = Sparse5Frame

        self._env = NativeLocoManiLabEnv(
            self.task_id,
            self.record_dir,
            seed=self.seed,
            episode=self.episode,
            policy_yaml=self.policy_yaml,
            locomanilab_root=self.locomanilab_root,
            ignore_step_budget=self.ignore_step_budget,
            step_budget_multiplier=self.step_budget_multiplier,
        )
        cfg = Sparse5PolicyConfig.from_yaml(self.policy_yaml)
        self._policy = Sparse5RuntimePolicy(cfg, expected_robot="unitree_g1")
        self._policy.activate()

        # Critical governor configuration: arm_reach_m=0.72 relative to torso center!
        self._governor = AgentCommandGovernor(
            GovernorConfig(
                control_dt=0.02,
                window_steps=self._policy.W,
                drift_kp=0.5,
                drift_vmax=0.25,
                arm_reach_m=0.72,
                max_lin_vel_mps=2.5,
                max_ang_vel_radps=8.0,
                timeout_s=1e9,
                enable_drift_feedback=self.governor_drift_feedback,
                enable_reach_clamp=True,
                enable_rate_limit=True,
            )
        )

        # Initial standing settle (25 ticks = 0.5 s holding spawned grounded pose)
        pos_w, quat_w = self._env.read_sparse5_world()
        init_kp = _pack_kp_6x7(pos_w, quat_w)
        self._hold_kp_6x7 = init_kp.copy()
        self._governor.reset(init_kp, now_s=0.0)

        win_init = np.repeat(init_kp[None, :, :], self._policy.W + 1, axis=0)
        for i in range(_SETTLE_TICKS):
            self._step_single_tick(
                win_init,
                is_idle=False,
                record_telemetry=False,
                check_visibility=(i % 5 == 0),
            )
        # Re-anchor hold pose to settled grounded pose
        pos_w, quat_w = self._env.read_sparse5_world()
        self._hold_kp_6x7 = _pack_kp_6x7(pos_w, quat_w)
        self._governor.reset(self._hold_kp_6x7, now_s=float(self._env._data.time))
        # Capture private t=0 audit dual-view keyframe
        self._kf_t0 = self._capture_dual_keyframe()

    def _run_unpaused_loop(self) -> None:
        dt = 0.02
        next_tick = time.monotonic()
        try:
            while not self._stop_event.is_set():
                # Drain all pending RPC requests immediately
                while True:
                    try:
                        req = self._cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    if req is None:
                        self._stop_event.set()
                        break
                    try:
                        req.result = req.fn()
                    except BaseException as exc:
                        req.error = exc
                    finally:
                        req.event.set()
                    # Reset pacing clock after synchronous RPC/execute finishes
                    if not getattr(self, "_active_motion", None):
                        next_tick = time.monotonic()
                    elif time.monotonic() >= next_tick:
                        break

                if self._stop_event.is_set():
                    break

                now = time.monotonic()
                if now >= next_tick:
                    if (
                        not self._fell
                        and not self._budget_exhausted()
                        and self._env is not None
                        and self._hold_kp_6x7 is not None
                    ):
                        self._step_idle_hold_tick()
                    next_tick += dt
                    # Prevent runaway catch-up if system paused
                    if next_tick < now - 0.1:
                        next_tick = now + dt
                else:
                    # Wait briefly on command queue until next 50 Hz tick
                    timeout = max(0.0005, min(next_tick - now, 0.005))
                    try:
                        req = self._cmd_queue.get(timeout=timeout)
                    except queue.Empty:
                        continue
                    if req is None:
                        self._stop_event.set()
                        break
                    try:
                        req.result = req.fn()
                    except BaseException as exc:
                        req.error = exc
                    finally:
                        req.event.set()
                    if not getattr(self, "_active_motion", None):
                        next_tick = time.monotonic()
        except Exception as exc:
            err = RuntimeError(f"Physics owner thread crashed: {exc}")
            err.__cause__ = exc
            self._owner_error = err
            self._owner_dead.set()
            self._fail_queued_requests(err)
        finally:
            self._owner_dead.set()
            self._fail_queued_requests(
                self._owner_error or RuntimeError("Physics owner thread exited")
            )

    # ------------------------------------------------------------------
    # Core 50 Hz Control Tick & Idle Tracking
    # ------------------------------------------------------------------

    def _budget_exhausted(self) -> bool:
        if self._env is None or self.ignore_step_budget:
            return False
        eff_max = int(getattr(self._env, "effective_max_steps", self._env.max_steps))
        return self._env.step_count >= eff_max

    def _public_budget_fields(self) -> dict[str, Any]:
        if self._env is None:
            return {
                "sim_time_budget_s": 0.0,
                "sim_time_remaining_s": 0.0,
                "steps_remaining": 0,
            }
        eff_max = int(getattr(self._env, "effective_max_steps", self._env.max_steps))
        used_steps = (
            max(0, int(self._env.step_count) - int(self._idle_ticks))
            if (not self.paused and self.ignore_step_budget)
            else int(self._env.step_count)
        )
        steps_rem = max(0, eff_max - used_steps)
        return {
            "sim_time_budget_s": round(eff_max * 0.02, 3),
            "sim_time_remaining_s": round(steps_rem * 0.02, 3),
            "steps_remaining": steps_rem,
        }

    def _compute_palms_world(self, pos_w: np.ndarray, quat_w: np.ndarray) -> dict[str, np.ndarray]:
        lp, _ = wrist_to_palm_pose(
            pos_w[2],
            quat_w[2],
            DEX3_GRASP_POCKET_IN_WRIST["left"]["pos"],
            DEX3_GRASP_POCKET_IN_WRIST["left"]["quat"],
        )
        rp, _ = wrist_to_palm_pose(
            pos_w[3],
            quat_w[3],
            DEX3_GRASP_POCKET_IN_WRIST["right"]["pos"],
            DEX3_GRASP_POCKET_IN_WRIST["right"]["quat"],
        )
        return {"left": lp, "right": rp}

    def _compute_palm_poses_world(
        self, pos_w: np.ndarray, quat_w: np.ndarray
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        lp, lq = wrist_to_palm_pose(
            pos_w[2],
            quat_w[2],
            DEX3_GRASP_POCKET_IN_WRIST["left"]["pos"],
            DEX3_GRASP_POCKET_IN_WRIST["left"]["quat"],
        )
        rp, rq = wrist_to_palm_pose(
            pos_w[3],
            quat_w[3],
            DEX3_GRASP_POCKET_IN_WRIST["right"]["pos"],
            DEX3_GRASP_POCKET_IN_WRIST["right"]["quat"],
        )
        return {"left": (lp, lq), "right": (rp, rq)}

    def _begin_idle_segment_if_needed(self) -> None:
        if self._idle_seg_active or self._env is None:
            return
        pos_w, quat_w = self._env.read_sparse5_world()
        palm_poses = self._compute_palm_poses_world(pos_w, quat_w)
        self._idle_seg_active = True
        self._idle_seg_ticks = 0
        self._idle_seg_start_pelvis_w = pos_w[0].copy()
        self._idle_seg_start_palms_w = {
            "left": palm_poses["left"][0].copy(),
            "right": palm_poses["right"][0].copy(),
        }
        proprio = self._env.read_proprio()
        self._idle_seg_hand_baseline_err = {
            "left": float(np.mean(np.abs(proprio["hand_left_q_7"] - self._hand_left_7))),
            "right": float(np.mean(np.abs(proprio["hand_right_q_7"] - self._hand_right_7))),
        }
        # Snapshot any movable object currently held by an active closed grip
        self._idle_seg_held_objects = {}
        for side in ("left", "right"):
            if self._grip_mode[side] == "open":
                continue
            palm_p, palm_q = palm_poses[side]
            held = self._env.find_held_movable_object(
                side, palm_pos_w=palm_p, palm_quat_w=palm_q, proximity_m=0.04
            )
            if held is not None:
                self._idle_seg_held_objects[side] = held

    def _end_idle_segment(self) -> None:
        self._idle_seg_active = False
        self._idle_seg_held_objects = {}

    def _step_idle_hold_tick(self) -> None:
        assert self._env is not None and self._hold_kp_6x7 is not None
        if self._budget_exhausted():
            return
        self._begin_idle_segment_if_needed()
        win = np.repeat(self._hold_kp_6x7[None, :, :], self._policy.W + 1, axis=0)
        tick_idx = len(self._telemetry["sim_time_s"])
        info = self._step_single_tick(
            win,
            is_idle=True,
            record_telemetry=True,
            check_visibility=(tick_idx % 5 == 0),
        )
        if not info.get("stepped", True):
            return
        self._idle_ticks += 1
        self._idle_seg_ticks += 1

        if info["pelvis_z"] < _FALL_PELVIS_Z_M:
            self._fell = True

        # Measure idle drift from segment start
        pos_w, quat_w = self._env.read_sparse5_world()
        palm_poses = self._compute_palm_poses_world(pos_w, quat_w)
        palms_w = {"left": palm_poses["left"][0], "right": palm_poses["right"][0]}
        assert self._idle_seg_start_pelvis_w is not None and self._idle_seg_start_palms_w is not None

        pel_drift = float(np.linalg.norm(pos_w[0] - self._idle_seg_start_pelvis_w))
        palm_drift = max(
            float(np.linalg.norm(palms_w["left"] - self._idle_seg_start_palms_w["left"])),
            float(np.linalg.norm(palms_w["right"] - self._idle_seg_start_palms_w["right"])),
        )
        self._idle_max_pelvis_drift_m = max(self._idle_max_pelvis_drift_m, pel_drift)
        self._idle_max_palm_drift_m = max(self._idle_max_palm_drift_m, palm_drift)

        # Record 30 s (1500 ticks) and 60 s (3000 ticks) window maxima
        if self._idle_seg_ticks == 1500:
            self._idle_drift_30s_pelvis_m = self._idle_max_pelvis_drift_m
            self._idle_drift_30s_palm_m = self._idle_max_palm_drift_m
        elif self._idle_seg_ticks == 3000:
            self._idle_drift_60s_pelvis_m = self._idle_max_pelvis_drift_m
            self._idle_drift_60s_palm_m = self._idle_max_palm_drift_m

        # Detect unexpected Dex3 grip release OR held movable object slip/drop during idle hold
        if self._env.step_count - self._last_grip_change_step >= 25:
            proprio = self._env.read_proprio()
            for side, target_7, meas_7 in (
                ("left", self._hand_left_7, proprio["hand_left_q_7"]),
                ("right", self._hand_right_7, proprio["hand_right_q_7"]),
            ):
                if self._grip_mode[side] == "open":
                    continue
                target_norm = float(np.linalg.norm(target_7))
                if target_norm > 0.2:
                    closure_proj = float(np.dot(meas_7, target_7)) / (target_norm * target_norm)
                    if closure_proj < 0.35:
                        self._idle_grip_drop = True

        for side, held_info in list(self._idle_seg_held_objects.items()):
            if self._grip_mode[side] == "open":
                continue
            palm_p, palm_q = palm_poses[side]
            if self._env.check_held_object_dropped(
                held_info, side, palm_pos_w=palm_p, palm_quat_w=palm_q, slip_thresh_m=0.06
            ):
                self._idle_grip_drop = True

    def _step_single_tick(
        self,
        ref_win: np.ndarray,
        *,
        is_idle: bool,
        record_telemetry: bool = True,
        check_visibility: bool = False,
    ) -> dict[str, Any]:
        assert self._env is not None and self._policy is not None and self._governor is not None
        if self._budget_exhausted():
            return self._env.step_pd(
                self._env.default_qpos_29,
                self._policy.cfg.joint_kp,
                self._policy.cfg.joint_kd,
                self._hand_left_7,
                self._hand_right_7,
            )

        proprio = self._env.read_proprio()
        pos_w_pre, _ = self._env.read_sparse5_world()
        sim_t = float(self._env._data.time)
        self._seq += 1

        frame = self._Sparse5Frame(
            keypoints=ref_win[0],
            future_keypoints=ref_win,
            timestamp_s=sim_t,
            seq=self._seq,
            hold=0.0,
        )
        self._governor.ingest(frame, now_s=sim_t)
        governed_win = self._governor.step(
            sim_pelvis_xy=pos_w_pre[0, :2].astype(np.float32), now_s=sim_t
        )

        q_des_29, raw_action = self._policy.step(
            proprio["q_29"],
            proprio["qd_29"],
            proprio["root_quat_wxyz"],
            proprio["root_angvel_b"],
            governed_win,
            hold=0.0,
            input_in_target_order=False,
        )
        self._advance_hand_ramps()
        if isinstance(self._env, NativeLocoManiLabEnv):
            step_info = self._env.step_pd(
                q_des_29,
                self._policy.cfg.joint_kp,
                self._policy.cfg.joint_kd,
                self._hand_left_7,
                self._hand_right_7,
                is_idle=is_idle,
            )
        else:
            step_info = self._env.step_pd(
                q_des_29,
                self._policy.cfg.joint_kp,
                self._policy.cfg.joint_kd,
                self._hand_left_7,
                self._hand_right_7,
            )
        if not step_info.get("stepped", True):
            return step_info

        vis_measured = False
        vis_in_fov = False
        vis_los_clear = False
        if check_visibility:
            vis = self._env.check_target_visibility_los(
                width=self.head_width, height=self.head_height
            )
            vis_measured = True
            vis_in_fov = bool(vis["in_fov"])
            vis_los_clear = bool(vis["los_clear"])

        if record_telemetry:
            pos_w_post, quat_w_post = self._env.read_sparse5_world()
            meas_kp = _pack_kp_6x7(pos_w_post, quat_w_post)
            post_prop = self._env.read_proprio()

            self._telemetry["l1_nominal_kp"].append(ref_win[0].astype(np.float32).copy())
            self._telemetry["l2_dispatched_kp"].append(governed_win[0].astype(np.float32).copy())
            self._telemetry["l2_measured_kp"].append(meas_kp)
            self._telemetry["q_des_29"].append(q_des_29.astype(np.float32).copy())
            self._telemetry["raw_action_29"].append(raw_action.astype(np.float32).copy())
            self._telemetry["q_meas_29"].append(post_prop["q_29"].copy())
            self._telemetry["qd_meas_29"].append(post_prop["qd_29"].copy())
            self._telemetry["hand_cmd_14"].append(
                np.concatenate([self._hand_left_7, self._hand_right_7]).astype(np.float32)
            )
            self._telemetry["hand_meas_14"].append(
                np.concatenate(
                    [post_prop["hand_left_q_7"], post_prop["hand_right_q_7"]]
                ).astype(np.float32)
            )
            self._telemetry["torque_sat_frac"].append(float(step_info["torque_sat_frac"]))
            self._telemetry["max_torque_ratio"].append(float(step_info["max_torque_ratio"]))
            self._telemetry["hand_torque_sat_frac"].append(
                float(step_info.get("hand_torque_sat_frac", 0.0))
            )
            self._telemetry["max_hand_torque_ratio"].append(
                float(step_info.get("max_hand_torque_ratio", 0.0))
            )
            self._telemetry["self_collision"].append(bool(step_info["self_collision"]))
            self._telemetry["pelvis_z"].append(float(step_info["pelvis_z"]))
            self._telemetry["upright_cos"].append(float(step_info["upright_cos"]))
            self._telemetry["hand_obj_contact_left"].append(bool(step_info["hand_obj_contact_left"]))
            self._telemetry["hand_obj_contact_right"].append(bool(step_info["hand_obj_contact_right"]))
            hand_obj_c = bool(
                step_info.get(
                    "hand_target_contact",
                    step_info["hand_obj_contact_left"] or step_info["hand_obj_contact_right"],
                )
            )
            hand_sem_c = bool(step_info.get("hand_semantic_target_contact", hand_obj_c))
            self._telemetry["hand_object_contact"].append(hand_obj_c)
            self._telemetry.setdefault("hand_semantic_target_contact", []).append(hand_sem_c)
            target_spd = float(step_info.get("target_speed_mps", step_info["object_max_speed_mps"]))
            target_disp_val = float(step_info.get("target_disp_m", 0.0))
            sem_disp_val = float(step_info.get("semantic_target_disp_m", target_disp_val))
            self._telemetry["object_max_speed_mps"].append(target_spd)
            self._telemetry["target_speed_mps"].append(target_spd)
            self._telemetry["target_disp_m"].append(target_disp_val)
            self._telemetry.setdefault("semantic_target_disp_m", []).append(sem_disp_val)
            self._telemetry["is_idle"].append(bool(is_idle))
            self._telemetry["sim_time_s"].append(float(step_info["sim_time_s"]))
            self._telemetry["wall_time_s"].append(float(time.monotonic() - self._t0_wall))
            self._telemetry["vis_measured"].append(vis_measured)
            self._telemetry["vis_in_fov"].append(vis_in_fov)
            self._telemetry["vis_los_clear"].append(vis_los_clear)

            if hasattr(self, "_kf_tail_ring"):
                self._total_tick_counter = int(getattr(self, "_total_tick_counter", 0)) + 1
                if not is_idle:
                    self._active_tick_counter = int(getattr(self, "_active_tick_counter", 0)) + 1
                # Capture private peak-contact keyframe (throttled), peak-displacement keyframe
                # (even if contact momentarily broke), and actual tail rolling frames every 25 total ticks
                if hand_sem_c and (
                    getattr(self, "_kf_contact_best", None) is None
                    or (
                        sem_disp_val >= float(getattr(self, "_kf_contact_best_disp", -1.0)) + 0.01
                        and (self._total_tick_counter - int(getattr(self, "_kf_last_contact_tick", -100))) >= 20
                    )
                ):
                    kf = self._capture_dual_keyframe()
                    if kf is not None:
                        self._kf_contact_best = kf
                        self._kf_contact_best_disp = sem_disp_val
                        self._kf_contact_best_tick = self._total_tick_counter
                        self._kf_last_contact_tick = self._total_tick_counter
                prior_peak_disp = float(getattr(self, "_kf_peak_disp_val", -1.0))
                if sem_disp_val >= max(0.02, prior_peak_disp + 0.02) and (
                    self._total_tick_counter - int(getattr(self, "_kf_last_peak_disp_tick", -100)) >= 20
                ):
                    kf_peak = self._capture_dual_keyframe()
                    if kf_peak is not None:
                        self._kf_peak_disp_frame = kf_peak
                        self._kf_peak_disp_val = sem_disp_val
                        self._kf_peak_disp_tick = self._total_tick_counter
                        self._kf_last_peak_disp_tick = self._total_tick_counter
                if self._total_tick_counter % 25 == 0:
                    kf_tail = self._capture_dual_keyframe()
                    if kf_tail is not None:
                        self._kf_tail_ring.append((self._total_tick_counter, kf_tail))
                        if self._total_tick_counter % 50 == 0 and hasattr(self, "_kf_progress_ring"):
                            self._append_progress_keyframe(
                                self._total_tick_counter, float(sem_disp_val), kf_tail
                            )

            if self.record_video and (len(self._telemetry["sim_time_s"]) % 2 == 0):
                self._capture_video_frame()

        return step_info

    @staticmethod
    def _prune_progress_ring(
        ring: list[tuple[int, float, np.ndarray]], max_len: int = 32
    ) -> list[tuple[int, float, np.ndarray]]:
        """Downsample ``ring`` temporally via min-neighbor-gap pruning, keeping endpoints & peak disp."""
        if len(ring) <= max_len:
            return ring
        ring = sorted(ring, key=lambda item: item[0])
        while len(ring) > max_len:
            n = len(ring)
            peak_idx = max(range(n), key=lambda i: ring[i][1])
            protected = {0, n - 1, peak_idx}
            candidates = [i for i in range(n) if i not in protected]
            if not candidates:
                ring.pop(1)
                continue
            drop_i = min(
                candidates,
                key=lambda i: (
                    ring[i + 1][0] - ring[i - 1][0],
                    ring[i][1],
                    i,
                ),
            )
            ring.pop(drop_i)
        return ring

    def _append_progress_keyframe(
        self, tick: int, disp: float, frame: np.ndarray, max_len: int = 32
    ) -> None:
        ring = getattr(self, "_kf_progress_ring", None)
        if ring is None:
            return
        # Deduplicate identical tick, keeping higher displacement
        if ring and ring[-1][0] == tick:
            if disp >= ring[-1][1]:
                ring[-1] = (int(tick), float(disp), frame)
            return
        ring.append((int(tick), float(disp), frame))
        if len(ring) > max_len:
            self._kf_progress_ring = self._prune_progress_ring(ring, max_len=max_len)

    def _capture_dual_keyframe(self, width: int = 320, height: int = 240) -> np.ndarray | None:
        if self._env is None or not hasattr(self._env, "render_third_person_rgb"):
            return None
        try:
            head_rgb, _, _ = self._env.render_head_rgbd(width=width, height=height)
            tp_rgb = self._env.render_third_person_rgb(width=width, height=height)
            return np.concatenate([head_rgb, tp_rgb], axis=1)
        except Exception:
            return None

    def _capture_video_frame(self) -> None:
        assert self._env is not None
        try:
            head_rgb, _, _ = self._env.render_head_rgbd(width=320, height=240)
            over_rgb = self._env.render_overview_rgb(width=320, height=240)
            frame = np.concatenate([head_rgb, over_rgb], axis=1)
            self._video_frames.append(frame)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public Agent-Facing Operations (All Marshaled Safely onto Owner)
    # ------------------------------------------------------------------

    def _observe_impl(self) -> dict[str, Any]:
        assert self._env is not None
        rgb, depth, cam_state = self._env.render_head_rgbd(
            width=self.head_width, height=self.head_height
        )
        rgb_ticked = add_axis_ticks(rgb)
        pos_w, quat_w = self._env.read_sparse5_world()
        obs_frame = se2_from_pelvis(pos_w[0], quat_w[0])
        pos_O, quat_O = obs_frame.world_to_O_pose(pos_w, quat_w)

        hands_O: dict[str, Any] = {}
        for side, w_idx in (("left", 2), ("right", 3)):
            p_loc = DEX3_GRASP_POCKET_IN_WRIST[side]["pos"]
            q_loc = DEX3_GRASP_POCKET_IN_WRIST[side]["quat"]
            palm_p, palm_q = wrist_to_palm_pose(pos_O[w_idx], quat_O[w_idx], p_loc, q_loc)
            normal, fingers, thumb = palm_axes_from_quat(palm_q, side)  # type: ignore[arg-type]
            hands_O[side] = {
                "palm_pos_O": [round(float(x), 4) for x in palm_p],
                "palm_normal_O": [round(float(x), 3) for x in normal],
                "fingers_dir_O": [round(float(x), 3) for x in fingers],
                "thumb_dir_O": [round(float(x), 3) for x in thumb],
                "grip": self._grip_mode[side],
            }

        self._obs_counter += 1
        obs_id = f"obs_{self._obs_counter:04d}"
        sim_t = float(self._env._data.time)
        pel_xmat = self._env._data.xmat[self._env.phys_pelvis_id].reshape(3, 3)
        upright_cos = float(pel_xmat[2, 2])
        upright = (float(pos_w[0, 2]) >= _FALL_PELVIS_Z_M) and (upright_cos >= 0.75)

        public_state = {
            "observation_id": obs_id,
            "task_prompt": self._env.prompt,
            "sim_time_s": round(sim_t, 3),
            **self._public_budget_fields(),
            "pelvis_z_m": round(float(pos_w[0, 2]), 4),
            "torso_rpy_deg": _rpy_deg_from_quat_wxyz(quat_O[1]),
            "upright": upright,
            "fell": self._fell,
            "hands": hands_O,
            "camera": {
                "width": self.head_width,
                "height": self.head_height,
                "fovy_deg": round(float(cam_state["fovy_deg"]), 2),
                "coord_range": [0, 1000],
            },
        }
        snap = _ObsSnapshot(
            observation_id=obs_id,
            sim_time_s=sim_t,
            obs_frame=obs_frame,
            pelvis_pos_w=pos_w[0].copy(),
            pelvis_yaw_w=float(yaw_from_quat_wxyz(quat_w[0])),
            rgb=rgb,
            rgb_ticked=rgb_ticked,
            depth=depth,
            cam_state=cam_state,
            public_state=public_state,
        )
        self._obs_cache[obs_id] = snap
        # Keep cache bounded
        if len(self._obs_cache) > 16:
            oldest = sorted(self._obs_cache.keys())[0]
            del self._obs_cache[oldest]
        self._latest_obs_id = obs_id

        return {
            **public_state,
            "rgb": rgb_ticked,
        }

    def observe(self) -> dict[str, Any]:
        """Capture fresh RGB-D head observation and proprioceptive summary in frame ``O``."""
        return self._call_owner(self._observe_impl)

    def _perceive_impl(self, points: Sequence[Any], observation_id: str) -> dict[str, Any]:
        snap = self._obs_cache.get(str(observation_id))
        if snap is None:
            return {
                "status": "rejected",
                "reason": "STALE_OBSERVATION_ID",
                "message": f"Unknown or expired observation_id={observation_id!r}; call robot_observe first.",
            }
        pts_O = perceive_points_in_O(
            snap.depth,
            points,
            fovy_deg=snap.cam_state["fovy_deg"],
            cam_pos_w=snap.cam_state["cam_pos_w"],
            cam_rot_w=snap.cam_state["cam_rot_w"],
            obs_frame=snap.obs_frame,
        )
        marked = render_marked_rgb(snap.rgb, points)
        return {
            "status": "ok",
            "observation_id": snap.observation_id,
            "points": pts_O,
            "rgb": marked,
        }

    def perceive(self, points: Sequence[Any], observation_id: str) -> dict[str, Any]:
        """Unproject 0-1000 image points from a cached head observation into frame ``O``."""
        return self._call_owner(lambda: self._perceive_impl(points, observation_id))

    def _perceive_region_impl(self, boxes: Sequence[Any], observation_id: str) -> dict[str, Any]:
        snap = self._obs_cache.get(str(observation_id))
        if snap is None:
            return {
                "status": "rejected",
                "reason": "STALE_OBSERVATION_ID",
                "message": f"Unknown or expired observation_id={observation_id!r}; call robot_observe first.",
            }
        regions_O = perceive_regions_in_O(
            snap.depth,
            boxes,
            fovy_deg=snap.cam_state["fovy_deg"],
            cam_pos_w=snap.cam_state["cam_pos_w"],
            cam_rot_w=snap.cam_state["cam_rot_w"],
            obs_frame=snap.obs_frame,
        )
        marked = render_marked_rgb(snap.rgb, [], boxes_0_1000=boxes)
        return {
            "status": "ok",
            "observation_id": snap.observation_id,
            "regions": regions_O,
            "rgb": marked,
        }

    def perceive_region(self, boxes: Sequence[Any], observation_id: str) -> dict[str, Any]:
        """Unproject 0-1000 bounding boxes from a cached head observation into 3D bounds in ``O``."""
        return self._call_owner(lambda: self._perceive_region_impl(boxes, observation_id))

    def _get_hand_target_7(self, side: str) -> np.ndarray:
        return self._hand_left_7 if side == "left" else self._hand_right_7

    def _set_hand_target_7(self, side: str, q7: np.ndarray) -> None:
        arr = np.asarray(q7, dtype=np.float32).reshape(7).copy()
        if side == "left":
            self._hand_left_7 = arr
        else:
            self._hand_right_7 = arr

    def _start_hand_ramp(self, side: str, posture: str, *, ticks: int) -> None:
        """Smoothly transition physical Dex3 finger targets to ``posture`` without changing public grip."""
        target = get_dex3_preset(posture, side)
        current = self._get_hand_target_7(side).copy()
        postures = getattr(self, "_hand_posture", None)
        ramps = getattr(self, "_hand_ramps", None)
        if int(ticks) <= 1 or np.allclose(current, target, atol=1e-5):
            self._set_hand_target_7(side, target)
            if postures is not None:
                postures[side] = posture
            if ramps is not None:
                ramps[side] = None
            return
        if ramps is not None:
            ramps[side] = {
                "start": current,
                "target": target,
                "posture": posture,
                "step": 0,
                "total": int(ticks),
            }
            if postures is not None:
                postures[side] = "transitioning"
        else:
            self._set_hand_target_7(side, target)
            if postures is not None:
                postures[side] = posture

    def _cancel_hand_ramps(self, sides: Sequence[str] = ("left", "right")) -> None:
        """Halt active automatic ramps in place, preserving the current finger targets."""
        ramps = getattr(self, "_hand_ramps", None)
        if not ramps:
            return
        postures = getattr(self, "_hand_posture", None)
        for side in sides:
            if ramps.get(side) is not None:
                ramps[side] = None
                if postures is not None:
                    postures[side] = "transitioning"

    def _ensure_hand_posture(self, side: str, posture: str, *, ticks: int) -> None:
        """Reach ``posture`` within ``ticks``, retiming unfinished ramps if needed."""
        postures = getattr(self, "_hand_posture", None)
        ramps = getattr(self, "_hand_ramps", None)
        if postures is None:
            return
        active = ramps.get(side) if ramps is not None else None
        if active is None and postures.get(side) == posture:
            return
        if active is not None and active.get("posture") == posture:
            remaining = int(active["total"]) - int(active["step"])
            if remaining <= max(1, int(ticks)):
                return
        self._start_hand_ramp(side, posture, ticks=ticks)

    def _advance_hand_ramps(self) -> None:
        ramps = getattr(self, "_hand_ramps", None)
        if not ramps:
            return
        postures = getattr(self, "_hand_posture", None)
        for side in ("left", "right"):
            ramp = ramps.get(side)
            if ramp is None:
                continue
            ramp["step"] += 1
            u = min(1.0, float(ramp["step"]) / float(max(int(ramp["total"]), 1)))
            w = u * u * (3.0 - 2.0 * u)
            q7 = (1.0 - w) * ramp["start"] + w * ramp["target"]
            self._set_hand_target_7(side, q7)
            if ramp["step"] >= int(ramp["total"]):
                if postures is not None:
                    postures[side] = str(ramp["posture"])
                ramps[side] = None

    def _plan_relaxed_hand_transitions(
        self, command_dict: dict[str, Any], start_state: OnlineStartState, traj: Any
    ) -> None:
        """Schedule smooth internal relaxed<->open transitions while strictly obeying explicit grips.

        Public ``self._grip_mode`` records the logical commanded grasp state (remaining ``'open'``
        until an explicit closed/power/pinch/lateral command fires; it does not imply fully extended
        fingers when an idle arm is physically in ``'relaxed'``). Uses the compiler's resolved arm
        intents so contact-preserving backward/sideways arms are never curled unexpectedly.
        """
        if not getattr(self, "relaxed_idle_hands", False):
            return
        postures = getattr(self, "_hand_posture", None)
        if postures is None:
            return
        hands_raw = command_dict.get("hands")
        hands_cmd = hands_raw if isinstance(hands_raw, dict) else {}
        arm_intents = traj.notes.get("arm_intents") if isinstance(traj.notes, dict) else None
        arm_intents = arm_intents if isinstance(arm_intents, dict) else {}
        n_total = int(traj.sparse5_pos_W.shape[0])
        wait_frames = int(round(float(traj.notes.get("wait_s", 0.0)) * float(traj.fps)))
        n_motion = max(1, n_total - wait_frames)

        for side in ("left", "right"):
            # Strictly protect active grasps (closed / power / pinch / lateral).
            if self._grip_mode[side] != "open":
                continue

            hspec_raw = hands_cmd.get(side)
            hspec = hspec_raw if isinstance(hspec_raw, dict) else None
            has_explicit_grip = bool(hspec is not None and hspec.get("grip") is not None)
            grip_at = str(hspec.get("grip_at", "end")) if hspec is not None else "end"
            has_waypoints = bool(hspec is not None and hspec.get("waypoints"))

            # Explicit grip at frame 0 is applied immediately by finger_schedule.
            if has_explicit_grip and grip_at == "start":
                continue

            # Manipulation reach or deferred grasp: smoothly open well ahead of contact / closure.
            if has_waypoints or (has_explicit_grip and grip_at == "end"):
                open_ticks = (
                    min(_RELAXED_OPEN_RAMP_TICKS, max(1, n_motion // 2))
                    if has_explicit_grip
                    else min(_RELAXED_OPEN_RAMP_TICKS, n_motion)
                )
                self._ensure_hand_posture(side, "open", ticks=open_ticks)
                continue

            # Only relax genuinely free walking arms or explicit recovery/home returns.
            intent = arm_intents.get(side)
            if intent in ("free", "recover"):
                self._ensure_hand_posture(
                    side, "relaxed", ticks=min(_RELAXED_CLOSE_RAMP_TICKS, n_motion)
                )

    def _apply_grip(self, side: str, mode: str) -> None:
        preset = get_dex3_preset(mode, side)
        self._set_hand_target_7(side, preset)
        self._grip_mode[side] = mode
        postures = getattr(self, "_hand_posture", None)
        if postures is not None:
            postures[side] = mode
        ramps = getattr(self, "_hand_ramps", None)
        if ramps is not None:
            ramps[side] = None
        self._last_grip_change_step = self._env.step_count

    def _prepare_motion(self, command_dict, observation_id, *, preview=False):
        """Validate against the measured state and the original camera frame."""
        assert self._env is not None and self._policy is not None
        if self._fell:
            fresh_obs = self._observe_impl()
            return {
                "status": "stopped",
                "stop_reason": "fell",
                "message": "Robot has already fallen (pelvis_z < 0.42 m); call robot_finish.",
                "steps_executed": 0,
                "duration_s": 0.0,
                "fell": True,
                "episode_budget_exhausted": self._budget_exhausted(),
                **self._public_budget_fields(),
                "observation": fresh_obs,
            }

        if self._budget_exhausted():
            fresh_obs = self._observe_impl()
            return {
                "status": "stopped",
                "stop_reason": "step_budget_exhausted",
                "message": "Native episode step budget exhausted; call robot_finish.",
                "steps_executed": 0,
                "duration_s": 0.0,
                "fell": self._fell,
                "episode_budget_exhausted": True,
                **self._public_budget_fields(),
                "observation": fresh_obs,
            }

        # Preserve captured ObsFrameO snapshot & reject stale drifted observations
        pos_w_start, quat_w_start = self._env.read_sparse5_world()
        if observation_id is not None:
            snap = self._obs_cache.get(str(observation_id))
            if snap is None:
                return {
                    "status": "rejected",
                    "reason": "OBSERVATION_STALE",
                    "message": (
                        f"Unknown or expired observation_id={observation_id!r}; "
                        "call robot_observe again."
                    ),
                    "observation_id": observation_id,
                    **self._public_budget_fields(),
                }
            xy_drift = float(np.linalg.norm(pos_w_start[0, :2] - snap.pelvis_pos_w[:2]))
            live_yaw = float(yaw_from_quat_wxyz(quat_w_start[0]))
            dyaw = math.atan2(
                math.sin(live_yaw - snap.pelvis_yaw_w), math.cos(live_yaw - snap.pelvis_yaw_w)
            )
            yaw_drift_deg = abs(math.degrees(dyaw))
            if xy_drift > 0.10 or yaw_drift_deg > 10.0:
                return {
                    "status": "rejected",
                    "reason": "OBSERVATION_STALE",
                    "message": (
                        f"Observation {observation_id!r} is stale: pelvis drifted "
                        f"{xy_drift:.3f} m XY and {yaw_drift_deg:.1f} deg yaw since capture "
                        "(limits: 0.10 m XY, 10.0 deg yaw). Call robot_observe again before executing."
                    ),
                    "details": {
                        "xy_drift_m": round(xy_drift, 4),
                        "yaw_drift_deg": round(yaw_drift_deg, 2),
                        "max_xy_drift_m": 0.10,
                        "max_yaw_drift_deg": 10.0,
                    },
                    "observation_id": observation_id,
                    **self._public_budget_fields(),
                }
            pos_O_start, quat_O_start = snap.obs_frame.world_to_O_pose(pos_w_start, quat_w_start)
            start_state = OnlineStartState(
                robot="unitree_g1",
                obs_frame=snap.obs_frame,
                sparse5_pos_O=pos_O_start,
                sparse5_quat_O=quat_O_start,
                sparse5_pos_W=pos_w_start,
                sparse5_quat_W=quat_w_start,
                palm_pos_in_wrist_l=DEX3_GRASP_POCKET_IN_WRIST["left"]["pos"],
                palm_quat_in_wrist_l=DEX3_GRASP_POCKET_IN_WRIST["left"]["quat"],
                palm_pos_in_wrist_r=DEX3_GRASP_POCKET_IN_WRIST["right"]["pos"],
                palm_quat_in_wrist_r=DEX3_GRASP_POCKET_IN_WRIST["right"]["quat"],
            )
        else:
            start_state = OnlineStartState.from_world(
                "unitree_g1",
                pos_w_start,
                quat_w_start,
                palm_pos_in_wrist_l=DEX3_GRASP_POCKET_IN_WRIST["left"]["pos"],
                palm_quat_in_wrist_l=DEX3_GRASP_POCKET_IN_WRIST["left"]["quat"],
                palm_pos_in_wrist_r=DEX3_GRASP_POCKET_IN_WRIST["right"]["pos"],
                palm_quat_in_wrist_r=DEX3_GRASP_POCKET_IN_WRIST["right"]["quat"],
            )

        if not preview:
            self._end_idle_segment()

        try:
            traj = self.compiler.compile(start_state, command_dict)
        except CommandRejectedError as exc:
            return {
                "status": "rejected",
                "reason": exc.reason,
                "message": exc.message,
                "details": exc.details,
                "observation_id": observation_id or self._latest_obs_id,
                **self._public_budget_fields(),
            }

        return start_state, traj

    def _execute_impl(
        self, command_dict: dict[str, Any], observation_id: str | None = None
    ) -> dict[str, Any]:
        prepared = self._prepare_motion(command_dict, observation_id)
        if isinstance(prepared, dict):
            return prepared
        start_state, traj = prepared
        n_frames = int(traj.sparse5_pos_W.shape[0])
        kp_traj = np.concatenate([traj.sparse5_pos_W, traj.sparse5_quat_W], axis=-1).astype(
            np.float32
        )  # (T, 6, 7)

        self._plan_relaxed_hand_transitions(command_dict, start_state, traj)

        # Build frame -> list of (side, grip_mode)
        sched_by_frame: dict[int, list[tuple[str, str]]] = {}
        for f_idx, side, mode in traj.finger_schedule:
            sched_by_frame.setdefault(int(f_idx), []).append((str(side), str(mode)))

        w_steps = self._policy.W
        steps_executed = 0
        stop_reason = "completed"
        dt = 0.02
        next_tick = time.monotonic()

        guard = getattr(self, "_tracking_lost", None) if not command_dict.get("base_move") else None
        for t in range(n_frames):
            if self._budget_exhausted():
                stop_reason = "step_budget_exhausted"
                break

            # Apply scheduled Dex3 finger target updates (persists across turns & idle!)
            if t in sched_by_frame:
                for side, mode in sched_by_frame[t]:
                    self._apply_grip(side, mode)

            # Assemble (W+1, 6, 7) future lookahead window clamped at n_frames - 1
            idxs = np.minimum(t + np.arange(w_steps + 1), n_frames - 1)
            ref_win = kp_traj[idxs]
            self._hold_kp_6x7 = ref_win[0].copy()

            tick_idx = len(self._telemetry["sim_time_s"])
            step_info = self._step_single_tick(
                ref_win,
                is_idle=False,
                record_telemetry=True,
                check_visibility=(tick_idx == 0 or (t % 5 == 0)),
            )
            if not step_info.get("stepped", True):
                stop_reason = "step_budget_exhausted"
                break
            steps_executed += 1

            # NEVER break out early on private native _check_success()!
            # Only public stop conditions (fell or public step budget) may terminate early.
            if step_info["pelvis_z"] < _FALL_PELVIS_Z_M:
                self._fell = True
                stop_reason = "fell"
                self._cancel_hand_ramps()
                break
            if step_info["budget_exhausted"]:
                stop_reason = "step_budget_exhausted"
                self._cancel_hand_ramps()
                break

            if guard and guard(ref_win[0]):
                stop_reason = "tracking_error"
                self._cancel_hand_ramps()
                break

            if not self.paused:
                next_tick += dt
                rem = next_tick - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

        # Compute cmd vs measured tracking receipt in start observation frame O
        pos_w_end, quat_w_end = self._env.read_sparse5_world()
        end_pos_O, end_quat_O = start_state.obs_frame.world_to_O_pose(pos_w_end, quat_w_end)

        cmd_end_idx = min(max(steps_executed - 1, 0), n_frames - 1)
        cmd_pel_O = traj.sparse5_pos_O[cmd_end_idx, 0].astype(np.float64)
        cmd_pel_yaw = math.degrees(yaw_from_quat_wxyz(traj.sparse5_quat_O[cmd_end_idx, 0]))
        meas_pel_yaw = math.degrees(yaw_from_quat_wxyz(end_quat_O[0]))

        cmd_palms_O = {}
        meas_palms_O = {}
        palm_err_m = {}
        for side, w_idx in (("left", 2), ("right", 3)):
            p_loc = DEX3_GRASP_POCKET_IN_WRIST[side]["pos"]
            q_loc = DEX3_GRASP_POCKET_IN_WRIST[side]["quat"]
            cp_w = traj.palm_target_pos_W[side][cmd_end_idx].astype(np.float64)
            cp_O = start_state.obs_frame.world_to_O_point(cp_w)
            mp_O, _ = wrist_to_palm_pose(end_pos_O[w_idx], end_quat_O[w_idx], p_loc, q_loc)
            cmd_palms_O[side] = [round(float(x), 4) for x in cp_O]
            meas_palms_O[side] = [round(float(x), 4) for x in mp_O]
            palm_err_m[side] = round(float(np.linalg.norm(mp_O - cp_O)), 4)

        # Capture a candidate post-execute dual-view keyframe into _kf_progress_ring (temporal pruning, cap 32)
        if hasattr(self, "_kf_progress_ring") or hasattr(self, "_kf_mid_ring"):
            sem_disp_buf = self._telemetry.get("semantic_target_disp_m") or []
            last_sem_disp = float(sem_disp_buf[-1]) if sem_disp_buf else 0.0
            kf_mid = self._capture_dual_keyframe()
            if kf_mid is not None:
                if hasattr(self, "_kf_mid_ring") and len(self._kf_mid_ring) < 32:
                    self._kf_mid_ring.append(kf_mid)
                if hasattr(self, "_kf_progress_ring"):
                    self._append_progress_keyframe(
                        int(getattr(self, "_total_tick_counter", 0)),
                        float(last_sem_disp),
                        kf_mid,
                        max_len=32,
                    )

        fresh_obs = self._observe_impl()
        receipt = {
            "status": "stopped" if self._fell or stop_reason == "tracking_error" else "ok",
            "stop_reason": stop_reason,
            "steps_executed": steps_executed,
            "duration_s": round(steps_executed * 0.02, 3),
            "stretched": bool(traj.notes.get("stretched", False)),
            "stretched_duration_s": traj.notes.get("stretched_duration_s"),
            "fell": self._fell,
            "episode_budget_exhausted": self._budget_exhausted(),
            **self._public_budget_fields(),
            "cmd_vs_measured": {
                "pelvis_cmd_O": [round(float(x), 4) for x in cmd_pel_O],
                "pelvis_meas_O": [round(float(x), 4) for x in end_pos_O[0]],
                "pelvis_pos_err_m": round(float(np.linalg.norm(end_pos_O[0] - cmd_pel_O)), 4),
                "pelvis_yaw_cmd_deg": round(cmd_pel_yaw, 2),
                "pelvis_yaw_meas_deg": round(meas_pel_yaw, 2),
                "left_palm_cmd_O": cmd_palms_O["left"],
                "left_palm_meas_O": meas_palms_O["left"],
                "left_palm_err_m": palm_err_m["left"],
                "right_palm_cmd_O": cmd_palms_O["right"],
                "right_palm_meas_O": meas_palms_O["right"],
                "right_palm_err_m": palm_err_m["right"],
                "grip": dict(self._grip_mode),
            },
            "observation": fresh_obs,
        }
        return receipt

    def execute(
        self, command_dict: dict[str, Any], observation_id: str | None = None
    ) -> dict[str, Any]:
        """Compile and execute a whole-body ``Sparse5Command`` and return receipt + fresh observation."""
        return self._call_owner(lambda: self._execute_impl(command_dict, observation_id))

    def get_private_score(self) -> dict[str, Any]:
        """Evaluate private native benchmark score (NEVER exposed to the agent!)."""
        return self._call_owner(lambda: self._env.score() if self._env is not None else {})

    def get_idle_stats(self) -> dict[str, Any]:
        """Return measured idle-hold drift & grip retention diagnostics."""
        return self._call_owner(
            lambda: {
                "paused": self.paused,
                "idle_ticks": int(self._idle_ticks),
                "idle_duration_s": round(self._idle_ticks * 0.02, 3),
                "idle_max_pelvis_drift_m": round(float(self._idle_max_pelvis_drift_m), 5),
                "idle_max_palm_drift_m": round(float(self._idle_max_palm_drift_m), 5),
                "idle_drift_30s_pelvis_m": (
                    None
                    if self._idle_drift_30s_pelvis_m is None
                    else round(float(self._idle_drift_30s_pelvis_m), 5)
                ),
                "idle_drift_30s_palm_m": (
                    None
                    if self._idle_drift_30s_palm_m is None
                    else round(float(self._idle_drift_30s_palm_m), 5)
                ),
                "idle_drift_60s_pelvis_m": (
                    None
                    if self._idle_drift_60s_pelvis_m is None
                    else round(float(self._idle_drift_60s_pelvis_m), 5)
                ),
                "idle_drift_60s_palm_m": (
                    None
                    if self._idle_drift_60s_palm_m is None
                    else round(float(self._idle_drift_60s_palm_m), 5)
                ),
                "idle_grip_drop": bool(self._idle_grip_drop),
            }
        )

    def _save_telemetry_impl(self) -> Path:
        out_path = self.record_dir / "exec_50hz.npz"
        n = len(self._telemetry["sim_time_s"])
        if n == 0:
            l1_kp = np.zeros((0, 6, 7), dtype=np.float32)
            l2_kp = np.zeros((0, 6, 7), dtype=np.float32)
            meas_kp = np.zeros((0, 6, 7), dtype=np.float32)
            q_meas = np.zeros((0, 29), dtype=np.float32)
            qd_meas = np.zeros((0, 29), dtype=np.float32)
            sim_t = np.zeros((0,), dtype=np.float64)
            arrays = {
                "time_s": sim_t,
                "sim_time_s": sim_t,
                "wall_time_s": np.zeros((0,), dtype=np.float64),
                "qpos": q_meas,
                "qvel": qd_meas,
                "q_meas_29": q_meas,
                "qd_meas_29": qd_meas,
                "q_des_29": np.zeros((0, 29), dtype=np.float32),
                "raw_action_29": np.zeros((0, 29), dtype=np.float32),
                "hand_cmd_14": np.zeros((0, 14), dtype=np.float32),
                "hand_meas_14": np.zeros((0, 14), dtype=np.float32),
                "l1_nominal_kp": l1_kp,
                "l2_dispatched_kp": l2_kp,
                "l2_measured_kp": meas_kp,
                "l1_sparse5_pos_W": np.zeros((0, 6, 3), dtype=np.float32),
                "l2_ref_kp_W": l2_kp,
                "meas_sparse5_pos_W": np.zeros((0, 6, 3), dtype=np.float32),
                "torque_sat_frac": np.zeros((0,), dtype=np.float32),
                "max_torque_ratio": np.zeros((0,), dtype=np.float32),
                "hand_torque_sat_frac": np.zeros((0,), dtype=np.float32),
                "max_hand_torque_ratio": np.zeros((0,), dtype=np.float32),
                "self_collision": np.zeros((0,), dtype=np.bool_),
                "pelvis_z": np.zeros((0,), dtype=np.float32),
                "upright_cos": np.zeros((0,), dtype=np.float32),
                "hand_obj_contact_left": np.zeros((0,), dtype=np.bool_),
                "hand_obj_contact_right": np.zeros((0,), dtype=np.bool_),
                "hand_object_contact": np.zeros((0,), dtype=np.bool_),
                "hand_semantic_target_contact": np.zeros((0,), dtype=np.bool_),
                "object_max_speed_mps": np.zeros((0,), dtype=np.float32),
                "target_speed_mps": np.zeros((0,), dtype=np.float32),
                "target_disp_m": np.zeros((0,), dtype=np.float32),
                "semantic_target_disp_m": np.zeros((0,), dtype=np.float32),
                "is_idle": np.zeros((0,), dtype=np.bool_),
                "vis_measured": np.zeros((0,), dtype=np.bool_),
                "vis_in_fov": np.zeros((0,), dtype=np.bool_),
                "vis_los_clear": np.zeros((0,), dtype=np.bool_),
            }
        else:
            l1_kp = np.stack(self._telemetry["l1_nominal_kp"], axis=0)
            l2_kp = np.stack(self._telemetry["l2_dispatched_kp"], axis=0)
            meas_kp = np.stack(self._telemetry["l2_measured_kp"], axis=0)
            q_meas = np.stack(self._telemetry["q_meas_29"], axis=0)
            qd_meas = np.stack(self._telemetry["qd_meas_29"], axis=0)
            sim_t = np.asarray(self._telemetry["sim_time_s"], dtype=np.float64)
            target_spd = np.asarray(self._telemetry["target_speed_mps"], dtype=np.float32)
            arrays = {
                "time_s": sim_t,
                "sim_time_s": sim_t,
                "wall_time_s": np.asarray(self._telemetry["wall_time_s"], dtype=np.float64),
                "qpos": q_meas,
                "qvel": qd_meas,
                "q_meas_29": q_meas,
                "qd_meas_29": qd_meas,
                "q_des_29": np.stack(self._telemetry["q_des_29"], axis=0),
                "raw_action_29": np.stack(self._telemetry["raw_action_29"], axis=0),
                "hand_cmd_14": np.stack(self._telemetry["hand_cmd_14"], axis=0),
                "hand_meas_14": np.stack(self._telemetry["hand_meas_14"], axis=0),
                "l1_nominal_kp": l1_kp,
                "l2_dispatched_kp": l2_kp,
                "l2_measured_kp": meas_kp,
                "l1_sparse5_pos_W": l1_kp[:, :, :3].copy(),
                "l2_ref_kp_W": l2_kp,
                "meas_sparse5_pos_W": meas_kp[:, :, :3].copy(),
                "torque_sat_frac": np.asarray(self._telemetry["torque_sat_frac"], dtype=np.float32),
                "max_torque_ratio": np.asarray(self._telemetry["max_torque_ratio"], dtype=np.float32),
                "hand_torque_sat_frac": np.asarray(
                    self._telemetry["hand_torque_sat_frac"], dtype=np.float32
                ),
                "max_hand_torque_ratio": np.asarray(
                    self._telemetry["max_hand_torque_ratio"], dtype=np.float32
                ),
                "self_collision": np.asarray(self._telemetry["self_collision"], dtype=np.bool_),
                "pelvis_z": np.asarray(self._telemetry["pelvis_z"], dtype=np.float32),
                "upright_cos": np.asarray(self._telemetry["upright_cos"], dtype=np.float32),
                "hand_obj_contact_left": np.asarray(
                    self._telemetry["hand_obj_contact_left"], dtype=np.bool_
                ),
                "hand_obj_contact_right": np.asarray(
                    self._telemetry["hand_obj_contact_right"], dtype=np.bool_
                ),
                "hand_object_contact": np.asarray(
                    self._telemetry["hand_object_contact"], dtype=np.bool_
                ),
                "hand_semantic_target_contact": np.asarray(
                    self._telemetry.get(
                        "hand_semantic_target_contact", self._telemetry["hand_object_contact"]
                    ),
                    dtype=np.bool_,
                ),
                "object_max_speed_mps": target_spd,
                "target_speed_mps": target_spd,
                "target_disp_m": np.asarray(self._telemetry["target_disp_m"], dtype=np.float32),
                "semantic_target_disp_m": np.asarray(
                    self._telemetry.get("semantic_target_disp_m", self._telemetry["target_disp_m"]),
                    dtype=np.float32,
                ),
                "is_idle": np.asarray(self._telemetry["is_idle"], dtype=np.bool_),
                "vis_measured": np.asarray(self._telemetry["vis_measured"], dtype=np.bool_),
                "vis_in_fov": np.asarray(self._telemetry["vis_in_fov"], dtype=np.bool_),
                "vis_los_clear": np.asarray(self._telemetry["vis_los_clear"], dtype=np.bool_),
            }
        # Scalar idle metadata packed into npz for verifier
        arrays["idle_ticks"] = np.array(self._idle_ticks, dtype=np.int64)
        arrays["idle_max_pelvis_drift_m"] = np.array(self._idle_max_pelvis_drift_m, dtype=np.float32)
        arrays["idle_max_palm_drift_m"] = np.array(self._idle_max_palm_drift_m, dtype=np.float32)
        arrays["idle_grip_drop"] = np.array(self._idle_grip_drop, dtype=np.bool_)

        np.savez_compressed(out_path, **arrays)
        return out_path

    def save_telemetry(self) -> Path:
        """Persist triple-track 50 Hz telemetry to ``record_dir / 'exec_50hz.npz'``."""
        return self._call_owner(self._save_telemetry_impl)

    def _save_video_if_recorded(self) -> Path | None:
        if not self.record_video or not self._video_frames:
            return None
        mp4_path = self.record_dir / "rollout.mp4"
        try:
            import imageio

            imageio.mimwrite(str(mp4_path), self._video_frames, fps=25)
            self._video_path = mp4_path
            return mp4_path
        except Exception:
            webp_path = self.record_dir / "rollout.webp"
            pil_frames = [Image.fromarray(f, mode="RGB") for f in self._video_frames]
            pil_frames[0].save(
                str(webp_path),
                save_all=True,
                append_images=pil_frames[1:],
                duration=40,
                loop=0,
                quality=75,
            )
            self._video_path = webp_path
            return webp_path

    def _save_audit_keyframes_montage(self) -> Path | None:
        """Assemble private 3x2 (6-panel) strictly chronological dual-view storyboard at ``audit_keyframes.jpg``."""
        t0 = getattr(self, "_kf_t0", None)
        tend = getattr(self, "_kf_tend", None)
        mid_ring = list(getattr(self, "_kf_mid_ring", None) or [])
        prog_ring = list(getattr(self, "_kf_progress_ring", None) or [])
        tail_ring = list(getattr(self, "_kf_tail_ring", None) or [])
        contact_best = getattr(self, "_kf_contact_best", None)
        contact_best_tick = int(getattr(self, "_kf_contact_best_tick", -1))
        contact_best_disp = float(getattr(self, "_kf_contact_best_disp", -1.0))
        peak_disp_frame = getattr(self, "_kf_peak_disp_frame", None)
        peak_disp_val = float(getattr(self, "_kf_peak_disp_val", -1.0))
        peak_disp_tick = int(getattr(self, "_kf_peak_disp_tick", -1))

        if t0 is None and tend is None and not prog_ring and not mid_ring and not tail_ring:
            return None

        total_ticks = int(getattr(self, "_total_tick_counter", getattr(self, "_active_tick_counter", 0)))
        if total_ticks <= 0 and prog_ring:
            total_ticks = max(int(item[0]) for item in prog_ring)
        if total_ticks <= 0 and tail_ring:
            total_ticks = max(int(item[0]) for item in tail_ring)
        if total_ticks <= 0:
            total_ticks = max(0, contact_best_tick, peak_disp_tick)

        # Unified timestamped candidate pool: {tick: (tick, disp, frame)}
        by_tick: dict[int, tuple[int, float, np.ndarray]] = {}

        def _add_cand(tick: int, disp: float, frame: np.ndarray | None) -> None:
            if frame is None or tick < 0:
                return
            prev = by_tick.get(tick)
            if prev is None or disp > prev[1]:
                by_tick[int(tick)] = (int(tick), float(disp), frame)

        for tick_t, frame_t in tail_ring:
            _add_cand(int(tick_t), 0.0, frame_t)
        for tick_p, disp_p, frame_p in prog_ring:
            _add_cand(int(tick_p), float(disp_p), frame_p)
        if contact_best is not None and contact_best_tick >= 0:
            _add_cand(contact_best_tick, max(0.0, contact_best_disp), contact_best)
        if peak_disp_frame is not None and peak_disp_tick >= 0:
            _add_cand(peak_disp_tick, max(0.0, peak_disp_val), peak_disp_frame)

        # Prefer strict interior timestamps (0 < tick < total_ticks) so Panels 2..5 never duplicate t=0 or t_end
        strict_interior = [by_tick[t] for t in sorted(by_tick.keys()) if 0 < t < total_ticks]
        pool = strict_interior if strict_interior else [by_tick[t] for t in sorted(by_tick.keys()) if t > 0]

        chosen_ticks: list[int] = []
        chosen_set: set[int] = set()
        peak_chosen_tick: int | None = None

        def _claim(entry: tuple[int, float, np.ndarray]) -> None:
            t_val = entry[0]
            if t_val not in chosen_set:
                chosen_set.add(t_val)
                chosen_ticks.append(t_val)

        if pool:
            # 1. Pick actual pre-end tail sample closest to total_ticks - 25 (0.5 s before end)
            tail_target = max(1, total_ticks - 25)
            tail_entry = min(pool, key=lambda e: (abs(e[0] - tail_target), -e[0]))
            _claim(tail_entry)

            # 2. Pick peak-progress/contact sample (if meaningful displacement > 0.02 and distinct from tail)
            remaining = [e for e in pool if e[0] not in chosen_set]
            if remaining:
                lo_t = 0.08 * float(max(total_ticks, 1))
                hi_t = 0.95 * float(max(total_ticks, 1))
                window_cands = [e for e in remaining if lo_t <= float(e[0]) <= hi_t and e[1] > 0.02]
                any_disp_cands = [e for e in remaining if e[1] > 0.02]
                peak_pool = window_cands if window_cands else any_disp_cands
                if peak_pool:
                    best_peak = max(
                        peak_pool,
                        key=lambda e: (e[1], -abs(e[0] - 0.50 * float(max(total_ticks, 1)))),
                    )
                    _claim(best_peak)
                    peak_chosen_tick = best_peak[0]

            # 3. Fill remaining interior slots (up to 4 total) with closest distinct timestamps to 25%, 50%, 75%
            for frac in (0.25, 0.50, 0.75):
                if len(chosen_ticks) >= 4:
                    break
                remaining = [e for e in pool if e[0] not in chosen_set]
                if not remaining:
                    break
                target_t = frac * float(max(total_ticks, 1))
                best_e = min(remaining, key=lambda e: abs(e[0] - target_t))
                _claim(best_e)

            # 4. If still < 4 and unused distinct candidates remain, maximize min spacing to existing picks
            while len(chosen_ticks) < 4:
                remaining = [e for e in pool if e[0] not in chosen_set]
                if not remaining:
                    break
                ref_ticks = [0, *chosen_ticks, total_ticks]
                best_e = max(
                    remaining,
                    key=lambda e: min(abs(e[0] - rt) for rt in ref_ticks),
                )
                _claim(best_e)

        # Strictly sort selected interior panels in chronological ascending tick order!
        chosen_ticks.sort()
        interior_entries: list[tuple[int | None, np.ndarray]] = [
            (t_val, by_tick[t_val][2]) for t_val in chosen_ticks[:4]
        ]

        fallback_tick: int | None
        if tend is not None:
            fallback = tend
            fallback_tick = total_ticks
        elif t0 is not None:
            fallback = t0
            fallback_tick = 0
        elif interior_entries:
            fallback = interior_entries[-1][1]
            fallback_tick = interior_entries[-1][0]
        else:
            fallback = mid_ring[-1]
            fallback_tick = None
        assert fallback is not None

        # Pad to 4 interior frames ONLY using real captured frames with their exact capture ticks
        # (never fabricate estimated timestamps for untimestamped _kf_mid_ring frames!).
        if not interior_entries and mid_ring:
            for frac in (0.25, 0.50, 0.75, 0.90):
                idx = min(len(mid_ring) - 1, max(0, int(round(frac * (len(mid_ring) - 1)))))
                interior_entries.append((None, mid_ring[idx]))
        while len(interior_entries) < 4:
            if interior_entries:
                interior_entries.append(interior_entries[-1])
            else:
                interior_entries.append((fallback_tick, fallback))

        def _fmt_interior_label(idx_in_four: int, tick_val: int | None) -> str:
            if tick_val is None:
                return "mid (untracked)"
            t_sec = tick_val * 0.02
            dt_end = max(0.0, (total_ticks - tick_val) * 0.02)
            if peak_chosen_tick is not None and tick_val == peak_chosen_tick:
                return f"t={t_sec:.2f}s (peak)"
            if idx_in_four == 3 and 0.15 <= dt_end <= 0.85:
                return f"t={t_sec:.2f}s (t_end-{dt_end:.2f}s)"
            return f"t={t_sec:.2f}s"

        end_sec = total_ticks * 0.02
        panels: list[tuple[str, np.ndarray]] = [
            ("t=0.00s (head | 3rd-person)", t0 if t0 is not None else fallback),
        ]
        for idx_i, (tick_val, frame_val) in enumerate(interior_entries):
            panels.append((_fmt_interior_label(idx_i, tick_val), frame_val))
        panels.append((f"t={end_sec:.2f}s (t_end)", tend if tend is not None else fallback))
        self._last_audit_panel_ticks = [
            0,
            *[(-1 if t is None else int(t)) for t, _ in interior_entries],
            total_ticks,
        ]

        h, w, _ = panels[0][1].shape
        canvas = Image.new("RGB", (w * 2, h * 3), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        coords = [(0, 0), (w, 0), (0, h), (w, h), (0, h * 2), (w, h * 2)]
        for (label, frame), (ox, oy) in zip(panels, coords):
            pil = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
            if pil.size != (w, h):
                pil = pil.resize((w, h), Image.Resampling.BILINEAR)
            canvas.paste(pil, (ox, oy))
            box_w = max(140, min(w - 8, len(label) * 7 + 14))
            draw.rectangle([ox + 4, oy + 4, ox + box_w, oy + 20], fill=(0, 0, 0))
            draw.text((ox + 8, oy + 6), label, fill=(255, 255, 0))

        out_path = self.record_dir / "audit_keyframes.jpg"
        canvas.save(str(out_path), format="JPEG", quality=85)
        return out_path

    def close_current_thread_renderers(self) -> None:
        """Close EGL renderers owned by the calling thread (safe for broker worker teardown)."""
        env = getattr(self, "_env", None)
        fn = getattr(env, "close_current_thread_renderers", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _close_impl(self) -> dict[str, Any]:
        score = {}
        if self._env is not None:
            self._kf_tend = self._capture_dual_keyframe()
            try:
                score = self._env.score()
            except Exception:
                score = {}
        self._save_telemetry_impl()
        if self._env is not None:
            self._env.close()
            self._env = None
        return score

    def close(self) -> dict[str, Any]:
        """Finalize telemetry, benchmark score, optional video, and release MuJoCo/EGL cleanly.

        Owner-thread EGL shutdown is strictly bounded to <= 5 s and never deadlocks even if the
        background physics thread crashed; CPU-only video encoding runs on the caller thread after
        EGL teardown so long ``--unpaused`` recordings cannot time out ``_close_impl()``.
        """
        if self._closed:
            return {}
        t_start = time.monotonic()
        score: dict[str, Any] = {}
        try:
            if self.paused or self._owner_thread is None:
                score = self._close_impl()
            elif not self._owner_dead.is_set():
                try:
                    score = self._call_owner(self._close_impl, timeout_s=3.0)
                except Exception:
                    score = {}
            else:
                # Owner thread already crashed: save telemetry safely without touching EGL
                try:
                    self._save_telemetry_impl()
                except Exception:
                    pass
        finally:
            self._closed = True
            if self._owner_thread is not None:
                self._stop_event.set()
                try:
                    self._cmd_queue.put_nowait(None)
                except Exception:
                    pass
                remaining = max(0.1, 5.0 - (time.monotonic() - t_start))
                self._owner_thread.join(timeout=remaining)
                self._owner_thread = None
        try:
            self._save_video_if_recorded()
        except Exception:
            pass
        try:
            self._save_audit_keyframes_montage()
        except Exception:
            pass
        return score
