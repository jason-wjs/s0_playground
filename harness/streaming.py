"""Opt-in owner-thread execution for Sparse5. No policy, scene or score access by clients."""

from dataclasses import dataclass

import numpy as np

from .session import _FALL_PELVIS_Z_M, HarnessSession

GUIDE = """Optional robot_execute command extensions. Preserve the latest observation_id.
For a sequence in one stationary camera frame use command={"mode":"chain","stages":[cmd1,cmd2,...]}
for 1-4 ordinary commands, e.g. reach, grip, lift. Each stage starts from measured state.
A failed stage cancels the rest. Reobserve after walking. Add mode="check" to a normal command for
a dry run (counts a call). In live mode add mode="dispatch" for immediate return during motion.
Observe to see progress. Use {"mode":"stop","run_id":N} or mode="replace" with run_id and new
command to interrupt arm motion. Stop during walking completes the stride sequence without new grips.
Finish only after motion ends. Use normal synchronous commands when you need the resulting image."""


@dataclass
class Motion:
    frames: np.ndarray
    fingers: list
    walking: bool
    tick: int = 0
    stopping: bool = False


class StreamingMixin:
    streaming = True
    _active_motion = None
    _run_id = 0
    _reason = "idle"
    _bad_ticks = 0
    _error_m = 0.0

    def _progress(self):
        motion = self._active_motion
        return {
            "run_id": self._run_id,
            "state": self._reason,
            "remaining_s": 0
            if motion is None
            else round((len(motion.frames) - motion.tick) / 50, 2),
            "wrist_error_m": round(self._error_m, 4),
        }

    def _observe_impl(self):
        return dict(super()._observe_impl(), motion=self._progress())

    def _tracking_lost(self, target):
        actual = self._env.read_sparse5_world()[0]
        self._error_m = float(
            np.linalg.norm(actual[2:4] - target[2:4, :3], axis=1).max()
        )
        self._bad_ticks = self._bad_ticks + 1 if self._error_m > 0.18 else 0
        return self._bad_ticks >= 5

    def _prepare_motion(self, command_dict, observation_id, *, preview=False):
        result = super()._prepare_motion(command_dict, observation_id, preview=preview)
        if isinstance(result, dict) and result.get("reason") == "UNREACHABLE_WRIST":
            d = result["details"]
            delta = np.subtract(d["wrist_pos_O"], d["shoulder_pos_O"])
            d["min_shoulder_shift_O_m"] = (
                (delta * (d["excess_m"] / d["dist_m"])).round(4).tolist()
            )
        return result

    def _cancel(self, reason):
        motion = self._active_motion
        self._reason = reason
        self._cancel_hand_ramps()
        if motion.walking:
            motion.stopping = True
            motion.fingers = []
            self._reason = "stopping_" + reason
        else:
            self._active_motion = None

    def _step_idle_hold_tick(self):
        if getattr(self, "_freeze_idle", False):
            return
        motion = self._active_motion
        if motion is None:
            return super()._step_idle_hold_tick()
        t = motion.tick
        for frame, side, grip in motion.fingers:
            if frame == t:
                self._apply_grip(side, grip)
        indexes = np.minimum(t + np.arange(self._policy.W + 1), len(motion.frames) - 1)
        window = motion.frames[indexes]
        self._hold_kp_6x7 = window[0].copy()
        info = self._step_single_tick(
            window, is_idle=False, check_visibility=t % 5 == 0
        )
        motion.tick += 1
        if info["pelvis_z"] < _FALL_PELVIS_Z_M or self._budget_exhausted():
            self._fell = info["pelvis_z"] < _FALL_PELVIS_Z_M
            self._reason = "fell" if self._fell else "step_budget_exhausted"
            self._cancel_hand_ramps()
            self._active_motion = None
            return
        if not motion.stopping and self._tracking_lost(window[0]):
            self._cancel("tracking_error")
        if self._active_motion and motion.tick == len(motion.frames):
            self._active_motion = None
            self._reason = (
                self._reason.removeprefix("stopping_")
                if motion.stopping
                else "completed"
            )

    def _chain(self, stages, oid):
        if (
            not isinstance(stages, list)
            or not 1 <= len(stages) <= 4
            or any(
                not isinstance(s, dict)
                or not s
                or {"mode", "stages", "run_id"} & s.keys()
                for s in stages
            )
        ):
            return {"status": "rejected", "reason": "INVALID_STAGES"}
        total = 0
        for i, stage in enumerate(stages):
            result = self._execute_impl(stage, oid)
            total += result.get("steps_executed", 0)
            if result.get("stop_reason") != "completed":
                if i and "observation" not in result:
                    result["observation"] = self._observe_impl()
                break
        return dict(
            result, stages_attempted=i + 1, steps_executed=total, duration_s=total / 50
        )

    def _execute_impl(self, command_dict, observation_id=None):
        self._bad_ticks = 0
        return super()._execute_impl(command_dict, observation_id)

    def _control(self, command, oid):
        cmd = dict(command)
        mode = cmd.pop("mode", None)
        rid = cmd.pop("run_id", None)
        active = self._active_motion
        if mode == "status":
            return dict(
                status="ok", motion=self._progress(), **self._public_budget_fields()
            )
        if mode in ("stop", "replace"):
            if active is None or rid != self._run_id or active.stopping:
                return {"status": "rejected", "reason": "STALE_RUN"}
            if mode == "stop":
                self._cancel("cancelled")
                return {"status": "ok", "motion": self._progress()}
            if active.walking:
                return {"status": "rejected", "reason": "WALK_IN_PROGRESS"}
        elif active and mode != "check":
            return {"status": "rejected", "reason": "BUSY", "motion": self._progress()}
        if mode is None:
            return self._execute_impl(cmd, oid)
        if mode == "chain" and set(cmd) == {"stages"}:
            return self._chain(cmd["stages"], oid)
        if mode not in ("dispatch", "replace", "check") or not cmd:
            return {"status": "rejected", "reason": "INVALID_SCHEMA"}
        if self.paused and mode != "check":
            return {"status": "rejected", "reason": "LIVE_ONLY"}
        prepared = self._prepare_motion(cmd, oid, preview=True)
        if isinstance(prepared, dict):
            return prepared
        start_state, traj = prepared
        if mode == "check":
            return dict(
                status="ok",
                steps_executed=0,
                duration_s=len(traj.sparse5_pos_W) / 50,
                pelvis_end_O=traj.sparse5_pos_O[-1, 0].round(4).tolist(),
                **self._public_budget_fields(),
            )
        frames = np.concatenate(
            (traj.sparse5_pos_W, traj.sparse5_quat_W), axis=-1
        ).astype(np.float32)
        self._end_idle_segment()
        if mode == "replace":
            self._cancel_hand_ramps()
        self._plan_relaxed_hand_transitions(cmd, start_state, traj)
        self._active_motion = Motion(
            frames, list(traj.finger_schedule), bool(cmd.get("base_move"))
        )
        self._run_id += 1
        self._reason, self._bad_ticks, self._error_m = "running", 0, 0.0
        return dict(
            status="ok", motion=self._progress(), **self._public_budget_fields()
        )

    def execute(self, command_dict, observation_id=None):
        return self._call_owner(lambda: self._control(command_dict, observation_id))


class StreamingSession(StreamingMixin, HarnessSession):
    """Pass this session to RobotBroker for the extended five-tool schema."""
