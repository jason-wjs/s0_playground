"""Serial, single-host event log. The handoff is a disposable projection."""

import fcntl
import json
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .job import DevJob


@dataclass
class State:
    spent_gpu_hours: float = 0
    training_trials_used: int = 0
    final_evals_used: int = 0
    completed_trials: list[str] = field(default_factory=list)
    running_or_orphaned_trials: list[str] = field(default_factory=list)
    interrupted_trials: list[str] = field(default_factory=list)
    best_candidate: str | None = None
    baseline: dict = field(default_factory=dict)
    history: list[str] = field(default_factory=list)
    next_action: str = "Reproduce the parent on the development split."


@contextmanager
def locked(run_dir: Path):
    """Serialize recovery, budget checks and reservations across CLI processes."""
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def append_event(run_dir: Path, event: str, **fields) -> None:
    row = {"event": event, "time": time.time(), **fields}
    with (run_dir / "ledger.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _pid_alive(pid: int, *, pgroup: bool = False) -> bool:
    if pid <= 0:
        return False
    try:
        if pgroup:
            os.killpg(pid, 0)
        else:
            os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _alive(start: dict, worker_pgids: list[int] | None = None) -> bool | None:
    """Return True if supervisor or worker pgroup is alive, False if confirmed dead, None if foreign host."""
    if start["hostname"] != socket.gethostname():
        return None
    if _pid_alive(start["pid"], pgroup=False):
        return True
    for pgid in worker_pgids or ():
        if _pid_alive(pgid, pgroup=True):
            return True
    return False


def reconstruct(run_dir: Path, *, recover: bool = False) -> State:
    """Call under locked() when persisting interruptions."""
    state = State()
    pending = {}
    worker_pgids: dict[str, list[int]] = {}
    ledger = run_dir / "ledger.jsonl"
    for line in ledger.read_text().splitlines() if ledger.exists() else ():
        row = json.loads(line)
        event, trial = row["event"], row["trial_id"]
        if event == "start":
            pending[trial] = row
            worker_pgids[trial] = []
            state.training_trials_used += row["command"] == "train"
            state.final_evals_used += row["mode"] == "final"
        elif event == "worker":
            if trial in pending and row.get("worker_pgid"):
                worker_pgids[trial].append(int(row["worker_pgid"]))
        elif event in ("finish", "interrupted"):
            start = pending.pop(trial)
            worker_pgids.pop(trial, None)
            state.spent_gpu_hours += row["gpu_hours"]
            if event == "finish":
                state.completed_trials.append(trial)
                state.baseline.update(row.get("baseline", {}))
            else:
                state.interrupted_trials.append(trial)
            outcome = row["exit_code"] if event == "finish" else event
            state.history.append(f"{trial} ({start['command']}, {outcome}) — {start['hypothesis']}")
            state.next_action = f"Inspect trials/{trial}/trial.json and logs before another trial."
        elif event == "decision":
            verdict = row["verdict"]
            state.baseline = row["baseline"] or state.baseline
            if verdict == "PASS":
                state.best_candidate = trial
            elif row["mode"] == "final" or state.best_candidate == trial:
                state.best_candidate = None
            state.history.append(f"{trial} — {verdict} — {', '.join(row['reasons']) or 'targets met'}")
            state.next_action = row["next_action"]
        else:
            raise ValueError(f"Unknown ledger event: {event}")
    for trial, start in pending.items():
        elapsed = max(1.0, time.time() - start["time"])
        est = float(start.get("estimated_gpu_hours", 0.0))
        raw_cost = elapsed * start["gpus"] / 3600
        # Bound elapsed GPU cost by the trial's reserved cap (never over-charge full remaining budget on quick crash).
        cost = min(raw_cost, est) if est > 0 else raw_cost
        alive = _alive(start, worker_pgids.get(trial))
        if alive is False:
            if recover:
                append_event(run_dir, "interrupted", trial_id=trial, gpu_hours=cost, wall_s=elapsed)
                return reconstruct(run_dir, recover=True)
        state.spent_gpu_hours += cost
        state.running_or_orphaned_trials.append(trial)
        if alive is None:
            state.next_action = f"Confirm {trial} stopped on foreign host {start['hostname']} before continuing."
        else:
            state.next_action = f"Verify the process and outputs of {trial} before continuing."
    return state


def handoff(run_dir: Path, job: DevJob) -> State:
    with locked(run_dir):
        state = reconstruct(run_dir, recover=True)
        budget = job.budget
        created = json.loads((run_dir / "preflight.json").read_text())["created"]
        wall = budget.wall_clock_hours - (time.time() - created) / 3600
        lines = [
            f"# {job.job_id} ({job.robot}, {job.task_type})",
            "",
            f"Parent policy `{job.parent_policy['yaml_path']}`",
            f"Baseline metrics `{json.dumps(state.baseline, sort_keys=True) if state.baseline else 'pending'}`",
            "",
            "## Trials and excluded hypotheses",
            "",
            *(f"- {line}" for line in state.history),
            *(f"- {trial} running or unresolved" for trial in state.running_or_orphaned_trials),
            "",
            "## Remaining budget",
            "",
            f"- {max(0, budget.gpu_hours - state.spent_gpu_hours):.4f} GPU-h",
            f"- {budget.max_training_trials - state.training_trials_used} training trials",
            f"- {budget.max_final_evaluations - state.final_evals_used} final evaluations",
            f"- {max(0, wall):.3f} wall hours",
            "",
            f"Best passing candidate — {state.best_candidate or 'none'}",
            "",
            f"Next action — {state.next_action}",
        ]
        (run_dir / "decision.md").write_text("\n".join(lines) + "\n")
        return state
