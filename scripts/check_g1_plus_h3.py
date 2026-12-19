"""Probe HRD's native H3 broker on S0 B2 in EmptyEnv. No teacher or task labels.

Run with the Iter 8 Python environment after the paired lab and hrd checks.
The shared numeric subset exercises five tools, excluding segmentation.
"""

import argparse
import base64
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

from experiments.frontier import play
from hrd.g1plus import session as native
from hrd.verify import obs_audit
from hrd.verify.isolation import IsolationError, validate_public_command

from harness.broker import PROVENANCE_PUBLIC_MCP
from scripts.check_g1_plus_interface import ROOT, _gap, _sha, requests
from scripts.g1_plus_plants import LabProbe

BUDGET = ("steps_remaining", "sim_time_budget_s", "sim_time_remaining_s")


class H3Lab(LabProbe):
    """Translate at dispatch, before the broker returns or records anything."""

    obs_audit_mode = "B2"

    @property
    def _env(self):
        return self.lab

    @property
    def _idle_ticks(self):
        return self.idle_ticks

    def _call(self, fn):
        # FrontierBroker dispatches the entire live request on the owner.
        return fn() if threading.current_thread() is self._thread else super()._call(fn)

    _call_owner = _call

    def freeze_idle(self):
        self.set_paused(True)

    def clock_metadata(self):
        return dict(clock_mode="paused" if self.paused else "unpaused", idle_ticks=self.idle_ticks)

    def _observe(self):
        obs = super()._observe()
        budget, tick = self.lab.effective_max_steps, obs["exposure_sim_step"]
        if tick != self.lab.step_count or not 0 <= tick <= budget:
            raise ValueError("Native time or budget differs from the exposure")
        obs.update(steps_remaining=budget - tick, sim_time_budget_s=budget / 50,
                   sim_time_remaining_s=(budget - tick) / 50)
        return obs

    def execute(self, command, observation_id):
        try:
            command = validate_public_command(command)
        except IsolationError:
            return {"status": "rejected", "reason": "INVALID_SCHEMA",
                    "message": "Check the H3 command, gaze frame and target range before retrying."}
        if command.get("observe_at"):
            command["pause_after_observe"] = True
        reply = super().execute(command, observation_id)
        if reply["status"] == "rejected":
            return reply
        # The broker records idle deltas per turn. The exposure carries the clock.
        reply.pop("idle_ticks")
        reply.pop("sim_time_s")
        stops = reply.pop("intermediate_observations", [])
        if reply["stop_reason"] == "step_budget_exhausted":
            # Native H3 acknowledges a partially executed action. Only a
            # subsequent request with zero remaining ticks is stopped outright.
            reply["status"] = "ok" if reply["steps_executed"] else "stopped"
            reply.pop("planned_steps", None)
        elif reply["status"] == "paused_for_replan":
            if (not command.get("observe_at") or reply["stop_reason"] != "observe_at"
                    or len(stops) != 1 or stops[0] is not reply["observation"]
                    or not 0 < reply["steps_executed"] < reply["planned_steps"]):
                raise ValueError("Inconsistent first intermediate exposure")
            reply["status"] = "ok"
        elif stops or (command.get("observe_at") and reply["status"] == "ok"):
            raise ValueError("Unexpected stop semantics")
        else:
            reply.pop("planned_steps")
        if "observation" in reply:
            reply.update({key: reply["observation"][key] for key in BUDGET})
        return reply

    def perceive(self, points_px, observation_id=None):
        reply = super().perceive(points_px, observation_id)
        for point in reply.get("points", []):
            point.pop("measurement_id", None)  # H3 accepts numeric coordinates only.
        return reply


def verify_log(folder, wires, report):
    path = folder / "agent_turns.jsonl"
    turns = [json.loads(line) for line in path.read_bytes().splitlines()]
    report.update(log_sha256=_sha(path), audit=obs_audit.audit_b2_payload(turns))
    if not report["audit"]["passed"]:
        raise ValueError(report["audit"])
    # HRD's Iter 8 runtime rule is stricter than public payload validation.
    # Keep the actual verdict even when the default S0 profile is incompatible.
    report["runtime_audit"] = obs_audit.audit_b2_turns(turns, runtime_meta=report["runtime_meta"])
    if report["rotation_only"] and not report["runtime_audit"]["passed"]:
        raise ValueError(report["runtime_audit"])
    clock = report["settle"]
    for i, (turn, (op, req, response)) in enumerate(zip(turns, wires, strict=True), 1):
        if turn.get("actor_type") != "scripted_probe" or turn.get("tool_profile") != "h3":
            raise ValueError(f"Turn {i} missing probe provenance")
        if turn["calls_used"] != i - int(op == "finish"):
            raise ValueError(f"Turn {i} call count mismatch")
        reply = dict(response)
        jpeg = reply.pop("image_jpeg_b64", None)
        if (turn["turn_index"], turn["op"], turn["request"], turn["response"]) != (i, op, req, reply):
            raise ValueError(f"Turn {i} differs from the exchange")
        if op == "finish":
            if jpeg is not None or turn["image_rel_path"] is not None:
                raise ValueError("Unexpected image at finish")
        else:
            if (not jpeg or reply.get("image_mime") != "image/jpeg"
                    or turn["image_rel_path"] != f"turn_images/turn_{i:03d}.jpg"):
                raise ValueError(f"Turn {i} missing or misassigned JPEG")
            data = base64.b64decode(jpeg, validate=True)
            if (data != (folder / turn["image_rel_path"]).read_bytes()
                    or hashlib.sha256(data).hexdigest() != (folder / f"turn_{i:03d}.sha256").read_text().strip()):
                raise ValueError(f"Turn {i} image mismatch")
        idle = turn["idle_ticks_before"]
        if type(idle) is not int or idle < 0 or turn["idle_wait_s_before"] != idle / 50:
            raise ValueError(f"Turn {i} idle time mismatch")
        clock += idle + reply.get("steps_executed", 0)
        if op in ("observe", "execute"):
            obs = reply.get("observation", reply)
            if (obs["exposure_sim_step"] != clock or obs["steps_remaining"] != report["budget"] - clock
                    or obs["sim_time_remaining_s"] != (report["budget"] - clock) / 50
                    or obs["sim_time_budget_s"] != report["budget"] / 50):
                raise ValueError(f"Turn {i} exposure or budget mismatch")
    if clock != report["steps"]:
        raise ValueError("Unaccounted ticks")
    return turns


def compare_paused(out, turns, report):
    name = "lab_rotation" if report["rotation_only"] else "lab"
    lab, hrd = [json.loads((out / arm / "trace.json").read_bytes()) for arm in (name, "hrd")]
    if lab["backend"] != name or lab["feedback"] != report["runtime_meta"]:
        raise ValueError("Different S0 runtime profiles")
    if report["rotation_only"] and lab["feedback"] != hrd["feedback"]:
        raise ValueError("Different HRD runtime flags")
    for key in ("git_sha", "policy_sha256", "yaml_sha256", "native_sha256"):
        if not lab[key] == hrd[key] == report[key]:
            raise ValueError(f"Different {key}")
    if (lab["qpos_sha256"] != report["qpos_sha256"]
            or any(turns[0]["response"][k] != v for k, v in lab["initial"].items())):
        raise ValueError("Initial sensors or mounted physics changed")
    actions = (t for t in turns if t["op"] == "execute")
    for turn, reference, contract in zip(actions, lab["trace"], hrd["trace"], strict=True):
        response = turn["response"]
        if (turn["request"]["command"] != contract["command"]
                or turn["idle_ticks_before"] != contract["gap"]
                or response["status"] != contract["status"] or response["stop_reason"] != contract["reason"]
                or response["steps_executed"] != contract["ticks"]
                or response.get("planned_steps") != contract["planned"]
                or response["proprio_receipt"] != reference["feedback"]
                or any(response["observation"][k] != v for k, v in reference["observation"].items())):
            raise ValueError(f"Native contract or S0 sensor mismatch in {reference['name']}")
    report["paired_actions"] = len(lab["trace"])


def run(out, policy, live, rotation_only):
    name = "h3_rotation" if rotation_only else "h3"
    dest = out / (name + "_live" if live else name)
    dest.mkdir(exist_ok=False, parents=True)
    report = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  yaml_sha256=_sha(policy), native_sha256=_sha(native.__file__), broker_sha256=_sha(play.__file__),
                  audit_sha256=_sha(obs_audit.__file__), live=live, rotation_only=rotation_only)
    with H3Lab(policy, dest / "native", ignore_step_budget=False, rotation_only=rotation_only) as s:
        report.update(policy_sha256=s.tracker_sha256, budget=s.lab.effective_max_steps,
                      settle=s.lab.step_count, runtime_meta=s.runtime_audit_meta())
        broker = play.FrontierBroker(s, dest / "turns", tool_profile="h3",
                                     provenance=dict(PROVENANCE_PUBLIC_MCP, actor_type="scripted_probe"))
        tools = dest / "tools.json"
        tools.write_text(json.dumps(play.tool_schemas(play.MCP_TOOLS, "h3"), indent=2, sort_keys=True) + "\n")
        report["tools_sha256"] = _sha(tools)
        wires = []

        def call(op, **params):
            request = json.loads(json.dumps(params, allow_nan=False))
            response = broker.handle_request(op, params)
            if response["status"] != "ok":
                raise ValueError((op, response["status"], response.get("reason")))
            wires.append((op, request, response))
            return response

        if live:
            s.set_paused(False, warm_camera=True)
        start = time.monotonic()
        obs = call("observe")
        call("perceive", points=[dict(x=512, y=772)], observation_id=obs["observation_id"])
        call("perceive_region", boxes=[dict(x1=480, y1=654, x2=580, y2=801)], observation_id=obs["observation_id"])
        for name, cmd in requests():
            if name in ("resume", "return"):
                if live:
                    time.sleep(3)
                elif s._call(lambda: _gap(s, 150)) != 150:
                    raise ValueError("Short idle")
            obs = call("execute", observation_id=obs["observation_id"], command=cmd)["observation"]
        call("finish", status="failed", summary="Interface probe only")
        report.update(wall_s=time.monotonic() - start, steps=s.lab.step_count, idle=s.idle_ticks,
                      qpos_sha256=hashlib.sha256(b"".join(f["qpos"].tobytes() for f in s.frames)).hexdigest())
        if (broker.finish_snapshot_error or not s.paused or broker.finish_sim_step != report["steps"]
                or broker.finish_idle_ticks != report["idle"] or report["steps"] != s._seq
                or s.fell or report["steps"] - report["settle"] - report["idle"] != 545):
            raise ValueError("Finish boundary or duration mismatch")
    turns = verify_log(dest / "turns", wires, report)
    if not live:
        compare_paused(out, turns, report)
    (dest / "verification.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rotation-only", action="store_true",
                        help="Apply the HRD runtime limits on drift correction and gaze stabilization.")
    args = parser.parse_args()
    run(args.out, args.policy.resolve(), args.live, args.rotation_only)
