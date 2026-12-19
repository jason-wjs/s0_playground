"""Replay one G1+ sequence on Web, MCP, LocoManiLab and optionally Full40.

Run web and mcp in S0, hrd and lab in HRD, then compare in HRD. The lab
arm puts S0 on the same physical plant as the independently maintained HRD
stack. The dojo arm exercises a local scene without a task reset or evaluator.
Passing covers actions, exposure clocks and the shared public schema.
Palm and gaze differences are reported separately because the plants differ.
"""

import argparse
import base64
import hashlib
import json
import math
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from itertools import count
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def requests():
    target = [0.48, -0.16, 0.83]
    return (
        ("neck", {"duration_s": 0.6, "gaze": {
            "frame": "torso", "yaw_deg": -25, "pitch_deg": 12, "max_rate_deg_s": 120,
        }}),
        ("point", {"duration_s": 0.7, "gaze": {"frame": "O", "target_O": target, "stabilize": False}}),
        (
            "walk",
            {
                "duration_s": 1.8,
                "wait_s": 0.2,
                "base_move": {"target_xy": [0.3, 0.0], "turn_deg": 0},
                "gaze": {"target_O": [0.75, -0.16, 0.83], "stabilize": True},
            },
        ),
        ("reobserve", {"duration_s": 0.8, "gaze": {"yaw_deg": 16, "pitch_deg": 5}, "observe_at": [0.5]}),
        (
            "reach",
            {
                "duration_s": 1.4,
                "wait_s": 0.2,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.34, -0.19, 0.86], "orientation": "inward"}],
                        "grip": "power",
                        "grip_at": "end",
                    }
                },
            },
        ),
        ("lower", {"duration_s": 1.5, "pelvis_z": 0.66, "torso_rpy_deg": [0, 18, 0]}),
        (
            "return",
            {
                "duration_s": 1.4,
                "wait_s": 0.2,
                "pelvis_z": 0.76,
                "torso_rpy_deg": [0, 0, 0],
                "hands": {"right": {"home": True, "grip": "open"}},
            },
        ),
        (
            "interrupt",
            {"duration_s": 1.8, "base_move": {"target_xy": [0.48, 0], "turn_deg": 0}, "observe_at": [0.5]},
        ),
        ("resume", {"duration_s": 1.4, "wait_s": 0.2, "base_move": {"target_xy": [-0.16, 0], "turn_deg": 0}}),
    )


def _api(session, out, stack):
    """Use the same stdio server and private broker socket as a CLI agent."""
    from harness.broker import RobotBroker
    from harness.mcp_server import MCP_PROTOCOL_VERSION

    broker = RobotBroker(session, out / "broker")
    broker.provenance["actor_type"] = "scripted_probe"
    socket = broker.start()
    stack.callback(broker.stop)
    process = stack.enter_context(subprocess.Popen(
        [sys.executable, "-m", "harness.mcp_server", "--socket", str(socket),
         "--gaze-capability", session.gaze_capability, "--measurement-refs",
         "--grip-modes", *session.grip_modes],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
    ))
    ids = count()

    def call(method, params):
        request_id = next(ids)
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        print(json.dumps(message), file=process.stdin, flush=True)
        reply = json.loads(process.stdout.readline())
        if reply.get("id") != request_id or "result" not in reply:
            raise ValueError(f"MCP failed at {method}")
        return reply["result"]

    call("initialize", {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {},
                        "clientInfo": {"name": "s0-interface-check", "version": "1"}})
    print('{"jsonrpc":"2.0","method":"notifications/initialized"}', file=process.stdin, flush=True)
    tools = call("tools/list", {})["tools"]
    (out / "tools.json").write_text(json.dumps(tools, sort_keys=True, indent=2) + "\n")

    def rpc(op, params):
        result = call("tools/call", {"name": "robot_" + op, "arguments": params})
        # Every stop in this trace returns one new view, even at observe_at.
        if result["isError"] or len(result["content"]) != 2:
            raise ValueError(f"Expected one public JPEG for {op}")
        text, image = result["content"]
        if image["type"] != "image" or image["mimeType"] != "image/jpeg":
            raise ValueError(f"Missing public JPEG for {op}")
        return json.loads(text["text"]), base64.b64decode(image["data"], validate=True)

    return rpc


def _state(obs):
    return {k: v for k, v in obs.items() if k not in ("rgb", "image_mime", "image_jpeg_b64", "status")}


def _reply_digest(reply):
    data = json.dumps(reply, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _gap(s, ticks):
    before = s.idle_ticks
    for _ in range(ticks):
        if s.fell:
            break
        s._idle()
    return s.idle_ticks - before


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(backend, out, policy, *, dojo_scene=None):
    out.mkdir(exist_ok=False, parents=True)
    hrd = backend == "hrd"
    lab = backend in ("lab", "lab_rotation")
    bundle = yaml.safe_load(policy.read_text())
    report = {
        "backend": backend,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "policy_sha256": _sha(policy.parent / bundle["model_path"]),
        "yaml_sha256": _sha(policy),
        "clock": "paused with explicit idle ticks",
        "trace": [],
    }
    if lab or backend in ("hrd", "dojo"):
        from hrd.g1plus import session as native

        report["native_sha256"] = _sha(native.__file__)
    if backend == "dojo":
        from hrd.dojo import g1plus_session
        from scripts.g1_plus_plants import DojoProbe

        s = DojoProbe(policy, dojo_scene)
        report["dojo_source_sha256"] = _sha(g1plus_session.__file__)
        report["scene_sha256"] = s.scene_sha
    elif lab:
        from scripts.g1_plus_plants import LabProbe

        s = LabProbe(policy, out / "native", rotation_only=backend == "lab_rotation")
    elif hrd:
        s = native.G1PlusHarnessSession(
            "EmptyEnv",
            out / "native",
            policy_yaml=policy,
            paused=True,
            obs_audit_mode="B2",
            ignore_step_budget=True,
        )
    else:
        from web.session import WebSimSession

        s = WebSimSession(robot="unitree_g1_plus", policy_yaml=policy, hand_id="dex3_1", paused=True,
                          feedback_mode="b2", pd_source="robot", effort_source="robot")
    with ExitStack() as stack:
        stack.callback(s.close)
        rpc = _api(s, out, stack) if backend == "mcp" else None
        if rpc:
            report["tools_sha256"] = _sha(out / "tools.json")

        def capture(result, jpeg=None):
            if rpc:
                report.setdefault("reply_sha256", []).append(_reply_digest(result))
            if backend in ("web", "mcp"):
                from harness.broker import encode_rgb_jpeg_b64

                view = result.get("observation", result)
                if jpeg is None:
                    _, jpeg = encode_rgb_jpeg_b64(view["rgb"])
                report.setdefault("views", []).append({
                    "id": view["observation_id"], "step": view["exposure_sim_step"],
                    "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
                })
            return result

        obs = capture(*rpc("observe", {})) if rpc else capture(s.observe())
        report["initial"] = _state(obs)
        if hrd or lab:
            report["feedback"] = s.runtime_audit_meta()
        for name, command in requests():
            gap = 150 if name in ("resume", "return") else 0
            if gap:
                actual = s.step_idle_wait(gap / 50) if hrd else s._call(partial(_gap, s, gap))
                if actual != gap:
                    raise ValueError(f"Short idle in {name}: {actual}/{gap}")
            # The first intermediate view ends HRD's action. Web supports sampling
            # without stopping too, so request the same stop explicitly.
            if "observe_at" in command and not hrd:
                command = dict(command, pause_after_observe=True)
            oid = obs["observation_id"]
            result = (
                capture(*rpc("execute", {"observation_id": oid, "command": command}))
                if rpc else capture(s.execute(command, oid))
            )
            obs = result.get("observation")
            if lab and obs and obs["exposure_sim_step"] != s.lab.step_count:
                raise ValueError("Control and native physics clocks differ")
            row = {
                "name": name,
                "command": command,
                "observation_id": oid,
                "gap": gap,
                "status": result["status"],
                "reason": result.get("reason", result.get("stop_reason")),
                "ticks": result.get("steps_executed", 0),
                "planned": result.get("planned_steps"),
                "feedback": result.get("proprio_receipt"),
                "observation": _state(obs) if obs else None,
                "receipt_keys": sorted(result),
            }
            report["trace"].append(row)
            if not obs:
                break
        if not hrd:
            if backend in ("web", "mcp"):
                s.save_episode(out / "episode")
            report["qpos_sha256"] = hashlib.sha256(b"".join(f["qpos"].tobytes() for f in s.frames)).hexdigest()
    (out / "trace.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _pose_diff(x, y):
    if x["hands"].keys() != y["hands"].keys() or any(
        x["hands"][side]["grip"] != y["hands"][side]["grip"] for side in ("left", "right")
    ):
        raise ValueError("Grip mismatch")
    return {
        **{side + "_palm_mm": 1000 * math.dist(x["hands"][side]["palm_pos_O"], y["hands"][side]["palm_pos_O"])
           for side in ("left", "right")},
        **{axis: y["neck_state"][axis] - x["neck_state"][axis] for axis in ("pitch_deg", "yaw_deg")},
    }


def _check_turns(broker, mcp):
    """Check the original probe log against the stdio replies, including replan frames."""
    from harness.public_schema import public_turn

    turns = (broker / "agent_turns.jsonl").read_text().splitlines()
    requests = [{}] + [
        {"observation_id": r["observation_id"], "command": r["command"]} for r in mcp["trace"]
    ]
    records = zip(turns, mcp["views"], requests, mcp["reply_sha256"], strict=True)
    for index, (line, view, args, digest) in enumerate(records, start=1):
        turn = json.loads(line)
        if (
            not public_turn(turn, feedback_mode="b2")
            or turn.get("actor_type") != "scripted_probe"
            or turn["turn_index"] != index
            or turn["calls_used"] != index
            or turn["op"] != ("execute" if args else "observe")
            or turn["request"] != args
        ):
            raise ValueError(f"Unexpected public turn or command at turn {index}")
        # The stdio server sends the MIME type alongside the image, outside the JSON text.
        receipt = turn["response"]
        if receipt.pop("image_mime", None) != "image/jpeg" or _reply_digest(receipt) != digest:
            raise ValueError(f"Recorded response differs from MCP text at turn {index}")
        obs = receipt.get("observation", receipt)
        path = f"turn_images/turn_{index:03d}.jpg"
        if (
            turn["image_rel_path"] != path
            or _sha(broker / path) != view["jpeg_sha256"]
            or obs["observation_id"] != view["id"]
            or obs["exposure_sim_step"] != view["step"]
        ):
            raise ValueError(f"Recorded image and public exposure differ at turn {index}")


def compare(out, *, dojo_scene=None):
    from hrd.verify.isolation import (
        validate_proprio_receipt,
        validate_public_command,
        validate_public_observation,
    )

    names = ("hrd", "web", "mcp", "lab", "dojo") if dojo_scene else ("hrd", "web", "mcp", "lab")
    traces = [json.loads((out / name / "trace.json").read_text()) for name in names]
    native, web, mcp, lab = traces[:4]
    if tuple(t["backend"] for t in traces) != names or any(
        native["native_sha256"] != t["native_sha256"] for t in traces[3:]
    ):
        raise ValueError("Mismatched native environment or backend")
    if dojo_scene:
        from hrd.dojo import g1plus_session

        if traces[4]["scene_sha256"] != _sha(dojo_scene / "model.mjb"):
            raise ValueError("Different Full40 scene")
        if traces[4]["dojo_source_sha256"] != _sha(g1plus_session.__file__):
            raise ValueError("Different Full40 G1+ adapter")
    if len({(r["policy_sha256"], r["yaml_sha256"], r["git_sha"]) for r in traces}) != 1:
        raise ValueError("Different policy bundles or S0 revisions")
    if web["qpos_sha256"] != mcp["qpos_sha256"]:
        raise ValueError("Web and MCP physics differ")
    if mcp["tools_sha256"] != _sha(out / "mcp/tools.json"):
        raise ValueError("MCP tool list changed")
    if web["views"] != mcp["views"] or len(web["views"]) != len(requests()) + 1:
        raise ValueError("Web and MCP exposure or JPEG mismatch")
    _check_turns(out / "mcp/broker", mcp)
    budget_s = native["initial"]["sim_time_budget_s"]
    summary = []

    def check(run, obs, step):
        if run is mcp and obs is run["initial"]:
            # MCP wraps robot_observe in the broker's call budget.
            obs = {k: v for k, v in obs.items() if k != "calls_remaining"}
            if obs != web["initial"]:
                raise ValueError("Different initial MCP and Web observations")
        # Only HRD defines a task budget. Project its documented clock
        # onto the unbudgeted S0 traces for schema validation.
        if run is not native:
            left = max(0, round(50 * budget_s) - step)
            obs = dict(obs, sim_time_budget_s=budget_s, steps_remaining=left, sim_time_remaining_s=left / 50)
        validate_public_observation(obs, step=step)
        if obs["exposure_sim_step"] != step or obs["fell"] or obs["obs_audit_mode"] != "B2":
            raise ValueError(f"Unexpected exposure or state in {run['backend']} at {step}")

    for run in traces:
        previous = run["initial"]
        step = 25

        check(run, previous, step)
        for (name, cmd), row in zip(requests(), run["trace"], strict=True):
            action = row["command"].copy()
            stop = "observe_at" in cmd
            if stop and run is not native and action.pop("pause_after_observe", None) is not True:
                raise ValueError(f"Missing stop in {name}")
            validate_public_command(action)
            validate_proprio_receipt(row["feedback"])
            nominal = round(50 * (cmd["duration_s"] + cmd.get("wait_s", 0)))
            ticks = round(nominal * cmd["observe_at"][0]) if stop else nominal
            keys = {"status", "stop_reason", "observation", "duration_s", "fell", "steps_executed", "proprio_receipt"}
            if run is native:
                keys.update(("episode_budget_exhausted", "sim_time_budget_s", "sim_time_remaining_s",
                             "steps_remaining", "stretched", "stretched_duration_s"))
                if stop:
                    keys.add("planned_steps")
            else:
                keys.update(("idle_ticks", "planned_steps", "sim_time_s"))
                if run is mcp:
                    keys.add("calls_remaining")
                if stop:
                    keys.add("intermediate_observations")
            if (
                name != row["name"]
                or cmd != action
                or row["observation_id"] != previous["observation_id"]
                or row["ticks"] != ticks
                or row["gap"] != (150 if name in ("resume", "return") else 0)
                or row["reason"] != ("observe_at" if stop else "completed")
                or row["status"] != ("paused_for_replan" if stop and run is not native else "ok")
                or ("planned_steps" in keys and row["planned"] != nominal)
                or row["receipt_keys"] != sorted(keys)
            ):
                raise ValueError(f"Contract mismatch in {run['backend']} at {name}")
            step += ticks + row["gap"]
            previous = row["observation"]
            check(run, previous, step)
    for a, b, c, d, *extra in zip(*(r["trace"] for r in traces), strict=True):
        x, y = a["observation"], b["observation"]
        if (
            y != c["observation"]
            or b["feedback"] != c["feedback"]
            or a["feedback"]["grip"] != b["feedback"]["grip"]
        ):
            raise ValueError(f"Observation or grip mismatch in {a['name']}")
        summary.append(
            dict(
                name=a["name"],
                ticks=a["ticks"],
                exposure=y["exposure_sim_step"],
                **_pose_diff(x, y),
                s0_on_lab_vs_web=_pose_diff(d["observation"], y),
            )
        )
        if extra:
            summary[-1]["s0_on_dojo_vs_web"] = _pose_diff(extra[0]["observation"], y)
    result = {
        "views_verified": len(web["views"]),
        "tools_sha256": mcp["tools_sha256"],
        "action_ticks": sum(r["ticks"] for r in summary),
        "last_step": step,
        "requests": summary,
        "fovy_deg": {t["backend"]: t["initial"]["camera"]["fovy_deg"] for t in traces},
    }
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"PASS {len(summary)} actions, {step} total ticks. See {out / 'comparison.json'} for pose differences."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["web", "mcp", "hrd", "lab", "lab_rotation", "dojo", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--dojo-scene", type=Path, help="Unscored Full40 scene directory for dojo and compare")
    args = parser.parse_args()
    if (args.backend == "dojo" or (args.backend == "compare" and (args.out / "dojo").exists())) and not args.dojo_scene:
        parser.error("--dojo-scene is required to run or compare the Full40 arm")
    if args.backend == "compare":
        compare(args.out, dojo_scene=args.dojo_scene)
    elif args.policy:
        run(args.backend, args.out / args.backend, args.policy.resolve(), dojo_scene=args.dojo_scene)
    else:
        parser.error("--policy is required for a rollout")
