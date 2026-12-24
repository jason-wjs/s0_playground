"""Time a B2 command through its first 50 Hz policy output, excluding MuJoCo integration."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from eval_b_hold import WebSimSession, _latency_commands
from s0_bridge.runtime.route_b_adapter import resolve_eval_adapter


def measure(session, n):
    if n < 1:
        raise ValueError("n must be positive")
    step = session.policy.step
    samples = []

    def timed_step(*args, **kwargs):
        result = step(*args, **kwargs)
        samples.append((perf_counter_ns() - start) / 1e6)
        return result

    for i, command in enumerate(_latency_commands(n)):
        if i % 7 == 0:
            session._reset(0)
        with patch.object(session.policy, "step", timed_step):
            start = perf_counter_ns()
            receipt = session._execute(command, None, "manual", False, False, max_steps=1)
        if receipt.get("steps_executed") != 1 or len(samples) != i + 1 or session.fell:
            raise RuntimeError(f"Invalid first tick at {i}: {receipt}")
    times = samples[20:]
    p50, p95, p99 = map(float, np.percentile(times, [50, 95, 99]))
    return dict(n=n, warmup=20, p50_ms=p50, p95_ms=p95, p99_ms=p99, passed=p95 < 10,
                effective_mode=session._effective_policy_loc_mode, samples_ms=times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--arm", default="A0")
    ap.add_argument("--policy-loc-mode")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    adapter = resolve_eval_adapter(policy_yaml=args.policy, route_a_arm=args.arm, policy_loc_mode=args.policy_loc_mode)
    with WebSimSession(robot="unitree_g1_plus", hand_id="dex3_1", paused=True, policy_yaml=args.policy,
                       feedback_mode="b2", strict_b2_contract=True, governor_drift_feedback=False,
                       neck_rotation_only=True, b2_s0_adapter=adapter, pd_source="robot", effort_source="robot") as s:
        report = s._call(lambda: measure(s, args.n))
    if args.policy_loc_mode != report["effective_mode"]:
        raise ValueError("Requested and effective policy localization differ")
    report["adapter_manifest"] = adapter.manifest_metadata()
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(args.out, report["p95_ms"], flush=True)


if __name__ == "__main__":
    main()
