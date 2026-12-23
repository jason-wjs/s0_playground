#!/usr/bin/env python3
"""Route A real-contact & long-hold regression suite: m1_release100, m2_unpaused_stress, and la26a."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os

V7_BASE = Path(os.environ.get("ROUTE_A_V7_FIXTURES", "/home/bai/projects/s0_harness_workspace"))
V5_KIT = V7_BASE / "v5_results/kit"
V6_P0B = V7_BASE / "v6_results/p0b"
V5_RUNS = V7_BASE / "v5_results/runs"
V7_STRESS_CFG = V7_BASE / "v7_results/m2_unpaused_stress/stress_config_v4.json"
V7_M1_JSON = V7_BASE / "v7_results/m1_release100/m1_release100.json"
LA26A_CASE = V7_BASE / "v5_results/delivery/controller/empty_ref.json"

for extra in (V5_KIT, V6_P0B):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from s0_bridge.runtime.route_a_adapter import RouteAAdapterConfig, make_adapter_config
from s0_bridge.runtime.route_b_adapter import RouteBAdapterConfig, make_route_b_adapter
from web.session import WebSimSession


def _make_adapter(arm: str, policy_yaml: Path, adapter_json: str | None = None, policy_loc_mode: str | None = None):
    if policy_loc_mode is not None:
        from s0_bridge.agent_api.global_feedback import route_a_arm_config

        ref_mode = "flow_palm_v4" if arm.strip().lower() in ("a0+", "a0_plus", "rb+") else "baseline"
        gf_cfg = None if arm.strip().lower() in ("a0", "a0+", "a0_plus", "rb", "rb+", "none") else route_a_arm_config(arm)
        return make_route_b_adapter(
            policy_loc_mode=policy_loc_mode,
            policy_yaml=policy_yaml,
            reference_mode=ref_mode,
            global_feedback=None if gf_cfg is None else gf_cfg.to_dict(),
        )
    return make_adapter_config(arm=arm, policy_yaml=policy_yaml, b2_adapter_json=adapter_json)


def _eval_release_one(args: tuple[str, str, str, str]) -> dict[str, Any] | None:
    key, arm, adapter_json, policy_yaml = args
    from fixtures import register
    from release_ablation import _item_tilt_deg, select_release

    register()
    r = V5_RUNS / key
    meta = json.loads((r / "replay/manifest.json").read_text())
    score = json.loads((r / "score.json").read_text())
    seq = [json.loads(l) for l in (r / "replay/commands.jsonl").read_text().splitlines() if l.strip()]
    seq = [e for e in seq if e.get("steps_executed")]
    picked = select_release(seq)
    if not picked:
        return None
    row, side = picked
    side_idx = 2 if side == "left" else 3
    start = seq[row]["start_tick"]
    end = seq[row + 1]["start_tick"] if row + 1 < len(seq) else score["frames"]
    need = {e["exposure_sim_step"] for e in seq[: row + 1]}

    class ProdSession(WebSimSession):
        def _reset(self, seed):
            self._p_ready = False
            self._p_views = {}
            super()._reset(seed)
            self._p_item_bid = self.model.body(self.world.scene.item).id
            self._p_ready = True
            self._p_cap()

        def _p_cap(self):
            if self._seq in need:
                gfb_pair = (
                    (self.global_fb.fused_pos_xy, self._control_pose[0, :2].copy())
                    if self.global_fb is not None
                    else None
                )
                loc_pair = (
                    (self.loc_estimator.fused_pos_xy, self._control_pose[0, :2].copy())
                    if self.loc_estimator is not None
                    else None
                )
                self._p_views[self._seq] = (self._start(observation=True).obs_frame, self._judge_frame(), gfb_pair, loc_pair)

        def _tick(self, window, settle=False, *, idle=False):
            super()._tick(window, settle, idle=idle)
            if self._p_ready:
                self._p_cap()

    adapter_cfg = RouteBAdapterConfig.from_json(adapter_json)
    with ProdSession(
        robot=meta["robot"],
        hand_id=meta["hand"],
        scene=meta["scene_id"],
        seed=meta["seed"],
        policy_yaml=policy_yaml,
        neck_mode="neutral_pd",
        feedback_mode="b2",
        gaze_capability="stabilize",
        pd_source="robot",
        effort_source="robot",
        governor_drift_feedback=False,
        neck_rotation_only=True,
        strict_b2_contract=True,
        b2_s0_adapter=adapter_cfg,
        paused=True,
    ) as s:
        def play():
            stop = None
            stretched_open = False
            rel_start_actual = None
            origin_pos = None
            origin_mat = None
            origin_wrist = None
            for idx, e in enumerate(seq[: row + 1]):
                while len(s.frames) < e["start_tick"] and not s.fell:
                    s._idle()
                if e["exposure_sim_step"] not in s._p_views or s.fell:
                    stop = "prefix_err"
                    break
                fr, ph, gfb_pair, loc_pair = s._p_views[e["exposure_sim_step"]]
                if gfb_pair is not None and s.global_fb is not None:
                    s.global_fb.set_exposure_anchor(*gfb_pair)
                    s._replay_has_exposure_anchor = True
                if loc_pair is not None and s.loc_estimator is not None:
                    s.loc_estimator.set_exposure_anchor(*loc_pair)
                    s._replay_has_exposure_anchor = True
                if idx == row:
                    rel_start_actual = len(s.frames)
                    origin_pos = s.data.xpos[s._p_item_bid].copy()
                    origin_mat = s.data.xmat[s._p_item_bid].reshape(3, 3).copy()
                    origin_wrist = s.sparse5_meas[side_idx, :3].copy()
                ans = s._execute(
                    e["command"],
                    None,
                    e["source"],
                    False,
                    False,
                    fr,
                    e["steps_executed"] if e["status"] == "cancelled" else None,
                    ph,
                )
                if idx == row and ans.get("steps_executed", 0) != e["steps_executed"]:
                    stretched_open = True
                if ans["status"] != e["status"]:
                    stop = f"cmd{idx}_{ans['status']}_{ans.get('reason','')}"
                    break
            st_tick = rel_start_actual if rel_start_actual is not None else min(start, len(s.frames))
            lift_before = any(h.get("lifted_by_hand") for h in s.history[:st_tick])
            post_idle = max(0, end - (start + seq[row]["steps_executed"]))
            target_end = len(s.frames) + post_idle if stretched_open else end
            while stop is None and len(s.frames) < target_end and not s.fell:
                s._idle()
                if s.fell:
                    stop = "fell"
                    break
            ver = s.world.scene.verify(s.model, s.data, s.history)
            q = s.frames[st_tick:]
            held = [bool(h["hand_contact"]) for h in s.history[st_tick:]]
            clr = next((i for i in range(len(held) - 4) if not any(held[i : i + 5])), None)
            ret = next((i for i in range(clr + 5, len(held)) if held[i]), None) if clr is not None else None
            w_arr = np.asarray([fr["sparse5_meas_pos"][side_idx] for fr in q]) if q else np.zeros((1, 3))
            w_drift_mm = (
                float(1000.0 * np.linalg.norm(w_arr - origin_wrist[None, :], axis=1).max())
                if origin_wrist is not None
                else 0.0
            )
            passed = bool(ver["passed"] and stop is None and not s.fell)
            return {
                "key": key,
                "arm": arm,
                "scene": meta["scene_id"],
                "lift_before": lift_before,
                "passed": passed,
                "stop": stop,
                "fail_retouch": bool((ret is not None) and (not passed)),
                "end_contact": bool(held[-1]) if held else False,
                "coll_ticks": int(sum(bool(fr["self_coll"]) for fr in q)),
                "fell": bool(s.fell),
                "wrist_drift_mm": round(w_drift_mm, 2),
                "gfb_stats": dict(s.global_fb.stats) if s.global_fb is not None else {},
            }

        return s._call(play)


def _eval_stress_one(args: tuple[str, str, str, str, int]) -> dict[str, Any] | None:
    key, arm, adapter_json, policy_yaml, delay_ms = args
    from fixtures import register
    from release_ablation import select_release

    register()
    r = V5_RUNS / key
    meta = json.loads((r / "replay/manifest.json").read_text())
    score = json.loads((r / "score.json").read_text())
    seq = [json.loads(l) for l in (r / "replay/commands.jsonl").read_text().splitlines() if l.strip()]
    seq = [e for e in seq if e.get("steps_executed")]
    picked = select_release(seq)
    if not picked:
        return None
    rel_row, side = picked
    side_idx = 2 if side == "left" else 3
    need = {e["exposure_sim_step"] for e in seq[: rel_row + 1]}
    delay_ticks = int(round(delay_ms / 20.0))

    class ProdSession(WebSimSession):
        def _reset(self, seed):
            self._p_ready = False
            self._p_views = {}
            super()._reset(seed)
            self._p_item_bid = self.model.body(self.world.scene.item).id
            self._p_ready = True
            self._p_cap()

        def _p_cap(self):
            if self._seq in need:
                gfb_pair = (
                    (self.global_fb.fused_pos_xy, self._control_pose[0, :2].copy())
                    if self.global_fb is not None
                    else None
                )
                loc_pair = (
                    (self.loc_estimator.fused_pos_xy, self._control_pose[0, :2].copy())
                    if self.loc_estimator is not None
                    else None
                )
                self._p_views[self._seq] = (self._start(observation=True).obs_frame, self._judge_frame(), gfb_pair, loc_pair)

        def _tick(self, window, settle=False, *, idle=False):
            super()._tick(window, settle, idle=idle)
            if self._p_ready:
                self._p_cap()

    adapter_cfg = RouteBAdapterConfig.from_json(adapter_json)
    with ProdSession(
        robot=meta["robot"],
        hand_id=meta["hand"],
        scene=meta["scene_id"],
        seed=meta["seed"],
        policy_yaml=policy_yaml,
        neck_mode="neutral_pd",
        feedback_mode="b2",
        gaze_capability="stabilize",
        pd_source="robot",
        effort_source="robot",
        governor_drift_feedback=False,
        neck_rotation_only=True,
        strict_b2_contract=True,
        b2_s0_adapter=adapter_cfg,
        paused=True,
    ) as s:
        def play():
            stop = None
            pelvis_drift_mm = 0.0
            wrist_drift_mm = 0.0
            idle_grip_drop = False
            for idx, e in enumerate(seq[: rel_row + 1]):
                while len(s.frames) < e["start_tick"] and not s.fell:
                    s._idle()
                if e["exposure_sim_step"] not in s._p_views or s.fell:
                    stop = "prefix_err"
                    break
                fr, ph, gfb_pair, loc_pair = s._p_views[e["exposure_sim_step"]]
                if gfb_pair is not None and s.global_fb is not None:
                    s.global_fb.set_exposure_anchor(*gfb_pair)
                    s._replay_has_exposure_anchor = True
                if loc_pair is not None and s.loc_estimator is not None:
                    s.loc_estimator.set_exposure_anchor(*loc_pair)
                    s._replay_has_exposure_anchor = True
                if idx == rel_row and delay_ticks > 0:
                    p0 = s.sparse5_meas[0, :2].copy()
                    w0 = s.sparse5_meas[side_idx, :3].copy()
                    item_z0 = float(s.data.xpos[s._p_item_bid, 2])
                    had_contact_0 = bool(s.history and s.history[-1].get("hand_contact"))
                    loss_streak = 0
                    for _ in range(delay_ticks):
                        s._idle()
                        if s.fell:
                            break
                        pelvis_drift_mm = max(pelvis_drift_mm, float(np.linalg.norm(s.sparse5_meas[0, :2] - p0) * 1000.0))
                        wrist_drift_mm = max(wrist_drift_mm, float(np.linalg.norm(s.sparse5_meas[side_idx, :3] - w0) * 1000.0))
                        if had_contact_0:
                            in_contact = bool(s.history and s.history[-1].get("hand_contact"))
                            loss_streak = 0 if in_contact else (loss_streak + 1)
                            item_drop_m = item_z0 - float(s.data.xpos[s._p_item_bid, 2])
                            if loss_streak >= 5 or item_drop_m >= 0.050:
                                idle_grip_drop = True
                ans = s._execute(
                    e["command"],
                    None,
                    e["source"],
                    False,
                    False,
                    fr,
                    e["steps_executed"] if e["status"] == "cancelled" else None,
                    ph,
                )
                if ans["status"] != e["status"]:
                    stop = f"cmd{idx}_{ans['status']}_{ans.get('reason','')}"
                    break
            post_idle = max(0, (seq[rel_row + 1]["start_tick"] if rel_row + 1 < len(seq) else score["frames"]) - (seq[rel_row]["start_tick"] + seq[rel_row]["steps_executed"]))
            for _ in range(post_idle):
                if stop is not None or s.fell:
                    break
                s._idle()
            ver = s.world.scene.verify(s.model, s.data, s.history)
            passed = bool(ver["passed"] and stop is None and not s.fell)
            coll_ticks = sum(bool(fr["self_coll"]) for fr in s.frames)
            return {
                "key": key,
                "arm": arm,
                "delay_ms": delay_ms,
                "passed": passed,
                "stop": stop,
                "fell": bool(s.fell),
                "coll_ticks": int(coll_ticks),
                "idle_grip_drop": bool(idle_grip_drop),
                "pelvis_drift_mm": round(pelvis_drift_mm, 2),
                "wrist_drift_mm": round(wrist_drift_mm, 2),
            }

        return s._call(play)


def run_la26a(policy_yaml: Path, arm: str, adapter: B2S0AdapterConfig) -> dict[str, Any]:
    case = json.loads(LA26A_CASE.read_text())
    ref_path = LA26A_CASE.parent / case["ref_npz"]
    with np.load(ref_path, allow_pickle=False) as data:
        refs = np.concatenate((data["sparse5_ref_pos"], data["sparse5_ref_quat"]), axis=-1)
    steps = case["eval_slices"]
    grip_events = {}
    for ev in case.get("grip_events", []):
        grip_events.setdefault(ev["tick"], {})[ev["side"]] = ev["grip"]
    with WebSimSession(
        robot="unitree_g1_plus",
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=case["seed"],
        policy_yaml=policy_yaml,
        neck_mode="neutral_pd",
        feedback_mode="b2",
        gaze_capability="stabilize",
        pd_source="robot",
        effort_source="robot",
        governor_drift_feedback=False,
        neck_rotation_only=True,
        strict_b2_contract=True,
        b2_s0_adapter=adapter,
        paused=True,
    ) as s:
        def play():
            total_ticks = steps[-1]["end_tick"] + steps[-1]["idle_ticks"]
            last_start = steps[-1]["end_tick"]
            idle_mask: list[bool] = []
            for t in range(total_ticks):
                if t in grip_events:
                    s.grip.update(grip_events[t])
                # Any tick outside an active motion slice [start_tick, end_tick) — including
                # initial settle/wait ticks before slice 0 and all 9 wait segments — is idle.
                is_idle = True
                end_lim = t
                for sl in steps:
                    if sl["start_tick"] <= t < sl["end_tick"]:
                        is_idle = False
                        end_lim = sl["end_tick"] - 1
                        break
                idle_mask.append(is_idle)
                idx = np.minimum(t + np.arange(s.window + 1), min(end_lim, len(refs) - 1))
                s._tick(refs[idx], idle=is_idle)
                if s.fell:
                    break
            all_wait_coll = sum(
                bool(fr["self_coll"]) for fr, is_i in zip(s.frames, idle_mask) if is_i
            )
            if len(s.frames) <= last_start:
                return {
                    "arm": arm,
                    "fell": bool(s.fell),
                    "ticks": len(s.frames),
                    "wait_collision_ticks": int(all_wait_coll),
                    "final_wait_collision_ticks": 0,
                    "max_palm_drift_mm": None,
                    "max_pelvis_drift_mm": None,
                    "tail_3s_palm_p2p_mm": None,
                    "gfb_stats": dict(s.global_fb.stats) if s.global_fb is not None else {},
                }
            wait_frames = s.frames[last_start:]
            p0 = s._palms(np.column_stack((s.frames[last_start - 1]["sparse5_meas_pos"], s.frames[last_start - 1]["sparse5_meas_quat"])))
            palms = np.array([
                s._palms(np.column_stack((fr["sparse5_meas_pos"], fr["sparse5_meas_quat"])))[2:4, :3]
                for fr in wait_frames
            ])
            pelvis = np.array([fr["sparse5_meas_pos"][0, :2] for fr in wait_frames])
            drift_palm_mm = float(np.linalg.norm(palms - p0[None, 2:4, :3], axis=-1).max() * 1000.0) if len(palms) else 0.0
            drift_pelvis_mm = float(np.linalg.norm(pelvis - p0[0, :2], axis=-1).max() * 1000.0) if len(pelvis) else 0.0
            tail_p2p = float(np.ptp(palms[-150:], axis=0).max() * 1000.0) if len(palms) >= 150 else None
            final_coll = sum(bool(fr["self_coll"]) for fr in wait_frames)
            return {
                "arm": arm,
                "fell": bool(s.fell),
                "ticks": len(s.frames),
                "wait_collision_ticks": int(all_wait_coll),
                "final_wait_collision_ticks": int(final_coll),
                "max_palm_drift_mm": round(drift_palm_mm, 2),
                "max_pelvis_drift_mm": round(drift_pelvis_mm, 2),
                "tail_3s_palm_p2p_mm": None if tail_p2p is None else round(tail_p2p, 2),
                "gfb_stats": dict(s.global_fb.stats) if s.global_fb is not None else {},
            }

        return s._call(play)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--suite", choices=("release100", "stress24", "la26a"), required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--policy-loc-mode", default=None)
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 1000, 15000])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    pol = args.policy.expanduser().resolve(strict=True)
    t0 = time.monotonic()

    if args.suite == "la26a":
        results = {}
        for arm in args.arms:
            ad = _make_adapter(arm, pol, policy_loc_mode=args.policy_loc_mode)
            results[arm] = run_la26a(pol, arm, ad)
            print(f"[la26a] {arm}: {results[arm]}", flush=True)
        payload = {"suite": "la26a", "wall_s": round(time.monotonic() - t0, 2), "arms": results}
    elif args.suite == "release100":
        m1 = json.loads(V7_M1_JSON.read_text())
        keys = sorted({r["key"] for r in m1["rows"]})
        summary = {}
        all_rows = []
        for arm in args.arms:
            ad = _make_adapter(arm, pol, policy_loc_mode=args.policy_loc_mode)
            jobs = [(k, arm, ad.to_json(), str(pol)) for k in keys]
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                raw_rows = list(pool.map(_eval_release_one, jobs))
            rows = [
                r if r is not None else {"key": k, "arm": arm, "passed": False, "lift_before": False, "fell": False, "coll_ticks": 0, "fail_retouch": False, "end_contact": False, "wrist_drift_mm": None, "stop": "no_release_selected"}
                for k, r in zip(keys, raw_rows, strict=True)
            ]
            all_rows.extend(rows)
            valid_drifts = [r["wrist_drift_mm"] for r in rows if r["wrist_drift_mm"] is not None and r.get("stop") is None]
            summary[arm] = {
                "n": len(rows),
                "valid_drift_n": len(valid_drifts),
                "passed": sum(int(r["passed"]) for r in rows),
                "lift_before": sum(int(r["lift_before"]) for r in rows),
                "falls": sum(int(r["fell"]) for r in rows),
                "coll_eps": sum(int(r["coll_ticks"] > 0) for r in rows),
                "fail_retouch": sum(int(r["fail_retouch"]) for r in rows),
                "end_contact": sum(int(r["end_contact"]) for r in rows),
                "wrist_drift_p90_mm": round(float(np.percentile(valid_drifts, 90)), 2) if valid_drifts else None,
                "s0_fingerprint": ad.manifest_metadata()["s0_fingerprint"],
            }
            print(f"[release100] {arm}: {summary[arm]}", flush=True)
        payload = {"suite": "release100", "wall_s": round(time.monotonic() - t0, 2), "summary": summary, "rows": all_rows}
    else:  # stress24
        keys = json.loads(V7_STRESS_CFG.read_text())["pinned_keys"]
        summary = {}
        all_rows = []
        for arm in args.arms:
            ad = _make_adapter(arm, pol, policy_loc_mode=args.policy_loc_mode)
            for delay_ms in args.delays:
                jobs = [(k, arm, ad.to_json(), str(pol), delay_ms) for k in keys]
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                    raw_rows = list(pool.map(_eval_stress_one, jobs))
                rows = [
                    r if r is not None else {"key": k, "arm": arm, "delay_ms": delay_ms, "passed": False, "stop": "no_release_selected", "fell": False, "coll_ticks": 0, "idle_grip_drop": False, "pelvis_drift_mm": None, "wrist_drift_mm": None}
                    for k, r in zip(keys, raw_rows, strict=True)
                ]
                all_rows.extend(rows)
                valid_rows = [r for r in rows if r.get("stop") is None and r["pelvis_drift_mm"] is not None]
                tag = f"{arm}|{delay_ms}ms"
                summary[tag] = {
                    "n": len(rows),
                    "valid_drift_n": len(valid_rows),
                    "passed": sum(int(r["passed"]) for r in rows),
                    "falls": sum(int(r["fell"]) for r in rows),
                    "idle_grip_drop": sum(int(r["idle_grip_drop"]) for r in rows),
                    "coll_eps": sum(int(r["coll_ticks"] > 0) for r in rows),
                    "pelvis_drift_p90_mm": round(float(np.percentile([r["pelvis_drift_mm"] for r in valid_rows], 90)), 2) if valid_rows else None,
                    "wrist_drift_p90_mm": round(float(np.percentile([r["wrist_drift_mm"] for r in valid_rows], 90)), 2) if valid_rows else None,
                    "s0_fingerprint": ad.manifest_metadata()["s0_fingerprint"],
                }
                print(f"[stress24] {tag}: {summary[tag]}", flush=True)
        payload = {"suite": "stress24", "wall_s": round(time.monotonic() - t0, 2), "summary": summary, "rows": all_rows}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
