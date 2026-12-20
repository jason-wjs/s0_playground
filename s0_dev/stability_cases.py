"""Object-free G1+ sequences. Each independent geometry is paired across wrist masses."""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy

from harness.task_suites import WAVE1_COMPOSITE_15, WAVE2_COMPOSITE_20

FAMILIES = ("reach", "walk_stop", "crouch", "turn", "bimanual", "height_change", "interrupt", "chain")
TRANSFER = (
    WAVE1_COMPOSITE_15[0], WAVE1_COMPOSITE_15[14], WAVE2_COMPOSITE_20[7],
    WAVE2_COMPOSITE_20[19], WAVE2_COMPOSITE_20[1], WAVE2_COMPOSITE_20[16],
)
# Left and right in kg, in addition to the mounted Dex3 hands.
LOADS = ((0., 0.), (0., 0.5), (0.5, 0.), (0.5, 0.5))
SPLITS = {"smoke": (310000, 2), "dev": (320000, 8), "final": (330000, 30), "transfer": (340000, 10),
          "onset": (350000, 16), "handoff": (360000, 12), "return": (370000, 12),
          "final_v2": (430000, 30), "transfer_v2": (440000, 10)}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sequence(family, seed):
    r = random.Random(seed)

    def u(a, b):
        return round(r.uniform(a, b), 4)

    sign = 1 if seed % 2 == 0 else -1
    side = "left" if sign > 0 else "right"
    tempo = u(0.94, 1.12)

    def stage(kind, seconds, *, wait=0.32, **cmd):
        return {"kind": kind, "command": {"duration_s": round(seconds * tempo, 2), "wait_s": wait, **cmd}}

    def hand(x, y, z, *, frame="O", ori="inward"):
        return {"frame": frame, "waypoints": [{"pos": [x, y, z], "orientation": ori}]}

    def reach(level="desk", *, both=False, across=False):
        x, y = u(.31, .40), u(.15, .24)
        if level == "low":
            x = u(.24, .29)
        if across:
            y = u(.03, .11)
        z, pelvis, pitch = {
            "desk": (u(.76, .92), .75, u(5, 14)),
            "high": (u(1.00, 1.13), .77, u(1, 8)),
            "low": (u(.38, .50), u(.55, .625), u(24, 29)),
        }[level]
        hands = {}
        for s in (("left", "right") if both else (side,)):
            d = 1 if s == "left" else -1
            ori = {"normal": [0, -d, 0], "fingers": [.6, 0, -.8]} if level == "low" else "inward"
            hands[s] = hand(x, d*y, z, ori=ori)
        return stage(level, 1.65 if level == "low" else 1.35, wait=.6, pelvis_z=pelvis,
                     torso_rpy_deg=[0, pitch, 0], hands=hands)

    def carry(both=False):
        x, y, z = u(.28, .355), u(.165, .225), u(.10, .18)
        return {s: hand(x, y if s == "left" else -y, z, frame="pelvis")
                for s in (("left", "right") if both else (side,))}

    def move(kind="walk", hands=None, *, large=False):
        if kind == "side":
            x, y, yaw, seconds = 0, sign*u(.36, .70), 0, 2.3
        elif kind == "turn":
            x, y, yaw = 0, 0, sign*(180 if large else u(65, 100))
            seconds = 4.4 if large else 2.8
        elif kind == "back":
            x, y, yaw, seconds = -u(.18, .32), 0, 0, 1.6
        else:
            x, y, yaw, seconds = u(.43, .82), sign*u(.0, .12), u(-22, 22), 2.2
        return stage(kind, seconds, base_move={"target_xy": [x, y], "turn_deg": yaw},
                     pelvis_z=.76, torso_rpy_deg=[0, 3, 0], hands=hands or {})

    def recover():
        return stage("recover", 1.4, wait=.72, pelvis_z=.76, torso_rpy_deg=[0, 3, 0], recover=True)

    def lift(hands):
        return stage("lift", 1.4, wait=.52, pelvis_z=.76, torso_rpy_deg=[0, 4, 0], hands=hands)

    if family == "reach":
        return [reach("high" if seed % 4 < 2 else "desk", across=seed % 4 >= 2), recover()]
    if family == "walk_stop":
        return [move(), reach(), recover()]
    if family == "crouch":
        return [reach("low"), recover(), move("back")]
    if family == "turn":
        h = carry()
        return [lift(h), move("turn", h, large=seed % 4 >= 2), move(hands=h), reach()]
    if family == "bimanual":
        h = carry(True)
        return [lift(h), move("side", h), move(hands=h), reach(both=True)]
    if family == "height_change":
        return [reach("high"), reach("low"), recover()]
    if family == "interrupt":
        walk = move(hands=carry())
        walk["idle_ticks"] = r.choice([50, 100, 250])
        return [walk, reach(), recover()]
    if family == "chain":
        h = carry()
        return [move(), reach(), lift(h), move("turn", h), move(hands=h),
                reach("high"), recover(), move("back"), reach(), recover()]
    if family == "return":
        # Repeated long reaches can leave the pelvis progressively farther
        # behind the feet. Check a prolonged quiet hold and the next step.
        x, y, z = u(.46, .56), sign*u(.15, .23), u(.76, .82)
        other = "right" if sign > 0 else "left"

        def extend(seconds, depth, pitch, target, hold):
            hands = {side: target, other: {"home": True}}
            return dict(stage("lean", seconds, pelvis_z=depth, torso_rpy_deg=[0, pitch, 0],
                              hands=hands, wait=.45), hold_ticks=hold)

        low = u(.605, .645)
        open_hand = {side: {"grip": "open", "grip_at": "start"}}
        home = {side: {"home": True, "grip": "open"}}
        tilt = {"normal": [0, -sign, 0], "fingers": [.9, 0., -.43]}
        return [
            extend(2., .68, 21, hand(x, y, .91), 100),
            extend(1., low, u(22, 28), hand(x, y, z), 120),
            extend(1., low, 25, hand(x, y, z, ori=tilt), 100),
            dict(stage("open", .55, hands=open_hand), hold_ticks=100),
            extend(1.6, .755, 0, hand(.36, sign*.31, .94), 100),
            dict(stage("home", 1.4, wait=.6, hands=home), hold_ticks=250),
            move(),
        ]
    # Unseen compositions use the same vocabulary, with distinct sequence orders.
    if family == TRANSFER[0]:
        return [move(), reach(), lift(carry()), reach(across=True), recover()]
    if family == TRANSFER[1]:
        h = carry(True)
        return [reach(), move("back"), reach(both=True), lift(h), move(hands=h), reach(both=True), recover()]
    if family == TRANSFER[2]:
        h = carry()
        return [reach(), lift(h), move("turn", h, large=True), reach("low"), recover()]
    if family == TRANSFER[3]:
        return [move(), reach("low", both=True), lift(carry(True)), recover()]
    if family == TRANSFER[4]:
        return [move(), reach(), reach(across=True), recover(), reach("high"), reach(), recover()]
    if family == TRANSFER[5]:
        return [s for _ in range(3) for s in (reach(), lift(carry()), reach(across=True), recover())]
    raise ValueError(family)


def build_manifest(split):
    start, n = SPLITS[split]
    if split == "handoff":
        # Reuse only the development DSL requests. Apply the physical wrist
        # inertia once, without Precision-Mini's historical downward wrench.
        from s0_dev.precision_v2 import HZ, MIRROR, RESUME, build_cases

        rows = []
        trials = [c for c in build_cases("dev") if c.family in (MIRROR, RESUME)]
        for seed, c in zip(range(start, start+n), trials, strict=True):
            kind = "side" if c.family == MIRROR else "back"
            walk = _sequence("bimanual", seed)[2]
            for hold in (0, 5*HZ):
                stages = [dict(kind="setup", command=c.setup, hold_ticks=c.setup_hold_ticks),
                          dict(kind=kind, command=c.command, hold_ticks=hold), walk]
                for load, kg in enumerate(LOADS):
                    rows.append(dict(case_id=f"handoff_{seed}_h{hold}_L{load}", seed=seed, family=c.family,
                                     source_case=c.case_id, load=load, kg=list(kg), stages=deepcopy(stages)))
        return rows
    if split == "onset":
        # Paired interruption diagnostics only. Keep timings and loads in one seed cluster.
        rows = []
        for seed in range(start, start+n):
            stages = _sequence("interrupt", seed)
            for percent in (15, 35, 65, 85):
                stages[0]["pause_pct"] = percent
                for load, kg in enumerate(LOADS):
                    rows.append(dict(case_id=f"onset_{seed}_p{percent}_L{load}", seed=seed,
                                     family="interrupt", load=load, kg=list(kg), stages=deepcopy(stages)))
        return rows
    families = {"transfer": TRANSFER, "transfer_v2": TRANSFER, "return": ("return",)}.get(split, FAMILIES)
    rows = []
    for j, family in enumerate(families):
        for i in range(n):
            seed = start + 100*j + (3*i if split == "smoke" else i)
            stages = _sequence(family, seed)
            for load in (((0, 3), (1, 2))[i] if split == "smoke" else range(4)):
                rows.append(dict(case_id=f"{split}_{seed}_L{load}", seed=seed, family=family, load=load,
                                 kg=list(LOADS[load]), stages=deepcopy(stages)))
    return rows
