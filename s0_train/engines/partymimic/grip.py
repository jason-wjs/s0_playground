"""--grip: a virtual object held between the hands by friction only (squeeze grasps of unknown loads).

While a hold is on, an object of width ``wid`` (the separation of the wrist collision capsules' centres at which both
palms touch it), mass ``m``, friction ``mu`` and palm stiffness ``k`` sits between the hands. The squeeze is
N = k softplus((wid - d) / BETA) BETA, d the capsule-centre separation, so friction can carry at most 2 mu N; the
friction F that would keep the object moving with the hands is clamped to that (smoothly), so with too weak a squeeze
the object slides down between the palms and a slide of DROP_SLIDE drops it. A hold may start with the object resting
on a support at the hands' height (the support carries it until the hands lift it off): the policy has to squeeze
before lifting, and keep squeezing harder while the load builds up.

The simulator applies the reactions to the wrists (N outward along the hand-to-hand line, F / 2 down on each) every
physics substep. The world model and the critic see the object in xi (slice "grip", FIELDS); the policy only sees the
hold flag (last entry before the keypoint-error block of mdp.obs) and has to estimate the load from proprioception
(networks.Policy ``grip_est``). Imagined rollouts run the same object update on the forward kinematics of the
world model's states, so the slide penalties have a gradient through the squeeze to the actions.

Holds start at reference frames where both hands are in front of the pelvis at a steady separation for at least
STABLE frames (prepare), with probability cfg.p_on per step in a share cfg.share of the episodes, and end after a
random duration, when the reference leaves such a pose, or DROP_STEPS steps after a drop.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as Fn

from .motion import CONTROL_DT
from .rotations import mv3, yaw_mat

enabled = False

G = 9.81
SUBSTEPS = 4  # env.DECIMATION
DROP_SLIDE = 0.06  # slide (m) of the object against the hands that drops it
BETA = 0.002  # softplus width (m) of the palm contact
STABLE = 50  # frames of a steady hand pose a hold needs ahead of its start
DROP_STEPS = 25  # a hold ends this many control steps after a drop
SEED_LEAD = (0, 20)  # cfg.p_seed: frames from the reset to the eligible frame
FIELDS = ("on", "m", "mu", "wid", "k", "slide", "vrel", "drop", "sup", "sup_dz", "N", "F")
CENTER = (0.5, 3.1, 0.7, 0.5, 3250.0, 0.0, 0.0, 0.5, 0.5, 0.0, 50.0, 30.0)
SCALE = (0.5, 2.9, 0.3, 0.3, 1750.0, 0.06, 0.5, 0.5, 0.5, 0.1, 50.0, 30.0)
DIM = len(FIELDS)
IDX = {n: i for i, n in enumerate(FIELDS)}
EST = ("F", "N", "vrel")  # what the policy's load estimator predicts (targets: est_targets)
EST_DIM = len(EST)
XI_ON = -1  # index of the hold flag in xi (set by dr.XiLayout)


def hold_dim() -> int:
    return int(enabled)


@dataclass
class GripCfg:
    share: float = 0.3  # episodes in which holds can start
    p_on: float = 0.05  # start probability per control step at an eligible frame
    # training resets moved to SEED_LEAD frames before a random eligible frame (and in hold mode): eligible frames are
    # rare in a general library
    p_seed: float = 0.0
    mass: tuple = (0.2, 6.0)  # kg
    mu: tuple = (0.4, 1.0)
    k: tuple = (1500.0, 5000.0)  # N/m
    dwid: tuple = (-0.02, 0.04)  # object width minus the reference capsule-centre separation (m)
    p_sup: float = 0.75  # holds that start with the object on a support (the others: already lifted, in contact)
    steps: tuple = (50, 200)  # hold duration (control steps)
    w_vel: float = 3.0  # slip speed (m/s)
    w_slide: float = 1.0  # slide / DROP_SLIDE
    w_drop: float = 2.0  # dropped (and the soft approach to it)
    w_over: float = 0.5  # squeeze beyond twice the needed one + 20 N, per 50 N
    # dense shaping (the slip terms have no gradient while the palms are off the object): palm gap per 2 cm (at most
    # 2), squeeze short of NEED_MARGIN x the needed one (m g / 2 mu, unknown to the policy) per 50 N
    w_gap: float = 1.0
    w_need: float = 1.0
    # squeeze targets (w_need, w_over) for a friction of at most need_mu: the policy cannot sense mu, so it squeezes as
    # a slick object needs (0: the true mu)
    need_mu: float = 0.0


cfg = GripCfg()


def capsule_offsets(mjcf_path: str, bodies: list[str]) -> torch.Tensor:
    """(len(bodies), 3) centre of each body's hand contact geom in the body frame: its first colliding capsule, else
    (a hand on the wrist: rp1h) the colliding palm geom of its subtree."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(mjcf_path)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    out = []
    for b in bodies:
        bid = m.body(b).id
        cands = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g]
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]  # fmt: skip
        if not cands:
            sub = {i for i in range(m.nbody) if i == bid or bid in _ancestors(m, i)}
            cands = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and m.geom_contype[g] and "palm" in m.geom(g).name]
        g = cands[0]
        Rb = d.xmat[bid].reshape(3, 3)
        out.append(torch.tensor(Rb.T @ (d.geom_xpos[g] - d.xpos[bid]), dtype=torch.float32))
    return torch.stack(out)


def _ancestors(m, i: int) -> set:
    out = set()
    while i:
        i = int(m.body_parentid[i])
        out.add(i)
    return out


def hand_points(bp, bR, bv, bw, wrists: torch.Tensor, off: torch.Tensor):
    """Capsule centres (..., 2, 3) and their velocities from tracked-body poses (kinematics.forward)."""
    r = mv3(bR[..., wrists, :, :], off)
    return bp[..., wrists, :] + r, bv[..., wrists, :] + torch.cross(bw[..., wrists, :], r, dim=-1)


@torch.no_grad()
def prepare(motion, wrists: list[int], off: torch.Tensor) -> None:
    """Per-frame reference grip features on ``motion``: grip_sep (capsule-centre separation), grip_ok (a holding pose:
    both hands >= 0.10 m in front of the pelvis, 0.22..0.80 m apart, >= 0.15 m high) and grip_elig (grip_ok over the
    next STABLE frames of the same clip with a separation range below 0.05 m)."""
    seps, oks = [], []
    off = off.to(motion.device)
    for s in range(0, motion.num_frames, 65536):
        f = torch.arange(s, min(s + 65536, motion.num_frames), device=motion.device)
        bp, bR = motion.bodies(f)[:2]
        c = bp[:, wrists] + mv3(bR[:, wrists], off)
        sep = (c[:, 0] - c[:, 1]).norm(dim=-1)
        loc = mv3(yaw_mat(motion.root_R[f]).transpose(-1, -2).unsqueeze(-3), c - motion.root_p[f].unsqueeze(-2))
        ok = (loc[..., 0] > 0.10).all(-1) & (sep > 0.22) & (sep < 0.80) & (c[..., 2] > 0.15).all(-1)
        seps.append(sep), oks.append(ok)
    sep, ok = torch.cat(seps), torch.cat(oks)
    W, n = STABLE, motion.num_frames
    pool = lambda x: Fn.max_pool1d(x.view(1, 1, -1), W, 1).view(-1)  # noqa: E731  window max over f .. f + W - 1
    pad = lambda x, v: torch.cat((x, torch.full((W - 1,), v, device=x.device)))  # noqa: E731
    bad = pool(pad((~ok).float(), 1.0))
    rng = pool(pad(sep, 1e3)) + pool(pad(-sep, 1e3))
    last = torch.clamp(torch.arange(n, device=motion.device) + W - 1, max=n - 1)
    same = motion.clip_id[last] == motion.clip_id
    motion.grip_sep, motion.grip_ok = sep, ok
    motion.grip_elig = (bad < 0.5) & (rng < 0.05) & same & ok


def physics(st: dict, c: torch.Tensor, vzh: torch.Tensor, dt: float):
    """One substep of the object between the capsule centres c (..., 2, 3) moving up at vzh: the new object state
    (z, vz, drop, sup), the squeeze N, friction F and the unit vector u from the right to the left hand."""
    on, drop, sup = st["on"], st["drop"], st["sup"]
    dvec = c[..., 0, :] - c[..., 1, :]
    d = dvec.norm(dim=-1).clamp(min=1e-6)
    act = on * (1 - drop)
    N = act * st["k"] * Fn.softplus((st["wid"] - d) / BETA) * BETA
    C = 2 * st["mu"] * N
    m = st["m"].clamp(min=0.1)
    z, vz, z_sup = st["z"], st["vz"], st["z_sup"]
    zh = c[..., 2].mean(-1)
    # resting on the support with the hands not lifting it: the support carries the weight
    rest = sup * (z <= z_sup + 1e-4).float() * (vzh <= vz).float()
    need = m * ((vzh - vz) / dt + G * (1 - rest))
    F = C * torch.tanh(need / C.clamp(min=1e-6))
    vz1 = vz + (F / m - G) * dt
    z1 = z + vz1 * dt
    below = (sup > 0.5) & (z1 < z_sup)
    vz1 = torch.where(below, vz1.clamp(min=0), vz1)
    z1 = torch.where(below, z_sup, z1)
    held = act > 0.5
    z1, vz1 = torch.where(held, z1, zh), torch.where(held, vz1, vzh)  # no object: it rides with the hands
    drop1 = torch.maximum(drop, on * ((zh - z1).abs() > DROP_SLIDE).float())
    sup1 = sup * (z1 <= z_sup + 0.02).float() * (zh >= z_sup - 0.03).float()
    return {"z": z1, "vz": vz1, "drop": drop1, "sup": sup1}, N, F, dvec / d.unsqueeze(-1)


NEED_MARGIN = 1.2


def reward(st: dict, N, zh, vzh, d) -> torch.Tensor:
    """Per-step grip reward (already multiplied by dt) of the object state st after the step, d the capsule-centre
    separation."""
    on, drop = st["on"], st["drop"]
    act = on * (1 - drop)
    slide = zh - st["z"]
    vrel = st["vz"] - vzh
    soft = torch.sigmoid((slide.abs() - DROP_SLIDE) / 0.01)
    mu = st["mu"].clamp(min=0.1)
    n_need = st["m"] * G / (2 * (mu.clamp(max=cfg.need_mu) if cfg.need_mu > 0 else mu))
    r = (-act * (cfg.w_vel * torch.sqrt(vrel**2 + 1e-4) + cfg.w_slide * (slide.abs() / DROP_SLIDE).clamp(max=1))
         - on * cfg.w_drop * (drop + (1 - drop) * soft)
         - act * cfg.w_over * (torch.relu(N - 2 * n_need - 20) / 50).clamp(max=2)
         - act * cfg.w_gap * (torch.relu(d - st["wid"]) / 0.02).clamp(max=2)
         - act * cfg.w_need * (torch.relu(NEED_MARGIN * n_need - N) / 50).clamp(max=2))  # fmt: skip
    return r * CONTROL_DT


def xi_slots(st: dict, N, F, zh, vzh) -> torch.Tensor:
    """(..., DIM) raw xi entries (FIELDS) of the object state st with the hands at height zh, rising at vzh."""
    on = st["on"]
    vals = {"on": on, "m": st["m"], "mu": st["mu"], "wid": st["wid"], "k": st["k"], "slide": zh - st["z"],
            "vrel": st["vz"] - vzh, "drop": st["drop"], "sup": st["sup"], "sup_dz": st["z_sup"] - st["z"], "N": N, "F": F}  # fmt: skip
    return torch.stack([vals[n] for n in FIELDS], -1) * on.unsqueeze(-1)


def from_xi(x: torch.Tensor, zh, vzh) -> dict:
    """Object state from the raw grip slots x (..., DIM) and the hands' height / vertical speed at that state."""
    g = {n: x[..., i] for n, i in IDX.items()}
    z = zh - g["slide"]
    return {"on": g["on"], "m": g["m"], "mu": g["mu"], "wid": g["wid"], "k": g["k"], "z": z, "vz": vzh + g["vrel"],
            "drop": g["drop"], "sup": g["sup"], "z_sup": z + g["sup_dz"], "N": g["N"], "F": g["F"]}  # fmt: skip


def imag_step(st: dict, c0: torch.Tensor, c1: torch.Tensor):
    """The object over one control step of imagined hands moving linearly from c0 to c1 (SUBSTEPS substeps): the new
    state (with N, F of the last substep), the hands' end height and vertical speed (their end separation: sep(c1))."""
    vzh = (c1[..., 2].mean(-1) - c0[..., 2].mean(-1)) / CONTROL_DT
    dt = CONTROL_DT / SUBSTEPS
    st = dict(st)
    for k in range(1, SUBSTEPS + 1):
        new, N, F, _ = physics(st, c0 + (c1 - c0) * (k / SUBSTEPS), vzh, dt)
        st.update(new)
    st["N"], st["F"] = N, F
    return st, c1[..., 2].mean(-1), vzh


def sep(c: torch.Tensor) -> torch.Tensor:
    return (c[..., 0, :] - c[..., 1, :]).norm(dim=-1)


def est_targets(x: torch.Tensor) -> torch.Tensor:
    """Load-estimator targets (EST) from the raw grip slots x (..., DIM): friction and squeeze / 50 N, slip speed."""
    return torch.stack((x[..., IDX["F"]] / 50, x[..., IDX["N"]] / 50, x[..., IDX["vrel"]]), -1)


class GripSim:
    """The object in the simulator (TrackingSim): per-world state, forces on the wrist bodies, hold starts / ends."""

    STATE = ("on", "m", "mu", "wid", "k", "z", "vz", "drop", "sup", "z_sup", "sx", "sy", "t", "N", "F", "sep0", "mode",
             "r")  # fmt: skip

    def __init__(self, env, wrist_bodies: list[str], off: torch.Tensor, train: bool):
        self.env, self.N, dev = env, env.N, env.device
        mj = env.sim.mj_model
        self.bid = torch.tensor([mj.body(f"robot/{b}").id for b in wrist_bodies], device=dev)
        self.off = off.to(dev)
        self.share = cfg.share if train else 0.0
        self.st = {k: torch.zeros(self.N, device=dev) for k in self.STATE}
        self.hp = torch.zeros(self.N, 2, 3, device=dev)  # capsule centres at the previous substep
        self.zh = torch.zeros(self.N, device=dev)
        self.vzh = torch.zeros(self.N, device=dev)
        self.d = torch.zeros(self.N, device=dev)
        self.sl = env.layout.slices["grip"]
        m = env.motion
        if not hasattr(m, "grip_elig"):  # evaluation of a --grip policy without holds (hold flag 0 throughout)
            assert not train, "grip.prepare(motion, ...) first"
            m.grip_sep = torch.zeros(m.num_frames, device=dev)
            m.grip_ok = m.grip_elig = torch.zeros(m.num_frames, dtype=torch.bool, device=dev)
        self.p_seed = cfg.p_seed if train else 0.0
        self.elig_idx = m.grip_elig.nonzero().flatten() if self.p_seed > 0 else None
        self.seeded = torch.zeros(self.N, dtype=torch.bool, device=dev)

    def seed_frames(self, frames: torch.Tensor, bins: torch.Tensor):
        """Reset frames (n,) with a p_seed share moved SEED_LEAD frames before a random eligible frame of the same clip
        (those resets start in hold mode: the mask s, for ``seeded`` before reset_masked)."""
        m, n, dev = self.env.motion, frames.shape[0], frames.device
        if self.elig_idx is None:
            return frames, bins, torch.zeros(n, dtype=torch.bool, device=dev)
        e = self.elig_idx[torch.randint(0, self.elig_idx.numel(), (n,), device=dev)]
        lead = torch.randint(SEED_LEAD[0], SEED_LEAD[1] + 1, (n,), device=dev)
        f = torch.maximum(e - lead, m.clip_start[m.clip_id[e]])
        s = torch.rand(n, device=dev) < self.p_seed
        return torch.where(s, f, frames), torch.where(s, m.frame_bin[f], bins), s

    def points(self) -> torch.Tensor:
        d = self.env.sim.data
        p, R = d.xpos[:, self.bid], d.xmat[:, self.bid].view(self.N, 2, 3, 3)
        return p - self.env.scene.env_origins.unsqueeze(1) + mv3(R, self.off)

    def substep(self, dt: float) -> None:
        """Object update and wrist forces before a physics substep (no host sync)."""
        s = self.st
        c = self.points()
        vzh = ((c - self.hp)[..., 2].mean(-1) / dt).clamp(-3, 3)
        self.hp.copy_(c)
        new, N, F, u = physics(s, c, vzh, dt)
        for k, v in new.items():
            s[k].copy_(v)
        s["N"].copy_(N), s["F"].copy_(F)
        self.zh.copy_(c[..., 2].mean(-1)), self.vzh.copy_(vzh), self.d.copy_(sep(c))
        down = torch.stack((torch.zeros_like(F), torch.zeros_like(F), -F / 2), -1)
        f = torch.stack((N.unsqueeze(-1) * u + down, -N.unsqueeze(-1) * u + down), 1)
        self.env.sim.data.xfrc_applied[:, self.bid] = torch.cat((f, torch.zeros_like(f)), -1)

    def reward(self) -> torch.Tensor:
        r = reward(self.st, self.st["N"], self.zh, self.vzh, self.d)
        self.st["r"].copy_(r)
        return r

    def control(self, f1: torch.Tensor, ep_step1: torch.Tensor) -> None:
        """Hold ends and starts after a control step (frame f1 next), then the xi slots (no host sync)."""
        s, m, dev = self.st, self.env.motion, self.env.device
        fr = f1.clamp(max=m.num_frames - 1)
        sep_r = m.grip_sep[fr]
        s["t"].sub_(1.0)
        s["t"].copy_(torch.where(s["drop"] > 0.5, torch.minimum(s["t"], torch.full_like(s["t"], DROP_STEPS)), s["t"]))
        keep = (s["t"] > 0) & m.grip_ok[fr] & ((sep_r - s["sep0"]).abs() < 0.06)
        on = s["on"] * keep.float()
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(self.N, device=dev)  # noqa: E731
        c = self.hp
        zh = c[..., 2].mean(-1)
        d = sep(c)
        start = (s["mode"] > 0.5) & (on < 0.5) & m.grip_elig[fr] & (ep_step1 >= 5) & (torch.rand(self.N, device=dev) < cfg.p_on)
        sup = (torch.rand(self.N, device=dev) < cfg.p_sup).float()
        # a hold in the air starts in contact; at most 5 mm of initial squeeze
        dw = torch.where(sup > 0.5, u(*cfg.dwid), u(0.0, cfg.dwid[1]))
        wid = torch.minimum(sep_r + dw, d + 0.005)
        wid = torch.where(sup > 0.5, wid, torch.maximum(wid, d + 0.002))
        mid = c.mean(1)
        init = {"on": torch.ones_like(on), "m": u(*cfg.mass), "mu": u(*cfg.mu), "wid": wid, "k": u(*cfg.k), "z": zh,
                "vz": self.vzh, "drop": torch.zeros_like(on), "sup": sup, "z_sup": zh, "sx": mid[:, 0], "sy": mid[:, 1],
                "t": torch.floor(u(cfg.steps[0], cfg.steps[1] + 1)), "N": torch.zeros_like(on), "F": torch.zeros_like(on),
                "sep0": sep_r}  # fmt: skip
        for k, v in init.items():
            s[k].copy_(torch.where(start, v, s[k]))
        s["on"].copy_(torch.where(start, 1.0, on))
        # the support stays where the hold started: moving the hands away horizontally takes the object off it
        away = (mid[:, 0] - s["sx"]) ** 2 + (mid[:, 1] - s["sy"]) ** 2 > 0.15**2
        s["sup"].mul_((~away).float())
        self.write_xi()

    def write_xi(self) -> None:
        s = self.st
        self.env.xi[:, self.sl] = xi_slots(s, s["N"], s["F"], self.zh, self.vzh)

    def reset_masked(self, d: torch.Tensor) -> None:
        mode = ((torch.rand(self.N, device=self.env.device) < self.share) | self.seeded).float()
        for k, v in self.st.items():
            v.copy_(torch.where(d, mode if k == "mode" else 0.0, v))
        self.write_xi()
