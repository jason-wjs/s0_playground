"""Cluster allocation of the resets (--alloc_kind cover; alloc.Allocator keeps the per-group statistics).

Cover: units are k-means clusters of per-clip motion statistics (root height, uprightness, root / joint speeds; copies
"__cN" of a clip are one unit). Every `period` iterations the top `m` units by deficit x prior share the adaptive part
of the resets in proportion to that score, each capped at `cap` of it; a unit keeps at least `maint` x its slowly
decaying peak share and loses it after holding share for `win` iterations without beating the library's relative loss
drop over them. The prior (--motion_prior, tools/motion_prior.py) marks the clips that are physically feasible in the
simulator (no support by an object it does not have) and weights units by their root angular speed: a fixed share of
the resets helps feasible dynamic clips and not the clips held up by a missing object, whatever their error.

Spotlight is the base class (units, clustering, unit losses). All decisions are made on the host in tick(), outside
the captured graphs; the graphs read the share table it leaves in place (group_share / bin_probs / start_weight of
Allocator)."""

from __future__ import annotations

import re

import torch

from s0_train.engines.partymimic.alloc import Allocator

IDLE, PROBE, COMMIT, COOL, DONE = 0, 1, 2, 3, 4


@torch.no_grad()
def clip_features(m, chunk_frames: int = 65536) -> torch.Tensor:
    """(clips, 9) standardized statistics of each clip's reference motion (host).

    Computed in bounded frame chunks so compact MotionLib never materializes full-library
    derived arrays or passes ``_CompactView`` directly to ``index_add_`` / ``index_reduce_``.
    """
    C = len(m.names)
    dev = m.root_p.device
    n = m.clip_len.to(device=dev, dtype=torch.float64).clamp(min=1.0)
    N = int(m.num_frames)

    s_z = torch.zeros(C, device=dev, dtype=torch.float64)
    s_z2 = torch.zeros(C, device=dev, dtype=torch.float64)
    min_z = torch.full((C,), float("inf"), device=dev, dtype=torch.float32)
    min_gz = torch.full((C,), float("inf"), device=dev, dtype=torch.float32)
    s_gz = torch.zeros(C, device=dev, dtype=torch.float64)
    s_w = torch.zeros(C, device=dev, dtype=torch.float64)
    s_w2 = torch.zeros(C, device=dev, dtype=torch.float64)
    s_qd2 = torch.zeros(C, device=dev, dtype=torch.float64)
    s_v = torch.zeros(C, device=dev, dtype=torch.float64)

    for s in range(0, N, chunk_frames):
        e = min(s + chunk_frames, N)
        cid = m.clip_id[s:e].long()
        z32 = m.root_p[s:e, 2].float()
        gz32 = m.root_gz[s:e].float()
        z = z32.double()
        gz = gz32.double()
        w = m.root_w[s:e].double().norm(dim=-1)
        v = m.root_v[s:e, :2].double().norm(dim=-1)
        qd_c = m.qd[s:e].double()
        qd2 = (qd_c * qd_c).mean(-1)

        s_z.index_add_(0, cid, z)
        s_z2.index_add_(0, cid, z * z)
        min_z.index_reduce_(0, cid, z32, "amin")
        min_gz.index_reduce_(0, cid, gz32, "amin")
        s_gz.index_add_(0, cid, gz)
        s_w.index_add_(0, cid, w)
        s_w2.index_add_(0, cid, w * w)
        s_qd2.index_add_(0, cid, qd2)
        s_v.index_add_(0, cid, v)

    zm = s_z / n
    z_var = (s_z2 / n - zm * zm).clamp(min=0.0)
    # Zero out floating-point rounding dust on constant-height clips so std-normalization never amplifies noise
    z_std = torch.where(z_var < 1e-12, torch.zeros_like(z_var), z_var.sqrt())
    f = torch.stack(
        (
            zm,
            min_z.double(),
            z_std,
            min_gz.double(),
            s_gz / n,
            s_w / n,
            (s_w2 / n).clamp(min=0.0).sqrt(),
            (s_qd2 / n).clamp(min=0.0).sqrt(),
            s_v / n,
        ),
        1,
    ).float().cpu()
    if C <= 1:
        return torch.zeros_like(f)
    return ((f - f.mean(0)) / f.std(0).clamp(min=1e-6)).clamp(-5, 5)


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 50) -> torch.Tensor:
    """Cluster index per row (k-means++ initialization)."""
    n = len(x)
    if n <= 1 or k <= 1:
        return torch.zeros(n, dtype=torch.long)
    k = min(k, n)
    cen = x[torch.randint(n, (1,), generator=gen)]
    for _ in range(k - 1):
        d = torch.cdist(x, cen).min(1).values ** 2
        ds = d.sum()
        if float(ds) <= 0.0:
            break
        cen = torch.cat((cen, x[torch.multinomial(d / ds, 1, generator=gen)]))
    k_eff = len(cen)
    for _ in range(iters):
        a = torch.cdist(x, cen).argmin(1)
        cnt = torch.bincount(a, minlength=k_eff).float()
        new = torch.zeros_like(cen).index_add_(0, a, x) / cnt.clamp(min=1).unsqueeze(1)
        cen = torch.where(cnt.unsqueeze(1) > 0, new, cen)
    return torch.cdist(x, cen).argmin(1)


class Spotlight(Allocator):
    def __init__(self, motion, device: str, names: list[str], k: int = 48, warm: int = 150, probe: int = 600,
                 rho: float = 0.1, min_probe: int = 16, period: int = 150, seed: int = 0, units: str = "clip",
                 n_clusters: int = 128, share: str = "equal", unit_cap: float = 0.5, **kw):  # fmt: skip
        super().__init__(motion, device, **kw)
        self.k, self.warm, self.probe, self.rho, self.min_probe, self.period = k, warm, probe, rho, min_probe, period
        self.share, self.unit_cap = share, unit_cap
        self.gen = torch.Generator().manual_seed(seed)
        base = [re.sub(r"__c\d+$", "", n) for n in names]
        uid = {b: i for i, b in enumerate(dict.fromkeys(base))}
        clip_unit = torch.tensor([uid[b] for b in base])
        self.unit_names = list(uid)
        if units == "cluster":  # copies of a clip have its features: cluster the distinct clips
            pos = {}
            for i, b in enumerate(base):
                pos.setdefault(b, i)
            first = torch.tensor([pos[b] for b in self.unit_names])
            cl = kmeans(clip_features(motion)[first], n_clusters, self.gen)
            used = torch.unique(cl)
            cl = torch.searchsorted(used, cl)
            clip_unit = cl[clip_unit]
            self.unit_names = []
            for j in range(len(used)):
                mem = [self.unit_names_of(b) for b, u in zip(uid, cl.tolist()) if u == j]
                top = sorted(set(mem), key=mem.count, reverse=True)[:3]
                self.unit_names.append(f"k{j}:{len(mem)}:" + ",".join(f"{t}x{mem.count(t)}" for t in top))
        self.clip_unit = clip_unit
        self.U = len(self.unit_names)
        self.group_unit = clip_unit.to(device)[self.group_clip]
        gu = self.group_unit.cpu()
        self.unit_bins = torch.zeros(self.U).index_add_(0, gu, self.group_bins.cpu())
        self.status = torch.zeros(self.U, dtype=torch.long)  # host state
        self.t0 = torch.zeros(self.U, dtype=torch.long)  # iteration the unit entered its slot / was last judged
        self.l0 = torch.full((self.U,), float("nan"))  # loss at the start of the judged period
        self.b0 = torch.full((self.U,), float("nan"))  # library loss (l_mean) at the same time
        self.n_probed = torch.zeros((), dtype=torch.long)
        self.target.copy_(self.floor)  # until the first slots are filled

    @staticmethod
    def unit_names_of(name: str) -> str:
        """Family of a clip name: its first two words without digits."""
        return "_".join([w for w in name.split("_") if w and not any(ch.isdigit() for ch in w)][:2])

    def _unit_loss(self) -> torch.Tensor:
        gu = self.group_unit.cpu()
        w = self.group_bins.cpu()
        f = self.fast.cpu()
        return torch.zeros(self.U).index_add_(0, gu, f * w) / self.unit_bins

    def _unit_deficit(self) -> torch.Tensor:
        d, _, _, _ = self._judge()
        gu = self.group_unit.cpu()
        w = self.group_bins.cpu()
        seen = torch.zeros(self.U).index_add_(0, gu, (self.N.cpu() > 0).float() * w) / self.unit_bins
        return torch.where(seen >= 0.5, torch.zeros(self.U).index_add_(0, gu, d.cpu() * w) / self.unit_bins,
                           torch.full((self.U,), -1.0))  # units mostly unseen are not candidates yet

    @torch.no_grad()
    def tick(self, it: int):
        super().tick(it)  # keeps the v4 window statistics (diagnostics, dumps)
        if it % self.period or it == 0:
            return
        l = self._unit_loss()
        st = self.status
        # probes: read l0 after the warm-up, judge after `probe` more iterations
        warm_done = (st == PROBE) & torch.isnan(self.l0) & (it - self.t0 >= self.warm)
        lib = float(self.l_mean)
        self.l0[warm_done], self.b0[warm_done] = l[warm_done], lib
        self.t0[warm_done] = it
        judged = (st == PROBE) & ~torch.isnan(self.l0) & (it - self.t0 >= self.probe)
        # relative drop beyond the library's over the same period (early in training everything improves)
        drop = (self.l0 - l) / self.l0.clamp(min=1e-6) - (self.b0 - lib) / self.b0.clamp(min=1e-6)
        st[judged & (drop >= self.rho)] = COMMIT
        st[judged & (drop < self.rho)] = COOL
        # committed: re-judged every `probe` iterations
        rej = (st == COMMIT) & (it - self.t0 >= self.probe) & ~judged
        st[rej & (drop < self.rho / 2)] = DONE
        renew = (judged & (st == COMMIT)) | (rej & (st == COMMIT))
        self.l0[renew], self.b0[renew], self.t0[renew] = l[renew], lib, it
        # fill free slots with new probes, drawn in proportion to the deficit (the largest deficits are mostly
        # clips that cannot be learned: strict largest-first would spend every slot on them)
        n_commit = int((st == COMMIT).sum())
        if n_commit > self.k - self.min_probe:  # too many committed: the oldest ones graduate
            old = torch.nonzero(st == COMMIT).flatten()
            old = old[torch.argsort(self.t0[old])][: n_commit - (self.k - self.min_probe)]
            st[old] = DONE
        free = self.k - int(((st == PROBE) | (st == COMMIT)).sum())
        if free > 0:
            d = self._unit_deficit().clamp(min=0)
            d[st != IDLE] = 0.0
            n = min(free, int((d > 0).sum()))
            cand = torch.multinomial(d, n, replacement=False, generator=self.gen) if n > 0 else torch.zeros(0, dtype=torch.long)
            st[cand] = PROBE
            self.t0[cand] = it
            self.l0[cand] = float("nan")
            self.n_probed += len(cand)
        # share table: slots equally, uniform over a unit's bins
        slot = ((st == PROBE) | (st == COMMIT)).float()
        if self.share == "boost":  # the same boost over every unit's natural share, each unit capped
            w = slot * self.unit_bins
            unit_p = torch.minimum(w / w.sum().clamp(min=1e-9), torch.tensor(self.unit_cap))
        else:
            unit_p = slot
        unit_p = unit_p / unit_p.sum().clamp(min=1e-9)
        gp = unit_p[self.group_unit.cpu()] * self.group_w / self.unit_w[self.group_unit.cpu()].clamp(min=1e-9)
        self.target.copy_(gp.to(self.device) if slot.sum() > 0 else self.floor)

    def group_share(self) -> torch.Tensor:
        return self.target

    @torch.no_grad()
    def diag(self) -> dict:
        st = self.status
        p = self.target
        ent = -(p * p.clamp(min=1e-12).log()).sum() / torch.log(torch.tensor(float(self.G)))
        return {"ent": float(ent), "mastered": 0.0, "prog": 0.0, "noprog": 0.0, "unseen": 0.0, "top1": 0.0,
                "n_mastered": int((st == DONE).sum()), "n_prog": int((st == PROBE).sum()),
                "n_noprog": int((st == COOL).sum()), "n_learn": int((st == COMMIT).sum()),
                "n_tried": int(self.n_probed), "n_stuck": int((st == COOL).sum()), "noise": float(self.noise)}

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd.update(status=self.status.clone(), t0=self.t0.clone(), l0=self.l0.clone(), b0=self.b0.clone(),
                  n_probed=self.n_probed.clone())
        return sd

    def dump(self, path: str, names: list[str]):
        super().dump(path, names)
        d = torch.load(path)
        d.update(unit_names=self.unit_names, clip_unit=self.clip_unit, group_unit=self.group_unit.cpu(), status=self.status.clone(),
                 t0=self.t0.clone(), l0=self.l0.clone(), unit_loss=self._unit_loss())
        torch.save(d, path)


class Cover(Spotlight):
    """v6: coverage. In v5 the Extreme clips that got share reached the oracle's error and the others stayed at the
    uniform one (k = 2 clusters held 2-5 of the 14 clips; the clips spread over 4-8 clusters); a clip whose share
    went back to 0 lost what it had learned within 12k iterations. Units are k-means clusters of the clips (or clips,
    copies "__cN" being one unit; by deficit x prior the Extreme clips rank 50-1400 among ~800 similar kungfu clips,
    so a clip-level top-m rarely reaches them). Every `period` iterations from `start` on (default 0: the prior needs no probe), the top `m` feasible units by
    deficit x prior share the adaptive part in proportion to the score, each capped at `cap` of it (the excess goes
    to the others); a unit keeps at least `maint` x its (slowly decaying) peak share, and loses it only after holding
    share for `win` iterations without beating the library's relative loss drop over the last `win` iterations.
    Unseen units count the average deficit. Prior = feasible (unsup < max_unsup) x mean 95th-percentile root angular
    speed over the unit's feasible bins x their share of its bins, scaled to max 1 (use_prior False: feasible share only).
    Inside a unit the share goes by feasible bins."""

    def __init__(self, motion, device: str, names: list[str], prior: str = "", m: int = 32, cap: float = 0.05,
                 maint: float = 0.5, decay: float = 0.995, win: int = 3000, start: int = 0, period: int = 250,
                 use_prior: bool = True, max_unsup: float = 0.1, seed: int = 0, units: str = "cluster",
                 n_clusters: int = 128, **kw):  # fmt: skip
        super().__init__(motion, device, names, k=m, period=period, seed=seed, units=units, n_clusters=n_clusters, **kw)
        self.m, self.cap, self.maint, self.decay, self.win, self.start = m, cap, maint, decay, win, start
        C = len(names)
        feas, ang = torch.ones(C), torch.ones(C)
        self.n_missing = 0
        if prior:
            import numpy as np

            z = np.load(prior)
            cols = list(z["cols"])
            base = lambda n: re.sub(r"__c\d+$", "", n)  # noqa: E731
            feats = {}
            for n, row in zip(z["names"].tolist(), z["x"]):
                feats.setdefault(base(n), (float(row[cols.index("unsup")]), float(row[cols.index("angvel")])))
            known = [feats[base(n)] for n in names if base(n) in feats]
            med = float(np.median([a for _, a in known]))
            f = torch.tensor([feats.get(base(n), (0.0, med)) for n in names])
            self.n_missing = C - len(known)
            feas, ang = (f[:, 0] < max_unsup).float(), f[:, 1]
        gc, gu = self.group_clip.cpu(), self.group_unit.cpu()
        self.group_w = self.group_bins.cpu() * feas[gc]
        self.unit_w = torch.zeros(self.U).index_add_(0, gu, self.group_w)
        unit_ang = torch.zeros(self.U).index_add_(0, gu, self.group_w * ang[gc]) / self.unit_w.clamp(min=1e-9)
        p = self.unit_w / self.unit_bins.clamp(min=1e-9) * (unit_ang if use_prior else 1.0)
        self.prior = p / p.max().clamp(min=1e-9)
        self.feasible_share = float(self.group_w.sum() / self.group_bins.cpu().sum())
        self.share = torch.zeros(self.U)
        self.peak = torch.zeros(self.U)
        self.cool = torch.zeros(self.U, dtype=torch.bool)
        self.on_t = torch.full((self.U,), -1, dtype=torch.long)  # iteration the unit got share, -1 none
        self.hist_t: list[int] = []
        self.hist_l: list[torch.Tensor] = []
        self.hist_lib: list[float] = []

    def _deficit(self) -> torch.Tensor:
        """Unit deficit over the feasible bins, relative to the mean over the units mostly seen (unseen: 1)."""
        d, _, _, _ = self._judge()
        gu, w = self.group_unit.cpu(), self.group_w
        seen = (self.N.cpu() > 0).float()
        num = torch.zeros(self.U).index_add_(0, gu, d.cpu() * w * seen)
        den = torch.zeros(self.U).index_add_(0, gu, w * seen)
        has = den >= 0.5 * self.unit_w.clamp(min=1e-9)
        du = num / den.clamp(min=1e-9)
        ref = float(du[has].mean()) if bool(has.any()) and float(du[has].mean()) > 0 else 1.0
        return torch.where(has, du / ref, torch.ones(self.U))

    @torch.no_grad()
    def tick(self, it: int):
        Allocator.tick(self, it)
        if it % self.period or it < self.start:
            return
        l, lib = self._unit_loss(), float(self.l_mean)
        self.hist_t.append(it), self.hist_l.append(l.clone()), self.hist_lib.append(lib)
        j = min(range(len(self.hist_t)), key=lambda i: abs(self.hist_t[i] - (it - self.win)))
        if it - self.hist_t[j] >= 0.9 * self.win:
            l0, lib0 = self.hist_l[j], self.hist_lib[j]
            rel = (l0 - l) / l0.clamp(min=1e-6) - (lib0 - lib) / max(lib0, 1e-6)
            self.cool |= (self.on_t >= 0) & (it - self.on_t >= self.win) & (rel <= 0)
        score = (self._deficit() * self.prior).clamp(min=0)
        score[self.cool] = 0
        top = score.argsort(descending=True)[: self.m]
        w = torch.zeros(self.U)
        w[top] = score[top]
        s = w / w.sum().clamp(min=1e-12)
        for _ in range(20):  # cap: the excess goes to the uncapped candidates by score
            over = s > self.cap
            if not bool(over.any()):
                break
            excess = float((s[over] - self.cap).sum())
            s[over] = self.cap
            free = (w > 0) & (s < self.cap)
            if not bool(free.any()):
                break
            s[free] += excess * w[free] / w[free].sum()
        self.peak = torch.maximum(self.peak * self.decay, s)
        self.peak[self.cool] = 0
        s = torch.maximum(s, self.maint * self.peak)
        s = s / s.sum().clamp(min=1.0)  # the maintained shares may sum above 1
        self.on_t[(s > 0) & (self.on_t < 0)] = it
        self.on_t[s <= 0] = -1
        self.share = s
        gu = self.group_unit.cpu()
        gp = s[gu] * self.group_w / self.unit_w[gu].clamp(min=1e-9)
        rest = 1.0 - float(gp.sum())  # all candidates capped: the rest by the floor
        self.target.copy_((gp + max(rest, 0.0) * self.floor.cpu()).to(self.device) if float(s.sum()) > 0 else self.floor)

    @torch.no_grad()
    def diag(self) -> dict:
        p = self.target
        ent = -(p * p.clamp(min=1e-12).log()).sum() / torch.log(torch.tensor(float(self.G)))
        return {"ent": float(ent), "mastered": 0.0, "prog": 0.0, "noprog": 0.0, "unseen": 0.0, "top1": float(self.share.max()),
                "n_mastered": 0, "n_prog": 0, "n_noprog": 0, "n_learn": int((self.share > 0).sum()),
                "n_tried": int((self.on_t >= 0).sum() + self.cool.sum()), "n_stuck": int(self.cool.sum()), "noise": float(self.noise)}

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd.update(share=self.share.clone(), peak=self.peak.clone(), cool=self.cool.clone(), on_t=self.on_t.clone())
        return sd

    def dump(self, path: str, names: list[str]):
        super().dump(path, names)
        d = torch.load(path)
        d.update(share=self.share.clone(), peak=self.peak.clone(), cool=self.cool.clone(), on_t=self.on_t.clone(),
                 prior=self.prior.clone())
        torch.save(d, path)


class ClusterSGS(Spotlight):
    """Cluster-level Success-Guided Sampling (SGS, arXiv:2610.12465).

    Clusters motion clips via chunked ``clip_features()`` + k-means (inherited from ``Spotlight``),
    tracks per-group step tracking quality and episode survival EMAs inside the captured CUDA graph
    with zero host sync, and every ``period`` iterations (for ``it >= start``) updates cluster reset
    shares using the Beta-frontier kernel peaking near competence ``target``:

        w_u = (p_u + eps)^(kappa * target) * (1 - p_u + eps)^(kappa * (1 - target))
        s   = softmax(log(w_u) / temp)

    Unseen clusters default to competence ``target`` so they begin at the frontier instead of being
    starved. Per-cluster shares are optionally capped at ``cap`` (when ``cap * U >= 1``) and mapped
    onto groups proportional to ``group_bins / unit_bins``.
    """

    def __init__(
        self,
        motion,
        device: str,
        names: list[str],
        target: float = 0.66,
        kappa: float = 2.0,
        temp: float = 1.0,
        eps: float = 0.05,
        cap: float = 0.15,
        period: int = 100,
        start: int = 0,
        alpha_ep: float = 0.05,
        min_ep: float = 4.0,
        n_clusters: int = 128,
        seed: int = 0,
        units: str = "cluster",
        **kw,
    ):
        super().__init__(motion, device, names, period=period, seed=seed, units=units, n_clusters=n_clusters, **kw)
        self.sgs_target = float(target)
        self.kappa = float(kappa)
        self.temp = float(temp)
        self.eps = float(eps)
        self.cap = float(cap)
        self.start = int(start)
        self.alpha_ep = float(alpha_ep)
        self.min_ep = float(min_ep)
        # Per-group GPU tensors updated inside captured CUDA graphs (fixed-size, zero host sync)
        self.ep_n = torch.zeros(self.G, device=device)
        self.ep_surv = torch.ones(self.G, device=device)
        self.step_q = torch.full((self.G,), self.sgs_target, device=device)
        # Per-cluster host state
        self.unit_comp = torch.full((self.U,), self.sgs_target)
        self.share = torch.zeros(self.U)
        # Track multi-frame bin eligibility so singleton-only clusters never steal mass before capping
        clip_len = (motion.clip_end[motion.bin_clip] - motion.clip_start[motion.bin_clip]).cpu()
        valid_bin = (clip_len > 0).float()
        if float(valid_bin.sum()) > 0:
            bg = self.bin_group.cpu()
            self.elig_group_bins = torch.zeros(self.G).index_add_(0, bg, valid_bin)
        else:
            self.elig_group_bins = self.group_bins.cpu().clone()
        gu = self.group_unit.cpu()
        self.elig_unit_bins = torch.zeros(self.U).index_add_(0, gu, self.elig_group_bins)
        self.elig_unit = self.elig_unit_bins > 0

    @torch.no_grad()
    def observe(self, f: torch.Tensor, r: torch.Tensor, term: torch.Tensor, done: torch.Tensor | None = None):
        """Fixed-size device update (CUDA-graph safe, zero host sync)."""
        super().observe(f, r, term, done=done)
        g = self.frame_group[f.clamp(max=len(self.frame_group) - 1)]
        q = (r / self.r_max).clamp(0.0, 1.0)
        cnt = torch.zeros(self.G, device=self.device).index_add_(0, g, torch.ones_like(q))
        q_mean = torch.zeros(self.G, device=self.device).index_add_(0, g, q) / cnt.clamp(min=1)
        run = cnt / self.N.clamp(min=1)
        kq = torch.maximum(1.0 - (1.0 - self.af) ** cnt, run)
        self.step_q.add_(kq * (q_mean - self.step_q))
        if done is not None:
            done_f = done.float()
            surv = (~term.bool()).float() * done_f
            done_cnt = torch.zeros(self.G, device=self.device).index_add_(0, g, done_f)
            surv_mean = torch.zeros(self.G, device=self.device).index_add_(0, g, surv) / done_cnt.clamp(min=1)
            self.ep_n.add_(done_cnt)
            run_ep = done_cnt / self.ep_n.clamp(min=1)
            k_ep = torch.maximum(1.0 - (1.0 - self.alpha_ep) ** done_cnt, run_ep)
            self.ep_surv.add_(k_ep * (surv_mean - self.ep_surv))

    @torch.no_grad()
    def tick(self, it: int):
        Allocator.tick(self, it)
        if it % self.period or it < self.start:
            return
        gu = self.group_unit.cpu()
        gb = self.group_bins.cpu()
        seen = (self.N.cpu() > 0).float()
        sq = self.step_q.cpu()
        ep_n = self.ep_n.cpu()
        ep_surv = self.ep_surv.cpu()

        # Cluster step quality q_u (group_bins-weighted over seen groups; unseen clusters default to target)
        q_num = torch.zeros(self.U).index_add_(0, gu, sq * gb * seen)
        q_den = torch.zeros(self.U).index_add_(0, gu, gb * seen)
        q_u = torch.where(q_den > 0, q_num / q_den.clamp(min=1e-9), torch.full((self.U,), self.sgs_target))

        # Cluster episode survival s_u (ep_n-weighted; blended smoothly with 1.0 when ep_n_u < min_ep)
        ep_n_u = torch.zeros(self.U).index_add_(0, gu, ep_n)
        s_num = torch.zeros(self.U).index_add_(0, gu, ep_surv * ep_n)
        s_raw = torch.where(ep_n_u > 0, s_num / ep_n_u.clamp(min=1e-9), torch.ones(self.U))
        blend = (ep_n_u / max(self.min_ep, 1e-6)).clamp(0.0, 1.0)
        s_u = blend * s_raw + (1.0 - blend) * 1.0

        p_u = (s_u * q_u).clamp(0.0, 1.0)
        self.unit_comp.copy_(p_u)

        # Exact SGS Beta-frontier kernel computed in log-space (no underflow at large kappa)
        t = self.sgs_target
        log_w = self.kappa * (
            t * torch.log((p_u + self.eps).clamp(min=1e-12))
            + (1.0 - t) * torch.log((1.0 - p_u + self.eps).clamp(min=1e-12))
        )
        logits = log_w / max(self.temp, 1e-6)
        elig = self.elig_unit
        n_elig = int(elig.sum())
        if 0 < n_elig < self.U:
            logits = torch.where(elig, logits, torch.full_like(logits, -1e30))
        s = torch.softmax(logits, dim=0)
        if 0 < n_elig < self.U:
            s = torch.where(elig, s, torch.zeros_like(s))
            s = s / s.sum().clamp(min=1e-12)

        # Iterative per-cluster cap redistribution over eligible clusters (only when feasible: cap * n_elig >= 1.0).
        # Redistribute excess via a fresh softmax over remaining original logits so huge kappa never collapses to uniform.
        eff_u = n_elig if n_elig > 0 else self.U
        if self.cap * eff_u >= 1.0 - 1e-9 and self.cap < 1.0:
            for _ in range(max(20, self.U)):
                over = (elig & (s > self.cap)) if n_elig > 0 else (s > self.cap)
                if not bool(over.any()):
                    break
                excess = float((s[over] - self.cap).sum())
                s[over] = self.cap
                free = (elig & (s < self.cap - 1e-12)) if n_elig > 0 else (s < self.cap - 1e-12)
                if not bool(free.any()):
                    break
                free_w = torch.softmax(logits[free], dim=0)
                s[free] += excess * free_w
        s = s / s.sum().clamp(min=1e-12)
        self.share.copy_(s)

        egb = self.elig_group_bins if n_elig > 0 else gb
        eub = self.elig_unit_bins if n_elig > 0 else self.unit_bins
        gp = s[gu] * egb / eub[gu].clamp(min=1e-9)
        gp = gp / gp.sum().clamp(min=1e-12)
        self.target.copy_(gp.to(self.device))

    @torch.no_grad()
    def diag(self) -> dict:
        p = self.target
        ent = (
            0.0
            if self.G <= 1
            else float(-(p * p.clamp(min=1e-12).log()).sum() / torch.log(torch.tensor(float(self.G), device=p.device)))
        )
        gu = self.group_unit.cpu()
        seen_u = torch.zeros(self.U).index_add_(0, gu, self.N.cpu()) > 0
        comp = self.unit_comp
        mastered_u = seen_u & (comp >= 0.90)
        stuck_u = seen_u & (comp <= 0.15)
        learn_u = self.share >= (0.5 / max(self.U, 1))
        return {
            "ent": ent,
            "mastered": float(self.share[mastered_u].sum()) if self.U > 0 else 0.0,
            "prog": float(self.share[learn_u].sum()) if self.U > 0 else 0.0,
            "noprog": float(self.share[stuck_u].sum()) if self.U > 0 else 0.0,
            "unseen": float(self.share[~seen_u].sum()) if self.U > 0 else 0.0,
            "top1": float(self.share.max()) if self.U > 0 else 0.0,
            "n_mastered": int(mastered_u.sum()),
            "n_prog": int((seen_u & ~mastered_u & ~stuck_u).sum()),
            "n_noprog": int(stuck_u.sum()),
            "n_learn": int(learn_u.sum()),
            "n_tried": int(seen_u.sum()),
            "n_stuck": int(stuck_u.sum()),
            "noise": float(self.noise),
            "comp_mean": float(comp.mean()) if self.U > 0 else 0.0,
            "comp_min": float(comp.min()) if self.U > 0 else 0.0,
            "comp_max": float(comp.max()) if self.U > 0 else 0.0,
        }

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd.update(
            ep_n=self.ep_n.detach().cpu().clone(),
            ep_surv=self.ep_surv.detach().cpu().clone(),
            step_q=self.step_q.detach().cpu().clone(),
            unit_comp=self.unit_comp.detach().cpu().clone(),
            share=self.share.detach().cpu().clone(),
        )
        return sd

    def load_state_dict(self, sd: dict):
        super().load_state_dict(sd)

    def dump(self, path: str, names: list[str]):
        super().dump(path, names)
        d = torch.load(path, weights_only=False)
        d.update(
            ep_n=self.ep_n.detach().cpu().clone(),
            ep_surv=self.ep_surv.detach().cpu().clone(),
            step_q=self.step_q.detach().cpu().clone(),
            unit_comp=self.unit_comp.detach().cpu().clone(),
            share=self.share.detach().cpu().clone(),
        )
        torch.save(d, path)
