"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`partymimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (SuperMimic paper Appendix D.1). Domain randomization
(:mod:`partymimic.dr`) and the policy's sensing (:mod:`partymimic.sensing`) follow ``RobotSpec``.
"""

from __future__ import annotations

import torch
import mujoco_warp as mjwarp
import warp as wp
from mjlab.entity.data import EntityData
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from . import grip, terrain
from .dr import DomainRandomizer, XiLayout
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .sensing import ObsPipeline
from .wrist_load import WristLoad


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target,
                  self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION


def _paired_bins(probs: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Inverse CDF for reset controls. Use the same variates across training arms."""
    cdf = probs.cumsum(0, dtype=torch.float64)
    upper = torch.nextafter(cdf[-1], cdf.new_zeros(()))
    return torch.searchsorted(cdf, (uniform * cdf[-1]).clamp_max(upper), right=True)


def make_scene_cfg(robot: RobotSpec, num_envs: int) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
        spec_fn=terrain.add_to_spec if terrain.enabled else None,
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, torch.where(wt > 0, x, 0.0))  # NaN * 0 would still be NaN
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _resume_bins(motion: MotionLib, synth_bins: torch.Tensor | None) -> torch.Tensor:
    """Uniform over valid Route B crouch/recovery bins inside the existing synth pool."""
    if synth_bins is None:
        raise ValueError("resume_mix requires synth_ratio and both reset pools")
    clips = torch.tensor([name.endswith("_rb_crouch_hold_resume") for name in motion.names],
                         device=synth_bins.device, dtype=torch.bool)
    bins = clips[motion.bin_clip] & synth_bins & (motion.clip_len[motion.bin_clip] >= 2)
    count = int(bins.sum().item())
    if count == 0:
        raise ValueError("No valid rb_crouch_hold_resume training bins")
    print(f"resume_mix: {count} of {int(synth_bins.sum().item())} synthetic bins", flush=True)
    return bins.float() / count


def _route_d_bins(motion: MotionLib, synth_bins: torch.Tensor | None, *,
                  cancel_onset_reset: bool = False) -> torch.Tensor:
    """Route D WBP-matched bin distribution with early-phase bias on long crouch-hold-rise clips."""
    if synth_bins is None:
        raise ValueError("rd_mix requires synth_ratio and both reset pools")
    is_rd = torch.tensor(["_rd_" in name for name in motion.names], device=synth_bins.device, dtype=torch.bool)
    is_long = torch.tensor([name.endswith("_long_crouch_rise") for name in motion.names],
                           device=synth_bins.device, dtype=torch.bool)
    valid = is_rd[motion.bin_clip] & synth_bins & (motion.clip_len[motion.bin_clip] >= 2)
    count = int(valid.sum().item())
    if count == 0:
        raise ValueError("No valid Route D (_rd_) training bins")
    # Per-clip normalized weights so shorter turn/trim clips aren't drowned out by 20s hold clips,
    # and bias long_crouch_rise resets toward the first 60% of the clip so episodes traverse the full hold->rise.
    clip_id = motion.bin_clip
    rel_pos = (motion.bin_start - motion.clip_start[clip_id]).float() / motion.clip_len[clip_id].clamp(min=1).float()
    w = torch.where(valid, 1.0, 0.0)
    w = torch.where(is_long[clip_id] & valid & (rel_pos <= 0.60), w * 3.0, w)
    # Normalize inversely by per-clip total bin weight so each rd_* clip gets balanced reset share
    clip_w = torch.zeros(len(motion.names), device=synth_bins.device).index_add_(0, clip_id, w)
    w = torch.where(valid, w / clip_w[clip_id].clamp(min=1e-8), 0.0)
    if cancel_onset_reset:
        # Preserve every clip's sampling mass. Half the V5 resets still cover the full wait and restart.
        cancel = torch.tensor([name.endswith("_rd_v5_cancel_step") for name in motion.names],
                              device=synth_bins.device, dtype=torch.bool)
        first = valid & cancel[clip_id] & (motion.bin_start == motion.clip_start[clip_id])
        if not cancel.any() or not torch.equal(torch.bincount(clip_id[first], minlength=len(cancel)), cancel.long()):
            raise ValueError("cancel_onset_reset requires one valid first bin per V5 cancel clip")
        w = torch.where(cancel[clip_id], 0.5 * (w + first.float()), w)
    print(f"rd_mix: {count} bins across {int(is_rd.sum().item())} Route D clips", flush=True)
    return w / w.sum()


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500,
                 reset_noise: bool = True, randomize: bool | None = None, fail_reset: float = 0.0, div_k: int = 0,
                 div_tau: float = 0.5, synth_ratio: float = 0.0, aux_dr: bool = False,
                 resume_mix: float = 0.0, rd_mix: float = 0.0, align_reset_xy: bool = False,
                 paired_div_p: torch.Tensor | None = None, wrist_load: WristLoad | None = None,
                 cancel_onset_reset: bool = False):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization, observation noise and
        delay, and pushes; ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts
        exactly on the reference)."""
        self.device = device
        self.scene = Scene(make_scene_cfg(robot, num_envs), device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names + robot.auxiliary_joint_names), self.robot.joint_names
        self.N = num_envs
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        self.align_reset_xy = align_reset_xy and not eval_mode
        dev = self.device
        self.pol_idx = slice(0, self.J)
        self.aux_idx = slice(self.J, self.robot.num_joints)
        self.default_q = self.robot.data.default_joint_pos[0, self.pol_idx].clone()
        self.aux_dr = aux_dr and bool(robot.auxiliary_joint_names)
        if robot.auxiliary_joint_names:
            self.aux_default = self.robot.data.default_joint_pos[:, self.aux_idx].clone()
            self.aux_target = self.aux_default.clone()
            self.aux_goal = self.aux_default.clone()
            self.aux_start = self.aux_default.clone()
            self.aux_elapsed = torch.zeros(self.N, 1, device=dev)
            self.aux_hold = torch.zeros(self.N, 1, device=dev)
            self.aux_lo, self.aux_hi = self.robot.data.joint_pos_limits[:, self.aux_idx].unbind(-1)
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

        # ---- sim context xi (layout in partymimic.dr; paper setup: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        if terrain.enabled:  # per-world box sizes; the boxes share the ground's friction (the robot's is the pair's)
            mj = self.sim.mj_model
            self.terrain_geom = torch.tensor([mj.geom(f"terrain{i}").id for i in range(terrain.BOXES)], device=dev)
            self.terrain_mocap = torch.tensor([int(mj.body_mocapid[mj.body(f"terrain{i}").id]) for i in range(terrain.BOXES)],
                                              device=dev)
            self.sim.expand_model_fields(("geom_aabb", "geom_rbound", "geom_size"))
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        if terrain.enabled:
            self.randomizer.ground_geoms = torch.cat((self.randomizer.ground_geoms, self.terrain_geom))
        self.randomizer.startup(self.xi)
        self.wrist_load = wrist_load
        if wrist_load is not None:
            self.load_env = torch.arange(self.N, device=dev)
            self.load_bid = torch.tensor([self.sim.mj_model.body(f"robot/{b}").id for b in robot.wrist_bodies], device=dev)
        self.grip = None
        if grip.enabled:
            if robot.wrist_bodies is not None:
                wb = list(robot.wrist_bodies)
            else:
                wb = [kin_name for kin_name in robot.tracked_bodies if "_wrist_" in kin_name]
                wb = [next(n for n in wb if n.startswith(s)) for s in ("left", "right")]
            self.grip = grip.GripSim(self, wb, grip.capsule_offsets(robot.mjcf_path, wb), train=self.randomize)

        # ---- sensing (stateful signal chain only if the robot defines one) ----
        self.pipe = ObsPipeline(robot, mdp, self.layout, dev, PHYSICS_DT)
        self.obs_fresh = torch.ones(self.N, dtype=torch.bool, device=dev)
        self._obs = self._obs_state = None
        if robot.sensing.imu is not None:
            m = self.sim.mj_model
            adr = lambda name: int(m.sensor_adr[m.sensor(f"robot/{name}").id])  # noqa: E731
            self._gyro_adr, self._accel_adr = adr(robot.sensing.imu.gyro_sensor), adr(robot.sensing.imu.accel_sensor)
        self.push_timer = torch.zeros(self.N, device=dev)
        self.push_enabled = robot.dr.push_interval_s is not None and self.randomize
        if self.push_enabled:
            self.push_timer.uniform_(*robot.dr.push_interval_s)

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.lag_lo = self.lag_hi = 0
        self.prev_target = torch.zeros(self.N, self.J, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.max_step_reward = float(mdp.max_step_reward()) if hasattr(mdp, "max_step_reward") else float(MAX_STEP_REWARD)
        self.G_max = self.max_step_reward / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # InstantTrack: share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        # train.py --reset_alloc lp: an alloc.Allocator's share (alloc_lambda) is mixed into the reset distribution; with
        # alloc set but alloc_lambda 0 it only records the reset shares (--start_alloc)
        self.alloc, self.alloc_lambda = None, 0.0
        self.alloc_last = False  # True: the adaptive share is mixed in last (over the release distribution + failures)
        # per-bin statistics average the episodes of a bin that end in the same step first (as supermimic_vibed's
        # update_bin_returns; index_put_ with duplicate indices would keep an arbitrary one)
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        # --div_k: the uniform share of the reset distribution by motion diversity instead of duration: k-means
        # clusters of the bins' motion features, cluster mass ~ (bins in the cluster)^div_tau, uniform inside
        self.paired_reset = paired_div_p is not None
        self.div_p = paired_div_p
        if self.paired_reset:
            if (div_k < 1 or paired_div_p.shape != (motion.num_bins,) or paired_div_p.dtype != torch.float32
                    or not torch.isfinite(paired_div_p).all() or (paired_div_p <= 0).any()
                    or abs(paired_div_p.double().sum().item() - 1.) > 1.e-5):
                raise ValueError("invalid frozen motion diversity probabilities")
            self.div_p = paired_div_p.to(dev)
        elif div_k > 0:
            lab = motion.bin_clusters(div_k)
            n_c = torch.bincount(lab, minlength=div_k).float()
            mass = torch.where(n_c > 0, n_c.clamp(min=1) ** div_tau, torch.zeros_like(n_c))
            self.div_p = (mass / mass.sum())[lab] / n_c[lab]
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self._valid_bin_mask = motion.clip_len[motion.bin_clip] >= 2
        self._has_multi_frame_bins = bool(self._valid_bin_mask.any().item())
        self.synth_ratio = float(min(max(synth_ratio, 0.0), 1.0))
        self._synth_bin_mask = self._nonsynth_bin_mask = None
        self._synth_bin_p = self._nonsynth_uniform = None
        if self.synth_ratio > 0.0 and getattr(motion, "subsets", None):
            is_syn_clip = torch.tensor(
                [str(s).strip().lower() in ("agent_synth", "synth") for s in motion.subsets],
                dtype=torch.bool,
                device=dev,
            )
            valid = self._valid_bin_mask if self._has_multi_frame_bins else torch.ones(motion.num_bins, dtype=torch.bool, device=dev)
            syn_bins = is_syn_clip[motion.bin_clip] & valid
            non_bins = (~is_syn_clip[motion.bin_clip]) & valid
            if bool(syn_bins.any().item()) and bool(non_bins.any().item()):
                self._synth_bin_mask = syn_bins
                self._nonsynth_bin_mask = non_bins
                self._synth_bin_p = syn_bins.float() / syn_bins.float().sum()
                self._nonsynth_uniform = non_bins.float() / non_bins.float().sum()
        if not 0 <= resume_mix <= 1:
            raise ValueError("resume_mix must be in [0, 1]")
        if not 0 <= rd_mix <= 1 or resume_mix + rd_mix > 1.0 + 1e-8:
            raise ValueError("rd_mix must be in [0, 1] with resume_mix + rd_mix <= 1")
        self.resume_mix = resume_mix
        self.rd_mix = rd_mix
        if cancel_onset_reset and not rd_mix:
            raise ValueError("cancel_onset_reset requires rd_mix")
        if resume_mix:
            self._resume_p = _resume_bins(motion, self._synth_bin_mask)
        if rd_mix:
            self._rd_p = _route_d_bins(motion, self._synth_bin_mask, cancel_onset_reset=cancel_onset_reset)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.loc_pert = torch.zeros(self.N, 6, device=dev)
        self.loc_pert[:, 4] = 1.0  # default clean Global Oracle (valid=1, age=0, zero bias)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    # ------------------------------------------------------------------ state
    def state(self):
        # root state from the free joint (qpos/qvel are current after a step; derived xpos lag a substep)
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos[:, self.pol_idx].clone(), d.joint_vel[:, self.pol_idx].clone())

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        floor = 1.0 / m.num_bins if self.div_p is None else self.div_p
        if self.alloc is not None and self.alloc_lambda > 0 and not self.alloc_last:
            probs = (1 - self.alloc_lambda) * floor + self.alloc_lambda * self.alloc.bin_probs()
        else:
            probs = 0.5 * floor + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.alloc is not None and self.alloc_lambda > 0 and self.alloc_last:
            probs = (1 - self.alloc_lambda) * probs + self.alloc_lambda * self.alloc.bin_probs()
        if self._has_multi_frame_bins:
            probs = torch.where(self._valid_bin_mask, probs, torch.zeros_like(probs))
            psum = probs.sum()
            valid_uniform = self._valid_bin_mask.float() / self._valid_bin_mask.float().sum().clamp(min=1.0)
            probs = torch.where(psum > 0, probs / psum.clamp(min=1e-12), valid_uniform)
        if self.synth_ratio > 0.0 and self._synth_bin_p is not None:
            p_base = torch.where(self._nonsynth_bin_mask, probs, torch.zeros_like(probs))
            p_base_sum = p_base.sum()
            p_base = torch.where(p_base_sum > 0, p_base / p_base_sum.clamp(min=1e-12), self._nonsynth_uniform)
            p_syn = torch.where(self._synth_bin_mask, probs, torch.zeros_like(probs))
            p_syn_sum = p_syn.sum()
            p_syn = torch.where(p_syn_sum > 0, p_syn / p_syn_sum.clamp(min=1e-12), self._synth_bin_p)
            if self.resume_mix or self.rd_mix:
                rem = max(0.0, 1.0 - self.resume_mix - self.rd_mix)
                p_mix = rem * p_syn
                if self.resume_mix:
                    p_mix = p_mix + self.resume_mix * self._resume_p
                if self.rd_mix:
                    p_mix = p_mix + self.rd_mix * self._rd_p
                p_syn = p_mix
            probs = (1.0 - self.synth_ratio) * p_base + self.synth_ratio * p_syn
        if self.alloc is not None:
            self.alloc.record_mixed(probs)
        if self.paired_reset:
            bins = _paired_bins(probs, torch.rand(n, device=self.device, dtype=torch.float64))
        else:
            bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        bin_clip = m.bin_clip[bins]
        clip_start = m.clip_start[bin_clip]
        clip_end = m.clip_end[bin_clip]
        end = torch.maximum(start, torch.minimum(start + 50, clip_end))  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        # a clip's last bin can hold only its last frame (start == clip_end); guard 1-frame clips (clip_start == clip_end)
        max_f = torch.maximum(clip_start, clip_end - 1)
        return torch.minimum(f, max_f), bins

    def _reset_position(self, p, frames):
        # Command-relative localization cannot see a constant translation present
        # before the first packet. Use the command pelvis even for dual references.
        # Apply after drawing reset noise to preserve RNG consumption and height.
        if not self.align_reset_xy:
            return p
        return torch.cat((self.motion.task_root(frames)[0][:, :2], p[:, 2:]), -1)

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        seeded = None
        if frames is None:
            frames, bins = self.sample_frames(n)
            if self.grip is not None:
                frames, bins, seeded = self.grip.seed_frames(frames, bins)
        else:
            frames = frames.to(device=dev, dtype=self.f.dtype)
            bins = self.motion.frame_bin[frames].to(self.start_bin.dtype)
        m, c = self.motion, self.spec.dr
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        p = self._reset_position(p, frames)
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        if self.spec.auxiliary_joint_names:
            neutral = self.aux_default[env_ids]
            for t in (self.aux_start, self.aux_target, self.aux_goal):
                t[env_ids] = neutral
            self.aux_elapsed.index_fill_(0, env_ids, 0)
            self.aux_hold.index_fill_(0, env_ids, 0)
            q = torch.cat((q, neutral), -1)
            qd = torch.cat((qd, torch.zeros_like(neutral)), -1)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults
        if terrain.enabled:
            boxes = self.motion.terrain_boxes[self.motion.clip_id[frames].long()]
            self.xi[env_ids, self.layout.slices["terrain"]] = boxes.flatten(-2)
            self._place_terrain(boxes, env_ids)
        if self.grip is not None:
            mask = torch.zeros(self.N, dtype=torch.bool, device=dev)
            mask[env_ids] = True
            self.grip.seeded.zero_()
            if seeded is not None:
                self.grip.seeded[env_ids] = seeded
            self.grip.reset_masked(mask)
        if self.mdp.global_err == "anchor":
            if self.randomize:
                self.loc_pert[env_ids] = self.mdp.sample_loc_pert(n, dev)
            else:
                self.loc_pert[env_ids] = 0.0
                self.loc_pert[env_ids, 4] = 1.0
        self.obs_fresh.index_fill_(0, env_ids, True)

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no pushes,
        no sensing state, no per-episode mjlab randomization terms, no actuator delays."""
        assert not self.eval_mode and not self.pipe.stateful and not self.push_enabled
        assert (self.spec.dr.static or (not self.randomizer._terms and self.spec.dr.solref_geoms is None)) and self.spec.dr.com_mass_range is None
        N, dev, m, c = self.N, self.device, self.motion, self.spec.dr
        d = mask
        d1 = d.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
            if self.grip is not None:
                frames, bins, seeded = self.grip.seed_frames(frames, bins)
                self.grip.seeded.copy_(seeded)
        else:
            frames = frames.to(device=dev, dtype=self.f.dtype)
            bins = m.frame_bin[frames].to(self.start_bin.dtype)
            if self.grip is not None:
                self.grip.seeded.zero_()
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        p = self._reset_position(p, frames)
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Scene.reset: the robot's actuator targets (no actuator delays, no sensors; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        if self.spec.auxiliary_joint_names:
            for t in (self.aux_start, self.aux_target, self.aux_goal):
                t.copy_(torch.where(d1, self.aux_default, t))
            self.aux_elapsed.masked_fill_(d1, 0)
            self.aux_hold.masked_fill_(d1, 0)
            q = torch.cat((q, self.aux_default), -1)
            qd = torch.cat((qd, torch.zeros_like(self.aux_default)), -1)
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        if terrain.enabled:
            sl = self.layout.slices["terrain"]
            boxes = self.motion.terrain_boxes[self.motion.clip_id[frames].long()]
            self.xi[:, sl] = torch.where(d1, boxes.flatten(-2), self.xi[:, sl])
            self._place_terrain(self.xi[:, sl].unflatten(-1, (terrain.BOXES, terrain.BOX)))
        if self.grip is not None:
            self.grip.reset_masked(d)
        if self.mdp.global_err == "anchor":
            if self.randomize:
                new_lp = self.mdp.sample_loc_pert(N, dev)
            else:
                new_lp = torch.zeros(N, 6, device=dev)
                new_lp[:, 4] = 1.0
            self.loc_pert.copy_(torch.where(d1, new_lp, self.loc_pert))
        self.obs_fresh |= d

    def _place_terrain(self, boxes: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Boxes [n, terrain.BOXES, terrain.BOX] into worlds env_ids (None: all worlds, as fixed-size writes)."""
        model, data = self.sim.model, self.sim.data
        half, yaw = boxes[..., 3:6], boxes[..., 6] / 2
        zero = torch.zeros_like(yaw)
        quat = torch.stack((yaw.cos(), zero, zero, yaw.sin()), -1)
        pos = boxes[..., :3] + (self.scene.env_origins if env_ids is None else self.scene.env_origins[env_ids]).unsqueeze(-2)
        w = slice(None) if env_ids is None else env_ids[:, None]
        g, mc = self.terrain_geom, self.terrain_mocap
        model.geom_size[w, g] = half
        model.geom_rbound[w, g] = half.norm(dim=-1)
        model.geom_aabb[w, g, 1] = half
        data.mocap_pos[w, mc] = pos
        data.mocap_quat[w, mc] = quat

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)].long()
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * self.max_step_reward) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def _imu_site(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data.sensordata
        return d[:, self._gyro_adr : self._gyro_adr + 3], d[:, self._accel_adr : self._accel_adr + 3]

    def observe(self, *, loc_pert=None) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise- and delay-free)."""
        S = self.state()
        if not self.pipe.stateful:
            lp = self.loc_pert if self.mdp.global_err == "anchor" else None
            o = self.mdp.obs(S, self.a_prev, self.xi, self.f, loc_pert=lp if loc_pert is None else loc_pert)
            self._obs = self.mdp.add_noise(o) if self.randomize else o
            return self._obs
        if self._obs_state is None or self.obs_fresh.any():
            # just reset: filters start converged on the true values (accelerometer: gravity only)
            fresh = self.obs_fresh.unsqueeze(-1)
            Rs = S[1] @ self.pipe.site_rot if self.spec.sensing.imu is not None else S[1]
            gyro = (Rs.transpose(-1, -2) @ S[3].unsqueeze(-1)).squeeze(-1)
            accel = Rs[..., 2, :] * 9.81
            init = self.pipe.init_state(S, self.xi, gyro, accel)
            init["prev_raw"] = self.pipe.raw_obs(init, S, self.a_prev, self.xi, self.f)
            st = init if self._obs_state is None else {k: torch.where(fresh, init[k], x) for k, x in self._obs_state.items()}
        else:
            st = self._obs_state
        raw = self.pipe.raw_obs(st, S, self.a_prev, self.xi, self.f)
        self._obs, self._obs_state = self.pipe.observe(st, raw, noise=self.randomize, delay=self.randomize)
        self.obs_fresh[:] = False
        return self._obs

    def _push(self, done: torch.Tensor) -> torch.Tensor:
        """Root velocity kicks at random intervals (between steps, after s1 is recorded)."""
        self.push_timer -= CONTROL_DT
        due = (self.push_timer <= 0) & ~done
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            c = self.spec.dr
            _, _, v, w, _, _ = self.state()
            kick = torch.stack([torch.empty(len(ids), device=self.device).uniform_(-h, h) for h in c.push_velocity], -1)
            vel = torch.cat((v[ids], w[ids]), -1) + kick
            self.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
            self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(*c.push_interval_s)
        return due

    # ------------------------------------------------------------------ step
    def set_act_lag(self, lo: int, hi: int) -> None:
        """Command lag of lo..hi physics substeps, drawn per control step and env (training randomization only): the
        previous joint target holds for that many substeps of the step. The first step of an episode is not delayed,
        as its a_prev (zero) does not describe the reset target."""
        assert 0 <= lo <= hi <= DECIMATION, (lo, hi)
        self.lag_lo, self.lag_hi = lo, hi

    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def _advance_auxiliary(self):
        # Fixed-size, in-place state for CUDA graph replay. Hold time starts on arrival.
        choose = self.aux_hold <= 0
        goal = self.aux_lo + torch.rand_like(self.aux_goal) * (self.aux_hi - self.aux_lo)
        self.aux_goal.copy_(torch.where(choose, goal, self.aux_goal))
        self.aux_start.copy_(torch.where(choose, self.aux_target, self.aux_start))
        self.aux_elapsed.copy_(torch.where(choose, 0.0, self.aux_elapsed) + CONTROL_DT)
        # Cubic smoothstep has peak slope 1.5. Use one duration for both axes.
        travel = (self.aux_goal - self.aux_start).abs().amax(dim=-1, keepdim=True)
        duration = (1.5 * travel / 3.0).clamp_min(0.15)  # max speed 3 rad/s
        u = (self.aux_elapsed / duration).clamp_max(1.0)
        self.aux_target.copy_(torch.lerp(self.aux_start, self.aux_goal, u.square() * (3 - 2 * u)))
        arrived = u >= 1.0
        hold = 0.25 + 1.25 * torch.rand_like(self.aux_hold)
        self.aux_hold.copy_(torch.where(choose, hold, self.aux_hold - arrived * CONTROL_DT))

    def step_core(self, a: torch.Tensor, *, root_offset=None) -> dict:
        """The step up to the episode ends: no host synchronization (pushes aside), so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        if self.pipe.stateful and self._obs is None:
            self.observe()
        o, o_state = self._obs, self._obs_state
        self._obs = None
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        if self.wrist_load is not None:
            # Write only the context paired with this transition. The sensor
            # pipeline and controller never receive the applied wrench.
            payload = self.layout.get(xi, "payload") if "payload" in self.layout.slices else None
            force = self.wrist_load.sample(self.load_env, f - ep_step, ep_step, payload)
            xi[:, self.layout.slices["wrist_force"]] = force
            wrench = self.wrist_load.wrench(force, S[1])
        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        if self.spec.auxiliary_joint_names:
            if self.aux_dr:
                self._advance_auxiliary()
            self.robot.set_joint_position_target(self.aux_target, joint_ids=self.aux_idx)
        lagged = self.randomize and self.lag_hi > 0
        if lagged:
            lag = torch.randint(self.lag_lo, self.lag_hi + 1, (self.N,), device=self.device)
            lag = torch.where(ep_step == 0, 0, lag).unsqueeze(-1)
        else:
            self.robot.set_joint_position_target(target, joint_ids=self.pol_idx)
        for k in range(DECIMATION):
            if lagged:
                self.robot.set_joint_position_target(torch.where(k < lag, self.prev_target, target), joint_ids=self.pol_idx)
            self.scene.write_data_to_sim()
            if self.wrist_load is not None:
                self.sim.data.xfrc_applied[:, self.load_bid] = wrench
            if self.grip is not None:
                self.grip.substep(PHYSICS_DT)
            self.sim.step()
            self.scene.update(PHYSICS_DT)
            if self.pipe.stateful:
                gyro, accel = self._imu_site() if self.spec.sensing.imu is not None else (None, None)
                self._obs_state = self.pipe.filter_update(self._obs_state, self.robot.data.joint_vel[:, self.pol_idx], gyro, accel, self.xi,
                                                          PHYSICS_DT, noise=self.randomize)  # fmt: skip
        if lagged:
            self.prev_target.copy_(target)
        S1 = self.state()
        clip_end = self.motion.clip_end[self.motion.clip_id[f].long()]
        f1_raw = f + 1
        f1 = torch.minimum(f1_raw, clip_end)
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True, root_offset=root_offset)
        if self.grip is not None:
            r_grip = self.grip.reward()
            r = r + r_grip
        term = self.mdp.termination(S1, f1)
        s, s1 = flatten_state(S), flatten_state(S1)
        # a simulator blow-up (possible under extreme randomization) ends the episode and stays out of the statistics
        bad = ~(torch.isfinite(s1).all(-1) & torch.isfinite(r)) | (s1.abs() > 1e3).any(-1) | (r.abs() > 1e2)
        r = torch.where(bad, 0.0, r)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        term = term | bad
        timeout = (f1_raw >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": s, "a": a.clone(), "a_prev": a_prev, "f": f, "s1": s1, "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
        }  # fmt: skip
        if self.pipe.stateful:
            out["o"], out["obs_state"] = o, self.pipe.pack(o_state)
        if self.grip is not None:
            out["r_grip"] = torch.where(bad, 0.0, r_grip)
            self.grip.control(f1, ep_step + 1)
        if self.push_enabled:
            out["cut"] = done | self._push(done)
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        return out

    def step_tail(self, out: dict) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
            if self.fail_reset > 0:
                # termination rate of the bin where each episode ended (decays toward 0 as bins are mastered)
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)].long()
                self.bin_fail.mul_(0.999)  # bins no episode ends in any more fade out
                self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
        if len(ids) > 0:
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        return out
