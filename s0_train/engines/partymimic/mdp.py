"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from . import grip, terrain
from .kinematics import Kinematics, SupportMargin
from .motion import CONTROL_DT, GLOBAL_ERR_DIM, SPARSE5_ERR, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_err_dim(interface: str = "joint", obs_err: str = "none", global_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp / --global_err anchor)."""
    base = SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0
    glob = GLOBAL_ERR_DIM if global_err == "anchor" else 0
    return base + glob


def obs_dim(J: int, interface: str = "joint", obs_err: str = "none", global_err: str = "none") -> int:
    return J + J + 3 + 3 + J + 6 + grip.hold_dim() + obs_err_dim(interface, obs_err, global_err)


def obs_scale(J: int, interface: str = "joint", obs_err: str = "none", global_err: str = "none") -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6),
         torch.ones(grip.hold_dim()), torch.ones(obs_err_dim(interface, obs_err, global_err)))  # fmt: skip
    )


def _z_rot_mat(yaw: torch.Tensor) -> torch.Tensor:
    """Elementwise Z-axis rotation matrix (..., 3, 3) for angle tensor yaw (...)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(yaw.shape + (3, 3))


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    wrist_frame: str = "world"
    """--wrist_frame pelvis: the wrist kernels compare wrist poses in the robot's / reference's own pelvis frame, so leg
    and root errors do not count (world: positions against the root-re-anchored reference, as the body kernels)."""
    w_wrist_ori: float = 0.0
    wrist_ori_std: float = 0.3
    """--wrist_ori_kernel: wrist orientation kernel w_wrist_ori exp(-e / wrist_ori_std^2) (e: mean squared angle)."""
    w_rate_ref: float = 0.0
    """--rate_ref: weight (<= 0) of the leg joints' setpoint change beyond the reference's, sum over legs of
    (alpha (a - a_prev) - qd_ref dt)^2 (rad^2): fast motion the reference asks for is not penalized."""
    w_foot: float = 0.0
    foot_w_std: float = 1.5
    foot_v_std: float = 0.3
    """--foot_stance: bounded reward w_foot c_ref exp(-|w_f - w_ref|^2 / foot_w_std^2 - |v_f - v_ref|^2 / foot_v_std^2)
    per foot while the reference foot is down: rocking and slipping against the reference foot's own motion."""
    contact_floor: bool = False
    """--contact_floor: the contact reward's simulated contact indicator against the clip's own foot floor (as the
    reference's), not the fixed CONTACT_Z (the RP1 standing ankle origin sits at 4.2-4.7 cm, LAFAN1 at 6-7 cm)."""
    # ---- SparseToBody Sec. III-A Stage-2 Agentic-Editing Post-Training terms (0/1 = off in Stage 1) ----
    w_body_scale: float = 1.0
    """Scale on full-body tracking kernels (relaxed <1.0 in Stage 2 in favor of wrist/ankle tracking)."""
    w_root_pos: float = 0.5
    """Weight on root position tracking kernel (default 0.5 matches Stage 1/2 baseline)."""
    w_root_xy_scale: float = 1.0
    """Scale on horizontal pelvis position error in root_pos kernel (<1.0 relaxes horizontal balance tolerance)."""
    w_ankle: float = 0.0
    ankle_std: float = 0.04
    w_ankle_ori: float = 0.0
    ankle_ori_std: float = 0.25
    w_torso_ori: float = 0.0
    torso_ori_std: float = 0.20
    w_foot_slip: float = 0.0
    """Explicit stance-foot horizontal slip penalty: -w_foot_slip * c_ref * ||v_xy||^2."""
    w_stillness: float = 0.0
    stillness_gate_m: float = 0.04
    stillness_mode: str = "legacy"
    stillness_floor: float = 0.20
    stillness_world_w: float = 0.5
    """Tracking-gated stillness damping: suppresses joint velocity & action jitter once keypoint targets are met."""
    # Optional unanchored world-frame accuracy kernels (0.0 = off in Round 1 causal baseline)
    w_root_xy_fine: float = 0.0
    root_xy_fine_std: float = 0.05
    root_fine_xyz: bool = False
    w_root_yaw_fine: float = 0.0
    root_yaw_fine_std: float = 0.05
    w_root_ori_fine: float = 0.0
    root_ori_fine_std: float = 0.08
    w_stop_boost: float = 0.0
    w_wrist_world: float = 0.0
    wrist_world_std: float = 0.035
    stillness_root_gate_m: float = 0.04
    w_stance_brake: float = 0.0
    """Bounded XY foot-speed cost near a stationary, attained target."""
    w_support_margin: float = 0.0
    """Bounded cost on insufficient nominal COM clearance during quiet double support."""
    w_sole_level: float = 0.0
    """Training-only normal alignment for two fixed, nearly level support feet on flat ground."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(),
                 loc_drop_prob: float = 0.15, loc_bias_xy: float = 0.012,
                 loc_bias_z: float = 0.004, loc_bias_yaw: float = 0.012):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        self.loc_drop_prob = float(loc_drop_prob)
        self.loc_bias_xy = float(loc_bias_xy)
        self.loc_bias_z = float(loc_bias_z)
        self.loc_bias_yaw = float(loc_bias_yaw)
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        for name in ("root_pos_std", "root_xy_fine_std", "root_yaw_fine_std", "root_ori_fine_std", "wrist_world_std", "stillness_gate_m", "stillness_root_gate_m"):
            value = getattr(cfg, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {value}")
        for name in ("w_root_xy_fine", "w_root_yaw_fine", "w_root_ori_fine", "w_stop_boost", "w_wrist_world", "w_stance_brake", "w_sole_level", "w_support_margin"):
            value = getattr(cfg, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if cfg.w_sole_level and (not motion.dual_ref or motion.interface != "sparse5" or terrain.enabled):
            raise ValueError("w_sole_level requires flat dual-reference sparse5")
        if cfg.w_support_margin:
            if not motion.dual_ref or motion.interface != "sparse5" or terrain.enabled:
                raise ValueError("w_support_margin requires flat dual-reference sparse5")
            self.support = SupportMargin(kin)
        if cfg.w_stance_brake > 0 and (
            cfg.stillness_mode not in ("v3", "v4") or not math.isfinite(cfg.w_stillness) or cfg.w_stillness <= 0
        ):
            raise ValueError("w_stance_brake needs tracking-gated v3/v4 stillness with finite positive weight")
        if not math.isfinite(cfg.w_torso_ori) or cfg.w_torso_ori < 0.0:
            raise ValueError(f"w_torso_ori must be finite and >= 0, got {cfg.w_torso_ori}")
        if not math.isfinite(cfg.torso_ori_std) or cfg.torso_ori_std <= 0.0:
            raise ValueError(f"torso_ori_std must be finite and > 0, got {cfg.torso_ori_std}")
        if not math.isfinite(cfg.w_root_pos) or cfg.w_root_pos < 0.0:
            raise ValueError(f"w_root_pos must be finite and >= 0, got {cfg.w_root_pos}")
        self._torso_idx: int | None = int(motion.kp[1]) if (motion.kp is not None and len(motion.kp) >= 2) else None
        if cfg.w_torso_ori > 0.0 and self._torso_idx is None:
            raise ValueError("w_torso_ori > 0 requires keypoint indices with a torso entry (e.g. sparse5 or obs_err='kp')")
        if cfg.stillness_mode in ("v2", "v3", "v4") and cfg.w_stillness > 0:
            # Kinematics in older engines exposes joint order through the motion library.
            names = getattr(kin, "joint_names", None) or getattr(motion, "joint_names", None) or ()
            groups = (("hip", "knee", "ankle"), ("waist",), ("shoulder", "elbow", "wrist"))
            indices = [[i for i, n in enumerate(names) if any(k in n for k in group)] for group in groups]
            if not all(indices):
                indices, weights = [list(range(J))], (1.0,)
            else:
                weights = (1.0, 1.5, 0.5)
            self._still_idx = torch.tensor([i for group in indices for i in group], dtype=torch.long, device=dev)
            self._still_weights = torch.tensor(
                [w / (sum(weights) * len(group)) for group, w in zip(indices, weights) for _ in group], device=dev
            )
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        self.global_err = getattr(motion, "global_err", "none")
        self.obs_dim, self.xi_dim = obs_dim(J, self.interface, self.obs_err, self.global_err), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        if terrain.enabled:
            self.critic_extra += terrain.SCAN_DIM - terrain.XI_DIM
        self.obs_noise = obs_noise(sensing, J, self.interface, self.obs_err, self.global_err).to(dev)
        self.obs_scale = obs_scale(J, self.interface, self.obs_err, self.global_err).to(dev)
        self.wrists = [j for j, i in enumerate(kin.tracked_idx) if "_wrist_" in kin.body_names[i]]
        self._wrists_t = torch.tensor(self.wrists, dtype=torch.long, device=dev)
        assert cfg.w_wrist == cfg.w_wrist_ori == cfg.w_wrist_world == 0 or len(self.wrists) == 2, self.wrists
        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self._feet: list[int] = []
        self._feet_t = torch.zeros(0, dtype=torch.long, device=dev)
        self._ee_t = self._wrists_t.clone()
        # --rate_ref: action scale (action units -> rad) and the leg joints, set by the trainer
        self.alpha: torch.Tensor | None = None
        self._legs: list[int] = []
        self._legs_t = torch.zeros(0, dtype=torch.long, device=dev)

    @property
    def feet(self) -> list[int]:
        return self._feet

    @feet.setter
    def feet(self, val: list[int]) -> None:
        self._feet = list(val)
        dev = self.default_q.device
        self._feet_t = torch.tensor(self._feet, dtype=torch.long, device=dev)
        self._ee_t = torch.tensor(list(self.wrists) + self._feet, dtype=torch.long, device=dev)

    @property
    def legs(self) -> list[int]:
        return self._legs

    @legs.setter
    def legs(self, val: list[int]) -> None:
        self._legs = list(val)
        self._legs_t = torch.tensor(self._legs, dtype=torch.long, device=self.default_q.device)

    # ---------------- observation ----------------
    def sample_loc_pert(self, n: int, device: torch.device | str) -> torch.Tensor:
        """Sample per-episode / per-rollout localization bias & dropout (n, 6):
        [bias_x, bias_y, bias_z, bias_yaw, loc_valid, loc_age_norm]. Zero host sync (CUDA-graph safe)."""
        valid = (torch.rand((n, 1), device=device) >= self.loc_drop_prob).float()
        b_xy = (2.0 * torch.rand((n, 2), device=device) - 1.0) * self.loc_bias_xy * valid
        b_z = (2.0 * torch.rand((n, 1), device=device) - 1.0) * self.loc_bias_z * valid
        b_yaw = (2.0 * torch.rand((n, 1), device=device) - 1.0) * self.loc_bias_yaw * valid
        age = torch.where(valid > 0.5, torch.rand((n, 1), device=device) * 0.8, torch.ones((n, 1), device=device))
        return torch.cat((b_xy, b_z, b_yaw, valid, age), -1)

    def obs(self, S, a_prev, xi, f, loc_pert: torch.Tensor | None = None,
            *, kp_dp=None, kp_dR=None) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation + decoder error block)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.task_root(f)[1]))
        o = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel)
        if grip.hold_dim():  # the hold flag (the interface's grasp command)
            o += (xi[..., grip.XI_ON : grip.XI_ON + 1],)
        if self.interface == "sparse5" or self.obs_err == "kp":
            if self.global_err == "anchor":
                o += (self.kp_and_global_err(p, R, v, q - dq0, f, loc_pert=loc_pert,
                                             kp_dp=kp_dp, kp_dR=kp_dR),)
            else:
                o += (self.kp_err(R, q - dq0, f),)
        return torch.cat(o, -1)

    def kp_err(self, R, q, f) -> torch.Tensor:
        """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
        (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
        root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
        root_p, root_R = m.task_root(f)
        kp_p, kp_R = m.keypoints(f)
        Ht = yaw_mat(root_R).transpose(-1, -2).unsqueeze(-3)
        rp = mv3(Ht, kp_p[..., 1:, :] - root_p.unsqueeze(-2))
        rR = mm3(Ht, kp_R[..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

    def kp_and_global_err(self, p, R, v, q, f, loc_pert: torch.Tensor | None = None,
            *, kp_dp=None, kp_dR=None) -> torch.Tensor:
        """Combined 27-dim local kp_err + 20-dim Anchor-style global error block in a single FK pass."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        H_rob = yaw_mat(R)
        bp, bR = self.kin.pose(mm3(H_rob.transpose(-1, -2), R), q, kp)
        root_p, root_R = m.task_root(f)
        kp_p, kp_R = m.keypoints(f)
        Ht_ref = yaw_mat(root_R).transpose(-1, -2).unsqueeze(-3)
        # Same edit as MotionLib.goal and reward: position in the reference
        # heading frame, rotation on the right. Never mutate the motion cache.
        if kp_dp is not None:
            edited = kp_p[..., 2:, :] + mv3(Ht_ref.transpose(-1, -2), kp_dp)
            kp_p = torch.cat((kp_p[..., :2, :], edited), -2)
        if kp_dR is not None:
            kp_R = torch.cat((kp_R[..., :1, :, :], mm3(kp_R[..., 1:, :, :], kp_dR)), -3)
        rp = mv3(Ht_ref, kp_p[..., 1:, :] - root_p.unsqueeze(-2))
        rR = mm3(Ht_ref, kp_R[..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        local_err = torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

        if loc_pert is None:
            p_est = p
            H_est = H_rob
            valid = torch.ones_like(p[..., :1])
            age = torch.zeros_like(p[..., :1])
        else:
            if loc_pert.shape[-1] == 9:
                # Temporal sensor estimates are absolute. Keep the baseline
                # straight-through derivatives in imagination, without backprop
                # through contact selection, stale packets or relocalizations.
                p_est = loc_pert[..., :3] + (p - p.detach())
                v = loc_pert[..., 6:9] + (v - v.detach())
            else:
                p_est = p + loc_pert[..., 0:3]
            H_est = mm3(_z_rot_mat(loc_pert[..., 3]), H_rob)
            valid = loc_pert[..., 4:5]
            age = loc_pert[..., 5:6]
        H_est_t = H_est.transpose(-1, -2)
        e_root = mv3(H_est_t, p_est - root_p).clamp(-0.5, 0.5) * valid
        v_root = mv3(H_est_t, v).clamp(-3.0, 3.0) * valid
        e_kp_glob = (bp[..., 1:, :] - mv3(H_est_t.unsqueeze(-3), kp_p[..., 2:, :] - p_est.unsqueeze(-2))).clamp(-0.5, 0.5).flatten(-2) * valid
        return torch.cat((local_err, e_root, v_root, e_kp_glob, valid, age), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        noisy = o + (2 * torch.rand_like(o) - 1) * self.obs_noise
        if self.global_err == "anchor":
            # Keep noisy global error features within deployment clamp bounds and strictly zero when loc_valid == 0
            valid = o[..., -2:-1]
            e_root_n = noisy[..., -20:-17].clamp(-0.5, 0.5) * valid
            v_root_n = noisy[..., -17:-14].clamp(-3.0, 3.0) * valid
            e_kp_n = noisy[..., -14:-2].clamp(-0.5, 0.5) * valid
            noisy = torch.cat((noisy[..., :-GLOBAL_ERR_DIM], e_root_n, v_root_n, e_kp_n, o[..., -2:]), -1)
        return noisy

    # ---------------- reward / termination ----------------
    def _stance_support(self, S, f, bp, bv, bw, mbv, mbw, t_pos, t_quat, task_R):
        """Require a stationary unedited stance command and a quiet low-foot state."""
        m, F = self.motion, self._feet_t
        if len(self.feet) != 2 or getattr(m, "ref_contact", None) is None:
            raise ValueError("quiet stance costs require two tracked ankles and reference contacts")
        p, _, v, w, _, _ = S
        with torch.no_grad():
            frame = f.long()
            cid = m.clip_id[frame].long()
            lo, hi = m.clip_start[cid], m.clip_end[cid]
            valid = (frame > lo) & (frame < hi)
            for near in (torch.maximum(frame - 1, lo), torch.minimum(frame + 1, hi)):
                has, pos, quat = m.task_lookup(near)
                # A walking double-support phase can have stationary feet but a translating base.
                delta = pos[..., 0, :2] - t_pos[..., 0, :2]
                valid &= delta.square().sum(-1) <= (.03 * CONTROL_DT)**2
                valid &= has & (pos[..., 4:, :] == t_pos[..., 4:, :]).all(dim=(-1, -2))
                valid &= (quat[..., 4:, :] == t_quat[..., 4:, :]).all(dim=(-1, -2))
            valid &= (task_R[..., 2:4, 2, 2] >= math.cos(math.radians(3.))).all(-1)
            valid &= (m.ref_contact[frame] > .5).all(-1)
            valid &= (mbv.index_select(-2, F).square().sum(-1) <= .03**2).all(-1)
            valid &= (mbw.index_select(-2, F).square().sum(-1) <= .20**2).all(-1)
            # Do not straighten a low swing or a recovery step. Angular velocity is world-frame;
            # reject fast rocking but allow axial heading corrections.
            speed = bv.index_select(-2, F)
            valid &= (speed.square().sum(-1) <= .06**2).all(-1)
            valid &= (speed[..., 2].abs() <= .03).all(-1)
            valid &= (bw.index_select(-2, F)[..., :2].square().sum(-1) <= .6**2).all(-1)
            # Taper each ankle independently over the last 5 mm of the contact proxy.
            # Small height noise on one side must not release the opposite planted foot.
            gap = m.ref_floor[frame] + m.ref_margin - bp.index_select(-2, F)[..., 2]
            support = (gap / .005).clamp(0., 1.)
            valid &= ((p[..., :2] - t_pos[..., 0, :2]).square().sum(-1) <= .03**2)
            valid &= (v.square().sum(-1) <= .15**2) & (w.square().sum(-1) <= .60**2)
        return valid, support

    def _sole_level_cost(self, bR, valid, support):
        F = self._feet_t
        # The sole normal, not yaw. Use the chord distance to avoid acos gradients at zero.
        normal = bR.index_select(-3, F)[..., :, 2]
        d2 = normal[..., :2].square().sum(-1) + (normal[..., 2] - 1.).square()
        return valid * (support * d2 / (d2 + math.radians(3.)**2)).mean(-1)

    def reward(
        self,
        S,
        f,
        a,
        a_prev,
        terms: bool = False,
        w_contact: float = 0.0,
        kp_dp: torch.Tensor | None = None,
        kp_dR: torch.Tensor | None = None,
        root_offset: torch.Tensor | None = None,
    ):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        if c.w_support_margin:
            ap, aR, av, aw = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
            ix = self.support.tracked
            bp, bR = ap.index_select(-2, ix), aR.index_select(-3, ix)
            bv, bw = av.index_select(-2, ix), aw.index_select(-2, ix)
        else:
            bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.bodies(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp_xy = ((rp[..., :2] - p[..., :2]) ** 2).sum(-1)
        e_rp_z = (rp[..., 2] - p[..., 2]) ** 2
        e_rp = c.w_root_xy_scale * e_rp_xy + e_rp_z
        e_ro = rot_angle_sq(rR, R)
        def track(c):
            return (
                c.w_body_scale * (
                    torch.exp(-e_pos / c.body_pos_std**2)
                    + torch.exp(-e_ori / c.body_ori_std**2)
                    + torch.exp(-e_lv / c.body_linvel_std**2)
                    + torch.exp(-e_av / c.body_angvel_std**2)
                )
                + c.w_root_pos * torch.exp(-e_rp / c.root_pos_std**2)
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        # Rollout-consistent keypoint edit offsets matching motion.goal(kp_dp, kp_dR) (SparseToBody Sec. III-A)
        if m.dual_ref:
            # Only task kernels use the command pelvis and distal poses. Leave body/contact terms untouched.
            rp, rR = m.task_root(f)
            has_t, t_pos, t_quat = m.task_lookup(f)
            mask = has_t[..., None, None]
            task_p = t_pos[..., 2:, :]
            task_R = quat_to_mat(t_quat[..., 2:, :])
            task_dR = yaw_mat(mm3(R, rR.transpose(-1, -2))).unsqueeze(-3)
            task_anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            aligned_p = task_anchor.unsqueeze(-2) + mv3(task_dR, task_p - rp.unsqueeze(-2))
            aligned_R = mm3(task_dR, task_R)
        H_ref_yaw = yaw_mat(rR).unsqueeze(-3) if kp_dp is not None else None
        H_rob_yaw = yaw_mat(R).unsqueeze(-3) if kp_dp is not None else None
        quiet_ref = None
        if c.w_stillness > 0 or c.w_stop_boost > 0:
            ref_speed = (m.root_v[f] ** 2).sum(-1) + 0.05 * (m.qd[f] ** 2).mean(-1)
            if c.stillness_mode in ("v2", "v3", "v4") or c.w_stop_boost > 0:
                ref_ee_sq = (
                    mbv.index_select(-2, self._ee_t).square().sum(-1).max(-1).values
                    if self._ee_t.numel() > 0
                    else 0.0
                )
                quiet_ref = torch.exp(-(ref_speed / 0.05 + ref_ee_sq / 0.0025))
            else:
                quiet_ref = torch.exp(-ref_speed / 0.05)
        stop_scale = (1.0 + c.w_stop_boost * quiet_ref) if c.w_stop_boost > 0 else 1.0
        if c.w_root_xy_fine > 0 or c.stillness_mode in ("v3", "v4"):
            e_rp_xy_task = (rp[..., :2] - p[..., :2]).square().sum(-1) if m.dual_ref else e_rp_xy
            if c.w_root_xy_fine > 0:
                # Keep the v3/v4 horizontal stillness gate independent of the precision objective.
                e_fine = e_rp_xy_task
                if root_offset is not None:
                    # Only the fine XY kernel tracks displacement. The coarse
                    # world target, height, stillness gate and wrists stay absolute.
                    e_fine = (p[..., :2] - rp[..., :2] - root_offset).square().sum(-1)
                if c.root_fine_xyz:
                    e_fine = e_fine + (rp[..., 2] - p[..., 2]).square()
                r_track = r_track + stop_scale * c.w_root_xy_fine * torch.exp(-e_fine / c.root_xy_fine_std**2)
        if c.w_root_yaw_fine > 0:
            e_yaw_fine = rot_angle_sq(yaw_mat(rR), yaw_mat(R))
            r_track = r_track + stop_scale * c.w_root_yaw_fine * torch.exp(-e_yaw_fine / c.root_yaw_fine_std**2)
        if c.w_root_ori_fine > 0:
            e_ori_fine = rot_angle_sq(rR, R)
            r_track = r_track + stop_scale * c.w_root_ori_fine * torch.exp(-e_ori_fine / c.root_ori_fine_std**2)
        e_wr_world = None
        if c.w_wrist_world > 0:
            W = self._wrists_t
            w_ref_world = mbp.index_select(-2, W)
            if m.dual_ref:
                w_ref_world = torch.where(mask, task_p[..., :2, :], w_ref_world)
            if kp_dp is not None:
                w_ref_world = w_ref_world + mv3(H_ref_yaw, kp_dp[..., :2, :])
            e_wr_world = (w_ref_world - bp.index_select(-2, W)).square().sum(-1).mean(-1)
            r_track = r_track + stop_scale * c.w_wrist_world * torch.exp(-e_wr_world / c.wrist_world_std**2)
        if c.w_wrist > 0 or c.w_wrist_ori > 0:
            W = self._wrists_t
            if c.wrist_frame == "pelvis":
                Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
                mbp_w = mbp.index_select(-2, W)
                mbR_w = mbR.index_select(-3, W)
                if m.dual_ref:
                    mbp_w = torch.where(mask, task_p[..., 0:2, :], mbp_w)
                    mbR_w = torch.where(mask.unsqueeze(-1), task_R[..., 0:2, :, :], mbR_w)
                w_ref_p = mbp_w + mv3(H_ref_yaw, kp_dp[..., :2, :]) if kp_dp is not None else mbp_w
                w_ref_R = mm3(mbR_w, kp_dR[..., 1:3, :, :]) if kp_dR is not None else mbR_w
                wp = mv3(Rt, bp.index_select(-2, W) - p.unsqueeze(-2))
                wp_ref = mv3(rRt, w_ref_p - rp.unsqueeze(-2))
                wR, wR_ref = mm3(Rt, bR.index_select(-3, W)), mm3(rRt, w_ref_R)
            else:
                ref_bp_w = ref_bp.index_select(-2, W)
                ref_bR_w = ref_bR.index_select(-3, W)
                if m.dual_ref:
                    ref_bp_w = torch.where(mask, aligned_p[..., 0:2, :], ref_bp_w)
                    ref_bR_w = torch.where(mask.unsqueeze(-1), aligned_R[..., 0:2, :, :], ref_bR_w)
                w_ref_al = ref_bp_w + mv3(H_rob_yaw, kp_dp[..., :2, :]) if kp_dp is not None else ref_bp_w
                w_ref_R_al = mm3(ref_bR_w, kp_dR[..., 1:3, :, :]) if kp_dR is not None else ref_bR_w
                wp, wp_ref, wR, wR_ref = bp.index_select(-2, W), w_ref_al, bR.index_select(-3, W), w_ref_R_al
            if c.w_wrist > 0:
                e_wr = ((wp_ref - wp) ** 2).sum(-1).mean(-1)
                r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
            if c.w_wrist_ori > 0:
                e_wo = rot_angle_sq(wR_ref, wR).mean(-1)
                r_track = r_track + c.w_wrist_ori * torch.exp(-e_wo / c.wrist_ori_std**2)
        if (c.w_ankle > 0 or c.w_ankle_ori > 0) and self.feet:
            F = self._feet_t
            ref_bp_f = ref_bp.index_select(-2, F)
            ref_bR_f = ref_bR.index_select(-3, F)
            if m.dual_ref:
                ref_bp_f = torch.where(mask, aligned_p[..., 2:4, :], ref_bp_f)
                ref_bR_f = torch.where(mask.unsqueeze(-1), aligned_R[..., 2:4, :, :], ref_bR_f)
            a_ref_p = ref_bp_f + mv3(H_rob_yaw, kp_dp[..., 2:4, :]) if kp_dp is not None else ref_bp_f
            a_ref_R = mm3(ref_bR_f, kp_dR[..., 3:5, :, :]) if kp_dR is not None else ref_bR_f
            if c.w_ankle > 0:
                e_an = ((a_ref_p - bp.index_select(-2, F)) ** 2).sum(-1).mean(-1)
                r_track = r_track + c.w_ankle * torch.exp(-e_an / c.ankle_std**2)
            if c.w_ankle_ori > 0:
                e_ao = rot_angle_sq(a_ref_R, bR.index_select(-3, F)).mean(-1)
                r_track = r_track + c.w_ankle_ori * torch.exp(-e_ao / c.ankle_ori_std**2)
        if c.w_torso_ori > 0 and self._torso_idx is not None:
            t_ref_R = ref_bR[..., self._torso_idx, :, :]
            if m.dual_ref:
                t_task_R = mm3(task_dR.squeeze(-3), quat_to_mat(t_quat[..., 1, :]))
                t_ref_R = torch.where(has_t[..., None, None], t_task_R, t_ref_R)
            if kp_dR is not None:
                t_ref_R = mm3(t_ref_R, kp_dR[..., 0, :, :])
            e_to = rot_angle_sq(t_ref_R, bR[..., self._torso_idx, :, :])
            r_track = r_track + c.w_torso_ori * torch.exp(-e_to / c.torso_ori_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (set by the trainer), else the fixed 4.5 cm
        if c.w_sole_level or c.w_support_margin:
            valid, support = self._stance_support(S, f, bp, bv, bw, mbv, mbw, t_pos, t_quat, task_R)
            if c.w_sole_level:
                level = self._sole_level_cost(bR, valid, support)
                r = r - c.w_sole_level * level * CONTROL_DT
            if c.w_support_margin:
                margin = self.support.margin(yaw_mat(R), ap, aR)
                shortfall = (.040 - margin).clamp_min(0.).square()
                F = self._feet_t
                with torch.no_grad():
                    grounded = self.support.plane_support
                    foot_p, foot_R = t_pos[..., 4:, :], task_R[..., 2:, :, :]
                    planned = grounded(foot_p, foot_R)
                    if kp_dp is not None or kp_dR is not None:
                        # Sparse edits persist over the rollout. Yaw alignment preserves height.
                        if kp_dp is not None:
                            foot_p = foot_p + mv3(H_rob_yaw, kp_dp[..., 2:4, :])
                        if kp_dR is not None:
                            foot_R = mm3(foot_R, kp_dR[..., 3:5, :, :])
                        planned = torch.minimum(planned, grounded(foot_p, foot_R))
                    reference = grounded(mbp.index_select(-2, F), mbR.index_select(-3, F))
                    actual = grounded(bp.index_select(-2, F), bR.index_select(-3, F))
                    pair = valid * support.amin(-1) * torch.minimum(planned, torch.minimum(reference, actual))
                penalty = pair * shortfall / (shortfall + .020**2)
                r = r - c.w_support_margin * penalty * CONTROL_DT
        if c.w_stance_brake > 0 and not self.feet:
            raise ValueError("w_stance_brake requires tracked feet")
        if (c.w_foot_slip > 0 or c.w_stance_brake > 0) and self.feet:
            F = self._feet_t
            c_ref_slip = rc[f] if rc is not None else (mbp.index_select(-2, F)[..., 2] < CONTACT_Z).float()
            slip_sq = (bv.index_select(-2, F)[..., :2] ** 2).sum(-1)
            if c.w_foot_slip > 0:
                r = r - c.w_foot_slip * (c_ref_slip * slip_sq).mean(-1) * CONTROL_DT
        if c.w_stillness > 0:
            # Tracking-gated stillness damping (SparseToBody Sec. III-A)
            if self._ee_t.numel() > 0:
                ee_err = ((ref_bp.index_select(-2, self._ee_t) - bp.index_select(-2, self._ee_t)) ** 2).sum(-1).mean(-1)
            else:
                ee_err = e_pos
            if c.stillness_mode in ("v2", "v3", "v4"):
                err_gate = torch.exp(-ee_err.detach() / (c.stillness_gate_m**2))
                if c.stillness_mode in ("v3", "v4"):
                    err_gate = err_gate * torch.exp(-e_rp_xy_task.detach() / (c.stillness_root_gate_m**2))
                if c.stillness_mode == "v4" and e_wr_world is not None:
                    err_gate = err_gate * torch.exp(-e_wr_world.detach() / (c.stillness_gate_m**2))
                if c.w_stance_brake > 0:
                    # The ordinary v² cost is tiny at centimetres/s. Saturate at
                    # speed and omit the damping floor to ease recovery steps.
                    slow_slip = slip_sq / (slip_sq + 0.04**2)
                    brake = quiet_ref * err_gate * (c_ref_slip * slow_slip).mean(-1)
                    r = r - c.w_stance_brake * brake * CONTROL_DT
                gate = quiet_ref * (c.stillness_floor + (1.0 - c.stillness_floor) * err_gate)
                energy = qd.square() + (a - a_prev).square()
                jitter = (energy.index_select(-1, self._still_idx) * self._still_weights).sum(-1)
                pelvis_damp = torch.tanh((v[..., :2] ** 2).sum(-1) / 0.04)
                if self._ee_t.numel() > 0:
                    bv_ee_sq = bv.index_select(-2, self._ee_t).square().sum(-1).mean(-1)
                    ee_damp = torch.tanh(bv_ee_sq / 0.04)
                else:
                    ee_damp = 0.0
                if c.stillness_mode == "v4":
                    # Gate pelvis damping by arrival error too so post-turn residuals can close.
                    r = r - c.stillness_world_w * gate * (pelvis_damp + ee_damp) * CONTROL_DT
                else:
                    r = r - c.stillness_world_w * (quiet_ref * pelvis_damp + gate * ee_damp) * CONTROL_DT
            else:
                gate = quiet_ref * torch.exp(-ee_err / (c.stillness_gate_m**2))
                jitter = (qd**2).mean(-1) + r_rate / max(self.num_j, 1)
            r = r - c.w_stillness * gate * jitter * CONTROL_DT
        if c.w_rate_ref != 0:
            L = self._legs_t
            e_rate = (self.alpha.index_select(-1, L) * (a - a_prev).index_select(-1, L) - m.qd[f].index_select(-1, L) * CONTROL_DT) ** 2
            r = r + c.w_rate_ref * e_rate.sum(-1) * CONTROL_DT
        if c.w_foot > 0:
            F = self._feet_t
            e_w = ((bw - mbw).index_select(-2, F) ** 2).sum(-1) / c.foot_w_std**2
            e_v = ((bv - mbv).index_select(-2, F) ** 2).sum(-1) / c.foot_v_std**2
            r = r + c.w_foot * (rc[f] * torch.exp(-e_w - e_v)).mean(-1) * CONTROL_DT
        if w_contact > 0:
            F = self._feet_t
            bp_f, mbp_f = bp.index_select(-2, F), mbp.index_select(-2, F)
            fz, rz = bp_f[..., 2], mbp_f[..., 2]
            if terrain.enabled:  # foot height above the terrain under it
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp_f[..., 0], bp_f[..., 1])
            z_on = m.ref_floor[f] + m.ref_margin if c.contact_floor else CONTACT_Z
            c_sim = torch.sigmoid((z_on - fz) / 0.005)
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv.index_select(-2, F)[..., :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
                **({"support_gate": pair, "support_cost": penalty} if c.w_support_margin else {}),
            }
        return r

    def max_step_reward(self) -> float:
        """Maximum positive per-step tracking reward (w_contact=0) under the configured RewardCfg."""
        c = self.cfg
        total = 4.0 * c.w_body_scale + c.w_root_pos + 0.5
        if c.w_wrist > 0:
            total += c.w_wrist
        if c.w_wrist_ori > 0:
            total += c.w_wrist_ori
        if c.w_root_xy_fine > 0:
            total += (1.0 + c.w_stop_boost) * c.w_root_xy_fine
        if c.w_root_yaw_fine > 0:
            total += (1.0 + c.w_stop_boost) * c.w_root_yaw_fine
        if c.w_root_ori_fine > 0:
            total += (1.0 + c.w_stop_boost) * c.w_root_ori_fine
        if c.w_wrist_world > 0:
            total += (1.0 + c.w_stop_boost) * c.w_wrist_world
        if c.w_torso_ori > 0 and self._torso_idx is not None:
            total += c.w_torso_ori
        if self.feet:
            if c.w_ankle > 0:
                total += c.w_ankle
            if c.w_ankle_ori > 0:
                total += c.w_ankle_ori
            if c.w_foot > 0:
                total += c.w_foot
        return float(total * CONTROL_DT)

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, terrain.with_scan(S, xi)), -1)
