"""Export a trained s0_train / PartyMimic checkpoint (.pt) to self-contained ONNX + YAML + check.npz.

Supports any robot registered in ``s0_assets.registry`` and both ``sparse5`` (DeploySparse5)
and ``joint`` (DeployJoint) policy interfaces, with automatic PyTorch vs ONNXRuntime parity check.

Usage:
    s0-export-onnx path/to/ckpt.pt path/to/policy.onnx [--robot agibot_a3] [--interface sparse5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from s0_assets.registry import S0RobotSpec, get_robot_spec, scale_upper_body_pd

CONTROL_DT = 0.02
GOAL_Q_OFFSET = 15
SPARSE5_FRAME_DIM = 9 + 6 + 4 * 9  # 51
SPARSE5_ERR_DIM = 4 * 3 + 4 * 3 + 3  # 27
GLOBAL_ERR_DIM = 3 + 3 + 4 * 3 + 1 + 1  # 20
GLOBAL_LOC_INPUT_DIM = 9  # [p_est(3), v_est(3), yaw_err_rad(1), loc_valid(1), loc_age_norm(1)]
GRIP_EST_DIM = 3


# ---------------------------------------------------------------------------
# Torch SO(3) / quaternion utilities (matching PartyMimic rotations.py)
# ---------------------------------------------------------------------------
def _mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B


def _mv3(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (A @ v.unsqueeze(-1)).squeeze(-1)


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    cands = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
            torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
            torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
            torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
        ),
        dim=-2,
    )
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(cands, -2, idx[..., None, None].expand(idx.shape + (1, 4))).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def _axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1 - c
    return torch.stack(
        (
            c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C,
        ),
        dim=-1,
    ).reshape(angle.shape + (3, 3))


def _quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
    half = torch.atan2(sin_half, q[..., :1])
    scale = torch.where(
        sin_half < 1e-6,
        2.0 / torch.clamp(q[..., :1], min=1e-6),
        2.0 * half / (sin_half + 1e-12),
    )
    return v * scale


def _so3_log(R: torch.Tensor) -> torch.Tensor:
    return _quat_to_rotvec(_mat_to_quat(R))


def _yaw_mat(R: torch.Tensor) -> torch.Tensor:
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def _z_rot_mat(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(yaw.shape + (3, 3))


def _mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


# ---------------------------------------------------------------------------
# Differentiable Torch FK built directly from S0RobotSpec MJCF
# ---------------------------------------------------------------------------
class TorchKinematics:
    """Differentiable forward kinematics matching PartyMimic Kinematics for any S0RobotSpec."""

    def __init__(self, spec: S0RobotSpec, device: str = "cpu") -> None:
        m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
        jname_to_idx = {n: i for i, n in enumerate(spec.joint_names)}
        aux_joints = set(spec.auxiliary_joint_names)
        tracked_set = set(spec.tracked_bodies)
        bodies: list[str] = []
        parent: list[int] = []
        joint_idx: list[int] = []
        axes: list[np.ndarray] = []
        offs_p: list[np.ndarray] = []
        offs_R: list[np.ndarray] = []
        mj_to_local: dict[int, int] = {}

        # Track fixed-link relative transforms if any fixed parent sits between moving bodies
        fixed_rel_p: dict[int, np.ndarray] = {}
        fixed_rel_R: dict[int, np.ndarray] = {}
        fixed_parent_moving: dict[int, int] = {}

        for b in range(1, m.nbody):
            name = m.body(b).name
            bp = m.body_pos[b].copy()
            bq = m.body_quat[b].copy()
            bR = _quat_to_mat(torch.tensor(bq, dtype=torch.float32)).numpy()

            if m.body_jntnum[b] == 0:
                pb = int(m.body_parentid[b])
                if pb in mj_to_local:
                    fixed_parent_moving[b] = mj_to_local[pb]
                    fixed_rel_p[b] = bp
                    fixed_rel_R[b] = bR
                elif pb in fixed_parent_moving:
                    fixed_parent_moving[b] = fixed_parent_moving[pb]
                    fixed_rel_p[b] = fixed_rel_p[pb] + fixed_rel_R[pb] @ bp
                    fixed_rel_R[b] = fixed_rel_R[pb] @ bR
                continue

            jid = int(m.body_jntadr[b])
            if m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE and m.joint(jid).name in aux_joints:
                if name in tracked_set:
                    raise RuntimeError(f"[{spec.name}] Tracked body {name!r} depends on auxiliary joint {m.joint(jid).name!r}")
                continue
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
                offs_p.append(bp)
                offs_R.append(bR)
            else:
                pb = int(m.body_parentid[b])
                if pb in mj_to_local:
                    parent.append(mj_to_local[pb])
                    offs_p.append(bp)
                    offs_R.append(bR)
                elif pb in fixed_parent_moving:
                    parent.append(fixed_parent_moving[pb])
                    offs_p.append(fixed_rel_p[pb] + fixed_rel_R[pb] @ bp)
                    offs_R.append(fixed_rel_R[pb] @ bR)
                else:
                    raise RuntimeError(f"[{spec.name}] Unresolved parent for moving body {name!r}")
                jname = m.joint(jid).name
                if jname not in jname_to_idx:
                    raise KeyError(f"[{spec.name}] Joint {jname!r} not in spec.joint_names")
                joint_idx.append(jname_to_idx[jname])
            axes.append(m.jnt_axis[jid].copy())

        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = torch.tensor(np.array(offs_R), dtype=torch.float32, device=device)
        self.tracked_idx = [bodies.index(n) for n in spec.tracked_bodies]
        self.sparse5_tracked_idx = [spec.tracked_bodies.index(n) for n in spec.sparse5_bodies]

    def pose(self, R: torch.Tensor, q: torch.Tensor, tracked: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions relative to root and rotations of tracked bodies ``tracked`` (indices into tracked_idx)."""
        need: set[int] = set()
        for t in tracked:
            i = self.tracked_idx[t]
            while i >= 0 and i not in need:
                need.add(i)
                i = self.parent[i]
        P: dict[int, torch.Tensor] = {}
        Rs: dict[int, torch.Tensor] = {}
        for i in sorted(need):
            par = self.parent[i]
            if par < 0:
                P[i] = torch.zeros_like(R[..., 0])
                Rs[i] = R
                continue
            R_off = _mm3(Rs[par], self.off_R[i])
            P[i] = P[par] + _mv3(Rs[par], self.off_p[i])
            Rs[i] = _mm3(R_off, _axis_angle_to_mat(self.axes[i], q[..., self.joint_idx[i]]))
        idx = [self.tracked_idx[t] for t in tracked]
        return torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3)


# ---------------------------------------------------------------------------
# Policy network (exact state_dict compatibility with PartyMimic / s0_train)
# ---------------------------------------------------------------------------
def _mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)


class FrozenMLP(nn.Module):
    def __init__(self, inp: int, hidden: list[int], out: int) -> None:
        super().__init__()
        dims = [inp, *hidden, out]
        self.n = len(dims) - 1
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            self.register_buffer(f"w{i}", torch.zeros(b, a))
            self.register_buffer(f"b{i}", torch.zeros(b))
        self.register_buffer("mu", torch.zeros(inp))
        self.register_buffer("sd", torch.ones(inp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mu) / self.sd
        for i in range(self.n):
            x = F.linear(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"))
            if i < self.n - 1:
                x = F.elu(x)
        return x


class _MHA(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x: torch.Tensor, y: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, n, d = x.shape
        hd = d // self.h
        q = self.q(x).view(B, n, self.h, hd).transpose(1, 2)
        k = self.k(y).view(B, y.shape[1], self.h, hd).transpose(1, 2)
        v = self.v(y).view(B, y.shape[1], self.h, hd).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / (hd**0.5)
        if causal:
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, n, d)
        return self.o(out)


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / (10000.0 ** (i / d))
    return torch.stack((ang.sin(), ang.cos()), -1).flatten(1)


class XAttnEncoder(nn.Module):
    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.K = K
        self.obs_in = _mlp(obs_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1 = nn.LayerNorm(d)
        self.sa = _MHA(d, heads)
        self.ln_h2 = nn.LayerNorm(d)
        self.ff_h = _mlp(d, [2 * d], d, act=nn.SiLU)
        self.q_mlp = _mlp(d, [d], d, act=nn.SiLU)
        self.cmd = _mlp(frame_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q = nn.LayerNorm(d)
        self.xa = _MHA(d, heads)
        self.ln_s = nn.LayerNorm(d)
        self.ff = _mlp(d, [2 * d], d, act=nn.SiLU)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)


class Policy(nn.Module):
    """PartyMimic / s0_train policy architecture (exact parameter layout)."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        act_dim: int,
        *,
        hist: int = 10,
        z_dim: int = 32,
        enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        ref_skip: tuple[int, list[float], list[float]] | None = None,
        ref_enc: str = "mlp",
        goal_frames: int = 10,
        xattn_dim: int = 128,
        xattn_heads: int = 4,
        obs_err: int = 0,
        kp_skip: tuple[list[float], tuple[int, ...]] | None = None,
        kp_aux: int = 0,
        grip_est: int = 0,
    ) -> None:
        super().__init__()
        self.hist = hist
        self.obs_err = obs_err
        base = obs_dim - obs_err
        self.est = _mlp(base * hist, [512, 256], grip_est) if grip_est else None
        self.ref_off: int | None = None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.xattn = ref_enc == "xattn"
        if self.xattn:
            z_dim = xattn_dim
            self.enc: nn.Module = XAttnEncoder(base, goal_dim // goal_frames, goal_frames, hist, xattn_dim, xattn_heads)
        else:
            self.enc = _mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = _mlp(z_dim + base * hist + obs_err + grip_est, list(dec_hidden), act_dim)
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.kp2q: FrozenMLP | None = None
        if kp_skip is not None:
            self.kp2q = FrozenMLP(goal_dim, list(kp_skip[1]), act_dim)
            self.register_buffer("kp_alpha", torch.tensor(kp_skip[0], dtype=torch.float32))
        self.aux = nn.Linear(z_dim, kp_aux) if kp_aux else None

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.enc(self.goal_norm(goal)))

    def estimate(self, obs_hist: torch.Tensor) -> torch.Tensor:
        assert self.est is not None
        o_n = self.obs_norm(obs_hist)
        if self.obs_err:
            o_n = o_n[..., : -self.obs_err]
        return self.est(o_n.flatten(-2))

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        o_n = self.obs_norm(obs_hist)
        o = o_n.flatten(-2)
        if self.obs_err:
            o = torch.cat((o_n[..., : -self.obs_err].flatten(-2), o_n[..., -1, -self.obs_err :]), -1)
            o_n = o_n[..., : -self.obs_err]
        if self.est is not None:
            o = torch.cat((o, self.est(o_n.flatten(-2))), -1)
        z = self.enc(o_n, self.goal_norm(goal)) if self.xattn else self.encode(goal)
        a = self.dec(torch.cat((z, o), -1))
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        if self.kp2q is not None:
            a = a + self.kp2q(goal) / self.kp_alpha
        return a


# ---------------------------------------------------------------------------
# Deployable ONNX wrappers (DeploySparse5 & DeployJoint)
# ---------------------------------------------------------------------------
class DeploySparse5(nn.Module):
    """Exact DeploySparse5 ONNX contract for any S0RobotSpec.

    Inputs:
        proprio:        [H * (3J + 6)]
        root_quat_hist: [H * 8]
        ref_kp:         [(W + 1) * 6 * 7]
        hold (opt.):    [H]
    Outputs:
        action:         [J]
        load_est (opt): [3]
    """

    def __init__(
        self,
        pi: Policy,
        hist: int,
        K: int,
        J: int,
        kin: TorchKinematics,
        kp: list[int],
        q0: list[float],
        grip: bool = False,
        global_err: str = "none",
    ) -> None:
        super().__init__()
        self.pi = pi
        self.H = hist
        self.K = K
        self.W = K
        self.J = J
        self.P = 3 * J + 6
        self.kin = kin
        self.kp = kp
        self.grip = grip
        self.global_err = global_err
        self.register_buffer("q0", torch.tensor(q0, dtype=torch.float32))
        self.register_buffer("sel", torch.arange(1, K + 1, dtype=torch.long))

    def _kp(self, ref_kp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = ref_kp.view(self.W + 1, len(self.kp), 7)
        return x[..., :3], _quat_to_mat(x[..., 3:])

    def goal(self, ref_kp: torch.Tensor) -> torch.Tensor:
        p, R = self._kp(ref_kp)
        Ht = _yaw_mat(R[0, 0]).transpose(-1, -2)
        pf = _mv3(Ht, p[self.sel] - p[0, 0])  # (K, 6, 3)
        rf = _mat_to_6d(_mm3(Ht, R[self.sel]))  # (K, 6, 6)
        return torch.cat(
            (pf[:, 0], rf[:, 0], rf[:, 1], torch.cat((pf[:, 2:], rf[:, 2:]), -1).flatten(-2)),
            dim=-1,
        ).reshape(1, -1)

    def err(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_kp: torch.Tensor,
        global_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = proprio.view(self.H, self.P)[-1, : self.J] + self.q0
        R = _quat_to_mat(root_quat_hist.view(self.H, 8)[-1, :4])
        H_rob = _yaw_mat(R)
        bp, bR = self.kin.pose(_mm3(H_rob.transpose(-1, -2), R), q, self.kp[1:])
        p, Rk = self._kp(ref_kp)
        Ht = _yaw_mat(Rk[0, 0]).transpose(-1, -2)
        rp = _mv3(Ht, p[0, 1:] - p[0, 0])
        rR = _mm3(Ht, Rk[0, 1:])
        e_R = _so3_log(_mm3(rR.transpose(-1, -2), bR))
        local_err = torch.cat(((bp - rp)[1:].flatten(), e_R[1:].flatten(), e_R[0]))
        if self.global_err != "anchor":
            return local_err
        assert global_loc is not None, "global_loc [9] input required when global_err == 'anchor'"
        gl = global_loc.reshape(GLOBAL_LOC_INPUT_DIM)
        p_est = gl[0:3]
        v_est = gl[3:6]
        yaw_err = gl[6]
        valid = torch.clamp(gl[7:8], 0.0, 1.0)
        age = torch.clamp(gl[8:9], 0.0, 1.0)
        H_est = _mm3(_z_rot_mat(yaw_err), H_rob)
        H_est_t = H_est.transpose(-1, -2)
        e_root = torch.clamp(_mv3(H_est_t, p_est - p[0, 0]), -0.5, 0.5) * valid
        v_root = torch.clamp(_mv3(H_est_t, v_est), -3.0, 3.0) * valid
        e_kp_glob = torch.clamp(bp[1:] - _mv3(H_est_t, p[0, 2:] - p_est), -0.5, 0.5).flatten() * valid
        return torch.cat((local_err, e_root, v_root, e_kp_glob, valid, age))

    def obs(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_kp: torch.Tensor,
        hold: torch.Tensor | None = None,
        global_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qh = root_quat_hist.view(self.H, 8)
        rel = _mat_to_6d(_mm3(_quat_to_mat(qh[:, :4]).transpose(-1, -2), _quat_to_mat(qh[:, 4:])))
        e = self.err(proprio, root_quat_hist, ref_kp, global_loc=global_loc).expand(self.H, -1)
        parts: tuple[torch.Tensor, ...] = (proprio.view(self.H, self.P), rel)
        if hold is not None:
            parts = parts + (hold.view(self.H, 1),)
        parts = parts + (e,)
        return torch.cat(parts, dim=-1).unsqueeze(0)

    def forward(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_kp: torch.Tensor,
        *extra: torch.Tensor,
    ):
        hold: torch.Tensor | None = None
        global_loc: torch.Tensor | None = None
        idx = 0
        if self.grip:
            hold = extra[idx]
            idx += 1
        if self.global_err == "anchor":
            global_loc = extra[idx]
            idx += 1
        o = self.obs(proprio, root_quat_hist, ref_kp, hold=hold, global_loc=global_loc)
        a = self.pi(o, self.goal(ref_kp)).reshape(self.J)
        if not self.grip:
            return a
        return a, self.pi.estimate(o).reshape(-1)


class DeployJoint(nn.Module):
    """DeployJoint ONNX wrapper (PartyMimic DeployBlink generalized to any S0RobotSpec)."""

    def __init__(
        self,
        pi: Policy,
        hist: int,
        K: int,
        J: int,
        err: str = "none",
        kin: TorchKinematics | None = None,
        kp: list[int] | None = None,
        q0: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.pi = pi
        self.H = hist
        self.K = K
        self.J = J
        self.P = 3 * J + 6
        self.err_mode = err
        self.kin = kin
        self.kp = kp
        self.register_buffer("conj", torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float32))
        if err != "none":
            assert q0 is not None
            self.register_buffer("q0", torch.tensor(q0, dtype=torch.float32))

    def kp_err(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_joint_pos: torch.Tensor,
        ref_root: torch.Tensor,
    ) -> torch.Tensor:
        assert self.kin is not None and self.kp is not None
        jp = ref_joint_pos.view(self.K + 2, self.J)[0]
        q = proprio.view(self.H, self.P)[-1, : self.J] + self.q0
        R = _quat_to_mat(root_quat_hist.view(self.H, 8)[-1, :4])
        Rr = _quat_to_mat(ref_root.view(self.K + 2, 7)[0, 3:])
        bp, bR = self.kin.pose(_mm3(_yaw_mat(R).transpose(-1, -2), R), q, self.kp[1:])
        rp, rR = self.kin.pose(_mm3(_yaw_mat(Rr).transpose(-1, -2), Rr), jp, self.kp[1:])
        e_R = _so3_log(_mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[1:].flatten(), e_R[1:].flatten(), e_R[0]))

    def obs(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_joint_pos: torch.Tensor,
        ref_root: torch.Tensor,
    ) -> torch.Tensor:
        qh = root_quat_hist.view(self.H, 8)
        rel = _mat_to_6d(_mm3(_quat_to_mat(qh[:, :4]).transpose(-1, -2), _quat_to_mat(qh[:, 4:])))
        parts: tuple[torch.Tensor, ...] = (proprio.view(self.H, self.P), rel)
        if self.err_mode != "none":
            parts = parts + (self.kp_err(proprio, root_quat_hist, ref_joint_pos, ref_root).expand(self.H, -1),)
        return torch.cat(parts, dim=-1).unsqueeze(0)

    def goal(self, ref_joint_pos: torch.Tensor, ref_root: torch.Tensor) -> torch.Tensor:
        K = self.K
        jp = ref_joint_pos.view(K + 2, self.J)
        rr = ref_root.view(K + 2, 7)
        p, q = rr[:, :3], rr[:, 3:]
        R = _quat_to_mat(q)
        Rf = R[1 : K + 1]
        Rft = Rf.transpose(-1, -2)
        v = (p[2:] - p[:-2]) / (2.0 * CONTROL_DT)
        w = _quat_to_rotvec(_qmul(q[2:], q[:-2] * self.conj)) / (2.0 * CONTROL_DT)
        Ht = _yaw_mat(R[0]).transpose(-1, -2).unsqueeze(0)
        dp = _mv3(Ht, p[1 : K + 1] - p[0:1])
        rot = _mat_to_6d(_mm3(Ht, Rf))
        qd = (jp[2:] - jp[:-2]) / (2.0 * CONTROL_DT)
        return torch.cat((dp, rot, _mv3(Rft, v), _mv3(Rft, w), jp[1 : K + 1], qd * 0.1), dim=-1).reshape(1, -1)

    def forward(
        self,
        proprio: torch.Tensor,
        root_quat_hist: torch.Tensor,
        ref_joint_pos: torch.Tensor,
        ref_root: torch.Tensor,
    ) -> torch.Tensor:
        return self.pi(
            self.obs(proprio, root_quat_hist, ref_joint_pos, ref_root),
            self.goal(ref_joint_pos, ref_root),
        ).reshape(self.J)


# ---------------------------------------------------------------------------
# Checkpoint loading, YAML generation, and ONNXRuntime parity check
# ---------------------------------------------------------------------------
def _parse_widths(val: Any, default: str = "2048,1024,512,256") -> tuple[int, ...]:
    if val is None:
        return tuple(int(x) for x in default.split(","))
    if isinstance(val, (list, tuple)):
        return tuple(int(x) for x in val)
    return tuple(int(x) for x in str(val).split(",") if x.strip())


def load_checkpoint(
    ckpt_path: str | Path,
    *,
    robot_override: str | None = None,
    interface_override: str | None = None,
) -> tuple[Policy, dict[str, Any], S0RobotSpec]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    args = dict(ck.get("args", {}))
    robot_name = robot_override or args.get("robot", "unitree_g1")
    spec = scale_upper_body_pd(
        get_robot_spec(str(robot_name)),
        arm_pd_scale=float(args.get("arm_pd_scale", 1.0)),
        waist_pd_scale=float(args.get("waist_pd_scale", 1.0)),
        distal_wrist_pd_scale=float(args.get("distal_wrist_pd_scale", 1.0)),
    )
    interface = str(interface_override or args.get("interface", "sparse5")).lower()
    if interface not in ("sparse5", "joint"):
        raise ValueError(f"Unsupported interface {interface!r}; expected 'sparse5' or 'joint'")

    J = spec.num_joints
    K = int(args.get("goal_frames", 10))
    H = int(args.get("hist", 10))
    grip_on = bool(args.get("grip", False))
    obs_err_mode = str(args.get("obs_err", "none"))
    global_err_mode = str(args.get("global_err", "none"))
    if global_err_mode not in ("none", "anchor"):
        raise ValueError(f"Unsupported global_err {global_err_mode!r}")
    if global_err_mode == "anchor" and interface != "sparse5":
        raise ValueError("global_err='anchor' requires interface='sparse5'")
    err_dim = (SPARSE5_ERR_DIM if (interface == "sparse5" or obs_err_mode == "kp") else 0) + (
        GLOBAL_ERR_DIM if global_err_mode == "anchor" else 0
    )

    o_dim = 3 * J + 6 + 6 + (1 if grip_on else 0) + err_dim
    g_dim = K * SPARSE5_FRAME_DIM if interface == "sparse5" else K * (15 + 2 * J)

    kw: dict[str, Any] = {}
    if args.get("pi_ref_skip", False) and interface == "joint":
        kw["ref_skip"] = (GOAL_Q_OFFSET, spec.default_joint_pos_list(), spec.action_scale_list())
    if args.get("ref_enc", "mlp") != "mlp":
        kw.update(
            ref_enc=str(args["ref_enc"]),
            goal_frames=K,
            xattn_dim=int(args.get("xattn_dim", 128)),
            xattn_heads=int(args.get("xattn_heads", 4)),
        )
    if err_dim > 0:
        kw["obs_err"] = err_dim
    if args.get("kp_skip", False):
        kw["kp_skip"] = (spec.action_scale_list(), _parse_widths(args.get("kp_hidden", "512,256")))
    if float(args.get("kp_aux", 0.0)) > 0.0:
        kw["kp_aux"] = K * J
    if grip_on:
        kw["grip_est"] = GRIP_EST_DIM

    pi = Policy(
        o_dim,
        g_dim,
        J,
        hist=H,
        z_dim=int(args.get("z_dim", 32)),
        enc_hidden=_parse_widths(args.get("enc_hidden", "2048,1024,512,256")),
        dec_hidden=_parse_widths(args.get("dec_hidden", "2048,1024,512,256")),
        **kw,
    )
    state_dict = ck.get("pi") or ck.get("policy") or ck.get("model_state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {ckpt_path} does not contain 'pi', 'policy', or 'model_state_dict'")
    pi.load_state_dict(state_dict, strict=True)
    args["interface"] = interface
    args["goal_frames"] = K
    args["hist"] = H
    args["grip"] = grip_on
    args["obs_err"] = obs_err_mode
    args["global_err"] = global_err_mode
    return pi.eval(), args, spec


def build_deploy_yaml(
    *,
    out_onnx: Path,
    spec: S0RobotSpec,
    interface: str,
    H: int,
    K: int,
    input_shapes: dict[str, list[int]],
    output_shapes: dict[str, list[int]],
    grip: bool = False,
    global_err: str = "none",
    action_clip: float = 10.0,
    arm_pd_scale: float = 1.0,
    waist_pd_scale: float = 1.0,
    distal_wrist_pd_scale: float = 1.0,
) -> dict[str, Any]:
    import mujoco

    m_mj = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    j_lo: list[float] = []
    j_hi: list[float] = []
    for jn in spec.joint_names:
        jid = mujoco.mj_name2id(m_mj, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise ValueError(f"Joint {jn!r} not found in MJCF {spec.mjcf_path}")
        lo, hi = float(m_mj.jnt_range[jid, 0]), float(m_mj.jnt_range[jid, 1])
        if lo >= hi:
            lo, hi = -3.141593, 3.141593
        j_lo.append(round(lo, 6))
        j_hi.append(round(hi, 6))

    return {
        "robot": spec.name,
        "interface": interface,
        "model_path": out_onnx.name,
        "control_freq_hz": float(spec.sim2real.get("control_freq_hz", 50.0)),
        "history_steps": int(H),
        "future_steps": int(K),
        "joint_names": list(spec.joint_names),
        "hardware_joint_names": list(spec.hardware_joint_names),
        "sparse5_bodies": list(spec.sparse5_bodies),
        "default_joint_pos": [round(float(v), 6) for v in spec.default_joint_pos_list()],
        "action_scale": [round(float(v), 6) for v in spec.action_scale_list()],
        "joint_kp": [round(float(v), 6) for v in spec.kp_list()],
        "joint_kd": [round(float(v), 6) for v in spec.kd_list()],
        "effort_limit": [round(float(v), 6) for v in spec.effort_limit_list()],
        "joint_pos_lower": j_lo,
        "joint_pos_upper": j_hi,
        "action_clip": float(action_clip),
        "grip": bool(grip),
        **({"global_err": str(global_err)} if global_err != "none" else {}),
        **({"arm_pd_scale": float(arm_pd_scale)} if float(arm_pd_scale) != 1.0 else {}),
        **({"waist_pd_scale": float(waist_pd_scale)} if float(waist_pd_scale) != 1.0 else {}),
        **({"distal_wrist_pd_scale": float(distal_wrist_pd_scale)} if float(distal_wrist_pd_scale) != 1.0 else {}),
        "standing_pelvis_z_m": float(spec.morphology.standing_pelvis_z_m),
        "arm_reach_m": float(spec.morphology.arm_reach_m),
        "inputs": input_shapes,
        "outputs": output_shapes,
    }


def _check_onnx_parity(
    onnx_path: Path,
    input_names: list[str],
    output_names: list[str],
    torch_inputs: tuple[torch.Tensor, ...],
    torch_outputs: tuple[torch.Tensor, ...],
    tol: float,
) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {n: x.detach().cpu().numpy().astype(np.float32) for n, x in zip(input_names, torch_inputs)}
    ort_outs = sess.run(output_names, feed)
    max_err = 0.0
    for name, ref_t, got in zip(output_names, torch_outputs, ort_outs):
        ref = ref_t.detach().cpu().numpy().astype(np.float32)
        got_arr = np.asarray(got, dtype=np.float32)
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(got_arr)):
            raise RuntimeError(f"Non-finite output detected during ONNX parity check on {name!r}")
        err = float(np.max(np.abs(ref - got_arr)))
        max_err = max(max_err, err)
        if not np.isfinite(err) or err >= tol:
            raise RuntimeError(
                f"PyTorch vs ONNXRuntime parity check failed on output {name!r}: "
                f"max_abs_err={err:.3e} >= tol={tol:.3e}"
            )
    return max_err


def export_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    robot: str | None = None,
    interface: str | None = None,
    tol: float = 1e-4,
    action_clip: float = 10.0,
) -> dict[str, Any]:
    pi, args, spec = load_checkpoint(ckpt_path, robot_override=robot, interface_override=interface)
    iface = str(args["interface"])
    J = spec.num_joints
    K = int(args["goal_frames"])
    H = int(args["hist"])
    P = 3 * J + 6
    grip_on = bool(args.get("grip", False))
    obs_err_mode = str(args.get("obs_err", "none"))
    global_err_mode = str(args.get("global_err", "none"))
    q0 = spec.default_joint_pos_list()
    kin = TorchKinematics(spec, device="cpu")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix != ".onnx":
        out = out.with_suffix(".onnx")

    g = torch.Generator().manual_seed(0)
    prop = torch.randn(H * P, generator=g) * 0.25
    q_rob = F.normalize(torch.randn(H, 4, generator=g), dim=-1)
    q_ref = F.normalize(torch.randn(H, 4, generator=g), dim=-1)
    rq = torch.cat((q_rob, q_ref), dim=-1).reshape(-1)

    if iface == "sparse5":
        dep: nn.Module = DeploySparse5(
            pi, H, K, J, kin, kin.sparse5_tracked_idx, q0, grip=grip_on, global_err=global_err_mode
        ).eval()
        # Generate physically plausible world keypoint poses (W+1, 6, 7)
        kp_p = torch.randn(K + 1, 6, 3, generator=g) * 0.2
        kp_p[:, :, 2] += spec.morphology.standing_pelvis_z_m
        kp_q = F.normalize(torch.randn(K + 1, 6, 4, generator=g), dim=-1)
        rk = torch.cat((kp_p, kp_q), dim=-1).reshape(-1)
        inputs_list: list[torch.Tensor] = [prop, rq, rk]
        input_names = ["proprio", "root_quat_hist", "ref_kp"]
        output_names = ["action"]
        if grip_on:
            hold = (torch.rand(H, generator=g) < 0.5).float()
            inputs_list.append(hold)
            input_names.append("hold")
            output_names.append("load_est")
        if global_err_mode == "anchor":
            gl = torch.zeros(GLOBAL_LOC_INPUT_DIM, dtype=torch.float32)
            gl[0:3] = kp_p[0, 0] + torch.randn(3, generator=g) * 0.03
            gl[3:6] = torch.randn(3, generator=g) * 0.2
            gl[6] = float(torch.randn((), generator=g).item()) * 0.05
            gl[7] = 1.0
            gl[8] = 0.25
            inputs_list.append(gl)
            input_names.append("global_loc")
        inputs: tuple[torch.Tensor, ...] = tuple(inputs_list)
    else:
        dep = DeployJoint(
            pi,
            H,
            K,
            J,
            err=obs_err_mode,
            kin=kin if obs_err_mode != "none" else None,
            kp=kin.sparse5_tracked_idx if obs_err_mode != "none" else None,
            q0=q0 if obs_err_mode != "none" else None,
        ).eval()
        ref_jp = torch.randn((K + 2) * J, generator=g) * 0.25
        rr_p = torch.randn(K + 2, 3, generator=g) * 0.1
        rr_p[:, 2] += spec.morphology.standing_pelvis_z_m
        rr_q = F.normalize(torch.randn(K + 2, 4, generator=g), dim=-1)
        ref_root = torch.cat((rr_p, rr_q), dim=-1).reshape(-1)
        inputs = (prop, rq, ref_jp, ref_root)
        input_names = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root"]
        output_names = ["action"]

    with torch.no_grad():
        torch.onnx.export(
            dep,
            inputs,
            str(out),
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )
        raw_res = dep(*inputs)
        torch_outputs = raw_res if isinstance(raw_res, tuple) else (raw_res,)

    max_abs_err = _check_onnx_parity(out, input_names, output_names, inputs, torch_outputs, tol=tol)

    # Save numerical verification snapshot (.check.npz)
    check_path = out.with_suffix(".check.npz")
    npz_data = {n: x.detach().cpu().numpy().astype(np.float32) for n, x in zip(input_names, inputs)}
    npz_data.update({n: x.detach().cpu().numpy().astype(np.float32) for n, x in zip(output_names, torch_outputs)})
    np.savez(check_path, **npz_data)

    # Save self-contained deployment YAML (.yaml)
    yaml_path = out.with_suffix(".yaml")
    in_shapes = {n: list(x.shape) for n, x in zip(input_names, inputs)}
    out_shapes = {n: list(x.shape) for n, x in zip(output_names, torch_outputs)}
    cfg = build_deploy_yaml(
        out_onnx=out,
        spec=spec,
        interface=iface,
        H=H,
        K=K,
        input_shapes=in_shapes,
        output_shapes=out_shapes,
        grip=grip_on,
        global_err=global_err_mode,
        action_clip=action_clip,
        arm_pd_scale=float(args.get("arm_pd_scale", 1.0)),
        waist_pd_scale=float(args.get("waist_pd_scale", 1.0)),
        distal_wrist_pd_scale=float(args.get("distal_wrist_pd_scale", 1.0)),
    )
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    return {
        "onnx": str(out),
        "yaml": str(yaml_path),
        "check_npz": str(check_path),
        "robot": spec.name,
        "interface": iface,
        "num_joints": J,
        "history_steps": H,
        "future_steps": K,
        "inputs": in_shapes,
        "outputs": out_shapes,
        "onnx_max_abs_err": max_abs_err,
        "parity_ok": max_abs_err < tol,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export s0_train / PartyMimic checkpoint to ONNX + YAML + check.npz")
    parser.add_argument("ckpt_pos", nargs="?", type=Path, default=None, help="Path to trained checkpoint (.pt)")
    parser.add_argument("out_pos", nargs="?", type=Path, default=None, help="Output ONNX path (e.g. deploy/policy.onnx)")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--out", type=Path, default=None, help="Output ONNX path (e.g. deploy/policy.onnx)")
    parser.add_argument("--robot", type=str, default=None, help="Robot name/alias override (from s0_assets)")
    parser.add_argument(
        "--interface",
        type=str,
        choices=("auto", "sparse5", "joint"),
        default="auto",
        help="Deployment interface ('auto' reads checkpoint args)",
    )
    parser.add_argument("--tol", type=float, default=1e-4, help="Max allowed PyTorch vs ONNXRuntime abs error")
    parser.add_argument("--action-clip", type=float, default=10.0, help="Action clip recorded in deploy YAML")
    args = parser.parse_args(argv)

    ckpt = args.ckpt or args.ckpt_pos
    out = args.out or args.out_pos
    if ckpt is None or out is None:
        parser.error("both ckpt and out are required (either positional `ckpt out` or `--ckpt ... --out ...`)")

    summary = export_checkpoint(
        ckpt,
        out,
        robot=args.robot,
        interface=None if args.interface == "auto" else args.interface,
        tol=args.tol,
        action_clip=args.action_clip,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
