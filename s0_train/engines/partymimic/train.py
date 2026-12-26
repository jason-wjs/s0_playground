"""PartyMimic training: collect -> fit the world model -> BPTT policy + critic update (SuperMimic, Algorithm A.1), with
the defaults set to the PartyMimic recipe (README, "Recipe")."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
import time

T_PROC_START = time.time()

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ON = argparse.BooleanOptionalAction

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1mj", help="robot package under partymimic/ (g1mj, rp1, g1)")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--motion_manifest", "--motion-manifest", dest="motion_manifest", type=str, default=None,
                    help="JSON motion manifest or split file (alternative to --motion_dir)")
parser.add_argument("--motion_cache", "--motion-cache", dest="motion_cache", type=str, default=None,
                    help="optional binary motion cache directory for fast startup on large libraries")
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None, help="last.pt of a run to continue")
parser.add_argument("--init", type=str, default=None,
                    help="last.pt whose world model, policy and critic start this run (fine-tuning, e.g. on a few clips); "
                         "optimizers, learning-rate control and reset statistics start fresh")
parser.add_argument("--init_reset_wm", action="store_true",
                    help="with --init, load only policy and normalizers from last.pt or ckpt_*.pt")
parser.add_argument("--init_wm_critic", action="store_true",
                    help="with --init, load WM, critic, kp2q and input normalizers from last.pt while initializing a new policy (e.g. --ref_enc xattn)")
parser.add_argument("--collect_graph", action=ON, default=True, help="capture collection as a CUDA graph")
parser.add_argument("--aux_dr", action="store_true", help="randomize auxiliary neck motion independently of the policy")
parser.add_argument("--iterations", type=int, default=12000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--ckpt_minutes", type=float, default=0.0, help="also checkpoint every n minutes of training wall-clock (full state: last.pt, for --resume)")
parser.add_argument("--max_hours", type=float, default=None, help="stop after this much training wall-clock")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--pipeline", action=ON, default=False,
                    help="two GPUs: collection and the world model on cuda:0, the policy and critic update on cuda:1, "
                         "side by side; the policy update reads the replay buffer and world model of the previous iteration")
# ---- simulator, replay, imagination ----
parser.add_argument("--max_episode_steps", type=int, default=500, help="training episode timeout in control steps")
parser.add_argument("--dual_ref", action="store_true", help="use optional r_task_sparse5 for actor and task rewards")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--interface", type=str, default="joint", choices=("joint", "sparse5"),
                    help="reference interface of the policy (motion.INTERFACES): joint = root motion + joint positions / "
                         "velocities per goal frame; sparse5 = pelvis / head / wrist / ankle poses per goal frame and an "
                         "explicit keypoint-error block for the decoder, with --kp_skip and --kp_aux on by default")
parser.add_argument("--obs_err", type=str, default="none", choices=("none", "kp"),
                    help="joint interface: kp = sparse5's wrist / ankle / head error block against the current reference "
                         "frame as a decoder input (newest step only, as sparse5's); computed from the deployed inputs")
parser.add_argument("--global_err", type=str, default="none", choices=("none", "anchor"),
                    help="sparse5 interface: anchor = append 20-dim Anchor-style global root/velocity/4-limb error + "
                         "localization validity & age directly to the decoder input (encoder stays reference-only)")
parser.add_argument("--temporal_loc", action="store_true",
                    help="G1+ simulated localization packets and stance fusion in collection and imagination. "
                         "Replaces fixed loc_bias_* with the runtime noise profiles.")
parser.add_argument("--registered_origin_xy", action="store_true",
                    help="Temporal localization ablation with simulator-known initial XY registration. "
                         "Training only. Leaves the physical reset and deployed interface unchanged.")
parser.add_argument("--loc_fake_drift_prob", type=float, default=0.0,
                    help="With --temporal_loc, probability of slow 10-18mm fake-drift ramp episodes to teach stance drift rejection.")
parser.add_argument("--align_reset_xy", action="store_true",
                    help="Start the pelvis at command XY on flat ground. Keep all non-XY reset perturbations "
                         "and subsequent disturbances. Used for matched localization ablations.")
parser.add_argument("--loc_drop_prob", type=float, default=0.15,
                    help="--global_err anchor: per-episode / per-rollout localization dropout probability (Re-locate mode)")
parser.add_argument("--loc_bias_xy", type=float, default=0.012,
                    help="--global_err anchor: uniform half-width of correlated XY localization bias (m)")
parser.add_argument("--loc_bias_z", type=float, default=0.004,
                    help="--global_err anchor: uniform half-width of correlated Z localization bias (m)")
parser.add_argument("--loc_bias_yaw", type=float, default=0.012,
                    help="--global_err anchor: uniform half-width of correlated yaw localization bias (rad)")
parser.add_argument("--wrist_kernel", type=float, default=0.5,
                    help="weight of an extra wrist position kernel in the tracking reward (0 = off)")
parser.add_argument("--wrist_std_mult", type=float, default=0.5,
                    help="--wrist_kernel: its std as this x the body position std (after --std_scale)")
parser.add_argument("--wrist_std", type=float, default=0.05,
                    help="--wrist_kernel: absolute std (m), independent of --std_scale (0 = --wrist_std_mult)")
parser.add_argument("--wrist_frame", choices=["world", "pelvis"], default="pelvis",
                    help="wrist kernels: world = against the root-re-anchored reference (leg / root errors count), "
                         "pelvis = wrist poses in the robot's / reference's own pelvis frame")
parser.add_argument("--wrist_ori_kernel", type=float, default=0.5,
                    help="weight of a wrist orientation kernel in the tracking reward (0 = off)")
parser.add_argument("--wrist_ori_std", type=float, default=0.3, help="--wrist_ori_kernel: its std (rad)")
parser.add_argument("--rate_ref", type=float, default=0.0,
                    help="penalty weight of the leg setpoint change beyond the reference's (RewardCfg.w_rate_ref; 0 = off)")
parser.add_argument("--foot_stance", type=float, default=0.0,
                    help="weight of the bounded foot rocking / slip reward in reference stance (RewardCfg.w_foot; 0 = off)")
parser.add_argument("--contact_floor", action="store_true",
                    help="contact reward: simulated contact against the clip's foot floor, not the fixed 4.5 cm")
parser.add_argument("--wrist_payload", type=float, default=None,
                    help="hidden payload randomization: up to this many kg at each wrist, once per env (None = robot.yaml morphology default, 0 = off)")
parser.add_argument("--payload_p0", type=float, default=0.25, help="--wrist_payload: share of envs without payload")
parser.add_argument("--wrist_force", type=float, default=0.,
                    help="Training-only time-varying wrist pulls, maximum N per wrist (0 disables)")
parser.add_argument("--wrist_payload_offset", type=float, default=0.0,
                    help="--wrist_payload: distal +X COM offset (m) in wrist frame for mounted-hand/object Steiner inertia DR (0 = legacy point mass)")
parser.add_argument("--w_action_rate", type=float, default=-0.1,
                    help="action-rate smoothness penalty weight (<= 0; RewardCfg.w_action_rate default -0.1)")
parser.add_argument("--dr_kp", type=str, default="", help="lo,hi: per-joint PD stiffness scale, once per env ('' = off)")
parser.add_argument("--dr_kd", type=str, default="", help="lo,hi: per-joint PD damping scale (with --dr_kp; '' = as --dr_kp)")
parser.add_argument("--arm_pd_scale", type=float, default=1.0,
                    help="nominal software PD (kp, kd) multiplier on shoulder/elbow/wrist_roll actuators (1.0 = robot.yaml default)")
parser.add_argument("--waist_pd_scale", type=float, default=1.0,
                    help="nominal software PD (kp, kd) multiplier on waist_roll/waist_pitch actuators (1.0 = robot.yaml default)")
parser.add_argument("--distal_wrist_pd_scale", type=float, default=1.0,
                    help="nominal software PD (kp, kd) multiplier on wrist pitch/yaw only (1.0 = robot.yaml default)")
parser.add_argument("--dr_solref", type=str, default="0.01,0.03", help="lo,hi: contact solref time constant of the robot geoms, once per env ('' = off)")
parser.add_argument("--dr_dampratio", type=str, default="1,1", help="lo,hi: its damping ratio (with --dr_solref)")
parser.add_argument("--dr_armature", type=str, default="0.8,1.2", help="lo,hi: per-joint rotor armature scale, once per env ('' = off)")
parser.add_argument("--dr_damping", type=str, default="0.8,1.2", help="lo,hi: per-joint passive damping scale, once per env ('' = off)")
parser.add_argument("--dr_torsion", type=str, default="auto",
                    help="lo,hi: torsional friction (m) of the feet, once per env ('' = the MJCF's; auto = 0.002,0.02 "
                         "on RP1, whose MJCF gives the feet 0.2, off on G1, whose foot contacts have no torsion)")
parser.add_argument("--kp_skip", action=ON, default=None,
                    help="sparse5 (default on): reference-action skip on an estimated reference, a = kp2q(goal) / alpha + dec(...), "
                         "kp2q an MLP from the goal to q_ref(f+1) - q0 fit to the motion library before training, frozen")
parser.add_argument("--kp_hidden", type=str, default="1024,1024,512", help="--kp_skip: hidden widths of kp2q")
parser.add_argument("--kp_steps", type=int, default=20000, help="--kp_skip: Adam steps (batch 8192) of the kp2q fit")
parser.add_argument("--kp_aux", type=float, default=None,
                    help="sparse5 (default 1.0): weight of an auxiliary loss on the policy, a linear head on the reference latent "
                         "predicting the goal frames' joint positions (rad, mean squared error)")
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.0)
parser.add_argument("--act_lag", type=str, default="1,4",
                    help="min,max command lag in physics substeps (5 ms), drawn per control step and env in training "
                         "(0,0 = off); without it the policy amplifies the latency of a topic-based deployment stack")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
# ---- reward and resets ----
parser.add_argument("--std_scale", type=float, default=0.35,
                    help="training reward only: scale of the body / root position and orientation kernel widths "
                         "(evaluation keeps SuperMimic's reward)")
parser.add_argument("--contact_reward", type=float, default=0.25,
                    help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
parser.add_argument("--fail_reset", type=float, default=0.3,
                    help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
parser.add_argument("--div_k", type=int, default=24,
                    help="reset sampling: the uniform share by motion diversity, k-means clusters of the bins' motion "
                         "features with mass ~ (bins in the cluster)^--div_tau (0 = by duration)")
parser.add_argument("--div_tau", type=float, default=0.0)
parser.add_argument("--paired_reset", help="diagnostic NPZ of div_p, div_k, div_tau and manifest_sha256; "
                    "reuses the diversity floor and double precision inverse CDF, keeping adaptive resets")
parser.add_argument("--synth_ratio", type=float, default=0.0,
                    help="explicit Stage-2 dual-pool reset share reserved for agent_synth clips (0 = off, e.g. 0.25)")
parser.add_argument("--resume_mix", type=float, default=0.0,
                    help="fraction of synth resets mixed from uniform rb_crouch_hold_resume bins")
parser.add_argument("--rd_mix", type=float, default=0.0,
                    help="fraction of synth resets mixed from Route D WBP-matched (_rd_) bins with early-hold bias")
# ---- adaptive clip allocation (off by default)
parser.add_argument("--reset_alloc", type=str, default="none", choices=("none", "lp", "sgs"),
                    help="lp: a share --alloc_lambda of the reset distribution follows the cluster allocation of spot.Cover "
                         "(the deficit of each motion cluster x its --motion_prior score); "
                         "sgs: Cluster-SGS (Success-Guided Sampling, arXiv:2610.12465) Beta-frontier cluster allocation")
parser.add_argument("--start_alloc", type=str, default="none", choices=("none", "lp", "sgs"),
                    help="lp/sgs: imagination starts re-weighted to the reset shares (target share / data share per group)")
parser.add_argument("--alloc_lambda", type=float, default=0.5)
parser.add_argument("--alloc_last", type=int, default=0, choices=(0, 1),
                    help="1: the adaptive share is mixed in after the release distribution and --fail_reset instead of "
                         "replacing its return-prioritized part")
parser.add_argument("--alloc_seg", type=int, default=16, help="allocation groups: clip segments of at most this many bins")
parser.add_argument("--motion_prior", type=str, default="",
                    help="per-clip motion features (tools/motion_prior.py): feasibility and root angular speed of each clip")
parser.add_argument("--cover_clusters", type=int, default=128, help="k-means clusters of the clips (allocation units)")
parser.add_argument("--cover_m", type=int, default=8, help="clusters sharing the adaptive share")
parser.add_argument("--cover_cap", type=float, default=0.2, help="cap per cluster, share of the adaptive part")
parser.add_argument("--cover_maint", type=float, default=0.5, help="kept share, times the decaying peak share")
parser.add_argument("--cover_decay", type=float, default=0.995, help="peak share decay per period (250 iterations)")
parser.add_argument("--cover_win", type=int, default=3000,
                    help="a cluster that held share this many iterations without beating the library's progress loses it")
parser.add_argument("--cover_start", type=int, default=0, help="first allocation")
parser.add_argument("--cover_prior", type=int, default=1, choices=(0, 1),
                    help="1 = feasible x angular-speed score of --motion_prior, 0 = feasible only")
parser.add_argument("--sgs_target", type=float, default=0.66, help="Cluster-SGS target competence (Beta-frontier mode)")
parser.add_argument("--sgs_kappa", type=float, default=2.0, help="Cluster-SGS Beta-frontier concentration")
parser.add_argument("--sgs_temp", type=float, default=1.0, help="Cluster-SGS softmax temperature")
parser.add_argument("--sgs_eps", type=float, default=0.05, help="Cluster-SGS boundary smoothing floor")
parser.add_argument("--sgs_cap", type=float, default=0.15, help="Cluster-SGS max sampling share per cluster")
parser.add_argument("--sgs_period", type=int, default=100, help="Cluster-SGS update period (iterations)")
# ---- long-training stability (all off by default)
parser.add_argument("--v_clip", type=float, default=10.0,
                    help="clip of the critic's value to [-c, c] wherever it is used (bootstrap, GAE targets, critic loss, "
                         "SIL baseline): no gradient beyond the largest return; 0 = off (the largest return is 0.1 / (1 - gamma) = 10)")
parser.add_argument("--v_clip_raw", action=ON, default=True,
                    help="with --v_clip, as official SuperMimic: the GAE targets are computed from the unclipped value "
                         "and then clipped, and the critic loss is on the unclipped output, so an output beyond the "
                         "clip is still pulled back (the bootstrap and the other uses stay clipped)")
parser.add_argument("--wm_guard", type=float, default=5.0,
                    help="skip a world-model update whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--v_guard", type=float, default=5.0,
                    help="skip a critic minibatch step whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--ckpt_at", type=str, default="",
                    help="comma-separated iterations with an extra policy checkpoint (evaluation along a long run)")
parser.add_argument("--ref_enc", type=str, default="mlp", choices=("mlp", "xattn"),
                    help="motion encoder: mlp = enc(goal); xattn = dynamics-conditioned cross-attention, a causal "
                         "Transformer over the observation history queries the goal frames (RGMT)")
parser.add_argument("--xattn_dim", type=int, default=128)
parser.add_argument("--xattn_heads", type=int, default=4)
# ---- world model ----
parser.add_argument("--wm_hidden", type=str, default="1024,1024,1024", help="world-model MLP widths")
parser.add_argument("--wm_structured", action=ON, default=True,
                    help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
parser.add_argument("--wm_mirror", type=float, default=0.5,
                    help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=5)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--wm_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="world-model optimizer: muon = Muon on the hidden weight matrices of the MLP, Adam elsewhere")
parser.add_argument("--wm_only_iters", type=int, default=0, help="world-model-only iterations at the start")
# ---- policy ----
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--pi_ref_skip", action=ON, default=True,
                    help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
parser.add_argument("--pi_batch", type=int, default=2048)
parser.add_argument("--pi_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="policy optimizer: muon = Muon (Jordan et al. 2024) on the weight matrices of the encoder and "
                         "decoder at Adam's update RMS (same lr), Adam on vectors")
parser.add_argument("--pi_muon_io", action=ON, default=True,
                    help="--pi_opt muon on the first and last Linear of the policy MLPs too (else Adam there)")
parser.add_argument("--muon_wd", type=float, default=0.1,
                    help="decoupled weight decay on Muon groups (torch.optim.Muon default; 0 disables)")
parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy")
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
parser.add_argument("--pi_ema", type=float, default=0.995,
                    help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")
parser.add_argument("--sil", type=float, default=1.0,
                    help="weight of self-imitation at the imagination starts: regress the policy action onto the "
                         "recorded (noisy) action where its recorded return G exceeds V(s_0), weighted by the advantage "
                         "(0 = off)")
parser.add_argument("--sil_wmax", type=float, default=5.0, help="--sil: cap of the advantage weight (mean |A| units)")
# ---- critic ----
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--v_gcons", type=float, default=0.5,
                    help="critic: weight of the value-gradient consistency loss, grad_s V(S_k) fit to the BPTT gradient of "
                         "the imagined return from S_k (k = 1..H-1, per-coordinate one-step-change scales; 0 = off)")
parser.add_argument("--gc_den_floor", type=float, default=0.0,
                    help="--v_gcons: after --gc_den_ref_it, floor of the relative error's denominator (the mean squared "
                         "target gradient) at this fraction of its average before (0 = off): once the policy has converged "
                         "the targets shrink and the relative error weighs their noise ever more")
parser.add_argument("--gc_den_ref_it", type=int, default=12000,
                    help="--gc_den_floor: iterations over which the reference denominator is averaged (then frozen)")
parser.add_argument("--v_gcons_n", type=int, default=4096, help="--v_gcons: states per critic minibatch")
parser.add_argument("--v_gcons_epochs", type=int, default=1, help="--v_gcons: in the minibatches of the first this many epochs")
# ---- learning rates ----
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--lr_decay_iters", type=int, default=250_000, help="cosine decay of every learning rate")
parser.add_argument("--pi_lr_mult", type=float, default=4.0,
                    help="policy learning rate = --lr x this (world model and critic keep --lr)")
parser.add_argument("--lr_decay_ret", type=float, default=0.75,
                    help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                         "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
parser.add_argument("--lr_decay_len", type=int, default=300)
parser.add_argument("--lr_decay_by", type=int, default=1400,
                    help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                         "has not reached --lr_decay_ret (0 = no deadline)")
parser.add_argument("--terrain", action="store_true",
                    help="static box terrain of the clips (<motion_dir>/terrain.json, partymimic.terrain): placed in the "
                         "simulator, seen by the world model and critic as a height scan (not by the policy); built by "
                         "partymimic.terrain_infer when missing, which also moves the clips failing its check out of the library")
parser.add_argument("--terrain_soft", type=float, default=0.0,
                    help="edge width (m) of the boxes in the height scan (sigmoid edges: gradients of the scan in x, y "
                         "and heading through the world model); 0: hard edges. Contacts and rewards use the hard boxes")
parser.add_argument("--grip", action="store_true",
                    help="virtual squeeze-held object between the hands (partymimic.grip): hold flag in the observation, "
                         "object in xi, slip / drop rewards in the simulator and imagination, load estimator in the policy")
parser.add_argument("--grip_share", type=float, default=0.4, help="--grip: share of the episodes in which holds start")
parser.add_argument("--grip_p_on", type=float, default=0.1, help="--grip: hold start probability per step at eligible frames")
parser.add_argument("--grip_seed", type=float, default=0.3,
                    help="--grip: share of the resets moved just before a random eligible frame (in hold mode)")
parser.add_argument("--grip_mass", type=str, default="0.2,6.0", help="--grip: object mass range (kg)")
parser.add_argument("--grip_mu", type=str, default="0.4,1.0", help="--grip: palm friction range")
parser.add_argument("--grip_need_mu", type=float, default=0.5,
                    help="--grip: squeeze targets for a friction of at most this (0: the true one)")
parser.add_argument("--grip_w", type=str, default="3,1,2,0.5,1,1",
                    help="--grip: reward weights of slip speed, slide, drop, over-squeeze, palm gap, short squeeze "
                         "(grip.GripCfg)")
parser.add_argument("--grip_est", type=float, default=1.0, help="--grip: weight of the load estimator's regression loss")
# ---- SparseToBody Sec. III-A Stage-2 Agentic-Editing Post-Training & Future-Pad ----
parser.add_argument("--w_body_scale", type=float, default=1.0, help="Stage-2 scale on full-body tracking kernels")
parser.add_argument("--w_root_pos", type=float, default=0.5, help="Weight on root position tracking kernel")
parser.add_argument("--root_pos_std", type=float, default=0.3, help="Base root position kernel std before --std_scale (m)")
parser.add_argument("--w_root_xy_scale", type=float, default=1.0, help="Stage-2 scale on horizontal pelvis error")
parser.add_argument("--w_root_xy_fine", type=float, default=0.0, help="Unanchored fine horizontal pelvis kernel weight")
parser.add_argument("--root_fine_xyz", action="store_true", help="Include commanded height in the fine pelvis kernel")
parser.add_argument("--root_window", action="store_true",
                    help="Use 1 s horizontal command displacement for the fine pelvis reward (50 Hz)")
parser.add_argument("--root_xy_fine_std", type=float, default=0.05, help="Unanchored fine horizontal pelvis kernel std (m)")
parser.add_argument("--w_root_yaw_fine", type=float, default=0.0, help="Unanchored fine world root yaw kernel weight")
parser.add_argument("--root_yaw_fine_std", type=float, default=0.05, help="Unanchored fine world root yaw kernel std (rad)")
parser.add_argument("--w_root_ori_fine", type=float, default=0.0, help="Fine 3D root orientation (roll+pitch+yaw) kernel weight")
parser.add_argument("--root_ori_fine_std", type=float, default=0.08, help="Fine 3D root orientation kernel std (rad)")
parser.add_argument("--w_stop_boost", type=float, default=0.0, help="Quiet-reference multiplier boost on fine world root/wrist kernels")
parser.add_argument("--w_wrist_world", type=float, default=0.0, help="Unanchored world-frame wrist position kernel weight")
parser.add_argument("--wrist_world_std", type=float, default=0.035, help="Unanchored world-frame wrist position kernel std (m)")
parser.add_argument("--w_ankle", type=float, default=0.0, help="Stage-2 fine ankle position kernel weight")
parser.add_argument("--ankle_std", type=float, default=0.04, help="Stage-2 ankle position kernel std (m)")
parser.add_argument("--w_ankle_ori", type=float, default=0.0, help="Stage-2 fine ankle orientation kernel weight")
parser.add_argument("--ankle_ori_std", type=float, default=0.25, help="Stage-2 ankle orientation kernel std (rad)")
parser.add_argument("--w_torso_ori", type=float, default=0.0, help="Stage-2 fine torso orientation kernel weight (0 = off)")
parser.add_argument("--torso_ori_std", type=float, default=0.20, help="Stage-2 torso orientation kernel std (rad)")
parser.add_argument("--w_foot_slip", type=float, default=0.0, help="Stage-2 stance-foot anti-slip penalty weight")
parser.add_argument("--w_support_margin", type=float, default=0.,
                    help="Quiet double-support cost on insufficient nominal COM clearance")
parser.add_argument("--w_sole_level", type=float, default=0.,
                    help="Bounded foot tilt cost on fixed flat support in G1+ dual-reference training")
parser.add_argument("--w_stance_brake", type=float, default=0.0,
                    help="Bounded stance-foot XY cost near stationary targets (requires v3/v4 stillness)")
parser.add_argument("--w_stillness", type=float, default=0.0, help="Stage-2 tracking-gated stillness damping weight")
parser.add_argument("--stillness_mode", choices=("legacy", "v2", "v3", "v4"), default="legacy")
parser.add_argument("--stillness_floor", type=float, default=0.20)
parser.add_argument("--stillness_world_w", type=float, default=0.5)
parser.add_argument("--stillness_gate_m", type=float, default=0.04, help="Stage-2 stillness damping gate std (m)")
parser.add_argument("--stillness_root_gate_m", type=float, default=0.04, help="v3 pelvis XY arrival gate std (m)")
parser.add_argument("--cancel_preview", help="Counterfactual pre-interrupt plans for Route D training clips")
parser.add_argument("--cancel_onset_reset", action="store_true",
                    help="draw half of each hidden V5 clip's Route D resets from its first second")
parser.add_argument("--future_pad_prob", type=float, default=0.0, help="Training-time future repeat-pad prob")
parser.add_argument("--kp_perturb_pos", type=float, default=0.0, help="Stage-2 online keypoint pos perturb std (m)")
parser.add_argument("--kp_perturb_ori", type=float, default=0.0, help="Stage-2 online keypoint ori perturb std (rad)")
parser.add_argument("--clean_ankle_targets", choices=("none", "position", "orientation", "both"), default="none",
                    help="Disable selected ankle target edits in imagined Sparse5 rollouts only")
parser.add_argument("--anchor_only", choices=("root", "pose", "motion"),
                    help="start from the deployed policy and fit only Anchor measurement columns")
parser.add_argument("--consistent_kp_edits", action="store_true",
                    help="Use the imagined goal edits for current and historical Anchor errors, too")
parser.add_argument("--stance_zero_vxy", action="store_true",
                    help="Train half of episodes with a causal zero-XY-velocity prior at quiet stance")
parser.add_argument("--foot_drift_aux", type=float, default=0.,
                    help="Actor penalty on 1s+ stationary ankle displacement in imagined rollouts")
args = parser.parse_args()
if not 0 <= args.foot_drift_aux < float("inf"):
    parser.error("--foot_drift_aux must be finite and nonnegative")
if args.stance_zero_vxy or args.foot_drift_aux:
    if not (args.temporal_loc and args.dual_ref and args.interface == "sparse5" and args.contact_floor):
        parser.error("stance training requires --temporal_loc --dual_ref --interface sparse5 --contact_floor")
    if args.foot_drift_aux and (args.buffer_steps < 50 or args.root_window or args.terrain):
        parser.error("--foot_drift_aux requires flat terrain, 50+ replay rows and absolute root goals")
if args.anchor_only and (args.global_err != "anchor" or args.grip or args.pi_opt != "adam" or args.pipeline
                         or args.init_reset_wm or not (args.init or args.resume)):
    parser.error("--anchor_only requires --init or matching --resume, --global_err anchor --pi_opt adam "
                 "--no-pipeline, without --grip or --init_reset_wm")
if args.anchor_only and (args.loc_drop_prob == 1 or not 0 <= args.pi_ema < 1):
    parser.error("--anchor_only requires --loc_drop_prob < 1 and --pi_ema in [0, 1)")
if args.root_fine_xyz and not args.w_root_xy_fine > 0:
    parser.error("--root_fine_xyz requires a positive --w_root_xy_fine")
if args.temporal_loc and (args.global_err != "anchor" or args.robot != "unitree_g1_plus"
                          or args.pipeline or args.sil != 0):
    parser.error("--temporal_loc requires G1+, --global_err anchor, --no-pipeline and --sil 0")
if args.registered_origin_xy and (not args.temporal_loc or args.align_reset_xy):
    parser.error("--registered_origin_xy requires --temporal_loc and excludes --align_reset_xy")
if not (0.0 <= args.loc_fake_drift_prob <= 0.8):
    parser.error("--loc_fake_drift_prob must be in [0, 0.8]")
if args.loc_fake_drift_prob > 0.0 and not args.temporal_loc:
    parser.error("--loc_fake_drift_prob requires --temporal_loc")
if args.loc_fake_drift_prob > 0.0 and (args.loc_drop_prob + args.loc_fake_drift_prob >= 1.0):
    parser.error("--loc_drop_prob + --loc_fake_drift_prob must be < 1.0")
if args.init_wm_critic and (not args.init or args.init_reset_wm or args.anchor_only):
    parser.error("--init_wm_critic requires --init without --init_reset_wm or --anchor_only")
if args.align_reset_xy and (args.global_err != "anchor" or args.robot != "unitree_g1_plus"
                            or args.terrain or args.grip):
    parser.error("--align_reset_xy requires G1+ with --global_err anchor, no terrain or grip")
if args.root_window and (args.w_root_xy_fine <= 0 or args.horizon >= 50 or args.buffer_steps < 50
                         or args.pipeline or args.sil != 0):
    parser.error("--root_window requires a positive fine kernel, horizon <50, buffer >=50, --no-pipeline and --sil 0")
if (args.resume_mix or args.rd_mix) and args.grip and args.grip_seed > 0:
    parser.error("--resume_mix/--rd_mix requires --grip_seed 0 when --grip could overwrite sampled reset frames")
if args.cancel_onset_reset and not (args.cancel_preview and args.rd_mix > 0 and args.synth_ratio > 0):
    parser.error("--cancel_onset_reset requires --cancel_preview and positive --rd_mix and --synth_ratio")
if args.clean_ankle_targets != "none":
    if not (args.interface == "sparse5" and args.consistent_kp_edits and args.dual_ref):
        parser.error("--clean_ankle_targets requires --interface sparse5 --consistent_kp_edits --dual_ref")
    for component, std in (("position", args.kp_perturb_pos), ("orientation", args.kp_perturb_ori)):
        if args.clean_ankle_targets in (component, "both") and not 0.0 < std < float("inf"):
            parser.error(f"--clean_ankle_targets requires finite positive {component} perturbation")
if args.consistent_kp_edits and (args.global_err != "anchor" or args.sil != 0):
    parser.error("--consistent_kp_edits requires --global_err anchor --sil 0 (recorded actions are unedited)")
if args.max_episode_steps < 1:
    parser.error("--max_episode_steps must be positive")
if args.global_err != "none" and args.interface != "sparse5":
    parser.error("--global_err anchor requires --interface sparse5")
if not (0.0 <= args.loc_drop_prob <= 1.0):
    parser.error("--loc_drop_prob must be in [0, 1]")
for name in ("root_pos_std", "root_xy_fine_std", "root_yaw_fine_std", "root_ori_fine_std", "wrist_world_std",
             "stillness_gate_m", "stillness_root_gate_m", "arm_pd_scale", "waist_pd_scale", "distal_wrist_pd_scale"):
    value = getattr(args, name)
    if not math.isfinite(value) or value <= 0.0:
        parser.error(f"--{name} must be finite and positive")
for name in ("w_root_xy_fine", "w_root_yaw_fine", "w_root_ori_fine", "w_stop_boost", "w_wrist_world", "w_stance_brake", "w_sole_level", "w_support_margin", "loc_bias_xy", "loc_bias_z", "loc_bias_yaw"):
    value = getattr(args, name)
    if not math.isfinite(value) or value < 0.0:
        parser.error(f"--{name} must be finite and nonnegative")
if not math.isfinite(args.w_torso_ori) or args.w_torso_ori < 0.0:
    parser.error("--w_torso_ori must be finite and nonnegative")
if args.w_torso_ori > 0.0 and args.interface != "sparse5" and args.obs_err != "kp":
    parser.error("--w_torso_ori > 0 requires --interface sparse5 or --obs_err kp (keypoint indices)")
if not math.isfinite(args.torso_ori_std) or args.torso_ori_std <= 0.0:
    parser.error("--torso_ori_std must be finite and positive")
if not math.isfinite(args.w_root_pos) or args.w_root_pos < 0.0:
    parser.error("--w_root_pos must be finite and nonnegative")
if args.w_support_margin and not (args.robot == "unitree_g1_plus" and args.temporal_loc and args.contact_floor
                                  and args.dual_ref and args.interface == "sparse5" and not args.terrain
                                  and not args.root_window and not args.pipeline):
    parser.error("--w_support_margin requires flat G1+ temporal localization, dual sparse5, contact_floor and absolute goals")
if args.w_sole_level and (args.robot != "unitree_g1_plus" or args.terrain or args.root_window
                          or args.interface != "sparse5" or not args.dual_ref):
    parser.error("--w_sole_level requires G1+ flat dual-reference sparse5 with absolute root goals")
if args.w_stance_brake > 0 and (
    args.stillness_mode not in ("v3", "v4") or not math.isfinite(args.w_stillness) or args.w_stillness <= 0
):
    parser.error("--w_stance_brake requires --stillness_mode v3/v4 and finite positive --w_stillness")
if args.stillness_mode in ("v2", "v3", "v4"):
    if not 0 <= args.stillness_floor <= 1:
        parser.error("--stillness_floor must be in [0, 1]")
    if not math.isfinite(args.stillness_world_w) or args.stillness_world_w < 0:
        parser.error("--stillness_world_w must be finite and nonnegative")
if not math.isfinite(args.w_action_rate) or args.w_action_rate > 0.0:
    parser.error(f"--w_action_rate must be finite and <= 0, got {args.w_action_rate}")
if not math.isfinite(args.wrist_payload_offset) or args.wrist_payload_offset < 0.0:
    parser.error(f"--wrist_payload_offset must be finite and >= 0, got {args.wrist_payload_offset}")
if not 0. <= args.wrist_force <= 8.:
    parser.error("--wrist_force must be in [0, 8] N")
if args.wrist_force and not (args.robot == "unitree_g1_plus" and args.interface == "sparse5"
                              and args.temporal_loc and not (args.pipeline or args.terrain or args.grip or args.sil)):
    parser.error("--wrist_force requires G1+ sparse5, --temporal_loc, flat ground, --no-pipeline, no grip and --sil 0")
if args.kp_skip is None:
    args.kp_skip = args.interface == "sparse5"
if args.kp_aux is None:
    args.kp_aux = 1.0 if args.interface == "sparse5" else 0.0
assert args.interface == "sparse5" or not (args.kp_skip or args.kp_aux > 0), "--kp_skip / --kp_aux: --interface sparse5 only"
if args.init_reset_wm and not args.init:
    parser.error("--init_reset_wm requires --init")
assert not (args.resume and args.init), "--resume or --init"
if args.reset_alloc != "none" and args.start_alloc != "none" and args.reset_alloc != args.start_alloc:
    raise ValueError(
        f"Conflicting allocators: --reset_alloc {args.reset_alloc!r} vs --start_alloc {args.start_alloc!r}. "
        "Use the same allocator kind or set one to 'none'."
    )
args.v_clip_raw = args.v_clip_raw and args.v_clip > 0  # --v_clip 0 turns both off

import torch
import torch.nn as nn

from s0_train.engines.partymimic.buffer import ReplayBuffer
from s0_train.engines.partymimic.dr import XiLayout
from s0_train.engines.partymimic.wrist_load import WristLoad
from s0_train.engines.partymimic.env import PHYSICS_DT, TrackingSim, make_sim
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import MDP, RewardCfg, inv_dim, unflatten_state
from s0_train.engines.partymimic.motion import CONTROL_DT, MotionLib, sample_sparse5_edits
import s0_train.engines.partymimic.networks as networks
import s0_train.engines.partymimic.rotations as rotations
from s0_train.engines.partymimic.networks import Critic, Policy, WorldModel, check_pruned, policy_kwargs
from s0_train.engines.partymimic.mirror import Mirror
from s0_train.engines.partymimic.objective import actor_objective
from s0_train.engines.partymimic.mdp import flatten_state
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.sensing import ObsPipeline
import s0_train.engines.partymimic.terrain as terrain

terrain.enabled = args.terrain
terrain.SOFT = args.terrain_soft
import s0_train.engines.partymimic.grip as grip

grip.enabled = GRIP = args.grip
if GRIP:
    _gw = [float(x) for x in args.grip_w.split(",")]
    grip.cfg = dataclasses.replace(grip.cfg, share=args.grip_share, p_on=args.grip_p_on, p_seed=args.grip_seed,
                                   mass=tuple(float(x) for x in args.grip_mass.split(",")),
                                   mu=tuple(float(x) for x in args.grip_mu.split(",")),
                                   w_vel=_gw[0], w_slide=_gw[1], w_drop=_gw[2], w_over=_gw[3], w_gap=_gw[4],
                                   w_need=_gw[5], need_mu=args.grip_need_mu)  # fmt: skip

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
paired_div_p = None
if args.paired_reset:
    import hashlib
    import io
    from pathlib import Path

    import numpy as np

    if not args.motion_manifest or not 1 <= args.warmup_steps <= args.buffer_steps:
        parser.error("--paired_reset requires --motion_manifest and 1 <= warmup_steps <= buffer_steps")
    raw_floor = Path(args.paired_reset).read_bytes()
    args.paired_reset_sha256 = hashlib.sha256(raw_floor).hexdigest()
    with np.load(io.BytesIO(raw_floor), allow_pickle=False) as floor:
        if (str(floor["manifest_sha256"].item()) != hashlib.sha256(Path(args.motion_manifest).read_bytes()).hexdigest()
                or floor["div_k"].item() != args.div_k or floor["div_tau"].item() != args.div_tau):
            parser.error("--paired_reset manifest or diversity settings differ")
        paired_div_p = torch.from_numpy(floor["div_p"])
    del raw_floor
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
ldev = "cuda:1" if args.pipeline else dev  # the policy learner's GPU
if args.dr_torsion == "auto":
    args.dr_torsion = "0.002,0.02" if args.robot.startswith("rp1") else ""
os.makedirs(args.log_dir, exist_ok=True)

robot = get_robot(args.robot, arm_pd_scale=args.arm_pd_scale, waist_pd_scale=args.waist_pd_scale,
                  distal_wrist_pd_scale=args.distal_wrist_pd_scale)
if args.wrist_payload is None:
    from s0_assets.registry import get_robot_spec
    args.wrist_payload = float(get_robot_spec(args.robot).morphology.wrist_payload_kg)
if args.wrist_force and not (0. <= args.wrist_payload <= WristLoad.PAYLOAD_CAP_KG and 0. <= args.payload_p0 <= 1.):
    parser.error("--wrist_force requires --wrist_payload in [0, 1.5] kg and --payload_p0 in [0, 1]")
if args.wrist_payload > 0:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, wrist_payload=args.wrist_payload,
                                                              payload_p0=args.payload_p0,
                                                              wrist_payload_offset=args.wrist_payload_offset))
if args.wrist_force:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, wrist_force=args.wrist_force))
_rng = lambda s: tuple(float(x) for x in s.split(","))  # noqa: E731
_dr = {}
if args.dr_kp:
    _groups = len(robot.robot_cfg().articulation.actuators)  # mjlab actuator groups; gains drawn per joint within each
    _dr["pd_gain_scale"] = ((tuple(range(_groups)), _rng(args.dr_kp), _rng(args.dr_kd or args.dr_kp)),)
if args.dr_solref:
    _dr.update(solref_geoms=".*_collision", solref_timeconst=_rng(args.dr_solref), solref_dampratio=_rng(args.dr_dampratio))
if args.dr_armature:
    _dr["armature_range"] = _rng(args.dr_armature)
if args.dr_damping:
    _dr["damping_range"] = _rng(args.dr_damping)
if args.dr_torsion:
    _dr["torsion_range"] = _rng(args.dr_torsion)
if _dr:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, static=True, **_dr))
J = robot.num_joints
kin = Kinematics(robot, dev)
_motion_src_dir = args.motion_dir or (os.path.dirname(os.path.abspath(args.motion_manifest)) if args.motion_manifest else robot.motion_dir)
if args.terrain and not os.path.exists(os.path.join(_motion_src_dir, "terrain.json")):
    from s0_train.engines.partymimic.terrain_infer import build as build_terrain

    print("terrain_infer:", json.dumps(build_terrain(_motion_src_dir, args.robot)), flush=True)
if args.motion_manifest:
    motion = MotionLib.from_manifest(
        args.motion_manifest,
        robot,
        kin,
        dev,
        split="train",
        cache_path=args.motion_cache,
        dual_ref=args.dual_ref,
        data_root=args.motion_dir,
    )
else:
    motion = MotionLib.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev, cache_path=args.motion_cache,
                                dual_ref=args.dual_ref)
print(
    f"motion: {len(motion.names)} clips, {motion.num_frames} frames, compact={motion.compact}, "
    f"lazy_fk={motion.lazy_fk}, {motion.memory_bytes() / 2**30:.2f} GB",
    flush=True,
)
motion.set_interface(
    args.interface, robot.tracked_bodies, args.obs_err, explicit_sparse5=robot.sparse5_bodies, global_err=args.global_err
)
if args.w_support_margin and not motion.dual_ref:
    parser.error("--w_support_margin needs task sidecars")
if args.w_sole_level and not motion.dual_ref:
    parser.error("--w_sole_level needs task sidecars")
if args.clean_ankle_targets != "none" and not motion.dual_ref:
    parser.error("--clean_ankle_targets requires the dual-reference data sidecar")
if args.cancel_preview:
    if not args.motion_manifest:
        parser.error("--cancel_preview requires --motion_manifest")
    args.cancel_preview_sha256 = motion.enable_cancel_preview(args.cancel_preview, args.motion_manifest, args.goal_frames)
    print(f"Unannounced cancel / restart goals: {args.cancel_preview_sha256}", flush=True)
if not args.resume:
    with open(os.path.join(args.log_dir, "args.json"), "w") as f_args:
        json.dump(vars(args), f_args, indent=2)
motion.future_pad_prob = args.future_pad_prob
motion.kp_perturb_pos = args.kp_perturb_pos
motion.kp_perturb_ori = args.kp_perturb_ori
if args.terrain:
    print(f"terrain: {motion.set_terrain(_motion_src_dir)} of {len(motion.names)} clips", flush=True)
layout = XiLayout(robot, dev)
normalize_xi = layout.normalize
LOAD = WristLoad(args.wrist_force, args.seed, dev) if args.wrist_force else None
_rc, _s = RewardCfg(), args.std_scale
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
          RewardCfg(body_pos_std=_rc.body_pos_std * _s, body_ori_std=_rc.body_ori_std * _s,
                    root_pos_std=args.root_pos_std * _s, root_ori_std=_rc.root_ori_std * _s,
                    w_action_rate=args.w_action_rate,
                    w_wrist=args.wrist_kernel,
                    wrist_std=args.wrist_std or _rc.body_pos_std * _s * args.wrist_std_mult,
                    wrist_frame=args.wrist_frame, w_wrist_ori=args.wrist_ori_kernel, wrist_ori_std=args.wrist_ori_std,
                    w_rate_ref=-args.rate_ref, w_foot=args.foot_stance, contact_floor=args.contact_floor,
                    w_body_scale=args.w_body_scale, w_root_pos=args.w_root_pos, w_root_xy_scale=args.w_root_xy_scale,
                    root_fine_xyz=args.root_fine_xyz, w_root_xy_fine=args.w_root_xy_fine, root_xy_fine_std=args.root_xy_fine_std,
                    w_root_yaw_fine=args.w_root_yaw_fine, root_yaw_fine_std=args.root_yaw_fine_std,
                    w_root_ori_fine=args.w_root_ori_fine, root_ori_fine_std=args.root_ori_fine_std,
                    w_stop_boost=args.w_stop_boost,
                    w_wrist_world=args.w_wrist_world, wrist_world_std=args.wrist_world_std,
                    stillness_root_gate_m=args.stillness_root_gate_m,
                    w_ankle=args.w_ankle, ankle_std=args.ankle_std,
                    w_ankle_ori=args.w_ankle_ori, ankle_ori_std=args.ankle_ori_std,
                    w_torso_ori=args.w_torso_ori, torso_ori_std=args.torso_ori_std,
                    w_sole_level=args.w_sole_level, w_support_margin=args.w_support_margin,
                    w_foot_slip=args.w_foot_slip, w_stance_brake=args.w_stance_brake, w_stillness=args.w_stillness,
                    stillness_gate_m=args.stillness_gate_m, stillness_mode=args.stillness_mode,
                    stillness_floor=args.stillness_floor, stillness_world_w=args.stillness_world_w),
          loc_drop_prob=args.loc_drop_prob, loc_bias_xy=args.loc_bias_xy,
          loc_bias_z=args.loc_bias_z, loc_bias_yaw=args.loc_bias_yaw)
if robot.wrist_bodies is not None:
    mdp.wrists = [robot.tracked_bodies.index(b) for b in robot.wrist_bodies]
if GRIP:
    _wb = list(robot.wrist_bodies) if robot.wrist_bodies is not None else [
        next(n for n in robot.tracked_bodies if "_wrist_" in n and n.startswith(s)) for s in ("left", "right")
    ]
    GRIP_OFF = grip.capsule_offsets(robot.mjcf_path, _wb).to(dev)
    GRIP_W = torch.tensor(mdp.wrists, device=dev)  # a device index: a list would be copied to the GPU in the graphs
    GSL = layout.slices["grip"]
    grip.prepare(motion, mdp.wrists, GRIP_OFF)
    print(f"--grip: {int(motion.grip_elig.sum())} of {motion.num_frames} frames can start a hold "
          f"({int(motion.grip_ok.sum())} in a holding pose)", flush=True)
pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
# every update and the collection step run as CUDA graphs: the sensing chain must be stateless
assert not pipe.stateful, f"{args.robot}: stateful sensing (filters, delays) is not supported"
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = motion.goal_dim(K)
CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
networks.RunningNorm.no_sync = True
rotations.ELEMENTWISE = True

ACT_LAG = widths(args.act_lag)
wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay or ACT_LAG[1] > 0, hidden=widths(args.wm_hidden),
                structured=args.wm_structured, dt=CONTROL_DT).to(dev)  # fmt: skip
pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
            **policy_kwargs(vars(args), robot)).to(dev)
Q0 = torch.tensor(robot.default_joint_pos_list(), device=dev)


def fit_kp2q(dst: networks.FrozenMLP) -> None:
    """--kp_skip: fit kp2q (goal -> q_ref(f+1) - q0) on all library frames but a held-out 5%, then copy it into dst."""
    g = torch.Generator(device=dev).manual_seed(args.seed)
    perm = torch.randperm(motion.num_frames, device=dev, generator=g)
    val, tr = perm[: motion.num_frames // 20], perm[motion.num_frames // 20 :]
    data = lambda f: (motion.goal(f, K), motion.q[motion.future_frames(f, K)[:, 0]] - Q0)  # noqa: E731
    X0 = motion.goal(tr[torch.randint(len(tr), (65536,), device=dev, generator=g)], K)
    mu, sd = X0.mean(0), X0.std(0).clamp(min=1e-3)
    net = networks.mlp(GOAL_DIM, list(widths(args.kp_hidden)), J).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(args.kp_steps):
        for grp in opt.param_groups:
            grp["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / args.kp_steps))
        X, Y = data(tr[torch.randint(len(tr), (8192,), device=dev, generator=g)])
        loss = ((net((X - mu) / sd) - Y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        se, se0 = torch.zeros(J, device=dev), torch.zeros(J, device=dev)
        for s in range(0, len(val), 65536):
            X, Y = data(val[s : s + 65536])
            se += ((net((X - mu) / sd) - Y) ** 2).sum(0)
            se0 += (Y**2).sum(0)
    rms, rms0 = (se / len(val)).sqrt(), (se0 / len(val)).sqrt()
    print(f"--kp_skip: kp2q fit in {time.time() - t0:.0f} s, held-out joint RMS {rms.mean():.4f} rad (max {rms.max():.4f}; "
          f"default pose {rms0.mean():.4f})", flush=True)
    dst.load_from(net, mu, sd)


if args.kp_skip and args.kp_steps > 0:
    fit_kp2q(pi.kp2q)
    torch.cuda.empty_cache()  # the fit's cached blocks would stay out of reach of MuJoCo-Warp's own allocations
pi_l = copy.deepcopy(pi).to(ldev) if args.pipeline else pi  # --pipeline: the trained policy; pi acts with its copy
critic = Critic(CRITIC_IN).to(ldev)
assert not args.lr_decay_by or args.lr_decay_ret > 0, "--lr_decay_by needs --lr_decay_ret"
# the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the captured
# optimizer steps follow the schedule
adam_kw = lambda d: {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=d)}  # noqa: E731
from s0_train.engines.partymimic.optim import FlatAdam, MuonAdam

if args.wm_opt == "muon":
    opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=True, capturable=True, flat_adam=True,
                      weight_decay=args.muon_wd)
else:
    opt_wm = torch.optim.Adam(wm.parameters(), **adam_kw(dev))
if args.pi_opt == "muon":
    opt_pi = MuonAdam(pi_l, [pi_l.enc, pi_l.dec], lr=args.lr, betas=(args.pi_beta1, 0.95), fused=True, capturable=True,
                      io=args.pi_muon_io, weight_decay=args.muon_wd)
else:
    opt_pi = torch.optim.Adam(pi_l.parameters(), betas=(args.pi_beta1, 0.95), **adam_kw(ldev))
NONFINITE = torch.zeros((), dtype=torch.long, device=ldev)  # skipped non-finite policy updates
pi_avg = torch.optim.swa_utils.AveragedModel(pi_l, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                             use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
opt_v = FlatAdam(critic.parameters(), args.lr)

GC_ON = args.v_gcons > 0
if args.foot_drift_aux and GC_ON:
    # The same compiled imagined trajectory serves two independent reverse passes.
    import torch._functorch.config
    torch._functorch.config.donated_buffer = False
SIL_DIAG = torch.zeros(2, device=ldev)  # --sil: share of starts with G > V, self-imitation loss
GC_DIAG = torch.zeros(3, device=ldev)  # --v_gcons: relative squared error of grad_s V, cosine, mean squared target
GC_DEN_REF = torch.zeros((), device=ldev)  # --gc_den_floor: average of the mean squared target before --gc_den_ref_it
GC_REF_ON = torch.ones((), device=ldev)  # 1 while that average is taken
KP_DIAG = torch.zeros(1, device=ldev)  # --kp_aux: RMS error (rad) of the latent's joint-position prediction
# long-training guards (inside the graphs): running means of the world-model / critic losses (--wm_guard / --v_guard),
# skipped steps since the last log line, and the share of the critic's unclipped outputs beyond --v_clip (EMA)
WM_EMA, WM_SKIP = torch.zeros((), device=dev), torch.zeros((), device=dev)
V_EMA, V_SKIP = torch.zeros((), device=ldev), torch.zeros((), device=ldev)
V_SAT = torch.zeros((), device=ldev)
ALPHA = torch.tensor(robot.action_scale_list(), device=ldev)  # action units -> joint-setpoint radians

start_it, wall_offset, total_wall_offset, sim_steps = 0, 0.0, 0.0, 0


def load_opt_states(ck: dict):
    """Optimizer states of a checkpoint; the device learning-rate tensors are kept (filled)."""
    lr_t = {id(o): [g["lr"] for g in o.param_groups] for o in (opt_wm, opt_pi, opt_v)}
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"]), opt_v.load_state_dict(ck["opt_v"])
    for o in (opt_wm, opt_pi, opt_v):
        for g, lr0 in zip(o.param_groups, lr_t[id(o)]):
            if torch.is_tensor(lr0) and g["lr"] is not lr0:
                lr0.fill_(float(g["lr"]))
                g["lr"] = lr0


def _widen(sd: dict, new: dict, layer: str, norm: str | None, cols: torch.Tensor) -> dict:
    """sd with the input weights of Linear ``layer`` (and RunningNorm ``norm``) moved to the columns ``cols`` of the
    wider shapes of ``new``; the other columns get zero weights and new's (default) normalization."""
    out = dict(sd)
    W = sd[layer + ".weight"]
    Wn = torch.zeros_like(new[layer + ".weight"])
    Wn[:, cols] = W
    out[layer + ".weight"] = Wn
    if norm is not None:
        for b in ("mean", "var"):
            x = new[f"{norm}.{b}"].clone()
            x[cols] = sd[f"{norm}.{b}"]
            out[f"{norm}.{b}"] = x
    return out


def grip_surgery(ck: dict) -> dict:
    """--init --grip from a run without --grip: the hold flag in the policy's observations, the load estimator's
    output in its decoder input (both zero weights at first, a fresh estimator), the grip slice in the world model's and
    the critic's sim-context input (zero weights). The frozen normalizations keep their statistics; the new
    observation / context entries are left unnormalized (mean 0, var 1)."""
    ck = dict(ck)
    pnew = pi.state_dict()
    D1 = mdp.obs_dim
    E = pi.obs_err
    hd, ed = grip.hold_dim(), grip.EST_DIM
    b1 = D1 - E
    b0 = b1 - hd
    oc = torch.cat((torch.arange(b0), torch.arange(b0 + hd, D1))).to(dev)  # old obs entries in the new obs
    z = pnew["dec.0.weight"].shape[1] - b1 * Hh - E - ed
    h = torch.arange(Hh).unsqueeze(1) * b1 + torch.arange(b0)
    dc = torch.cat((torch.arange(z), z + h.flatten(), z + b1 * Hh + torch.arange(E))).to(dev)
    for key in ("pi", "pi_live"):
        sd = ck.get(key)
        if sd is None:
            continue
        sd = _widen(sd, pnew, "dec.0", None, dc)
        for b in ("mean", "var"):
            x = pnew[f"obs_norm.{b}"].clone()
            x[oc] = sd[f"obs_norm.{b}"]
            sd[f"obs_norm.{b}"] = x
        sd.update({k: v for k, v in pnew.items() if k.startswith("est.")})
        ck[key] = sd
    if ck.get("pi_avg") is not None:  # the EMA restarts from the widened average
        ck["pi_avg"] = None
    g0 = GSL.start
    wn = wm.state_dict()
    p = inv_dim(J) + J * (2 if wm.use_prev_action else 1) + g0
    wc = torch.cat((torch.arange(p), torch.arange(p + grip.DIM, wm.in_dim))).to(dev)
    ck["wm"] = _widen(ck["wm"], wn, "net.0", "in_norm", wc)
    cn = critic.state_dict()
    p = inv_dim(J) + J + len(kin.tracked_idx) * 3 + 3 + 6 + g0
    cc = torch.cat((torch.arange(p), torch.arange(p + grip.DIM, CRITIC_IN))).to(dev)
    ck["critic"] = _widen(ck["critic"], cn, "net.0", "norm", cc)
    print(f"--init --grip: widened the policy (obs {D1 - hd} -> {D1}, decoder input +{Hh * hd} hold, +{ed} estimate), "
          f"world model and critic (+{grip.DIM} grip context at {g0} of xi)", flush=True)
    return ck


INIT_BINS = None  # --resume: reset-sampler statistics, copied into the simulator once it exists
RESUME_CTRL = None  # --resume: the control state of last.pt, applied once the objects exist
DR_SLICES = ("solref", "kp", "kd", "armature", "damping", "torsion", "wrist_force")


_DR_ARG = {"solref": "dr_solref", "kp": "dr_kp", "kd": "dr_kp", "armature": "dr_armature", "damping": "dr_damping",
           "torsion": "dr_torsion", "wrist_force": "wrist_force"}


def check_load_context(saved: dict) -> None:
    old_limit = saved.get("wrist_force", 0.)
    if old_limit and old_limit != args.wrist_force:
        parser.error("reusing a load-trained world model requires the original --wrist_force scale")
    if args.wrist_force and saved.get("wrist_payload", 0.) != args.wrist_payload:
        parser.error("keep the original --wrist_payload layout and scale; use --payload_p0 1 to disable the mass")


def dr_surgery(ck: dict) -> dict:
    """--init --dr_* from a run without some of them (checkpoints before the static DR defaults, or before
    --dr_torsion): their xi slices in the world model's and the critic's input, zero weights at first; the policy does
    not see xi."""
    check_load_context(ck.get("args", {}))
    new = [n for n in DR_SLICES if n in layout.slices and not ck.get("args", {}).get(_DR_ARG[n])]
    if not new:
        return ck
    fresh = torch.zeros(layout.dim, dtype=torch.bool)
    for n in new:
        fresh[layout.slices[n]] = True
    keep = lambda p, dim: torch.cat((torch.arange(p), p + torch.nonzero(~fresh).flatten(),  # noqa: E731
                                     torch.arange(p + layout.dim, dim))).to(dev)
    ck = dict(ck)
    ck["wm"] = _widen(ck["wm"], wm.state_dict(), "net.0", "in_norm",
                      keep(inv_dim(J) + J * (2 if wm.use_prev_action else 1), wm.in_dim))
    ck["critic"] = _widen(ck["critic"], critic.state_dict(), "net.0", "norm",
                          keep(inv_dim(J) + J + len(kin.tracked_idx) * 3 + 3 + 6, CRITIC_IN))
    print(f"--init --dr: widened the world model and critic (+{int(fresh.sum())} sim context {new})", flush=True)
    return ck


def global_err_surgery(ck: dict) -> dict:
    """--init / --init_reset_wm with --global_err anchor from a local-only sparse5 checkpoint:
    widen obs_norm and dec.0 with exact zero weights on the 20 new decoder-only global error columns
    (inserted immediately before grip.EST_DIM if --grip is active so iteration-0 policy is bit-identical
    to the parent), and seed the 20 new obs_norm entries with physical scales matching kp_err."""
    from s0_train.engines.partymimic.motion import GLOBAL_ERR_DIM

    ck = dict(ck)
    pnew = pi.state_dict()
    D1 = mdp.obs_dim
    D0 = D1 - GLOBAL_ERR_DIM
    ed = grip.EST_DIM if GRIP else 0
    dc_in_new = pnew["dec.0.weight"].shape[1]
    dc_in_old = dc_in_new - GLOBAL_ERR_DIM
    dc_pre = dc_in_old - ed
    oc = torch.arange(D0, device=dev)
    if ed > 0:
        dc = torch.cat((torch.arange(dc_pre, device=dev), torch.arange(dc_pre + GLOBAL_ERR_DIM, dc_in_new, device=dev)))
    else:
        dc = torch.arange(dc_in_old, device=dev)
    init_mean = torch.tensor([0.0] * 18 + [0.5, 0.5], dtype=torch.float32, device=dev)
    init_var = torch.tensor([0.05**2] * 3 + [0.50**2] * 3 + [0.05**2] * 12 + [0.50**2, 0.50**2], dtype=torch.float32, device=dev)
    for key in ("pi", "pi_live", "pi_ema"):
        sd = ck.get(key)
        if sd is None:
            continue
        sd = _widen(sd, pnew, "dec.0", None, dc)
        mean_new = pnew["obs_norm.mean"].clone()
        var_new = pnew["obs_norm.var"].clone()
        mean_new[oc] = sd["obs_norm.mean"]
        var_new[oc] = sd["obs_norm.var"]
        mean_new[D0:] = init_mean
        var_new[D0:] = init_var
        sd["obs_norm.mean"] = mean_new
        sd["obs_norm.var"] = var_new
        ck[key] = sd
    if ck.get("pi_avg") is not None:
        ck["pi_avg"] = None
    print(f"--init --global_err anchor: widened policy (obs {D0} -> {D1}, dec.0 {dc_in_old} -> {dc_in_new}, grip_est={ed}, zero-init)", flush=True)
    return ck


if args.resume:
    # needs the full training state: last.pt. "pi" is the Polyak average with --pi_ema (what evaluation uses), so the
    # live policy comes from "pi_live" and the average from "pi_avg"
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    assert "opt_pi" in ck, f"--resume {args.resume}: no optimizer state (use last.pt)"
    check_load_context(ck["args"])
    if ck["args"].get("wrist_force", 0.) != args.wrist_force or (args.wrist_force and ck["args"]["seed"] != args.seed):
        parser.error("--resume requires the same --wrist_force and load schedule seed")
    if ck["args"].get("anchor_only") != args.anchor_only:
        parser.error("--resume requires the original --anchor_only setting")
    if ck["args"].get("cancel_preview_sha256") != getattr(args, "cancel_preview_sha256", None):
        parser.error("--resume requires the original --cancel_preview contents")
    if ck["args"].get("cancel_onset_reset", False) != args.cancel_onset_reset:
        parser.error("--resume requires the original --cancel_onset_reset setting")
    if args.cancel_preview:
        for key in ("rd_mix", "resume_mix", "synth_ratio"):
            if ck["args"].get(key) != getattr(args, key):
                parser.error(f"--resume requires the original --{key} setting for cancel preview")
    if ck["args"].get("paired_reset_sha256") != getattr(args, "paired_reset_sha256", None):
        parser.error("--resume requires the original --paired_reset contents")
    if ck["args"].get("clean_ankle_targets", "none") != args.clean_ankle_targets:
        parser.error("--resume requires the original --clean_ankle_targets setting")
    if args.clean_ankle_targets != "none":
        for key in ("kp_perturb_pos", "kp_perturb_ori", "dual_ref", "consistent_kp_edits"):
            if ck["args"].get(key) != getattr(args, key):
                parser.error(f"--resume requires the original --{key} setting for clean ankle targets")
    if ck["args"].get("w_support_margin", 0.) != args.w_support_margin:
        parser.error("--resume requires the original --w_support_margin setting")
    if ck["args"].get("w_sole_level", 0.) != args.w_sole_level:
        parser.error("--resume requires the original --w_sole_level setting")
    if ck["args"].get("foot_drift_aux", 0.) != args.foot_drift_aux:
        parser.error("--resume requires the original --foot_drift_aux setting")
    for key in ("root_window", "temporal_loc", "align_reset_xy", "registered_origin_xy", "stance_zero_vxy"):
        if ck["args"].get(key, False) != getattr(args, key):
            parser.error(f"--resume requires the original --{key} setting")
    for key in ("arm_pd_scale", "waist_pd_scale", "distal_wrist_pd_scale"):
        saved_scale = float(ck["args"].get(key, 1.0))
        if not math.isclose(saved_scale, float(getattr(args, key)), rel_tol=1e-6, abs_tol=1e-6):
            parser.error(f"--resume requires the original --{key} ({saved_scale}) setting")
    check_pruned(ck.get("args", {}), what=args.resume)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck.get("pi_live", ck["pi"])), critic.load_state_dict(ck["critic"])
    pi_l.load_state_dict(ck.get("pi_live", ck["pi"]))
    load_opt_states(ck)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    total_wall_offset = float(ck.get("total_wall_clock_s", ck.get("total_wall_time", wall_offset)))
    if pi_avg is not None:
        if ck.get("pi_avg") is not None:
            pi_avg.load_state_dict(ck["pi_avg"])
        else:  # checkpoint of the code before this fix: "pi" holds the average; continue the EMA from it
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
            print(f"--resume: no pi_avg in {args.resume}; EMA continued from the saved averaged policy 'pi'", flush=True)
    RESUME_CTRL = ck.get("ctrl")
    if RESUME_CTRL is not None:
        INIT_BINS = {k: v.to(dev) for k, v in RESUME_CTRL["env_bins"].items()}
    else:
        print(f"--resume: no control state in {args.resume}; LR trigger and reset statistics restart", flush=True)
    # a warm restart either way: the replay buffer, simulator state and random streams are not saved
    del ck
elif args.init_reset_wm:
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    check_pruned(ck.get("args", {}), what=args.init)
    _grip_new = GRIP and not ck.get("args", {}).get("grip", False)
    _global_err_new = args.global_err == "anchor" and ck.get("args", {}).get("global_err", "none") == "none"
    assert not (_grip_new and _global_err_new), (
        "--init_reset_wm: cannot simultaneously add --grip and --global_err anchor in one step")
    if _global_err_new:
        ck = global_err_surgery(ck)
    networks.init_policy_only(ck, pi, pi_l, pi_avg)
    print(f"--init_reset_wm: policy and normalizers from {args.init}, fresh WM and critic", flush=True)
    del ck
elif args.init_wm_critic:
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    assert "critic" in ck and "wm" in ck, f"--init_wm_critic {args.init}: need full last.pt with wm & critic"
    check_pruned(ck.get("args", {}), what=args.init)
    ck = dr_surgery(ck)
    wm.load_state_dict(ck["wm"])
    critic.load_state_dict(ck["critic"])
    src_pi = ck.get("pi", ck.get("pi_live"))
    dst_pi = pi.state_dict()
    loaded = []
    for k, v in src_pi.items():
        if k.startswith(("kp2q.", "goal_norm.")) and k in dst_pi and dst_pi[k].shape == v.shape:
            dst_pi[k] = v.to(dev)
            loaded.append(k)
    # Copy matching prefix of obs_norm and seed any new global_err entries with physical scales
    if "obs_norm.mean" in src_pi:
        D0 = src_pi["obs_norm.mean"].shape[0]
        D1 = dst_pi["obs_norm.mean"].shape[0]
        m = min(D0, D1)
        dst_pi["obs_norm.mean"][:m] = src_pi["obs_norm.mean"][:m].to(dev)
        dst_pi["obs_norm.var"][:m] = src_pi["obs_norm.var"][:m].to(dev)
        dst_pi["obs_norm.count"].copy_(src_pi["obs_norm.count"].to(dev))
        if D1 - D0 == 20 and args.global_err == "anchor":
            dst_pi["obs_norm.mean"][D0:] = torch.tensor([0.0] * 18 + [0.5, 0.5], dtype=torch.float32, device=dev)
            dst_pi["obs_norm.var"][D0:] = torch.tensor([0.05**2] * 3 + [0.50**2] * 3 + [0.05**2] * 12 + [0.50**2, 0.50**2], dtype=torch.float32, device=dev)
        loaded.append("obs_norm")
    pi.load_state_dict(dst_pi)
    pi_l.load_state_dict(dst_pi)
    if pi_avg is not None:
        pi_avg.module.load_state_dict(dst_pi)
        pi_avg.n_averaged.fill_(1)
    print(f"--init_wm_critic: loaded wm, critic, and {len(loaded)} policy buffers from {args.init} (it {ck['iteration']})", flush=True)
    del ck
elif args.init:
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    assert "critic" in ck, f"--init {args.init}: no critic (use last.pt)"
    check_pruned(ck.get("args", {}), what=args.init)
    _grip_new = GRIP and not ck.get("args", {}).get("grip", False)
    _global_err_new = args.global_err == "anchor" and ck.get("args", {}).get("global_err", "none") == "none"
    if args.anchor_only:
        ck["pi_live"] = ck["pi"]  # start from deployed EMA, not the unaveraged training policy
    _dr_new = any(n in layout.slices and not ck.get("args", {}).get(_DR_ARG[n]) for n in DR_SLICES)
    assert not (_grip_new and _dr_new), (
        "--init: --grip and --dr_* both new to the checkpoint; fine-tune it with --grip first, then add --dr_*")
    assert not (_grip_new and _global_err_new), (
        "--init: --grip and --global_err anchor both new to the checkpoint; fine-tune one before adding the other")
    if _grip_new:
        ck = grip_surgery(ck)
    if _global_err_new:
        ck = global_err_surgery(ck)
    ck = dr_surgery(ck)
    try:
        wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck.get("pi_live", ck["pi"])), critic.load_state_dict(ck["critic"])
    except RuntimeError as e:
        skip = {"log_dir", "motion_dir", "motion_manifest", "motion_cache", "motion_prior", "init", "resume", "iterations", "seed", "ckpt_every", "ckpt_at"}
        diff = {k: v for k, v in ck.get("args", {}).items() if k not in skip and k in vars(args) and getattr(args, k) != v}
        raise SystemExit(f"--init {args.init}: the networks differ from this run's ({str(e).splitlines()[0]}); "
                         f"options of the checkpoint that differ from this run: {diff}") from e
    pi_l.load_state_dict(ck.get("pi_live", ck["pi"]))
    if pi_avg is not None:
        pi_avg.module.load_state_dict(ck["pi"])
        pi_avg.n_averaged.fill_(1)
    print(f"--init: weights of {args.init} (it {ck['iteration']})", flush=True)
    del ck


if args.anchor_only:
    pi.restrict_to_anchor(args.anchor_only)
if args.resume:
    # A rejected resume must not change the original run's metadata.
    with open(os.path.join(args.log_dir, "args.json"), "w") as f_args:
        json.dump(vars(args), f_args, indent=2)


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip


def _wm_rollout(s, a, a_prev, xi):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)


_FEET = robot.foot_bodies or ("left_ankle_roll_link", "right_ankle_roll_link")
FEET = [robot.tracked_bodies.index(b) for b in _FEET] if all(b in robot.tracked_bodies for b in _FEET) else []
mdp.feet = FEET
mdp.alpha = torch.tensor(robot.action_scale_list(), device=dev)
mdp.legs = [j for j, n in enumerate(robot.joint_names) if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))]
assert args.contact_reward == 0 or FEET, f"--contact_reward needs foot bodies ({_FEET})"
assert args.foot_stance == 0 or FEET, f"--foot_stance needs foot bodies ({_FEET})"
motion.set_ref_contact(FEET)
if args.stance_zero_vxy or args.foot_drift_aux:
    from s0_train.engines.partymimic import stance

    fixed_stance = stance.FixedStance(motion)
    STANCE_DIAG = torch.zeros(8, device=dev)
    if args.foot_drift_aux:
        if len(FEET) != 2:
            raise ValueError("foot drift requires both tracked ankles")
        drift_penalty = torch.compile(stance.drift_penalty)


def _prior(prev, packet, f, w, qd, reset=None):
    return stance.advance_prior(prev, packet, fixed_stance(f), w, qd, reset=reset)


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
    S1 = unflatten_state(s1)
    e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, z, loc_pert=None, kp_dp=None, kp_dR=None, loc_state=None):
    a = pi(o_hist, g, z)
    S1 = wm.step(S, a, a_prev, xi_n)
    f1 = f + 1
    if args.temporal_loc:
        raw = loc_state[:, :localization.dim] if args.stance_zero_vxy else loc_state
        packet = localization.step(raw, S1[0], S1[1], S1[4] - xi[:, 1:1 + J])
        loc_state = _prior(loc_state, packet, f1, S1[3], S1[5]) if args.stance_zero_vxy else packet
        loc_pert = loc_state[:, :9]
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1, loc_pert=loc_pert, kp_dp=kp_dp, kp_dR=kp_dR))
    if args.stance_zero_vxy:
        o1 = stance.apply_prior(o1, loc_state[:, -1:])
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, loc_state


def _imag_goals(f):
    """Goals of the reference frames f .. f + H (they do not depend on the imagined states) and the policy's motion
    latents of the first H, plus rollout-consistent Stage-2 keypoint edit offsets (kp_dp, kp_dR)."""
    B = f.shape[0]
    fs = (f.unsqueeze(0) + torch.arange(HZ + 1, device=f.device).unsqueeze(1)).flatten()
    kp_dp = None
    kp_dR = None
    kp_dp_flat = None
    kp_dR_flat = None
    if args.interface == "sparse5" and (args.kp_perturb_pos > 0.0 or args.kp_perturb_ori > 0.0):
        kp_dp, kp_dR = sample_sparse5_edits(B, f.device, args.kp_perturb_pos, args.kp_perturb_ori, args.clean_ankle_targets)
        if kp_dp is not None:
            kp_dp_flat = kp_dp.unsqueeze(0).expand(HZ + 1, B, 4, 3).reshape((HZ + 1) * B, 4, 3)
        if kp_dR is not None:
            kp_dR_flat = kp_dR.unsqueeze(0).expand(HZ + 1, B, 5, 3, 3).reshape((HZ + 1) * B, 5, 3, 3)
    G = motion.goal(fs, K, train_aug=True, kp_dp=kp_dp_flat, kp_dR=kp_dR_flat,
                    consistent_kp_edits=args.consistent_kp_edits).view(HZ + 1, B, -1)
    if args.ref_enc != "mlp":
        return G, [None] * HZ, kp_dp, kp_dR
    return G, pi.encode(G[:HZ].flatten(0, 1)).view(HZ, B, -1), kp_dp, kp_dR


SUPPORT_DIAG = torch.zeros(3, device=dev) if args.w_support_margin else None


def _reward_term(S, f, a, a_prev, kp_dp=None, kp_dR=None, root_offset=None, report_support=False):
    r = mdp.reward(S, f, a, a_prev, terms=report_support, w_contact=args.contact_reward,
                   kp_dp=kp_dp, kp_dR=kp_dR, root_offset=root_offset)
    if report_support:
        r, terms = r
        # Count only the primary imagined trajectory, excluding value-gradient and replay re-evaluations.
        with torch.no_grad():
            gate = terms["support_gate"]
            SUPPORT_DIAG[0].add_(gate.numel())
            SUPPORT_DIAG[1].add_((gate > 0).sum())
            SUPPORT_DIAG[2].add_((terms["support_cost"] > 0).sum())
    return r, mdp.soft_termination(S, f)


def _gae_targets(V, rews, dones):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(HZ - 1, -1, -1):
        R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
        targets.append(R)
    return torch.stack(targets[::-1])


def V(X):
    """The critic's value, clipped with --v_clip."""
    return _clip_v(critic(X))


def _clip_v(v):
    return v.clamp(-args.v_clip, args.v_clip) if args.v_clip > 0 else v


def _critic_loss(X, Y):
    if args.v_clip_raw:
        return ((critic(X) - Y) ** 2).mean()
    return ((V(X) - Y) ** 2).mean()


@torch.no_grad()
def real_returns(s, xi_n):
    """--sil: the discounted return the simulator recorded over the HZ transitions from each start (the
    training reward recomputed on the recorded states: the simulator stores it without the contact term), bootstrapped
    with the critic if the episode did not end; (B,) returns, (B,) 1 where the whole window is recorded, (B, J) the
    recorded action at the start."""
    w, ok = buffer.forward_from(s["age"], s["env"], HZ, ("s1", "a", "a_prev", "f", "done") + (("r_grip",) if GRIP else ()))
    B = ok.shape[0]
    S1 = unflatten_state(w["s1"].flatten(0, 1))
    r, _ = reward_term(S1, (w["f"] + 1).flatten(), w["a"].flatten(0, 1), w["a_prev"].flatten(0, 1))
    if GRIP:
        r = r + w["r_grip"].flatten()
    alive = torch.cumprod(1 - w["done"].float(), 0)
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    f_end = w["f"][-1] + 1
    X_end = critic_input_c(unflatten_state(w["s1"][-1]), f_end, xi_n, motion.goal(f_end, K))
    G = (disc * c_t * r.view(HZ, B)).sum(0) + args.gamma**HZ * alive[-1] * V(X_end)
    return G, ok.float(), w["a"][0]


def _wm_norm_data(S0, S1, a, a_prev, xi):
    return wm.inputs(S0, a, a_prev, normalize_xi(xi)), wm.targets(S0, S1), WorldModel.increments(S0, S1)


def _critic_input(S, f, xi_n, g):
    if motion.dual_ref and motion.interface == "sparse5":
        g = motion.goal(f, K, teacher=True)
    return torch.cat((mdp.critic_features(S, f, xi_n), g), -1)


# --grip: training share of the starts with a hold, imagined grip reward (/ 0.1), estimator RMS (F / 50, N / 50,
# slip m/s), mean |friction| (N) of the holds
GRIP_DIAG = torch.zeros(6, device=ldev)


def _grip_hands(S):
    bp, bR, bv, bw = kin.forward(*S)
    return grip.hand_points(bp, bR, bv, bw, GRIP_W, GRIP_OFF)


def grip_start(S, xi):
    """The object state of the recorded start (its grip slots), the hands' points, height and vertical speed."""
    c, cv = _grip_hands(S)
    zh, vzh = c[..., 2].mean(-1), cv[..., 2].mean(-1)
    return grip.from_xi(xi[..., GSL], zh, vzh), c, zh, vzh


def grip_xi(xi, st, zh, vzh):
    """xi with the grip slots of the imagined object (detached: no gradient loop hands -> N, F -> world model)."""
    gx = grip.xi_slots(st, st["N"], st["F"], zh, vzh).detach()
    return torch.cat((xi[..., : GSL.start], gx, xi[..., GSL.stop :]), -1)


def grip_imag(st, c0, S1):
    """One imagined control step of the object to the hands of S1, and its reward. The object state enters detached:
    BPTT through its stiff recurrence (k up to 5000 N/m over a 2 mm softplus) explodes the imagined state gradients;
    the reward keeps its one-step gradient through the hands, long-term effects (a drop) come through the critic."""
    c1 = _grip_hands(S1)[0]
    st1, zh, vzh = grip.imag_step({k: v.detach() for k, v in st.items()}, c0, c1)
    return st1, c1, zh, vzh, grip.reward(st1, st1["N"], zh, vzh, grip.sep(c1))


wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
reward_term = torch.compile(_reward_term)
# --grip (detached grip context): eager, inductor (torch 2.9) fails on its recompiled variants
critic_input_c = _critic_input if GRIP else torch.compile(_critic_input)
wm_norm_data_c = torch.compile(_wm_norm_data)
gae_targets_c = torch.compile(_gae_targets)
critic_loss_c = torch.compile(_critic_loss)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None


def _mirror_windows(w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out


def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    if mirror is not None:
        w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
    S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    if args.wm_guard > 0:  # skip an update whose loss is far above its running mean (or not finite)
        l = loss.detach()
        ok = torch.isfinite(l) & torch.isfinite(gn) & ((WM_EMA <= 0) | (l < args.wm_guard * WM_EMA))
        WM_SKIP.add_((~ok).float())
        WM_EMA.copy_(torch.where(ok, torch.where(WM_EMA > 0, 0.99 * WM_EMA + 0.01 * l, l), WM_EMA))
        for p in wm.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(ok, p.grad, 0.0))
        opt_wm.step(ok=ok)
    else:
        opt_wm.step()
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


HOOK = os.environ.get("PM_HOOK")  # diagnostics: a script exec'd in these globals before the listed iterations
HOOK_AT = {int(x) for x in os.environ.get("PM_HOOK_AT", "").split(",") if x}


def sample_valid_starts(B: int):
    # fixed-size selection without reading the valid count on the host: stable-sort the valid candidates first (only
    # starts within H frames of a clip end are invalid, < 1% of a large library); fewer than B valid ones (a library of
    # a few short clips) are repeated cyclically
    lp = args.start_alloc in ("lp", "sgs")
    s, h = buffer.sample_starts((4 if lp else 2) * B, Hh)
    f = s["f"]
    cid = motion.clip_id[f].long()
    ok = f + HZ <= motion.clip_end[cid]
    if args.temporal_loc or args.root_window:
        # A shifted reference without its matching history would corrupt
        # both the packet FIFO and displacement anchors. Fail before training.
        torch._assert_async(ok.any(), "no valid full-horizon replay starts")
    if lp:  # B starts without replacement, probability ~ target share / data share of their group (Gumbel top-k)
        gum = -torch.log(-torch.log(torch.rand(f.shape, device=f.device).clamp(1e-20, 1 - 1e-7)))
        key = torch.where(ok, ALLOC.start_weight(f).log() + gum, torch.full_like(gum, -1e9))
        idx = torch.topk(key, B).indices
        idx = torch.where(ok[idx], idx, idx[0])
    else:
        prio = (~ok).to(torch.uint8)
        order = torch.sort(prio, stable=True).indices
        j = torch.arange(B, device=f.device)
        nv = ok.sum().clamp(min=1)
        idx = order[torch.where(j < nv, j, j % nv)]
    out_s = {k: v[idx] for k, v in s.items()}
    # Clamp f so a pathological short/singleton-only library never indexes past clip_end during HZ rollout
    out_cid = motion.clip_id[out_s["f"]].long()
    out_s["f"] = torch.minimum(out_s["f"], torch.maximum(motion.clip_start[out_cid], motion.clip_end[out_cid] - HZ))
    return out_s, {k: v[idx] for k, v in h.items()}


@torch.no_grad()
def ema_update():
    """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
    host-side counter n_averaged is advanced by the training loop."""
    avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
    live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
    assert all(t.is_floating_point() for t in avg)
    torch._foreach_lerp_(avg, live, 1 - args.pi_ema)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph pool."""

    def __init__(self, fn, ready, warmup: int = 3):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            # a capture stream of the current device (torch.cuda.graph's default one is made once, on the first device)
            with torch.cuda.graph(self.graph, stream=torch.cuda.Stream()):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


def gated_step(opt, gn):
    """Skip a non-finite update without a host read: zero the gradients on the GPU and gate the optimizer step
    (parameters and all optimizer state unchanged); counted in the log column nonfinite."""
    finite = torch.isfinite(gn)
    NONFINITE.add_((~finite).long())
    for p in pi.parameters():
        if p.grad is not None:
            p.grad.copy_(torch.where(finite, p.grad, 0.0))
    if isinstance(opt, torch.optim.Optimizer):
        opt.found_inf = (~finite).float()  # the fused kernel skips the step and undoes the step count
        try:
            opt.step()
        finally:
            opt.found_inf = None
    else:
        opt.step(ok=finite)


def _rot_vee(M):
    """(..., 3, 3) -> (..., 3): the axial vector of M - M^T."""
    return torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1)


def _gc_coords(g, R, scale):
    """--v_gcons: a state-shaped tuple as one vector times the per-coordinate scales; the rotation part as its pairing with
    body-frame rotations (tangent to SO(3))."""
    parts = (g[0], _rot_vee(R.transpose(-1, -2) @ g[1]), *g[2:])
    return torch.cat([p.flatten(1) for p in parts], -1) * scale


def _gc_scale(S_c, B):
    """--v_gcons: per-coordinate std of the one-step changes along the imagined windows (rotations as rotation vectors)."""
    xs = [x.view(HZ + 1, B, *x.shape[1:]) for x in S_c]
    d = (xs[0][1:] - xs[0][:-1], 0.5 * _rot_vee(xs[1][:-1].transpose(-1, -2) @ xs[1][1:]), *(x[1:] - x[:-1] for x in xs[2:]))
    return torch.cat([v.flatten(2) for v in d], -1).flatten(0, 1).std(0).clamp(min=1e-6)


def value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat, kp_dp_all=None, kp_dR_all=None,
                       root_offset=None):
    """--v_gcons: grad_{S_k} G_k for k = 1..H-1, G_k the imagined return from S_k bootstrapped with V(S_H): the BPTT state
    gradients of the policy loss (retained on Ss) minus the direct terms of the reward and soft termination at S_k (they
    belong to the step into S_k), over gamma^k c_k. Returns the state-shaped targets ((H-1) B rows) and a mask c_k > 0.5."""
    H, B = r.shape
    n = (H - 1) * B
    with torch.no_grad():
        G, Gs = v_boot.detach().float(), []
        for t in range(H - 1, 0, -1):
            G = r[t].detach() + args.gamma * (1 - d[t].detach()) * G
            Gs.append(G)
        Gk = torch.stack(Gs[::-1])  # G_1 .. G_{H-1}
        ct = c_t.detach()
        disc = args.gamma ** torch.arange(H, device=dev, dtype=torch.float32).unsqueeze(-1)
        w_r = (disc * ct)[:-1].flatten()  # reward at S_{t+1}: gamma^t c_t
        w_d = (args.gamma * disc * ct)[:-1].flatten() * Gk.flatten()  # termination at S_{t+1}: gamma^{t+1} c_t G_{t+1}
        ck = (disc * ct)[1:]  # gamma^k c_k
    S_leaf = tuple(x[:n].detach().requires_grad_() for x in S_all)
    rl, dl = reward_term(
        S_leaf,
        f_all[:n],
        A_flat[:n].detach(),
        Ap_flat[:n].detach(),
        None if kp_dp_all is None else kp_dp_all[:n],
        None if kp_dR_all is None else kp_dR_all[:n],
        None if root_offset is None else root_offset[:n],
    )
    loc = torch.autograd.grad((w_r * rl - w_d * dl).sum(), S_leaf, allow_unused=True)
    out = []
    for i in range(6):
        cs = torch.stack([Ss[k][i].grad if Ss[k][i].grad is not None else torch.zeros_like(Ss[k][i]) for k in range(H - 1)])
        cs = -B * cs.flatten(0, 1) - (loc[i] if loc[i] is not None else 0)
        out.append(cs / ck.flatten().clamp(min=1e-3).view(-1, *[1] * (cs.dim() - 1)))
    return tuple(out), (ct[1:] > 0.5).float().flatten()


def gcons_loss(S, f, xi_n, g, T, m, scale):
    """--v_gcons on a minibatch of states: a surrogate whose parameter gradient is that of the relative squared error of
    grad_s V (double backward through the critic MLP only: the critic-input Jacobian enters by central differences along
    the error's direction), the error and the masked mean cosine to the target."""
    S = tuple(x.detach().requires_grad_() for x in S)
    X = critic_input_c(S, f, xi_n, g)
    Xl = X.detach().requires_grad_()
    u = torch.autograd.grad(critic(Xl).sum(), Xl, create_graph=True)[0]
    gS = torch.autograd.grad(X, S, grad_outputs=u.detach(), allow_unused=True)
    gS = tuple((x if x is not None else torch.zeros_like(s)).detach().requires_grad_() for x, s in zip(gS, S))
    R = S[1].detach()
    zt = _gc_coords(T, R, scale)
    diff = _gc_coords(gS, R, scale) - zt
    msum = m.sum().clamp(min=1)
    den_raw = (m * (zt**2).sum(-1)).sum() / msum
    den = den_raw
    if args.gc_den_floor > 0:
        d = den_raw.detach()
        GC_DEN_REF.copy_(torch.where(GC_REF_ON > 0, torch.where(GC_DEN_REF > 0, 0.99 * GC_DEN_REF + 0.01 * d, d), GC_DEN_REF))
        den = torch.where(GC_REF_ON > 0, den_raw, torch.maximum(den_raw, args.gc_den_floor * GC_DEN_REF))
    err = (m * (diff**2).sum(-1)).sum() / msum / den.clamp(min=1e-12)
    e = torch.autograd.grad(err, gS)
    with torch.no_grad():
        eps = 0.05 / _gc_coords(e, R, 1 / scale).norm(dim=-1).clamp(min=1e-12)
        shift = lambda sg: tuple(x + sg * eps.view(-1, *[1] * (x.dim() - 1)) * ex for x, ex in zip(S, e))  # noqa: E731
        Je = (critic_input_c(shift(1), f, xi_n, g) - critic_input_c(shift(-1), f, xi_n, g)) / (2 * eps.unsqueeze(-1))
        zg = diff + zt
        cos = (m * (zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp(min=1e-12)).sum() / m.sum().clamp(min=1)
    return (u * Je).sum(), err.detach(), cos, den_raw.detach()


CS = {}  # the policy step's imagined windows for the critic fit


def policy_step():
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    B = args.pi_batch
    loc_state = s.get("loc_state")
    if args.temporal_loc:
        loc_pert, loc_pert_h = None, h["loc_pert"]
    else:
        loc_pert = mdp.sample_loc_pert(B, dev) if args.global_err == "anchor" else None
        loc_pert_h = loc_pert.unsqueeze(1).expand(B, Hh, 6) if loc_pert is not None else None
    dp = dR = None
    if args.consistent_kp_edits:
        G_all, Z_all, kp_dp, kp_dR = _imag_goals(f)
        dp, dR = kp_dp, kp_dR
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"], loc_pert=loc_pert_h,
                         kp_dp=None if dp is None else dp[:, None],
                         kp_dR=None if dR is None else dR[:, None])
    o_hist = mdp.add_noise(o_hist)
    if args.stance_zero_vxy:
        o_hist = stance.apply_prior(o_hist, h["stance_ticks"])
        STANCE_DIAG[3].add_((h["stance_ticks"][:, -1] >= 10).float().mean())
        imagined_zero = []
    o_hist0 = o_hist
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    if not args.consistent_kp_edits:
        G_all, Z_all, kp_dp, kp_dR = _imag_goals(f)
    g0, g = G_all[0], G_all[HZ]
    S0 = S
    Ss, As, Aps, Fs = [], [], [], []
    if GRIP:  # the object follows the imagined hands; its state enters the world model's (and critic's) context
        gst, gc, gzh, gvz = grip_start(S, xi)
        XNs, RG = [], []
    if LOAD is not None:
        # Match the simulator's pulse clock, even across a load/unload edge.
        # Only the dynamics and value models use this privileged context.
        step = buffer.data["ep_step"][buffer._row(s["age"]), s["env"]].long()
        payload = layout.get(xi, "payload") if "payload" in layout.slices else None
        contexts = xi.expand(HZ + 1, -1, -1).clone()
        contexts[..., layout.slices["wrist_force"]] = LOAD.rollout(s["env"], f, step, payload, HZ)
        load_n = normalize_xi(contexts)
    for t in range(HZ):
        Aps.append(a_prev)
        if LOAD is not None:
            xi_n = load_n[t]
        if GRIP:
            xi_n = normalize_xi(grip_xi(xi, gst, gzh, gvz))
            XNs.append(xi_n)
        S, a_prev, o_hist, f, loc_state = imag_step(
            S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t], loc_pert, dp, dR, loc_state)
        if args.stance_zero_vxy and t + 1 < HZ:
            imagined_zero.append(loc_state[:, -1])
        if GRIP:
            gst, gc, gzh, gvz, rg = grip_imag(gst, gc, S)
            RG.append(rg)
        Ss.append(S), As.append(a_prev), Fs.append(f)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    f_all = flat(Fs)
    A_flat, Ap_flat = flat(As), flat(Aps)
    kp_dp_all = None if kp_dp is None else kp_dp.unsqueeze(0).expand(HZ, B, 4, 3).reshape(HZ * B, 4, 3)
    kp_dR_all = None if kp_dR is None else kp_dR.unsqueeze(0).expand(HZ, B, 5, 3, 3).reshape(HZ * B, 5, 3, 3)
    root_offset = None
    if args.root_window:
        start_step = buffer.data["ep_step"][buffer._row(s["age"]), s["env"]]
        root_offset = buffer.root_offsets(motion, s["age"], s["env"], start_step, HZ).flatten(0, 1)
    r, d = reward_term(S_all, f_all, A_flat, Ap_flat, kp_dp_all, kp_dR_all, root_offset, bool(args.w_support_margin))
    r, d = r.view(HZ, B), d.view(HZ, B)
    if GRIP:
        r_g = torch.stack(RG)
        r = r + r_g
        GRIP_DIAG[1].copy_(r_g.detach().sum(0).mean() / HZ / 0.1)
        xi_n = normalize_xi(grip_xi(xi, gst, gzh, gvz))
        XNs.append(xi_n)
    if LOAD is not None:
        xi_n = load_n[HZ]
    v_boot = V(critic_input_c(S, f, xi_n, g))
    if GRIP:
        xi_n = torch.stack(XNs)  # (H + 1, B, D) for the critic fit; the start context for --sil
        xi_n0 = XNs[0]
    elif LOAD is not None:
        xi_n, xi_n0 = load_n, load_n[0]
    else:
        xi_n0 = xi_n
    # survival products as a loop (cumprod's backward reads the host)
    J, c_t, c = actor_objective(r, d, v_boot, args.gamma, loop_cumprod=True)
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    loss = -J.mean()
    if args.stance_zero_vxy or args.foot_drift_aux:
        STANCE_DIAG[2].add_(1)
    if args.stance_zero_vxy and HZ > 1:
        STANCE_DIAG[4].add_((torch.stack(imagined_zero) >= 10).float().mean())
    if args.foot_drift_aux:
        drift, active, starts = drift_penalty(mdp, fixed_stance, buffer, s, S_all, f_all, c_t, args.gamma)
        auxiliary = args.foot_drift_aux * drift
        if not GC_ON:
            loss = loss + auxiliary
        STANCE_DIAG[5].add_(starts)
        STANCE_DIAG[6].add_(active)
        STANCE_DIAG[7].add_(drift.detach())
    if args.sil > 0:
        G_rec, rec_ok, a_rec = real_returns(s, xi_n0)
        g0_sil = motion.goal(s["f"], K) if (kp_dp is not None or kp_dR is not None) else g0
        with torch.no_grad():
            A = (G_rec - V(critic_input_c(S0, s["f"], xi_n0, g0_sil))) * rec_ok
            SIL_DIAG[0].copy_((A > 0).float().sum() / rec_ok.sum().clamp(min=1))
            wgt = torch.clamp(A / (A.abs().mean() + 1e-6), 0, args.sil_wmax)
        l_sil = (wgt * (((As[0] - a_rec) * ALPHA) ** 2).mean(-1)).mean()
        loss = loss + args.sil * l_sil
        SIL_DIAG[1].copy_(l_sil.detach())
    if args.kp_aux > 0:
        # Joint labels describe the original, unpadded clip only.
        aux_goal = motion.goal(s["f"], K) if args.consistent_kp_edits else G_all[0]
        q_hat = pi.aux(pi.latent(o_hist0, aux_goal))
        l_kp = motion.joint_aux_loss(s["f"], K, q_hat, Q0)
        loss = loss + args.kp_aux * l_kp
        KP_DIAG[0].copy_(l_kp.detach().sqrt())
    if GRIP:  # the load estimator: regression on the recorded object state (the step into the start state)
        y = grip.est_targets(s["xi"][:, GSL])
        e2 = ((pi.estimate(o_hist0) - y) ** 2).mean(0)
        loss = loss + args.grip_est * e2.mean()
        on = s["xi"][:, grip.XI_ON]
        GRIP_DIAG[0].copy_(on.mean())
        GRIP_DIAG[2:5].copy_(e2.detach().sqrt())
        GRIP_DIAG[5].copy_((on * y[:, 0].abs()).sum() / on.sum().clamp(min=1) * 50)
    if GC_ON:
        for St in Ss[:-1]:
            for x in St:
                x.retain_grad()
    opt_pi.zero_grad(set_to_none=True)
    # value_grad_targets consumes retained state gradients from the base objective.
    # Materialize them before the auxiliary can write any gradients to the trajectory.
    loss.backward(retain_graph=bool(args.foot_drift_aux and GC_ON))
    if GC_ON:
        gc_T, gc_m = value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat, kp_dp_all, kp_dR_all,
                                       root_offset)
        if args.foot_drift_aux:
            auxiliary.backward()
            loss = loss.detach() + auxiliary.detach()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    if args.pi_clip_value > 0:
        nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
    gated_step(opt_pi, gn)
    if pi_avg is not None:
        if int(pi_avg.n_averaged) > 0:
            ema_update()
        else:
            pi_avg.update_parameters(pi)
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    CS.update(S0=S0, Ss=[tuple(x.detach() for x in St) for St in Ss], f0=s["f"], Fs=Fs, G_all=G_all, xi_n=xi_n,
              rews=rews, dones=dones, gc=(gc_T, gc_m) if GC_ON else None)  # fmt: skip
    return loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()


def critic_fit():
    """GAE(lambda) targets over the imagined transitions of the last policy step; minibatch fit of the critic."""
    S0, Ss, Fs, G_all, xi_n, rews, dones = (CS[k] for k in ("S0", "Ss", "Fs", "G_all", "xi_n", "rews", "dones"))
    B = S0[0].shape[0]
    v_loss = torch.zeros(())
    with torch.no_grad():
        S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss])), 0).flatten(0, 1) for i in range(6))
        f_c = torch.cat((CS["f0"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
        g_c = G_all.flatten(0, 1)
        xi_c = xi_n.flatten(0, 1) if xi_n.dim() == 3 else xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
        X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
    critic.norm.update(X)
    with torch.no_grad():
        if args.v_clip > 0:
            v_raw = critic(X)
            V_SAT.mul_(0.98).add_(0.02 * (v_raw.abs() > args.v_clip).float().mean())
        if args.v_clip_raw:
            targets = _clip_v(gae_targets_c(v_raw, rews, dones))
        else:
            targets = gae_targets_c(V(X), rews, dones)  # (H, B)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    n = Xf.shape[0]
    mb = n // args.critic_minibatches
    if GC_ON:
        gc_T, gc_m = CS["gc"]
        gc_scale = _gc_scale(S_c, B)
        gc_S = tuple(x[B : HZ * B] for x in S_c)  # S_1 .. S_{H-1}
        gc_f, gc_xi, gc_g = f_c[B : HZ * B], xi_c[B : HZ * B], g_c[B : HZ * B]
    for ep in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            v_loss = critic_loss_c(Xf[idx], Yf[idx])
            v_tot = v_loss
            if GC_ON and ep < args.v_gcons_epochs:
                gi = torch.randint(0, gc_m.shape[0], (min(args.v_gcons_n, gc_m.shape[0]),), device=dev)
                sur, gc_err, gc_cos, gc_den = gcons_loss(tuple(x[gi] for x in gc_S), gc_f[gi], gc_xi[gi], gc_g[gi],
                                                 tuple(x[gi] for x in gc_T), gc_m[gi], gc_scale)
                v_tot = v_tot + args.v_gcons * sur
                GC_DIAG[0].copy_(gc_err), GC_DIAG[1].copy_(gc_cos), GC_DIAG[2].copy_(gc_den)
            opt_v.zero_grad(set_to_none=True)
            v_tot.backward()
            vgn = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            if args.v_guard > 0:  # skip a minibatch step whose loss is far above its running mean (or not finite)
                l = v_loss.detach()
                ok = torch.isfinite(l) & torch.isfinite(vgn) & ((V_EMA <= 0) | (l < args.v_guard * V_EMA))
                V_SKIP.add_((~ok).float())
                V_EMA.copy_(torch.where(ok, torch.where(V_EMA > 0, 0.99 * V_EMA + 0.01 * l, l), V_EMA))
                opt_v.gflat.copy_(torch.where(ok, opt_v.gflat, 0.0))
                opt_v.step(ok=ok)
            else:
                opt_v.step()
    return (v_loss.detach(),)


def policy_update():
    pl, ir, gn, surv = policy_step()
    (vl,) = critic_fit()
    return pl, vl, ir, gn, surv


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(robot)
# the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
mdp.reward, mdp.termination, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.termination), torch.compile(mdp.obs)
motion.goal = torch.compile(motion.goal)
env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset,
                  max_episode_steps=args.max_episode_steps, div_k=args.div_k, div_tau=args.div_tau, synth_ratio=args.synth_ratio,
                  aux_dr=args.aux_dr, resume_mix=args.resume_mix, rd_mix=args.rd_mix, align_reset_xy=args.align_reset_xy,
                  paired_div_p=paired_div_p, wrist_load=LOAD, cancel_onset_reset=args.cancel_onset_reset)
print(f"robot: {robot.name}, policy={J}, auxiliary={robot.auxiliary_joint_names}, aux_dr={env.aux_dr}", flush=True)
env.set_act_lag(*ACT_LAG)
CKPT_AT = {int(x) for x in args.ckpt_at.split(",") if x}
PROFILE = os.environ.get("PM_PROFILE") == "1"  # time the physics substep and the phases of an iteration
PROF_T = {"collect": 0.0, "wm": 0.0, "pi": 0.0, "n": 0}
if PROFILE:
    for k in range(220):
        if k == 20:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(1.0 / 200)
    torch.cuda.synchronize()
    print(f"profile: physics substep {1000 * (time.perf_counter() - t0) / 200:.2f} ms for {args.num_envs} worlds "
          f"(write_data_to_sim + sim.step + scene.update)", flush=True)
if INIT_BINS is not None:  # --resume: the checkpoint's reset-sampler statistics (episodes already running keep their start)
    env.bin_G.copy_(INIT_BINS["bin_G"]), env.bin_fail.copy_(INIT_BINS["bin_fail"]), env.bin_w_avg.copy_(INIT_BINS["bin_w_avg"])
ALLOC = None
if args.reset_alloc != "none" or args.start_alloc != "none":
    from s0_train.engines.partymimic.mdp import MAX_STEP_REWARD
    from s0_train.engines.partymimic.spot import ClusterSGS, Cover

    alloc_kind = args.reset_alloc if args.reset_alloc != "none" else args.start_alloc
    if alloc_kind == "sgs":
        ALLOC = ClusterSGS(
            motion, dev, motion.names, target=args.sgs_target, kappa=args.sgs_kappa, temp=args.sgs_temp,
            eps=args.sgs_eps, cap=args.sgs_cap, period=args.sgs_period, start=args.cover_start,
            seed=args.seed, n_clusters=args.cover_clusters, seg=args.alloc_seg, r_max=mdp.max_step_reward(),
            floor_bins=env.div_p,
        )
        ALLOC.use_target_for_starts = args.reset_alloc == "none"
        env.alloc, env.alloc_lambda = ALLOC, (args.alloc_lambda if args.reset_alloc in ("lp", "sgs") else 0.0)
        env.alloc_last = bool(args.alloc_last)
        print(
            f"allocation (sgs): {ALLOC.U} clusters of {ALLOC.G} groups (segments of <= {args.alloc_seg} bins), "
            f"target={args.sgs_target:.2f} kappa={args.sgs_kappa:.2f} temp={args.sgs_temp:.2f} "
            f"eps={args.sgs_eps:.3f} cap={args.sgs_cap:.0%} period={args.sgs_period}; "
            f"resets {args.reset_alloc} (lambda {env.alloc_lambda}), starts {args.start_alloc}",
            flush=True,
        )
    else:
        ALLOC = Cover(motion, dev, motion.names, prior=args.motion_prior, m=args.cover_m, cap=args.cover_cap,
                      maint=args.cover_maint, decay=args.cover_decay, win=args.cover_win, start=args.cover_start,
                      use_prior=bool(args.cover_prior), seed=args.seed, n_clusters=args.cover_clusters,
                      seg=args.alloc_seg, r_max=mdp.max_step_reward(), floor_bins=env.div_p)
        top = ALLOC.prior.argsort(descending=True)[:5].tolist()
        ALLOC.use_target_for_starts = args.reset_alloc == "none"
        env.alloc, env.alloc_lambda = ALLOC, (args.alloc_lambda if args.reset_alloc in ("lp", "sgs") else 0.0)
        env.alloc_last = bool(args.alloc_last)
        print(f"allocation: {ALLOC.U} clusters of {ALLOC.G} groups (segments of <= {args.alloc_seg} bins), feasible share "
              f"{ALLOC.feasible_share:.3f}, {ALLOC.n_missing} clips without prior; top {args.cover_m} at <= {args.cover_cap:.0%}, "
              f"keep {args.cover_maint} x peak; resets {args.reset_alloc} (lambda {env.alloc_lambda}), starts "
              f"{args.start_alloc}; best prior: " + "; ".join(ALLOC.unit_names[u] for u in top), flush=True)  # fmt: skip
    if RESUME_CTRL is not None and "alloc" in RESUME_CTRL:
        ALLOC.load_state_dict(RESUME_CTRL["alloc"])
localization = None
if args.temporal_loc:
    from s0_train.engines.partymimic.localization import TemporalLocalization

    localization = TemporalLocalization(
        robot, kin, args.loc_drop_prob,
        registered_origin_xy=args.registered_origin_xy,
        fake_drift_prob=args.loc_fake_drift_prob,
    )
    collect_loc = torch.compile(localization.step)
    if args.stance_zero_vxy:
        collect_prior = torch.compile(_prior)
    loc_dim = localization.dim + (stance.PRIOR_DIM if args.stance_zero_vxy else 0)
    sensor_state = torch.zeros(args.num_envs, loc_dim, device=dev)
    neck_idx = J + robot.auxiliary_joint_names.index("neck_yaw_joint")
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim,
                      loc_dim=loc_dim if localization is not None else None, stance_zero_vxy=args.stance_zero_vxy)
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)


CG = {"calls": 0}  # the collection step: static tensors and the graph


@torch.no_grad()
def _collect_core():
    """One collection step incl. the episode ends (bin statistics, masked resets), on the static tensors of CG (the
    body of the collection graph)."""
    fresh = env.ep_step == 0
    if args.temporal_loc:
        p, R, _, w, q, qd = env.state()
        raw = sensor_state[:, :localization.dim] if args.stance_zero_vxy else sensor_state
        packet = collect_loc(raw, p, R, q - env.xi[:, 1:1 + J], reset=fresh,
                             ref_xy=motion.task_root(env.f)[0][:, :2],
                             neck=env.robot.data.joint_pos[:, neck_idx:neck_idx + 1])
        sensor_state.copy_(collect_prior(sensor_state, packet, env.f, w, qd, fresh) if args.stance_zero_vxy else packet)
        o = env.observe(loc_pert=sensor_state[:, :9])
        if args.stance_zero_vxy:
            o = stance.apply_prior(o, sensor_state[:, -1:])
            STANCE_DIAG[0].add_(1)
            STANCE_DIAG[1].add_((sensor_state[:, -1] >= 10).float().mean())
    else:
        o = env.observe()
    oh = CG["obs_hist"]
    oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    g = motion.goal(env.f, K)
    if not args.anchor_only:
        pi.obs_norm.update(o)
        pi.goal_norm.update(g)
    a = pi(oh_new, g)
    a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
    offset = None
    if args.root_window:
        ids = torch.arange(args.num_envs, device=dev)
        offset = buffer.root_offsets(motion, buffer.size_t, ids, env.ep_step, 1)[0]
    out = env.step_core(a, root_offset=offset)
    if args.temporal_loc:
        out["loc_state"] = sensor_state
    buffer.add_device(out)
    S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
    wm_in, wm_out, wm_inc = wm_norm_data_c(S0, S1, out["a"], out["a_prev"], out["xi"])
    wm.in_norm.update(wm_in)
    wm.out_norm.update(wm_out)
    wm.inc_norm.update(wm_inc)
    oh.copy_(oh_new)
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    core = {"done": out["done"], "term": out["term"], "f": out["f"], "r_mean": out["r"].mean() / 0.1}
    if GRIP:  # holds on, dropped among them, mean squeeze (N) and grip reward (/ 0.1) of the holds
        gs = env.grip.st
        on = gs["on"]
        n_on = on.sum().clamp(min=1)
        held = on * (1 - gs["drop"])
        core["grip"] = torch.stack((on.mean(), (on * gs["drop"]).sum() / n_on, (on * gs["N"]).sum() / n_on,
                                    (on * out["r_grip"]).sum() / n_on / 0.1, (held * (gs["N"] > 2).float()).sum() / n_on,
                                    (held * (1 - gs["sup"])).sum() / n_on))  # fmt: skip
    if ALLOC is not None:
        ALLOC.observe(out["f"], out["r"], out["term"], done=out["done"])
    out = env.step_tail_masked(out)  # writes f, ep_step, a_prev in place
    n = out["n_done"]
    nan = torch.full((), float("nan"), device=dev)
    core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    return core


@torch.no_grad()
def collect_graphed_step():
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    global obs_hist
    if CG["calls"] == 0:
        CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    CG["calls"] += 1
    if not args.collect_graph or CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()
    elif "graph" not in CG:
        torch.cuda.synchronize()
        t0 = time.time()
        CG["graph"] = torch.cuda.CUDAGraph()
        # mjlab writes simulator arrays on Warp's stream and launches Warp's own step graph, neither of which may enter a
        # torch capture: write on the capture stream, launch the step's kernels (Warp's capture_while solver loop becomes a
        # conditional node of this graph)
        setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        CG["out"] = _collect_core()
                    finally:
                        CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"cuda_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
        CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]
    buffer.advance_host()
    obs_hist = CG["obs_hist"]
    return out


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global sim_steps
    for _ in range(n_steps):
        core = collect_graphed_step()
        sim_steps += args.num_envs
        stats["r"].append(core["r_mean"].clone())
        if GRIP:
            stats.setdefault("grip", []).append(core["grip"].clone())
        # every step appends; steps without an ended episode carry NaN means (skipped in the log)
        for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
            stats[k_s].append(core[k_c].clone())


assert not env.push_enabled, "the collection graph: no pushes"
# the replay buffer keeps its fill level on the device, so the captured sampling follows it: capture at once
buffer.use_device_ptr(device_size=True)


def _to_device(obj, d: str):
    """A shallow copy of obj with its tensor attributes (and lists / tuples of tensors) on device d."""
    out = copy.copy(obj)
    for k, v in vars(obj).items():
        if torch.is_tensor(v):
            setattr(out, k, v.to(d))
        elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(x) for x in v):
            setattr(out, k, type(v)(x.to(d) for x in v))
    return out


def wire_dtypes(m: nn.Module, tensors: list) -> list:
    """--pipeline: the dtype each tensor crosses between the GPUs in: bf16 for the Linear weights and biases when the MLPs
    run under bf16 autocast (they only enter its bf16 matmuls, so the receiver computes the same), else their own."""
    lin = {id(p) for mod in m.modules() if isinstance(mod, nn.Linear) for p in mod.parameters(recurse=False)}
    bf16 = networks.AMP_DTYPE == torch.bfloat16
    return [torch.bfloat16 if bf16 and id(t) in lin else t.dtype for t in tensors]


_pad8 = lambda n: -n % 8  # noqa: E731  (every part starts 8-byte aligned, so it can be viewed as its dtype)


def pack(tensors: list, wire: list) -> torch.Tensor:
    parts = []
    for t, w in zip(tensors, wire):
        b = t.detach().to(w).reshape(-1).view(torch.uint8)
        parts += [b, b.new_zeros(_pad8(b.numel()))]
    return torch.cat(parts)


@torch.no_grad()
def unpack(b: torch.Tensor, tensors: list, wire: list):
    """Copy the bytes b (from pack) into tensors."""
    o = 0
    for t, w in zip(tensors, wire):
        n = t.numel() * w.itemsize
        t.copy_(b[o : o + n].view(w).view(t.shape))
        o += n + _pad8(n)


class Link:
    """--pipeline: a message from one GPU to the other through pinned host memory, on side streams of both GPUs, so the
    transfer overlaps both GPUs' work (no peer access between the GPUs; the PCIe link of one can be narrow)."""

    def __init__(self, src: str, dst: str):
        self.src, self.dst = src, dst
        self.s_src, self.s_dst = torch.cuda.Stream(src), torch.cuda.Stream(dst)
        self.host = self.buf = None
        self.arrived, self.consumed = torch.cuda.Event(), torch.cuda.Event()
        self.pending = None  # the size and metadata of a message sent and not yet received

    def send(self, b: torch.Tensor, meta=None):
        """b: uint8 on the source GPU, written by its current stream."""
        n = b.numel()
        if self.host is None or self.host.numel() < n:
            torch.cuda.synchronize(self.src), torch.cuda.synchronize(self.dst)
            self.host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            self.buf = torch.empty(n, dtype=torch.uint8, device=self.dst)
        self.s_src.wait_stream(torch.cuda.current_stream(self.src))
        self.s_src.wait_event(self.arrived)  # the host buffer is free once the last message left it
        b.record_stream(self.s_src)
        with torch.cuda.stream(self.s_src):
            self.host[:n].copy_(b, non_blocking=True)
        self.s_dst.wait_stream(self.s_src)
        self.s_dst.wait_event(self.consumed)  # the destination buffer is free once the last message was read
        with torch.cuda.stream(self.s_dst):
            self.buf[:n].copy_(self.host[:n], non_blocking=True)
            self.arrived.record()
        self.pending = (n, meta)

    def recv(self, read):
        """read(bytes, meta) on the destination GPU's current stream, after the last message arrived; False if none."""
        if self.pending is None:
            return False
        n, meta = self.pending
        self.pending = None
        torch.cuda.current_stream(self.dst).wait_event(self.arrived)
        read(self.buf[:n], meta)
        self.consumed.record(torch.cuda.current_stream(self.dst))
        return True


LEARNER_FNS = ("sample_valid_starts", "real_returns", "_imag_step", "_imag_goals", "_reward_term", "_critic_input",
               "_critic_loss", "_gae_targets", "_gc_coords", "_gc_scale", "value_grad_targets", "gcons_loss",
               "gated_step", "ema_update", "policy_step", "critic_fit")  # fmt: skip


def learner_namespace():
    """--pipeline: the policy update's functions rebound to globals that name the learner GPU's copies of the world
    model, replay buffer, motion library and MDP (and the trained policy pi_l as pi); the collection and the world-model
    update keep this module's objects on cuda:0."""
    import types

    kin_l = Kinematics(robot, ldev)
    motion_l = _to_device(motion, ldev)
    motion_l.__dict__.pop("goal", None)  # the compiled method of the actor's copy
    motion_l.device = ldev
    motion_l.kin = kin_l
    motion_l.goal = torch.compile(motion_l.goal)
    mdp_l = _to_device(mdp, ldev)
    for k in ("reward", "termination", "obs"):
        mdp_l.__dict__.pop(k, None)
    mdp_l.kin, mdp_l.motion = kin_l, motion_l
    buffer_l = ReplayBuffer(args.buffer_steps, args.num_envs, ldev, J, layout.dim)
    buffer_l.use_device_ptr(device_size=True)
    L = dict(globals())
    alloc_l = None
    if ALLOC is not None and args.start_alloc in ("lp", "sgs"):
        from s0_train.engines.partymimic.alloc import LearnerStartWeights
        alloc_l = LearnerStartWeights(ALLOC.frame_group.to(ldev), ALLOC.start_numerator().to(ldev), ALLOC.v.to(ldev))
    L.update(pi=pi_l, Q0=Q0.to(ldev), wm=copy.deepcopy(wm).to(ldev), buffer=buffer_l, motion=motion_l, mdp=mdp_l, kin=kin_l,
             normalize_xi=_to_device(layout, ldev).normalize, dev=ldev, **({"ALLOC": alloc_l} if alloc_l is not None else {}))  # fmt: skip
    for name in LEARNER_FNS:
        f = globals()[name]
        inner = getattr(f, "__wrapped__", None)  # @torch.no_grad()
        g = inner or f
        g = types.FunctionType(g.__code__, L, name, g.__defaults__, g.__closure__)
        L[name] = torch.no_grad()(g) if inner is not None else g
    for name in ("imag_step", "reward_term", "critic_input_c", "gae_targets_c", "critic_loss_c"):
        L[name] = torch.compile(L[{"critic_input_c": "_critic_input", "gae_targets_c": "_gae_targets",
                                   "critic_loss_c": "_critic_loss"}.get(name, "_" + name)])  # fmt: skip
    return L


class Pipe:
    """--pipeline: in iteration k the actor (cuda:0) collects with the policy of update k - 1 and fits the world model,
    while the learner (cuda:1) updates the policy on the transitions and world model of iteration k - 1. Messages: the
    actor's new transitions, world model and observation / goal statistics to the learner; the policy to the actor, sent
    between the policy step and the critic fit."""

    def __init__(self, L: dict):
        self.buf_l, wm_l = L["buffer"], L["wm"]
        a_t = list(wm.parameters()) + list(wm.buffers()) + list(pi.buffers())
        self.a_src, self.a_dst = a_t, list(wm_l.parameters()) + list(wm_l.buffers()) + list(pi_l.buffers())
        self.a_wire = wire_dtypes(wm, list(wm.parameters())) + [t.dtype for t in a_t[len(list(wm.parameters())):]]
        alloc_l = L.get("ALLOC")
        if ALLOC is not None and alloc_l is not None and alloc_l is not ALLOC:
            num_t = ALLOC.start_numerator()
            self.a_src = self.a_src + [num_t, ALLOC.v]
            self.a_dst = self.a_dst + [alloc_l.numer, alloc_l.v]
            self.a_wire = self.a_wire + [num_t.dtype, ALLOC.v.dtype]
        self.p_src, self.p_dst = list(pi_l.parameters()), list(pi.parameters())
        self.p_wire = wire_dtypes(pi_l, self.p_src)
        self.to_l, self.to_a = Link(dev, ldev), Link(ldev, dev)

    def _actor_msg(self, n: int) -> torch.Tensor:
        """The n rows the actor wrote last, its world model and statistics, as bytes on cuda:0."""
        rows = (torch.arange(n, device=dev) + (buffer.ptr - n)) % buffer.T
        parts = []
        for x in buffer.data.values():
            b = x.index_select(0, rows).reshape(-1).view(torch.uint8)
            parts += [b, b.new_zeros(_pad8(b.numel()))]
        return torch.cat(parts + [pack(self.a_src, self.a_wire)])

    def _read_actor(self, b: torch.Tensor, meta):
        n, ptr, size = meta
        bl = self.buf_l
        rows = (torch.arange(n, device=ldev) + (ptr - n)) % bl.T
        o = 0
        for x in bl.data.values():
            k = n * x[0].numel() * x.element_size()
            x.index_copy_(0, rows, b[o : o + k].view(x.dtype).view(n, *x.shape[1:]))
            o += k + _pad8(k)
        unpack(b[o:], self.a_dst, self.a_wire)
        bl.ptr_t.fill_(ptr), bl.size_t.fill_(size)
        bl.ptr, bl.size = ptr, size

    def send_actor(self, n: int):
        n = min(n, buffer.T)
        self.to_l.send(self._actor_msg(n), (n, buffer.ptr, buffer.size))

    def recv_actor(self):
        with torch.cuda.device(ldev):
            self.to_l.recv(self._read_actor)

    def sync_actor(self, n: int):
        """The same message, copied at once (the warmup's transitions do not fit the links' buffers)."""
        n = min(n, buffer.T)
        self._read_actor(self._actor_msg(n).to(ldev), (n, buffer.ptr, buffer.size))
        torch.cuda.synchronize(ldev)

    def send_pi(self):
        with torch.cuda.device(ldev):
            self.to_a.send(pack(self.p_src, self.p_wire))

    def recv_pi(self):
        self.to_a.recv(lambda b, _: unpack(b, self.p_dst, self.p_wire))


wm_update_g = Graphed(wm_update, lambda: True)
_ready = lambda: int(pi_avg.n_averaged if pi_avg is not None else 1) > 0  # noqa: E731
if args.pipeline:
    PL = learner_namespace()
    PIPE = Pipe(PL)
    policy_step_g = Graphed(PL["policy_step"], _ready)
    # the critic fit reads the policy step's tensors: static once that step is a graph
    critic_fit_g = Graphed(PL["critic_fit"], lambda: policy_step_g.graph is not None)
else:
    policy_update_g = Graphed(policy_update, _ready)


stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if args.paired_reset and not args.resume:
    # Include the auxiliary joints that are absent from the policy state.
    first_reset = {k: getattr(env.sim.data, k)[:].detach().cpu().numpy() for k in ("qpos", "qvel")}
    first_reset["initial_f"] = env.f.detach().cpu().numpy()
collect(args.warmup_steps, stats)  # the replay buffer is not checkpointed, so a resumed run refills it too
if args.paired_reset and not args.resume:
    # Test actual first draws, independent of later state-dependent resets.
    for k in ("f", "s", "ep_step", "xi") + (("loc_state",) if args.temporal_loc else ()):
        first_reset[k] = buffer.data[k][0].detach().cpu().numpy()
    if first_reset["ep_step"].any() or not np.array_equal(first_reset["initial_f"], first_reset["f"]):
        raise RuntimeError("replay buffer no longer contains the initial reset")
    np.savez_compressed(os.path.join(args.log_dir, "first_reset.npz"), **first_reset)
    del first_reset
if args.pipeline:
    PIPE.sync_actor(args.warmup_steps)
log_path = os.path.join(args.log_dir, "train_log.csv")
log_f = open(log_path, "a")
metrics_path = os.path.join(args.log_dir, "metrics.jsonl")
metrics_f = open(metrics_path, "a")
if start_it == 0:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr"
                ",pi_lr,pi_mult,nonfinite" + (",wm_skip,v_skip" if args.wm_guard > 0 or args.v_guard > 0 else "")
                + (",v_sat" if args.v_clip > 0 else "")
                + (",al_ent,al_top1,al_n_on,al_n_cool,al_noise" if ALLOC is not None else "") + "\n")  # fmt: skip
    log_f.flush()
LOG_EXTRA = "pi_lr" in open(log_path).readline()  # lr = base LR; pi_lr = policy LR (x pi_mult)
LOG_SKIP = "wm_skip" in open(log_path).readline()
LOG_VSAT = "v_sat" in open(log_path).readline()
LOG_ALLOC = "al_ent" in open(log_path).readline()
# periodic checkpoints hold only the deployed policy (what the evaluators read) and are written by one background writer
# (a failed write is re-raised in the training loop or at the end, at most 2 queued); last.pt is written at the end
CKPT_POOL, CKPT_PENDING = ThreadPoolExecutor(max_workers=1), []


def ckpt_wait(drain=False):
    while CKPT_PENDING and (drain or CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2):
        CKPT_PENDING.pop(0).result()


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


t_start = time.time() - wall_offset
next_ckpt_s = wall_offset + args.ckpt_minutes * 60
t_log = time.time()
step_acc = 0.0
agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
# first iteration with a policy update (after --wm_only_iters); a resumed run is past it
POLICY_START = args.wm_only_iters if (start_it > 0 or args.wm_only_iters == 0) else None
DECAY_AT = [None]  # --lr_decay_ret: iteration of the trigger
if RESUME_CTRL is not None:
    DECAY_AT[0] = RESUME_CTRL["decay_at"]
    print(f"--resume: LR trigger at {DECAY_AT[0]}", flush=True)


for it in range(start_it, args.iterations):
    if it == args.gc_den_ref_it:
        GC_REF_ON.zero_()
    lr = lr_at(it)
    pi_mult = args.pi_lr_mult  # --lr_decay_ret: ramps to 1 after the trigger
    if DECAY_AT[0] is not None:
        pi_mult = args.pi_lr_mult + (1.0 - args.pi_lr_mult) * min(1.0, (it - DECAY_AT[0]) / max(args.lr_decay_len, 1))
    for o in (opt_wm, opt_pi, opt_v):
        for gparam in o.param_groups:
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(lr * (pi_mult if o is opt_pi else 1.0))
            else:
                gparam["lr"] = lr * (pi_mult if o is opt_pi else 1.0)
    if ALLOC is not None:
        ALLOC.tick(it)
    if HOOK and it in HOOK_AT:
        exec(open(HOOK).read(), globals())
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    if PROFILE:
        torch.cuda.synchronize()
        _t = time.perf_counter()
    if args.pipeline:
        PIPE.recv_pi()
    collect(n, stats)
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["collect"] += time.perf_counter() - _t
        _t = time.perf_counter()
    for _ in range(args.wm_batches):
        l, e8 = wm_update_g()
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["wm"] += time.perf_counter() - _t
        _t = time.perf_counter()
    agg["wm"].append(l), agg["wm8"].append(e8)
    if POLICY_START is None and it + 1 >= args.wm_only_iters:
        POLICY_START = args.wm_only_iters
        print(f"policy updates start at iteration {POLICY_START}", flush=True)
        open(os.path.join(args.log_dir, "policy_start.txt"), "w").write(f"{POLICY_START}\n")
    if POLICY_START is not None and it >= POLICY_START:
        n_avg0 = int(pi_avg.n_averaged) if pi_avg is not None else 0
        with torch.cuda.device(ldev):
            if args.pipeline:
                PIPE.recv_actor()
                pl, ir, gn, surv = policy_step_g()
                PIPE.send_pi()
                (vl,) = critic_fit_g()
            else:
                pl, vl, ir, gn, surv = policy_update_g()
        if pi_avg is not None and int(pi_avg.n_averaged) == n_avg0:
            pi_avg.n_averaged += 1  # ema_update (and a graph replay) does not advance the host-side counter
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
    elif args.pipeline:
        PIPE.recv_actor()
    if args.pipeline:
        PIPE.send_actor(n)
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["pi"] += time.perf_counter() - _t
        PROF_T["n"] += 1
        if PROF_T["n"] % args.log_every == 0:
            k = PROF_T["n"]
            print(f"profile it {it + 1}: collect {1000 * PROF_T['collect'] / k:.1f} ms, world model "
                  f"{1000 * PROF_T['wm'] / k:.1f} ms, policy {1000 * PROF_T['pi'] / k:.1f} ms per iteration", flush=True)
            PROF_T.update(collect=0.0, wm=0.0, pi=0.0, n=0)
    if (it + 1) % args.log_every == 0:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (NaN = no episode end)
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        now = time.time()
        wall_clock_s = now - t_start  # main-loop wall-clock (excludes startup/data loading)
        total_wall_clock_s = (now - T_PROC_START) + total_wall_offset
        wall_h = wall_clock_s / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
        extra = [lr * pi_mult, float(pi_mult), int(NONFINITE)] if LOG_EXTRA else []
        if LOG_SKIP:
            extra += [int(WM_SKIP), int(V_SKIP)]
        if LOG_VSAT:
            extra += [float(V_SAT)]
        AL_DIAG = ALLOC.diag() if ALLOC is not None else None
        if LOG_ALLOC:
            extra += [AL_DIAG[k] for k in ("ent", "top1", "n_learn", "n_stuck", "noise")]
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row + extra) + "\n")
        stance_metrics = {}
        if args.stance_zero_vxy or args.foot_drift_aux:
            nc, nz, npolicy, latest, imagined, starts, active, cost = STANCE_DIAG.tolist()
            stance_metrics = dict(stance_zero_collection=nz / max(nc, 1),
                                  stance_zero_replay=latest / max(npolicy, 1),
                                  stance_zero_imagined=imagined / max(npolicy, 1),
                                  drift_starts=starts / max(npolicy, 1),
                                  drift_active=active / max(npolicy, 1),
                                  drift_cost=cost / max(npolicy, 1))
            STANCE_DIAG.zero_()
        if args.w_support_margin:
            n, eligible, active = SUPPORT_DIAG.tolist()
            stance_metrics.update(support_imagined=int(n), support_eligible=int(eligible), support_positive=int(active))
            SUPPORT_DIAG.zero_()
        metrics_f.write(json.dumps({
            **stance_metrics,
            "iter": it + 1,
            "wall_clock_s": round(wall_clock_s, 3),
            "total_wall_clock_s": round(total_wall_clock_s, 3),
            "wall_h": round(wall_h, 6),
            "sim_steps": sim_steps,
            "wm_loss": row[3],
            "wm_err8": row[4],
            "pi_loss": row[5],
            "v_loss": row[6],
            "imag_rew": row[7],
            "pi_gradnorm": row[8],
            "imag_survival": row[9],
            "sim_rew": row[10],
            "ep_len": row[11],
            "ep_ret_norm": row[12],
            "term_frac": term_frac,
            "it_per_s": ips,
            "lr": lr,
        }) + "\n")
        metrics_f.flush()
        deadline = args.lr_decay_by > 0 and it + 1 >= args.lr_decay_by
        if args.lr_decay_ret > 0 and DECAY_AT[0] is None and (row[12] >= args.lr_decay_ret or deadline):
            DECAY_AT[0] = it + 1
            why = f"training return {row[12]:.3f} >= {args.lr_decay_ret}" if row[12] >= args.lr_decay_ret else f"deadline --lr_decay_by {args.lr_decay_by}"
            print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{args.pi_lr_mult} -> x1 over {args.lr_decay_len} its", flush=True)
        log_f.flush()
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
              f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s"
              + (" | G>V {:.2f} sil {:.4f}".format(*SIL_DIAG.tolist()) if args.sil > 0 else "")
              + (" | gcons err {:.3f} cos {:.3f} den {:.3g}".format(*GC_DIAG.tolist()) if GC_ON else "")
              + (" | stance zero {:.4f} drift {:.4f} cost {:.6f}".format(
                  stance_metrics["stance_zero_replay"], stance_metrics["drift_active"], stance_metrics["drift_cost"])
                 if args.stance_zero_vxy or args.foot_drift_aux else "")
              + (" | kp_aux rms {:.4f}".format(*KP_DIAG.tolist()) if args.kp_aux > 0 else "")
              + (" | alloc ent {ent:.2f} top {top1:.2f} on {n_learn} cooled {n_stuck}".format(**AL_DIAG)
                 + (" comp {comp_mean:.2f}[{comp_min:.2f},{comp_max:.2f}]".format(**AL_DIAG) if "comp_mean" in AL_DIAG else "")
                 if AL_DIAG is not None else "")
              + (f" | v_sat {float(V_SAT):.3f}" if args.v_clip > 0 else "")
              + (f" | skipped wm {int(WM_SKIP)} v {int(V_SKIP)}" if args.wm_guard > 0 or args.v_guard > 0 else "")
              + (" | grip on {:.3f} drop {:.3f} N {:.1f} r {:.3f} contact {:.3f} lifted {:.3f}".format(
                  *torch.stack(stats["grip"]).mean(0).tolist())
                 + " | imag on {:.3f} r {:.3f} est F {:.3f} N {:.3f} v {:.3f} |F| {:.1f}".format(*GRIP_DIAG.tolist())
                 if GRIP and stats.get("grip") else ""), flush=True)  # fmt: skip
        WM_SKIP.zero_(), V_SKIP.zero_()
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
    wall = time.time() - t_start
    out_of_time = args.max_hours is not None and wall >= args.max_hours * 3600
    timed = args.ckpt_minutes > 0 and wall >= next_ckpt_s
    if timed:
        next_ckpt_s += args.ckpt_minutes * 60
    final_ck = it + 1 == args.iterations or out_of_time
    if not final_ck and not timed and ((it + 1) % args.ckpt_every == 0 or it + 1 in CKPT_AT):
        sd = pi_avg.module.state_dict() if pi_avg is not None else pi_l.state_dict()
        _now = time.time()
        _wall_s = _now - t_start
        _tot_wall_s = (_now - T_PROC_START) + total_wall_offset
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1,
                 "wall_time": _wall_s, "wall_clock_s": _wall_s, "total_wall_clock_s": _tot_wall_s,
                 "sim_steps": sim_steps, "args": vars(args),
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        ckpt_wait()
        CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
    elif (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or timed or out_of_time:
        _now = time.time()
        _wall_s = _now - t_start
        _tot_wall_s = (_now - T_PROC_START) + total_wall_offset
        ck = {"wm": wm.state_dict(), "pi": pi_avg.module.state_dict() if pi_avg is not None else pi_l.state_dict(), "pi_live": pi_l.state_dict(), "critic": critic.state_dict(),
              "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": _wall_s, "wall_clock_s": _wall_s, "total_wall_clock_s": _tot_wall_s,
              "sim_steps": sim_steps, "args": vars(args),
              "pi_avg": pi_avg.state_dict() if pi_avg is not None else None,
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        ck["ctrl"] = {"decay_at": DECAY_AT[0],
                      "env_bins": {"bin_G": env.bin_G.cpu(), "bin_fail": env.bin_fail.cpu(), "bin_w_avg": env.bin_w_avg.cpu()}}  # fmt: skip
        if ALLOC is not None:
            ck["ctrl"]["alloc"] = ALLOC.state_dict()
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        small = {k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "wall_clock_s", "total_wall_clock_s", "sim_steps", "args", "saved_at")}
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        torch.save(small, path + ".tmp")
        os.replace(path + ".tmp", path)
    if out_of_time:
        print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
        break
ckpt_wait(drain=True)  # every background checkpoint written (a failed write raises here: non-zero exit)
CKPT_POOL.shutdown()
