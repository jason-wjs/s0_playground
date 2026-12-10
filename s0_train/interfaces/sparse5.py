"""Built-in controller interfaces: ``sparse5`` (primary Agentic WBC) and ``joint`` (dense baseline)."""

from __future__ import annotations

from .base import ControllerInterfaceSpec, register_interface

SPARSE5 = register_interface(
    ControllerInterfaceSpec(
        name="sparse5",
        engine_interface="sparse5",
        description=(
            "51D/frame morphology-agnostic sparse keypoint interface "
            "(pelvis 9D, torso ori 6D, L/R wrists 9D x 2, L/R ankles 9D x 2) + 27D FK error block. "
            "Stage 1: MoCap pretrain (PartyMimic). Stage 2: Agentic-Editing Post-Training (SparseToBody)."
        ),
        goal_frames=10,
        history_steps=10,
        stage1_args=(
            "--interface", "sparse5",
            "--kp_skip",
            "--kp_aux", "1.0",
            "--wrist_kernel", "0.5",
            "--wrist_ori_kernel", "0.5",
            "--wrist_frame", "pelvis",
            "--act_lag", "1,4",
            "--dr_kp", "0.85,1.15",
            "--dr_kd", "0.85,1.15",
            "--dr_solref", "0.01,0.03",
            "--dr_armature", "0.8,1.2",
            "--dr_damping", "0.8,1.2",
            "--contact_reward", "0.25",
            "--contact_floor",
            "--future_pad_prob", "0.15",
        ),
        stage2_args=(
            "--interface", "sparse5",
            "--kp_skip",
            "--kp_steps", "0",
            "--kp_aux", "0.5",
            "--lr", "1e-4",
            "--pi_lr_mult", "1.0",
            "--lr_decay_ret", "0",
            "--lr_decay_by", "0",
            # Balanced Stage-2 Agentic-Editing Post-Training recipe (verified on A3 Closed-Chain 7/7 Hard Gates + 6.8mm agent_synth_v2)
            "--w_body_scale", "0.70",
            "--w_root_xy_scale", "0.65",
            "--wrist_kernel", "1.2",
            "--wrist_std", "0.04",
            "--wrist_ori_kernel", "0.8",
            "--wrist_ori_std", "0.25",
            "--wrist_frame", "pelvis",
            "--w_ankle", "1.0",
            "--ankle_std", "0.04",
            "--w_ankle_ori", "0.6",
            "--ankle_ori_std", "0.25",
            "--foot_stance", "0.5",
            "--w_foot_slip", "2.0",
            "--w_stillness", "0.3",
            "--stillness_gate_m", "0.04",
            "--contact_reward", "0.25",
            "--contact_floor",
            "--act_lag", "1,4",
            "--dr_kp", "0.85,1.15",
            "--dr_kd", "0.85,1.15",
            "--dr_solref", "0.01,0.03",
            "--dr_armature", "0.8,1.2",
            "--dr_damping", "0.8,1.2",
            "--future_pad_prob", "0.25",
            "--synth_ratio", "0.12",
            "--kp_perturb_pos", "0.012",
            "--kp_perturb_ori", "0.04",
        ),
        extra_meta={"dim_per_frame": "51", "err_dim": "27"},
    )
)

JOINT = register_interface(
    ControllerInterfaceSpec(
        name="joint",
        engine_interface="joint",
        description="Dense joint-space whole-body motion tracking baseline.",
        goal_frames=10,
        history_steps=10,
        stage1_args=(
            "--interface", "joint",
            "--wrist_kernel", "0.5",
            "--wrist_ori_kernel", "0.5",
            "--act_lag", "1,4",
            "--contact_reward", "0.25",
            "--contact_floor",
        ),
        stage2_args=(
            "--interface", "joint",
            "--lr", "1e-4",
            "--pi_lr_mult", "1.0",
            "--lr_decay_ret", "0",
            "--lr_decay_by", "0",
        ),
    )
)
