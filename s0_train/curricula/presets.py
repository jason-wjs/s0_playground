"""Training presets for full H100 runs vs fast single-GPU debug smoke tests."""

from __future__ import annotations

from s0_assets.registry import get_robot_spec
from s0_train.interfaces.base import get_interface


def build_train_argv(
    *,
    robot: str,
    interface: str,
    stage: int,
    motion_dir: str,
    log_dir: str,
    init_ckpt: str | None = None,
    resume_ckpt: str | None = None,
    debug: bool = False,
    iterations: int | None = None,
    seed: int = 0,
    extra_args: list[str] | None = None,
) -> list[str]:
    spec = get_robot_spec(robot)
    iface = get_interface(interface)

    if stage not in (1, 2):
        raise ValueError(f"stage must be 1 or 2, got {stage}")
    if stage == 2 and not init_ckpt and not resume_ckpt:
        raise ValueError("Stage 2 (Agentic-Editing Post-Training) requires --init <stage1/last.pt>")

    argv: list[str] = [
        "--robot", spec.name,
        "--motion_dir", motion_dir,
        "--log_dir", log_dir,
        "--seed", str(seed),
        "--goal_frames", str(iface.goal_frames),
        "--hist", str(iface.history_steps),
    ]

    if stage == 1:
        argv.extend(iface.stage1_args)
        default_iters = 12000 if not debug else 80
    else:
        argv.extend(iface.stage2_args)
        default_iters = 6000 if not debug else 60

    argv.extend(["--wrist_payload", str(spec.morphology.wrist_payload_kg)])

    if debug:
        # Fast single-GPU smoke test (verifies MuJoCo-Warp, World Model, BPTT, Critic, and checkpoints)
        argv.extend([
            "--num_envs", "256",
            "--buffer_steps", "128",
            "--warmup_steps", "16",
            "--wm_batch", "512",
            "--pi_batch", "512",
            "--wm_batches", "2",
            "--v_gcons_n", "512",
            "--div_k", "4",
            "--log_every", "20",
            "--ckpt_every", "40",
        ])
        if stage == 1 and iface.engine_interface == "sparse5":
            argv.extend(["--kp_steps", "200"])

    target_iters = iterations if iterations is not None else default_iters
    argv.extend(["--iterations", str(target_iters), "--lr_decay_iters", str(target_iters)])
    if init_ckpt:
        argv.extend(["--init", init_ckpt])
    if resume_ckpt:
        argv.extend(["--resume", resume_ckpt])
    if extra_args:
        argv.extend(extra_args)
    return argv
