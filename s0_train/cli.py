"""Unified training CLI for s0_playground: ``s0-train``."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from s0_assets.registry import list_robots
from s0_train.curricula.presets import build_train_argv
from s0_train.interfaces.base import list_interfaces


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a whole-body humanoid controller via PartyMimic.")
    parser.add_argument("--robot", type=str, required=True, help=f"Robot name/alias ({list_robots()})")
    parser.add_argument("--interface", type=str, default="sparse5", help=f"Interface ({list_interfaces()})")
    parser.add_argument("--stage", type=int, default=1, choices=(1, 2), help="1=MoCap pretrain, 2=Agentic post-train")
    parser.add_argument("--motion-dir", "--motion_dir", dest="motion_dir", type=str, required=True)
    parser.add_argument("--log-dir", "--log_dir", dest="log_dir", type=str, required=True)
    parser.add_argument("--init", type=str, default=None, help="Checkpoint last.pt for Stage-2 post-training")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint last.pt to resume")
    parser.add_argument("--iterations", type=int, default=None, help="Override iteration count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true", help="Fast smoke-test hyperparameters for workstation debug")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved engine command and exit")
    args, unknown = parser.parse_known_args()

    engine_argv = build_train_argv(
        robot=args.robot,
        interface=args.interface,
        stage=args.stage,
        motion_dir=args.motion_dir,
        log_dir=args.log_dir,
        init_ckpt=args.init,
        resume_ckpt=args.resume,
        debug=args.debug,
        iterations=args.iterations,
        seed=args.seed,
        extra_args=unknown,
    )
    cmd = [sys.executable, "-m", "s0_train.engines.partymimic.train", *engine_argv]
    print("[s0-train]", " ".join(cmd), flush=True)
    if args.dry_run:
        return
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
