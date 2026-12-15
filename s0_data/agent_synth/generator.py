"""agent_synth 3.0 CLI entry point (``s0-synth``) for Object-Centric Loco-Manipulation synthesis.

Dispatches directly to ``s0_data/agent_synth/roto_solver.py`` inside the isolated
``third_party/roto`` Python environment with single-threaded BLAS/OpenMP pinning.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from s0_data.agent_synth.dsl import FAMILIES, FAMILY_STAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
ROTO_PYTHON = REPO_ROOT / "third_party" / "roto" / ".venv" / "bin" / "python"
ROTO_SOLVER_SCRIPT = Path(__file__).resolve().parent / "roto_solver.py"

CLIP_TYPES: tuple[str, ...] = ("static_hold", "crouch", "narrow_stance", "single_leg")
_STAGE_ALIASES: dict[str, tuple[str, str]] = {
    "static_hold": ("static_balance", "static_hold_bimanual"),
    "crouch": ("crouch_reach", "crouch_pick_place"),
    "narrow_stance": ("static_balance", "narrow_stance_reach"),
    "single_leg": ("static_balance", "single_leg_balance"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="s0-synth",
        description="Synthesize physically verified loco-manipulation trajectories via roto whole-trajectory SQP.",
    )
    parser.add_argument("--robot", type=str, required=True, help="Target robot name or alias.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for synthetic .npz clips.")
    parser.add_argument(
        "--num-clips-per-type",
        type=int,
        default=4,
        help="Number of clips to synthesize per family/stage (default: 4).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--fps", type=float, default=30.0, help="Output clip FPS (default: 30.0).")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes (default: 1).")
    parser.add_argument(
        "--families",
        "--clip-types",
        dest="clip_types",
        nargs="+",
        default=None,
        help=f"Subset of families ({', '.join(FAMILIES)}) or explicit family:stage specs.",
    )
    parser.add_argument("--dev-fraction", type=float, default=0.0, help="Fraction reserved for development.")
    parser.add_argument(
        "--heldout-fraction",
        type=float,
        default=0.15,
        help="Fraction of clips per family assigned to heldout_synth_manifest.json (default: 0.15).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing clips instead of resuming.",
    )
    return parser


def _dispatch_roto_solver(args: argparse.Namespace) -> None:
    if not ROTO_PYTHON.is_file():
        raise FileNotFoundError(
            f"roto Python environment not found at {ROTO_PYTHON}. "
            "Initialize it with: git submodule update --init third_party/roto && (cd third_party/roto && uv sync)"
        )

    raw_types = list(args.clip_types) if args.clip_types else list(FAMILIES)
    has_explicit_stage = any((t in _STAGE_ALIASES or ":" in t) for t in raw_types)
    cmd = [
        str(ROTO_PYTHON),
        str(ROTO_SOLVER_SCRIPT),
        "--robot",
        str(args.robot),
        "--output-dir",
        str(args.output_dir.expanduser().resolve()),
        "--num-clips-per-type",
        str(int(args.num_clips_per_type)),
        "--seed",
        str(int(args.seed)),
        "--fps",
        str(float(args.fps)),
        "--workers",
        str(int(args.workers)),
        "--heldout-fraction",
        str(float(args.heldout_fraction)),
        "--dev-fraction",
        str(float(args.dev_fraction)),
    ]

    if has_explicit_stage:
        stage_specs: list[str] = []
        for t in raw_types:
            if t in _STAGE_ALIASES:
                fam, stg = _STAGE_ALIASES[t]
                spec_str = f"{fam}:{stg}:{t}"
            elif ":" in t:
                spec_str = t
            elif t in FAMILIES:
                spec_str = f"{t}:{FAMILY_STAGES[t][0]}:{t}"
            else:
                raise ValueError(f"Unknown family/stage {t!r}; expected one of {FAMILIES} or {CLIP_TYPES}")
            if spec_str not in stage_specs:
                stage_specs.append(spec_str)
        cmd.extend(["--stage-specs", *stage_specs])
    else:
        families: list[str] = []
        for t in raw_types:
            if t not in FAMILIES:
                raise ValueError(f"Unknown family {t!r}; expected one of {FAMILIES}")
            if t not in families:
                families.append(t)
        cmd.extend(["--families", *families])

    if args.overwrite:
        cmd.append("--overwrite")

    env = dict(os.environ)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[k] = "1"
    subprocess.run(cmd, check=True, env=env)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _dispatch_roto_solver(args)


if __name__ == "__main__":
    main()
