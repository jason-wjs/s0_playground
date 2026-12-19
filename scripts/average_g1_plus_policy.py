"""Average matched G1+ Sparse5 seeds for export only. No resumable training state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def average(paths: list[Path], weights: list[float]) -> dict:
    """Blend the exported actor layers in float64, retaining the common frozen state."""
    if (len(paths) < 2 or len(weights) != len(paths) or not all(0 < w <= 1 for w in weights)
            or abs(sum(weights) - 1.) > 1.e-9):
        raise ValueError("Provide at least two checkpoints with positive weights summing to one")
    sources, policies = [], []
    for path, weight in zip(paths, weights, strict=True):
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            ck = torch.load(f, map_location="cpu", weights_only=True)
        args = ck["args"]
        if (args["robot"] != "unitree_g1_plus" or args["interface"] != "sparse5"
                or not args["init"] or args.get("resume")):
            raise ValueError(f"Expected a G1+ Sparse5 fine-tune in {path}")
        if not policies:
            original = args
            step = ck["iteration"]
        keys = ("init", "goal_frames", "hist", "grip", "obs_err", "ref_enc", "pi_ema")
        if ck["iteration"] != step or any(args.get(k) != original.get(k) for k in keys):
            raise ValueError(f"Different initialization, step or policy settings in {path}")
        if any(s["seed"] == args["seed"] for s in sources):
            raise ValueError(f"Duplicate seed in {path}")
        sources.append(dict(path=str(path), sha256=sha, seed=args["seed"], weight=weight))
        policies.append(ck["pi"])
        del ck

    pi = policies[0].copy()
    if not {"enc.0.weight", "dec.0.weight"} <= pi.keys() or any(p.keys() != pi.keys() for p in policies):
        raise ValueError("Mismatched policy keys")
    for k, value in pi.items():
        vals = [p[k] for p in policies]
        if any(t.shape != value.shape or t.dtype != value.dtype or not torch.isfinite(t).all() for t in vals):
            raise ValueError(f"Incompatible policy tensor {k}")
        if k.startswith(("enc.", "dec.", "aux.")):
            pi[k] = sum(t.double() * w for t, w in zip(vals, weights, strict=True)).to(value.dtype)
        elif any(not torch.equal(t, value) for t in vals):
            raise ValueError(f"Different frozen tensor {k}")
    return dict(pi=pi, args=original, iteration=step, mix=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--weights", type=float, nargs="+", help="Default: equal weights")
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    n = len(cli.checkpoints)
    result = average(cli.checkpoints, cli.weights or [1./n] * n)
    with cli.out.open("xb") as f:
        torch.save(result, f)
    print(json.dumps(result["mix"], indent=2))
