"""Deterministic synthetic clip assignments independent of corpus size."""

from __future__ import annotations

import hashlib
import math
from typing import Literal


def assign_split(
    clip_idx: int, heldout_fraction: float, dev_fraction: float = 0.0
) -> Literal["train", "dev", "heldout"]:
    """Preserve the v3 heldout stride and sample dev from the remaining indices."""
    h, d = float(heldout_fraction), float(dev_fraction)
    if not (0 <= h <= 1 and 0 <= d <= 1 and h + d <= 1):
        raise ValueError("Expected nonnegative heldout and dev fractions summing to at most one")
    if h == 1:
        return "heldout"
    rank = clip_idx
    if h > 0:
        stride = max(2, round(1 / h))
        eff_h = 1.0 / stride
        if d > 0 and h + d < 1.0 and eff_h + d >= 1.0:
            raise ValueError(
                f"heldout_fraction={h} quantizes to stride={stride} (effective {eff_h:.3f}), "
                f"leaving no training remainder for dev_fraction={d}; reduce heldout_fraction or dev_fraction"
            )
        if clip_idx % stride == 1:
            return "heldout"
        rank -= (clip_idx + stride - 2) // stride
        d /= 1 - eff_h
    if h + dev_fraction == 1 or d >= 1:
        return "dev"
    # Keep the first eligible clip for training, the next for development.
    if rank > 0 and math.ceil(rank * d) > math.ceil((rank - 1) * d):
        return "dev"
    return "train"


def deterministic_job_seed(base_seed: int, tag: str, clip_idx: int) -> int:
    """Stable per-job seed independent of clip count or family ordering."""
    payload = f"{int(base_seed)}:{tag}:{int(clip_idx)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") & 0x7FFFFFFF
