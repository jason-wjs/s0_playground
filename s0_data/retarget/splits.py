"""Deterministic, group-stratified train/heldout split generator for ECHO G1 catalogs.

Reads ``dataset_catalog.csv`` (filtering ``use_for_training == True``), classifies clips into
canonical subsets (``lafan1``, ``100style``, ``bones_seed``, ``motion_decode``, ``augmentation``),
groups clips by original capture (handling nested ``.../motion.npz`` dirs, mirror suffixes
``_M`` / ``_mirror``, segment/window/chunk tags, and wrapper directory prefixes), unions rows
sharing any non-empty ``sha256`` via disjoint-set union-find, and produces zero-leakage
``train.json`` and ``heldout.json`` manifests with hard invariants.

Usage::

    python -m s0_data.retarget.splits --catalog dataset_catalog.csv --output-dir splits/ --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

CANONICAL_SUBSETS: tuple[str, ...] = (
    "lafan1",
    "100style",
    "bones_seed",
    "motion_decode",
    "augmentation",
)

REQUIRED_STRATA: tuple[str, ...] = (
    "lafan1",
    "100style",
    "bones_seed",
    "motion_decode",
)

DEFAULT_HELDOUT_TARGETS: dict[str, int] = {
    "lafan1": 8,
    "100style": 40,
    "bones_seed": 100,
    "motion_decode": 100,
}

_MOTION_DECODE_PREFIXES: tuple[str, ...] = (
    "Qingtong_decoder_1000",
    "segmented_clean_20261022",
    "elbow_clean_20261022",
    "torso_thigh_clean_20261025",
    "manual_clean_20261022",
)

_WRAPPER_PREFIXES: frozenset[str] = frozenset(
    {
        "augmentation",
        "motion_data_full",
        "AMASS_LAFAN_Qingtong",
        "sonic_filtered",
        "100style",
        *_MOTION_DECODE_PREFIXES,
    }
)

# Strip compound motion file extensions before capture-suffix normalization.
_MOTION_EXT_RE = re.compile(r"(?:\.motion)?\.(?:npz|npy|pkl|bvh)$", re.IGNORECASE)

# Strip trailing segment/frame-window/chunk/mirror tags iteratively so all derived clips of one capture share a group.
_CAPTURE_SUFFIX_RE = re.compile(
    r"(?:__seg\d+_f\d+_\d+|__seg[^/]*|__\d+_\d+|__c\d+|_M|_[Mm][Ii][Rr][Rr][Oo][Rr](?:[Ee][Dd])?)$"
)


def classify_subset(motion_path: str) -> str:
    """Classify an ECHO motion relative path into its canonical subset."""
    norm = motion_path.replace("\\", "/").lstrip("./")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return "other"

    # Check augmentation first so augmented copies under augmentation/... never leak into clean subsets.
    if parts[0] == "augmentation" or "augmentation" in parts[:-1]:
        return "augmentation"
    if norm.startswith("motion_data_full/AMASS_LAFAN_Qingtong/") or "AMASS_LAFAN_Qingtong" in parts[:-1]:
        return "lafan1"
    if parts[0] == "100style" or "100style" in parts[:-1]:
        return "100style"
    if norm.startswith("motion_data_full/sonic_filtered/") or "sonic_filtered" in parts[:-1]:
        return "bones_seed"
    if any(p in _MOTION_DECODE_PREFIXES for p in parts[:-1]):
        return "motion_decode"
    return "other"


def _strip_motion_ext(name: str) -> str:
    stripped = _MOTION_EXT_RE.sub("", name)
    if stripped == name:
        # Fallback for any other single extension (e.g. .pt)
        p = Path(name)
        if p.suffix:
            stripped = p.stem
    return stripped


def _strip_capture_suffixes(stem: str) -> str:
    base = stem.strip()
    while True:
        stripped = _CAPTURE_SUFFIX_RE.sub("", base)
        if stripped == base or not stripped:
            break
        base = stripped
    return base


def _normalize_capture_key(path_str: str) -> str:
    """Extract canonical original-capture key from a normalized motion path or stem."""
    norm = path_str.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    norm = re.sub(r"/+", "/", norm).strip("/")
    if not norm:
        return ""

    parts = [p for p in norm.split("/") if p]
    is_100style = "100style" in parts[:-1]

    # Strip leading subset/wrapper directory prefixes iteratively (including nested 100style/100style/...).
    idx = 0
    while idx < len(parts) - 1 and parts[idx] in _WRAPPER_PREFIXES:
        idx += 1
    rel_parts = parts[idx:]
    if not rel_parts:
        rel_parts = parts[-1:]

    leaf_stem = _strip_motion_ext(rel_parts[-1])
    # If the leaf file is a generic "motion.npz" inside a capture directory, derive key from parent directory.
    if leaf_stem.lower() == "motion" and len(rel_parts) >= 2:
        dir_parts = rel_parts[:-1]
        capture = _strip_capture_suffixes(dir_parts[-1])
        if is_100style and len(dir_parts) >= 2:
            return f"{dir_parts[-2]}/{capture}"
        if len(dir_parts) >= 2 and dir_parts[-2] not in _WRAPPER_PREFIXES:
            return f"{dir_parts[-2]}/{capture}"
        return capture

    capture = _strip_capture_suffixes(leaf_stem)
    if is_100style and len(rel_parts) >= 2:
        parent = rel_parts[-2]
        if parent not in _WRAPPER_PREFIXES:
            return f"{parent}/{capture}"
    return capture


def extract_source_groups(motion_path: str, source_motion: str | None = None) -> list[str]:
    """Return all canonical capture group keys (path-derived + source_motion alias) to union."""
    keys: list[str] = []
    raw = (source_motion or "").strip()
    if raw:
        k = _normalize_capture_key(raw)
        if k and k.lower() != "motion" and k not in keys:
            keys.append(k)
    k_path = _normalize_capture_key(motion_path)
    if k_path and k_path.lower() != "motion" and k_path not in keys:
        keys.append(k_path)
    if not keys:
        raise ValueError(f"Could not derive a non-generic capture group from motion_path={motion_path!r}")
    return keys


def extract_source_group(motion_path: str, source_motion: str | None = None) -> str:
    """Return canonical original-capture group ID so segments and mirrors never leak across splits."""
    return extract_source_groups(motion_path, source_motion)[0]


class _UnionFind:
    """Deterministic disjoint-set structure for grouping captures and duplicate SHA-256 hashes."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _parse_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if not s:
        return default
    return s in ("1", "true", "t", "yes", "y")


def _parse_float(val: Any, default: float) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def load_catalog_rows(catalog_path: Path, *, only_training: bool = True) -> list[dict[str, Any]]:
    """Read ``dataset_catalog.csv`` into normalized clip dicts."""
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog CSV not found: {catalog_path}")

    clips: list[dict[str, Any]] = []
    with open(catalog_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Catalog CSV {catalog_path} has no header row")
        for row in reader:
            if only_training and "use_for_training" in row:
                if not _parse_bool(row.get("use_for_training"), default=False):
                    continue
            motion = (
                row.get("motion")
                or row.get("rel_path")
                or row.get("path")
                or row.get("file")
                or ""
            ).strip()
            if not motion:
                continue
            fps = _parse_float(row.get("fps"), default=50.0)
            frames = _parse_float(row.get("frames") or row.get("num_frames"), default=-1.0)
            span_default = (frames / fps) if (frames > 0 and fps > 0) else 0.0
            span_s = _parse_float(row.get("span_s") or row.get("duration_s"), default=span_default)
            subset = classify_subset(motion)
            src_motion = (row.get("source_motion") or "").strip()
            groups = extract_source_groups(motion, src_motion or None)
            group = groups[0]
            sha256 = (row.get("sha256") or row.get("file_sha256") or "").strip().lower()
            clip_entry: dict[str, Any] = {
                "motion": motion,
                "subset": subset,
                "source_group": group,
                "span_s": round(span_s, 4),
                "fps": fps,
            }
            if src_motion:
                clip_entry["source_motion"] = src_motion
            if sha256:
                clip_entry["sha256"] = sha256
            if frames > 0:
                clip_entry["frames"] = int(round(frames))
            clips.append(clip_entry)
    return clips


def generate_splits(
    clips: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    heldout_targets: Mapping[str, int] | None = None,
    required_strata: Sequence[str] = REQUIRED_STRATA,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically partition ``clips`` into zero-leakage train and heldout payloads."""
    targets = dict(DEFAULT_HELDOUT_TARGETS if heldout_targets is None else heldout_targets)
    rng = random.Random(int(seed))

    # Normalize and deterministically sort input clips before union-find so component IDs are deterministic.
    normalized_clips: list[dict[str, Any]] = []
    raw_groups: list[str] = []
    for raw_c in clips:
        c = dict(raw_c)
        motion = str(c["motion"]).strip()
        c["motion"] = motion
        c["subset"] = str(c.get("subset") or classify_subset(motion))
        raw_grp = str(c.get("source_group") or "").strip()
        src_alias = str(c.get("source_motion") or "").strip() or None
        all_keys = extract_source_groups(motion, src_alias)
        if raw_grp and raw_grp.lower() != "motion" and raw_grp not in all_keys:
            all_keys.insert(0, raw_grp)
        c["_raw_source_group"] = all_keys[0]
        c["_all_capture_keys"] = all_keys
        sha = str(c.get("sha256") or "").strip().lower()
        if sha:
            c["sha256"] = sha
        normalized_clips.append(c)

    normalized_clips.sort(key=lambda c: (str(c["subset"]), str(c["_raw_source_group"]), str(c["motion"])))

    # Union-Find over ALL path-based + source_motion capture keys AND non-empty sha256 hashes.
    uf = _UnionFind(len(normalized_clips))
    first_by_group: dict[str, int] = {}
    first_by_sha: dict[str, int] = {}
    for idx, clip in enumerate(normalized_clips):
        for grp in clip["_all_capture_keys"]:
            if grp in first_by_group:
                uf.union(first_by_group[grp], idx)
            else:
                first_by_group[grp] = idx

        sha = str(clip.get("sha256") or "").strip().lower()
        if sha:
            if sha in first_by_sha:
                uf.union(first_by_sha[sha], idx)
            else:
                first_by_sha[sha] = idx

    # Assign each connected component a deterministic canonical source_group (lexicographically smallest raw group).
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(normalized_clips)):
        comp_members[uf.find(idx)].append(idx)

    comp_label: dict[int, str] = {
        root: min(str(normalized_clips[i]["_raw_source_group"]) for i in idxs)
        for root, idxs in comp_members.items()
    }

    sorted_clips: list[dict[str, Any]] = []
    all_keys_list: list[list[str]] = []
    for idx, clip in enumerate(normalized_clips):
        clip.pop("_raw_source_group")
        all_keys_list.append(list(clip.pop("_all_capture_keys")))
        clip["source_group"] = comp_label[uf.find(idx)]
        sorted_clips.append(clip)

    # Re-sort by canonical (subset, source_group, motion) for deterministic manifest ordering.
    paired = sorted(
        zip(sorted_clips, all_keys_list),
        key=lambda item: (str(item[0]["subset"]), str(item[0]["source_group"]), str(item[0]["motion"])),
    )
    sorted_clips = [p[0] for p in paired]
    raw_keys_by_motion_idx = [p[1] for p in paired]

    groups_by_subset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for clip in sorted_clips:
        groups_by_subset[str(clip["subset"])][str(clip["source_group"])].append(clip)

    heldout_groups: set[str] = set()
    ordered_subsets = list(REQUIRED_STRATA) + [k for k in targets if k not in REQUIRED_STRATA]
    for subset in ordered_subsets:
        target_n = int(targets.get(subset, 0))
        if target_n <= 0:
            continue
        sub_groups = groups_by_subset.get(subset, {})
        if not sub_groups:
            continue

        already_heldout = [g for g in sorted(sub_groups.keys()) if g in heldout_groups]
        chosen_count = sum(len(sub_groups[g]) for g in already_heldout)
        available = [g for g in sorted(sub_groups.keys()) if g not in heldout_groups]
        if not available or chosen_count >= target_n:
            continue

        # Keep at least one group for train when >= 2 groups remain available in this subset.
        if len(available) <= 1:
            continue

        need = target_n - chosen_count
        total_avail_clips = sum(len(sub_groups[g]) for g in available)

        # Reserve one train group that still permits satisfying `target_n` whenever possible.
        eligible_reserves = [g for g in available if (total_avail_clips - len(sub_groups[g])) >= need]
        if eligible_reserves:
            train_reserve = rng.choice(eligible_reserves)
        else:
            min_size = min(len(sub_groups[g]) for g in available)
            smallest = [g for g in available if len(sub_groups[g]) == min_size]
            train_reserve = rng.choice(smallest)

        candidates = [g for g in available if g != train_reserve]
        rng.shuffle(candidates)

        # First pass: avoid huge overshoot if a single giant group exceeds target * 1.5
        deferred: list[str] = []
        for g in candidates:
            if chosen_count >= target_n:
                break
            g_size = len(sub_groups[g])
            if chosen_count > 0 and chosen_count + g_size > int(target_n * 1.5):
                deferred.append(g)
                continue
            heldout_groups.add(g)
            chosen_count += g_size

        # Second pass: fill remaining quota if deferred groups are needed
        for g in deferred:
            if chosen_count >= target_n:
                break
            heldout_groups.add(g)
            chosen_count += len(sub_groups[g])

    train_clips: list[dict[str, Any]] = []
    heldout_clips: list[dict[str, Any]] = []
    train_raw_grps: set[str] = set()
    heldout_raw_grps: set[str] = set()
    dropped_aug_leakage = 0

    for clip, raw_keys in zip(sorted_clips, raw_keys_by_motion_idx):
        grp = str(clip["source_group"])
        sub = str(clip["subset"])
        if grp in heldout_groups:
            if sub == "augmentation":
                # Drop augmented copies of heldout captures so they neither enter train nor pollute heldout.
                dropped_aug_leakage += 1
            else:
                heldout_clips.append(clip)
                heldout_raw_grps.update(raw_keys)
        else:
            train_clips.append(clip)
            train_raw_grps.update(raw_keys)

    # Hard zero-leakage invariants: canonical groups, raw path groups, and non-empty SHA-256 hashes.
    train_grp_set = {str(c["source_group"]) for c in train_clips}
    heldout_grp_set = {str(c["source_group"]) for c in heldout_clips}
    overlap = train_grp_set & heldout_grp_set
    if overlap:
        raise RuntimeError(f"Group leakage detected across train/heldout: {sorted(overlap)[:5]}")

    raw_overlap = train_raw_grps & heldout_raw_grps
    if raw_overlap:
        raise RuntimeError(f"Raw capture group leakage detected across train/heldout: {sorted(raw_overlap)[:5]}")

    train_sha_set = {str(c["sha256"]).strip().lower() for c in train_clips if str(c.get("sha256") or "").strip()}
    heldout_sha_set = {str(c["sha256"]).strip().lower() for c in heldout_clips if str(c.get("sha256") or "").strip()}
    sha_overlap = train_sha_set & heldout_sha_set
    if sha_overlap:
        raise RuntimeError(f"SHA-256 duplicate leakage detected across train/heldout: {sorted(sha_overlap)[:5]}")

    if any(str(c["subset"]) == "augmentation" for c in heldout_clips):
        raise RuntimeError("Augmentation clips leaked into heldout split")

    # Hard stratum coverage assertions: required strata & requested targets must never silently become 0 / underfilled.
    heldout_by_sub: dict[str, int] = defaultdict(int)
    for c in heldout_clips:
        heldout_by_sub[str(c["subset"])] += 1

    required_set = set(required_strata)
    strata_to_check = list(required_strata) + [k for k in targets if k not in required_set]
    for sub in strata_to_check:
        target_n = int(targets.get(sub, 0))
        sub_groups = groups_by_subset.get(sub, {})
        got_n = heldout_by_sub.get(sub, 0)
        if sub in required_set and got_n <= 0:
            raise RuntimeError(
                f"Required stratum {sub!r} has 0 held-out clips "
                f"(target={target_n}, distinct_groups={len(sub_groups)})"
            )
        if target_n <= 0:
            continue
        if got_n <= 0:
            raise RuntimeError(
                f"Requested stratum {sub!r} has 0 held-out clips "
                f"(target={target_n}, distinct_groups={len(sub_groups)})"
            )
        if len(sub_groups) >= 2:
            group_sizes = [len(v) for v in sub_groups.values()]
            max_achievable = sum(group_sizes) - min(group_sizes)
            if max_achievable >= target_n and got_n < target_n:
                raise RuntimeError(
                    f"Stratum {sub!r} underfilled: got {got_n} held-out clips < requested {target_n} "
                    f"(max_achievable={max_achievable}, distinct_groups={len(sub_groups)})"
                )

    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        by_sub: dict[str, int] = defaultdict(int)
        for it in items:
            by_sub[str(it["subset"])] += 1
        return {
            "total": len(items),
            "groups": len({str(it["source_group"]) for it in items}),
            "by_subset": dict(sorted(by_sub.items())),
        }

    train_payload = {
        "version": 1,
        "seed": int(seed),
        "split": "train",
        "counts": {**_summarize(train_clips), "dropped_aug_of_heldout": dropped_aug_leakage},
        "clips": train_clips,
    }
    heldout_payload = {
        "version": 1,
        "seed": int(seed),
        "split": "heldout",
        "counts": _summarize(heldout_clips),
        "clips": heldout_clips,
    }
    return train_payload, heldout_payload


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_splits(
    catalog_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    heldout_targets: Mapping[str, int] | None = None,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """Read catalog, build train/heldout splits, and write ``train.json`` + ``heldout.json``."""
    clips = load_catalog_rows(catalog_path, only_training=True)
    train_payload, heldout_payload = generate_splits(clips, seed=seed, heldout_targets=heldout_targets)
    out_dir = output_dir.expanduser().resolve()
    train_path = out_dir / "train.json"
    heldout_path = out_dir / "heldout.json"
    _atomic_write_json(train_path, train_payload)
    _atomic_write_json(heldout_path, heldout_payload)
    return train_path, heldout_path, train_payload, heldout_payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m s0_data.retarget.splits",
        description="Generate deterministic zero-leakage train.json and heldout.json from ECHO dataset_catalog.csv.",
    )
    ap.add_argument("--catalog", type=Path, required=True, help="Path to ECHO dataset_catalog.csv.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory to write train.json and heldout.json.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    ap.add_argument("--heldout-lafan1", type=int, default=DEFAULT_HELDOUT_TARGETS["lafan1"])
    ap.add_argument("--heldout-100style", type=int, default=DEFAULT_HELDOUT_TARGETS["100style"])
    ap.add_argument("--heldout-bones-seed", type=int, default=DEFAULT_HELDOUT_TARGETS["bones_seed"])
    ap.add_argument("--heldout-motion-decode", type=int, default=DEFAULT_HELDOUT_TARGETS["motion_decode"])
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    targets = {
        "lafan1": max(0, int(args.heldout_lafan1)),
        "100style": max(0, int(args.heldout_100style)),
        "bones_seed": max(0, int(args.heldout_bones_seed)),
        "motion_decode": max(0, int(args.heldout_motion_decode)),
    }
    train_path, heldout_path, train_p, heldout_p = write_splits(
        args.catalog.expanduser().resolve(),
        args.output_dir,
        seed=args.seed,
        heldout_targets=targets,
    )
    print(
        f"[splits] seed={args.seed} "
        f"train={train_p['counts']['total']} ({train_p['counts']['by_subset']}) -> {train_path}",
        flush=True,
    )
    print(
        f"[splits] seed={args.seed} "
        f"heldout={heldout_p['counts']['total']} ({heldout_p['counts']['by_subset']}) -> {heldout_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
