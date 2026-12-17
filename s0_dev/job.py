"""Validate an approved job and freeze its input identities."""

import hashlib
import json
import math
import os
import re
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


class _SafeFloatDumper(yaml.SafeDumper):
    """Ensure PyYAML 1.1 round-trips scientific floats like 3e-05 as float (3.0e-05)."""


def _represent_float(dumper: yaml.SafeDumper, data: float):
    if math.isfinite(data):
        text = repr(data)
        if ("e" in text or "E" in text) and "." not in text:
            mantissa, exp = text.lower().split("e", 1)
            text = f"{mantissa}.0e{exp}"
        return dumper.represent_scalar("tag:yaml.org,2002:float", text)
    return dumper.represent_float(data)


_SafeFloatDumper.add_representer(float, _represent_float)


def dump_yaml(data) -> str:
    return yaml.dump(data, Dumper=_SafeFloatDumper, sort_keys=False)


@dataclass(frozen=True)
class Budget:
    gpu_hours: float
    max_training_trials: int
    max_final_evaluations: int
    wall_clock_hours: float


@dataclass(frozen=True)
class DevJob:
    job_id: str
    task_type: str
    robot: str
    closed_chain: bool
    parent_policy: dict[str, str]
    splits: dict[str, str]
    allowed_changes: dict[str, list[float | bool | str]]
    budget: Budget
    gates: dict[str, dict[str, float]]
    allow_cross_robot: bool = False

    def manifest(self, mode: str, synth: bool = False) -> Path | None:
        split = {"dev": "dev", "final": "heldout"}[mode]
        name = split + ("_synth_manifest" if synth else "_manifest")
        return Path(self.splits[name]) if name in self.splits else None


BOOL_TRAIN_OPTIONS = {"dual_ref", "v_clip_raw", "aux_dr", "init_reset_wm"}
STRING_TRAIN_OPTIONS = {"act_lag"}
ENUM_TRAIN_OPTIONS = {"wrist_frame": {"pelvis", "world"}, "stillness_mode": {"legacy", "v2"}}
INT_TRAIN_OPTIONS = {"iterations", "seed", "lr_decay_iters", "ckpt_every"}
POSITIVE_TRAIN_OPTIONS = {
    "iterations",
    "lr",
    "lr_decay_iters",
    "ckpt_every",
    "torso_ori_std",
    "ankle_std",
    "ankle_ori_std",
    "stillness_gate_m",
    "wrist_std_mult",
}
NONPOSITIVE_TRAIN_OPTIONS = {"w_action_rate"}
NONNEGATIVE_TRAIN_OPTIONS = {
    "rate_ref",
    "synth_ratio",
    "w_body_scale",
    "w_root_xy_scale",
    "wrist_kernel",
    "wrist_std",
    "wrist_ori_kernel",
    "wrist_ori_std",
    "wrist_payload",
    "payload_p0",
    "wrist_payload_offset",
    "future_pad_prob",
    "kp_perturb_pos",
    "kp_perturb_ori",
    "w_root_pos",
    "w_torso_ori",
    "w_ankle",
    "w_ankle_ori",
    "w_foot_slip",
    "w_stillness",
    "stillness_floor",
    "stillness_world_w",
    "v_clip",
}
UNIT_INTERVAL_TRAIN_OPTIONS = {"synth_ratio", "payload_p0", "future_pad_prob", "stillness_floor"}
TRAIN_OPTIONS = (
    BOOL_TRAIN_OPTIONS
    | STRING_TRAIN_OPTIONS
    | set(ENUM_TRAIN_OPTIONS)
    | INT_TRAIN_OPTIONS
    | POSITIVE_TRAIN_OPTIONS
    | NONPOSITIVE_TRAIN_OPTIONS
    | NONNEGATIVE_TRAIN_OPTIONS
)
HIGHER = {
    "b_hold_passed_count",
    "b_hold_pass_rate_pct",
    "mean_completion_pct",
    "lafan1_completion_pct",
    "agent_synth_completion_pct",
    "latency_20ms_completion_pct",
    "bare_wrist_25mm_pct",
    "hand_plus_obj_25mm_pct",
    "hand_empty_25mm_pct",
    "paired_delta_obj_vs_bare_arrival_25mm_pp",
}
LOWER = {
    "b_hold_max_palm_p2p_mm",
    "b_hold_max_palm_ori_err_deg",
    "b_hold_t4_resume_palm_err_mm",
    "b_hold_t4_resume_pelvis_err_mm",
    "b_hold_max_drift_palm_mm",
    "action_rate_rms",
    "hf_action_energy_pct",
    "mean_body_pos_err_mm",
    "tier1_stillness_slip_mm_s",
    "torque_sat_pct",
    "self_collision_pct",
    "agent_synth_kp_pos_err_mm",
    "hand_empty_world_palm_err_mm",
    "hand_empty_z_droop_max_abs_mm",
}


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"Invalid job or trial ID: {value!r}")
    return value


def number(value, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_job(path: Path) -> DevJob:
    text = Path(path).read_text()
    if text.lstrip().startswith("{"):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            raw = yaml.safe_load(text)
    else:
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a job mapping")
    try:
        raw["budget"] = Budget(**raw["budget"])
        job = DevJob(**raw)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid job schema: {exc}") from exc
    safe_id(job.job_id)
    if job.task_type not in ("diagnose", "optimize") or job.robot not in ("unitree_g1", "unitree_g1_plus", "agibot_a3", "unitree_h2"):
        raise ValueError("Invalid task_type or robot")
    if type(job.allow_cross_robot) is not bool or (job.allow_cross_robot and job.robot != "unitree_g1_plus"):
        raise ValueError("allow_cross_robot is only supported on unitree_g1_plus")
    if type(job.closed_chain) is not bool or (job.robot == "agibot_a3" and not job.closed_chain):
        raise ValueError("closed_chain must be boolean and true for agibot_a3")
    for paths, required, optional in (
        (job.parent_policy, {"yaml_path", "onnx_path"}, {"ckpt_path"}),
        (
            job.splits,
            {"train_manifest", "dev_manifest", "heldout_manifest"},
            {"dev_synth_manifest", "heldout_synth_manifest"},
        ),
    ):
        if not isinstance(paths, dict) or not required <= paths.keys() <= required | optional:
            raise ValueError(f"Expected required paths {sorted(required)} and optional {sorted(optional)}")
        for key, value in paths.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {key}")
            paths[key] = str(Path(value).expanduser().resolve())
    for key, value in asdict(job.budget).items():
        if number(value, key) <= 0 or (key.startswith("max_") and type(value) is not int):
            raise ValueError(f"Invalid budget.{key}")
    if not isinstance(job.allowed_changes, dict) or job.allowed_changes.keys() - TRAIN_OPTIONS:
        raise ValueError("Unknown allowed_changes")
    for name, bounds in job.allowed_changes.items():
        if name in BOOL_TRAIN_OPTIONS:
            if (
                not isinstance(bounds, list)
                or not bounds
                or not all(type(v) is bool for v in bounds)
                or len(set(bounds)) != len(bounds)
            ):
                raise ValueError(f"Expected a nonempty subset of [false, true] for {name}")
            continue
        if name in ENUM_TRAIN_OPTIONS:
            choices = ENUM_TRAIN_OPTIONS[name]
            if not isinstance(bounds, list) or not bounds or not all(isinstance(v, str) and v in choices for v in bounds):
                raise ValueError(f"Expected non-empty subset of {sorted(choices)} for {name}")
            continue
        if name in STRING_TRAIN_OPTIONS:
            if not isinstance(bounds, list) or len(bounds) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in bounds):
                raise ValueError(f"Expected [min_substeps, max_substeps] integers for {name}")
            lo, hi = bounds
            if not (0 <= lo <= hi <= 4):
                raise ValueError(f"{name} bounds must lie within [0, 4]")
            continue
        if not isinstance(bounds, list) or len(bounds) != 2 or number(bounds[0], name) > number(bounds[1], name):
            raise ValueError(f"Expected [min, max] for {name}")
        lo, hi = bounds
        if name in INT_TRAIN_OPTIONS and not (type(lo) is int and type(hi) is int):
            raise ValueError(f"{name} bounds must be integers")
        if name in NONPOSITIVE_TRAIN_OPTIONS and hi > 0:
            raise ValueError(f"{name} bounds must be <= 0")
        if name in NONNEGATIVE_TRAIN_OPTIONS and lo < 0:
            raise ValueError(f"{name} bounds must be >= 0")
        if name in UNIT_INTERVAL_TRAIN_OPTIONS and hi > 1:
            raise ValueError(f"{name} bounds must be within [0, 1]")
        if name in POSITIVE_TRAIN_OPTIONS and lo <= 0:
            raise ValueError(f"{name} bounds must be > 0")
    if not isinstance(job.gates, dict) or job.gates.keys() - {"targets", "tolerances", "floors", "ceilings"}:
        raise ValueError("Invalid gates")
    if not job.gates.get("targets") and job.task_type == "optimize":
        raise ValueError("Optimization requires targets")
    for group, metrics in job.gates.items():
        if not isinstance(metrics, dict) or metrics.keys() - (HIGHER | LOWER):
            raise ValueError(f"Unknown metric in {group}")
        for name, value in metrics.items():
            number(value, name)
            if (group == "targets" and value <= 0) or (group == "tolerances" and value < 0):
                raise ValueError(f"Invalid {group}.{name}")
    return job


def policy_model(path: Path, robot: str, *, allow_cross_robot=False) -> Path:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not config.get("model_path"):
        raise ValueError(f"Invalid policy or wrong robot: {path}")
    if allow_cross_robot and robot == "unitree_g1_plus" and config.get("robot") == "unitree_g1":
        from s0_assets.registry import get_robot_spec

        spec = get_robot_spec(robot)
        if tuple(config.get("joint_names", ())) != spec.joint_names or tuple(config.get("sparse5_bodies", ())) != spec.sparse5_bodies:
            raise ValueError("G1 to G1+ policy order mismatch")
    elif config.get("robot") != robot:
        raise ValueError(f"Invalid policy or wrong robot: {path}")
    model = (path.parent / config["model_path"]).resolve(strict=True)
    if model.suffix != ".onnx" or not model.is_file():
        raise ValueError(f"Expected ONNX model: {model}")
    return model


_CAPTURE_SUFFIX_RE = re.compile(
    r"(?:__seg\d+(?:_f\d+_\d+)?|__\d{6}_\d{6}|_[0-9a-f]{16}|(?:_mirrored|_mirror|_m))$",
    re.IGNORECASE,
)


def _canonical_capture(raw: str) -> str:
    """Normalize capture IDs so mirrors (_M/_mirror), segments (__seg...), and hash suffixes collapse."""
    text = raw.strip().replace("\\", "/")
    parts = [p for p in text.split("/") if p and p != "."]
    if not parts:
        return ""
    leaf = parts[-1]
    for ext in (".npz", ".npy", ".bvh", ".motion", ".pkl"):
        if leaf.lower().endswith(ext):
            leaf = leaf[: -len(ext)]
    if leaf.lower() == "motion" and len(parts) >= 2:
        leaf = parts[-2]
    prev = None
    while prev != leaf:
        prev = leaf
        leaf = _CAPTURE_SUFFIX_RE.sub("", leaf)
    return leaf.casefold()


_ROLE_LABELS: dict[str, tuple[str, ...]] = {
    "train": ("train", "training"),
    "dev": ("dev", "val", "validation", "eval"),
    "heldout": ("eval", "heldout", "held_out", "test"),
}


_ALL_SPLIT_KEYS = ("train", "training", "dev", "val", "validation", "eval", "heldout", "held_out", "test")


def _nonempty_split(val) -> bool:
    if isinstance(val, list):
        return bool(val)
    if isinstance(val, dict):
        return any(_nonempty_split(v) for v in val.values())
    return bool(val)


def manifest_records(path: Path, train: bool = False, *, role: str | None = None) -> tuple[Path, list[dict]]:
    """Match the evaluator's root and split selection. Disallow implicit directory scans and ambiguous multi-split dicts."""
    effective_role = role or ("train" if train else "eval")
    labels = _ROLE_LABELS.get(effective_role, ("eval", "heldout", "held_out", "test", "val", "validation", "dev"))
    data = json.loads(path.read_text())
    root = path.parent
    if isinstance(data, dict):
        root = (
            root / Path(data.get("data_root") or data.get("root") or data.get("base_dir") or ".").expanduser()
        ).resolve()
        declared = data.get("split")
        if declared and declared not in labels:
            raise ValueError(f"Wrong declared split {declared!r} for role {effective_role!r} in {path}")
        if any("extra_dirs" in key for key in data):
            raise ValueError(f"List all clips explicitly in {path}")
        # Fail closed if a manifest dict carries non-empty keys for a conflicting split role (including direct subset dicts).
        forbidden_keys = [k for k in _ALL_SPLIT_KEYS if k not in labels and k in data and _nonempty_split(data[k])]
        if forbidden_keys:
            raise ValueError(f"Ambiguous multi-split manifest {path}: contains {forbidden_keys} for role {effective_role!r}")
        matching_keys = [k for k in labels if k in data and _nonempty_split(data[k])]
        if len(matching_keys) > 1:
            raise ValueError(f"Ambiguous manifest {path}: multiple non-empty split keys {matching_keys}")
        top_containers = [k for k in ("clips", "subsets", "accepted") if k in data and _nonempty_split(data[k])]
        if matching_keys and top_containers:
            raise ValueError(f"Ambiguous manifest {path}: combines split key {matching_keys} with top-level {top_containers}")
        data = data[matching_keys[0]] if matching_keys else next((data[k] for k in labels if k in data), data)
        if isinstance(data, dict):
            if data.get("extra_dirs") or (effective_role != "train" and _nonempty_split(data.get("train"))):
                raise ValueError(f"Ambiguous split in {path}")
            nested_containers = [k for k in ("clips", "subsets", "accepted") if k in data and _nonempty_split(data[k])]
            if len(nested_containers) > 1:
                raise ValueError(f"Ambiguous split container in {path}: combines {nested_containers}")
            if isinstance(data.get("subsets"), dict):
                merged = []
                for sub_name, sub_items in data["subsets"].items():
                    if sub_name in ("version", "robot", "split", "data_root", "root", "base_dir", "counts", "format"):
                        raise ValueError(f"Reserved metadata key {sub_name!r} cannot be used as subset name in {path}")
                    if not isinstance(sub_items, list):
                        raise ValueError(f"Invalid subset container {sub_name!r} in {path}")
                    for item in sub_items:
                        row = {"path": item} if isinstance(item, str) else dict(item)
                        row.setdefault("subset", sub_name)
                        merged.append(row)
                data = merged
            elif "clips" in data or "accepted" in data:
                data = data.get("clips") if "clips" in data else data.get("accepted")
            else:
                # Direct subset mapping {subset_name: [clip, ...]} used by motion.py.
                merged = []
                for sub_name, sub_items in data.items():
                    if sub_name in ("version", "robot", "split", "data_root", "root", "base_dir", "counts", "format"):
                        if isinstance(sub_items, list):
                            raise ValueError(f"Reserved metadata key {sub_name!r} cannot hold clip list in {path}")
                        continue
                    if not isinstance(sub_items, list):
                        raise ValueError(f"Unsupported manifest structure for key {sub_name!r} in {path}")
                    for item in sub_items:
                        row = {"path": item} if isinstance(item, str) else dict(item)
                        row.setdefault("subset", sub_name)
                        merged.append(row)
                data = merged
    if not isinstance(data, list) or not data:
        raise ValueError(f"Missing or empty split in {path}")
    raw_rows = []
    raw_paths = []
    for item in data:
        row = {"path": item} if isinstance(item, str) else item
        if not isinstance(row, dict) or not (row.get("path") or row.get("motion")):
            raise ValueError(f"Missing clip path in {path}")
        raw = row.get("path") or row["motion"]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Invalid clip path in {path}")
        raw_rows.append(row)
        raw_paths.append(raw)
    resolved_paths = _resolve_clip_paths(raw_paths, root, path.parent.resolve())
    records = [{**row, "path": resolved} for row, resolved in zip(raw_rows, resolved_paths)]
    return root, records


def _resolve_clip_paths(raws: list[str], root: Path, parent_dir: Path) -> list[str]:
    root_str = str(root)

    def _fallback_realpath(raw: str) -> str:
        clip = Path(raw).expanduser()
        cand = root / clip
        if not cand.exists():
            cand = parent_dir / clip
        return str(cand.resolve())

    if len(raws) <= 256:
        return [_fallback_realpath(r) for r in raws]

    candidates: list[tuple[str, str | None, str | None]] = []
    unique_dirs: set[str] = set()
    for raw in raws:
        expanded = os.path.expanduser(raw)
        if ".." in Path(expanded).parts:
            candidates.append((raw, None, None))
            continue
        joined = expanded if os.path.isabs(expanded) else os.path.join(root_str, expanded)
        cand = os.path.normpath(joined)
        dname, bname = os.path.split(cand)
        unique_dirs.add(dname)
        candidates.append((raw, dname, bname))

    dir_cache = {d: os.path.realpath(d) for d in unique_dirs}

    def _resolve_one(item: tuple[str, str | None, str | None]) -> str:
        raw, dname, bname = item
        if dname is None:
            return _fallback_realpath(raw)
        real_d = dir_cache[dname]
        full = os.path.join(real_d, bname) if bname else real_d
        try:
            st = os.lstat(full)
        except OSError:
            return _fallback_realpath(raw)
        if stat.S_ISLNK(st.st_mode):
            return _fallback_realpath(raw)
        return full

    out: list[str] = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        for start in range(0, len(candidates), 4096):
            out.extend(pool.map(_resolve_one, candidates[start : start + 4096]))
    return out


def check_split_isolation(splits: dict[str, str]) -> dict[str, str]:
    owners = {}
    hashes = {}
    for key in ("train_manifest", "dev_manifest", "heldout_manifest"):
        if key not in splits:
            raise ValueError(f"Missing {key}")
    all_paths = []
    for key, filename in splits.items():
        path = Path(filename).resolve()
        role = key.split("_")[0]
        hashes[key] = sha256(path)
        _, rows = manifest_records(path, role=role)
        for row in rows:
            ids = [("path", row["path"])]
            has_ancestry = False
            for field in ("source_capture", "capture_id", "source_group", "source_motion", "sha256"):
                value = row.get(field)
                if value is not None and str(value).strip():
                    if field == "sha256":
                        ids.append(("sha256", str(value).strip().casefold()))
                    else:
                        has_ancestry = True
                        canon = _canonical_capture(str(value))
                        if canon:
                            ids.append(("capture", canon))
            if not has_ancestry:
                for field_val in (row["path"], row.get("motion")):
                    if field_val is not None and str(field_val).strip():
                        canon = _canonical_capture(str(field_val))
                        if canon:
                            ids.append(("capture", canon))
            for identity in ids:
                other = owners.setdefault(identity, role)
                if other != role:
                    raise ValueError(f"{other}/{role} overlap by {identity[0]}: {identity[1]}")
            all_paths.append(row["path"])
    if len(all_paths) > 256:
        with ThreadPoolExecutor(max_workers=32) as pool:
            for start in range(0, len(all_paths), 4096):
                batch = all_paths[start : start + 4096]
                for p, ok in zip(batch, pool.map(os.path.isfile, batch)):
                    if not ok:
                        raise FileNotFoundError(p)
    else:
        for p in all_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
    return hashes


def preflight(job_path: Path, run_dir: Path | None = None) -> Path:
    job = load_job(job_path)
    run_dir = Path(run_dir) if run_dir else Path("runs/development") / job.job_id
    paths = job.parent_policy
    if policy_model(Path(paths["yaml_path"]), job.robot, allow_cross_robot=job.allow_cross_robot) != Path(paths["onnx_path"]):
        raise ValueError("Parent YAML model_path differs from onnx_path")
    hashes = {key: sha256(Path(path)) for key, path in paths.items()}
    hashes.update(check_split_isolation(job.splits))
    run_dir.mkdir(parents=True, exist_ok=False)
    snapshot = run_dir / "job.yaml"
    snapshot.write_text(dump_yaml(asdict(job)))
    info = {"job_sha256": sha256(snapshot), "hashes": hashes, "created": time.time()}
    (run_dir / "preflight.json").write_text(json.dumps(info, indent=2) + "\n")
    return run_dir


def frozen_job(run_dir: Path, verify_inputs: bool = True) -> DevJob:
    info = json.loads((run_dir / "preflight.json").read_text())
    path = run_dir / "job.yaml"
    if sha256(path) != info["job_sha256"]:
        raise ValueError("Job snapshot changed")
    job = load_job(path)
    if verify_inputs:
        for key, filename in (job.parent_policy | job.splits).items():
            if sha256(Path(filename)) != info["hashes"][key]:
                raise ValueError(f"Frozen input changed: {key}")
    return job
