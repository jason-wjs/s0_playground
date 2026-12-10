"""Tests for ECHO G1 -> roto binding, split generation, FK verification, source conversion,
feasibility metrics, atomic resume, and worker crash/timeout isolation."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ROTO_DIR = REPO_ROOT / "third_party" / "roto"
A3_G1_TARGETS = REPO_ROOT / "s0_assets" / "agibot_a3" / "roto" / "g1_targets.npz"
H2_G1_TARGETS = REPO_ROOT / "s0_assets" / "unitree_h2" / "roto" / "g1_targets.npz"
G1_G1_TARGETS = REPO_ROOT / "s0_assets" / "unitree_g1" / "roto" / "g1_targets.npz"
SAMPLE_100STYLE = REPO_ROOT / ".tmp_echo_samples" / "sample_100style.npz"
SAMPLE_LAFAN = REPO_ROOT / ".tmp_echo_samples" / "sample_lafan.npz"


def _load_module_by_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_in_roto_python(code: str, *, extra_env: dict[str, str] | None = None) -> str:
    """Run ``code`` directly if ``roto`` is importable, else inside ``third_party/roto``'s uv venv."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    try:
        import mujoco  # noqa: F401
        import roto  # noqa: F401

        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return proc.stdout
    except ImportError:
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        env.pop("VIRTUAL_ENV", None)
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [uv, "--directory", str(ROTO_DIR), "run", "python", "-c", code],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return proc.stdout


def test_bind_g1_to_robot_outputs_a3_and_h2() -> None:
    """Verify generated g1_targets.npz files for A3 and H2: <0.5mm G1 mesh distance, cos==1.0, metadata & validation."""
    expected_scales = {
        A3_G1_TARGETS: (1.3132, 0.02),
        H2_G1_TARGETS: (1.3867, 0.02),
        G1_G1_TARGETS: (1.0, 1e-9),
    }
    required_keys = {
        "slot_ids",
        "part_ids",
        "target_slot_ids",
        "target_part_ids",
        "binding_sha256",
        "g1_body_names",
        "g1_local_pos",
        "g1_local_normals",
        "scale",
        "g1_foot_bodies",
        "g1_bind_floor_z",
        "tgt_bind_floor_z",
        "g1_toe_local_pos",
        "g1_heel_local_pos",
    }

    for npz_path, (exp_scale, tol) in expected_scales.items():
        assert npz_path.is_file(), f"Missing generated binding file: {npz_path}"
        with np.load(npz_path) as z:
            assert required_keys.issubset(set(z.files)), f"Missing keys in {npz_path}: {required_keys - set(z.files)}"
            assert z["slot_ids"].shape == (426,)
            assert z["part_ids"].shape == (426,)
            assert np.array_equal(z["slot_ids"], z["target_slot_ids"])
            assert np.array_equal(z["part_ids"], z["target_part_ids"])
            sha = str(np.asarray(z["binding_sha256"]).reshape(-1)[0])
            assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
            assert len(np.unique(z["part_ids"])) == 17
            assert z["g1_body_names"].shape == (426,)
            assert z["g1_local_pos"].shape == (426, 3)
            assert z["g1_local_normals"].shape == (426, 3)
            assert np.isfinite(z["g1_local_pos"]).all()
            assert np.isfinite(z["g1_local_normals"]).all()
            norms = np.linalg.norm(z["g1_local_normals"], axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-6)
            scale = float(z["scale"])
            assert abs(scale - exp_scale) < tol, f"{npz_path}: scale={scale:.4f}, expected ~{exp_scale}"
            foot_bodies = [str(x) for x in z["g1_foot_bodies"].tolist()]
            assert foot_bodies == ["left_ankle_roll_link", "right_ankle_roll_link"]
            n_foot = int(np.isin(z["g1_body_names"].astype(str), foot_bodies).sum())
            assert n_foot >= 20, f"Expected >=20 foot slots mapped to G1 foot bodies, got {n_foot}"

    # Ensure A3's s0_assets/agibot_a3/roto/ does NOT contain retarget_slots.npz (keeps built-in a3_ultra_t3d0 intact)
    assert not (A3_G1_TARGETS.parent / "retarget_slots.npz").exists()

    # Verify < 0.5 mm distance to assigned G1 body's visual mesh triangles, min_normal_cos == 1.0,
    # and binding override validation inside roto's venv.
    out = _run_in_roto_python(
        f"""
import sys, numpy as np, mujoco, roto
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import bind_g1_to_robot as b
import g1_to_roto as g

g1 = roto.load_robot("unitree_g1")
g1_model = roto.kin.load_model(g1.model_path)
g1_data = mujoco.MjData(g1_model)
roto.kin.forward(g1_model, g1_data, g1.bind_qpos)
tris_by_body = b.extract_visual_mesh_triangles_by_body(g1_model, g1_data)

loaded_targets = {{}}
for name, (roto_arg, npz_path) in b.DEFAULT_TARGETS.items():
    fields, stats = b.build_g1_binding(roto_arg)
    assert stats["min_normal_cos"] > 1.0 - 1e-10, stats
    assert stats["fk_roundtrip_mm"] < 1e-6, stats
    assert stats["max_mesh_dist_mm"] < 0.5, stats
    assert stats["median_bind_err_mm"] < 60.0, stats

    # Verify saved on-disk npz matches < 0.5 mm visual mesh distance for all 426 slots
    with np.load(npz_path) as z:
        saved = {{k: z[k] for k in z.files}}
    loaded_targets[name] = saved
    tgt_robot = roto.load_robot(roto_arg)
    sha = g.validate_g1_targets(saved, tgt_robot)
    assert sha == str(np.asarray(saved["binding_sha256"]).reshape(-1)[0])
    assert sha == str(np.asarray(fields["binding_sha256"]).reshape(-1)[0])

    max_disk_dist_mm = 0.0
    bnames = saved["g1_body_names"].astype(str)
    lpos = saved["g1_local_pos"]
    for k in range(len(bnames)):
        bid = g1_model.body(bnames[k]).id
        wp = g1_data.xpos[bid] + g1_data.xmat[bid].reshape(3, 3) @ lpos[k]
        bt, _, bc, br = tris_by_body[bnames[k]]
        _, dm, _ = b.closest_point_on_triangle_set(wp, bt, bc, br)
        max_disk_dist_mm = max(max_disk_dist_mm, dm * 1000.0)
    assert max_disk_dist_mm < 0.5, f"{{name}}: max_disk_dist_mm={{max_disk_dist_mm}}"
    print(f"{{name}} disk_max_mesh_dist_mm={{max_disk_dist_mm:.6f}} sha={{sha[:12]}}")

# Binding override validation must reject mismatched target robot (A3 targets vs H2 robot)
a3_robot = roto.load_robot("a3_ultra_t3d0")
h2_robot = roto.load_robot(str({str(H2_G1_TARGETS.parent)!r}))
# Tamper slot_ids to guarantee mismatch even if two robots happen to share slot_ids
bad_targets = dict(loaded_targets["agibot_a3"])
bad_targets["slot_ids"] = bad_targets["slot_ids"].copy()
bad_targets["slot_ids"][0] += 1
try:
    g.validate_g1_targets(bad_targets, a3_robot)
    raise AssertionError("Expected ValueError for mismatched slot_ids")
except ValueError:
    pass

# Also check cross-robot mismatch if slot_ids/part_ids differ between A3 and H2
if not np.array_equal(a3_robot.slots["slot_ids"], h2_robot.slots["slot_ids"]):
    try:
        g.validate_g1_targets(loaded_targets["agibot_a3"], h2_robot)
        raise AssertionError("Expected ValueError for A3 binding on H2 robot")
    except ValueError:
        pass
print("BIND_SELFCHECK_OK")
"""
    )
    assert "BIND_SELFCHECK_OK" in out


def test_splits_zero_leakage_and_determinism() -> None:
    """Verify production path capture grouping, SHA-256 union-find, hard assertions, and determinism."""
    splits = _load_module_by_path("s0_retarget_splits_test", REPO_ROOT / "s0_data" / "retarget" / "splits.py")

    # Canonical subset checks
    assert splits.classify_subset("motion_data_full/AMASS_LAFAN_Qingtong/walk1_subject1.npz") == "lafan1"
    assert splits.classify_subset("100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz") == "100style"
    assert splits.classify_subset("motion_data_full/sonic_filtered/sub/clip__A021.motion.npz") == "bones_seed"
    assert splits.classify_subset("Qingtong_decoder_1000/a.npz") == "motion_decode"
    assert splits.classify_subset("segmented_clean_20261022/b.npz") == "motion_decode"
    assert splits.classify_subset("elbow_clean_20261022/c.npz") == "motion_decode"
    assert splits.classify_subset("torso_thigh_clean_20261025/d.npz") == "motion_decode"
    assert splits.classify_subset("manual_clean_20261022/e.npz") == "motion_decode"
    assert splits.classify_subset("augmentation/100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz") == "augmentation"

    # Production path capture grouping checks (P0 regressions!)
    assert (
        splits.extract_source_group("100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz")
        == "Aeroplane/Aeroplane_BR"
    )
    assert (
        splits.extract_source_group("100style/100style/Aeroplane/Aeroplane_BR__001000_002000/motion.npz")
        == "Aeroplane/Aeroplane_BR"
    )
    assert (
        splits.extract_source_group("100style/100style/Aeroplane/Aeroplane_BR_M__000000_001000/motion.npz")
        == "Aeroplane/Aeroplane_BR"
    )
    assert (
        splits.extract_source_group("augmentation/100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz")
        == "Aeroplane/Aeroplane_BR"
    )
    assert splits.extract_source_group("100style/Aeroplane_BR__000000_001000.npz") == "Aeroplane_BR"

    # BONES-SEED mirror pairs MUST map to the SAME capture group
    g_orig = splits.extract_source_group("motion_data_full/sonic_filtered/subj01/seq_01__A021.motion.npz")
    g_mirr = splits.extract_source_group("motion_data_full/sonic_filtered/subj01/seq_01__A021_M.motion.npz")
    g_mirr2 = splits.extract_source_group("motion_data_full/sonic_filtered/subj01/seq_01__A021_mirror.motion.npz")
    assert g_orig == g_mirr == g_mirr2 == "seq_01__A021"

    # motion_decode wrapper prefixes + segment/chunk/mirror suffixes
    assert splits.extract_source_group("Qingtong_decoder_1000/foo__seg0_f0_500.npz") == "foo"
    assert splits.extract_source_group("segmented_clean_20261022/foo__seg1_f500_1000_M.npz") == "foo"
    assert splits.extract_source_group("elbow_clean_20261022/foo__c003.npz") == "foo"
    assert splits.extract_source_group("torso_thigh_clean_20261025/foo__seg2_f1000_1500.npz") == "foo"
    assert splits.extract_source_group("manual_clean_20261022/foo.motion.npz") == "foo"

    # LAFAN1 mirrors & segments
    assert splits.extract_source_group("motion_data_full/AMASS_LAFAN_Qingtong/walk1_subject1.motion.npz") == "walk1_subject1"
    assert splits.extract_source_group("motion_data_full/AMASS_LAFAN_Qingtong/walk1_subject1_M.motion.npz") == "walk1_subject1"
    assert splits.extract_source_group("motion_data_full/sonic_filtered/dance_01__seg2.npz") == "dance_01"

    # Build synthetic catalog using exact production path shapes + duplicate sha256 Qingtong clips
    rows: list[dict[str, Any]] = []
    for i in range(12):
        for suffix in (".motion.npz", "_M.motion.npz"):
            rows.append(
                {
                    "motion": f"motion_data_full/AMASS_LAFAN_Qingtong/lafan_{i:02d}{suffix}",
                    "source_motion": "",
                    "sha256": f"lafan_sha_{i:02d}_{suffix}",
                    "use_for_training": "True",
                    "span_s": "18.5",
                    "fps": "50",
                }
            )
    for i in range(30):
        style = f"Style{i % 5}"
        for w in ("000000_001000", "001000_002000"):
            rows.append(
                {
                    "motion": f"100style/100style/{style}/Aeroplane_{i:02d}__{w}/motion.npz",
                    "source_motion": "",
                    "sha256": f"style_sha_{i:02d}_{w}",
                    "use_for_training": "True",
                    "span_s": "20.0",
                    "fps": "50",
                }
            )
        rows.append(
            {
                "motion": f"augmentation/100style/100style/{style}/Aeroplane_{i:02d}__000000_001000/motion.npz",
                "source_motion": "",
                "sha256": f"aug_style_sha_{i:02d}",
                "use_for_training": "True",
                "span_s": "20.0",
                "fps": "50",
            }
        )
    for i in range(40):
        for suffix in ("__A021.motion.npz", "__A021_M.motion.npz"):
            rows.append(
                {
                    "motion": f"motion_data_full/sonic_filtered/bones_{i:03d}{suffix}",
                    "source_motion": "",
                    "sha256": f"bones_sha_{i:03d}_{suffix}",
                    "use_for_training": "True",
                    "span_s": "12.0",
                    "fps": "50",
                }
            )
    decode_dirs = [
        "Qingtong_decoder_1000",
        "segmented_clean_20261022",
        "elbow_clean_20261022",
        "torso_thigh_clean_20261025",
        "manual_clean_20261022",
    ]
    for i in range(40):
        d = decode_dirs[i % len(decode_dirs)]
        for seg in range(2):
            rows.append(
                {
                    "motion": f"{d}/dec_{i:03d}__seg{seg}_f{seg*500}_{(seg+1)*500}.npz",
                    "source_motion": "",
                    "sha256": f"dec_sha_{i:03d}_{seg}",
                    "use_for_training": "True",
                    "span_s": "15.0",
                    "fps": "50",
                }
            )
    # Duplicate SHA-256 Qingtong clips with completely DIFFERENT paths/stems -> MUST union into one component!
    dup_sha = "deadbeef" * 8
    rows.append(
        {
            "motion": "Qingtong_decoder_1000/qt_original_alpha.npz",
            "source_motion": "",
            "sha256": dup_sha,
            "use_for_training": "True",
            "span_s": "14.0",
            "fps": "50",
        }
    )
    rows.append(
        {
            "motion": "manual_clean_20261022/renamed_duplicate_beta.npz",
            "source_motion": "",
            "sha256": dup_sha,
            "use_for_training": "True",
            "span_s": "14.0",
            "fps": "50",
        }
    )
    # Excluded row (use_for_training == False)
    rows.append(
        {
            "motion": "100style/100style/Excluded/Excluded_BR__000000_001000/motion.npz",
            "source_motion": "",
            "sha256": "excluded_sha",
            "use_for_training": "False",
            "span_s": "10.0",
            "fps": "50",
        }
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cat_csv = td_path / "dataset_catalog.csv"
        fieldnames = ["motion", "source_motion", "sha256", "use_for_training", "span_s", "fps"]
        with open(cat_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        targets = {"lafan1": 4, "100style": 10, "bones_seed": 20, "motion_decode": 20}
        out1, out2 = td_path / "run1", td_path / "run2"
        t1_p, h1_p, t1, h1 = splits.write_splits(cat_csv, out1, seed=42, heldout_targets=targets)
        t2_p, h2_p, t2, h2 = splits.write_splits(cat_csv, out2, seed=42, heldout_targets=targets)

        # Exact byte-for-byte determinism
        assert t1_p.read_text(encoding="utf-8") == t2_p.read_text(encoding="utf-8")
        assert h1_p.read_text(encoding="utf-8") == h2_p.read_text(encoding="utf-8")

        # Zero group leakage AND zero SHA-256 leakage across multiple seeds
        for sd in (42, 7, 99, 123, 2026):
            _, _, ts, hs = splits.write_splits(cat_csv, td_path / f"seed_{sd}", seed=sd, heldout_targets=targets)
            train_groups = {c["source_group"] for c in ts["clips"]}
            heldout_groups = {c["source_group"] for c in hs["clips"]}
            assert train_groups.isdisjoint(heldout_groups), f"Group leakage on seed {sd}"

            train_shas = {c["sha256"] for c in ts["clips"] if c.get("sha256")}
            heldout_shas = {c["sha256"] for c in hs["clips"] if c.get("sha256")}
            assert train_shas.isdisjoint(heldout_shas), f"SHA-256 leakage on seed {sd}"

            # Verify duplicate SHA-256 clips are ALWAYS on the same side
            t_motions = {c["motion"] for c in ts["clips"]}
            h_motions = {c["motion"] for c in hs["clips"]}
            a_in_t = "Qingtong_decoder_1000/qt_original_alpha.npz" in t_motions
            b_in_t = "manual_clean_20261022/renamed_duplicate_beta.npz" in t_motions
            a_in_h = "Qingtong_decoder_1000/qt_original_alpha.npz" in h_motions
            b_in_h = "manual_clean_20261022/renamed_duplicate_beta.npz" in h_motions
            assert (a_in_t and b_in_t) or (a_in_h and b_in_h)

            # Verify BONES-SEED mirror pairs stay together
            for i in range(40):
                m1 = f"motion_data_full/sonic_filtered/bones_{i:03d}__A021.motion.npz"
                m2 = f"motion_data_full/sonic_filtered/bones_{i:03d}__A021_M.motion.npz"
                assert (m1 in t_motions) == (m2 in t_motions)

            assert all(c["subset"] != "augmentation" for c in hs["clips"])
            assert all("Excluded" not in c["motion"] for c in ts["clips"] + hs["clips"])
            for sub, target_n in targets.items():
                assert hs["counts"]["by_subset"][sub] >= target_n
                assert ts["counts"]["by_subset"][sub] > 0

        # Hard assertion: missing required stratum OR single-group stratum MUST raise RuntimeError
        missing_100style = [c for c in splits.load_catalog_rows(cat_csv) if c["subset"] != "100style"]
        with pytest.raises(RuntimeError, match="100style"):
            splits.generate_splits(missing_100style, seed=42, heldout_targets=targets)

        single_group_100style = missing_100style + [
            {
                "motion": "100style/100style/OnlyOne/CaptureA__000000_001000/motion.npz",
                "subset": "100style",
                "source_group": "OnlyOne/CaptureA",
                "span_s": 10.0,
                "fps": 50.0,
            },
            {
                "motion": "100style/100style/OnlyOne/CaptureA__001000_002000/motion.npz",
                "subset": "100style",
                "source_group": "OnlyOne/CaptureA",
                "span_s": 10.0,
                "fps": 50.0,
            },
        ]
        with pytest.raises(RuntimeError, match="100style"):
            splits.generate_splits(single_group_100style, seed=42, heldout_targets=targets)


def test_chunking_fk_model_order_qpos_capture_floor_ids_and_blas() -> None:
    """Verify non-dropping chunking, pos+quat FK verification (with negative test), model-order bare qpos,
    capture-level floor, deterministic collision-free output IDs, and unconditional BLAS pinning."""
    sample_str = str(SAMPLE_100STYLE) if SAMPLE_100STYLE.is_file() else ""
    lafan_str = str(SAMPLE_LAFAN) if SAMPLE_LAFAN.is_file() else ""

    out = _run_in_roto_python(
        f"""
import os, sys, tempfile, numpy as np, mujoco, roto
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import g1_to_roto as g

# 0. BLAS thread pinning must override pre-existing env vars unconditionally
for k in g.BLAS_THREAD_ENV_VARS:
    assert os.environ.get(k) == "1", f"{{k}}={{os.environ.get(k)!r}}"

# 1. Chunking edge cases: NEVER drop tails; exact [0, T) full interval coverage
assert g.compute_chunks(1000) == [(0, 1000)]
assert g.compute_chunks(1500) == [(0, 1500)]
assert g.compute_chunks(2020) == [(0, 1000), (1000, 2020)]  # short 20-frame tail merged, NOT dropped!
assert g.compute_chunks(2150) == [(0, 1000), (1000, 2150)]  # short 150-frame tail merged
assert g.compute_chunks(2250) == [(0, 1000), (1000, 2000), (2000, 2250)]
assert g.compute_chunks(6574) == [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 6574)]

# 2. Deterministic collision-free output IDs independent of other clips in invocation
id_a, b_a, rp_a = g.chunk_output_identity("100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz", "100style", 0, 1000)
id_b, b_b, rp_b = g.chunk_output_identity("100style/100style/Angry/Angry_BR__000000_001000/motion.npz", "100style", 0, 1000)
id_a_slice2, _, rp_a2 = g.chunk_output_identity("100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz", "100style", 1000, 2000)
assert rp_a != rp_b and rp_a != rp_a2
assert rp_a.startswith(f"100style/{{b_a}}/Aeroplane_BR__000000_001000_") and rp_a.endswith(".npz")
assert len(id_a.rsplit("_", 1)[1]) == 16
# Normalization invariance (./ prefix, backslashes)
assert g.chunk_output_identity("./100style\\\\100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz", "100style", 0, 1000) == (id_a, b_a, rp_a)

# 3. Bare qpos must be interpreted in MuJoCo model order (NOT BFS) and marked fk_status == "reconstructed"
g1_bot = roto.load_robot("unitree_g1")
g1_model = roto.kin.load_model(g1_bot.model_path)
bfs_ids, bfs_names, bfs_qadrs, _ = g.get_g1_bfs_order(g1_model)
_, _, model_qadrs = roto.kin.hinges(g1_model)
assert list(bfs_qadrs) != list(model_qadrs), "Expected G1 BFS and model hinge orders to differ"

rng = np.random.default_rng(123)
T_syn = 12
q_model = np.repeat(g1_model.qpos0[None, :], T_syn, axis=0)
q_model[:, 0:3] = np.array([0.0, 0.0, 0.80])
q_model[:, 3:7] = np.array([1.0, 0.0, 0.0, 0.0])
q_model[:, model_qadrs] = rng.uniform(-0.35, 0.35, size=(T_syn, len(model_qadrs)))

# Ground-truth FK from direct MuJoCo qpos (model order)
d_gt = mujoco.MjData(g1_model)
gt_bp = np.empty((T_syn, len(bfs_ids), 3), dtype=np.float64)
gt_bq = np.empty((T_syn, len(bfs_ids), 4), dtype=np.float64)
for t in range(T_syn):
    d_gt.qpos[:] = q_model[t]
    mujoco.mj_kinematics(g1_model, d_gt)
    gt_bp[t] = d_gt.xpos[bfs_ids]
    gt_bq[t] = d_gt.xquat[bfs_ids]

with tempfile.TemporaryDirectory() as td:
    qpos_file = Path(td) / "bare_qpos.npz"
    np.savez(qpos_file, qpos=q_model, fps=np.array([50.0]))
    loaded_q = g.load_echo_g1_npz(qpos_file, g1_model, verify_fk=True)
    assert loaded_q.fk_status == "reconstructed", loaded_q.fk_status
    err_mm = float(np.linalg.norm(loaded_q.body_pos_w - gt_bp, axis=-1).max() * 1000.0)
    assert err_mm < 1e-6, f"Bare qpos model-order FK mismatch: {{err_mm}} mm"

    # Also check unverified status when body_pos_w/body_quat_w exist WITHOUT joint_pos
    no_jp_file = Path(td) / "no_joint_pos.npz"
    np.savez(no_jp_file, body_pos_w=gt_bp, body_quat_w=gt_bq, fps=np.array([50.0]))
    loaded_unv = g.load_echo_g1_npz(no_jp_file, g1_model, verify_fk=True)
    assert loaded_unv.fk_status == "unverified", loaded_unv.fk_status

    # Duplicate source_motion in split_json must raise ValueError BEFORE sharding
    dup_split = Path(td) / "dup_split.json"
    dup_split.write_text('{{"clips": [{{"motion": "100style/a.npz", "subset": "100style"}}, {{"motion": "./100style/a.npz", "subset": "100style"}}]}}')
    try:
        g.collect_clip_tasks(catalog=None, split_json=dup_split, input_file=None, data_root=Path(td), subsets_filter=None)
        raise AssertionError("Expected ValueError on duplicate source_motion")
    except ValueError:
        pass

# 4. verify_g1_fk: full pos + sign-invariant quat check AND negative test (identity non-root quats MUST fail!)
sample_path = Path({sample_str!r}) if {sample_str!r} else None
if sample_path is not None and sample_path.is_file():
    loaded = g.load_echo_g1_npz(sample_path, g1_model, verify_fk=True)
    assert loaded.fk_status == "verified"
    assert loaded.fk_pos_err_mm is not None and loaded.fk_pos_err_mm < 1.0
    assert loaded.fk_quat_err_deg is not None and loaded.fk_quat_err_deg < 0.5
    assert len(loaded.body_names) == 30 and loaded.body_names[0] == "pelvis"

    with np.load(sample_path) as z:
        bp_s = z["body_pos_w"].astype(np.float64)
        bq_s = z["body_quat_w"].astype(np.float64)
        jp_s = z["joint_pos"].astype(np.float64)

    # Sign-invariant check: -bq_s must still pass
    p_err, q_err = g.verify_g1_fk(g1_model, bp_s, -bq_s, jp_s)
    assert p_err < 1.0 and q_err < 0.5

    # Negative test: replacing non-root quaternions with identity MUST fail verify_g1_fk!
    bq_bad = bq_s.copy()
    bq_bad[:, 1:, :] = np.array([1.0, 0.0, 0.0, 0.0])
    try:
        g.verify_g1_fk(g1_model, bp_s, bq_bad, jp_s)
        raise AssertionError("Expected verify_g1_fk to FAIL when non-root quaternions are identity!")
    except AssertionError as exc:
        assert "MuJoCo FK mismatch" in str(exc), str(exc)

    # Non-finite input MUST fail verify_g1_fk!
    bp_nan = bp_s.copy()
    bp_nan[0, 1, 0] = np.nan
    try:
        g.verify_g1_fk(g1_model, bp_nan, bq_s, jp_s)
        raise AssertionError("Expected ValueError on NaN input")
    except ValueError:
        pass

    # Capture-level floor from physical G1 sole geometry BEFORE chunking
    # Construct a 2-chunk clip: first 200 frames standing, next 200 frames jumping +0.40 m higher.
    bp_jump = np.concatenate([bp_s[:200], bp_s[:200] + np.array([0.0, 0.0, 0.40])], axis=0)
    bq_jump = np.concatenate([bq_s[:200], bq_s[:200]], axis=0)
    foot_bodies = np.asarray(g1_bot.slots["foot_body_names"]).astype(str)
    cap_floor = g.estimate_capture_g1_floor(bp_jump, bq_jump, loaded.body_names, g1_model, foot_bodies)
    stand_floor = g.estimate_capture_g1_floor(bp_s[:200], bq_s[:200], loaded.body_names, g1_model, foot_bodies)
    assert abs(cap_floor["z0"] - stand_floor["z0"]) < 0.015, (cap_floor, stand_floor)

    # Source conversion using capture-level floor for both A3 and H2
    for gt_path in ({str(A3_G1_TARGETS)!r}, {str(H2_G1_TARGETS)!r}):
        with np.load(gt_path) as zgt:
            g1_targets = {{k: zgt[k] for k in zgt.files}}
        src_stand, floor_stand = g.g1_poses_to_source(bp_jump[:200], bq_jump[:200], loaded.body_names, loaded.fps, g1_targets, floor=cap_floor)
        src_air, _ = g.g1_poses_to_source(bp_jump[200:], bq_jump[200:], loaded.body_names, loaded.fps, g1_targets, floor=cap_floor)
        assert src_stand.fps == 30.0
        assert src_stand.targets.shape[1:] == (426, 3)
        assert np.isfinite(src_stand.targets).all() and np.isfinite(src_stand.normal_targets).all()
        assert np.allclose(np.linalg.norm(src_stand.normal_targets, axis=-1), 1.0, atol=1e-6)
        # Air chunk remains elevated by ~0.40 * scale rather than being falsely re-grounded!
        scale = float(g1_targets["scale"])
        dz = float(src_air.targets[:, :, 2].min() - src_stand.targets[:, :, 2].min())
        assert abs(dz - 0.40 * scale) < 0.02, f"Expected elevated chunk dz~{{0.40*scale:.3f}}, got {{dz:.3f}}"
    print(f"ECHO_FK_AND_SOURCE_OK pos={{loaded.fk_pos_err_mm:.4f}} quat={{loaded.fk_quat_err_deg:.4f}}")
else:
    print("CHUNKS_OK_NO_SAMPLE")

lafan_path = Path({lafan_str!r}) if {lafan_str!r} else None
if lafan_path is not None and lafan_path.is_file():
    loaded_l = g.load_echo_g1_npz(lafan_path, g1_model, verify_fk=True)
    assert loaded_l.fk_status == "verified"
    assert loaded_l.fk_pos_err_mm is not None and loaded_l.fk_pos_err_mm < 1.0
    assert loaded_l.fk_quat_err_deg is not None and loaded_l.fk_quat_err_deg < 0.5
    print(f"LAFAN_FK_OK pos={{loaded_l.fk_pos_err_mm:.4f}} quat={{loaded_l.fk_quat_err_deg:.4f}}")
""",
        extra_env={
            "OMP_NUM_THREADS": "16",
            "OPENBLAS_NUM_THREADS": "16",
            "MKL_NUM_THREADS": "16",
            "NUMEXPR_NUM_THREADS": "16",
            "VECLIB_MAXIMUM_THREADS": "16",
            "BLIS_NUM_THREADS": "16",
        },
    )
    if SAMPLE_100STYLE.is_file():
        assert "ECHO_FK_AND_SOURCE_OK" in out
    else:
        assert "CHUNKS_OK_NO_SAMPLE" in out


def test_feasibility_metrics_no_false_zeros() -> None:
    """Verify strict required QA keys, separate slip fields (None when undefined), and short-clip None jerk/step."""
    out = _run_in_roto_python(
        f"""
import sys, numpy as np, roto
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import g1_to_roto as g

robot = roto.load_robot("a3_ultra_t3d0")
model = roto.kin.load_model(robot.model_path)

# 1. Missing required selfcol_max_mm / pen_max_mm MUST fail (no silent 0.0 default)
q5 = np.repeat(model.qpos0[None, :], 5, axis=0)
for bad_qa in ({{"pen_max_mm": 0.2}}, {{"selfcol_max_mm": 0.1}}, {{"selfcol_max_mm": float("nan"), "pen_max_mm": 0.0}}):
    try:
        g.compute_feasibility_metrics(model, q5, 30.0, bad_qa)
        raise AssertionError(f"Expected failure on bad_qa={{bad_qa}}")
    except (KeyError, ValueError):
        pass

# 2. Separate source_slip_cms vs ground_slip_cms (None when undefined, never false 0.0)
qa_nan_src = {{
    "selfcol_max_mm": 0.5,
    "pen_max_mm": 0.2,
    "slip_cms": float("nan"),
    "ground_slip_cms_mean": 1.75,
    "ground_contact_steps": 14,
    "contact_steps": 10,
}}
toe_empty = np.zeros((5, 0, 3))
heel_empty = np.zeros((5, 0, 3))
m = g.compute_feasibility_metrics(model, q5, 30.0, qa_nan_src, toe=toe_empty, heel=heel_empty)
assert m["self_collision_mm"] == 0.5
assert m["floor_penetration_mm"] == 0.2
assert m["source_slip_cms"] is None
assert m["ground_slip_cms"] == 1.75
assert m["stance_steps"] == 0
assert m["ground_contact_steps"] == 14
assert m["contact_steps"] == 10
assert "planted_slip_cms" not in m

# 3. Short clips: T < 2 -> max_joint_step_deg & max_vel_ratio are None; T < 4 -> max_joint_jerk is None
m1 = g.compute_feasibility_metrics(model, q5[:1], 30.0, qa_nan_src)
assert m1["max_joint_step_deg"] is None and m1["max_vel_ratio"] is None and m1["max_joint_jerk"] is None

m3 = g.compute_feasibility_metrics(model, q5[:3], 30.0, qa_nan_src)
assert m3["max_joint_step_deg"] is not None and m3["max_vel_ratio"] is not None and m3["max_joint_jerk"] is None

m5 = g.compute_feasibility_metrics(model, q5, 30.0, qa_nan_src)
assert m5["max_joint_jerk"] is not None
print("FEASIBILITY_STRICT_OK")
"""
    )
    assert "FEASIBILITY_STRICT_OK" in out


def test_worker_supervisor_crash_and_timeout_isolation() -> None:
    """Verify bounded worker supervision isolates worker crashes & timeouts, replaces only failed workers,
    pins BLAS thread env vars in children, and keeps processing all remaining clips."""
    mock_worker_code = """\
import argparse, json, os, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--_worker-in-fd", type=int, required=True)
ap.add_argument("--_worker-out-fd", type=int, required=True)
args = ap.parse_args()

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    assert os.environ.get(k) == "1", f"Child missing BLAS pin {k}={os.environ.get(k)!r}"

with os.fdopen(args._worker_in_fd, "r", encoding="utf-8", buffering=1) as fin, os.fdopen(
    args._worker_out_fd, "w", encoding="utf-8", buffering=1
) as fout:
    fout.write(json.dumps({"type": "ready"}) + "\\n")
    fout.flush()
    for line in fin:
        msg = json.loads(line)
        if msg.get("type") == "stop":
            break
        src = msg["task"]["source_motion"]
        if "crash" in src:
            os._exit(139)  # simulate SIGSEGV / OOM hard crash
        if "hang" in src:
            time.sleep(10.0)
        summary = Path(msg["task"]["abs_path"]).parent / "summary.jsonl"
        with open(summary, "a", encoding="utf-8") as sf:
            sf.write(json.dumps({"source_motion": src, "status": "ok"}) + "\\n")
        fout.write(json.dumps({"type": "done", "ok": 1, "skip": 0, "err": 0}) + "\\n")
        fout.flush()
"""
    out = _run_in_roto_python(
        f"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import g1_to_roto as g

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    worker_py = td_path / "mock_worker.py"
    worker_py.write_text({mock_worker_code!r}, encoding="utf-8")
    summary_path = td_path / "summary.jsonl"

    tasks = [
        g.ClipTask(source_motion="100style/clip_crash.npz", abs_path=td_path / "a.npz", subset="100style", span_s=10.0),
        g.ClipTask(source_motion="100style/clip_hang.npz", abs_path=td_path / "b.npz", subset="100style", span_s=9.0),
        g.ClipTask(source_motion="100style/clip_ok_1.npz", abs_path=td_path / "c.npz", subset="100style", span_s=8.0),
        g.ClipTask(source_motion="100style/clip_ok_2.npz", abs_path=td_path / "d.npz", subset="100style", span_s=7.0),
    ]

    ok_c, skip_c, err_c = g._run_supervised_workers(
        tasks,
        workers=2,
        clip_timeout_s=0.6,
        roto_robot="a3_ultra_t3d0",
        g1_targets_path=Path({str(A3_G1_TARGETS)!r}),
        g1_robot="unitree_g1",
        robot_id="a3_ultra_t3d0",
        binding_sha256="0" * 64,
        output_dir=td_path,
        summary_path=summary_path,
        max_chunk_frames=1500,
        chunk_frames=1000,
        min_chunk_frames=250,
        overwrite=False,
        verify_fk=False,
        worker_cmd_override=[sys.executable, str(worker_py)],
    )
    assert ok_c == 2 and skip_c == 0 and err_c == 2, (ok_c, skip_c, err_c)
    recs = [json.loads(ln) for ln in summary_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_motion = {{r["source_motion"]: r["status"] for r in recs}}
    assert by_motion["100style/clip_crash.npz"] == "error", by_motion
    assert by_motion["100style/clip_hang.npz"] == "timeout", by_motion
    assert by_motion["100style/clip_ok_1.npz"] == "ok", by_motion
    assert by_motion["100style/clip_ok_2.npz"] == "ok", by_motion
print("SUPERVISOR_ISOLATION_OK")
"""
    )
    assert "SUPERVISOR_ISOLATION_OK" in out


def test_g1_to_roto_robot_resolution_and_cli_parser() -> None:
    """Verify g1_to_roto resolves built-in A3/H2 robot assets + G1 targets and parses sharded CLI flags."""
    out = _run_in_roto_python(
        f"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import g1_to_roto as g

a3_robot, a3_targets = g.resolve_robot_and_targets("agibot_a3", None)
h2_robot, h2_targets = g.resolve_robot_and_targets("unitree_h2", None)
g1_robot, g1_targets = g.resolve_robot_and_targets("unitree_g1", None)
g1_alias_robot, g1_alias_targets = g.resolve_robot_and_targets("g1", None)
assert a3_robot == "a3_ultra_t3d0", a3_robot
assert h2_robot.endswith("s0_assets/unitree_h2/roto"), h2_robot
assert g1_robot == "unitree_g1", g1_robot
assert g1_alias_robot == "unitree_g1", g1_alias_robot
assert a3_targets.resolve() == Path({str(A3_G1_TARGETS)!r}).resolve()
assert h2_targets.resolve() == Path({str(H2_G1_TARGETS)!r}).resolve()
assert g1_targets.resolve() == Path({str(G1_G1_TARGETS)!r}).resolve()
assert g1_alias_targets.resolve() == Path({str(G1_G1_TARGETS)!r}).resolve()

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    split_f = td_path / "train.json"
    split_f.write_text('{{"clips": []}}', encoding="utf-8")
    args = g.build_parser().parse_args([
        "--robot", "agibot_a3",
        "--split-json", str(split_f),
        "--data-root", str(td_path),
        "--output-dir", str(td_path / "out"),
        "--workers", "8",
        "--shard-id", "2",
        "--num-shards", "4",
        "--subsets", "lafan1,100style",
        "--max-chunk-frames", "1500",
        "--chunk-frames", "1000",
        "--clip-timeout", "90.0",
        "--verify-fk",
        "--overwrite",
    ])
    assert args.robot == "agibot_a3"
    assert args.workers == 8 and args.shard_id == 2 and args.num_shards == 4
    assert args.subsets == "lafan1,100style"
    assert args.max_chunk_frames == 1500 and args.chunk_frames == 1000
    assert args.clip_timeout == 90.0 and args.verify_fk and args.overwrite
print("CLI_RESOLVE_OK")
"""
    )
    assert "CLI_RESOLVE_OK" in out


def test_g1_to_roto_end_to_end_solve_and_resume() -> None:
    """End-to-end SQP solve, embedded s0_meta, strict feasibility metrics, idempotent resume,
    summary recovery, and corrupt/mismatched re-solve on a 40-frame slice."""
    if not SAMPLE_100STYLE.is_file():
        return
    out = _run_in_roto_python(
        f"""
import json, sys, tempfile, numpy as np
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import g1_to_roto as g

with np.load({str(SAMPLE_100STYLE)!r}) as z:
    fps, jp, bp, bq = z["fps"], z["joint_pos"][:40], z["body_pos_w"][:40], z["body_quat_w"][:40]

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    src_dir = td / "100style" / "100style" / "Aeroplane" / "Aeroplane_BR__000000_001000"
    src_dir.mkdir(parents=True)
    c1 = src_dir / "motion.npz"
    src_dir2 = td / "100style" / "100style" / "Angry" / "Angry_BR__000000_001000"
    src_dir2.mkdir(parents=True)
    c2 = src_dir2 / "motion.npz"
    np.savez(c1, fps=fps, joint_pos=jp, body_pos_w=bp, body_quat_w=bq)
    np.savez(c2, fps=fps, joint_pos=jp, body_pos_w=bp, body_quat_w=bq)

    m1 = "100style/100style/Aeroplane/Aeroplane_BR__000000_001000/motion.npz"
    m2 = "100style/100style/Angry/Angry_BR__000000_001000/motion.npz"
    split_json = td / "split.json"
    split_json.write_text(json.dumps({{
        "version": 1,
        "seed": 42,
        "clips": [
            {{"motion": m1, "subset": "100style", "span_s": 0.8, "fps": 50.0, "frames": 40}},
            {{"motion": m2, "subset": "100style", "span_s": 0.6, "fps": 50.0, "frames": 40}},
        ],
    }}))

    out_dir = td / "out_a3"
    # 1. Run shard 0 of 2 (1 clip)
    rc = g.main([
        "--robot", "agibot_a3",
        "--split-json", str(split_json),
        "--data-root", str(td),
        "--output-dir", str(out_dir),
        "--shard-id", "0",
        "--num-shards", "2",
        "--workers", "1",
        "--verify-fk",
    ])
    assert rc == 0
    summary = out_dir / "summary_shard_000_of_002.jsonl"
    lines = [json.loads(ln) for ln in summary.read_text().splitlines() if ln.strip()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["status"] == "ok" and rec["subset"] == "100style" and rec["source_motion"] == m1
    assert rec["fk_status"] == "verified"
    assert rec["fk_pos_err_mm"] < 1.0 and rec["fk_quat_err_deg"] < 0.5
    for metric in ("self_collision_mm", "floor_penetration_mm", "max_vel_ratio",
                   "max_joint_step_deg", "max_joint_jerk"):
        assert metric in rec and rec[metric] is not None and np.isfinite(rec[metric]), f"Bad metric {{metric}}: {{rec.get(metric)}}"
    for key in ("source_slip_cms", "ground_slip_cms", "stance_steps", "ground_contact_steps"):
        assert key in rec, f"Missing key {{key}}"
    assert "planted_slip_cms" not in rec

    out_npz = out_dir / rec["rel_path"]
    assert out_npz.is_file()
    # Verify s0_meta embedded inside published npz
    with np.load(out_npz, allow_pickle=False) as zout:
        assert "s0_meta" in zout.files
        meta = json.loads(str(np.asarray(zout["s0_meta"]).item()))
        assert meta["source_motion"] == m1
        assert meta["start_frame"] == 0 and meta["end_frame"] == 40
        assert meta["robot"] == "a3_ultra_t3d0"
        assert meta["fk_status"] == "verified"
        assert len(meta["binding_sha256"]) == 64
        assert isinstance(meta["feasibility"], dict) and isinstance(meta["roto_record"], dict)

    # 2. Normal re-run without --overwrite: idempotent skip (summary stays at 1 line)
    mtime_before = out_npz.stat().st_mtime_ns
    rc2 = g.main([
        "--robot", "agibot_a3",
        "--split-json", str(split_json),
        "--data-root", str(td),
        "--output-dir", str(out_dir),
        "--shard-id", "0",
        "--num-shards", "2",
        "--workers", "1",
    ])
    assert rc2 == 0
    assert out_npz.stat().st_mtime_ns == mtime_before
    lines_after = [json.loads(ln) for ln in summary.read_text().splitlines() if ln.strip()]
    assert len(lines_after) == 1

    # 3. Recovery resume: wipe summary (leave only stale error line) -> recovers ok record from s0_meta without re-solving!
    summary.write_text(json.dumps({{"source_motion": m1, "status": "error", "error": "stale"}}) + "\\n")
    rc3 = g.main([
        "--robot", "agibot_a3",
        "--split-json", str(split_json),
        "--data-root", str(td),
        "--output-dir", str(out_dir),
        "--shard-id", "0",
        "--num-shards", "2",
        "--workers", "1",
    ])
    assert rc3 == 0
    assert out_npz.stat().st_mtime_ns == mtime_before, "Should recover from s0_meta without re-solving"
    lines_rec = [json.loads(ln) for ln in summary.read_text().splitlines() if ln.strip()]
    assert len(lines_rec) == 2 and lines_rec[-1]["status"] == "ok" and lines_rec[-1].get("resumed") is True

    # 4. Corrupt/mismatched output npz: must re-solve and atomically replace even without --overwrite!
    out_npz.write_bytes(b"corrupt_not_an_npz")
    rc4 = g.main([
        "--robot", "agibot_a3",
        "--split-json", str(split_json),
        "--data-root", str(td),
        "--output-dir", str(out_dir),
        "--shard-id", "0",
        "--num-shards", "2",
        "--workers", "1",
    ])
    assert rc4 == 0
    with np.load(out_npz, allow_pickle=False) as zfixed:
        assert "qpos" in zfixed.files and "s0_meta" in zfixed.files
print("E2E_SOLVE_AND_RESUME_OK")
"""
    )
    assert "E2E_SOLVE_AND_RESUME_OK" in out


def test_bind_g1_identity_and_solve() -> None:
    """Validate unitree_g1 identity binding (scale=1.0, 426 slots, exact bind error=0)
    and run a 30-frame G1->G1 roto SQP solve confirming stationary, 0 self-collision, 0 floor penetration."""
    assert G1_G1_TARGETS.is_file(), f"Missing generated G1 identity binding: {G1_G1_TARGETS}"
    assert not (G1_G1_TARGETS.parent / "retarget_slots.npz").exists()

    sample_str = str(SAMPLE_100STYLE) if SAMPLE_100STYLE.is_file() else ""
    out = _run_in_roto_python(
        f"""
import json, sys, tempfile, numpy as np, mujoco, roto
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / 's0_data' / 'retarget')!r})
import bind_g1_to_robot as b
import g1_to_roto as g

# 1. Verify identity binding stats & on-disk g1_targets.npz
fields, stats = b.build_g1_binding("unitree_g1")
assert stats["scale"] == 1.0, stats
assert stats["n_slots"] == 426.0, stats
assert stats["fk_roundtrip_mm"] < 1e-6, stats
assert stats["min_normal_cos"] > 1.0 - 1e-10, stats
assert stats["median_bind_err_mm"] < 1e-6, stats
assert stats["max_bind_err_mm"] < 1e-6, stats
assert stats["max_mesh_dist_mm"] < 0.5, stats

g1_robot_arg, g1_targets_path = g.resolve_robot_and_targets("unitree_g1", None)
assert g1_robot_arg == "unitree_g1"
assert g1_targets_path.resolve() == Path({str(G1_G1_TARGETS)!r}).resolve()

g1_bot = roto.load_robot("unitree_g1")
with np.load(g1_targets_path) as z:
    saved = {{k: z[k] for k in z.files}}
sha = g.validate_g1_targets(saved, g1_bot)
assert sha == str(np.asarray(fields["binding_sha256"]).reshape(-1)[0])
assert float(saved["scale"]) == 1.0
assert float(saved["g1_bind_floor_z"]) == float(saved["tgt_bind_floor_z"])
assert saved["slot_ids"].shape == (426,)

# 2. Run a quick 30-frame G1 -> G1 roto SQP solve
sample_path = Path({sample_str!r}) if {sample_str!r} else None
g1_model = roto.kin.load_model(g1_bot.model_path)
bfs_ids, bfs_names, bfs_qadrs, _ = g.get_g1_bfs_order(g1_model)

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    src_dir = td_path / "100style" / "100style" / "G1Identity" / "G1Identity_BR__000000_000030"
    src_dir.mkdir(parents=True)
    clip_npz = src_dir / "motion.npz"

    if sample_path is not None and sample_path.is_file():
        with np.load(sample_path) as zs:
            np.savez(
                clip_npz,
                fps=zs["fps"],
                joint_pos=zs["joint_pos"][:30],
                body_pos_w=zs["body_pos_w"][:30],
                body_quat_w=zs["body_quat_w"][:30],
            )
    else:
        # Smooth 30-frame synthetic G1 trajectory at 50 fps starting from rest_qpos (feet grounded)
        t_len = 30
        fps = np.array([50.0], dtype=np.float64)
        base_q = np.asarray(g1_bot.rest_qpos, dtype=np.float64)
        if base_q.ndim == 2:
            base_q = base_q[0]
        base_q = base_q.copy()
        # Ground feet at z=0 using physical G1 sole hull
        hulls = g.extract_g1_body_hull_points(g1_model)
        d_tmp = mujoco.MjData(g1_model)
        d_tmp.qpos[:] = base_q
        mujoco.mj_kinematics(g1_model, d_tmp)
        foot_bodies = [str(x) for x in g1_bot.slots["foot_body_names"].tolist()]
        min_foot_z = min(
            float((d_tmp.xmat[g1_model.body(fb).id].reshape(3, 3) @ hulls[fb].T)[2].min() + d_tmp.xpos[g1_model.body(fb).id, 2])
            for fb in foot_bodies
        )
        base_q[2] -= min_foot_z

        q_traj = np.repeat(base_q[None, :], t_len, axis=0)
        phase = np.linspace(0.0, 2.0 * np.pi, t_len)
        # Gentle arm swing (safe from self-collision and floor)
        for jname, amp in (("left_shoulder_pitch_joint", 0.12), ("right_shoulder_pitch_joint", -0.12)):
            jid = g1_model.joint(jname).id
            q_traj[:, int(g1_model.jnt_qposadr[jid])] += amp * np.sin(phase)

        bp = np.empty((t_len, len(bfs_ids), 3), dtype=np.float64)
        bq = np.empty((t_len, len(bfs_ids), 4), dtype=np.float64)
        jp = np.empty((t_len, len(bfs_qadrs)), dtype=np.float64)
        for t in range(t_len):
            d_tmp.qpos[:] = q_traj[t]
            mujoco.mj_kinematics(g1_model, d_tmp)
            bp[t] = d_tmp.xpos[bfs_ids]
            bq[t] = d_tmp.xquat[bfs_ids]
            jp[t] = q_traj[t, bfs_qadrs]
        np.savez(clip_npz, fps=fps, joint_pos=jp, body_pos_w=bp, body_quat_w=bq)

    out_dir = td_path / "out_g1"
    rc = g.main([
        "--robot", "unitree_g1",
        "--input-file", str(clip_npz),
        "--data-root", str(td_path),
        "--output-dir", str(out_dir),
        "--workers", "1",
        "--verify-fk",
    ])
    assert rc == 0, f"g1_to_roto exited with rc={{rc}}"
    summary = out_dir / "summary_shard_000_of_001.jsonl"
    recs = [json.loads(ln) for ln in summary.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 1, recs
    rec = recs[0]
    assert rec["status"] == "ok", rec
    assert rec["robot"] == "unitree_g1", rec
    assert rec["fk_status"] == "verified", rec
    assert rec["reason"] == "stationary", f"Expected stationary, got {{rec['reason']}}"
    assert rec["self_collision_mm"] == 0.0, f"Expected 0.0mm self-collision, got {{rec['self_collision_mm']}}"
    assert rec["floor_penetration_mm"] == 0.0, f"Expected 0.0mm floor penetration, got {{rec['floor_penetration_mm']}}"

    out_npz = out_dir / rec["rel_path"]
    assert out_npz.is_file()
    with np.load(out_npz, allow_pickle=False) as zout:
        assert zout["qpos"].shape[1] == g1_model.nq
        meta = json.loads(str(np.asarray(zout["s0_meta"]).item()))
        assert meta["robot"] == "unitree_g1"
        assert meta["binding_sha256"] == sha
    print(f"G1_IDENTITY_SOLVE_OK reason={{rec['reason']}} sc={{rec['self_collision_mm']}} pen={{rec['floor_penetration_mm']}}")
"""
    )
    assert "G1_IDENTITY_SOLVE_OK" in out
