"""Native LocoManiLab evaluation & Fast-RUA SFT harness for System-0 Sparse5 policies.

Top-level imports stay lightweight (pure stdlib + numpy + scipy + yaml + PIL) so both
Python 3.12 (``s0_playground/.venv``) and Python 3.11 (``locomanilab/.venv``) can
import ``harness`` cleanly. MuJoCo, robosuite, robocasa, locomanilab, and onnxruntime
are imported lazily inside runtime methods.
"""

from __future__ import annotations

from harness.env_adapter import (
    DEFAULT_LOCOMANILAB_ROOT,
    DEFAULT_POLICY_YAML,
    DEX3_GRASP_POCKET_IN_WRIST,
    DEX3_JOINT_SUFFIXES,
    DEX3_KD,
    DEX3_KP,
    DEX3_PRESETS,
    NativeLocoManiLabEnv,
    add_axis_ticks,
    camera_intrinsics,
    get_dex3_preset,
    load_benchmark_task_spec,
    norm_to_pixel,
    perceive_points_in_O,
    perceive_regions_in_O,
    render_marked_rgb,
    unproject_pixel_to_O,
    unproject_pixel_to_world,
)

__all__ = [
    "DEFAULT_LOCOMANILAB_ROOT",
    "DEFAULT_POLICY_YAML",
    "DEX3_GRASP_POCKET_IN_WRIST",
    "DEX3_JOINT_SUFFIXES",
    "DEX3_KD",
    "DEX3_KP",
    "DEX3_PRESETS",
    "NativeLocoManiLabEnv",
    "add_axis_ticks",
    "camera_intrinsics",
    "get_dex3_preset",
    "load_benchmark_task_spec",
    "norm_to_pixel",
    "perceive_points_in_O",
    "perceive_regions_in_O",
    "render_marked_rgb",
    "unproject_pixel_to_O",
    "unproject_pixel_to_world",
]
