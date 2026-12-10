"""agent_synth 2.0: Object-Centric Loco-Manipulation DSL -> roto Whole-Trajectory SQP.

All exports are lazy-loaded via ``__getattr__`` so importing ``s0_data.agent_synth.roto_solver``
can pin BLAS/OpenMP thread counts to 1 BEFORE ``numpy`` or ``scipy`` is ever imported.
"""

from __future__ import annotations

from typing import Any

_DSL_EXPORTS = frozenset(
    {
        "FAMILIES",
        "FAMILY_STAGES",
        "SPARSE5_ORDER",
        "ContactSchedule",
        "GraspConstraint",
        "MorphologyProfile",
        "NominalPose",
        "ObjectTrack",
        "RobotTaskTrack",
        "SceneSpec",
        "generate_multi_robot_coop_scene",
        "generate_scene",
    }
)
_GEN_EXPORTS = frozenset({"CLIP_TYPES"})

__all__ = sorted(_DSL_EXPORTS | _GEN_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _DSL_EXPORTS:
        from s0_data.agent_synth import dsl

        return getattr(dsl, name)
    if name in _GEN_EXPORTS:
        from s0_data.agent_synth import generator

        return getattr(generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
