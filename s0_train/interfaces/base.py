"""Controller interface registry for s0_train.

Each interface declares the policy observation/command contract and default Stage-1 / Stage-2
training flags, independent of robot morphology.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ControllerInterfaceSpec:
    name: str
    engine_interface: str  # "sparse5" or "joint" in PartyMimic engine
    description: str
    goal_frames: int = 10
    history_steps: int = 10
    stage1_args: tuple[str, ...] = ()
    stage2_args: tuple[str, ...] = ()
    extra_meta: dict[str, str] = field(default_factory=dict)


_REGISTRY: dict[str, ControllerInterfaceSpec] = {}


def register_interface(spec: ControllerInterfaceSpec) -> ControllerInterfaceSpec:
    _REGISTRY[spec.name] = spec
    return spec


def get_interface(name: str) -> ControllerInterfaceSpec:
    if not _REGISTRY:
        # Lazy load built-in interfaces
        from . import sparse5  # noqa: F401
    if name not in _REGISTRY:
        raise KeyError(f"Unknown interface {name!r}. Available: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_interfaces() -> list[str]:
    if not _REGISTRY:
        from . import sparse5  # noqa: F401
    return sorted(_REGISTRY.keys())
