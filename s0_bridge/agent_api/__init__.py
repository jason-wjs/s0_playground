"""System-0 <-> Upstream Agent streaming API: schemas, safety governor, and ZMQ transport."""

from typing import TYPE_CHECKING

from .governor import AgentCommandGovernor, GovernorConfig
from .schema import SPARSE5_KEYPOINT_NAMES, AgentFeedback, Sparse5Frame

if TYPE_CHECKING:
    from .transport import Sparse5AgentClient, Sparse5AgentServer


def __getattr__(name):
    # In-process simulation (including HRD) needs no ZeroMQ installation.
    if name in {"Sparse5AgentClient", "Sparse5AgentServer"}:
        from . import transport

        return getattr(transport, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SPARSE5_KEYPOINT_NAMES",
    "AgentCommandGovernor",
    "AgentFeedback",
    "GovernorConfig",
    "Sparse5AgentClient",
    "Sparse5AgentServer",
    "Sparse5Frame",
]
