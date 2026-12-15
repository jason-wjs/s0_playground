from abc import ABC, abstractmethod
from typing import Literal

import mujoco
import numpy as np


class BaseScene(ABC):
    scene_id: str
    display_name: str
    role: Literal["debug", "dev", "heldout"]
    default_prompt: str

    def build_spec(self, mspec, seed, robot_spec):
        """Add scene geometry before compilation. The composer supplies the floor."""

    def reset_state(self, model, data, seed, robot_spec):
        """Initialize scene state after the robot's kinematic reset."""

    def sample(self, model, data) -> dict:
        """Sample physical evidence at each control tick."""
        return {"time": float(data.time)}

    @abstractmethod
    def verify(self, model, data, history) -> dict:
        """Check the current state and the continuous final 0.5 seconds."""

    @staticmethod
    def settled(data, history, key):
        tail = history[-26:]
        return bool(
            len(tail) == 26
            and abs(tail[-1]["time"] - data.time) < 1e-6
            and np.allclose(np.diff([row["time"] for row in tail]), 0.02)
            and all(row.get(key) for row in tail)
            and not any(row.get("fell", True) for row in history)
        )

    @staticmethod
    def no_weld(model):
        return not np.any(model.eq_type == mujoco.mjtEq.mjEQ_WELD)
