"""Joint index mapping between policy order and simulation / hardware order."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class JointMapper:
    """Bi-directional index mapper between two named joint spaces."""

    def __init__(
        self,
        from_joint_names: Sequence[str],
        to_joint_names: Sequence[str],
        *,
        strict: bool = True,
    ) -> None:
        self.from_names: tuple[str, ...] = tuple(from_joint_names)
        self.to_names: tuple[str, ...] = tuple(to_joint_names)
        if len(set(self.from_names)) != len(self.from_names):
            raise ValueError("Duplicate joint names in from_joint_names")
        if len(set(self.to_names)) != len(self.to_names):
            raise ValueError("Duplicate joint names in to_joint_names")
        if strict:
            missing_in_to = [n for n in self.from_names if n not in self.to_names]
            missing_in_from = [n for n in self.to_names if n not in self.from_names]
            if missing_in_to or missing_in_from:
                raise ValueError(
                    "JointMapper strict bijection failed: "
                    f"missing_in_target={missing_in_to}, extra_in_target={missing_in_from}"
                )
        self.is_identity: bool = self.from_names == self.to_names

        from_idx_map = {name: i for i, name in enumerate(self.from_names)}
        to_idx_map = {name: i for i, name in enumerate(self.to_names)}

        self.from_to_idx = np.full(len(self.from_names), -1, dtype=np.int64)
        for i, name in enumerate(self.from_names):
            if name in to_idx_map:
                self.from_to_idx[i] = to_idx_map[name]

        self.to_from_idx = np.full(len(self.to_names), -1, dtype=np.int64)
        for i, name in enumerate(self.to_names):
            if name in from_idx_map:
                self.to_from_idx[i] = from_idx_map[name]

        self._valid_from = np.nonzero(self.from_to_idx >= 0)[0]
        self._mapped_to = self.from_to_idx[self._valid_from]
        self._valid_to = np.nonzero(self.to_from_idx >= 0)[0]
        self._mapped_from = self.to_from_idx[self._valid_to]

    def map_action_from_to(
        self,
        action_from: np.ndarray,
        default_values: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map an array from ``from_names`` order to ``to_names`` order."""
        src = np.asarray(action_from, dtype=np.float32)
        if self.is_identity:
            return src.copy()
        if default_values is None:
            out = np.zeros(len(self.to_names), dtype=src.dtype)
        else:
            out = np.asarray(default_values, dtype=src.dtype).copy()
        out[self._mapped_to] = src[self._valid_from]
        return out

    def map_state_to_from(
        self,
        state_to: np.ndarray,
        default_values: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map an array from ``to_names`` order back to ``from_names`` order."""
        src = np.asarray(state_to, dtype=np.float32)
        if self.is_identity:
            return src.copy()
        if default_values is None:
            out = np.zeros(len(self.from_names), dtype=src.dtype)
        else:
            out = np.asarray(default_values, dtype=src.dtype).copy()
        out[self._mapped_from] = src[self._valid_to]
        return out

    def map_parameters_to_from(self, params_to: np.ndarray) -> np.ndarray:
        return self.map_state_to_from(params_to)

    def get_valid_mapping_mask(self) -> tuple[np.ndarray, np.ndarray]:
        return self.from_to_idx >= 0, self.to_from_idx >= 0

    def get_mapping_info(self) -> dict[str, object]:
        from_mask, to_mask = self.get_valid_mapping_mask()
        mapped_from = [self.from_names[i] for i in range(len(self.from_names)) if from_mask[i]]
        mapped_to = [self.to_names[i] for i in range(len(self.to_names)) if to_mask[i]]
        unmapped_from = [self.from_names[i] for i in range(len(self.from_names)) if not from_mask[i]]
        unmapped_to = [self.to_names[i] for i in range(len(self.to_names)) if not to_mask[i]]
        return {
            "from_space_size": len(self.from_names),
            "to_space_size": len(self.to_names),
            "mapped_joints": len(mapped_from),
            "is_identity": self.is_identity,
            "mapped_from_joints": mapped_from,
            "mapped_to_joints": mapped_to,
            "unmapped_from_joints": unmapped_from,
            "unmapped_to_joints": unmapped_to,
        }
