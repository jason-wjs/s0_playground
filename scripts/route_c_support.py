"""Simulation-only C4e experiment. No hardware or default policy hooks.

The two streams below must describe the SAME IMU site. At a policy tick we
only have the ten complete 2 ms intervals *preceding* it. A magnitude test
can veto a stance bias estimate. It never supplies a signed correction.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _stencil(h: int, weights: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Apply a position stencil directly to the last 4h intervals of force.

    For semi-implicit integration, the contribution of a(t) to sample j
    is dt^2 * max(j-t, 0). This form avoids an unbounded double integral.
    """
    c = np.asarray(weights, dtype=np.float64)
    i = np.arange(4 * h * 10)
    kernel = sum(w * np.maximum(0, j * h * 10 - i) for j, w in enumerate(c))
    return c, .002**2 * kernel


_SHORT = _stencil(25, [1, -2, 0, 2, -1])
_LONG = _stencil(50, [1, -4, 6, -4, 1])


class SupportVeto:
    """One instance per C4d replay. Discard at episode reset.

    An invalid packet, large localization step, or changed stance command
    clears both the sensor history and the older saved bias. Use only on
    level, continuous support with a 50 Hz policy and 500 Hz IMU.
    """

    def __init__(self, *, limit_rollback: bool = False) -> None:
        self.limit_rollback = limit_rollback
        self._acc = np.empty((2000, 2))
        self._leg = np.empty((201, 2))
        self._history: deque[np.ndarray] = deque(maxlen=150)
        self.reset()

    def reset(self) -> None:
        self._ticks = 0
        self._history.clear()
        self._saved = None
        self._hold = 0
        self.scores_mm = np.zeros((2, 2))
        self.active = False
        self.alarm = False

    def observe(self, attitude: np.ndarray, accel: np.ndarray,
                leg_start: np.ndarray, leg_end: np.ndarray) -> None:
        """Append one completed interval using pre-integration estimated wxyz."""
        if (attitude.shape != (10, 4) or accel.shape != (10, 3)
                or leg_start.shape != (3,) or leg_end.shape != (3,)):
            raise ValueError("Expected 10 IMU samples and two leg poses per 20 ms")
        if (not np.isfinite(accel).all() or not np.isfinite(attitude).all()
                or not np.isfinite(leg_start).all() or not np.isfinite(leg_end).all()
                or np.max(abs(np.sum(attitude**2, axis=1) - 1.)) > 1e-6):
            raise ValueError("Invalid measurements")
        if self._ticks and not np.array_equal(self._leg[-1], leg_start[:2]):
            raise ValueError("Non-contiguous leg measurements")
        v = attitude[:, 1:]
        force = accel + 2 * np.cross(v, attitude[:, :1] * accel + np.cross(v, accel))
        self._acc[:-10] = self._acc[10:]
        self._acc[-10:] = force[:, :2]
        self._leg[:-1] = self._leg[1:]
        self._leg[-2] = leg_start[:2]
        self._leg[-1] = leg_end[:2]
        self._ticks += 1
        for row, h, (c, kernel) in ((0, 25, _SHORT), (1, 50, _LONG)):
            if self._ticks >= 4 * h:
                x = kernel @ self._acc[-len(kernel):]
                self.scores_mm[row] = 1000 * (x - c @ self._leg[-4 * h - 1::h])

    def step(self, stance, packet: np.ndarray, ref: np.ndarray,
             gyro: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Apply the unmodified C4d step, then optionally veto its XY update."""
        if not stance.zero_vxy:
            raise ValueError("Requires the C4d stance filter")
        previous = stance.last_packet
        old = stance.delta.copy() if self.limit_rollback else None
        reset = (packet[7] != 1 or previous is None or stance.last_ref is None
                 or not np.array_equal(stance.last_ref, ref[[0, 1, 4, 5]])
                 or np.linalg.norm(packet[:2] - previous[:2]) > .006)
        out = stance.step(packet, ref, gyro, qd)
        if reset:
            self.reset()
        self.alarm = bool(np.max(np.linalg.norm(self.scores_mm, axis=1)) >= 5.)
        if self.alarm:
            if self._saved is None:
                self._saved = self._history[0].copy()
            self._hold = 100
        self.active = self._saved is not None
        if self.active:
            if old is None:
                stance.delta[:] = self._saved
            else:
                # C4f. Apply the stance filter's existing 0.5 mm per-tick
                # bound to a rollback too. A packet reset still clears it.
                change = self._saved - old
                step = .0005 / max(.0005, float(np.linalg.norm(change)))
                stance.delta[:] = old + step * change
            out = out.copy()
            out[:2] = packet[:2] - stance.delta
            if not self.alarm:
                self._hold -= 1
                if self._hold == 0:
                    self._saved = None
        self._history.append(stance.delta.copy())
        return out
