"""Low-latency ONNX Runtime wrapper with optional CPU affinity pinning and benchmarking."""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import onnxruntime as ort


def benchmark_onnx(
    module: ONNXModule,
    sample_inputs: Mapping[str, np.ndarray],
    *,
    runs: int = 100,
    warmup: int = 10,
    desc: str = "onnx",
    verbose: bool = False,
) -> dict[str, float]:
    """Measure CPU inference latency distribution (in milliseconds)."""
    for _ in range(max(0, warmup)):
        module(sample_inputs)

    times_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        module(sample_inputs)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    stats = {
        "runs": float(len(times_ms)),
        "mean_ms": float(statistics.mean(times_ms)),
        "std_ms": float(statistics.pstdev(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p90_ms": float(np.percentile(times_ms, 90)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
    }
    if verbose:
        print(
            f"[ONNX:{desc}] runs={int(stats['runs'])} mean={stats['mean_ms']:.3f}ms "
            f"p50={stats['p50_ms']:.3f}ms p95={stats['p95_ms']:.3f}ms p99={stats['p99_ms']:.3f}ms"
        )
    return stats


class ONNXModule:
    """Thin, deterministic ONNXRuntime wrapper for real-time control loops."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        cpu_affinity: Sequence[int] | None = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        if cpu_affinity is not None:
            self._bind_affinity(cpu_affinity)

        sess_options = ort.SessionOptions()
        if intra_op_num_threads is not None:
            sess_options.intra_op_num_threads = int(intra_op_num_threads)
        elif cpu_affinity is not None and len(cpu_affinity) > 0:
            sess_options.intra_op_num_threads = len(cpu_affinity)
        else:
            sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = int(inter_op_num_threads)
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=list(providers),
        )
        self.input_meta = list(self.session.get_inputs())
        self.output_meta = list(self.session.get_outputs())
        self.input_names: tuple[str, ...] = tuple(i.name for i in self.input_meta)
        self.output_names: tuple[str, ...] = tuple(o.name for o in self.output_meta)
        self.input_shapes: dict[str, tuple[int | str | None, ...]] = {
            i.name: tuple(i.shape) for i in self.input_meta
        }
        self.output_shapes: dict[str, tuple[int | str | None, ...]] = {
            o.name: tuple(o.shape) for o in self.output_meta
        }

    @staticmethod
    def _bind_affinity(cpus: Sequence[int]) -> list[int]:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            return []
        try:
            allowed = sorted(os.sched_getaffinity(0))
            target = [int(c) for c in cpus if int(c) in allowed]
            if target:
                os.sched_setaffinity(0, set(target))
            return target
        except OSError:
            return []

    def __call__(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name not in inputs:
                raise KeyError(f"Missing ONNX input {name!r}; expected {self.input_names}")
            arr = np.ascontiguousarray(inputs[name], dtype=np.float32)
            feed[name] = arr
        raw_outputs = self.session.run(list(self.output_names), feed)
        return {name: val for name, val in zip(self.output_names, raw_outputs)}

    def benchmark(self, sample_inputs: Mapping[str, np.ndarray] | None = None, **kwargs) -> dict[str, float]:
        if sample_inputs is None:
            sample_inputs = {}
            for meta in self.input_meta:
                shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
                sample_inputs[meta.name] = np.zeros(shape, dtype=np.float32)
        return benchmark_onnx(self, sample_inputs, desc=self.model_path.stem, **kwargs)
