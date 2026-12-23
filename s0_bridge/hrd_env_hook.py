"""Pure-stdlib, zero-overhead lazy sitecustomize hook for the HRD B2+S0 adapter.

Lives directly under ``s0_bridge`` (whose ``__init__.py`` has zero third-party
imports), so importing ``s0_bridge.hrd_env_hook`` from ``sitecustomize.py`` is
100% pure-stdlib and NEVER imports ``mujoco``, ``numpy``, ``onnxruntime``, or
``s0_bridge.runtime`` inside lightweight ``multiprocessing`` ``spawn`` helper
subprocesses (such as Dojo's ``QualityTraceWriter``) unless ``hrd.g1plus.session``
is actually imported.
"""

from __future__ import annotations

import importlib.abc
import json
import os
from pathlib import Path
import sys
from typing import Any

ENV_ADAPTER_SPEC = "HRD_B2_S0_ADAPTER_SPEC"


def _spec_has_global_feedback(raw: str) -> bool:
    text = raw.strip()
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    data = json.loads(text)
    return isinstance(data, dict) and data.get("global_feedback") is not None


class _PostImportEnvLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, env_var: str):
        self._orig = orig_loader
        self._env_var = env_var

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        remove_lazy_hrd_env_finders()
        raw = os.environ.get(self._env_var, "").strip()
        if not raw:
            return
        if _spec_has_global_feedback(raw):
            from s0_bridge.runtime.route_a_adapter import (
                RouteAAdapterConfig,
                install_route_a_hrd_adapter_global,
            )

            cfg = RouteAAdapterConfig.from_json(raw)
            install_route_a_hrd_adapter_global(cfg)
        else:
            from s0_bridge.runtime.b2_s0_adapter import (
                B2S0AdapterConfig,
                install_hrd_b2_s0_adapter_global,
            )

            cfg = B2S0AdapterConfig.from_json(raw)
            install_hrd_b2_s0_adapter_global(cfg)


class _LazyHrdEnvFinder(importlib.abc.MetaPathFinder):
    _is_hrd_b2_s0_lazy_finder = True

    def __init__(self, env_var: str):
        self.env_var = env_var
        self._active = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "hrd.g1plus.session" or self._active:
            return None
        self._active = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    # Do NOT remove self here: callers like importlib.util.find_spec()
                    # discover the spec without executing it. Removal happens in
                    # _PostImportEnvLoader.exec_module() or explicit installation.
                    spec.loader = _PostImportEnvLoader(spec.loader, self.env_var)
                    return spec
            return None
        finally:
            self._active = False


def remove_lazy_hrd_env_finders() -> None:
    """Remove any pending lazy HRD adapter meta_path finders (prevents re-entrancy)."""
    sys.meta_path[:] = [
        finder for finder in sys.meta_path if not getattr(finder, "_is_hrd_b2_s0_lazy_finder", False)
    ]


def install_hrd_b2_s0_adapter_from_env_lazy(env_var: str = ENV_ADAPTER_SPEC) -> bool:
    """Register a pure-stdlib lazy import hook when ``env_var`` is set.

    Returns ``True`` if ``env_var`` is non-empty and the hook is active (or
    applied immediately when ``hrd.g1plus.session`` is already loaded), and
    ``False`` when ``env_var`` is unset/empty.
    """
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return False
    if "hrd.g1plus.session" in sys.modules:
        if _spec_has_global_feedback(raw):
            from s0_bridge.runtime.route_a_adapter import (
                RouteAAdapterConfig,
                install_route_a_hrd_adapter_global,
            )

            cfg = RouteAAdapterConfig.from_json(raw)
            install_route_a_hrd_adapter_global(cfg)
            return True
        from s0_bridge.runtime.b2_s0_adapter import (
            B2S0AdapterConfig,
            install_hrd_b2_s0_adapter_global,
        )

        cfg = B2S0AdapterConfig.from_json(raw)
        install_hrd_b2_s0_adapter_global(cfg)
        return True
    for finder in sys.meta_path:
        if isinstance(finder, _LazyHrdEnvFinder) and finder.env_var == env_var:
            return True
    sys.meta_path.insert(0, _LazyHrdEnvFinder(env_var))
    return True


__all__ = [
    "ENV_ADAPTER_SPEC",
    "install_hrd_b2_s0_adapter_from_env_lazy",
    "remove_lazy_hrd_env_finders",
]
