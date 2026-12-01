"""Declaration-only workload registration backed by compilerinfra_bench.SuiteRegistry."""

from __future__ import annotations

from functools import cache
import importlib
import pkgutil

from compilerinfra_bench import SuiteRegistry

from . import workloads as workloads_pkg
from .exits import override_product_exits
from .loading import load
from .providers import providers


def build_registry(exits=None) -> SuiteRegistry:
    suite = SuiteRegistry(loader=load, providers=providers())
    if exits is not None:
        with override_product_exits(exits):
            return _populate(suite)
    return _populate(suite)


def _populate(suite: SuiteRegistry) -> SuiteRegistry:
    for mod_info in sorted(pkgutil.iter_modules(workloads_pkg.__path__), key=lambda m: m.name):
        if mod_info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{workloads_pkg.__name__}.{mod_info.name}")
        reg_fn = getattr(mod, "register", None)
        if callable(reg_fn):
            reg_fn(suite)
    return suite


@cache
def workloads() -> SuiteRegistry:
    return build_registry()
