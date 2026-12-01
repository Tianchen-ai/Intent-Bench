"""Shared dynamic module loader and launch helpers for upstream reference kernels."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from intent_bench.implementations.context import Context

PACKAGE_ROOT = Path(__file__).resolve().parent
REFERENCES_ROOT = PACKAGE_ROOT / "references"
CUTILE_TUNING_LAUNCH_TIMEOUT_SECONDS = 3

_stage_observer: ContextVar[Callable[[str], None] | None] = ContextVar(
    "preparation_stage_observer", default=None
)


class PipelineStageError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@contextmanager
def observe_stages(observer: Callable[[str], None]):
    token = _stage_observer.set(observer)
    try:
        yield
    finally:
        _stage_observer.reset(token)


def report_stage(stage: str) -> None:
    observer = _stage_observer.get()
    if observer is not None:
        observer(stage)


def load_module(path: Path, name: str):
    path = Path(path)
    if name in sys.modules:
        loaded = sys.modules[name]
        loaded_path = Path(getattr(loaded, "__file__", ""))
        if loaded_path != path:
            raise ImportError(
                f"module name {name!r} already belongs to {loaded_path}, not {path}"
            )
        return loaded
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load source module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def initial_launch(function, *, side: str):
    import torch

    stage = f"{side}_provider_jit_or_initial_launch"
    report_stage(stage)
    try:
        result = function()
        torch.cuda.synchronize()
    except Exception as error:
        raise PipelineStageError(stage, str(error)) from error
    report_stage("adapter_preparation")
    return result


def functional_launch(function):
    from intent_bench.model import PreparedCall

    state: dict[str, object] = {}
    fn_holder = [function]

    def launch():
        state["output"] = fn_holder[0]()
        return state["output"]

    call = PreparedCall(launch=launch, result=lambda: state["output"])
    call._fn_holder = fn_holder
    return call


def reference_launch(function):
    from intent_bench.model import PreparedCall

    result = {}

    def run():
        result["value"] = function()

    return PreparedCall(run, lambda: result["value"])


def _resolve_ref_path(context: Context | None, relative_path: str) -> Path:
    base = context.project_root if context is not None and context.project_root is not None else PACKAGE_ROOT
    cand = base / relative_path
    if cand.exists():
        return cand
    return REFERENCES_ROOT / relative_path


def runtime_module(context: Context | None, relative_path: str, name: str):
    report_stage("source_loading")
    try:
        module = load_module(_resolve_ref_path(context, relative_path), name)
    except Exception as error:
        raise PipelineStageError("source_loading", str(error)) from error
    report_stage("adapter_preparation")
    return module


def official_source(context: Context | None, runtime_path: str, name: str):
    runtime = runtime_module(context, runtime_path, f"{name}_runtime")
    report_stage("source_loading")
    try:
        module = runtime.load_source()
    except Exception as error:
        raise PipelineStageError("source_loading", str(error)) from error
    report_stage("adapter_preparation")
    return module


def tilegym_source(
    context: Context | None,
    source_path: str,
    name: str,
    *,
    needs_utils: bool = False,
    needs_splitk: bool = False,
    needs_gelu: bool = False,
):
    runtime = runtime_module(
        context,
        "references/tilegym/support/runtime.py",
        "intent_v2_cutile_tilegym_runtime",
    )
    module_name = (
        f"tilegym.ops.cutile.activation._intent_v2_{name}"
        if needs_gelu
        else f"tilegym.ops.cutile._intent_v2_{name}"
    )
    report_stage("source_loading")
    try:
        module = runtime.load_source(
            _resolve_ref_path(context, source_path),
            module_name,
            needs_utils=needs_utils,
            needs_splitk=needs_splitk,
            needs_gelu=needs_gelu,
        )
    except Exception as error:
        raise PipelineStageError("source_loading", str(error)) from error
    report_stage("adapter_preparation")
    return module
