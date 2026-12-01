"""Public benchmark API; importing it requires neither Intent nor a device SDK."""

from importlib import import_module

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("intentdsl-bench")
except Exception:
    __version__ = "0.3.0"

_EXPORTS = {
    "Case": (".model", "Case"),
    "Environment": (".model", "Environment"),
    "Implementation": (".model", "Implementation"),
    "Measurement": (".model", "Measurement"),
    "PreparedCall": (".model", "PreparedCall"),
    "Workload": (".model", "Workload"),
    "BenchError": (".model", "BenchError"),
    "ExpressionGap": (".model", "ExpressionGap"),
    "EnvironmentUnavailable": (".model", "EnvironmentUnavailable"),
    "callable_implementation": (".api", "callable_implementation"),
    "load_environment": (".environments", "load_environment"),
    "load_workload": (".loading", "load_workload"),
    "RunRequest": (".request", "RunRequest"),
    "RunOutcome": (".service", "RunOutcome"),
    "run": (".service", "run"),
}

__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(import_module(mod_name, __name__), attr)
    globals()[name] = value
    return value
