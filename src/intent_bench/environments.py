"""Named execution settings, independent of compiler backend selection."""
from dataclasses import asdict, fields
import json
import os
from pathlib import Path

from .model import Environment


def environment_directory():
    configured = os.environ.get("INTENT_BENCH_ENVIRONMENTS")
    if configured:
        return Path(configured).expanduser()
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home()/".config"))/"intent-bench/environments"


def environment_path(name):
    path = Path(name).expanduser()
    if path.is_file():
        return path.resolve()
    path = environment_directory()/(name+".json")
    if not path.is_file():
        raise FileNotFoundError(f"environment {name!r} not found in {environment_directory()}")
    return path


def load_environment(name=None, **overrides):
    values = json.loads(environment_path(name).read_text()) if name else {}
    values.pop("description", None)
    values.setdefault("name", Path(name).stem if name else "local")
    allowed = {field.name for field in fields(Environment)}
    unknown = set(values)-allowed
    if unknown:
        raise ValueError(f"unknown environment fields: {sorted(unknown)}")
    options = {**values.get("options", {}), **(overrides.pop("options", None) or {})}
    values.update({key:value for key,value in overrides.items() if value is not None})
    values["options"] = options
    values.setdefault("device", "auto")
    if values.get("intent_root"):
        values["intent_root"] = Path(values["intent_root"]).expanduser()
    if values.get("output_root"):
        values["output_root"] = Path(values["output_root"]).expanduser()
    host = values.get("host") or options.get("host")
    if values.get("transport") not in (None, "local") or host or values.get("remote_output_root"):
        raise ValueError(
            "SSH remote environments have been removed; install Intent and Intent-Bench on the target machine "
            "and run intent-bench in-place"
        )
    return Environment(**values)


def describe_environment(environment):
    values = asdict(environment)
    if values["intent_root"] is not None:
        values["intent_root"] = str(values["intent_root"])
    if values["output_root"] is not None:
        values["output_root"] = str(values["output_root"])
    return values


def list_environments():
    return [{"name":path.stem,"path":str(path),**json.loads(path.read_text())}
            for path in sorted(environment_directory().glob("*.json"))]
