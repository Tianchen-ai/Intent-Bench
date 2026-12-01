"""Load IntentDSL operator examples from an Intent source checkout (`INTENT_ROOT`)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

_CACHE: dict[Path, ModuleType] = {}


def resolve_intent_root(env: Any = None) -> Path:
    """Resolve the Intent repository checkout containing `examples/<domain>/`."""
    candidates: list[Path] = []
    env_root = getattr(env, "intent_root", None) if env is not None else None
    if env_root:
        candidates.append(Path(env_root))
    raw_env = os.environ.get("INTENT_ROOT", "").strip()
    if raw_env:
        candidates.append(Path(raw_env))
    try:
        import intentdsl

        pkg_init = Path(intentdsl.__file__).resolve()
        candidates.append(pkg_init.parent / "_manual")
        if len(pkg_init.parents) >= 4:
            candidates.append(pkg_init.parents[3])
    except Exception:
        pass
    bench_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        (
            bench_root.parent / "Intent",
            bench_root.parent / "intentdsl",
            bench_root.parent / "compilerinfra" / "projects" / "intentdsl",
        )
    )
    for cand in candidates:
        root = cand.expanduser().resolve()
        if (root / "examples" / "__init__.py").is_file():
            return root
    raise FileNotFoundError(
        "Intent examples checkout not found; set INTENT_ROOT=/path/to/Intent or pass --intent-root"
    )


def load_intent_examples(env: Any = None) -> ModuleType:
    """Import `examples` package from the resolved Intent checkout."""
    root = resolve_intent_root(env)
    cached = _CACHE.get(root)
    if cached is not None:
        return cached
    examples_dir = root / "examples"
    init_py = examples_dir / "__init__.py"
    digest = hashlib.sha1(str(examples_dir).encode("utf-8")).hexdigest()[:12]
    pkg_name = f"_intentdsl_examples_{digest}"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        init_py,
        submodule_search_locations=[str(examples_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Intent examples package from {init_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    _CACHE[root] = module
    return module
