"""Shared pure helpers for domain workload modules."""

from __future__ import annotations

from functools import partial
import sys
from typing import Sequence
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_implementation_names
from ..implementations.v2_program import bind as bind_v2, resolve_variant_symbol
from ..model import Implementation, Workload
from ..providers import provider_implementations


def domain_spec(
    *,
    family: str,
    oracle: str,
    cases,
    workload_id: str | None = None,
    v2_symbol: str | None = None,
    v2_args=None,
    tags: Sequence[str] = (),
    default_baseline: str | None = None,
) -> dict:
    frame = sys._getframe(1)
    return {
        "family": family,
        "oracle": oracle,
        "cases": cases,
        "workload_id": workload_id,
        "v2_symbol": v2_symbol,
        "v2_args": v2_args,
        "tags": tuple(tags),
        "default_baseline": default_baseline,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


def bf16_tensor(rng, shape, scale=1.0):
    import torch

    arr = rng.standard_normal(shape, dtype=np.float32) * scale
    return torch.from_numpy(arr).to(torch.bfloat16)


def f16_tensor(rng, shape, scale=1.0):
    import torch

    arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float16)
    return torch.from_numpy(arr)


def transfer_tensors(args, device):
    import torch

    moved = transfer_to_device(args, device)
    return tuple(
        x.contiguous() if isinstance(x, torch.Tensor) else x for x in moved
    )


def register_domain(suite, *, factory: str, specs: dict[str, dict]):
    """Declaratively register domain workloads into SuiteRegistry with caller source lines."""
    v2_exits = v2_implementation_names()
    for name, cfg in specs.items():
        wname = cfg.get("workload_id") or name
        all_tags = (wname, *cfg.get("tags", ()))
        suite.register(
            name=wname,
            family=cfg["family"],
            factory=factory,
            argument=name,
            tags=all_tags,
            implementations=v2_exits,
            oracle=cfg["oracle"],
            default_baseline=cfg.get("default_baseline"),
            source_file=cfg["source_file"],
            source_line=cfg["source_line"],
        )


def build_domain_workload(
    name: str,
    *,
    specs: dict[str, dict],
    inputs_fn,
    oracle_fn,
    tolerance_fn=None,
) -> Workload:
    cfg = specs[name]
    wname = cfg.get("workload_id") or name
    all_tags = (wname, *cfg.get("tags", ()))
    oracle_bound = partial(oracle_fn, name)

    def prepare_v2(impl, case, data, env):
        device = resolve_backend_device(env, impl, tags=all_tags)
        backend = impl.partition(":")[2]
        raw_symbol = cfg.get("v2_symbol") or name
        symbol = resolve_variant_symbol(wname, raw_symbol, case=case, env=env, device=device)
        v2_data = transfer_tensors(data, device)
        if v2_args_fn := cfg.get("v2_args"):
            v2_data = v2_args_fn(*v2_data)
        return bind_v2(symbol, backend, v2_data, env, device)

    impls = provider_implementations(all_tags, oracle=oracle_bound)
    for impl in v2_implementation_names():
        impls[impl] = Implementation(impl, partial(prepare_v2, impl))
    return Workload(
        wname,
        cfg["cases"](),
        partial(inputs_fn, name),
        impls,
        oracle=oracle_bound,
        tolerance=tolerance_fn,
        family=cfg["family"],
        default_baseline=cfg.get("default_baseline"),
    )
