"""Ordered recurrence and state-space scan workloads."""

from __future__ import annotations

import numpy as np

from ..model import Case
from ._domain_common import (
    build_domain_workload,
    domain_spec,
    register_domain,
)

SPECS = {
    "selective_state_scan": domain_spec(
        workload_id="corpus/mojo/selective_state_scan",
        family="streaming",
        oracle="intent_bench.references.pytorch_cpu:selective_state_scan",
        cases=lambda: [Case("B128-L4096-f32-8cores-host", dict(batch=128, length=4096))],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.recurrences:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)
    if name == "selective_state_scan":
        b, length = p["batch"], p["length"]
        x = rng.standard_normal((b, length), dtype=np.float32) * 0.05
        decay = 0.9 + 0.09 * rng.random((b, length), dtype=np.float32)
        drive = rng.standard_normal((b, length), dtype=np.float32) * 0.05
        return (
            torch.from_numpy(x),
            torch.from_numpy(decay),
            torch.from_numpy(drive),
        )
    raise KeyError(name)


def _oracle(name, case, data):
    if name == "selective_state_scan":
        from ..references.pytorch_cpu import selective_state_scan

        return selective_state_scan(*data)
    raise KeyError(name)


def build(name):
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
