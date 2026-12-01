"""Indexing, selection, and routing workloads and mathematical oracles."""

from __future__ import annotations

import sys
import numpy as np

from compilerinfra_bench import IndexLookupSpec

from ..model import Case
from ._domain_common import (
    build_domain_workload,
    domain_spec,
    f16_tensor,
    register_domain,
)


SPECS = {
    "embedding_bag": domain_spec(
        workload_id="group7/embedding_bag",
        family="irregular",
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [
            Case(
                "4096x256-v32768-f32",
                dict(bags=4096, vocab=32768, dim=256, max_bag=32),
            )
        ],
    ),
    "index_add": domain_spec(
        workload_id="group7/index_add",
        family="irregular",
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [
            Case(
                "4096x256-n16384-f32",
                dict(rows=4096, updates=16384, dim=256),
            )
        ],
    ),
    "topk_rows": domain_spec(
        workload_id="group7/topk_rows",
        family="selection",
        default_baseline="torch",
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [Case("1024x4096-k8-f32", dict(rows=1024, cols=4096, k=8))],
    ),
    "radix_pass": domain_spec(
        workload_id="group7/radix_pass",
        family="routing",
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [Case("128x4096-b8-i32", dict(rows=128, cols=4096, divisor=256))],
    ),
    "flaggems_histogram": domain_spec(
        workload_id="corpus/triton/flaggems_histogram",
        v2_symbol="histogram",
        family="statistics",
        default_baseline="torch",
        oracle="intent_bench.references.pytorch_cpu:histogram",
        cases=lambda: [Case("N8388608-bins256-fp32", dict(samples=8 * 1024 * 1024, bins=256))],
    ),
    "rotary_embedding_equivalent_index": domain_spec(
        workload_id="corpus/mojo/rotary_embedding_equivalent_index",
        family="variants",
        oracle="intent_bench.references.pytorch_cpu:rotary_embedding_flat",
        cases=lambda: [
            Case("rows65536-D128-heads32-f16-8cores-host", dict(heads=32, tokens=2048, dim=128))
        ],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.indexing:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "embedding_bag":
        bags, vocab, dim, max_bag = p["bags"], p["vocab"], p["dim"], p["max_bag"]
        table = torch.from_numpy(rng.standard_normal((vocab, dim), dtype=np.float32))
        lengths = rng.integers(0, max_bag + 1, size=(bags,), dtype=np.int32)
        offsets = np.empty((bags + 1,), dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, dtype=np.int32, out=offsets[1:])
        total = int(offsets[-1])
        indices = torch.from_numpy(rng.integers(0, vocab, size=(total,), dtype=np.int32))
        return (table, indices, torch.from_numpy(offsets))

    if name == "index_add":
        rows, updates, dim = p["rows"], p["updates"], p["dim"]
        base = torch.from_numpy(rng.standard_normal((rows, dim), dtype=np.float32))
        src = torch.from_numpy(rng.standard_normal((updates, dim), dtype=np.float32))
        hot = updates // 4
        idx_np = np.concatenate(
            (
                rng.integers(0, min(rows, 64), size=(hot,), dtype=np.int32),
                rng.integers(0, rows, size=(updates - hot,), dtype=np.int32),
            )
        )
        rng.shuffle(idx_np)
        return (base, torch.from_numpy(idx_np), src)

    if name == "topk_rows":
        m, v = p["rows"], p["cols"]
        base = rng.standard_normal((m, v), dtype=np.float32)
        jitter = np.arange(v, dtype=np.float32)[None, :] * 1e-6
        return (torch.from_numpy((base + jitter).astype(np.float32)),)

    if name == "radix_pass":
        rows, cols, divisor = p["rows"], p["cols"], p["divisor"]
        keys = torch.from_numpy(rng.integers(0, 1 << 24, size=(rows, cols), dtype=np.int32))
        vals_np = np.broadcast_to(np.arange(cols, dtype=np.int32)[None, :], (rows, cols)).copy()
        return (keys, torch.from_numpy(vals_np), int(divisor))

    if name == "flaggems_histogram":
        n, bins = p["samples"], p["bins"]
        vals = rng.integers(0, bins, size=(n,), dtype=np.int32).astype(np.float32)
        return (torch.from_numpy(vals),)

    if name == "rotary_embedding_equivalent_index":
        heads, tokens, dim = p["heads"], p["tokens"], p["dim"]
        rows = heads * tokens
        half = dim // 2
        return (
            f16_tensor(rng, (rows, dim), 1.0),
            f16_tensor(rng, (tokens, half), 1.0),
            f16_tensor(rng, (tokens, half), 1.0),
        )

    raise KeyError(name)


def _oracle(name, case, data):
    import torch
    import torch.nn.functional as F

    if name == "embedding_bag":
        table, indices, offsets = data
        return F.embedding_bag(indices.long(), table, offsets.long(), mode="mean", include_last_offset=True)

    if name == "index_add":
        base, indices, src = data
        return base.clone().index_add_(0, indices.long(), src)

    if name == "topk_rows":
        (logits,) = data
        arr = logits.detach().cpu().numpy()
        idx = np.argsort(-arr, axis=-1, kind="stable")[:, :8].astype(np.int32)
        vals = np.take_along_axis(arr, idx, axis=-1)
        return torch.from_numpy(vals).to(logits.device), torch.from_numpy(idx).to(logits.device)

    if name == "radix_pass":
        keys, values, divisor = data
        k_np = keys.numpy()
        v_np = values.numpy()
        digits = (k_np // divisor) % 256
        order = np.argsort(digits, axis=-1, kind="stable")
        out_k = np.take_along_axis(k_np, order, axis=-1).astype(np.int32)
        out_v = np.take_along_axis(v_np, order, axis=-1).astype(np.int32)
        offsets = np.zeros((k_np.shape[0], 257), dtype=np.int32)
        for r in range(k_np.shape[0]):
            hist = np.bincount(digits[r], minlength=256).astype(np.int32)
            np.cumsum(hist, dtype=np.int32, out=offsets[r, 1:])
        return (
            torch.from_numpy(out_k),
            torch.from_numpy(out_v),
            torch.from_numpy(offsets),
        )

    if name == "flaggems_histogram":
        from ..references.aten_rows import histogram

        return histogram(data[0], 256)

    if name == "rotary_embedding_equivalent_index":
        from ..references.pytorch_cpu import rotary_embedding_flat

        return rotary_embedding_flat(*data)

    raise KeyError(name)


def build(name):
    tol_spec = (
        (lambda case, data: (None, IndexLookupSpec(data[0], axis=-1, unique=True)))
        if name == "topk_rows"
        else None
    )
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
        tolerance_fn=tol_spec,
    )
