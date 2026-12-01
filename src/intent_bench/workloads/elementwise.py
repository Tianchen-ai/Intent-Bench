from __future__ import annotations

import numpy as np

from ..model import Case, Workload
from ..providers import provider_implementations


def _numpy(name, x):
    if name == "softmax":
        value = x if x.dtype == np.float64 else x.astype(np.float32)
        exp = np.exp(value - value.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).astype(x.dtype)
    if name == "relu":
        return np.maximum(x, 0)
    raise ValueError(name)


def register(suite):
    from ..exits import v2_implementation_names
    from ..implementations.mlu_rows import NAMES as MLU_ROWS

    v2_impls = v2_implementation_names()
    suite.register(
        name="softmax",
        family="reduction",
        factory="intent_bench.workloads.elementwise:build",
        argument="softmax",
        tags=("softmax",),
        implementations=[
            *MLU_ROWS,
            *v2_impls,
        ],
        oracle="intent_bench.workloads.elementwise:_numpy",
    )
    suite.register(
        name="relu",
        family="pointwise",
        factory="intent_bench.workloads.elementwise:build",
        argument="relu",
        tags=("relu",),
        implementations=[*v2_impls],
        oracle="intent_bench.workloads.elementwise:_numpy",
    )


def build(name="softmax"):
    cases = [
        Case(f"{m}x{n}-{dtype}", {"rows": m, "columns": n, "dtype": dtype})
        for m, n in ((1, 128), (64, 1024), (512, 4096))
        for dtype in ("float16", "float32")
    ]

    def inputs(case, seed):
        p = case.parameters
        return (np.random.default_rng(seed).normal(size=(p["rows"], p["columns"])).astype(p["dtype"]),)

    impls = provider_implementations(name)
    from ..implementations.intent_v2 import registrations as v2_registrations

    if name == "softmax":
        from ..implementations.mlu_rows import register as mlu_rows

        def _softmax_def(inp, env=None):
            from ..intent_examples import load_intent_examples

            ex = load_intent_examples(env)
            return ex.softmax_f32 if inp[0].dtype == np.float32 else ex.softmax

        impls.update(mlu_rows(name))
        impls.update(v2_registrations(_softmax_def, workload_tag=name))
    elif name == "relu":

        def _relu_def(inp, env=None):
            from ..intent_examples import load_intent_examples

            ex = load_intent_examples(env)
            return ex.relu_f32 if inp[0].dtype == np.float32 else ex.relu

        impls.update(v2_registrations(_relu_def, workload_tag=name))
    return Workload(
        name,
        cases,
        inputs,
        impls,
        oracle=lambda case, args: _numpy(name, *args),
        family="reduction" if name == "softmax" else "elementwise",
        work=lambda case: {
            "bytes": 2
            * case.parameters["rows"]
            * case.parameters["columns"]
            * np.dtype(case.parameters["dtype"]).itemsize
        },
    )
