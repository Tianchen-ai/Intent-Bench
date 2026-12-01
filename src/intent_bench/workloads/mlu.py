import numpy as np

from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

NAMES = ("relu", "gelu", "softmax", "matmul", "layer_norm")


def register(suite):
    for name in NAMES:
        wname = "mlu/" + name
        suite.register(
            name=wname,
            family="mlu",
            factory="intent_bench.workloads.mlu:build",
            argument=name,
            tags=(wname,),
            implementations=[],
            oracle=f"intent_bench.workloads.mlu:build({name}).oracle",
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "mlu/" + name

    def inputs(case, seed):
        rng = np.random.default_rng(seed)
        p = case.parameters
        a = rng.normal(size=(p["rows"], p["columns"])).astype("float16")
        return (
            (a, rng.normal(size=(p["columns"], p.get("output_columns", p["columns"]))).astype("float16"))
            if name == "matmul"
            else (a,)
        )

    def oracle(case, arrays):
        is_f64 = arrays[0].dtype == np.float64
        a = arrays[0] if is_f64 else arrays[0].astype("float32")
        out_dt = "float64" if is_f64 else "float16"
        if name == "relu":
            return np.maximum(a, 0).astype(out_dt)
        if name == "gelu":
            import torch
            from ..references.pytorch_cpu import gelu

            return gelu(torch.from_numpy(arrays[0])).numpy()
        if name == "softmax":
            exp = np.exp(a - a.max(-1, keepdims=True))
            return (exp / exp.sum(-1, keepdims=True)).astype(out_dt)
        if name == "layer_norm":
            centered = a - a.mean(-1, keepdims=True)
            return (centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)).astype(out_dt)
        b = arrays[1] if is_f64 else arrays[1].astype("float32")
        return (a @ b).astype(out_dt)

    cases = [Case("small", {"rows": 16, "columns": 128}), Case("large", {"rows": 256, "columns": 1024})]
    if name == "gelu":
        cases.append(Case("8192x4096-fp16-tanh", {"rows": 8192, "columns": 4096}))
    impls = provider_implementations(wname)
    return Workload(wname, cases, inputs, impls, oracle=oracle, family="mlu/" + name)
