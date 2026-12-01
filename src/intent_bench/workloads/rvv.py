import numpy as np

from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

NAMES = ("gemm", "q4_projection", "rms_norm", "q4_dot", "q8_quantize")


def q8_reference(case, inputs):
    from ..references.quantization import q8_records

    return q8_records(inputs[1]).ravel()


def register(suite):
    for name in NAMES:
        wname = "rvv/" + name
        suite.register(
            name=wname,
            family="rvv",
            factory="intent_bench.workloads.rvv:build",
            argument=name,
            tags=(wname,),
            implementations=[],
            oracle=(
                "intent_bench.workloads.rvv:q8_reference"
                if name == "q8_quantize"
                else f"intent_bench.workloads.rvv:build({name}).oracle"
            ),
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "rvv/" + name
    cases = [Case("decode", {"m": 1, "n": 128, "k": 1024}), Case("prefill", {"m": 128, "n": 128, "k": 1024})]
    if name == "rms_norm":
        cases = [Case("rows", {"m": 32, "n": 1024, "k": 1024})]
    if name in {"q4_dot", "q8_quantize"}:
        cases = [Case("vector", {"m": 1, "n": 1, "k": 4096})]

    def inputs(case, seed):
        rng = np.random.default_rng(seed)
        p = case.parameters
        return (
            rng.normal(size=(p["n"], p["k"])).astype("float32"),
            rng.normal(size=(p["m"], p["k"])).astype("float32"),
        )

    def prepare_oracle(case, data, env):
        from ..implementations.native_libraries import ggml

        operation = name + "_packed" if name in {"q4_dot", "q4_projection"} else name
        return ggml(operation, case, data, env, reference=True)

    if name == "q8_quantize":
        oracle = q8_reference
    elif name == "rms_norm":
        oracle = lambda case, x: x[1] / np.sqrt((x[1] ** 2).mean(-1, keepdims=True) + 1e-5)
    elif name == "gemm":
        oracle = lambda case, x: x[1] @ x[0].T
    else:
        oracle = Implementation("dequantized_scalar_oracle", prepare_oracle)

    def encode(case, data, env):
        from ..implementations.native_libraries import pack_q4

        return pack_q4(data, env, packed_activation=name == "q4_dot")

    impls = provider_implementations(wname)
    return Workload(
        wname,
        cases,
        inputs,
        impls,
        oracle=oracle,
        family="rvv/" + name,
        prepare_inputs=encode if name in {"q4_dot", "q4_projection"} else None,
    )
