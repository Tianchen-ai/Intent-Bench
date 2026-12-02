from functools import partial
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_exit_names, v2_implementation_names
from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

NAMES = ("gemm", "q4_projection", "rms_norm", "q4_dot", "q8_quantize")


def q8_reference(case, inputs):
    from ..references.quantization import q8_records

    return q8_records(inputs[1]).ravel()


def _resolve_rvv_v2_definition(symbol: str, env):
    try:
        from ..intent_examples import load_intent_examples

        examples = load_intent_examples(env)
        found = getattr(examples, symbol, None)
        if found is not None:
            return found
    except FileNotFoundError:
        pass

    import intentdsl as I

    if symbol == "linear_f32":

        @I.kernel
        def linear_f32(
            x: I.In[I.f32, ("M", "K")],
            w: I.In[I.f32, ("N", "K")],
            out: I.Out[I.f32, ("M", "N")],
        ):
            out[:, :] = I.contract(x[:, :], w[:, :], axes=((1,), (1,)), acc=I.f32)

        return linear_f32

    if symbol == "rms_norm_f32":

        @I.kernel
        def rms_norm_f32(
            x: I.In[I.f32, ("M", "N")],
            out: I.Out[I.f32, ("M", "N")],
            inv_c: I.f32,
            eps: I.f32,
        ):
            for r in I.parallel(x.dim(0)):
                u = x[r, :]
                s = I.sum(u * u, axis=0, acc=I.f32)
                out[r, :] = u * I.rsqrt(s * inv_c + eps)

        return rms_norm_f32

    if symbol == "q4_projection_batched":

        @I.kernel
        def q4_projection_batched(
            records: I.In[I.u8, ("N", "G", 144)],
            x: I.In[I.f32, ("M", "G", 256)],
            out: I.Out[I.f32, ("M", "N")],
        ):
            packed = I.quantize_q8k(x[:, :, :])
            out[:, :] = I.q4k_dot(records[:, :, :], packed)

        return q4_projection_batched

    if symbol == "q4_dot":

        @I.kernel
        def q4_dot(
            records: I.In[I.u8, ("N", "G", 144)],
            act: I.In[I.u8, ("G", 292)],
            out: I.Out[I.f32, ("N",)],
        ):
            out[:] = I.q4k_dot(records[:, :, :], act[:, :])

        return q4_dot

    raise AttributeError(f"Intent examples package does not define {symbol!r}")


def register(suite):
    v2_impls = v2_implementation_names()
    for name in NAMES:
        wname = "rvv/" + name
        suite.register(
            name=wname,
            family="rvv",
            factory="intent_bench.workloads.rvv:build",
            argument=name,
            tags=(wname,),
            implementations=v2_impls,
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

    def prepare_v2(backend, case, data, env):
        from ..implementations.v2_program import bind_definition

        device = resolve_backend_device(env, backend, is_v2_exit=True)
        symbol_map = {
            "gemm": "linear_f32",
            "rms_norm": "rms_norm_f32",
            "q8_quantize": "q8_quantize",
            "q4_projection": "q4_projection_batched",
            "q4_dot": "q4_dot",
        }
        symbol = symbol_map[name]
        defn = _resolve_rvv_v2_definition(symbol, env)
        if name == "gemm":
            weights, activations = data
            args = (activations, weights)
        elif name == "rms_norm":
            args = (data[1], 1.0 / data[1].shape[-1], 1e-5)
        elif name == "q8_quantize":
            args = (data[1].reshape(-1, 256),)
        elif name == "q4_projection":
            weights, activation = data
            args = (weights, activation.reshape(activation.shape[0], -1, 256))
        else:
            weights, activation = data
            args = (weights, activation.reshape(-1, 292))
        if device != "cpu":
            args = tuple(transfer_to_device(x, device) if isinstance(x, np.ndarray) else x for x in args)
        call = bind_definition(defn, backend, args, env, device, author_program=symbol)
        if name == "q8_quantize":
            raw_res = call.result
            call.result = lambda: raw_res().reshape(-1)
        elif name == "q4_dot":
            raw_res = call.result
            call.result = lambda: raw_res().reshape(1, -1)
        return call

    impls = provider_implementations(wname)
    for backend in v2_exit_names():
        key = "intent-v2:" + backend
        impls[key] = Implementation(key, partial(prepare_v2, backend))
    return Workload(
        wname,
        cases,
        inputs,
        impls,
        oracle=oracle,
        family="rvv/" + name,
        prepare_inputs=encode if name in {"q4_dot", "q4_projection"} else None,
    )
