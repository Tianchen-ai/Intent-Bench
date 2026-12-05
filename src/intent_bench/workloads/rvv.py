from functools import partial
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_exit_names, v2_implementation_names
from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

V2_SYMBOLS = {
    "gemm": "rvv_linear",
    "q4_projection": "q4_projection_batched",
    "rms_norm": "rvv_rms_norm",
    "q4_dot": "q4_dot",
    "q8_quantize": "q8_quantize",
}
NAMES = tuple(V2_SYMBOLS)


def q8_reference(case, inputs):
    from ..references.quantization import q8_records

    return q8_records(inputs[1]).ravel()


def q4_projection_fp64_reference(case, inputs):
    from .weft import q4_projection_reference

    weights, activation = inputs
    groups = weights.shape[1]
    act = np.asarray(activation)
    if act.ndim == 2 and act.shape == (groups, 256):
        act_3d = act[None, :, :]
    elif act.ndim == 2 and act.shape[1] == groups * 256:
        act_3d = act.reshape(act.shape[0], groups, 256)
    elif act.ndim == 3 and act.shape[1:] == (groups, 256):
        act_3d = act
    else:
        raise ValueError("FP32 activation must match the packed Q4_K reduction extent")
    return np.stack([q4_projection_reference(weights, row, fp64=True) for row in act_3d], axis=0)


def q4_dot_fp64_reference(case, inputs):
    from .weft import q4_q8_dot

    weights, activation = inputs
    records = activation.reshape(-1, 292)
    scale = records[:, :4].copy().view("<f4").reshape(-1)
    codes = records[:, 4:260].view(np.int8)
    return q4_q8_dot(weights, scale, codes, fp64=True)[None, :]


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

    T = I.DType("T", floating=True)
    if symbol == "rvv_linear":

        @I.kernel(dtype_defaults={"T": I.f32})
        def rvv_linear(
            x: I.In[T, ("M", "K")],
            w: I.In[T, ("N", "K")],
            out: I.Out[T, ("M", "N")],
        ):
            out[:, :] = I.cast(I.contract(x[:, :], w[:, :], axes=((1,), (1,)), acc=I.f32), T)

        return rvv_linear

    if symbol == "rvv_rms_norm":

        @I.kernel(dtype_defaults={"T": I.f32})
        def rvv_rms_norm(
            x: I.In[T, ("M", "N")],
            out: I.Out[T, ("M", "N")],
            inv_c: I.f32,
            eps: I.f32,
        ):
            for r in I.parallel(x.dim(0)):
                u = I.cast(x[r, :], I.f32)
                s = I.sum(u * u, axis=0, acc=I.f32)
                out[r, :] = I.cast(u * I.rsqrt(s * inv_c + eps), T)

        return rvv_rms_norm

    if symbol not in {"q8_quantize", "q4_dot", "q4_projection_batched"}:
        raise AttributeError(f"Intent examples package does not define {symbol!r}")

    @I.fn
    def q8_fields(row):
        # GGML uses the sign of the first element of greatest magnitude.
        magnitude, pos = I.arg_reduce.max(I.abs(row), axis=0)
        inv = I.f32(-127) / row[pos] if magnitude > 0 else I.f32(0)
        scale = I.f32(1) / inv if magnitude > 0 else I.f32(0)
        codes = I.cast(I.minimum(I.maximum(I.rint(row * inv), -128), 127), I.i32)
        sums = I.sum(I.reshape(codes, (16, 16)), axis=1)
        return scale, codes, sums

    if symbol == "q8_quantize":

        @I.kernel(fast_math=False)
        def q8_quantize(x: I.In[I.f32, ("G", 256)], out: I.Out[I.u8, ("G", 292)]):
            for g in I.parallel(x.dim(0)):
                scale, codes, sums = q8_fields(x[g, :])
                shifts = I.cast(I.indices(I.domain(0, 4)) * 8, I.u32)
                out[g, :4] = I.cast(I.bitcast(scale, I.u32) >> shifts, I.u8)
                out[g, 4:260] = I.bitcast(I.cast(codes, I.i8), I.u8)
                # Each signed sum is stored little-endian, regardless of host ISA.
                out[g, 260:292:2] = I.cast(sums, I.u8)
                out[g, 261:292:2] = I.cast(sums >> 8, I.u8)

        return q8_quantize

    @I.fn
    def half_at(records, n, g, offset):
        lo = I.cast(records[n, g, offset], I.u16)
        hi = I.cast(records[n, g, offset + 1], I.u16)
        bits = lo | (hi << 8)
        return I.cast(I.bitcast(bits, I.f16), I.f32)

    @I.fn
    def block_dot(records, n, g, scale, codes, sums):
        # Each Q4_K group of 32 has a 6-bit scale and minimum in the 12-byte header field.
        group = I.indices(I.domain(0, 8))
        lo = I.cast(I.gather(records, (n, g, 4 + group % 4), True, I.u8(0)), I.i32)
        hi = I.cast(I.gather(records, (n, g, 8 + group % 4), True, I.u8(0)), I.i32)
        extra = I.cast(I.gather(records, (n, g, 12 + group % 4), True, I.u8(0)), I.i32)
        scales = I.select(group < 4, lo & 63, ((lo >> 6) << 4) | (extra & 15))
        minima = I.select(group < 4, hi & 63, ((hi >> 6) << 4) | (extra >> 4))
        j = I.indices(I.domain(0, 256))
        byte = 16 + (j // 64) * 32 + j % 32
        packed = I.cast(I.gather(records, (n, g, byte), True, I.u8(0)), I.i32)
        weights = (packed >> I.cast((j // 32 % 2) * 4, I.i32)) & 15
        dots = I.sum(I.reshape(weights * codes, (8, 32)), axis=1)
        totals = I.sum(I.reshape(sums, (8, 2)), axis=1)
        positive = half_at(records, n, g, 0) * I.cast(I.sum(scales * dots, axis=0), I.f32)
        negative = half_at(records, n, g, 2) * I.cast(I.sum(minima * totals, axis=0), I.f32)
        return scale * (positive - negative)

    if symbol == "q4_projection_batched":

        @I.kernel(fast_math=False)
        def q4_projection_batched(
            records: I.In[I.u8, ("N", "G", 144)],
            x: I.In[I.f32, ("M", "G", 256)],
            out: I.Out[I.f32, ("M", "N")],
        ):
            for m in I.parallel(x.dim(0)):
                parts = I.buffer((records.dim(0), records.dim(1)), I.f32)
                for g in I.parallel(records.dim(1)):
                    scale, codes, sums = q8_fields(x[m, g, :])
                    for n in I.parallel(records.dim(0)):
                        parts[n, g] = block_dot(records, n, g, scale, codes, sums)
                out[m, :] = I.sum(parts[:, :], axis=1)

        return q4_projection_batched

    @I.kernel(fast_math=False)
    def q4_dot(
        records: I.In[I.u8, ("N", "G", 144)],
        act: I.In[I.u8, ("G", 292)],
        out: I.Out[I.f32, ("N",)],
    ):
        for n in I.parallel(records.dim(0)):
            parts = I.buffer((records.dim(1),), I.f32)
            for g in I.parallel(records.dim(1)):
                shifts = I.cast(I.indices(I.domain(0, 4)) * 8, I.u32)
                scale = I.bitcast(I.sum(I.cast(act[g, :4], I.u32) << shifts, axis=0), I.f32)
                codes = I.cast(I.bitcast(act[g, 4:260], I.i8), I.i32)
                lo = I.cast(act[g, 260:292:2], I.u16)
                hi = I.cast(act[g, 261:292:2], I.u16)
                sums = I.cast(I.bitcast(lo | (hi << 8), I.i16), I.i32)
                parts[g] = block_dot(records, n, g, scale, codes, sums)
            out[n] = I.sum(parts[:], axis=0)

    return q4_dot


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
            default_baseline="ggml",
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
        from ._variant_inputs import cast_primary
        data = (
            rng.normal(size=(p["n"], p["k"])).astype("float32"),
            rng.normal(size=(p["m"], p["k"])).astype("float32"),
        )
        return cast_primary(data, "float32", p.get("dtype", "float32"))

    def prepare_oracle(case, data, env):
        from ..implementations.native_libraries import ggml

        if name == "q4_projection":
            weights, activation = data
            act = np.asarray(activation, dtype=np.float32)
            groups = weights.shape[1]
            if act.ndim == 3 and act.shape[1:] == (groups, 256):
                act = np.ascontiguousarray(act.reshape(act.shape[0], groups * 256))
            elif act.ndim == 2 and act.shape == (groups, 256) and case.parameters.get("m") == 1:
                act = np.ascontiguousarray(act.reshape(1, groups * 256))
            data = (weights, act)
        operation = name + "_packed" if name in {"q4_dot", "q4_projection"} else name
        return ggml(operation, case, data, env, reference=True)

    if name == "q8_quantize":
        oracle = q8_reference
    elif name == "rms_norm":
        def oracle(case, x):
            value = x[1]
            acc = value.astype(np.float32)
            return (acc / np.sqrt((acc ** 2).mean(-1, keepdims=True) + 1e-5)).astype(value.dtype)
    elif name == "gemm":
        def oracle(case, x):
            weights, activations = x
            acc = np.result_type(np.float32, activations.dtype) if activations.dtype.name != "bfloat16" else np.float32
            return (activations.astype(acc) @ weights.astype(acc).T).astype(activations.dtype)
    else:
        oracle = Implementation("dequantized_scalar_oracle", prepare_oracle)

    def encode(case, data, env):
        from ..implementations.native_libraries import pack_q4

        return pack_q4(data, env, packed_activation=name == "q4_dot")

    def prepare_v2(backend, case, data, env):
        from ..implementations.v2_program import bind_definition

        device = resolve_backend_device(env, backend, is_v2_exit=True)
        symbol = V2_SYMBOLS[name]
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
            from ._domain_common import to_torch_data

            args = tuple(transfer_to_device(x, device) if hasattr(x, "to") else x
                         for x in to_torch_data(args))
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
        fp64_oracle={"q4_projection": q4_projection_fp64_reference,
                     "q4_dot": q4_dot_fp64_reference}.get(name),
        family="rvv/" + name,
        default_baseline="ggml",
        prepare_inputs=encode if name in {"q4_dot", "q4_projection"} else None,
    )
