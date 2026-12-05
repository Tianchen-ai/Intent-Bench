"""The original six RVV cases with independent Weft preparation."""
import numpy as np

from ..model import EnvironmentUnavailable


def check_execution(environment, requires_ime):
    if environment.threads != 1:
        raise EnvironmentUnavailable("the original Weft cases specify a single CPU worker")
    if requires_ime:
        from triton.backends.weft.driver import WeftDriver

        target = WeftDriver().get_current_target()
        if target.arch != "riscv64" or target.matrix_extension in (None, "none"):
            raise EnvironmentUnavailable(
                "the registered IME case requires a native RISC-V matrix extension on the selected CPUs"
            )


def q4_projection_reference(weights, activation, *, fp64=False):
    from ..references.quantization import q8_fields

    scale, codes = q8_fields(activation.astype("float32", copy=False))
    return q4_q8_dot(weights, scale, codes, fp64=fp64 or activation.dtype == np.float64)


def q4_q8_dot(weights, scale, codes, *, fp64):
    n, g, _ = weights.shape
    d = weights[..., :2].copy().view("<f2").reshape(n, g).astype("float32")
    dmin = weights[..., 2:4].copy().view("<f2").reshape(n, g).astype("float32")
    packed = weights[..., 4:16].astype("int32")
    qs = weights[..., 16:]
    scales = np.empty((n, g, 8), dtype="float32")
    minimum = np.empty_like(scales)
    for j in range(8):
        if j < 4:
            scales[..., j] = packed[..., j] & 63
            minimum[..., j] = packed[..., j + 4] & 63
        else:
            scales[..., j] = (packed[..., j + 4] & 15) | ((packed[..., j - 4] >> 6) << 4)
            minimum[..., j] = (packed[..., j + 4] >> 4) | ((packed[..., j] >> 6) << 4)
    if fp64:
        dequant64 = np.empty((n, g, 256), dtype="float64")
        d64, dmin64 = d.astype("float64"), dmin.astype("float64")
        for j in range(8):
            values = ((qs[..., j // 2 * 32 : (j // 2 + 1) * 32] >> (4 * (j % 2))) & 15).astype("float64")
            dequant64[..., j * 32 : (j + 1) * 32] = (
                d64[..., None] * scales[..., j, None].astype("float64") * values
                - dmin64[..., None] * minimum[..., j, None].astype("float64")
            )
        quantized64 = codes.astype("float64") * scale[:, None].astype("float64")
        return np.einsum("ngk,gk->n", dequant64, quantized64, dtype="float64")
    dequant = np.empty((n, g, 256), dtype="float32")
    for j in range(8):
        values = (qs[..., j // 2 * 32 : (j // 2 + 1) * 32] >> (4 * (j % 2))) & 15
        dequant[..., j * 32 : (j + 1) * 32] = (
            d[..., None] * scales[..., j, None] * values - dmin[..., None] * minimum[..., j, None]
        )
    quantized = codes.astype("float32") * scale[:, None].astype("float32")
    return np.einsum("ngk,gk->n", dequant, quantized, dtype="float32")


def prepare_weft_source(kernel: str, args, env):
    from ..implementations.triton_weft_source import prepare
    from ..model import UnsupportedSignature

    if kernel.endswith("_f32") and any(
        str(v.dtype).removeprefix("torch.") != "float32" for v in args[:3]
    ):
        raise UnsupportedSignature(f"the authored Weft {kernel} requires float32 query, key and value")
    args = tuple(x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x) for x in args)
    projection = kernel.startswith("q4_k")
    matrix = kernel.startswith("i8_")
    linear = kernel == "causal_linear_attention_f32"
    ime = matrix or kernel.endswith("_ime")
    check_execution(env, ime)
    prefix = "references/triton_weft/"
    if projection:
        n, g, _ = args[0].shape
        return prepare(
            (prefix + "q4_k_projection.py", "production_mul_mat_q4_k"),
            args,
            [{"shape": [n], "dtype": "float32"}],
            [
                {"buffer": 0, "shape": [n, g * 256], "encoding": "Q4_K"},
                {"buffer": 1, "shape": [1, g * 256]},
                {"workspace": g * 292, "shape": [1, g * 256], "encoding": "Q8_K"},
                {"buffer": 2, "shape": [1, n]},
            ],
            env,
        )
    if matrix:
        a, b, bias = args
        m, _ = a.shape
        n = b.shape[1]
        return prepare(
            (prefix + "i8.py", "gemm_bias"),
            args,
            [{"shape": [m, n], "dtype": "int32"}],
            [{"buffer": i} for i in range(4)],
            env,
            use_matrix=True,
            meta=(("MR", 1 if m == 1 else 4),),
        )
    b, s, d = args[0].shape
    dv = args[2].shape[-1]
    family = "linear" if linear else "causal"
    arguments = args if linear else (*args[:3], np.array([args[3]], dtype="float32"))
    outputs = [{"shape": [b, s, dv], "dtype": "float32"}]
    if linear:
        outputs.append({"shape": [b, d, dv], "dtype": "float32"})
    bindings = [{"buffer": i} for i in ([0, 1, 2, 3, 4] if linear else [0, 1, 2, 4, 3])]
    return prepare(
        (prefix + f"{family}.py", "causal_linear_attention" if linear else "causal_attention"),
        arguments,
        outputs,
        bindings,
        env,
    )
