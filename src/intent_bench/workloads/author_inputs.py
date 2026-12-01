"""Deterministic V2 benchmark inputs and mutable/output metadata for `program/*` workloads."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

MOE_EXPERTS = 64
MOE_BLOCK_SIZE = 128
MOE_PADDED_ROUTES = 16320

PROGRAM_DESCRIPTIONS: dict[str, str] = {
    "relu": "Row-wise FP16 ReLU activation",
    "softmax": "Row-wise numerically stable FP16 softmax",
    "transpose": "2D FP16 matrix transpose on odd dimensions",
    "embedding": "BF16 embedding table row gather",
    "layer_norm": "Row-wise FP32 affine LayerNorm",
    "gemm": "Dense FP16 matrix multiplication with FP32 accumulation",
    "batched_gemm": "Batched BF16 matrix multiplication with FP32 accumulation",
    "histogram": "Two-stage partitioned 256-bin integer histogram with out-of-range skip",
    "swiglu": "Fused BF16 SwiGLU gated activation",
    "rope": "In-place rotary position embedding on GQA query and key tensors",
    "jagged_mean": "Variable-length CSR segment mean reduction",
    "cumsum": "Row-wise inclusive FP32 prefix sum",
    "batch_norm": "Training FP16 BatchNorm with Welford moments and running-state updates",
    "group_norm_backward": "Two-kernel FP16 GroupNorm input and affine parameter backward pass",
    "adamw": "In-place fused FP32 AdamW parameter and moment update",
    "cholesky": "Batched in-place lower-triangular Cholesky factorization",
    "dropout": "Counter-based xorshift FP16 dropout",
    "attention": "Causal grouped-query BF16 FlashAttention forward",
    "paged_decode": "Split-K paged KV-cache GQA decode program",
    "mamba_chunk_state": "Mamba-2 SSD chunk state contraction with exponential decay",
    "gated_delta": "Ordered recurrent GQA gated delta rule with final state",
    "csr_spmv": "CSR sparse matrix-vector product",
    "ragged_gemm": "Ragged grouped FP16 GEMM with dynamic segment offsets",
    "int8_gemm": "INT8 matrix multiplication with INT32 accumulation and bias",
    "causal_convolution": "Depthwise 1D causal convolution with SiLU activation",
    "moe_alignment": "Multi-kernel MoE token-to-expert block alignment program",
    "nonzero": "Row-wise stable nonzero column index compaction with counts",
    "causal_linear_attention": "Ordered FP32 causal linear attention with final state",
    "fp8_gemm": "Block-scaled E4M3FN GEMM with E8M0 exponents",
    "q4_projection": "GGML Q4_K weight projection with fused Q8_K activation quantization",
}

MUTABLE_INPUT_INDICES: dict[str, tuple[int, ...]] = {
    "rope": (0, 1),
    "batch_norm": (3, 4),
    "adamw": (1, 2, 3),
    "cholesky": (0,),
}

_STD_NUMPY_DTYPES: dict[str, np.dtype] = {
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i8": np.dtype("i1"),
    "u8": np.dtype("u1"),
    "i16": np.dtype("<i2"),
    "u16": np.dtype("<u2"),
    "i32": np.dtype("<i4"),
    "u32": np.dtype("<u4"),
    "i64": np.dtype("<i8"),
    "u64": np.dtype("<u8"),
}


@dataclass(frozen=True)
class ProgramInput:
    """Host byte buffer carrying an explicit IntentDSL element type and shape."""

    data: np.ndarray
    dtype: str
    shape: tuple[int, ...]

    def to_numpy(self) -> np.ndarray:
        if self.dtype in _STD_NUMPY_DTYPES:
            return np.frombuffer(self.data, dtype=_STD_NUMPY_DTYPES[self.dtype]).reshape(self.shape).copy()
        if self.dtype in ("bf16", "f8e4m3fn", "f8e5m2"):
            import ml_dtypes

            dt = {
                "bf16": ml_dtypes.bfloat16,
                "f8e4m3fn": ml_dtypes.float8_e4m3fn,
                "f8e5m2": ml_dtypes.float8_e5m2,
            }[self.dtype]
            return np.frombuffer(self.data, dtype=dt).reshape(self.shape).copy()
        raise TypeError(f"Unsupported ProgramInput dtype: {self.dtype!r}")


def _wrap(array: np.ndarray, dtype: str, shape: tuple[int, ...] | None = None) -> ProgramInput:
    contiguous = np.ascontiguousarray(array)
    raw = contiguous.view(np.uint8).reshape(-1).copy()
    return ProgramInput(raw, dtype, tuple(contiguous.shape if shape is None else shape))


def _f32_to_bf16_bytes(values: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounded = bits + (np.uint32(0x7FFF) + lsb)
    bf16_u16 = (rounded >> 16).astype(np.uint16)
    nan_mask = np.isnan(f32)
    if np.any(nan_mask):
        bf16_u16[nan_mask] = np.uint16(0x7FC0)
    return bf16_u16


def _f32_to_f8e4m3fn_bytes(values: np.ndarray) -> np.ndarray:
    """Encode finite moderate FP32 values into OCP E4M3FN bytes (bias=7, max=448)."""
    f32 = np.clip(np.asarray(values, dtype=np.float32), -448.0, 448.0)
    # Build exact 256-entry lookup table of all finite E4M3FN values once.
    codes = np.arange(256, dtype=np.uint8)
    sign = np.where((codes >> 7) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((codes >> 3) & 0xF).astype(np.int32)
    mant = (codes & 0x7).astype(np.float32)
    table = np.where(
        exp == 0,
        sign * (2.0**-6) * (mant / 8.0),
        sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0),
    ).astype(np.float32)
    # Exclude NaN encodings (0x7F and 0xFF in E4M3FN)
    valid_codes = codes[(codes & 0x7F) != 0x7F]
    valid_vals = table[(codes & 0x7F) != 0x7F]
    order = np.argsort(valid_vals)
    sorted_vals = valid_vals[order]
    sorted_codes = valid_codes[order]

    flat = f32.reshape(-1)
    idx = np.searchsorted(sorted_vals, flat)
    idx_hi = np.clip(idx, 0, len(sorted_vals) - 1)
    idx_lo = np.clip(idx - 1, 0, len(sorted_vals) - 1)
    err_lo = np.abs(flat - sorted_vals[idx_lo])
    err_hi = np.abs(flat - sorted_vals[idx_hi])
    best = np.where(err_lo <= err_hi, sorted_codes[idx_lo], sorted_codes[idx_hi])
    return best.astype(np.uint8).reshape(f32.shape)


def _normal(rng: np.random.Generator, shape: tuple[int, ...], dtype: str, scale: float = 1.0) -> ProgramInput:
    vals = (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)
    if dtype == "f32":
        return _wrap(vals, "f32")
    if dtype == "f16":
        return _wrap(vals.astype(np.float16), "f16")
    if dtype == "bf16":
        return _wrap(_f32_to_bf16_bytes(vals), "bf16", shape=shape)
    if dtype == "f8e4m3fn":
        return _wrap(_f32_to_f8e4m3fn_bytes(vals), "f8e4m3fn", shape=shape)
    raise ValueError(f"Unsupported floating dtype {dtype!r}")


def inputs(name: str, seed: int) -> dict:
    names = tuple(PROGRAM_DESCRIPTIONS)
    if name not in PROGRAM_DESCRIPTIONS:
        raise KeyError(f"Unknown program workload: {name!r}")
    rng = np.random.default_rng([int(seed), names.index(name)])

    if name in ("relu", "softmax"):
        args: tuple = (_normal(rng, (64, 1024), "f16"),)
    elif name == "transpose":
        args = (_normal(rng, (127, 257), "f16"),)
    elif name == "embedding":
        table = _normal(rng, (1024, 128), "bf16")
        ids = _wrap(rng.integers(0, 1024, size=(4096,), dtype=np.int64), "i64")
        args = (table, ids)
    elif name == "layer_norm":
        args = (
            _normal(rng, (64, 1024), "f32"),
            _normal(rng, (1024,), "f32"),
            _normal(rng, (1024,), "f32"),
            1.0 / 1024.0,
            1e-5,
        )
    elif name == "gemm":
        args = (_normal(rng, (128, 256), "f16"), _normal(rng, (256, 192), "f16"))
    elif name == "batched_gemm":
        args = (_normal(rng, (4, 128, 256), "bf16"), _normal(rng, (4, 256, 192), "bf16"))
    elif name == "histogram":
        samples = rng.integers(-16, 272, size=(65536,), dtype=np.int32).astype(np.float32)
        args = (_wrap(samples, "f32"),)
    elif name == "swiglu":
        args = (_normal(rng, (64, 1024), "bf16"), _normal(rng, (64, 1024), "bf16"))
    elif name == "rope":
        pos = np.arange(128, dtype=np.float32)[:, None]
        dim = np.arange(128, dtype=np.float32)[None, :]
        angles = pos * (10000.0 ** (-((dim % 64) * 2.0) / 128.0))
        cos = np.cos(angles).astype(np.float16)[None, :, :]
        sin = np.sin(angles).astype(np.float16)[None, :, :]
        args = (
            _normal(rng, (2, 32, 128, 128), "f16"),
            _normal(rng, (2, 8, 128, 128), "f16"),
            _wrap(cos, "f16"),
            _wrap(sin, "f16"),
        )
    elif name == "jagged_mean":
        lengths = (np.arange(512, dtype=np.int32) % 128) + 1
        offsets = np.concatenate(([np.int32(0)], np.cumsum(lengths, dtype=np.int32)))
        args = (_normal(rng, (int(offsets[-1]), 128), "f32"), _wrap(offsets, "i32"))
    elif name == "cumsum":
        args = (_normal(rng, (64, 1024), "f32"),)
    elif name == "batch_norm":
        args = (
            _normal(rng, (4, 16, 128), "f16"),
            _wrap(np.ones((16,), dtype=np.float32), "f32"),
            _wrap(np.zeros((16,), dtype=np.float32), "f32"),
            _wrap(np.zeros((16,), dtype=np.float32), "f32"),
            _wrap(np.ones((16,), dtype=np.float32), "f32"),
            1e-5,
            0.1,
        )
    elif name == "group_norm_backward":
        x_f16 = (rng.standard_normal((32, 256, 1024), dtype=np.float32) * 0.5).astype(np.float16)
        dy_f16 = (rng.standard_normal((32, 256, 1024), dtype=np.float32) * 0.05).astype(np.float16)
        gain_f16 = rng.standard_normal((256,), dtype=np.float32).astype(np.float16)
        grouped = x_f16.astype(np.float32).reshape(32, 32, 8 * 1024)
        mean_f16 = grouped.mean(axis=-1).astype(np.float16)
        inv_f16 = (1.0 / np.sqrt(grouped.var(axis=-1) + 1e-5)).astype(np.float16)
        args = (
            _wrap(x_f16, "f16"),
            _wrap(dy_f16, "f16"),
            _wrap(gain_f16, "f16"),
            _wrap(mean_f16, "f16"),
            _wrap(inv_f16, "f16"),
            1.0 / float(8 * 1024),
        )
    elif name == "adamw":
        beta1, beta2 = 0.9, 0.999
        args = (
            _normal(rng, (65536,), "f32"),
            _normal(rng, (65536,), "f32"),
            _wrap(np.zeros((65536,), dtype=np.float32), "f32"),
            _wrap(np.zeros((65536,), dtype=np.float32), "f32"),
            0.001,
            beta1,
            beta2,
            1.0 - beta1,
            1.0 - beta2,
            1e-8,
            0.01,
        )
    elif name == "cholesky":
        f = rng.standard_normal((16, 16, 16), dtype=np.float32)
        spd = np.matmul(f, np.swapaxes(f, -1, -2)) + np.float32(16.0) * np.eye(16, dtype=np.float32)
        args = (_wrap(spd, "f32"),)
    elif name == "dropout":
        p = 0.1
        args = (_normal(rng, (64, 1024), "f16"), 12345, p, 1.0 / (1.0 - p))
    elif name == "attention":
        args = (
            _normal(rng, (2, 8, 256, 64), "bf16"),
            _normal(rng, (2, 2, 256, 64), "bf16"),
            _normal(rng, (2, 2, 256, 64), "bf16"),
            0.125,
        )
    elif name == "paged_decode":
        pages = np.array([0, 32, 64], dtype=np.int32)
        table = rng.permutation(np.arange(64, dtype=np.int32)).astype(np.int32)
        lengths = np.array([512, 512], dtype=np.int32)
        cuts = np.arange(0, 65, 4, dtype=np.int32)
        args = (
            _normal(rng, (2, 8, 64), "f16"),
            _normal(rng, (64, 16, 2, 64), "f16"),
            _normal(rng, (64, 16, 2, 64), "f16"),
            _wrap(pages, "i32"),
            _wrap(table, "i32"),
            _wrap(lengths, "i32"),
            _wrap(cuts, "i32"),
            0.125,
        )
    elif name == "mamba_chunk_state":
        dt = rng.uniform(1e-3, 0.05, size=(2, 8, 4, 64)).astype(np.float32)
        neg_step = -rng.uniform(1e-4, 0.006, size=(2, 8, 4, 64)).astype(np.float32)
        decay = np.cumsum(neg_step, axis=-1, dtype=np.float32)
        args = (
            _normal(rng, (2, 256, 2, 32), "bf16"),
            _normal(rng, (2, 256, 8, 64), "bf16"),
            _wrap(dt, "f32"),
            _wrap(decay, "f32"),
        )
    elif name == "gated_delta":
        gate = -rng.uniform(1e-4, 0.01, size=(2, 128, 4)).astype(np.float32)
        beta = rng.uniform(0.01, 0.99, size=(2, 128, 4)).astype(np.float32)
        args = (
            _normal(rng, (2, 128, 2, 32), "bf16", scale=0.05),
            _normal(rng, (2, 128, 2, 32), "bf16", scale=0.05),
            _normal(rng, (2, 128, 4, 32), "bf16"),
            _wrap(_f32_to_bf16_bytes(gate), "bf16", shape=(2, 128, 4)),
            _wrap(_f32_to_bf16_bytes(beta), "bf16", shape=(2, 128, 4)),
            float(32**-0.5),
        )
    elif name == "csr_spmv":
        rows, deg = 32768, 32
        offsets = np.arange(0, rows * deg + 1, deg, dtype=np.int32)
        # 32 strictly increasing column indices in [0, 32768) per row (stride=1024 buckets)
        buckets = np.arange(deg, dtype=np.int32)[None, :] * 1024
        jitter = rng.integers(0, 1024, size=(rows, deg), dtype=np.int32)
        columns = (buckets + jitter).reshape(-1).astype(np.int32)
        args = (
            _wrap(offsets, "i32"),
            _wrap(columns, "i32"),
            _normal(rng, (rows * deg,), "f32"),
            _normal(rng, (rows,), "f32"),
        )
    elif name == "ragged_gemm":
        offsets = np.array([0, 17, 48, 96, 128], dtype=np.int32)
        args = (
            _normal(rng, (128, 256), "f16"),
            _wrap(offsets, "i32"),
            _normal(rng, (4, 256, 192), "f16"),
        )
    elif name == "int8_gemm":
        a = rng.integers(-16, 16, size=(128, 256), dtype=np.int8)
        b = rng.integers(-16, 16, size=(256, 192), dtype=np.int8)
        bias = np.arange(192, dtype=np.int32)
        args = (_wrap(a, "i8"), _wrap(b, "i8"), _wrap(bias, "i32"))
    elif name == "causal_convolution":
        args = (
            _normal(rng, (2, 16, 256), "f16"),
            _normal(rng, (16, 4), "f16"),
            _normal(rng, (16,), "f16"),
        )
    elif name == "moe_alignment":
        first = rng.integers(0, MOE_EXPERTS, size=(4096,), dtype=np.int32)
        delta = rng.integers(1, MOE_EXPERTS, size=(4096,), dtype=np.int32)
        second = (first + delta) % MOE_EXPERTS
        ids = np.stack((first, second), axis=1)
        args = (_wrap(ids, "i32"),)
    elif name == "nonzero":
        vals = rng.standard_normal((64, 4096), dtype=np.float32)
        vals[rng.random((64, 4096)) < (1.0 / 3.0)] = 0.0
        args = (_wrap(vals, "f32"),)
    elif name == "causal_linear_attention":
        args = (
            _normal(rng, (2, 256, 32), "f32", scale=0.1),
            _normal(rng, (2, 256, 32), "f32", scale=0.1),
            _normal(rng, (2, 256, 64), "f32"),
        )
    elif name == "fp8_gemm":
        sa = np.full((128, 8), 127, dtype=np.uint8)
        sb = np.full((8, 128), 127, dtype=np.uint8)
        args = (
            _normal(rng, (128, 8, 32), "f8e4m3fn"),
            _wrap(sa, "u8"),
            _normal(rng, (8, 32, 128), "f8e4m3fn"),
            _wrap(sb, "u8"),
        )
    elif name == "q4_projection":
        records = np.zeros((128, 4, 144), dtype=np.uint8)
        records[..., :2] = np.array([0.25], dtype="<f2").view(np.uint8)
        records[..., 2:4] = np.array([0.125], dtype="<f2").view(np.uint8)
        records[..., 4:] = rng.integers(0, 256, size=(128, 4, 140), dtype=np.uint8)
        args = (_wrap(records, "u8"), _normal(rng, (4, 256), "f32"))
    else:
        raise KeyError(name)

    return {"seed": int(seed), "arguments": args}


def project_reference_output(name: str, call_output, tensor_arguments: tuple):
    """Apply multi-output / InOut return conventions matching V2 `Intent/examples/`."""
    if name == "batch_norm":
        y, mean, inv = call_output
        return (y, mean, inv, tensor_arguments[3], tensor_arguments[4])
    if name == "moe_alignment":
        routes, expert_blocks, total = call_output
        return {
            "route_ids": routes,
            "expert_blocks": expert_blocks,
            "total_padded": total,
            "block_size": MOE_BLOCK_SIZE,
        }
    if name == "nonzero":
        indices, counts = call_output
        return {"indices": indices, "counts": counts}
    return call_output
