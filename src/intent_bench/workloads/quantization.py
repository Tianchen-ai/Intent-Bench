"""Quantized projection and block-scaled matrix multiplication workloads."""

from __future__ import annotations

import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    build_domain_workload,
    domain_spec,
    has_torch,
    register_domain,
    wrap_array,
)

AWQ_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)
E2M1_TABLE = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)


SPECS = {
    "q6k_gemv": domain_spec(
        workload_id="group7/q6k_gemv",
        family="quantized",
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [Case("4096x4096-q6k", dict(n=4096, k=4096))],
    ),
    "mxfp4_gemm": domain_spec(
        workload_id="group7/mxfp4_gemm",
        family="quantized",
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [Case("512x4096x4096-mxfp4", dict(m=512, n=4096, k=4096))],
    ),
    "awq_int4_gemm": domain_spec(
        workload_id="group7/awq_int4_gemm",
        family="quantized",
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [
            Case(
                "256x4096x4096-g128-awq",
                dict(m=256, n=4096, k=4096, group_size=128),
            )
        ],
    ),
    "q4_k_projection": domain_spec(
        workload_id="corpus/weft/q4_k_projection",
        v2_symbol="q4_projection",
        family="quantization",
        oracle="intent_bench.workloads.weft:q4_projection_reference",
        cases=lambda: [Case("N4096-K4096-Q4_K-f32-1core", dict(n=4096, k=4096))],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.quantization:build", specs=SPECS)


def _inputs(name, case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "q6k_gemv":
        n, k = p["n"], p["k"]
        g = k // 256
        records = rng.integers(0, 256, size=(n, g, 210), dtype=np.uint8)
        scales_i8 = rng.integers(-16, 17, size=(n, g, 16), dtype=np.int8)
        records[:, :, 192:208] = scales_i8.view(np.uint8)
        d_f16 = rng.uniform(0.002, 0.01, size=(n, g)).astype("<f2")
        records[:, :, 208:210] = d_f16.view(np.uint8).reshape(n, g, 2)
        x = rng.uniform(-1.0, 1.0, size=(g, 256)).astype(np.float32)
        return (wrap_array(records), wrap_array(x))

    if name == "mxfp4_gemm":
        m, n, k = p["m"], p["n"], p["k"]
        g = k // 32
        a = rng.integers(0, 256, size=(m, g, 16), dtype=np.uint8)
        b = rng.integers(0, 256, size=(g, 16, n), dtype=np.uint8)
        sa = rng.integers(123, 130, size=(m, g), dtype=np.uint8)
        sb = rng.integers(123, 130, size=(g, n), dtype=np.uint8)
        return (
            wrap_array(a),
            wrap_array(sa),
            wrap_array(b),
            wrap_array(sb),
        )

    if name == "awq_int4_gemm":
        m, n, k, group_size = p["m"], p["n"], p["k"], p["group_size"]
        g = k // group_size
        np_cols = n // 8
        x = (rng.standard_normal((m, k), dtype=np.float32) * 0.5).astype(np.float16)
        w_u4 = rng.integers(0, 16, size=(k, np_cols, 8), dtype=np.uint32)
        z_u4 = rng.integers(6, 10, size=(g, np_cols, 8), dtype=np.uint32)
        qw = np.zeros((k, np_cols), dtype=np.uint32)
        qz = np.zeros((g, np_cols), dtype=np.uint32)
        for lane, sh in enumerate(AWQ_SHIFTS):
            qw |= w_u4[:, :, lane] << np.uint32(sh)
            qz |= z_u4[:, :, lane] << np.uint32(sh)
        scales = rng.uniform(0.005, 0.03, size=(g, n)).astype(np.float16)
        return (
            wrap_array(x),
            wrap_array(qw.view(np.int32)),
            wrap_array(scales),
            wrap_array(qz.view(np.int32)),
        )

    if name == "q4_k_projection":
        import random
        import struct

        rng_py = random.Random(seed)
        n, k = p["n"], p["k"]
        g = k // 256
        packed = bytearray(rng_py.randbytes(n * g * 144))
        for offset in range(0, len(packed), 144):
            struct.pack_into(
                "<ee", packed, offset, rng_py.uniform(0.001, 0.004), rng_py.uniform(0.002, 0.008)
            )
        weights = np.frombuffer(packed, dtype="uint8").copy().reshape(n, g, 144)
        act = np.array([rng_py.uniform(-1.0, 1.0) for _ in range(k)], dtype="float32").reshape(g, 256)
        return (wrap_array(weights), wrap_array(act))

    raise KeyError(name)


def _dequant_q6k_spec(records_np: np.ndarray) -> np.ndarray:
    """Independent GGUF block_q6_K specification decoder (210B -> 256 float64 values)."""
    n, g, _ = records_np.shape
    ql = records_np[:, :, 0:128]
    qh = records_np[:, :, 128:192]
    scales = records_np[:, :, 192:208].view(np.int8).astype(np.float64)
    d = records_np[:, :, 208:210].copy().view("<f2").reshape(n, g).astype(np.float64)
    out = np.empty((n, g, 256), dtype=np.float64)
    for half in range(2):
        ql_h = ql[:, :, 64 * half : 64 * (half + 1)]
        qh_h = qh[:, :, 32 * half : 32 * (half + 1)]
        sc_h = scales[:, :, 8 * half : 8 * (half + 1)]
        q1 = ((ql_h[:, :, 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_h[:, :, 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_h[:, :, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_h[:, :, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
        for isub in range(2):
            sl = slice(16 * isub, 16 * (isub + 1))
            base = 128 * half
            out[:, :, base + 0 + sl.start : base + 0 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 0, None] * q1[:, :, sl]
            )
            out[:, :, base + 32 + sl.start : base + 32 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 2, None] * q2[:, :, sl]
            )
            out[:, :, base + 64 + sl.start : base + 64 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 4, None] * q3[:, :, sl]
            )
            out[:, :, base + 96 + sl.start : base + 96 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 6, None] * q4[:, :, sl]
            )
    return out


def _e8m0_to_f64(exp_u8: np.ndarray) -> np.ndarray:
    e = exp_u8.astype(np.int32)
    out = np.ldexp(1.0, e - 127)
    return np.where(e == 255, np.nan, out)


def _oracle(name, case, data):
    import torch

    is_fp64 = torch.empty((), dtype=torch.float32).dtype == torch.float64

    if name == "q6k_gemv":
        from ..references.quantization import q8_fields

        records, x = data
        w_f64 = _dequant_q6k_spec(records.numpy())
        scale, codes = q8_fields(x.detach().cpu().numpy().astype(np.float32))
        if is_fp64:
            x_q8_f64 = codes.astype(np.float64) * scale[:, None].astype(np.float64)
            res64 = np.einsum("ngk,gk->n", w_f64, x_q8_f64, dtype=np.float64)
            return torch.from_numpy(res64)
        x_q8_f32 = codes.astype(np.float32) * scale[:, None].astype(np.float32)
        res32 = np.einsum("ngk,gk->n", w_f64.astype(np.float32), x_q8_f32, dtype=np.float32)
        return torch.from_numpy(res32)

    if name == "mxfp4_gemm":
        a, sa, b, sb = (t.numpy() for t in data)
        m, g, _ = a.shape
        n = b.shape[2]
        a_codes = np.empty((m, g, 32), dtype=np.uint8)
        a_codes[:, :, 0::2] = a & 0xF
        a_codes[:, :, 1::2] = (a >> 4) & 0xF
        b_codes = np.empty((g, 32, n), dtype=np.uint8)
        b_codes[:, 0::2, :] = b & 0xF
        b_codes[:, 1::2, :] = (b >> 4) & 0xF
        a_f64 = E2M1_TABLE[a_codes] * _e8m0_to_f64(sa)[:, :, None]
        b_f64 = E2M1_TABLE[b_codes] * _e8m0_to_f64(sb)[:, None, :]
        if is_fp64:
            res64 = np.einsum(
                "mk,kn->mn",
                a_f64.reshape(m, g * 32),
                b_f64.reshape(g * 32, n),
                dtype=np.float64,
            )
            return torch.from_numpy(res64)
        res32 = np.einsum(
            "mk,kn->mn",
            a_f64.astype(np.float32).reshape(m, g * 32),
            b_f64.astype(np.float32).reshape(g * 32, n),
            dtype=np.float32,
        )
        return torch.from_numpy(res32)

    if name == "awq_int4_gemm":
        x_t, qweight_t, scales_t, qzeros_t = data
        qweight, qzeros = qweight_t.numpy(), qzeros_t.numpy()
        scales_np = scales_t.detach().cpu().to(torch.float16).numpy()
        k, np_cols = qweight.shape
        g, n = scales_np.shape
        group_size = k // g
        qw_u32 = qweight.view(np.uint32)
        qz_u32 = qzeros.view(np.uint32)
        w_u4 = np.empty((k, np_cols, 8), dtype=np.int32)
        z_u4 = np.empty((g, np_cols, 8), dtype=np.int32)
        for lane, sh in enumerate(AWQ_SHIFTS):
            w_u4[:, :, lane] = ((qw_u32 >> np.uint32(sh)) & np.uint32(0xF)).astype(np.int32)
            z_u4[:, :, lane] = ((qz_u32 >> np.uint32(sh)) & np.uint32(0xF)).astype(np.int32)
        w_u4 = w_u4.reshape(g, group_size, n)
        z_u4 = z_u4.reshape(g, 1, n)
        if is_fp64:
            scales_f64 = scales_t.detach().cpu().to(torch.float64).numpy()
            w_f64 = (w_u4 - z_u4).astype(np.float64) * scales_f64[:, None, :]
            x_f64 = x_t.detach().cpu().to(torch.float64).numpy()
            res64 = np.einsum("mk,kn->mn", x_f64, w_f64.reshape(k, n), dtype=np.float64)
            return torch.from_numpy(res64).to(x_t.device)
        w_f16 = ((w_u4 - z_u4).astype(np.float32) * scales_np[:, None, :].astype(np.float32)).astype(np.float16)
        w_mat = torch.from_numpy(w_f16.reshape(k, n)).to(x_t.device)
        return (x_t.float() @ w_mat.float()).to(torch.float16)

    if name == "q4_k_projection":
        from .weft import q4_projection_reference

        weights, act = data
        w_np = weights.detach().cpu().numpy() if hasattr(weights, "detach") else weights
        a_np = act.detach().cpu().numpy() if hasattr(act, "detach") else act
        res = q4_projection_reference(w_np, a_np, fp64=is_fp64)
        return torch.from_numpy(res)

    raise KeyError(name)


def build(name):
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
