"""Normalization and loss reduction workloads and mathematical oracles."""

from __future__ import annotations

import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    bf16_tensor,
    build_domain_workload,
    domain_spec,
    has_torch,
    register_domain,
    wrap_array,
)


SPECS = {
    "cross_entropy": domain_spec(
        workload_id="group7/cross_entropy",
        family="loss",
        default_baseline="triton",
        oracle="intent_bench.references.aten_rows:cross_entropy",
        cases=lambda: [Case("4096x32768-bf16", dict(rows=4096, vocab=32768))],
    ),
    "log_softmax_kl": domain_spec(
        workload_id="group7/log_softmax_kl",
        family="loss",
        oracle="intent_bench.references.aten_rows:log_softmax_kl",
        cases=lambda: [Case("2048x4096-f32", dict(rows=2048, vocab=4096))],
    ),
    "layer_norm_welford": domain_spec(
        workload_id="group7/layer_norm_welford",
        family="normalization",
        oracle="intent_bench.references.aten_rows:welford_norm",
        cases=lambda: [Case("4096x4096-f32", dict(rows=4096, cols=4096, eps=1e-5))],
    ),
    "qk_norm_rope": domain_spec(
        workload_id="group7/qk_norm_rope",
        family="normalization",
        default_baseline="inductor",
        oracle="intent_bench.workloads.reductions:_oracle",
        cases=lambda: [Case("4x32x8x2048x128-bf16", dict(batch=4, seq=2048))],
    ),
    "rms_norm_backward": domain_spec(
        family="backward",
        tags=("pytorch:oracle", "inductor:oracle"),
        default_baseline="torch",
        oracle="intent_bench.workloads.reductions:_oracle",
        cases=lambda: [Case("4096x4096-bf16", dict(rows=4096, cols=4096, eps=1e-6))],
    ),
    "fused_add_rms_norm": domain_spec(
        workload_id="corpus/triton/fused_add_rms_norm",
        family="normalization",
        default_baseline="triton",
        oracle="intent_bench.references.pytorch_cpu:fused_add_rms_norm",
        cases=lambda: [Case("8192x4096-bf16", dict(rows=8192, cols=4096, eps=1e-6))],
    ),
    "dropout_residual_rms_norm": domain_spec(
        workload_id="corpus/mojo/dropout_residual_rms_norm",
        family="normalization",
        oracle="intent_bench.references.pytorch_cpu:dropout_residual_rms_norm",
        cases=lambda: [
            Case("4096x4096-bf16-seed17-p0.1-8cores-host", dict(rows=4096, cols=4096, eps=1e-6))
        ],
    ),
    "layer_norm_backward": domain_spec(
        workload_id="corpus/mojo/layer_norm_backward",
        family="backward",
        oracle="intent_bench.references.aten_rows:bucketed_norm_backward",
        cases=lambda: [
            Case("4096x4096-partial128-bf16-8cores-host", dict(rows=4096, cols=4096, eps=1e-5))
        ],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.reductions:build", specs=SPECS)


def _inputs(name, case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "cross_entropy":
        m, v = p["rows"], p["vocab"]
        logits = bf16_tensor(rng, (m, v), 1.0)
        targets = wrap_array(rng.integers(0, v, size=(m,), dtype=np.int32))
        grad_loss = wrap_array(rng.uniform(0.1, 1.5, size=(m,)).astype(np.float32))
        return (logits, targets, grad_loss)

    if name == "log_softmax_kl":
        m, v = p["rows"], p["vocab"]
        logits = wrap_array(rng.standard_normal((m, v), dtype=np.float32))
        scores = rng.standard_normal((m, v), dtype=np.float32) * 0.8
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        return (logits, wrap_array(probs.astype(np.float32)))

    if name == "layer_norm_welford":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        return (
            wrap_array(rng.standard_normal((r, c), dtype=np.float32)),
            wrap_array(rng.standard_normal((c,), dtype=np.float32) * 0.5 + 1.0),
            wrap_array(rng.standard_normal((c,), dtype=np.float32) * 0.1),
            float(eps),
        )

    if name == "qk_norm_rope":
        b, s = p["batch"], p["seq"]
        return (
            bf16_tensor(rng, (b, 32, s, 128), 1.0),
            bf16_tensor(rng, (b, 8, s, 128), 1.0),
            bf16_tensor(rng, (128,), 0.5, bias=1.0),
            bf16_tensor(rng, (128,), 0.5, bias=1.0),
            bf16_tensor(rng, (s, 64), 0.5),
            bf16_tensor(rng, (s, 64), 0.5),
            1.0 / 128.0,
            1e-6,
        )

    if name == "rms_norm_backward":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        return (
            bf16_tensor(rng, (r, c), 1.0),
            bf16_tensor(rng, (r, c), 1.0),
            bf16_tensor(rng, (c,), 0.5, bias=1.0),
            1.0 / float(c),
            float(eps),
        )

    if name == "fused_add_rms_norm":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        return (
            bf16_tensor(rng, (r, c), 1.0),
            bf16_tensor(rng, (r, c), 1.0),
            bf16_tensor(rng, (c,), 1.0),
            1.0 / float(c),
            float(eps),
            0.0,
        )

    if name == "dropout_residual_rms_norm":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        return (
            bf16_tensor(rng, (r, c), 0.5),
            bf16_tensor(rng, (r, c), 0.5),
            bf16_tensor(rng, (c,), 1.0),
            bf16_tensor(rng, (r, c), 0.25),
            bf16_tensor(rng, (r, c), 0.25),
            17,
            0.9,
            1.0 / 0.9,
            1.0 / float(c),
            float(eps),
            1.0,
        )

    if name == "layer_norm_backward":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        x = bf16_tensor(rng, (r, c), 0.5)
        dy = bf16_tensor(rng, (r, c), 0.05)
        weight = bf16_tensor(rng, (c,), 1.0)
        if has_torch():
            import torch

            values = x.float()
            mean = values.mean(dim=1)
            inv = torch.rsqrt((values - mean[:, None]).square().mean(dim=1) + float(eps))
            return (x, dy, weight, mean, inv, 1.0 / float(c))
        values_np = x.astype(np.float32)
        mean_np = values_np.mean(axis=1, dtype=np.float32)
        inv_np = (1.0 / np.sqrt(((values_np - mean_np[:, None]) ** 2).mean(axis=1, dtype=np.float32) + float(eps))).astype(np.float32)
        return (x, dy, weight, wrap_array(mean_np), wrap_array(inv_np), 1.0 / float(c))

    raise KeyError(name)


def _oracle(name, case, data):
    import torch

    if name == "cross_entropy":
        from ..references.aten_rows import cross_entropy

        return cross_entropy(*data)

    if name == "log_softmax_kl":
        from ..references.aten_rows import log_softmax_kl

        return log_softmax_kl(*data)

    if name == "layer_norm_welford":
        from ..references.aten_rows import welford_norm

        return welford_norm(*data)

    if name == "qk_norm_rope":
        q, k, qw, kw, cos, sin, inv_d, eps = data

        def norm_rope(x, w):
            xf = x.float()
            wf = w.float()
            var = (xf * xf).sum(dim=-1, keepdim=True) * inv_d
            xn = xf * torch.rsqrt(var + eps) * wf
            x0, x1 = xn[..., :64], xn[..., 64:]
            cf = cos.float()[None, None, :, :]
            sf = sin.float()[None, None, :, :]
            y0 = (x0 * cf - x1 * sf).to(torch.bfloat16)
            y1 = (x1 * cf + x0 * sf).to(torch.bfloat16)
            return torch.cat((y0, y1), dim=-1)

        return norm_rope(q, qw), norm_rope(k, kw)

    if name == "rms_norm_backward":
        x, dy, weight, inv_n, eps = data
        xf = x.float()
        dyf = dy.float()
        wf = weight.float()
        rstd = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) * inv_n + eps)
        normed = xf * rstd
        wdy = dyf * wf
        proj = (wdy * normed).sum(dim=-1, keepdim=True) * inv_n
        dx = ((wdy - normed * proj) * rstd).to(torch.bfloat16)
        dw = (dyf * normed).sum(dim=0)
        return dx, dw

    if name == "fused_add_rms_norm":
        from ..references.pytorch_cpu import fused_add_rms_norm

        return fused_add_rms_norm(*data)

    if name == "dropout_residual_rms_norm":
        from ..references.pytorch_cpu import dropout_residual_rms_norm

        return dropout_residual_rms_norm(*data)

    if name == "layer_norm_backward":
        from ..references.aten_rows import bucketed_norm_backward

        return bucketed_norm_backward(*data)

    raise KeyError(name)


def build(name):
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
