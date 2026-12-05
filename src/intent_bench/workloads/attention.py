"""Attention and streaming recurrence workloads and mathematical oracles."""

from __future__ import annotations

import math
import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    bf16_tensor,
    build_domain_workload,
    domain_spec,
    f16_tensor,
    has_torch,
    register_domain,
    wrap_array,
)
from .weft import check_execution


def _resolve_causal_attention_f32(symbol: str, env):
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

    @I.kernel(dtype_defaults={"T": I.f32})
    def causal_attention_f32(
        q: I.In[T, ("B", "Q", "D")],
        k: I.In[T, ("B", "K", "D")],
        v: I.In[T, ("B", "K", "DV")],
        y: I.Out[T, ("B", "Q", "DV")],
        scale: I.f32,
    ):
        for b in I.parallel(q.dim(0)):
            scores = I.matmul(q[b, :, :], k[b, :, :], transpose_rhs=True, acc=I.f32) * scale
            valid = (
                I.indices(I.domain(0, q.dim(1)))[:, None]
                >= I.indices(I.domain(0, k.dim(1)))[None, :]
            )
            masked = I.select(valid, scores, -I.inf)
            peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
            weights = I.select(valid, I.exp(scores - peak[:, None]), 0.0)
            mass = I.sum(weights, axis=1)
            numerator = I.matmul(weights, I.cast(v[b, :, :], I.f32), acc=I.f32)
            y[b, :, :] = I.cast(numerator / mass[:, None], T)

    return causal_attention_f32


def natural_lse(q, k, v, out, grad, log2_lse, scale):
    return q, k, v, out, grad, log2_lse / math.log2(math.e), scale


SPECS = {
    "sliding_window_attention": domain_spec(
        workload_id="group7/sliding_window_attention",
        family="attention",
        default_baseline="cutile",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x4096x128-w1024-f16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=4096, head_dim=128, window=1024),
            )
        ],
    ),
    "alibi_attention": domain_spec(
        workload_id="group7/alibi_attention",
        family="attention",
        default_baseline="torch",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x2048x128-bf16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=2048, head_dim=128),
            )
        ],
    ),
    "attention_unscaled_max": domain_spec(
        workload_id="group7/attention_unscaled_max",
        family="attention",
        default_baseline="cutile",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x2048x128-bf16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=2048, head_dim=128),
            )
        ],
    ),
    "retention_recurrence": domain_spec(
        workload_id="group7/retention_recurrence",
        family="recurrence",
        oracle="intent_bench.references.aten_rows:ordered_retention",
        cases=lambda: [
            Case(
                "2x512x8x64-bf16",
                dict(batch=2, seq=512, heads=8, head_dim=64),
            )
        ],
    ),
    "grouped_flash_decode": domain_spec(
        workload_id="corpus/cutile/grouped_flash_decode",
        family="streaming",
        default_baseline="cutile",
        oracle="intent_bench.references.aten_rows:grouped_split_decode",
        cases=lambda: [Case("B8-QH32-KVH8-S8192-D128-bf16", {"profile": "original"})],
    ),
    "paged_mla_decode_partials": domain_spec(
        workload_id="corpus/mojo/paged_mla_decode_partials",
        family="streaming",
        oracle="intent_bench.references.aten_rows:paged_split_decode",
        cases=lambda: [
            Case("B8-HQ128-HK1-K8192-C512-R64-page16-split8-f16-8cores-host", {"profile": "original"})
        ],
    ),
    "flash_attention_backward": domain_spec(
        workload_id="corpus/triton/flash_attention_backward",
        v2_args=natural_lse,
        family="backward",
        default_baseline="triton",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [Case("B2-H16-S2048-D128-fp16-causal", {"profile": "original"})],
    ),
    "causal_attention_f32": domain_spec(
        workload_id="corpus/weft/causal_attention_f32",
        v2_symbol="causal_attention_f32",
        v2_definition=_resolve_causal_attention_f32,
        v2_exits=("intent-v2:weft",),
        cpu_check=lambda env: check_execution(env, False),
        torch_oracle=False,
        family="streaming",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [Case("B8-S128-D32-f32-1core", dict(batch=8, seq=128, head_dim=32))],
    ),
    "causal_linear_attention_f32": domain_spec(
        workload_id="corpus/weft/causal_linear_attention_f32",
        v2_symbol="causal_linear_attention",
        v2_exits=("intent-v2:weft",),
        cpu_check=lambda env: check_execution(env, False),
        torch_oracle=False,
        family="streaming",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [Case("B8-S128-D32-f32-1core", dict(batch=8, seq=128, head_dim=32))],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.attention:build", specs=SPECS)


def _inputs(name, case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)
    if name == "sliding_window_attention":
        b, hq, hk, s, d, w = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
            p["window"],
        )
        return (
            f16_tensor(rng, (b, hq, s, d), 0.5),
            f16_tensor(rng, (b, hk, s, d), 0.5),
            f16_tensor(rng, (b, hk, s, d), 0.5),
            1.0 / math.sqrt(d),
            int(w),
        )
    if name == "alibi_attention":
        b, hq, hk, s, d = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
        )
        slopes = (2.0 ** (-8.0 * np.arange(1, hq + 1, dtype=np.float32) / hq)).astype(np.float32)
        return (
            bf16_tensor(rng, (b, hq, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            wrap_array(slopes),
            1.0 / math.sqrt(d),
        )
    if name == "attention_unscaled_max":
        b, hq, hk, s, d = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
        )
        batch = tuple(p.get("batch_shape", (b,)))
        return (
            bf16_tensor(rng, (*batch, hq, s, d), 0.5),
            bf16_tensor(rng, (*batch, hk, s, d), 0.5),
            bf16_tensor(rng, (*batch, hk, s, d), 0.5),
            1.0 / math.sqrt(d),
        )
    if name == "retention_recurrence":
        b, t, h, d = p["batch"], p["seq"], p["heads"], p["head_dim"]
        gamma = (1.0 - 2.0 ** (-5.0 - np.arange(h, dtype=np.float32))).astype(np.float32)
        return (
            bf16_tensor(rng, (b, t, h, d), 0.5),
            bf16_tensor(rng, (b, t, h, d), 0.5),
            bf16_tensor(rng, (b, t, h, d), 0.5),
            wrap_array(gamma),
            1.0 / math.sqrt(d),
        )
    if name == "grouped_flash_decode":
        seq = p.get("seq", 8192)
        q = bf16_tensor(rng, (8, 32, 1, 128), 1.0)
        k = bf16_tensor(rng, (8, 8, seq, 128), 1.0)
        v = bf16_tensor(rng, (8, 8, seq, 128), 1.0)
        return (q, k, v, 128**-0.5)
    if name == "paged_mla_decode_partials":
        pages_per_batch = p.get("pages", 512)
        total_pages = 8 * pages_per_batch
        q = f16_tensor(rng, (8, 128, 512), 1.0)
        qr = f16_tensor(rng, (8, 128, 64), 1.0)
        k = f16_tensor(rng, (total_pages, 16, 1, 512), 1.0)
        kr = f16_tensor(rng, (total_pages, 16, 1, 64), 1.0)
        offsets = wrap_array(np.arange(9, dtype=np.int32) * pages_per_batch)
        pages = wrap_array(np.arange(total_pages, dtype=np.int32))
        lengths = wrap_array(np.full((8,), pages_per_batch * 16, dtype=np.int32))
        return (q, qr, k, kr, offsets, pages, lengths, 576**-0.5)
    if name == "flash_attention_backward":
        shape = (2, 16, p.get("seq", 2048), 128)
        q = f16_tensor(rng, shape, 0.5)
        k = f16_tensor(rng, shape, 0.5)
        v = f16_tensor(rng, shape, 0.5)
        dy = f16_tensor(rng, shape, 0.05)
        from ._variant_inputs import cast_primary
        # The saved output and LSE must belong to this forward specialization.
        q, k, v, dy = cast_primary((q, k, v, dy), "float16", p.get("dtype", "float16"))
        scale = q.shape[-1] ** -0.5
        if has_torch():
            from ..references.pytorch_cpu import causal_attention_with_log2_lse

            output, logs = causal_attention_with_log2_lse(q.float(), k.float(), v.float(), scale)
            return (q, k, v, output.to(q.dtype), dy, logs, scale)
        qf, kf, vf = q.astype(np.float32), k.astype(np.float32), v.astype(np.float32)
        s = qf.shape[2]
        scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * np.float32(scale * math.log2(math.e))
        causal = np.arange(s)[:, None] >= np.arange(s)[None, :]
        scores = np.where(causal[None, None, :, :], scores, np.float32(-np.inf))
        peak = np.max(scores, axis=-1, keepdims=True)
        unnorm = np.exp2(scores - peak)
        denom = np.sum(unnorm, axis=-1, keepdims=True)
        logs_np = (peak + np.log2(denom)).squeeze(-1).astype(np.float32)
        out_np = np.matmul(unnorm / denom, vf).astype(q.dtype)
        return (q, k, v, wrap_array(out_np), dy, wrap_array(logs_np), scale)
    if name in ("causal_attention_f32", "causal_linear_attention_f32"):
        b, s, d = p["batch"], p["seq"], p["head_dim"]
        data = tuple(rng.normal(size=(b, s, d)).astype("float32") for _ in range(3))
        return data if name == "causal_linear_attention_f32" else (*data, d**-0.5)
    raise KeyError(name)


def _oracle(name, case, data):
    if name in ("causal_attention_f32", "causal_linear_attention_f32"):
        q, k, v = (t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t) for t in data[:3])
        if name == "causal_linear_attention_f32":
            acc = np.float64 if q.dtype == np.float64 else np.float32
            states = np.einsum("bsd,bsv->bsdv", k.astype(acc), v.astype(acc)).cumsum(1)
            return np.einsum("bsd,bsdv->bsv", q.astype(acc), states).astype(v.dtype), states[:, -1]
        scores = (q @ k.swapaxes(-1, -2)) * data[3]
        scores = np.where(np.triu(np.ones((q.shape[1], k.shape[1]), dtype=bool), 1), -np.inf, scores)
        probabilities = np.exp(scores - scores.max(-1, keepdims=True))
        return ((probabilities / probabilities.sum(-1, keepdims=True)) @ v).astype(q.dtype)

    import torch

    if name == "sliding_window_attention":
        q, k, v, scale, window = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[1] // k.shape[1]
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)
        s = q.shape[2]
        q_idx = torch.arange(s)[:, None]
        k_idx = torch.arange(k.shape[2])[None, :]
        mask = (k_idx <= q_idx) & (k_idx > (q_idx - window))
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(q.dtype).float()
        return torch.matmul(probs, vf).to(v.dtype)

    if name == "alibi_attention":
        q, k, v, slopes, scale = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[1] // k.shape[1]
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)
        s = q.shape[2]
        q_idx = torch.arange(s, dtype=torch.float32)[:, None]
        k_idx = torch.arange(k.shape[2], dtype=torch.float32)[None, :]
        bias = slopes[:, None, None] * (k_idx - q_idx)[None, :, :]
        causal = k_idx <= q_idx
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale + bias[None, :, :, :]
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(q.dtype).float()
        return torch.matmul(probs, vf).to(v.dtype)

    if name == "attention_unscaled_max":
        q, k, v, scale = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[-3] // k.shape[-3]
        kf = kf.repeat_interleave(group, dim=-3)
        vf = vf.repeat_interleave(group, dim=-3)
        s = q.shape[-2]
        q_idx = torch.arange(s)[:, None]
        k_idx = torch.arange(k.shape[-2])[None, :]
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~(k_idx <= q_idx), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(q.dtype).float()
        return torch.matmul(probs, vf).to(v.dtype)

    if name == "retention_recurrence":
        from ..references.aten_rows import ordered_retention

        return ordered_retention(*data)

    if name == "grouped_flash_decode":
        from ..references.aten_rows import grouped_split_decode

        return grouped_split_decode(*data)

    if name == "paged_mla_decode_partials":
        from ..references.aten_rows import paged_split_decode

        return paged_split_decode(*data)

    if name == "flash_attention_backward":
        q, k, v, saved, dy, log2_lse, scale = data
        # A backward invocation consumes these particular saved tensors. A
        # second forward, especially under FP64 promotion, changes the input.
        query = q.detach().float().requires_grad_(True)
        key = k.detach().float().requires_grad_(True)
        scores = (query @ key.transpose(-1, -2)) * scale
        causal = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        prob = (scores.detach() - log2_lse.float().unsqueeze(-1) * math.log(2)).masked_fill(
            ~causal, -math.inf
        ).exp()
        delta = (saved.float() * dy.float()).sum(-1, keepdim=True)
        dp = dy.float() @ v.float().transpose(-1, -2)
        ds = (prob * (dp - delta)).to(q.dtype).float()
        dq, dk = torch.autograd.grad(scores, (query, key), ds)
        dv = prob.to(v.dtype).float().transpose(-1, -2) @ dy.float()
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

    raise KeyError(name)


def build(name):
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
