"""Zero-SDK provider claim factories and shared PyTorch/Inductor group7 kernels."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Sequence

from compilerinfra_bench import (
    ProviderClaim,
    SemanticTier,
    attach_device_call,
    map_leaves,
    reset_call,
    synchronize_call,
)


_MAX_INDUCTOR_FX_NODES = 1000


def _bounded_inductor_backend(gm, example_inputs):
    import warnings
    from torch._inductor.compile_fx import compile_fx

    node_count = len(gm.graph.nodes)
    if node_count > _MAX_INDUCTOR_FX_NODES:
        raise RuntimeError(
            f"TorchDynamo unrolled {node_count} FX nodes (>{_MAX_INDUCTOR_FX_NODES} limit; "
            "sequential Python loop lacks native Inductor loop lowering)"
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r".*does not support bfloat16 compilation natively, skipping.*",
            category=UserWarning,
        )
        return compile_fx(gm, example_inputs)


def compile_with_inductor(fn: Callable[..., Any], *, max_fx_nodes: int = 1000) -> Callable[..., Any]:
    """Compile `fn` via TorchInductor, rejecting pathological sequential loop unrolling."""
    import torch

    if max_fx_nodes == _MAX_INDUCTOR_FX_NODES:
        return torch.compile(fn, backend=_bounded_inductor_backend)

    def _custom_bounded_backend(gm, example_inputs):
        import warnings
        from torch._inductor.compile_fx import compile_fx

        node_count = len(gm.graph.nodes)
        if node_count > max_fx_nodes:
            raise RuntimeError(
                f"TorchDynamo unrolled {node_count} FX nodes (>{max_fx_nodes} limit; "
                "sequential Python loop lacks native Inductor loop lowering)"
            )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r".*does not support bfloat16 compilation natively, skipping.*",
                category=UserWarning,
            )
            return compile_fx(gm, example_inputs)

    return torch.compile(fn, backend=_custom_bounded_backend)


def attach_inductor_warmup(call: Any) -> Any:
    """Trigger TorchInductor compilation in `native_compile` outside the timing lock."""
    warmed = False
    prev_compile = call.compile

    def _warmup_compile() -> None:
        nonlocal warmed
        if prev_compile is not None:
            prev_compile()
        if not warmed:
            reset_call(call)
            call.launch()
            synchronize_call(call)
            reset_call(call)
            warmed = True

    call.compile = _warmup_compile
    return call


def program_claim(
    program_name: str,
    implementation: str,
    device_kinds: tuple[str, ...],
    description: str,
    *,
    semantic_tiers: Sequence[SemanticTier] = (),
    category: str | None = None,
) -> ProviderClaim:
    def _prepare(case, values, env):
        from ..workloads.programs import prepare_program_reference

        return prepare_program_reference(
            program_name,
            values,
            env,
            implementation,
            allow_subnormal_ftz=bool(case.parameters.get("allow_subnormal_ftz")),
        )

    return ProviderClaim(
        tag="program/" + program_name,
        implementation=implementation,
        device_kinds=device_kinds,
        prepare=_prepare,
        description=description,
        semantic_tiers=tuple(semantic_tiers),
        category=category,
    )


def prepare_pytorch_group7(name: str, impl: str, case, data, env):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from ..exits import resolve_backend_device
    from ..model import PreparedCall
    from ..workloads._domain_common import transfer_tensors
    from ..workloads.quantization import AWQ_SHIFTS, E2M1_TABLE

    device = resolve_backend_device(env, impl, tags=("group7/" + name,))
    if device.startswith("mlu"):
        from ..mlu_capabilities import check_mlu_reference_capability

        check_mlu_reference_capability(
            "group7/" + name,
            implementation=impl,
            device=device,
            env=env,
            inputs=data,
            case=case,
        )
    if device == "cpu":
        torch.set_num_threads(env.threads)
    args = transfer_tensors(data, device)
    state: dict[str, object] = {}
    is_inductor = impl == "inductor"

    def _finish(call):
        call = attach_device_call(call)
        return attach_inductor_warmup(call) if is_inductor else call

    if name == "sliding_window_attention":
        q, k, v, scale, window = args
        s = q.shape[2]
        q_idx = torch.arange(s, device=device)[:, None]
        k_idx = torch.arange(k.shape[2], device=device)[None, :]
        mask = (k_idx <= q_idx) & (k_idx > (q_idx - window))

        def eager_swa(q_in, k_in, v_in, m_in):
            return F.scaled_dot_product_attention(
                q_in, k_in, v_in, attn_mask=m_in, scale=scale, enable_gqa=True
            )

        fn = compile_with_inductor(eager_swa) if is_inductor else eager_swa

        def launch():
            state["out"] = fn(q, k, v, mask)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, mask),
                metadata={"library": f"PyTorch {'Inductor ' if is_inductor else ''}SDPA ({device})"},
            )
        )

    if name == "alibi_attention":
        q, k, v, slopes, scale = args
        s = q.shape[2]
        q_idx = torch.arange(s, device=device, dtype=torch.float32)[:, None]
        k_idx = torch.arange(k.shape[2], device=device, dtype=torch.float32)[None, :]
        bias = slopes[:, None, None] * (k_idx - q_idx)[None, :, :]
        # CPU SDPA accepts the same FP32 additive bias as the author program.
        bias = bias.masked_fill(~(k_idx <= q_idx)[None, :, :], float("-inf"))
        if device != "cpu":
            bias = bias.to(q.dtype)
        bias4d = bias.unsqueeze(0).contiguous()

        def eager_alibi(q_in, k_in, v_in, b_in):
            return F.scaled_dot_product_attention(
                q_in, k_in, v_in, attn_mask=b_in, scale=scale, enable_gqa=True
            )

        fn = compile_with_inductor(eager_alibi) if is_inductor else eager_alibi

        def launch():
            state["out"] = fn(q, k, v, bias4d)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, bias4d),
                metadata={"library": f"PyTorch {'Inductor ' if is_inductor else ''}SDPA ALiBi ({device})"},
            )
        )

    if name == "attention_unscaled_max":
        q, k, v, scale = args

        def eager_unscaled(q_in, k_in, v_in):
            return F.scaled_dot_product_attention(
                q_in, k_in, v_in, is_causal=True, scale=scale, enable_gqa=True
            )

        fn = compile_with_inductor(eager_unscaled) if is_inductor else eager_unscaled

        def launch():
            state["out"] = fn(q, k, v)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor ' if is_inductor else ''}scaled_dot_product_attention ({device})"
                },
            )
        )

    if name == "retention_recurrence":
        q, k, v, gamma, scale = args
        t = q.shape[1]
        pos = torch.arange(t, device=device, dtype=torch.float32)
        diff = pos[:, None] - pos[None, :]
        causal = diff >= 0

        def eager_retnet(q_in, k_in, v_in, gamma_in):
            log_g = torch.log(gamma_in)[:, None, None]
            decay_mat = torch.where(
                causal[None, :, :],
                torch.exp(log_g * diff[None, :, :].clamp_min(0.0)),
                torch.zeros((gamma_in.shape[0], t, t), device=device, dtype=torch.float32),
            )
            tail_decay = torch.exp(log_g[:, 0, 0][:, None] * (float(t - 1) - pos[None, :]))
            qf = q_in.float().permute(0, 2, 1, 3) * scale
            kf = k_in.float().permute(0, 2, 1, 3)
            vf = v_in.float().permute(0, 2, 1, 3)
            scores = torch.matmul(qf, kf.transpose(-1, -2)) * decay_mat[None, :, :, :]
            out = torch.matmul(scores, vf).permute(0, 2, 1, 3).to(torch.bfloat16)
            k_dec = kf * tail_decay[None, :, :, None]
            final = torch.matmul(k_dec.transpose(-1, -2), vf)
            return out, final

        fn = compile_with_inductor(eager_retnet) if is_inductor else eager_retnet

        def launch():
            state["out"] = fn(q, k, v, gamma)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, pos, diff, causal),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen BLAS'} RetNet retention ({device})"
                },
            )
        )

    if name == "embedding_bag":
        table, indices, offsets = args
        bags = case.parameters["bags"]
        if offsets.shape[0] == bags + 1:
            total_idx = int(offsets[-1].item())
            indices_valid = indices[:total_idx] if total_idx < indices.shape[0] else indices
            offsets_start = offsets[:-1]
            include_last = False
        else:
            indices_valid = indices
            offsets_start = offsets
            include_last = True

        def eager_eb(tab, idx, off):
            return F.embedding_bag(idx, tab, off, mode="mean", include_last_offset=include_last)

        fn = compile_with_inductor(eager_eb) if is_inductor else eager_eb

        def launch():
            state["out"] = fn(table, indices_valid, offsets_start)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, indices_valid, offsets_start),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} embedding_bag ({device})"
                },
            )
        )

    if name == "index_add":
        base, indices, src = args
        indices_i64 = indices.to(torch.int64)

        def eager_ia(b_in, idx_in, s_in):
            return torch.index_add(b_in, 0, idx_in, s_in)

        fn = compile_with_inductor(eager_ia) if is_inductor else eager_ia

        def launch():
            state["out"] = fn(base, indices_i64, src)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, indices_i64),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} index_add ({device})"
                },
            )
        )

    if name == "topk_rows":
        (logits,) = args

        def eager_topk(x_in):
            vals, idx = torch.topk(x_in, 8, dim=-1, largest=True, sorted=True)
            return vals, idx.to(torch.int32)

        fn = compile_with_inductor(eager_topk) if is_inductor else eager_topk

        def launch():
            state["out"] = fn(logits)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={"library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} topk ({device})"},
            )
        )

    if name == "radix_pass":
        keys, values, divisor = args
        rows = keys.shape[0]
        zeros_col = torch.zeros((rows, 1), device=device, dtype=torch.int32)

        def eager_radix(k_in, v_in, z_in):
            digits = torch.remainder(torch.div(k_in, divisor, rounding_mode="floor"), 256)
            order = torch.argsort(digits, dim=-1, stable=True)
            out_k = torch.gather(k_in, 1, order)
            out_v = torch.gather(v_in, 1, order)
            hist = torch.zeros((rows, 256), device=device, dtype=torch.int32)
            ones = torch.ones_like(k_in, dtype=torch.int32)
            hist.scatter_add_(1, digits.to(torch.int64), ones)
            off = torch.cat((z_in, torch.cumsum(hist, dim=-1, dtype=torch.int32)), dim=-1)
            return out_k, out_v, off

        fn = compile_with_inductor(eager_radix) if is_inductor else eager_radix

        def launch():
            state["out"] = fn(keys, values, zeros_col)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, zeros_col),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/CUB'} stable radix pass ({device})"
                },
            )
        )

    if name == "gemm_nt":
        lhs, rhs = args

        def eager_linear(a_in, b_in):
            return F.linear(a_in, b_in)

        fn = compile_with_inductor(eager_linear) if is_inductor else eager_linear

        def launch():
            state["out"] = fn(lhs, rhs)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/cuBLASLt/CNNL'} F.linear ({device})"
                },
            )
        )

    if name == "triangular_solve":
        l, rhs = args

        def eager_trsm(l_in, b_in):
            return torch.linalg.solve_triangular(l_in, b_in, upper=False)

        fn = compile_with_inductor(eager_trsm) if is_inductor else eager_trsm

        def launch():
            state["out"] = fn(l, rhs)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/LAPACK'} solve_triangular ({device})"
                },
            )
        )

    if name == "depthwise_conv2d":
        x, weight, bias = args
        c = x.shape[1]
        w4d = weight.unsqueeze(1).contiguous()

        def eager_dw(x_in, w_in, b_in):
            return F.conv2d(x_in, w_in, b_in, stride=1, padding=1, groups=c)

        fn = compile_with_inductor(eager_dw) if is_inductor else eager_dw

        def launch():
            state["out"] = fn(x, w4d, bias)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, w4d),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/cuDNN/CNNL'} depthwise conv2d ({device})"
                },
            )
        )

    if name == "q6k_gemv":
        records, x = args
        n, g, _ = records.shape

        def eager_q6k(rec_u8, x_in):
            rec_i32 = rec_u8.to(torch.int32)
            ql = rec_i32[:, :, 0:128].view(n, g, 2, 64)
            qh = rec_i32[:, :, 128:192].view(n, g, 2, 32)
            sc = ((rec_i32[:, :, 192:208] ^ 128) - 128).to(torch.float32).view(n, g, 2, 8)
            d_lo = rec_i32[:, :, 208]
            d_hi = rec_i32[:, :, 209]
            d_u16 = (d_lo | (d_hi << 8)).to(torch.int16).view(torch.float16).to(torch.float32)
            q1 = (((ql[:, :, :, 0:32] & 15) | (((qh >> 0) & 3) << 4)) - 32).to(torch.float32)
            q2 = (((ql[:, :, :, 32:64] & 15) | (((qh >> 2) & 3) << 4)) - 32).to(torch.float32)
            q3 = ((((ql[:, :, :, 0:32] >> 4) & 15) | (((qh >> 4) & 3) << 4)) - 32).to(torch.float32)
            q4 = ((((ql[:, :, :, 32:64] >> 4) & 15) | (((qh >> 6) & 3) << 4)) - 32).to(torch.float32)
            q_all = torch.stack((q1, q2, q3, q4), dim=3).reshape(n, g, 2, 8, 16)
            w = (q_all * sc.unsqueeze(-1)).reshape(n, g, 256) * d_u16.unsqueeze(-1)
            abs_x = x_in.abs()
            peak = abs_x.amax(dim=-1, keepdim=True)
            first_idx = torch.where(
                abs_x == peak,
                torch.arange(256, device=x_in.device).unsqueeze(0),
                torch.full_like(abs_x, 256, dtype=torch.long),
            ).amin(dim=-1, keepdim=True)
            extreme = torch.gather(x_in, -1, first_idx)
            inv = torch.where(peak == 0, torch.zeros_like(extreme), -127.0 / extreme)
            ds = torch.where(peak == 0, torch.zeros_like(extreme), 1.0 / inv)
            x_q8 = torch.clamp(torch.round(x_in * inv), -128.0, 127.0) * ds
            return torch.mv(w.reshape(n, g * 256), x_q8.reshape(g * 256))

        fn = compile_with_inductor(eager_q6k) if is_inductor else eager_q6k

        def launch():
            state["out"] = fn(records, x)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} Q6_K dequant+mv ({device})"
                },
            )
        )

    if name == "mxfp4_gemm":
        a, sa, b, sb = args
        m, g, _ = a.shape
        n = b.shape[2]
        lut = torch.tensor(E2M1_TABLE.astype(np.float32), device=device, dtype=torch.float32)

        def eager_mxfp4(a_u8, sa_u8, b_u8, sb_u8):
            ai = a_u8.to(torch.int32)
            bi = b_u8.to(torch.int32)
            a_c = torch.stack((ai & 15, (ai >> 4) & 15), dim=-1).reshape(m, g, 32)
            b_c = torch.stack((bi & 15, (bi >> 4) & 15), dim=2).reshape(g, 32, n)
            sa_f = torch.ldexp(
                torch.ones_like(sa_u8, dtype=torch.float32),
                sa_u8.to(torch.int32) - 127,
            )
            sb_f = torch.ldexp(
                torch.ones_like(sb_u8, dtype=torch.float32),
                sb_u8.to(torch.int32) - 127,
            )
            af = (lut[a_c] * sa_f.unsqueeze(-1)).reshape(m, g * 32)
            bf = (lut[b_c] * sb_f.unsqueeze(1)).reshape(g * 32, n)
            return torch.matmul(af, bf)

        fn = compile_with_inductor(eager_mxfp4) if is_inductor else eager_mxfp4

        def launch():
            state["out"] = fn(a, sa, b, sb)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, lut),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/BLAS'} MXFP4 dequant+matmul ({device})"
                },
            )
        )

    if name == "awq_int4_gemm":
        x, qweight, scales, qzeros = args
        k, _ = qweight.shape
        g, n = scales.shape
        group_size = k // g
        shifts = torch.tensor(AWQ_SHIFTS, device=device, dtype=torch.int32)

        def eager_awq(x_h, qw_i32, sc_h, qz_i32):
            w_u4 = (torch.bitwise_right_shift(qw_i32.unsqueeze(-1), shifts) & 15).reshape(
                g, group_size, n
            )
            z_u4 = (torch.bitwise_right_shift(qz_i32.unsqueeze(-1), shifts) & 15).reshape(
                g, 1, n
            )
            w_h = ((w_u4 - z_u4).to(torch.float16) * sc_h.unsqueeze(1)).reshape(k, n)
            return torch.matmul(x_h, w_h)

        fn = compile_with_inductor(eager_awq) if is_inductor else eager_awq

        def launch():
            state["out"] = fn(x, qweight, scales, qzeros)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, shifts),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/BLAS'} AWQ int4 dequant+matmul ({device})"
                },
            )
        )

    if name == "cross_entropy":
        logits, targets, grad_loss = args
        targets_i64 = targets.to(torch.int64)

        def eager_ce(x, t, g):
            req = x.detach().requires_grad_(True)
            loss = F.cross_entropy(req.float(), t, reduction="none")
            (dx,) = torch.autograd.grad(loss, req, grad_outputs=g)
            return loss, dx

        fn = compile_with_inductor(eager_ce) if is_inductor else eager_ce

        def launch():
            state["out"] = fn(logits, targets_i64, grad_loss)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, targets_i64),
                metadata={"library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} cross-entropy"},
            )
        )

    if name == "log_softmax_kl":
        logits, target = args

        def eager_lskl(x, p):
            lp = F.log_softmax(x, dim=-1)
            kl = F.kl_div(lp, p, reduction="none").sum(dim=-1)
            return lp, kl

        fn = compile_with_inductor(eager_lskl) if is_inductor else eager_lskl

        def launch():
            state["out"] = fn(logits, target)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor fused' if is_inductor else 'ATen'} log_softmax+kl_div ({device})"
                },
            )
        )

    if name == "layer_norm_welford":
        x, gain, offset, eps = args
        norm_shape = (x.shape[-1],)

        def eager_ln(x_in, g_in, b_in):
            return F.layer_norm(x_in, norm_shape, g_in, b_in, eps)

        fn = compile_with_inductor(eager_ln) if is_inductor else eager_ln

        def launch():
            state["out"] = fn(x, gain, offset)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} LayerNorm ({device})"
                },
            )
        )

    if name == "qk_norm_rope":
        q, k, qw, kw, cos, sin, inv_d, eps = args
        if inv_d != 1.0 / q.shape[-1]:
            raise ValueError("native RMSNorm requires the reciprocal feature width")

        def eager_qk(q_in, k_in, qw_in, kw_in, cos_in, sin_in):
            qn = F.rms_norm(q_in.float(), (128,), qw_in.float(), eps)
            kn = F.rms_norm(k_in.float(), (128,), kw_in.float(), eps)
            cf = cos_in.float()[None, None, :, :]
            sf = sin_in.float()[None, None, :, :]
            q0, q1 = qn[..., :64], qn[..., 64:]
            k0, k1 = kn[..., :64], kn[..., 64:]
            qo = torch.cat((q0 * cf - q1 * sf, q1 * cf + q0 * sf), dim=-1).to(torch.bfloat16)
            ko = torch.cat((k0 * cf - k1 * sf, k1 * cf + k0 * sf), dim=-1).to(torch.bfloat16)
            return qo, ko

        fn = compile_with_inductor(eager_qk) if is_inductor else eager_qk

        def launch():
            state["out"] = fn(q, k, qw, kw, cos, sin)

        return _finish(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor fused' if is_inductor else 'ATen'} QK-RMSNorm+RoPE"
                },
            )
        )

    raise KeyError((name, impl))


def group7_claim(
    name: str,
    impl: str,
    device_kinds: tuple[str, ...],
    description: str = "",
    *,
    semantic_tiers: Sequence[SemanticTier] = (),
    category: str | None = None,
) -> ProviderClaim:
    return ProviderClaim(
        tag="group7/" + name,
        implementation=impl,
        device_kinds=device_kinds,
        prepare=partial(prepare_pytorch_group7, name, impl),
        description=description,
        semantic_tiers=tuple(semantic_tiers),
        category=category,
    )


def prepare_aten_row_inductor(name: str, case, data, env):
    """Generic TorchInductor wrapper around `aten_rows.ROW_FUNCTIONS` and `cpu/histogram`."""
    import torch

    from ..references import pytorch_cpu as cpu_runtime
    from ..exits import resolve_backend_device
    from ..model import PreparedCall
    from ..references import aten_rows

    device = resolve_backend_device(env, "inductor", tags=(name,))
    if device.startswith("mlu"):
        from ..mlu_capabilities import check_mlu_reference_capability

        check_mlu_reference_capability(
            name,
            implementation="inductor",
            device=device,
            env=env,
            inputs=data,
            case=case,
        )
    if device == "cpu":
        torch.set_num_threads(env.threads)
    if device.startswith("mlu:"):
        import torch_mlu  # noqa: F401

    if name == "cpu/histogram":
        args = (data["indices"], case.parameters["columns"])
        bins = int(case.parameters["columns"])
        function = lambda keys: aten_rows.histogram(keys, bins).float()
        args = (data["indices"],)
    else:
        args = getattr(data, "arguments", data)
        spec = aten_rows.INDUCTOR_ROW_FUNCTIONS.get(name, aten_rows.ROW_FUNCTIONS[name])
        function = getattr(cpu_runtime, spec) if isinstance(spec, str) else spec

    def move(x):
        if isinstance(x, torch.Tensor):
            return x.to(device)
        if not hasattr(x, "shape"):
            return x
        if x.dtype.name == "bfloat16":
            return torch.from_numpy(x.view("uint16")).view(torch.bfloat16).to(device)
        return torch.as_tensor(x, device=device)

    moved = tuple(move(x) for x in args)
    tensor_mask = tuple(isinstance(x, torch.Tensor) for x in moved)
    tensor_args = tuple(x for x, is_t in zip(moved, tensor_mask) if is_t)

    import types

    def eager_tensors(*t_args):
        it = iter(t_args)
        full = tuple(next(it) if is_t else orig for orig, is_t in zip(moved, tensor_mask))
        return function(*full)

    fresh_eager = types.FunctionType(
        eager_tensors.__code__.replace(),
        eager_tensors.__globals__,
        f"inductor_row_{name}",
        eager_tensors.__defaults__,
        eager_tensors.__closure__,
    )
    compiled = compile_with_inductor(fresh_eager)
    state: dict[str, Any] = {}

    def run():
        state["output"] = compiled(*tensor_args)

    call = PreparedCall(
        run,
        lambda: state["output"],
        device=device,
        owners=moved,
        metadata={
            "library": f"PyTorch Inductor ({device})",
            "catalog_workload": name,
        },
    )
    call = attach_device_call(call)
    if device.startswith("cuda"):
        call.result = lambda: map_leaves(state["output"], lambda x: x.cpu())
    return attach_inductor_warmup(call)


def prepare_oracle_pytorch(impl: str, case, data, env, *, oracle, tags: Sequence[str] = ()):
    import torch

    from ..exits import resolve_backend_device
    from ..model import PreparedCall
    from ..workloads._domain_common import transfer_tensors

    device = resolve_backend_device(env, impl, tags=tags)
    if device.startswith("mlu"):
        from ..mlu_capabilities import check_mlu_reference_capability

        workload_tag = next((t for t in tags if not t.endswith(":oracle")), tags[0] if tags else "oracle")
        check_mlu_reference_capability(
            workload_tag,
            implementation=impl,
            device=device,
            env=env,
            inputs=data,
            case=case,
        )
    if device == "cpu":
        torch.set_num_threads(env.threads)
    args = transfer_tensors(data, device)
    is_inductor = impl == "inductor"
    tensor_mask = tuple(isinstance(x, torch.Tensor) for x in args)
    tensor_args = tuple(x for x, is_t in zip(args, tensor_mask) if is_t)

    import types

    def eager_tensors(*moved_tensors):
        it = iter(moved_tensors)
        full = tuple(next(it) if is_t else orig for orig, is_t in zip(args, tensor_mask))
        return oracle(case, full)

    if is_inductor:
        tag_label = "_".join(tags) if tags else "oracle"
        fresh_eager = types.FunctionType(
            eager_tensors.__code__.replace(),
            eager_tensors.__globals__,
            f"inductor_{tag_label}",
            eager_tensors.__defaults__,
            eager_tensors.__closure__,
        )
        fn = compile_with_inductor(fresh_eager)
    else:
        fn = eager_tensors
    state: dict[str, object] = {}

    def launch():
        state["out"] = fn(*tensor_args)

    call = attach_device_call(
        PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} ({device})"
            },
        )
    )
    return attach_inductor_warmup(call) if is_inductor else call
