"""Authored CUDA GPU reference provider (Triton tutorials / Liger / TritonBench / NVIDIA TileGym)."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier, attach_device_call

from ..model import EnvironmentUnavailable, PreparedCall
from ._common import program_claim

_PROGRAM_TRITON = (
    ("softmax", "Triton fused-softmax tutorial"),
    ("embedding", "Liger embedding lookup"),
    ("layer_norm", "Triton layer-norm tutorial"),
    ("gemm", "Triton matrix-multiplication tutorial"),
    ("swiglu", "Liger fused SwiGLU"),
    ("rope", "Liger RoPE, including layout conversion and InOut writeback"),
    ("jagged_mean", "TritonBench jagged mean"),
    ("paged_decode", "vLLM split-K paged GQA decode, including merge"),
    ("mamba_chunk_state", "state-spaces/mamba chunk state, FP32 states"),
    ("ragged_gemm", "Triton grouped TMA GEMM, including required weight transpose"),
    ("causal_convolution", "Meta Applied AI fused causal depthwise convolution and SiLU"),
    ("nonzero", "Triton kernels stable masked compaction, including mask packing and row counts"),
    ("causal_linear_attention", "TritonBench chunk linear attention, FP32 output and final state"),
)

_PROGRAM_CUTILE = (
    ("relu", "NVIDIA TileGym ReLU"),
    ("batched_gemm", "NVIDIA TileGym batched GEMM"),
    ("dropout", "NVIDIA TileGym xorshift dropout"),
    ("attention", "NVIDIA TileGym causal grouped-query FMHA"),
    ("gated_delta", "NVIDIA TileGym recurrent gated delta, including final state"),
    ("ragged_gemm", "NVIDIA TileGym grouped GEMM, unequal groups and prebound output slices"),
    ("moe_alignment", "NVIDIA TileGym MoE alignment, including workspace initialization and all stages"),
    ("fp8_gemm", "NVIDIA cuTile block-scaled E4M3 GEMM with E8M0 scales"),
)


def _prepare_elementwise_gpu(name: str, impl: str, case, inputs, env):
    import torch
    from ..implementations.gpu import prepare

    (x,) = inputs
    device = env.device
    if device == "auto":
        device = "cuda:0"
    if not device.startswith("cuda"):
        raise EnvironmentUnavailable(f"{impl} requires --device cuda:N")
    return prepare(name, impl, torch.from_numpy(x).to(device))


def _prepare_group7_gpu(name: str, impl: str, case, data, env):
    import torch
    from ..source_support import PACKAGE_ROOT as PROJECT_ROOT
    from ..source_support import load_module
    from ..exits import resolve_backend_device
    from ..implementations.context import Context
    from ..source_support import tilegym_source
    from ..workloads._domain_common import transfer_tensors

    device = resolve_backend_device(env, impl, tags=("group7/" + name,))
    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

    if name == "sliding_window_attention" and impl == "cutile":
        q, k, v, scale, window = args
        ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
        module = tilegym_source(
            ctx,
            "references/tilegym/attention/sliding_window/swa_attention.py",
            "group7_swa",
        )

        def launch():
            state["out"] = module.tile_swa_attention(
                q, k, v, window_size=window, scaling=scale, is_causal=True
            )

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym tile_swa_attention"},
            )
        )

    if name == "attention_unscaled_max" and impl == "cutile":
        q, k, v, scale = args
        ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
        module = tilegym_source(
            ctx,
            "references/tilegym/attention/dense/attention.py",
            "group7_fmha_variant",
        )

        def launch():
            state["out"] = module.tile_fmha(q, k, v, scaling=scale, is_causal=True)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym causal GQA FMHA"},
            )
        )

    if name == "cross_entropy" and impl == "triton":
        logits, targets, grad_loss = args
        targets_i64 = targets.to(torch.int64)
        runtime = load_module(
            PROJECT_ROOT
            / "references/liger-kernel/loss/cross_entropy/cross_entropy_runtime.py",
            "group7_liger_cross_entropy",
        )
        source = runtime.source
        rows, vocab = logits.shape
        block = min(source.MAX_FUSED_SIZE, source.triton.next_power_of_2(vocab))
        loss_buf = torch.empty((rows,), device=device, dtype=torch.float32)

        def launch():
            grad_buf = logits.clone()
            source.liger_cross_entropy_kernel[(rows,)](
                X_ptr=grad_buf,
                X_stride=grad_buf.stride(0),
                Y_ptr=targets_i64,
                Y_stride=targets_i64.stride(0),
                weight_ptr=None,
                loss_ptr=loss_buf,
                z_loss_ptr=None,
                loss_stride=loss_buf.stride(0),
                token_accuracy_ptr=None,
                token_accuracy_stride=0,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab,
                n_non_ignore=rows,
                sum_non_ignore_weight=rows,
                ignore_index=-100,
                weight_sum=0.0,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=None,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=False,
                BLOCK_SIZE=block,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=False,
                HAS_GRADIENTS=True,
                num_warps=32,
            )
            grad_buf.mul_(grad_loss[:, None].to(grad_buf.dtype))
            state["out"] = (loss_buf, grad_buf)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, targets_i64, loss_buf),
                metadata={"library": "Liger fused Triton cross-entropy"},
            )
        )

    if name == "grouped_flash_decode" and impl == "cutile":
        from ..source_support import functional_launch

        q, k, v, scale = args
        ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
        module = tilegym_source(
            ctx,
            "references/tilegym/attention/flash_decode/flash_decode.py",
            "grouped_flash_decode",
            needs_utils=True,
            needs_splitk=True,
        )
        call = functional_launch(lambda: module.fmha_decode(q, k, v, scale, kv_len_per_split=256))
        call.device = device
        call.owners = (args, module)
        call.metadata["library"] = "NVIDIA TileGym fmha_decode"
        return attach_device_call(call)

    if name == "flash_attention_backward" and impl == "triton":
        from ..source_support import functional_launch

        q, k, v, output, grad_output, lse, _scale = args
        root = PROJECT_ROOT / "references/meta-applied-ai"
        runtime = load_module(root / "support/runtime.py", "intent_v2_triton_flash_backward_runtime")
        source_module = runtime.load_source(
            root / "attention/flash_backward/flash_backward.py",
            "intent_v2_triton_flash_backward_source",
        )
        call = functional_launch(lambda: source_module.flash_bwd(q, k, v, output, lse, grad_output))
        call.device = device
        call.owners = (args, source_module)
        call.metadata["library"] = "Meta Applied AI Triton flash_bwd"
        return attach_device_call(call)

    if name == "fused_add_rms_norm" and impl == "triton":
        from ..source_support import functional_launch

        runtime = load_module(
            PROJECT_ROOT / "references/liger-kernel/normalization/fused_add_rms_norm/fused_add_rms_norm_runtime.py",
            "intent_v2_triton_fused_add_rms_norm",
        )
        call = functional_launch(lambda: runtime.upstream(args))
        call.device = device
        call.owners = (args, runtime)
        call.metadata["library"] = "Liger fused_add_rms_norm"
        return attach_device_call(call)

    if name == "moe_expert_projection" and impl == "triton":
        x, offsets, routes, weight = args
        tokens, _hidden = x.shape
        experts, output, _ = weight.shape
        topk = routes.numel() // tokens
        counts = (offsets[1:] - offsets[:-1]).long()
        flat = torch.empty_like(routes)
        flat[routes.long()] = torch.repeat_interleave(
            torch.arange(experts, device=device, dtype=torch.int32), counts
        )
        ids = flat.reshape(tokens, topk)
        projection_runtime = load_module(
            PROJECT_ROOT / "references/meta-applied-ai/moe/support/projection_runtime.py",
            "intent_v2_triton_moe_projection_runtime",
        )
        runtime = projection_runtime._runtime_module()
        config = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
        source_module = runtime.load_source(
            PROJECT_ROOT / "references/meta-applied-ai/moe/grouped/v0_moe_fused.py",
            "intent_v2_triton_moe_grouped_source",
            stub_vllm=True,
        )
        sorted_ids, expert_ids, padded = projection_runtime._balanced_metadata(
            ids, config["BLOCK_SIZE_M"], experts
        )
        routed_weight = torch.full((tokens, topk), 0.5, device=device, dtype=torch.float32)
        source_output = torch.zeros((tokens, topk, output), device=device, dtype=torch.bfloat16)

        def launch():
            source_module.invoke_fused_moe_kernel(
                x, weight, source_output, routed_weight, ids, sorted_ids, expert_ids, padded, False, topk, config
            )

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: source_output,
                device=device,
                owners=(args, ids, sorted_ids, expert_ids, padded, routed_weight, source_output, source_module),
                metadata={"library": "Meta Applied AI grouped fused MoE Triton kernel"},
            )
        )

    raise KeyError((name, impl))


PROVIDER = ReferenceProvider(
    name="gpu_authored",
    description="Authored Triton, Liger, TritonBench, and NVIDIA TileGym CUDA reference kernels.",
    implementation_descriptions={
        "triton": "Native Triton implementation.",
        "cutile": "Native cuTile implementation.",
    },
    claims=(
        *(
            program_claim(
                name,
                "triton",
                ("cuda",),
                desc,
                semantic_tiers=(
                    (
                        SemanticTier(
                            tier="welford",
                            implementation="triton",
                            device_kinds=("cuda",),
                            scoreboard_primary=False,
                            note="Centered variance; author program explicitly specifies raw moments E[x^2]-E[x]^2",
                        ),
                    )
                    if name == "layer_norm"
                    else ()
                ),
            )
            for name, desc in _PROGRAM_TRITON
        ),
        *(program_claim(name, "cutile", ("cuda",), desc) for name, desc in _PROGRAM_CUTILE),
        ProviderClaim(
            tag="group7/sliding_window_attention",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "sliding_window_attention", "cutile"),
        ),
        ProviderClaim(
            tag="group7/attention_unscaled_max",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "attention_unscaled_max", "cutile"),
        ),
        ProviderClaim(
            tag="group7/cross_entropy",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "cross_entropy", "triton"),
        ),
        ProviderClaim(
            tag="corpus/cutile/grouped_flash_decode",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "grouped_flash_decode", "cutile"),
        ),
        ProviderClaim(
            tag="corpus/triton/flash_attention_backward",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "flash_attention_backward", "triton"),
        ),
        ProviderClaim(
            tag="corpus/triton/fused_add_rms_norm",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "fused_add_rms_norm", "triton"),
        ),
        ProviderClaim(
            tag="corpus/triton/moe_expert_projection",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "moe_expert_projection", "triton"),
        ),
        ProviderClaim(
            tag="softmax",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "softmax", "triton"),
        ),
        ProviderClaim(
            tag="softmax",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "softmax", "cutile"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "relu", "triton"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "relu", "cutile"),
        ),
    ),
)
