"""PyTorch eager, libtorch/ATen native, and SDPA reference provider with declarative semantic tiers."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier, attach_device_call, map_leaves

from ..model import EnvironmentUnavailable, PreparedCall
from ._common import group7_claim, prepare_oracle_pytorch, program_claim

_ALL_GROUP7 = (
    "sliding_window_attention",
    "alibi_attention",
    "attention_unscaled_max",
    "retention_recurrence",
    "embedding_bag",
    "index_add",
    "topk_rows",
    "radix_pass",
    "gemm_nt",
    "triangular_solve",
    "depthwise_conv2d",
    "q6k_gemv",
    "mxfp4_gemm",
    "awq_int4_gemm",
    "cross_entropy",
    "log_softmax_kl",
    "layer_norm_welford",
    "qk_norm_rope",
)

_PROGRAM_TORCH = (
    ("relu", "ATen ReLU"),
    ("softmax", "ATen softmax"),
    ("transpose", "ATen transpose materialization"),
    ("embedding", "ATen embedding lookup"),
    ("layer_norm", "ATen LayerNorm"),
    ("gemm", "ATen GEMM"),
    ("batched_gemm", "ATen batched GEMM"),
    ("swiglu", "ATen SiLU and multiply composition"),
    ("rope", "ATen split-half RoPE including both InOut updates"),
    ("jagged_mean", "ATen segment_reduce"),
    ("cumsum", "ATen cumsum"),
    ("batch_norm", "ATen native_batch_norm, including running-state updates"),
    ("group_norm_backward", "ATen native_group_norm_backward"),
    ("adamw", "ATen fused AdamW"),
    ("cholesky", "ATen/cuSOLVER Cholesky, InOut"),
    ("csr_spmv", "ATen/cuSPARSE CSR matrix-vector product"),
    ("int8_gemm", "ATen/cuBLAS INT8 GEMM with INT32 bias addition"),
    ("fp8_gemm", "ATen scale decoding and cuBLAS FP32 GEMM; all conversions included"),
)

_PROGRAM_ATEN_CPU_OVERRIDES = {
    "attention": "ATen CPU Flash Attention, causal grouped queries and auxiliary LSE",
    "paged_decode": "ATen page gathering and CPU Flash Attention; complete native library composition",
    "mamba_chunk_state": "ATen chunk scaling and oneDNN BF16 matmul with FP32 output; all data preparation included",
    "causal_linear_attention": "ATen FP32 causal score contractions and final state; complete native BLAS composition",
    "int8_gemm": "ATen CPU INT8 GEMM, including INT32 bias addition",
    "histogram": "ATen CPU bincount, including signed conversion, excluded bins and INT32 output",
    "jagged_mean": "ATen CPU segment_reduce(mean), including runtime segment offsets",
    "causal_convolution": "ATen CPU grouped conv1d and SiLU, including FP32 widening and output conversion",
    "nonzero": "ATen CPU nonzero and bincount, including stable row packing and padding",
    "fp8_gemm": "ATen CPU E4M3/E8M0 decoding and FP32 GEMM; all conversions included",
}

_PROGRAM_ATEN_CPU = (
    "relu",
    "softmax",
    "transpose",
    "embedding",
    "layer_norm",
    "gemm",
    "batched_gemm",
    "histogram",
    "swiglu",
    "jagged_mean",
    "cumsum",
    "batch_norm",
    "group_norm_backward",
    "adamw",
    "cholesky",
    "attention",
    "paged_decode",
    "mamba_chunk_state",
    "csr_spmv",
    "ragged_gemm",
    "int8_gemm",
    "causal_convolution",
    "nonzero",
    "causal_linear_attention",
    "fp8_gemm",
)

_PROGRAM_ATEN_SOURCE = (
    "layer_norm",
    "softmax",
    "adamw",
    "histogram",
    "batch_norm",
    "causal_convolution",
    "nonzero",
    "mamba_chunk_state",
    "ragged_gemm",
    "q4_projection",
    "dropout",
    "jagged_mean",
    "moe_alignment",
    "csr_spmv",
    "paged_decode",
    "causal_linear_attention",
    "attention",
    "gated_delta",
)

_CORPUS_ATEN_NATIVE = {
    kernel: operation
    for operation, kernels in {
        "relu": ("relu",),
        "softmax": (
            "fused_softmax",
            "chunked_softmax",
            "streamed_online_softmax",
            "streamed_online_softmax_f16",
            "stable_softmax_online",
            "streamed_online_softmax_inline",
        ),
        "transpose": (
            "flaggems_transpose_copy",
            "matrix_transpose_scalar_domains",
            "matrix_transpose_product_domains",
        ),
        "embedding": ("embedding_lookup", "embedding_lookup_f32", "index_select"),
        "cumsum": ("flaggems_cumsum",),
        "gemm": ("dense_gemm", "tilegym_dense_gemm", "gemm_loop_interchange"),
        "batched_gemm": ("batched_gemm",),
        "qkv_projection": ("qkv_projection",),
        "batched_gemm_tn": ("batched_gemm_tn",),
        "batched_gemm_nt": ("batched_gemm_nt",),
        "batched_gemm_tt": ("batched_gemm_tt",),
        "causal_linear_attention": ("causal_linear_attention_f32",),
    }.items()
    for kernel in kernels
}

_ATEN_ROW_SOURCE_TAGS = (
    "softmax",
    "weighted_rms_norm",
    "corpus/mojo/layer_norm_backward",
    "group7/layer_norm_welford",
    "group7/log_softmax_kl",
    "group7/cross_entropy",
    "group7/retention_recurrence",
    "group7/alibi_attention",
    "group7/attention_unscaled_max",
    "group7/sliding_window_attention",
)

_ATEN_ROW_DUAL_TAGS = (
    "corpus/weft/q4_k_projection",
    "corpus/triton/flaggems_histogram",
    "corpus/triton/fused_add_rms_norm",
    "corpus/mojo/dropout_residual_rms_norm",
    "corpus/mojo/selective_state_scan",
    "corpus/mojo/rotary_embedding_equivalent_index",
    "corpus/cutile/grouped_flash_decode",
    "corpus/triton/moe_expert_projection",
    "corpus/triton/flash_attention_backward",
    "corpus/mojo/paged_mla_decode_partials",
    "cpu/histogram",
)

_ADVANCED_NAMES = (
    "scaled_fp8_gemm",
    "fused_linear_cross_entropy",
    "flash_attention_bias",
    "flash_varlen_attention",
    "chunk_retention",
    "flash_attention_inline",
    "flash_attention_select",
    "flash_attention_full_causal_stream",
    "mamba3_siso_step",
    "mamba3_siso_forward",
    "paged_gqa_f16_reduction",
)


def _prepare_elementwise_torch(name: str, case, inputs, env):
    import torch

    (x,) = inputs
    device = env.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(x).to(device)
    state = {}

    def run():
        state["output"] = torch.softmax(t, dim=-1) if name == "softmax" else torch.relu(t)

    return attach_device_call(
        PreparedCall(run, lambda: state["output"], device=device, scopes=("prepared_call", "host_call"))
    )


def _prepare_weighted_rms_torch(case, data, env):
    import numpy as np
    import torch
    import torch.nn.functional as F

    args = tuple(torch.from_numpy(v).to(env.device) if isinstance(v, np.ndarray) else v for v in data)
    x, w, inv, eps = args
    if inv != 1 / x.size(-1):
        raise ValueError("native RMSNorm requires inverse width")
    state = {}

    def launch():
        state["out"] = F.rms_norm(x, (x.size(-1),), w, eps)

    return attach_device_call(PreparedCall(launch, lambda: state["out"], device=env.device))


def _prepare_advanced_torch(name: str, case, args, env):
    import torch
    from ..workloads.advanced import reference

    torch.set_num_threads(env.threads)
    state = {}

    def run():
        state["output"] = reference(name, args)

    return PreparedCall(run, lambda: state["output"], scopes=("prepared_call", "host_call"))


def _prepare_aten_native_corpus(operation: str, case, data, env):
    from ..implementations.aten_cpu import prepare

    args = getattr(data, "arguments", data)
    return prepare(operation, args, env)


def _prepare_layer_norm_backward_cpu(case, data, env):
    from ..implementations.aten_cpu import prepare

    args = getattr(data, "arguments", data)
    call = prepare("layer_norm_backward", args, env)
    call.tolerance = (None, None, None)
    return call


def _prepare_layer_norm_backward_device(case, data, env):
    import torch

    device = env.device
    if device.startswith("mlu:"):
        import torch_mlu  # noqa: F401
    elif not device.startswith("cuda"):
        raise EnvironmentUnavailable("the native accelerator implementation requires a CUDA or MLU device")
    args = getattr(data, "arguments", data)
    x, dy, weight, mean, inv, scale = args
    if scale != 1 / x.shape[1]:
        raise ValueError("ATen requires inverse_features to match the input")
    x, dy, weight, mean, inv = (t.to(device) for t in (x, dy, weight, mean, inv))
    mean, inv = mean.reshape(-1, 1), inv.reshape(-1, 1)
    gain = torch.empty_like(weight, dtype=torch.float32)
    bias = torch.zeros_like(gain)
    outputs = (torch.empty_like(x), torch.empty_like(gain), torch.empty_like(gain))
    wide_x, wide_dy, wide_dx = (torch.empty_like(x, dtype=torch.float32) for _ in range(3))

    def launch():
        gain.copy_(weight)
        wide_x.copy_(x)
        wide_dy.copy_(dy)
        torch.ops.aten.native_layer_norm_backward.out(
            wide_dy,
            wide_x,
            [x.shape[1]],
            mean,
            inv,
            gain,
            bias,
            [True, True, True],
            out0=wide_dx,
            out1=outputs[1],
            out2=outputs[2],
        )
        outputs[0].copy_(wide_dx)

    return attach_device_call(
        PreparedCall(
            launch,
            lambda: outputs,
            device=device,
            tolerance=(None, None, None),
            owners=(x, dy, weight, mean, inv, gain, bias, outputs, wide_x, wide_dy, wide_dx),
            metadata={"library": "ATen native_layer_norm_backward, FP32 computation and all BF16 conversions timed"},
        )
    )


def _prepare_aten_row(name: str, cpu_mode: str, case, data, env):
    import torch
    from ..references import pytorch_cpu as cpu_runtime
    from ..references import aten_rows

    device = env.device
    if cpu_mode == "source":
        cpu = device in ("cpu", "auto")
    else:
        cpu = cpu_mode == "cpu"
    if device == "auto":
        device = "cpu" if cpu else "cuda:0"
    if (device == "cpu") != cpu:
        raise EnvironmentUnavailable(f"reference does not target {device}")
    if cpu:
        torch.set_num_threads(env.threads)
    if device.startswith("mlu:"):
        import torch_mlu  # noqa: F401

    if name == "cpu/histogram":
        args = (data["indices"], case.parameters["columns"])
        function = lambda keys, bins: aten_rows.histogram(keys, bins).float()
    else:
        args = getattr(data, "arguments", data)
        spec = aten_rows.ROW_FUNCTIONS[name]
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
    state = {}

    def run():
        state["output"] = function(*moved)

    call = PreparedCall(
        run,
        lambda: state["output"],
        device=device,
        owners=moved,
        metadata={
            "library": (
                "NumPy Philox and ATen RMSNorm"
                if cpu and name.endswith("dropout_residual_rms_norm")
                else "ATen composition"
            ),
            "catalog_workload": name,
        },
    )
    call = attach_device_call(call)
    if device.startswith("cuda"):
        call.result = lambda: map_leaves(state["output"], lambda x: x.cpu())
    return call


def _prepare_flash_cpu_backward(case, data, env):
    import torch
    from ..workloads.attention import natural_lse

    if env.device not in ("cpu", "auto"):
        raise EnvironmentUnavailable("ATen CPU flash backward requires CPU input")
    torch.set_num_threads(env.threads)
    args = getattr(data, "arguments", data)
    tensors_cpu = tuple(
        x.to("cpu") if isinstance(x, torch.Tensor) else torch.as_tensor(x, device="cpu")
        for x in args[:-1]
    )
    q, k, v, out, dy, lse, scale = natural_lse(*tensors_cpu, args[-1])
    state = {}

    def run():
        state["output"] = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
            dy, q, k, v, out, lse, 0.0, True, scale=scale
        )

    return attach_device_call(
        PreparedCall(
            run,
            lambda: state["output"],
            device="cpu",
            owners=(q, k, v, out, dy, lse),
            metadata={
                "library": "ATen CPU flash attention backward",
                "scope_note": "Three gradients from the supplied output and natural-log LSE.",
            },
        )
    )


_SEMANTIC_TIERS_BY_TAG: dict[tuple[str, str], tuple[SemanticTier, ...]] = {
    ("group7/attention_unscaled_max", "aten:source"): (
        SemanticTier(
            tier="default",
            implementation="aten:source",
            device_kinds=("cpu",),
            scoreboard_primary=True,
            note="Author unscaled-max FP32 weight exp and BF16 P rounding",
        ),
    ),
    ("group7/attention_unscaled_max", "aten:cpu"): (
        SemanticTier(
            tier="sdpa",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            compiler_options={
                "variant": "attention_unscaled_max_approximate_exp",
                "reference_numerics": "aten_cpu_sdpa",
            },
            scoreboard_primary=True,
            note="Explicit approximate weight exp variant paired with ATen CPU SDPA",
        ),
    ),
    ("group7/alibi_attention", "aten:source"): (
        SemanticTier(
            tier="default",
            implementation="aten:source",
            device_kinds=("cpu",),
            scoreboard_primary=True,
            note="Author FP32 additive ALiBi bias, exp2(approximate=True), and BF16 P rounding",
        ),
    ),
    ("group7/alibi_attention", "aten:cpu"): (
        SemanticTier(
            tier="sdpa",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            compiler_options={"reference_numerics": "aten_cpu_sdpa"},
            scoreboard_primary=True,
            note="ATen CPU SDPA receiving the same FP32 causal ALiBi bias",
        ),
    ),
    ("group7/sliding_window_attention", "aten:source"): (
        SemanticTier(
            tier="default",
            implementation="aten:source",
            device_kinds=("cpu",),
            scoreboard_primary=True,
            note="Author causal sliding-window exp2(approximate=True) and FP16 P rounding",
        ),
    ),
    ("group7/sliding_window_attention", "aten:cpu"): (
        SemanticTier(
            tier="sdpa",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            scoreboard_primary=True,
            note="ATen CPU SDPA with causal sliding-window mask",
        ),
    ),
    ("corpus/triton/flash_attention_backward", "aten:cpu"): (
        SemanticTier(
            tier="default",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            scoreboard_primary=True,
            note="Tile-wise base-2 LSE backward matching authored P/dS FP16 rounding and post-accumulation scale",
        ),
    ),
    ("corpus/triton/flash_attention_backward", "aten:sdpa"): (
        SemanticTier(
            tier="sdpa",
            implementation="aten:sdpa",
            device_kinds=("cpu",),
            compiler_options={"reference_numerics": "aten_cpu_sdpa"},
            scoreboard_primary=True,
            note="ATen _scaled_dot_product_flash_attention_for_cpu_backward with natural-log LSE (per-block scaled fused backward)",
        ),
    ),
    ("program/batched_gemm", "aten:cpu"): (
        SemanticTier(
            tier="default",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            case="author",
            scoreboard_primary=True,
            note="FP32-widened batched GEMM preserving strict IEEE subnormals",
        ),
        SemanticTier(
            tier="subnormal_ftz",
            implementation="aten:cpu",
            device_kinds=("cpu", "cuda", "mlu"),
            case="subnormal_ftz",
            compiler_options={"variant": "batched_gemm_subnormal_ftz"},
            scoreboard_primary=True,
            note="Native BF16 AMX batched GEMM under explicit allow_subnormal_ftz variant",
        ),
    ),
    ("group7/retention_recurrence", "torch"): (
        SemanticTier(
            tier="parallel_decay",
            implementation="torch",
            device_kinds=("cpu", "cuda", "mlu"),
            scoreboard_primary=False,
            note="Parallel decay-matrix expansion; violates author I.ordered step-by-step FP32 state overflow",
        ),
    ),
    ("group7/retention_recurrence", "aten:cpu"): (
        SemanticTier(
            tier="parallel_decay",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            scoreboard_primary=False,
            note="Parallel decay-matrix expansion; violates author I.ordered step-by-step FP32 state overflow",
        ),
    ),
    ("group7/attention_unscaled_max", "torch"): (
        SemanticTier(
            tier="sdpa",
            implementation="torch",
            device_kinds=("cpu",),
            compiler_options={
                "variant": "attention_unscaled_max_approximate_exp",
                "reference_numerics": "aten_cpu_sdpa",
            },
            scoreboard_primary=True,
            note="PyTorch CPU SDPA under explicit approximate weight exp variant",
        ),
    ),
    ("program/layer_norm", "torch"): (
        SemanticTier(
            tier="welford",
            implementation="torch",
            device_kinds=("cpu", "cuda", "mlu"),
            scoreboard_primary=False,
            note="Centered Welford variance; author program explicitly specifies raw moments E[x^2]-E[x]^2",
        ),
    ),
    ("program/layer_norm", "aten:cpu"): (
        SemanticTier(
            tier="welford",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            scoreboard_primary=False,
            note="Centered Welford variance; author program explicitly specifies raw moments E[x^2]-E[x]^2",
        ),
    ),
    ("program/softmax", "torch"): (
        SemanticTier(
            tier="approximate_div",
            implementation="torch",
            device_kinds=("mlu",),
            compiler_options={"variant": "softmax_approximate_div"},
            scoreboard_primary=True,
            note="torch_mlu softmax dispatches to CNNL cnnlSoftmaxForward_v2 (measured max error 2.72 ULP, non-RN)",
        ),
    ),
    ("program/softmax", "aten:source"): (
        SemanticTier(
            tier="default",
            implementation="aten:source",
            device_kinds=("mlu",),
            scoreboard_primary=True,
            note="Explicit FP32 exp and strict RN division composition matching author contract on MLU",
        ),
    ),
    ("softmax", "aten:source"): (
        SemanticTier(
            tier="default",
            implementation="aten:source",
            device_kinds=("mlu",),
            scoreboard_primary=True,
            note="Explicit FP32 exp and strict RN division composition matching author contract on MLU",
        ),
    ),
}


def _tiers(tag: str, impl: str) -> tuple[SemanticTier, ...]:
    return _SEMANTIC_TIERS_BY_TAG.get((tag, impl), ())


PROVIDER = ReferenceProvider(
    name="torch_aten",
    description="PyTorch eager, libtorch/ATen native, and SDPA reference implementations.",
    category="eager",
    implementation_descriptions={
        "torch": "Independent PyTorch implementation.",
        "aten:cpu": "Native libtorch/ATen CPU operations; outputs bound in advance and timed without Python submission.",
        "aten:source": "ATen composition at the author rounding points.",
        "aten:accelerator": "ATen composition on the target accelerator.",
        "aten:sdpa": "ATen native CPU Flash Attention SDPA backward kernel.",
        "aten:grouped_conv": "ATen CPU grouped 1D convolution composition.",
    },
    claims=(
        # Generic pure-PyTorch oracle capability tags for single-file domain workload additions
        ProviderClaim(
            tag="pytorch:oracle",
            implementation="torch",
            device_kinds=("cpu", "cuda", "mlu"),
            prepare=partial(prepare_oracle_pytorch, "torch"),
        ),
        ProviderClaim(
            tag="pytorch:oracle",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            prepare=partial(prepare_oracle_pytorch, "aten:cpu"),
        ),
        # Domain workloads (group7/*)
        *(
            group7_claim(
                name,
                "torch",
                ("cpu", "cuda") if name == "triangular_solve" else ("cpu", "cuda", "mlu"),
                semantic_tiers=_tiers("group7/" + name, "torch"),
            )
            for name in _ALL_GROUP7
        ),
        *(
            group7_claim(
                name,
                "aten:cpu",
                ("cpu",),
                semantic_tiers=_tiers("group7/" + name, "aten:cpu"),
            )
            for name in _ALL_GROUP7
        ),
        # Installed author programs (program/*)
        *(
            program_claim(
                name,
                "torch",
                ("cpu", "cuda") if name == "cholesky" else ("cpu", "cuda", "mlu"),
                desc,
                semantic_tiers=_tiers("program/" + name, "torch"),
            )
            for name, desc in _PROGRAM_TORCH
        ),
        *(
            program_claim(
                name,
                "aten:cpu",
                ("cpu",),
                _PROGRAM_ATEN_CPU_OVERRIDES.get(name, f"Native libtorch/ATen CPU {name}"),
                semantic_tiers=_tiers("program/" + name, "aten:cpu"),
            )
            for name in _PROGRAM_ATEN_CPU
        ),
        *(
            program_claim(
                name,
                "aten:source",
                ("cpu", "cuda", "mlu"),
                "ATen composition at the author rounding points",
                semantic_tiers=_tiers("program/" + name, "aten:source"),
            )
            for name in _PROGRAM_ATEN_SOURCE
        ),
        # Standalone elementwise / normalization workloads
        ProviderClaim(
            tag="softmax",
            implementation="torch",
            device_kinds=("cpu", "cuda"),
            prepare=partial(_prepare_elementwise_torch, "softmax"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="torch",
            device_kinds=("cpu", "cuda"),
            prepare=partial(_prepare_elementwise_torch, "relu"),
        ),
        ProviderClaim(
            tag="weighted_rms_norm",
            implementation="torch",
            device_kinds=("cpu", "cuda", "mlu"),
            prepare=_prepare_weighted_rms_torch,
        ),
        # Advanced workloads
        *(
            ProviderClaim(
                tag="advanced/" + name,
                implementation="torch",
                device_kinds=("cpu",),
                prepare=partial(_prepare_advanced_torch, name),
            )
            for name in _ADVANCED_NAMES
        ),
        # ATen source-rounding compositions
        *(
            ProviderClaim(
                tag=tag,
                implementation="aten:source",
                device_kinds=("cpu", "cuda", "mlu"),
                prepare=partial(_prepare_aten_row, tag, "source"),
                semantic_tiers=_tiers(tag, "aten:source"),
            )
            for tag in _ATEN_ROW_SOURCE_TAGS
        ),
        # ATen dual CPU / accelerator catalog rows
        *(
            ProviderClaim(
                tag=tag,
                implementation="aten:cpu",
                device_kinds=("cpu",),
                prepare=partial(_prepare_aten_row, tag, "cpu"),
                semantic_tiers=_tiers(tag, "aten:cpu"),
            )
            for tag in _ATEN_ROW_DUAL_TAGS
        ),
        *(
            ProviderClaim(
                tag=tag,
                implementation="aten:accelerator",
                device_kinds=("cuda", "mlu"),
                prepare=partial(_prepare_aten_row, tag, "accelerator"),
            )
            for tag in (*_ATEN_ROW_DUAL_TAGS, "corpus/mojo/qkv_projection")
        ),
        # ATen SDPA backward on flash_attention_backward (absorbed from 4eeafb8)
        ProviderClaim(
            tag="corpus/triton/flash_attention_backward",
            implementation="aten:sdpa",
            device_kinds=("cpu",),
            prepare=_prepare_flash_cpu_backward,
            semantic_tiers=_tiers("corpus/triton/flash_attention_backward", "aten:sdpa"),
            category="library",
        ),
        # Native libtorch/ATen CPU & accelerator bindings on migrated domain workloads
        ProviderClaim(
            tag="corpus/mojo/qkv_projection",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            prepare=partial(_prepare_aten_native_corpus, "qkv_projection"),
            description="Native ATen CPU operations on original inputs, including required preparation",
        ),
        ProviderClaim(
            tag="corpus/mojo/layer_norm_backward",
            implementation="aten:cpu",
            device_kinds=("cpu",),
            prepare=_prepare_layer_norm_backward_cpu,
        ),
        ProviderClaim(
            tag="corpus/mojo/layer_norm_backward",
            implementation="aten:accelerator",
            device_kinds=("cuda", "mlu"),
            prepare=_prepare_layer_norm_backward_device,
        ),
        *(
            ProviderClaim(
                tag=tag,
                implementation="torch",
                device_kinds=("cpu", "cuda", "mlu"),
                prepare=partial(_prepare_aten_row, tag, "source"),
            )
            for tag in (
                "corpus/triton/flaggems_histogram",
                "corpus/mojo/qkv_projection",
                "corpus/mojo/rotary_embedding_equivalent_index",
                "corpus/mojo/selective_state_scan",
            )
        ),
    ),
)
