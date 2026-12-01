"""Modular Mojo / MAX native CPU reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider

from ._common import program_claim

_CPU_MOJO_NAMES = (
    "relu",
    "swiglu",
    "transpose",
    "embedding",
    "jagged_mean",
    "prefix_sum",
    "csr_spmv",
    "histogram",
    "adamw",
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


def _prepare_cpu_mojo(name: str, case, x, env):
    from ..implementations.mojo import prepare

    return prepare(name, case, x, env)


def _prepare_advanced_mojo(name: str, case, args, env):
    from ..implementations.advanced_mojo import prepare

    call = prepare(name, args, env)
    if name == "mamba3_siso_forward":
        original = call.result
        call.result = lambda: (original(), tuple(args[-5:]))
    return call


def _prepare_corpus_advanced_mojo(kernel: str, case, data, env):
    from ..implementations.advanced_mojo import prepare

    call = prepare(kernel, data.arguments, env)
    mutable = getattr(data, "mutable_positions", ())
    if mutable:
        original = call.result
        call.result = lambda: (original(), tuple(data.arguments[i] for i in mutable))
    return call


PROVIDER = ReferenceProvider(
    name="mojo_max",
    description="Modular Mojo and MAX native CPU reference implementations.",
    implementation_descriptions={"mojo": "Native Mojo implementation."},
    claims=(
        program_claim("layer_norm", "mojo", ("cpu",), "MAX rowwise LayerNorm moments"),
        program_claim(
            "rope",
            "mojo",
            ("cpu",),
            "MAX native split-half RoPE for Q/K, including phase interleaving",
        ),
        *(
            ProviderClaim(
                tag="cpu/" + name,
                implementation="mojo",
                device_kinds=("cpu",),
                prepare=partial(_prepare_cpu_mojo, name),
            )
            for name in _CPU_MOJO_NAMES
        ),
        *(
            ProviderClaim(
                tag="advanced/" + name,
                implementation="mojo",
                device_kinds=("cpu",),
                prepare=partial(_prepare_advanced_mojo, name),
            )
            for name in _ADVANCED_NAMES
        ),
    ),
)
