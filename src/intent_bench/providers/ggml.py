"""GGML native CPU reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier, attach_device_call

from ._common import program_claim

_RVV_NAMES = ("gemm", "q4_projection", "rms_norm", "q4_dot", "q8_quantize")


def _prepare_row_ggml(name: str, case, args, env):
    if env.device != "cpu":
        raise ValueError("row CPU implementation requires a CPU environment")
    from ..implementations.native_libraries import ggml

    return ggml(name, case, args, env)


def _prepare_group7_ggml(name: str, case, data, env):
    import torch
    from ..exits import resolve_backend_device
    from ..implementations.native_libraries import ggml

    resolve_backend_device(env, "ggml", tags=("group7/" + name,))
    if name == "q6k_gemv":
        records, x = data
        g, blk = x.shape
        packed = ggml(
            "q6_projection_packed",
            case,
            (records.numpy(), x.numpy().reshape(1, g * blk)),
            env,
        )
        orig_result = packed.result
        packed.result = lambda: torch.from_numpy(orig_result()).reshape(-1)
        return attach_device_call(packed)
    if name == "layer_norm_welford":
        x, gain, offset, eps = data
        return attach_device_call(
            ggml(
                "layer_norm",
                None,
                (
                    x.numpy(),
                    gain.numpy(),
                    offset.numpy(),
                    1.0 / x.shape[-1],
                    float(eps),
                ),
                env,
            )
        )
    raise KeyError(name)


def _prepare_rvv_ggml(name: str, case, data, env):
    from ..implementations.native_libraries import ggml

    operation = name + "_packed" if name in {"q4_dot", "q4_projection"} else name
    return ggml(operation, case, data, env, reference=False)


PROVIDER = ReferenceProvider(
    name="ggml",
    description="GGML native C/SIMD CPU reference implementations.",
    implementation_descriptions={"ggml": "Independent GGML implementation."},
    claims=(
        program_claim("relu", "ggml", ("cpu",), "GGML ReLU with native FP16 input and output conversions"),
        program_claim("softmax", "ggml", ("cpu",), "GGML native softmax with FP16 input and output conversion"),
        program_claim("transpose", "ggml", ("cpu",), "GGML materialized transposed view"),
        program_claim(
            "layer_norm",
            "ggml",
            ("cpu",),
            "GGML norm with FP32 gain and bias",
            semantic_tiers=(
                SemanticTier(
                    tier="welford",
                    implementation="ggml",
                    device_kinds=("cpu",),
                    scoreboard_primary=False,
                    note="Centered variance; author program explicitly specifies raw moments E[x^2]-E[x]^2",
                ),
            ),
        ),
        program_claim(
            "gated_delta",
            "ggml",
            ("cpu",),
            "GGML native recurrent gated delta, including BF16 conversions, grouped heads and final state",
        ),
        program_claim(
            "q4_projection",
            "ggml",
            ("cpu",),
            "GGML Q4_K projection using original packed weights; activation quantization inside call",
        ),
        ProviderClaim(
            tag="softmax",
            implementation="ggml",
            device_kinds=("cpu",),
            prepare=partial(_prepare_row_ggml, "softmax"),
        ),
        ProviderClaim(
            tag="weighted_rms_norm",
            implementation="ggml",
            device_kinds=("cpu",),
            prepare=partial(_prepare_row_ggml, "weighted_rms_norm"),
        ),
        ProviderClaim(
            tag="group7/q6k_gemv",
            implementation="ggml",
            device_kinds=("cpu",),
            prepare=partial(_prepare_group7_ggml, "q6k_gemv"),
        ),
        ProviderClaim(
            tag="group7/layer_norm_welford",
            implementation="ggml",
            device_kinds=("cpu",),
            prepare=partial(_prepare_group7_ggml, "layer_norm_welford"),
        ),
        *(
            ProviderClaim(
                tag="rvv/" + name,
                implementation="ggml",
                device_kinds=("cpu",),
                prepare=partial(_prepare_rvv_ggml, name),
            )
            for name in _RVV_NAMES
        ),
    ),
)
