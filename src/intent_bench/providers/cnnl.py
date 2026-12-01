"""Cambricon CNNL / torch_mlu reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier, cnrt_timer

from ..model import EnvironmentUnavailable, PreparedCall
from ._common import program_claim

_MLU_NAMES = ("relu", "gelu", "softmax", "matmul", "layer_norm")

_SOFTMAX_NOTE = (
    "CNNL cnnlSoftmaxForward_v2 is non-RN (measured max error 2.72 ULP); "
    "paired with explicit fastmath<arcp,afn> normalization division (u10 exp, IEEE subnormals)"
)

_PROGRAM_SOFTMAX_TIERS = (
    SemanticTier(
        tier="approximate_div",
        implementation="cnnl",
        device_kinds=("mlu",),
        compiler_options={"variant": "softmax_approximate_div"},
        scoreboard_primary=True,
        note=_SOFTMAX_NOTE,
    ),
)

_ROW_SOFTMAX_TIERS = (
    SemanticTier(
        tier="approximate_div",
        implementation="cnnl",
        device_kinds=("mlu",),
        compiler_options={
            "variant": "softmax_approximate_div",
            "variant_f32": "softmax_f32_approximate_div",
        },
        scoreboard_primary=True,
        note=_SOFTMAX_NOTE,
    ),
)


def _prepare_row_cnnl(name: str, case, inputs, env):
    if not env.device.startswith("mlu"):
        raise EnvironmentUnavailable("cnnl requires a local MLU")
    import numpy as np
    import torch
    import torch_mlu  # noqa: F401
    from ..implementations.cnnl_rows import RowOperator

    stream = torch.mlu.current_stream(env.device)
    args = tuple(
        torch.from_numpy(v).to(env.device) if isinstance(v, np.ndarray) else v
        for v in inputs
    )
    operation = RowOperator(name, args, stream)
    metadata = {"cold_compile": dict(candidate_count=0, rows=[], library=operation.api)}
    return PreparedCall(
        operation.launch,
        lambda: operation.out.detach().cpu().numpy(),
        close=operation.close,
        synchronize=stream.synchronize,
        native_measure=lambda s: cnrt_timer(operation.launch, stream, s),
        timing="cnrt_notifier",
        device=env.device,
        metadata=metadata,
    )


def _prepare_mlu_native(name: str, case, arrays, env):
    from ..implementations.native_libraries import cnnl

    return cnnl(name, case, arrays, env)


PROVIDER = ReferenceProvider(
    name="cnnl",
    description="Cambricon CNNL native MLU operator library.",
    implementation_descriptions={"cnnl": "Native CNNL implementation on MLU."},
    claims=(
        program_claim("relu", "cnnl", ("mlu",), "CNNL ReLU"),
        program_claim(
            "softmax",
            "cnnl",
            ("mlu",),
            "CNNL softmax",
            semantic_tiers=_PROGRAM_SOFTMAX_TIERS,
        ),
        program_claim("gemm", "cnnl", ("mlu",), "CNNL matmul"),
        ProviderClaim(
            tag="softmax",
            implementation="cnnl",
            device_kinds=("mlu",),
            prepare=partial(_prepare_row_cnnl, "softmax"),
            semantic_tiers=_ROW_SOFTMAX_TIERS,
        ),
        ProviderClaim(
            tag="weighted_rms_norm",
            implementation="cnnl",
            device_kinds=("mlu",),
            prepare=partial(_prepare_row_cnnl, "weighted_rms_norm"),
        ),
        *(
            ProviderClaim(
                tag="mlu/" + name,
                implementation="cnnl",
                device_kinds=("mlu",),
                prepare=partial(_prepare_mlu_native, name),
            )
            for name in _MLU_NAMES
        ),
    ),
)
