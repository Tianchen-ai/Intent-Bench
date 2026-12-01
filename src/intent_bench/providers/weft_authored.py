"""Authored Triton-Weft CPU / RVV reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider

_WEFT_KERNELS = ("q4_k_projection",)


def _prepare_weft(kernel: str, case, args, env):
    from ..workloads.weft import prepare_weft_source

    return prepare_weft_source(kernel, args, env)


PROVIDER = ReferenceProvider(
    name="weft_authored",
    description="Authored Triton-Weft CPU / RVV source baselines.",
    implementation_descriptions={"weft": "Authored Weft source implementation."},
    claims=tuple(
        ProviderClaim(
            tag="corpus/weft/" + kernel,
            implementation="weft",
            device_kinds=("cpu",),
            prepare=partial(_prepare_weft, kernel),
        )
        for kernel in _WEFT_KERNELS
    ),
)
