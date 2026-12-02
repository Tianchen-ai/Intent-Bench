"""PyTorch Inductor and AOTInductor reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier

from ..references import aten_rows
from ..workloads.programs import PROGRAM_NAMES
from ._common import (
    group7_claim,
    prepare_aten_row_inductor,
    prepare_oracle_pytorch,
    program_claim,
)
from .torch_aten import _ALL_GROUP7

# Group7 workloads compiled directly from vectorized PyTorch SDPA / ATen compositions.
_INDUCTOR_GROUP7 = _ALL_GROUP7

_INDUCTOR_ATEN_ROWS = tuple(
    tag
    for tag in (*aten_rows.ROW_FUNCTIONS.keys(), "cpu/histogram")
    if not tag.startswith("group7/")
)

_UNSCALED_TIERS = (
    SemanticTier(
        tier="default",
        implementation="inductor",
        device_kinds=("cpu",),
        scoreboard_primary=True,
        note="TorchInductor SDPA on CPU; eligibility determined by numerical verification",
    ),
    SemanticTier(
        tier="sdpa",
        implementation="inductor",
        device_kinds=("cpu",),
        compiler_options={
            "variant": "attention_unscaled_max_approximate_exp",
            "reference_numerics": "aten_cpu_sdpa",
        },
        scoreboard_primary=True,
        note="TorchInductor SDPA under explicit approximate weight exp variant on CPU",
    ),
)

PROVIDER = ReferenceProvider(
    name="inductor",
    description="PyTorch TorchInductor and native AOTInductor reference provider.",
    category="compiled",
    implementation_descriptions={
        "inductor": "PyTorch TorchInductor compiled reference.",
        "inductor:cpu": "PyTorch AOTInductor CPU kernel; native package execution with prebound output.",
    },
    claims=(
        ProviderClaim(
            tag="inductor:oracle",
            implementation="inductor",
            device_kinds=("cpu", "cuda", "mlu"),
            prepare=partial(prepare_oracle_pytorch, "inductor"),
        ),
        *(
            group7_claim(
                name,
                "inductor",
                ("cpu", "cuda", "mlu"),
                semantic_tiers=_UNSCALED_TIERS if name == "attention_unscaled_max" else (),
            )
            for name in _INDUCTOR_GROUP7
        ),
        *(
            program_claim(
                name,
                "inductor",
                ("cpu", "cuda", "mlu"),
                f"PyTorch TorchInductor compiled {name}",
            )
            for name in PROGRAM_NAMES
        ),
        *(
            ProviderClaim(
                tag=tag,
                implementation="inductor",
                device_kinds=("cpu", "cuda", "mlu"),
                prepare=partial(prepare_aten_row_inductor, tag),
                description=f"PyTorch TorchInductor compiled {tag}",
            )
            for tag in _INDUCTOR_ATEN_ROWS
        ),
        program_claim(
            "dropout",
            "inductor:cpu",
            ("cpu",),
            "Native AOTInductor fused xorshift dropout with the same RNG and FP16 rounding",
        ),
    ),
)
