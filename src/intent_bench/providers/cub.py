"""NVIDIA CUB CUDA device primitives reference provider."""

from __future__ import annotations

from compilerinfra_bench import ProviderClaim, ReferenceProvider

from ..exits import resolve_backend_device
from ._common import program_claim


def _prepare_flaggems_histogram_cub(case, data, env):
    from ..implementations.cub import histogram
    from ..workloads._domain_common import transfer_tensors

    device = resolve_backend_device(env, "cub", tags=("corpus/triton/flaggems_histogram",))
    (samples,) = transfer_tensors(data, device)
    return histogram(samples, env)


PROVIDER = ReferenceProvider(
    name="cub",
    description="NVIDIA CUB C++ device primitives.",
    implementation_descriptions={
        "cub": "NVIDIA CUB device primitives, compiled for the executing GPU.",
    },
    claims=(
        program_claim(
            "histogram",
            "cub",
            ("cuda",),
            "NVIDIA CUB DeviceHistogram, including initialization and merge",
        ),
        ProviderClaim(
            tag="corpus/triton/flaggems_histogram",
            implementation="cub",
            device_kinds=("cuda",),
            prepare=_prepare_flaggems_histogram_cub,
            description="NVIDIA CUB DeviceHistogram on FP32 sample keys",
        ),
    ),
)
