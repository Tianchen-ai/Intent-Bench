"""NumPy / OpenBLAS CPU reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, attach_device_call

from ..model import PreparedCall

_CPU_NAMES = (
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


def _prepare_elementwise(name: str, case, inputs, env):
    from ..workloads.elementwise import _numpy

    (x,) = inputs
    state = {}

    def run():
        state["output"] = _numpy(name, x)

    return attach_device_call(
        PreparedCall(run, lambda: state["output"], device="cpu", scopes=("prepared_call", "host_call"))
    )


def _prepare_cpu(name: str, case, x, env):
    from ..workloads.cpu import reference

    state = {}

    def run():
        state["output"] = reference(name, case, x)

    return attach_device_call(PreparedCall(run, lambda: state["output"], device="cpu"))


PROVIDER = ReferenceProvider(
    name="numpy_openblas",
    description="Independent NumPy / OpenBLAS CPU reference implementations.",
    category="eager",
    implementation_descriptions={"numpy": "Independent NumPy implementation."},
    claims=(
        ProviderClaim(
            tag="softmax",
            implementation="numpy",
            device_kinds=("cpu",),
            prepare=partial(_prepare_elementwise, "softmax"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="numpy",
            device_kinds=("cpu",),
            prepare=partial(_prepare_elementwise, "relu"),
        ),
        *(
            ProviderClaim(
                tag="cpu/" + name,
                implementation="numpy",
                device_kinds=("cpu",),
                prepare=partial(_prepare_cpu, name),
            )
            for name in _CPU_NAMES
        ),
    ),
)
