"""Cambricon MLU generation capability inspection and hardware-skip classification.

On Cambricon MLU370 (`mtp_372` / `ARCH=372`), hardware ISA 3.7.2, CNNL, and `torch_mlu`
have four exact capability boundaries relative to MLU500 (`mtp_592`+) and CUDA/x86:
1. `mtp_372_bf16_non_matmul_unsupported`: CNNL supports `bfloat16` only in `MatMul` /
   `BatchMatMul` (with FP32 accumulation); `bfloat16` cast (`bf16 <-> f32`), elementwise,
   normalization, softmax, attention, scan, and TorchInductor BF16 codegen require MLU500+.
2. `mtp_372_fp8_unsupported`: ISA 3.7.2, `cnnlDataType_t`, and `torch_mlu` lack FP8
   (`float8_e4m3fn` / `float8_e5m2`) support.
3. `mtp_372_int8_int32_gemm_unsupported`: `torch_mlu` `aten::_int_mm` falls back to CPU
   (`MLUFallback.cpp`), and CNNL `cnnlMatMul_v2` / `cnnlQuantizeMatMul` only emit `half` /
   `float` off-chip without `int32` output.
4. `mtp_372_linalg_no_device_kernel`: `torch_mlu` falls back to CPU for
   `linalg_solve_triangular` and `linalg_cholesky_ex` (`MLUFallback.cpp`), and
   `libcnnl` / `libcnnl_extra` / `libmluops` lack device `trsm` / `potrf` kernels.

All checks in this module keep optional SDK imports (`torch`, `torch_mlu`) strictly lazy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .model import EnvironmentUnavailable


@dataclass(frozen=True)
class MLUCapabilityGap:
    reason: str
    detail: str

    def as_error(self) -> EnvironmentUnavailable:
        err = EnvironmentUnavailable(f"[{self.reason}] {self.detail}")
        err.capability_reason = self.reason  # type: ignore[attr-defined]
        err.capability_detail = self.detail  # type: ignore[attr-defined]
        return err


GAP_BF16_NON_MATMUL = MLUCapabilityGap(
    reason="mtp_372_bf16_non_matmul_unsupported",
    detail=(
        "MLU370 (mtp_372 / ARCH=372) CNNL supports BF16 only in MatMul/BatchMatMul; "
        "BF16 cast, elementwise, normalization, softmax, attention, scan, and Inductor "
        "BF16 compilation require MLU500+ (mtp_592+); FP32 substitution alters contract precision"
    ),
)

GAP_FP8_UNSUPPORTED = MLUCapabilityGap(
    reason="mtp_372_fp8_unsupported",
    detail=(
        "MLU370 (mtp_372, ISA 3.7.2), CNNL (cnnlDataType_t), and torch_mlu lack FP8 E4M3 "
        "(float8_e4m3fn) support; different-precision substitution is excluded from same-semantics comparison"
    ),
)

GAP_INT8_INT32_GEMM = MLUCapabilityGap(
    reason="mtp_372_int8_int32_gemm_unsupported",
    detail=(
        "torch_mlu aten::_int_mm falls back to CPU (MLUFallback.cpp:50), and CNNL "
        "cnnlMatMul_v2/cnnlQuantizeMatMul only support half/float off-chip output without "
        "INT32 output (cnnl.h:18579,19283); CPU fallback and different-precision substitution are rejected"
    ),
)

GAP_LINALG_NO_DEVICE_KERNEL = MLUCapabilityGap(
    reason="mtp_372_linalg_no_device_kernel",
    detail=(
        "torch_mlu falls back to CPU for solve_triangular and cholesky_ex (MLUFallback.cpp:50), "
        "and libcnnl/libcnnl_extra/libmluops provide no device trsm/potrf implementation; "
        "CPU fallback disguised as accelerator execution is rejected"
    ),
)

# Workloads whose eager MLU reference uses exclusively native BF16 MatMul/BatchMatMul
# plus integer-reinterpreted gather/scatter (zero non-MatMul BF16 CNNL kernels).
_MTP372_NATIVE_BF16_EAGER_WORKLOADS: frozenset[tuple[str, str]] = frozenset(
    {
        ("program/batched_gemm", "torch"),
        ("batched_gemm", "torch"),
        ("corpus/triton/moe_expert_projection", "aten:accelerator"),
        ("corpus/triton/moe_expert_projection", "cnnl"),
    }
)


def _normalize_arch_token(raw: str) -> str | None:
    token = raw.strip().lower()
    if not token:
        return None
    if "370" in token or "372" in token:
        return "mtp_372"
    if any(k in token for k in ("590", "592", "580", "560", "mlu5")):
        return "mtp_592"
    return None


def detect_mlu_arch(device: str, env: Any = None) -> str | None:
    """Return canonical MLU architecture tag (e.g. `'mtp_372'`, `'mtp_592'`) or `None` if not MLU."""
    dev = (device or "").strip().lower()
    env_dev = (getattr(env, "device", "") or "").strip().lower() if env is not None else ""
    env_name = (getattr(env, "name", "") or "").strip().lower() if env is not None else ""

    if not dev.startswith("mlu") and not env_dev.startswith("mlu") and "mlu" not in env_name:
        return None

    options = getattr(env, "options", None) if env is not None else None
    if isinstance(options, dict) and options.get("mlu_arch"):
        parsed = _normalize_arch_token(str(options["mlu_arch"]))
        if parsed is not None:
            return parsed

    for candidate in (dev, env_dev, env_name):
        parsed = _normalize_arch_token(candidate)
        if parsed is not None:
            return parsed

    try:
        import torch
        import torch_mlu  # noqa: F401

        if hasattr(torch, "mlu") and torch.mlu.is_available():
            idx = 0
            if ":" in dev:
                tail = dev.split(":", 1)[1]
                if tail.isdigit():
                    idx = int(tail)
            name = str(torch.mlu.get_device_name(idx))
            parsed = _normalize_arch_token(name)
            if parsed is not None:
                return parsed
            if hasattr(torch.mlu, "get_device_capability"):
                cap = torch.mlu.get_device_capability(idx)
                if isinstance(cap, tuple) and len(cap) >= 2:
                    if cap[0] == 3:
                        return "mtp_372"
                    if cap[0] >= 5:
                        return "mtp_592"
    except Exception:
        pass

    return None


def _iter_leaves(values: Any) -> Iterable[Any]:
    if isinstance(values, dict):
        for v in values.values():
            yield from _iter_leaves(v)
    elif isinstance(values, (tuple, list)):
        for v in values:
            yield from _iter_leaves(v)
    elif hasattr(values, "arguments"):
        yield from _iter_leaves(getattr(values, "arguments"))
    else:
        yield values


def _extract_input_dtypes(inputs: Any, case: Any = None) -> set[str]:
    def dtype_name(dtype: Any) -> str:
        name = str(dtype).lower().removeprefix("torch.")
        if name in {"bf16", "bfloat16"}:
            return "bf16"
        if "e4m3" in name or "e5m2" in name:
            return "fp8"
        return name

    bound = {dtype_name(v.dtype) for v in _iter_leaves(inputs)
             if getattr(v, "dtype", None) is not None}
    if bound:
        return bound
    declared = getattr(case, "parameters", {}).get("dtype")
    if declared:
        return {dtype_name(declared)}
    name = str(getattr(case, "name", "")).lower()
    if "~dtype-" in name:
        return {dtype_name(name.split("~dtype-", 1)[1])}
    if "bf16" in name or "bfloat16" in name:
        return {"bf16"}
    if "fp8" in name or "e4m3" in name:
        return {"fp8"}
    return set()


def _has_privateuse1_kernel(op_name: str) -> bool | None:
    """Return True/False if `torch._C` reports PrivateUse1 registration, or None if unavailable."""
    try:
        import torch

        fn = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
        if fn is None:
            return None
        return bool(fn(op_name, "PrivateUse1"))
    except Exception:
        return None


def classify_mlu_reference_gap(
    workload: str,
    *,
    implementation: str,
    device: str,
    env: Any = None,
    inputs: Any = None,
    case: Any = None,
) -> MLUCapabilityGap | None:
    """Return an `MLUCapabilityGap` if `(workload, implementation)` lacks native MLU support."""
    dev = (device or "").strip().lower()
    env_dev = (getattr(env, "device", "") or "").strip().lower() if env is not None else ""
    if not dev.startswith("mlu") and not env_dev.startswith("mlu"):
        return None

    w = workload.strip()
    short = w.removeprefix("program/").removeprefix("group7/")
    arch = detect_mlu_arch(device, env)

    # 1. Triangular solve & Cholesky: reject silent CPU fallback on MLU when PrivateUse1 lacks
    #    device trsm/potrf kernels or on mtp_372 where CNNL/MLUOps lack them.
    if short in ("triangular_solve", "cholesky"):
        op_schema = (
            "aten::linalg_solve_triangular.out"
            if short == "triangular_solve"
            else "aten::linalg_cholesky_ex.L"
        )
        has_dev = _has_privateuse1_kernel(op_schema)
        if arch == "mtp_372" or has_dev is False:
            return GAP_LINALG_NO_DEVICE_KERNEL

    # 2. INT8 -> INT32 GEMM: reject silent CPU fallback in aten::_int_mm and missing INT32 CNNL output.
    if short == "int8_gemm":
        has_dev = _has_privateuse1_kernel("aten::_int_mm.out")
        if arch == "mtp_372" or has_dev is False:
            return GAP_INT8_INT32_GEMM

    # 3. Generation-specific mtp_372 (MLU370) ISA / CNNL dtype boundaries (FP8 & non-MatMul BF16).
    if arch == "mtp_372":
        dtypes = _extract_input_dtypes(inputs, case)
        if short == "fp8_gemm" or "fp8" in dtypes:
            return GAP_FP8_UNSUPPORTED
        default_bf16 = short in {
            "attention", "gated_delta", "mamba_chunk_state", "swiglu", "rms_norm_backward",
        }
        if "bf16" in dtypes or (not dtypes and default_bf16):
            if (w, implementation) not in _MTP372_NATIVE_BF16_EAGER_WORKLOADS and (
                f"program/{short}",
                implementation,
            ) not in _MTP372_NATIVE_BF16_EAGER_WORKLOADS:
                return GAP_BF16_NON_MATMUL

    return None


def check_mlu_reference_capability(
    workload: str,
    *,
    implementation: str,
    device: str,
    env: Any = None,
    inputs: Any = None,
    case: Any = None,
) -> None:
    """Raise `EnvironmentUnavailable` with structured `mtp_372` capability reason when unsupported."""
    gap = classify_mlu_reference_gap(
        workload,
        implementation=implementation,
        device=device,
        env=env,
        inputs=inputs,
        case=case,
    )
    if gap is not None:
        raise gap.as_error()


# Scoreboard unpaired capability lookup for MLU370 (`mtp_372`) when all candidate providers
# legitimately skip due to hardware/CNNL generation limits.
_MTP372_UNPAIRED_BF16_WORKLOADS: frozenset[str] = frozenset(
    {
        "corpus/cutile/grouped_flash_decode",
        "corpus/mojo/dropout_residual_rms_norm",
        "corpus/mojo/layer_norm_backward",
        "corpus/triton/fused_add_rms_norm",
        "group7/alibi_attention",
        "group7/attention_unscaled_max",
        "group7/cross_entropy",
        "group7/qk_norm_rope",
        "group7/retention_recurrence",
        "program/attention",
        "program/gated_delta",
        "program/mamba_chunk_state",
        "program/swiglu",
        "rms_norm_backward",
    }
)


def infer_unpaired_capability_reason(
    *, device: str, workload: str, case: str = ""
) -> tuple[str, str] | None:
    """Return `(reason, detail)` for hardware-unsupported unpaired MLU370 rows, or `None` if supported."""
    arch = _normalize_arch_token(device)
    if arch != "mtp_372":
        return None
    w = workload.strip()
    if w in ("corpus/triton/moe_expert_projection", "program/batched_gemm"):
        return None
    if w == "program/fp8_gemm" or "fp8" in case.lower():
        return (GAP_FP8_UNSUPPORTED.reason, GAP_FP8_UNSUPPORTED.detail)
    if w == "program/int8_gemm":
        return (GAP_INT8_INT32_GEMM.reason, GAP_INT8_INT32_GEMM.detail)
    if w in ("group7/triangular_solve", "program/cholesky"):
        return (GAP_LINALG_NO_DEVICE_KERNEL.reason, GAP_LINALG_NO_DEVICE_KERNEL.detail)
    dtype_variant = case.lower().partition("~dtype-")[2]
    if dtype_variant and dtype_variant not in {"bf16", "bfloat16"}:
        return None
    if dtype_variant or w in _MTP372_UNPAIRED_BF16_WORKLOADS or "bf16" in case.lower():
        return (GAP_BF16_NON_MATMUL.reason, GAP_BF16_NON_MATMUL.detail)
    return None
