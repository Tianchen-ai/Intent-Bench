"""Tests for MLU370 cast-free BF16 expert projection and mtp_372 capability classification."""

from __future__ import annotations

import ctypes as C
from pathlib import Path
import subprocess

from compilerinfra_bench import CandidateMeasurement, evaluate_outputs, promote_fp64, fp64_execution
import numpy as np
import pytest

from intent_bench.implementations.cnnl_rows import MoeExpertProjectionOperator
from intent_bench.mlu_capabilities import (
    GAP_BF16_NON_MATMUL,
    GAP_FP8_UNSUPPORTED,
    GAP_INT8_INT32_GEMM,
    GAP_LINALG_NO_DEVICE_KERNEL,
    classify_mlu_reference_gap,
    infer_unpaired_capability_reason,
)
from intent_bench.model import Case, Environment, EnvironmentUnavailable
from intent_bench.references.aten_rows import mlu_bf16_expert_projection
from intent_bench.loading import load_workload
from intent_bench.scoreboard import evaluate_scoreboard_row, scoreboard_candidates_for


def _make_zero_bf16_non_matmul_audit_mode(torch):
    from torch.utils._python_dispatch import TorchDispatchMode

    class _ZeroBF16NonMatmulAuditMode(TorchDispatchMode):
        """Verify no ATen op casts to/from bfloat16 or runs non-MatMul kernels on bfloat16."""

        ALLOWED_BF16_META_OPS = frozenset(
            {
                "aten.detach.default",
                "aten.view.default",
                "aten._unsafe_view.default",
                "aten.view.dtype",
                "aten.slice.Tensor",
                "aten.select.int",
                "aten.transpose.int",
                "aten.t.default",
                "aten.expand.default",
                "aten.as_strided.default",
                "aten.reshape.default",
                "aten.mm.out",
            }
        )

        def __init__(self):
            super().__init__()
            self.bf16_ops: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)

            def _has_bf16(obj) -> bool:
                if isinstance(obj, torch.Tensor):
                    return obj.dtype == torch.bfloat16
                if obj is torch.bfloat16:
                    return True
                if isinstance(obj, (tuple, list)):
                    return any(_has_bf16(v) for v in obj)
                if isinstance(obj, dict):
                    return any(_has_bf16(v) for v in obj.values())
                return False

            touches_bf16 = _has_bf16(args) or _has_bf16(kwargs)
            out = func(*args, **kwargs)
            touches_bf16 = touches_bf16 or _has_bf16(out)
            if touches_bf16:
                self.bf16_ops.append(op_name)
                assert op_name in self.ALLOWED_BF16_META_OPS, (
                    f"Forbidden BF16 op {op_name!r} on MLU370 (must use integer gather/scatter + native BF16 mm.out)"
                )
            return out

    return _ZeroBF16NonMatmulAuditMode()


@pytest.mark.parametrize(
    ("tokens", "hidden", "out_dim", "experts", "topk", "zero_expert"),
    [
        (32, 64, 128, 8, 2, False),
        (17, 65, 99, 5, 2, False),
        (16, 32, 64, 6, 2, True),
    ],
)
def test_mlu_bf16_expert_projection_numerical_parity_and_zero_bf16_casts(
    tokens: int,
    hidden: int,
    out_dim: int,
    experts: int,
    topk: int,
    zero_expert: bool,
):
    torch = pytest.importorskip("torch")
    from intent_bench.references.pytorch_cpu import routed_expert_projection_bf16

    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.standard_normal((tokens, hidden), dtype=np.float32)).to(torch.bfloat16)
    weights = torch.from_numpy(
        rng.standard_normal((experts, out_dim, hidden), dtype=np.float32) * 0.25
    ).to(torch.bfloat16)

    if zero_expert:
        # Leave expert 0 and expert (experts - 1) with zero routed tokens.
        active = max(1, experts - 2)
        ids = torch.stack(
            (
                1 + (torch.arange(tokens) % active),
                1 + ((torch.arange(tokens) + 1) % active),
            ),
            dim=1,
        ).to(torch.int32)
    else:
        ids = torch.stack(
            (
                torch.arange(tokens) % experts,
                (torch.arange(tokens) + 1) % experts,
            ),
            dim=1,
        ).to(torch.int32)
    flat = ids.flatten()
    routes = torch.argsort(flat, stable=True).to(torch.int32)
    offsets = torch.cat((flat.new_zeros(1), torch.bincount(flat, minlength=experts).cumsum(0))).int()

    with _make_zero_bf16_non_matmul_audit_mode(torch) as audit:
        actual = mlu_bf16_expert_projection(x, offsets, routes, weights)
    assert "aten.mm.out" in audit.bf16_ops

    expected = routed_expert_projection_bf16(x, offsets, routes, weights)
    promoted = promote_fp64((x, offsets, routes, weights), preserve_narrow_inputs=True)
    with fp64_execution():
        fp64_expected = routed_expert_projection_bf16(*promoted)

    verdict = evaluate_outputs(actual, expected, fp64_expected)
    assert verdict.passed, verdict.summary


def test_cnnl_moe_expert_projection_operator_compiles_and_matches_oracle(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from intent_bench.references.pytorch_cpu import routed_expert_projection_bf16

    cands = scoreboard_candidates_for("corpus/triton/moe_expert_projection", device_kind="mlu")
    impls = {c["implementation"] for c in cands}
    assert "cnnl" in impls
    assert "aten:accelerator" in impls

    inc = tmp_path / "include"
    inc.mkdir()
    (inc / "cnrt.h").write_text(
        """#pragma once
#include <stddef.h>
typedef void* cnrtQueue_t;
enum cnrtMemTransDir_t { CNRT_MEM_TRANS_DIR_HOST2DEV = 0 };
extern "C" {
int cnrtMalloc(void **ptr, size_t bytes);
int cnrtFree(void *ptr);
int cnrtMemcpy(void *dst, const void *src, size_t bytes, cnrtMemTransDir_t dir);
}
""",
        encoding="utf-8",
    )
    (inc / "cnnl.h").write_text(
        """#pragma once
#include <stddef.h>
#include <cnrt.h>
enum cnnlStatus_t {
  CNNL_STATUS_SUCCESS = 0,
  CNNL_STATUS_BAD_PARAM = 1,
  CNNL_STATUS_ALLOC_FAILED = 2,
  CNNL_STATUS_EXECUTION_FAILED = 3,
  CNNL_STATUS_NOT_SUPPORTED = 4
};
enum cnnlTensorLayout_t { CNNL_LAYOUT_ARRAY = 0 };
enum cnnlDataType_t {
  CNNL_DTYPE_HALF = 1,
  CNNL_DTYPE_FLOAT = 2,
  CNNL_DTYPE_INT32 = 3,
  CNNL_DTYPE_UINT16 = 4,
  CNNL_DTYPE_BFLOAT16 = 5
};
enum cnnlActivationMode_t { CNNL_ACTIVATION_RELU = 0, CNNL_ACTIVATION_GELU = 1 };
enum cnnlActivationPreference_t { CNNL_ACTIVATION_HIGH_PRECISION = 0 };
enum cnnlNanPropagation_t { CNNL_PROPAGATE_NAN = 0 };
enum cnnlSoftmaxAlgorithm_t { CNNL_SOFTMAX_ACCURATE = 0 };
enum cnnlSoftmaxMode_t { CNNL_SOFTMAX_MODE_LOW_DIMENSION = 0 };
enum cnnlMatMulDescAttribute_t {
  CNNL_MATMUL_DESC_COMPUTE_TYPE = 0,
  CNNL_MATMUL_DESC_TRANSA = 1,
  CNNL_MATMUL_DESC_TRANSB = 2,
  CNNL_MATMUL_USE_BETA = 3,
  CNNL_MATMUL_ALLOW_TF32 = 4
};
typedef struct MockHandle *cnnlHandle_t;
typedef struct MockTensor *cnnlTensorDescriptor_t;
typedef struct MockAct *cnnlActivationDescriptor_t;
typedef struct MockMMDesc *cnnlMatMulDescriptor_t;
typedef struct MockMMAlgo *cnnlMatMulAlgo_t;
typedef struct MockMMHeur *cnnlMatMulHeuristicResult_t;
extern "C" {
const char *cnnlGetErrorString(cnnlStatus_t st);
cnnlStatus_t cnnlCreate(cnnlHandle_t *h);
cnnlStatus_t cnnlDestroy(cnnlHandle_t h);
cnnlStatus_t cnnlSetQueue(cnnlHandle_t h, cnrtQueue_t q);
cnnlStatus_t cnnlCreateTensorDescriptor(cnnlTensorDescriptor_t *d);
cnnlStatus_t cnnlDestroyTensorDescriptor(cnnlTensorDescriptor_t d);
cnnlStatus_t cnnlSetTensorDescriptor(cnnlTensorDescriptor_t d, cnnlTensorLayout_t layout,
                                     cnnlDataType_t dt, int nbDims, const int dims[]);
cnnlStatus_t cnnlSetTensorDescriptorOnchipDataType(cnnlTensorDescriptor_t d, cnnlDataType_t dt);
cnnlStatus_t cnnlGetLayerNormOpWorkspaceSize(cnnlHandle_t h, int axis,
                                             cnnlTensorDescriptor_t x, size_t *ws);
cnnlStatus_t cnnlLayerNormForward(cnnlHandle_t h, cnnlTensorDescriptor_t xDesc, const void *x,
                                  int axis, cnnlTensorDescriptor_t fDesc, const void *w,
                                  const void *b, float eps, void *ws, size_t wsBytes,
                                  cnnlTensorDescriptor_t yDesc, void *y,
                                  cnnlTensorDescriptor_t sDesc, void *mean, void *rstd);
cnnlStatus_t cnnlCreateActivationDescriptor(cnnlActivationDescriptor_t *d);
cnnlStatus_t cnnlDestroyActivationDescriptor(cnnlActivationDescriptor_t d);
cnnlStatus_t cnnlSetActivationDescriptor_v6(cnnlActivationDescriptor_t d, cnnlActivationMode_t mode,
                                            cnnlActivationPreference_t pref,
                                            cnnlNanPropagation_t nanProp, float coef, int s,
                                            float g, float sc, bool fast, bool approx);
cnnlStatus_t cnnlActivationForward(cnnlHandle_t h, cnnlActivationDescriptor_t d, const void *alpha,
                                   cnnlTensorDescriptor_t xDesc, const void *x, const void *beta,
                                   cnnlTensorDescriptor_t yDesc, void *y);
cnnlStatus_t cnnlSoftmaxForward(cnnlHandle_t h, cnnlSoftmaxAlgorithm_t algo, cnnlSoftmaxMode_t mode,
                                const void *alpha, cnnlTensorDescriptor_t xDesc, const void *x,
                                const void *beta, cnnlTensorDescriptor_t yDesc, void *y);
cnnlStatus_t cnnlMatMulDescCreate(cnnlMatMulDescriptor_t *d);
cnnlStatus_t cnnlMatMulDescDestroy(cnnlMatMulDescriptor_t d);
cnnlStatus_t cnnlSetMatMulDescAttr(cnnlMatMulDescriptor_t d, cnnlMatMulDescAttribute_t attr,
                                   const void *buf, size_t bytes);
cnnlStatus_t cnnlMatMulAlgoCreate(cnnlMatMulAlgo_t *a);
cnnlStatus_t cnnlMatMulAlgoDestroy(cnnlMatMulAlgo_t a);
cnnlStatus_t cnnlCreateMatMulHeuristicResult(cnnlMatMulHeuristicResult_t *r);
cnnlStatus_t cnnlDestroyMatMulHeuristicResult(cnnlMatMulHeuristicResult_t r);
cnnlStatus_t cnnlGetMatMulAlgoHeuristic(cnnlHandle_t h, cnnlMatMulDescriptor_t d,
                                        cnnlTensorDescriptor_t a, cnnlTensorDescriptor_t b,
                                        cnnlTensorDescriptor_t c, cnnlTensorDescriptor_t o,
                                        void *pref, int req, cnnlMatMulHeuristicResult_t *res,
                                        int *ret);
cnnlStatus_t cnnlGetMatMulHeuristicResult(cnnlMatMulHeuristicResult_t r, cnnlMatMulAlgo_t a,
                                          size_t *ws);
cnnlStatus_t cnnlMatMul_v2(cnnlHandle_t h, cnnlMatMulDescriptor_t d, cnnlMatMulAlgo_t algo,
                           const void *alpha, cnnlTensorDescriptor_t aDesc, const void *a,
                           cnnlTensorDescriptor_t bDesc, const void *b, const void *beta,
                           cnnlTensorDescriptor_t cDesc, const void *c, void *ws, size_t wsBytes,
                           cnnlTensorDescriptor_t oDesc, void *o);
cnnlStatus_t cnnlEmbeddingForward_v2(cnnlHandle_t h, cnnlTensorDescriptor_t tableDesc,
                                     const void *table, cnnlTensorDescriptor_t idxDesc,
                                     const void *idx, int paddingIdx, const int *scaleFreq,
                                     void *ws, cnnlTensorDescriptor_t outDesc, void *out);
}
""",
        encoding="utf-8",
    )
    mock_cpp = tmp_path / "mock_neuware.cpp"
    mock_cpp.write_text(
        """#include <cnnl.h>
#include <cnrt.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

struct MockHandle { cnrtQueue_t q = nullptr; };
struct MockTensor {
  cnnlDataType_t dt = CNNL_DTYPE_FLOAT;
  cnnlDataType_t onchip = CNNL_DTYPE_FLOAT;
  std::vector<int> dims;
};
struct MockAct {};
struct MockMMDesc {
  int transA = 0, transB = 0;
  cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
};
struct MockMMAlgo {};
struct MockMMHeur {};

static float bf16_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static uint16_t f32_to_bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

extern "C" {
int cnrtMalloc(void **ptr, size_t bytes) { *ptr = std::malloc(bytes ? bytes : 1); return *ptr ? 0 : 1; }
int cnrtFree(void *ptr) { std::free(ptr); return 0; }
int cnrtMemcpy(void *dst, const void *src, size_t bytes, cnrtMemTransDir_t) {
  std::memcpy(dst, src, bytes); return 0;
}
const char *cnnlGetErrorString(cnnlStatus_t) { return "mock_cnnl_error"; }
cnnlStatus_t cnnlCreate(cnnlHandle_t *h) { *h = new MockHandle(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlDestroy(cnnlHandle_t h) { delete h; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlSetQueue(cnnlHandle_t h, cnrtQueue_t q) { h->q = q; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlCreateTensorDescriptor(cnnlTensorDescriptor_t *d) { *d = new MockTensor(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlDestroyTensorDescriptor(cnnlTensorDescriptor_t d) { delete d; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlSetTensorDescriptor(cnnlTensorDescriptor_t d, cnnlTensorLayout_t, cnnlDataType_t dt, int nb, const int dims[]) {
  d->dt = dt; d->dims.assign(dims, dims + nb); return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlSetTensorDescriptorOnchipDataType(cnnlTensorDescriptor_t d, cnnlDataType_t dt) {
  d->onchip = dt; return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlGetLayerNormOpWorkspaceSize(cnnlHandle_t, int, cnnlTensorDescriptor_t, size_t *ws) { *ws = 0; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlLayerNormForward(cnnlHandle_t, cnnlTensorDescriptor_t, const void*, int, cnnlTensorDescriptor_t, const void*, const void*, float, void*, size_t, cnnlTensorDescriptor_t, void*, cnnlTensorDescriptor_t, void*, void*) { return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlCreateActivationDescriptor(cnnlActivationDescriptor_t *d) { *d = new MockAct(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlDestroyActivationDescriptor(cnnlActivationDescriptor_t d) { delete d; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlSetActivationDescriptor_v6(cnnlActivationDescriptor_t, cnnlActivationMode_t, cnnlActivationPreference_t, cnnlNanPropagation_t, float, int, float, float, bool, bool) { return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlActivationForward(cnnlHandle_t, cnnlActivationDescriptor_t, const void*, cnnlTensorDescriptor_t, const void*, const void*, cnnlTensorDescriptor_t, void*) { return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlSoftmaxForward(cnnlHandle_t, cnnlSoftmaxAlgorithm_t, cnnlSoftmaxMode_t, const void*, cnnlTensorDescriptor_t, const void*, const void*, cnnlTensorDescriptor_t, void*) { return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlMatMulDescCreate(cnnlMatMulDescriptor_t *d) { *d = new MockMMDesc(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlMatMulDescDestroy(cnnlMatMulDescriptor_t d) { delete d; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlSetMatMulDescAttr(cnnlMatMulDescriptor_t d, cnnlMatMulDescAttribute_t attr, const void *buf, size_t) {
  if (attr == CNNL_MATMUL_DESC_TRANSA) d->transA = *static_cast<const int*>(buf);
  if (attr == CNNL_MATMUL_DESC_TRANSB) d->transB = *static_cast<const int*>(buf);
  if (attr == CNNL_MATMUL_DESC_COMPUTE_TYPE) d->compute = *static_cast<const cnnlDataType_t*>(buf);
  return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlMatMulAlgoCreate(cnnlMatMulAlgo_t *a) { *a = new MockMMAlgo(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlMatMulAlgoDestroy(cnnlMatMulAlgo_t a) { delete a; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlCreateMatMulHeuristicResult(cnnlMatMulHeuristicResult_t *r) { *r = new MockMMHeur(); return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlDestroyMatMulHeuristicResult(cnnlMatMulHeuristicResult_t r) { delete r; return CNNL_STATUS_SUCCESS; }
cnnlStatus_t cnnlGetMatMulAlgoHeuristic(cnnlHandle_t, cnnlMatMulDescriptor_t, cnnlTensorDescriptor_t a, cnnlTensorDescriptor_t b, cnnlTensorDescriptor_t, cnnlTensorDescriptor_t o, void*, int, cnnlMatMulHeuristicResult_t*, int *ret) {
  if (a->dt != CNNL_DTYPE_BFLOAT16 || b->dt != CNNL_DTYPE_BFLOAT16 || o->dt != CNNL_DTYPE_BFLOAT16)
    return CNNL_STATUS_NOT_SUPPORTED;
  *ret = 1;
  return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlGetMatMulHeuristicResult(cnnlMatMulHeuristicResult_t, cnnlMatMulAlgo_t, size_t *ws) {
  *ws = 64;
  return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlEmbeddingForward_v2(cnnlHandle_t, cnnlTensorDescriptor_t tableDesc, const void *table,
                                     cnnlTensorDescriptor_t idxDesc, const void *idx, int, const int*, void*,
                                     cnnlTensorDescriptor_t outDesc, void *out) {
  if (tableDesc->dt != CNNL_DTYPE_UINT16 || idxDesc->dt != CNNL_DTYPE_INT32 || outDesc->dt != CNNL_DTYPE_UINT16)
    return CNNL_STATUS_NOT_SUPPORTED;
  int m = idxDesc->dims[0];
  int cols = tableDesc->dims[1];
  const auto *src = static_cast<const uint16_t*>(table);
  const auto *ids = static_cast<const int32_t*>(idx);
  auto *dst = static_cast<uint16_t*>(out);
  for (int i = 0; i < m; ++i)
    std::memcpy(dst + static_cast<size_t>(i) * cols, src + static_cast<size_t>(ids[i]) * cols, cols * sizeof(uint16_t));
  return CNNL_STATUS_SUCCESS;
}
cnnlStatus_t cnnlMatMul_v2(cnnlHandle_t, cnnlMatMulDescriptor_t d, cnnlMatMulAlgo_t, const void*,
                           cnnlTensorDescriptor_t aDesc, const void *a, cnnlTensorDescriptor_t bDesc, const void *b,
                           const void*, cnnlTensorDescriptor_t, const void*, void*, size_t,
                           cnnlTensorDescriptor_t oDesc, void *o) {
  if (aDesc->dt != CNNL_DTYPE_BFLOAT16 || bDesc->dt != CNNL_DTYPE_BFLOAT16 || oDesc->dt != CNNL_DTYPE_BFLOAT16)
    return CNNL_STATUS_NOT_SUPPORTED;
  if (d->transA != 0 || d->transB != 1 || d->compute != CNNL_DTYPE_FLOAT)
    return CNNL_STATUS_NOT_SUPPORTED;
  int M = aDesc->dims[0], K = aDesc->dims[1], N = bDesc->dims[0];
  const auto *pa = static_cast<const uint16_t*>(a);
  const auto *pb = static_cast<const uint16_t*>(b);
  auto *po = static_cast<uint16_t*>(o);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += bf16_to_f32(pa[i * K + k]) * bf16_to_f32(pb[j * K + k]);
      po[i * N + j] = f32_to_bf16_rne(acc);
    }
  }
  return CNNL_STATUS_SUCCESS;
}
}
""",
        encoding="utf-8",
    )

    cnnl_ops_src = Path(__file__).resolve().parents[1] / "src" / "intent_bench" / "native" / "cnnl_ops.cpp"
    so_path = tmp_path / "libtest_cnnl_ops.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{inc}",
            str(mock_cpp),
            str(cnnl_ops_src),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    compiled_lib = C.CDLL(str(so_path))

    tokens, hidden, out_dim, experts, topk = 12, 16, 24, 4, 2
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.standard_normal((tokens, hidden), dtype=np.float32)).to(torch.bfloat16)
    weights = torch.from_numpy(
        rng.standard_normal((experts, out_dim, hidden), dtype=np.float32) * 0.25
    ).to(torch.bfloat16)
    ids = torch.stack(
        (torch.arange(tokens) % experts, (torch.arange(tokens) + 1) % experts), dim=1
    ).to(torch.int32)
    flat = ids.flatten()
    routes = torch.argsort(flat, stable=True).to(torch.int32)
    offsets = torch.cat((flat.new_zeros(1), torch.bincount(flat, minlength=experts).cumsum(0))).int()

    class _DummyStream:
        mlu_stream = 1

    op = MoeExpertProjectionOperator((x, offsets, routes, weights), _DummyStream(), compiled_lib=compiled_lib)
    try:
        op.launch()
        actual = op.result_cpu()
    finally:
        op.close()

    expected = routed_expert_projection_bf16(x, offsets, routes, weights)
    assert torch.equal(actual, expected)


MLU370_UNSUPPORTED_18_ROWS: tuple[tuple[str, Case, str], ...] = (
    # 14 non-MatMul BF16 rows on mtp_372
    (
        "corpus/cutile/grouped_flash_decode",
        Case("B8-QH32-KVH8-S8192-D128-bf16", dict(batch=1, q_heads=4, kv_heads=2, seq=16, head_dim=16)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "corpus/mojo/dropout_residual_rms_norm",
        Case("4096x4096-bf16-seed17-p0.1-8cores-host", dict(rows=8, cols=16, eps=1e-6)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "corpus/mojo/layer_norm_backward",
        Case("4096x4096-partial128-bf16-8cores-host", dict(rows=8, cols=16, partial=4, eps=1e-5)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "corpus/triton/fused_add_rms_norm",
        Case("8192x4096-bf16", dict(rows=8, cols=16, eps=1e-6)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "group7/alibi_attention",
        Case("2x32x8x2048x128-bf16", dict(batch=1, q_heads=4, kv_heads=2, seq=16, head_dim=16)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "group7/attention_unscaled_max",
        Case("2x32x8x2048x128-bf16", dict(batch=1, q_heads=4, kv_heads=2, seq=16, head_dim=16)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "group7/cross_entropy",
        Case("4096x32768-bf16", dict(rows=8, vocab=32)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "group7/qk_norm_rope",
        Case("4x32x8x2048x128-bf16", dict(batch=1, seq=8)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    (
        "group7/retention_recurrence",
        Case("2x512x8x64-bf16", dict(batch=1, seq=8, heads=2, head_dim=16)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    ("program/attention", Case("author", {}), GAP_BF16_NON_MATMUL.reason),
    ("program/gated_delta", Case("author", {}), GAP_BF16_NON_MATMUL.reason),
    ("program/mamba_chunk_state", Case("author", {}), GAP_BF16_NON_MATMUL.reason),
    ("program/swiglu", Case("author", {}), GAP_BF16_NON_MATMUL.reason),
    (
        "rms_norm_backward",
        Case("4096x4096-bf16", dict(rows=8, cols=16, eps=1e-6)),
        GAP_BF16_NON_MATMUL.reason,
    ),
    # 1 FP8 row on mtp_372
    ("program/fp8_gemm", Case("author", {}), GAP_FP8_UNSUPPORTED.reason),
    # 1 INT8 -> INT32 GEMM row on mtp_372
    ("program/int8_gemm", Case("author", {}), GAP_INT8_INT32_GEMM.reason),
    # 2 device linear-algebra (trsm / potrf) rows lacking MLU device kernels
    (
        "group7/triangular_solve",
        Case("32x128x64-f32", dict(batch=2, n=8, rhs=4)),
        GAP_LINALG_NO_DEVICE_KERNEL.reason,
    ),
    ("program/cholesky", Case("author", {}), GAP_LINALG_NO_DEVICE_KERNEL.reason),
)


@pytest.mark.parametrize(("workload_name", "small_case", "expected_reason"), MLU370_UNSUPPORTED_18_ROWS)
def test_mlu370_18_hardware_unsupported_rows_raise_explicit_capability_errors(
    workload_name: str,
    small_case: Case,
    expected_reason: str,
):
    w = load_workload(workload_name)
    case = w.cases[0] if workload_name.startswith("program/") else small_case
    mlu370_env = Environment(name="mlu370", device="mlu:0", options={"mlu_arch": "mtp_372"})

    cands = scoreboard_candidates_for(workload_name, device_kind="mlu")
    cand_impls = [c["implementation"] for c in cands if c["implementation"] in w.implementations]
    assert cand_impls, f"Expected registered MLU candidate providers for {workload_name}"

    for impl_name in cand_impls:
        gap = classify_mlu_reference_gap(
            workload_name,
            implementation=impl_name,
            device="mlu:0",
            env=mlu370_env,
            case=case,
        )
        assert gap is not None and gap.reason == expected_reason

    try:
        import torch  # noqa: F401
    except ImportError:
        return

    inputs = w.inputs(case, 0)
    for impl_name in cand_impls:
        with pytest.raises(EnvironmentUnavailable) as exc_info:
            w.implementations[impl_name].prepare(case, inputs, mlu370_env)
        assert getattr(exc_info.value, "capability_reason", None) == expected_reason
        assert expected_reason in str(exc_info.value)


def test_mlu370_allows_moe_expert_projection_and_batched_gemm_and_mlu590_bf16():
    mlu370_env = Environment(name="mlu370", device="mlu:0", options={"mlu_arch": "mtp_372"})
    mlu590_env = Environment(name="mlu590", device="mlu:0", options={"mlu_arch": "mtp_592"})
    bf16_case = Case("T2048-E8-top2-4096x14336-bf16", {})
    assert classify_mlu_reference_gap(
        "program/attention", implementation="torch", device="mlu:0", env=mlu370_env,
        case=Case("attention-bf16~dtype-float16", {"dtype": "float16"}),
        inputs=(np.ones(1, dtype=np.float16),),
    ) is None

    assert (
        classify_mlu_reference_gap(
            "corpus/triton/moe_expert_projection",
            implementation="aten:accelerator",
            device="mlu:0",
            env=mlu370_env,
            case=bf16_case,
        )
        is None
    )
    assert (
        classify_mlu_reference_gap(
            "corpus/triton/moe_expert_projection",
            implementation="cnnl",
            device="mlu:0",
            env=mlu370_env,
            case=bf16_case,
        )
        is None
    )
    assert (
        classify_mlu_reference_gap(
            "program/batched_gemm",
            implementation="torch",
            device="mlu:0",
            env=mlu370_env,
            case=Case("author", {}),
        )
        is None
    )
    # Inductor on mtp_372 still lacks BF16 compilation even onmoe_expert_projection/batched_gemm:
    ind_gap = classify_mlu_reference_gap(
        "corpus/triton/moe_expert_projection",
        implementation="inductor",
        device="mlu:0",
        env=mlu370_env,
        case=bf16_case,
    )
    assert ind_gap is not None and ind_gap.reason == GAP_BF16_NON_MATMUL.reason

    # On MLU590 (mtp_592), non-MatMul BF16 and FP8 are NOT blocked by mtp_372 generation limits:
    assert (
        classify_mlu_reference_gap(
            "program/swiglu",
            implementation="torch",
            device="mlu:0",
            env=mlu590_env,
            case=Case("author", {}),
        )
        is None
    )
    assert (
        classify_mlu_reference_gap(
            "program/fp8_gemm",
            implementation="torch",
            device="mlu:0",
            env=mlu590_env,
            case=Case("author", {}),
        )
        is None
    )


def test_scoreboard_populates_mlu370_unpaired_reasons_without_blank_no_reference():
    assert len(MLU370_UNSUPPORTED_18_ROWS) == 18
    for workload_name, small_case, expected_reason in MLU370_UNSUPPORTED_18_ROWS:
        failed_cand = CandidateMeasurement.from_results(
            [
                {
                    "implementation": "torch",
                    "status": "unavailable",
                    "error": f"[{expected_reason}] skipped",
                }
            ],
            category="eager",
        )
        sel, row = evaluate_scoreboard_row(
            [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            [failed_cand],
            device="mlu370",
            exit_name="bangc",
            workload=workload_name,
            case=small_case.name,
        )
        assert sel.classification == "unpaired"
        assert row["reason"] == expected_reason
        assert row["detail"], f"Detail must not be empty for {workload_name}"

    # Supported MLU370 BF16 contraction workloads are NOT auto-classified as unsupported:
    assert (
        infer_unpaired_capability_reason(
            device="mlu370",
            workload="corpus/triton/moe_expert_projection",
            case="T2048-E8-top2-4096x14336-bf16",
        )
        is None
    )
    assert (
        infer_unpaired_capability_reason(
            device="mlu370",
            workload="program/batched_gemm",
            case="author",
        )
        is None
    )


def test_legacy_pytorch_cpu_fp16_and_sdpa_dual_oracles(monkeypatch):
    """Verify MLU370 (PyTorch 1.13) CPU dual-oracle fallbacks for FP16 ops and missing SDPA."""
    from contextlib import nullcontext
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    import intent_bench.engine as engine_mod
    from intent_bench.engine import execute_dual_oracle
    from intent_bench.references import pytorch_cpu
    from intent_bench.workloads import programs as programs_mod

    monkeypatch.setattr(engine_mod, "device_window", lambda *_a, **_kw: nullcontext())
    env = Environment(device="mlu:0")

    # 1. Baseline references on modern PyTorch before patching
    modern_refs = {}
    for wname in ("program/gemm", "program/batched_gemm", "program/attention", "program/relu", "program/transpose"):
        wl = load_workload(wname)
        case = wl.cases[0]
        inp = wl.inputs(case, 0)
        modern_refs[wname] = execute_dual_oracle(wl, case, inp, env)

    # 2. Simulate PyTorch 1.13 CPU: no Half mm/bmm/relu/softmax and no F.scaled_dot_product_attention
    monkeypatch.setattr(programs_mod, "_cpu_fp16_op_supported", lambda _op: False)
    monkeypatch.delattr(F, "scaled_dot_product_attention", raising=False)
    monkeypatch.delattr(pytorch_cpu.F, "scaled_dot_product_attention", raising=False)

    for wname, (ref_exp, ref_fp64, _) in modern_refs.items():
        wl = load_workload(wname)
        case = wl.cases[0]
        inp = wl.inputs(case, 0)
        exp, fp64_exp, _ = execute_dual_oracle(wl, case, inp, env)
        assert exp.dtype == ref_exp.dtype, f"{wname}: expected {ref_exp.dtype}, got {exp.dtype}"
        assert fp64_exp.dtype == torch.float64, f"{wname}: expected float64 fp64_oracle, got {fp64_exp.dtype}"
        verdict = evaluate_outputs(exp, ref_exp, ref_fp64)
        assert verdict.passed, f"{wname}: {verdict.summary}"
        torch.testing.assert_close(fp64_exp, ref_fp64, rtol=1e-12, atol=1e-12)
