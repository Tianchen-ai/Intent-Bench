#include <cnnl.h>
#include <cnrt.h>
#include <cstdio>
#include <memory>
#include <vector>
#include <cstdint>

namespace {
struct Operation {
  cnnlHandle_t handle = nullptr;
  cnnlTensorDescriptor_t tensor = nullptr;
  cnnlTensorDescriptor_t lhs = nullptr, rhs = nullptr;
  cnnlActivationDescriptor_t activation = nullptr;
  cnnlMatMulDescriptor_t matrix = nullptr;
  cnnlMatMulAlgo_t algorithm = nullptr;
  cnnlMatMulHeuristicResult_t heuristic = nullptr;
  void *workspace = nullptr;
  size_t workspaceBytes = 0;
  cnnlTensorDescriptor_t filter = nullptr, stats = nullptr;
  void *weight = nullptr, *bias = nullptr, *mean = nullptr, *rstd = nullptr;
  int kind;

  ~Operation() {
    if (weight) cnrtFree(weight);
    if (bias) cnrtFree(bias);
    if (mean) cnrtFree(mean);
    if (rstd) cnrtFree(rstd);
    if (filter) cnnlDestroyTensorDescriptor(filter);
    if (stats) cnnlDestroyTensorDescriptor(stats);
    if (workspace) cnrtFree(workspace);
    if (heuristic) cnnlDestroyMatMulHeuristicResult(heuristic);
    if (algorithm) cnnlMatMulAlgoDestroy(algorithm);
    if (matrix) cnnlMatMulDescDestroy(matrix);
    if (rhs) cnnlDestroyTensorDescriptor(rhs);
    if (lhs) cnnlDestroyTensorDescriptor(lhs);
    if (activation) cnnlDestroyActivationDescriptor(activation);
    if (tensor) cnnlDestroyTensorDescriptor(tensor);
    if (handle) cnnlDestroy(handle);
  }
};

#define CNNL_CHECK(call) do { auto status = (call); if (status != CNNL_STATUS_SUCCESS) { \
  std::fprintf(stderr, "CNNL %s failed: %s\n", #call, cnnlGetErrorString(status)); return status; \
} } while (false)
}

extern "C" int source_create(void **result, cnrtQueue_t queue, int kind,
                              int rows, int columns, int depth) {
  if (!result || !queue || rows <= 0 || columns <= 0 || kind < 0 || kind > 4 ||
      (kind == 2 && depth <= 0))
    return CNNL_STATUS_BAD_PARAM;
  auto operation = std::make_unique<Operation>();
  operation->kind = kind;
  CNNL_CHECK(cnnlCreate(&operation->handle));
  CNNL_CHECK(cnnlSetQueue(operation->handle, queue));
  CNNL_CHECK(cnnlCreateTensorDescriptor(&operation->tensor));
  if (kind == 3) {
    int shape[] = {rows, columns};
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->tensor, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_HALF, 2, shape));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&operation->filter));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&operation->stats));
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->filter, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_HALF, 1, &columns));
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->stats, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 1, &rows));
    CNNL_CHECK(cnnlGetLayerNormOpWorkspaceSize(operation->handle, 1, operation->tensor, &operation->workspaceBytes));
    if ((operation->workspaceBytes && cnrtMalloc(&operation->workspace, operation->workspaceBytes)) ||
        cnrtMalloc(&operation->weight, columns*sizeof(uint16_t)) || cnrtMalloc(&operation->bias, columns*sizeof(uint16_t)) ||
        cnrtMalloc(&operation->mean, rows*sizeof(float)) || cnrtMalloc(&operation->rstd, rows*sizeof(float)))
      return CNNL_STATUS_ALLOC_FAILED;
    std::vector<uint16_t> weights(columns, 0x3c00), bias(columns, 0);
    if (cnrtMemcpy(operation->weight, weights.data(), columns*sizeof(uint16_t), CNRT_MEM_TRANS_DIR_HOST2DEV) ||
        cnrtMemcpy(operation->bias, bias.data(), columns*sizeof(uint16_t), CNRT_MEM_TRANS_DIR_HOST2DEV))
      return CNNL_STATUS_EXECUTION_FAILED;
    *result = operation.release();
    return CNNL_STATUS_SUCCESS;
  }
  if (kind == 2) {
    CNNL_CHECK(cnnlCreateTensorDescriptor(&operation->lhs));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&operation->rhs));
    int aShape[] = {rows, depth}, bShape[] = {depth, columns}, cShape[] = {rows, columns};
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->lhs, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_HALF, 2, aShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->rhs, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_HALF, 2, bShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(operation->tensor, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_HALF, 2, cShape));
    CNNL_CHECK(cnnlSetTensorDescriptorOnchipDataType(operation->tensor, CNNL_DTYPE_FLOAT));
    CNNL_CHECK(cnnlMatMulDescCreate(&operation->matrix));
    cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
    int no = 0;
    CNNL_CHECK(cnnlSetMatMulDescAttr(operation->matrix, CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute, sizeof(compute)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(operation->matrix, CNNL_MATMUL_DESC_TRANSA, &no, sizeof(no)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(operation->matrix, CNNL_MATMUL_DESC_TRANSB, &no, sizeof(no)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(operation->matrix, CNNL_MATMUL_USE_BETA, &no, sizeof(no)));
    CNNL_CHECK(cnnlMatMulAlgoCreate(&operation->algorithm));
    CNNL_CHECK(cnnlCreateMatMulHeuristicResult(&operation->heuristic));
    int returned = 0;
    CNNL_CHECK(cnnlGetMatMulAlgoHeuristic(operation->handle, operation->matrix,
        operation->lhs, operation->rhs, operation->tensor, operation->tensor, nullptr,
        1, &operation->heuristic, &returned));
    if (returned != 1) return CNNL_STATUS_NOT_SUPPORTED;
    CNNL_CHECK(cnnlGetMatMulHeuristicResult(operation->heuristic, operation->algorithm, &operation->workspaceBytes));
    if (operation->workspaceBytes && cnrtMalloc(&operation->workspace, operation->workspaceBytes) != 0)
      return CNNL_STATUS_ALLOC_FAILED;
    *result = operation.release();
    return CNNL_STATUS_SUCCESS;
  }
  // A descriptor-only reshape: the original last axis is the reduction axis.
  int dimensions[] = {rows, 1, columns};
  CNNL_CHECK(cnnlSetTensorDescriptor(operation->tensor, CNNL_LAYOUT_ARRAY,
                                    CNNL_DTYPE_HALF, 3, dimensions));
  if (kind == 0 || kind == 4) {
    CNNL_CHECK(cnnlCreateActivationDescriptor(&operation->activation));
    CNNL_CHECK(cnnlSetActivationDescriptor_v6(operation->activation,
        kind == 4 ? CNNL_ACTIVATION_GELU : CNNL_ACTIVATION_RELU,
        CNNL_ACTIVATION_HIGH_PRECISION, CNNL_PROPAGATE_NAN,
        0.0f, 0, 1.0f, 1.0f, true, kind == 4));
  }
  *result = operation.release();
  return CNNL_STATUS_SUCCESS;
}

extern "C" int source_run(void *context, const void *input, const void *rhs, void *output) {
  auto &operation = *static_cast<Operation *>(context);
  if (operation.kind == 3)
    return cnnlLayerNormForward(operation.handle, operation.tensor, input, 1,
        operation.filter, operation.weight, operation.bias, 1e-5f,
        operation.workspace, operation.workspaceBytes, operation.tensor, output,
        operation.stats, operation.mean, operation.rstd);
  if (operation.kind == 2) {
    float alpha = 1.0f, beta = 0.0f;
    return cnnlMatMul_v2(operation.handle, operation.matrix, operation.algorithm,
        &alpha, operation.lhs, input, operation.rhs, rhs, &beta,
        operation.tensor, output, operation.workspace, operation.workspaceBytes,
        operation.tensor, output);
  }
  if (operation.kind == 0 || operation.kind == 4)
    return cnnlActivationForward(operation.handle, operation.activation, nullptr,
        operation.tensor, input, nullptr, operation.tensor, output);
  return cnnlSoftmaxForward(operation.handle, CNNL_SOFTMAX_ACCURATE,
      CNNL_SOFTMAX_MODE_LOW_DIMENSION, nullptr, operation.tensor, input,
      nullptr, operation.tensor, output);
}

extern "C" void source_destroy(void *context) {
  delete static_cast<Operation *>(context);
}

namespace {
struct ExpertSlicePlan {
  int expert = 0;
  int begin = 0;
  int count = 0;
  cnnlTensorDescriptor_t lhs = nullptr;
  cnnlTensorDescriptor_t rhs = nullptr;
  cnnlTensorDescriptor_t dst = nullptr;
  cnnlMatMulDescriptor_t mmDesc = nullptr;
  cnnlMatMulAlgo_t mmAlgo = nullptr;
  cnnlMatMulHeuristicResult_t mmHeur = nullptr;
  size_t workspaceBytes = 0;

  ~ExpertSlicePlan() {
    if (mmHeur) cnnlDestroyMatMulHeuristicResult(mmHeur);
    if (mmAlgo) cnnlMatMulAlgoDestroy(mmAlgo);
    if (mmDesc) cnnlMatMulDescDestroy(mmDesc);
    if (dst) cnnlDestroyTensorDescriptor(dst);
    if (rhs) cnnlDestroyTensorDescriptor(rhs);
    if (lhs) cnnlDestroyTensorDescriptor(lhs);
  }
};

struct MoeProjectionPlan {
  cnnlHandle_t handle = nullptr;
  cnnlTensorDescriptor_t tableDesc = nullptr;
  cnnlTensorDescriptor_t idxDesc = nullptr;
  cnnlTensorDescriptor_t routedDesc = nullptr;
  std::vector<std::unique_ptr<ExpertSlicePlan>> slices;
  void *workspace = nullptr;
  size_t maxWorkspaceBytes = 0;
  int hidden = 0;
  int outDim = 0;
  int totalRoutes = 0;

  ~MoeProjectionPlan() {
    slices.clear();
    if (workspace) cnrtFree(workspace);
    if (routedDesc) cnnlDestroyTensorDescriptor(routedDesc);
    if (idxDesc) cnnlDestroyTensorDescriptor(idxDesc);
    if (tableDesc) cnnlDestroyTensorDescriptor(tableDesc);
    if (handle) cnnlDestroy(handle);
  }
};
} // namespace

extern "C" int moe_projection_create(void **result, cnrtQueue_t queue,
                                     int tokens, int hidden, int out_dim,
                                     int experts, int total_routes,
                                     const int *host_offsets) {
  if (!result || !queue || tokens <= 0 || hidden <= 0 || out_dim <= 0 ||
      experts <= 0 || total_routes < 0 || !host_offsets)
    return CNNL_STATUS_BAD_PARAM;
  if (host_offsets[0] != 0 || host_offsets[experts] != total_routes)
    return CNNL_STATUS_BAD_PARAM;

  auto plan = std::make_unique<MoeProjectionPlan>();
  plan->hidden = hidden;
  plan->outDim = out_dim;
  plan->totalRoutes = total_routes;
  CNNL_CHECK(cnnlCreate(&plan->handle));
  CNNL_CHECK(cnnlSetQueue(plan->handle, queue));

  if (total_routes > 0) {
    CNNL_CHECK(cnnlCreateTensorDescriptor(&plan->tableDesc));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&plan->idxDesc));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&plan->routedDesc));
    int tableShape[2] = {tokens, hidden};
    int idxShape[1] = {total_routes};
    int routedShape[2] = {total_routes, hidden};
    CNNL_CHECK(cnnlSetTensorDescriptor(plan->tableDesc, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_UINT16, 2, tableShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(plan->idxDesc, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_INT32, 1, idxShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(plan->routedDesc, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_UINT16, 2, routedShape));
  }

  for (int e = 0; e < experts; ++e) {
    int begin = host_offsets[e];
    int end = host_offsets[e + 1];
    if (end < begin || end > total_routes)
      return CNNL_STATUS_BAD_PARAM;
    int count = end - begin;
    if (count == 0)
      continue;

    auto sp = std::make_unique<ExpertSlicePlan>();
    sp->expert = e;
    sp->begin = begin;
    sp->count = count;
    CNNL_CHECK(cnnlCreateTensorDescriptor(&sp->lhs));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&sp->rhs));
    CNNL_CHECK(cnnlCreateTensorDescriptor(&sp->dst));
    int aShape[2] = {count, hidden};
    int bShape[2] = {out_dim, hidden};
    int cShape[2] = {count, out_dim};
    CNNL_CHECK(cnnlSetTensorDescriptor(sp->lhs, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_BFLOAT16, 2, aShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(sp->rhs, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_BFLOAT16, 2, bShape));
    CNNL_CHECK(cnnlSetTensorDescriptor(sp->dst, CNNL_LAYOUT_ARRAY,
                                       CNNL_DTYPE_BFLOAT16, 2, cShape));
    CNNL_CHECK(cnnlSetTensorDescriptorOnchipDataType(sp->dst, CNNL_DTYPE_FLOAT));
    CNNL_CHECK(cnnlMatMulDescCreate(&sp->mmDesc));
    cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
    int no = 0, yes = 1;
    CNNL_CHECK(cnnlSetMatMulDescAttr(sp->mmDesc, CNNL_MATMUL_DESC_COMPUTE_TYPE,
                                     &compute, sizeof(compute)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(sp->mmDesc, CNNL_MATMUL_DESC_TRANSA, &no,
                                     sizeof(no)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(sp->mmDesc, CNNL_MATMUL_DESC_TRANSB, &yes,
                                     sizeof(yes)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(sp->mmDesc, CNNL_MATMUL_ALLOW_TF32, &no,
                                     sizeof(no)));
    CNNL_CHECK(cnnlSetMatMulDescAttr(sp->mmDesc, CNNL_MATMUL_USE_BETA, &no,
                                     sizeof(no)));
    CNNL_CHECK(cnnlMatMulAlgoCreate(&sp->mmAlgo));
    CNNL_CHECK(cnnlCreateMatMulHeuristicResult(&sp->mmHeur));
    int returned = 0;
    CNNL_CHECK(cnnlGetMatMulAlgoHeuristic(plan->handle, sp->mmDesc, sp->lhs,
                                          sp->rhs, sp->dst, sp->dst, nullptr, 1,
                                          &sp->mmHeur, &returned));
    if (returned != 1)
      return CNNL_STATUS_NOT_SUPPORTED;
    CNNL_CHECK(cnnlGetMatMulHeuristicResult(sp->mmHeur, sp->mmAlgo,
                                            &sp->workspaceBytes));
    if (sp->workspaceBytes > plan->maxWorkspaceBytes)
      plan->maxWorkspaceBytes = sp->workspaceBytes;
    plan->slices.push_back(std::move(sp));
  }

  if (plan->maxWorkspaceBytes > 0 &&
      cnrtMalloc(&plan->workspace, plan->maxWorkspaceBytes) != 0)
    return CNNL_STATUS_ALLOC_FAILED;

  *result = plan.release();
  return CNNL_STATUS_SUCCESS;
}

extern "C" int moe_projection_run(void *context, const void *x,
                                  const void *token_ids_i32,
                                  const void *weights, void *x_routed,
                                  void *proj_sorted) {
  auto &plan = *static_cast<MoeProjectionPlan *>(context);
  if (plan.totalRoutes == 0)
    return CNNL_STATUS_SUCCESS;

  CNNL_CHECK(cnnlEmbeddingForward_v2(plan.handle, plan.tableDesc, x,
                                     plan.idxDesc, token_ids_i32, -1, nullptr,
                                     nullptr, plan.routedDesc, x_routed));
  float alpha = 1.0f, beta = 0.0f;
  const char *routedBytes = static_cast<const char *>(x_routed);
  const char *weightBytes = static_cast<const char *>(weights);
  char *projBytes = static_cast<char *>(proj_sorted);
  size_t expertWeightStride =
      static_cast<size_t>(plan.outDim) * static_cast<size_t>(plan.hidden) * 2u;

  for (const auto &sp : plan.slices) {
    const void *pa =
        routedBytes + static_cast<size_t>(sp->begin) * static_cast<size_t>(plan.hidden) * 2u;
    const void *pb = weightBytes + static_cast<size_t>(sp->expert) * expertWeightStride;
    void *pc =
        projBytes + static_cast<size_t>(sp->begin) * static_cast<size_t>(plan.outDim) * 2u;
    CNNL_CHECK(cnnlMatMul_v2(plan.handle, sp->mmDesc, sp->mmAlgo, &alpha,
                             sp->lhs, pa, sp->rhs, pb, &beta, sp->dst, pc,
                             plan.workspace, sp->workspaceBytes, sp->dst, pc));
  }
  return CNNL_STATUS_SUCCESS;
}

extern "C" void moe_projection_destroy(void *context) {
  delete static_cast<MoeProjectionPlan *>(context);
}
