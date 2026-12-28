#include "common-context.cuh"

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool accumulate = false);

void ggml_cuda_out_prod_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_out_prod_f16_scaled(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool accumulate,
        const float * src1_scale);
