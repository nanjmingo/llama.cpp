#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "scale.cuh"
#include "convert.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

// src and dst may be views: rows are contiguous, dims 1..3 follow the strides (in elements).
template <typename T>
static __global__ void scale_f32(const T * x, T * dst, const float scale, const float bias, const uint32_t k,
                                 const uint3 ne0, const uint3 ne1, const uint3 ne2,
                                 const uint32_t s01, const uint32_t s02, const uint32_t s03,
                                 const uint32_t s1,  const uint32_t s2,  const uint32_t s3) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    ne0); // <i / ne0, i0>
    const uint2 d1 = fast_div_modulo(d0.x, ne1); // <i / (ne0*ne1), i1>
    const uint2 d2 = fast_div_modulo(d1.x, ne2); // <i3, i2>

    const size_t i_src = d0.y + size_t(d1.y)*s01 + size_t(d2.y)*s02 + size_t(d2.x)*s03;
    const size_t i_dst = d0.y + size_t(d1.y)*s1  + size_t(d2.y)*s2  + size_t(d2.x)*s3;

    dst[i_dst] = ggml_cuda_cast<T>(scale * ggml_cuda_cast<float>(x[i_src]) + bias);
}

template <typename T>
static void scale_f32_cuda(const T * x, T * dst, const float scale, const float bias, const ggml_tensor * src0, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t k  = ggml_nelements(src0);
    const size_t  ts = sizeof(T);
    GGML_ASSERT(k <= std::numeric_limits<uint32_t>::max());

    const uint3 ne0 = init_fastdiv_values(src0->ne[0]);
    const uint3 ne1 = init_fastdiv_values(src0->ne[1]);
    const uint3 ne2 = init_fastdiv_values(src0->ne[2]);

    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(scale_f32<T>, launch_params, x, dst, scale, bias, (uint32_t) k, ne0, ne1, ne2,
        src0->nb[1]/ts, src0->nb[2]/ts, src0->nb[3]/ts,
        t->nb[1]/ts,    t->nb[2]/ts,    t->nb[3]/ts);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (src0->type == GGML_TYPE_BF16) {
        scale_f32_cuda((const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data, scale, bias, src0, dst, stream);
    } else {
        scale_f32_cuda((const float *) src0->data, (float *) dst->data, scale, bias, src0, dst, stream);
    }
}

static __global__ void scale_add_f32(const float * x, const float * add, float * dst,
                                     const float scale, const float bias, const uint32_t k) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const float scaled = __fmaf_rn(scale, x[i], bias);
    dst[i] = __fadd_rn(scaled, add[i]);
}

// Process four contiguous elements per thread when all tensor pointers are 16-byte aligned.
static __global__ void scale_add_f32_vec4(const float * x, const float * add, float * dst,
                                          const float scale, const float bias, const uint32_t k) {
    ggml_cuda_pdl_lc();
    const uint64_t i = ((uint64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    if (i + 3 < k) {
        const float4 x4   = *reinterpret_cast<const float4 *>(x + i);
        const float4 add4 = *reinterpret_cast<const float4 *>(add + i);
        const float4 result = make_float4(
            __fadd_rn(__fmaf_rn(scale, x4.x, bias), add4.x),
            __fadd_rn(__fmaf_rn(scale, x4.y, bias), add4.y),
            __fadd_rn(__fmaf_rn(scale, x4.z, bias), add4.z),
            __fadd_rn(__fmaf_rn(scale, x4.w, bias), add4.w));
        *reinterpret_cast<float4 *>(dst + i) = result;
    } else {
        // Handle the final one to three elements without an out-of-bounds vector access.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < k) {
                const float scaled = __fmaf_rn(scale, x[i + j], bias);
                dst[i + j] = __fadd_rn(scaled, add[i + j]);
            }
        }
    }
}

void ggml_cuda_op_scale_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_node) {
    const ggml_tensor * src0 = scale_node->src[0];
    const ggml_tensor * add  = dst->src[0] == scale_node ? dst->src[1] : dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src0, add) && ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(add) && ggml_is_contiguous(dst));

    float factor;
    float bias;
    memcpy(&factor, (float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,   (float *) scale_node->op_params + 1, sizeof(float));

    const int64_t n = ggml_nelements(src0);
    GGML_ASSERT(n <= std::numeric_limits<uint32_t>::max());
    if (n == 0) {
        return;
    }

    const float * x_data   = (const float *) src0->data;
    const float * add_data = (const float *) add->data;
    float * dst_data       = (float *) dst->data;
    const bool vector_aligned = n >= 4 &&
        (reinterpret_cast<uintptr_t>(x_data)   % alignof(float4)) == 0 &&
        (reinterpret_cast<uintptr_t>(add_data) % alignof(float4)) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_data) % alignof(float4)) == 0;

    if (vector_aligned) {
        const int64_t vector_count = n / 4 + (n % 4 != 0);
        const int64_t num_blocks = (vector_count + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, ctx.stream());
        ggml_cuda_kernel_launch(scale_add_f32_vec4, launch_params,
            x_data, add_data, dst_data, factor, bias, (uint32_t) n);
    } else {
        const int64_t num_blocks = (n + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, ctx.stream());
        ggml_cuda_kernel_launch(scale_add_f32, launch_params,
            x_data, add_data, dst_data, factor, bias, (uint32_t) n);
    }
}
