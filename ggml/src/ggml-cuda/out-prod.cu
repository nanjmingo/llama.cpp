#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "out-prod.cuh"
#include "convert.cuh"
#include "f16-scale.cuh"
#include "mmid-utils.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

static __global__ void out_prod_absmax_src1(
        const char * src1, const int64_t n_rows, const int64_t n_cols,
        const size_t nb10, const size_t nb11, unsigned int * absmax_bits) {
    float value_max = 0.0f;
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const float * row_data = (const float *) (src1 + row * nb11);
        for (int64_t col = threadIdx.x; col < n_cols; col += blockDim.x) {
            value_max = fmaxf(value_max, fabsf(*(const float *) ((const char *) row_data + col * nb10)));
        }
    }

    value_max = warp_reduce_max(value_max);
    __shared__ float warp_max[WARP_SIZE];
    if (threadIdx.x % WARP_SIZE == 0) {
        warp_max[threadIdx.x / WARP_SIZE] = value_max;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        value_max = threadIdx.x < blockDim.x / WARP_SIZE ? warp_max[threadIdx.x] : 0.0f;
        value_max = warp_reduce_max(value_max);
        if (threadIdx.x == 0) {
            atomicMax(absmax_bits, __float_as_uint(value_max));
        }
    }
}

static __global__ void out_prod_compute_scales(
        const unsigned int * absmax_bits, float * scales) {
    ggml_cuda_f16_scale_values(*absmax_bits, scales);
    scales[2] = 0.0f;
    scales[3] = 1.0f;
}

static __global__ void out_prod_set_preconverted_scales(
        const float * src1_scale, float * scales) {
    scales[1] = src1_scale == nullptr ? 1.0f : *src1_scale;
    scales[2] = 0.0f;
    scales[3] = 1.0f;
}

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2, const size_t s3);

template<typename compute_t>
static __global__ void out_prod_convert_src1_tile(
        const char * src1, compute_t * dst1, const int64_t ne10,
        const int64_t n_rows, const size_t nb10, const size_t nb11,
        const float * scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = ne10 * n_rows;
    if (i >= n) {
        return;
    }

    const int64_t row = i / ne10;
    const int64_t col = i % ne10;
    float value = *(const float *) (src1 + col * nb10 + row * nb11);
    if constexpr (std::is_same_v<compute_t, half>) {
        value *= *scale;
    }
    dst1[i] = ggml_cuda_cast<compute_t>(value);
}

template<typename compute_t>
static void ggml_cuda_out_prod_lowp(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const cudaDataType_t data_type,
        const bool accumulate, const float * preconverted_src1_scale = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    constexpr ggml_type target_type = std::is_same_v<compute_t, half> ? GGML_TYPE_F16 :
                                     std::is_same_v<compute_t, nv_bfloat16> ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const bool convert_src0 = src0->type != target_type;
    to_t_cuda_t<compute_t> to_compute = nullptr;
    to_t_nc_cuda_t<compute_t> to_compute_nc = nullptr;
    const bool contiguous_quantized_src0 = convert_src0 && ggml_is_quantized(src0->type) && ggml_is_contiguous(src0);
    if (convert_src0 && contiguous_quantized_src0) {
        if constexpr (std::is_same_v<compute_t, half>) {
            to_compute = ggml_get_to_fp16_cuda(src0->type);
        } else if constexpr (std::is_same_v<compute_t, nv_bfloat16>) {
            to_compute = ggml_get_to_bf16_cuda(src0->type);
        } else {
            to_compute = ggml_get_to_fp32_cuda(src0->type);
        }
    } else if (convert_src0) {
        if constexpr (std::is_same_v<compute_t, half>) {
            to_compute_nc = ggml_get_to_fp16_nc_cuda(src0->type);
        } else if constexpr (std::is_same_v<compute_t, nv_bfloat16>) {
            to_compute_nc = ggml_get_to_bf16_nc_cuda(src0->type);
        } else {
            to_compute_nc = ggml_get_to_fp32_nc_cuda(src0->type);
        }
    }

    GGML_ASSERT(!convert_src0 || (contiguous_quantized_src0 ? to_compute != nullptr : to_compute_nc != nullptr));
    GGML_ASSERT((src1->type == GGML_TYPE_F32 || src1->type == target_type) &&
        dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00 && ne1 == ne10);
    GGML_ASSERT(ne2 % src0->ne[2] == 0 && ne3 % src0->ne[3] == 0);
    GGML_ASSERT(ne2 == src1->ne[2] && ne3 == src1->ne[3]);

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;
    const bool src1_T = ggml_is_transposed(src1);
    const bool convert_src1 = src1->type != target_type ||
        (src1_T ? nb11 : nb10) != sizeof(compute_t) ||
        (src1_T ? nb10 : nb11) % sizeof(compute_t) != 0;
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || !convert_src1);
    const cublasOperation_t src1_cublas_op = convert_src1 ? CUBLAS_OP_T :
        (src1_T ? CUBLAS_OP_N : CUBLAS_OP_T);
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    const int64_t ldc = nb1 / sizeof(float);

    if constexpr (std::is_same_v<compute_t, float>) {
        if (!convert_src0) {
            // F32 src0 and dst are passed directly to cuBLAS even when src1
            // needs conversion, so their matrix strides must be representable
            // as float-element strides on every F32 path.
            GGML_ASSERT(nb00 == sizeof(float));
            GGML_ASSERT(nb01 % sizeof(float) == 0);
            GGML_ASSERT(nb0 == sizeof(float));
            GGML_ASSERT(nb1 % sizeof(float) == 0);
        }
    }

    // F32 x F32 -> F32 needs no conversion workspace when src1's inner stride
    // is cuBLAS-compatible. Batch independent GEMMs across dimensions 2 and 3.
    if constexpr (std::is_same_v<compute_t, float>) {
        if (!convert_src0 && !convert_src1) {
            // These batch byte strides are converted to float-element strides
            // below. Check only dimensions whose strides are actually used.
            GGML_ASSERT(ne02 <= 1 || nb02 % sizeof(float) == 0);
            GGML_ASSERT(ne03 <= 1 || nb03 % sizeof(float) == 0);
            GGML_ASSERT(ne2 <= 1 || nb12 % sizeof(float) == 0);
            GGML_ASSERT(ne3 <= 1 || nb13 % sizeof(float) == 0);
            GGML_ASSERT(ne2 <= 1 || nb2 % sizeof(float) == 0);
            GGML_ASSERT(ne3 <= 1 || nb3 % sizeof(float) == 0);

            const float * src0_d = (const float *) src0->data;
            const float * src1_d = (const float *) src1->data;
            float * dst_d = (float *) dst->data;

            // cublasSgemmBatched receives matrix pointers from device memory and
            // cannot validate their alignment on the host. Fall back to one GEMM
            // per matrix when any pointer or used batch stride is not 16-byte aligned.
            const bool batch_aligned =
                (uintptr_t) src0_d % 16 == 0 && (ne02 == 1 || nb02 % 16 == 0) && (ne03 == 1 || nb03 % 16 == 0) &&
                (uintptr_t) src1_d % 16 == 0 && (ne12 == 1 || nb12 % 16 == 0) && (ne13 == 1 || nb13 % 16 == 0) &&
                (uintptr_t)  dst_d % 16 == 0 && (ne2  == 1 || nb2  % 16 == 0) && (ne3  == 1 || nb3  % 16 == 0);

            const int64_t lda = nb01 / sizeof(float);
            int64_t ldb = (src1_T ? nb10 : nb11) / sizeof(float);
            // With a single row or column, the strides do not reveal whether
            // src1 is transposed, but cuBLAS still checks the leading dimension.
            if ((src1_T ? ne10 : ne11) == 1) {
                ldb = std::max(ldb, src1_T ? ne11 : ne10);
            }

            const size_t s02 = nb02 / sizeof(float);
            const size_t s03 = nb03 / sizeof(float);
            const size_t s12 = nb12 / sizeof(float);
            const size_t s13 = nb13 / sizeof(float);
            const size_t s2 = nb2 / sizeof(float);
            const size_t s3 = nb3 / sizeof(float);

            GGML_ASSERT(ne2 > 0 && ne3 > 0);
            GGML_ASSERT(ne2 <= std::numeric_limits<int>::max() / ne3);
            GGML_ASSERT(ne0 <= std::numeric_limits<int>::max());
            GGML_ASSERT(ne1 <= std::numeric_limits<int>::max());
            GGML_ASSERT(ne01 <= std::numeric_limits<int>::max());
            GGML_ASSERT(lda <= std::numeric_limits<int>::max());
            GGML_ASSERT(ldb <= std::numeric_limits<int>::max());
            GGML_ASSERT(ldc <= std::numeric_limits<int>::max());

            if (dps2 == 1 && ne2 > 1) {
                // src0 has a uniform stride along dim 2; batch the inner loop.
                const int batch_count = (int) ne2;
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        (int) ne0, (int) ne1, (int) ne01,
                        &alpha, src0_d + (i3 / dps3) * s03, (int) lda, (long long) s02,
                                src1_d +  i3          * s13, (int) ldb, (long long) s12,
                        &beta,  dst_d  +  i3          * s3,  (int) ldc, (long long) s2,
                        batch_count));
                }
            } else if ((ne2 > 1 || ne3 > 1) && batch_aligned) {
                // Broadcasting src0 can produce non-uniform batch strides.
                const int batch_count = (int) (ne2 * ne3);
                ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
                ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
                ggml_cuda_pool_alloc<float *> ptrs_c(ctx.pool(), batch_count);

                const dim3 block_dims(16, 16);
                const dim3 grid_dims(
                    (ne2 + block_dims.x - 1) / block_dims.x,
                    (ne3 + block_dims.y - 1) / block_dims.y);
                k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
                    src0_d, src1_d, dst_d,
                    ptrs_a.ptr, ptrs_b.ptr, ptrs_c.ptr,
                    ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
                CUDA_CHECK(cudaGetLastError());

                CUBLAS_CHECK(cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                    (int) ne0, (int) ne1, (int) ne01,
                    &alpha, ptrs_a.ptr, (int) lda,
                            ptrs_b.ptr, (int) ldb,
                    &beta,  ptrs_c.ptr, (int) ldc,
                    batch_count));
            } else {
                // One GEMM per matrix also handles misaligned pointer-array batches.
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    for (int64_t i2 = 0; i2 < ne2; ++i2) {
                        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                            (int) ne0, (int) ne1, (int) ne01,
                            &alpha, src0_d + (i3 / dps3) * s03 + (i2 / dps2) * s02, (int) lda,
                                    src1_d +  i3          * s13 +  i2          * s12, (int) ldb,
                            &beta,  dst_d  +  i3          * s3  +  i2          * s2,  (int) ldc));
                    }
                }
            }
            return;
        }
    }

    constexpr size_t workspace_max = 64ull * 1024 * 1024;
    const int64_t elements_per_row = (convert_src0 ? ne00 : 0) + (convert_src1 ? ne10 : 0);
    const int64_t rows_per_tile = elements_per_row == 0 ? ne01 : std::max<int64_t>(1,
        std::min<int64_t>(ne01, workspace_max / (sizeof(compute_t) * elements_per_row)));
    const int64_t src0_tile_elements = convert_src0 ? ne00 * rows_per_tile : 0;
    const int64_t src1_tile_elements = convert_src1 ? ne10 * rows_per_tile : 0;
    ggml_cuda_pool_alloc<compute_t> workspace(ctx.pool());
    if (src0_tile_elements + src1_tile_elements > 0) {
        workspace.alloc(src0_tile_elements + src1_tile_elements);
    }
    compute_t * src0_temp = convert_src0 ? workspace.ptr : nullptr;
    compute_t * src1_temp = convert_src1 ? workspace.ptr + src0_tile_elements : nullptr;
    ggml_cuda_pool_alloc<unsigned int> absmax(ctx.pool());
    ggml_cuda_pool_alloc<float> scales(ctx.pool());
    if constexpr (std::is_same_v<compute_t, half>) {
        if (src1->type == GGML_TYPE_F32) {
            absmax.alloc(1);
        }
        scales.alloc(4);
    }

    const int threads = 256;
    const size_t compute_size = sizeof(compute_t);
    const int64_t lda = convert_src0 ? ne00 : nb01 / compute_size;
    int64_t ldb = convert_src1 ? ne10 :
        (src1_T ? nb10 : nb11) / sizeof(compute_t);
    // Converted src1 tiles are contiguous and already have a valid leading
    // dimension. Apply the cuBLAS minimum only when src1 is passed directly.
    if (!convert_src1 && (src1_T ? ne10 : ne11) == 1) {
        ldb = std::max(ldb, src1_T ? ne11 : ne10);
    }
#if !defined(GGML_USE_HGGC)
    cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;
#endif // !GGML_USE_HGGC
    if constexpr (std::is_same_v<compute_t, half>) {
#if defined(GGML_USE_HGGC)
        GGML_ABORT("HGGC does not support device scalar GEMM parameters");
#else
        CUBLAS_CHECK(cublasGetPointerMode(handle, &pointer_mode));
        CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
#endif // GGML_USE_HGGC
        if (src1->type == target_type) {
            out_prod_set_preconverted_scales<<<1, 1, 0, stream>>>(
                preconverted_src1_scale, scales.ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const char * src0_batch = (const char *) src0->data +
                (i2 / dps2) * nb02 + (i3 / dps3) * nb03;
            const char * src1_batch = (const char *) src1->data + i2 * nb12 + i3 * nb13;
            float * dst_batch = (float *) ((char *) dst->data + i2 * nb2 + i3 * nb3);

            if constexpr (std::is_same_v<compute_t, half>) {
                if (src1->type == GGML_TYPE_F32) {
                    CUDA_CHECK(cudaMemsetAsync(absmax.ptr, 0, sizeof(unsigned int), stream));
                    const int nblocks = (int) std::min<int64_t>(ne11, 4096);
                    out_prod_absmax_src1<<<nblocks, threads, 0, stream>>>(
                        src1_batch, ne11, ne10, nb10, nb11, absmax.ptr);
                    CUDA_CHECK(cudaGetLastError());
                    out_prod_compute_scales<<<1, 1, 0, stream>>>(absmax.ptr, scales.ptr);
                    CUDA_CHECK(cudaGetLastError());
                }
            }

            for (int64_t row_begin = 0; row_begin < ne01; row_begin += rows_per_tile) {
                const int64_t n_rows = std::min<int64_t>(rows_per_tile, ne01 - row_begin);
                const char * src0_tile = src0_batch + row_begin * nb01;
                const char * src1_tile = src1_batch + row_begin * nb11;
                const compute_t * src0_data;
                const compute_t * src1_data;
                if (convert_src0) {
                    if (contiguous_quantized_src0) {
                        to_compute(src0_tile, src0_temp, ne00 * n_rows, stream);
                    } else {
                        to_compute_nc(src0_tile, src0_temp, ne00, n_rows, 1, 1,
                            nb01 / ggml_type_size(src0->type), 0, 0, stream);
                    }
                    src0_data = src0_temp;
                } else {
                    src0_data = (const compute_t *) src0_tile;
                }

                if (convert_src1) {
                    const int64_t src1_elements = ne10 * n_rows;
                    out_prod_convert_src1_tile<<<
                        (src1_elements + threads - 1) / threads, threads, 0, stream>>>(
                            src1_tile, src1_temp, ne10, n_rows, nb10, nb11,
                            std::is_same_v<compute_t, half> ? scales.ptr : nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    src1_data = src1_temp;
                } else {
                    src1_data = (const compute_t *) src1_tile;
                }

                const bool overwrite = row_begin == 0 && !accumulate;
                const float beta = overwrite ? 0.0f : 1.0f;
                if constexpr (std::is_same_v<compute_t, float>) {
                    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                        static_cast<int>(ne00), static_cast<int>(ne10), static_cast<int>(n_rows),
                        &alpha, src0_data, static_cast<int>(lda),
                                src1_data, static_cast<int>(ldb),
                        &beta, dst_batch, static_cast<int>(ldc)));
                } else if constexpr (std::is_same_v<compute_t, half>) {
                    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, src1_cublas_op,
                        static_cast<int>(ne00), static_cast<int>(ne10), static_cast<int>(n_rows),
                        scales.ptr + 1, src0_data, data_type, static_cast<int>(lda),
                                        src1_data, data_type, static_cast<int>(ldb),
                        scales.ptr + (overwrite ? 2 : 3), dst_batch, CUDA_R_32F, static_cast<int>(ldc),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                } else {
                    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, src1_cublas_op,
                        static_cast<int>(ne00), static_cast<int>(ne10), static_cast<int>(n_rows),
                        &alpha, src0_data, data_type, static_cast<int>(lda),
                                src1_data, data_type, static_cast<int>(ldb),
                        &beta, dst_batch, CUDA_R_32F, static_cast<int>(ldc),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }
        }
    }

    if constexpr (std::is_same_v<compute_t, half>) {
#if !defined(GGML_USE_HGGC)
        CUBLAS_CHECK(cublasSetPointerMode(handle, pointer_mode));
#endif // !GGML_USE_HGGC
    }
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool accumulate) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_prec precision = ggml_prec_get_src(dst, 1);

    if (precision == GGML_PREC_F32) {
        ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
        return;
    }
    if (precision == GGML_PREC_F16) {
#if defined(GGML_USE_HGGC)
        ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
#else
        if (fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
            ggml_cuda_out_prod_lowp<half>(ctx, dst, CUDA_R_16F, accumulate);
        } else {
            ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
        }
#endif // GGML_USE_HGGC
        return;
    }
    if (precision == GGML_PREC_BF16) {
        if (fast_bf16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
            ggml_cuda_out_prod_lowp<nv_bfloat16>(ctx, dst, CUDA_R_16BF, accumulate);
        } else {
            ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
        }
        return;
    }

    if (src0->type == GGML_TYPE_BF16) {
        ggml_cuda_out_prod_lowp<nv_bfloat16>(ctx, dst, CUDA_R_16BF, accumulate);
        return;
    }
    if (src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) {
#if defined(GGML_USE_HGGC)
        ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
#else
        ggml_cuda_out_prod_lowp<half>(ctx, dst, CUDA_R_16F, accumulate);
#endif // GGML_USE_HGGC
        return;
    }

    ggml_cuda_out_prod_lowp<float>(ctx, dst, CUDA_R_32F, accumulate);
}

void ggml_cuda_out_prod_f16_scaled(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool accumulate,
        const float * src1_scale) {
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F16 || ggml_is_quantized(dst->src[0]->type));
    GGML_ASSERT(fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc));
#if defined(GGML_USE_HGGC)
    GGML_UNUSED(accumulate);
    GGML_UNUSED(src1_scale);
    GGML_ABORT("HGGC does not support scaled F16 output products");
#else
    ggml_cuda_out_prod_lowp<half>(ctx, dst, CUDA_R_16F, accumulate, src1_scale);
#endif // GGML_USE_HGGC
}

template<typename src_t, typename lowp_t>
static __global__ void out_prod_id_gather_kernel(
        const src_t * __restrict__ src, lowp_t * __restrict__ dst,
        const int32_t * __restrict__ route_indices,
        const int64_t n_cols, const int64_t n_tokens,
        const uint3 n_expert_used_fdv,
        const int64_t stride_exp, const int64_t stride_tok,
        const float * scale) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_cols) {
        return;
    }

    for (int64_t token_i = blockIdx.y; token_i < n_tokens; token_i += gridDim.y) {
        const uint32_t flat = static_cast<uint32_t>(route_indices[token_i]);
        const uint2 route = fast_div_modulo(flat, n_expert_used_fdv);
        const int64_t expert_slot = route.y;
        const int64_t token = route.x;
        const int64_t src_offset = expert_slot * stride_exp + token * stride_tok + col;
        const int64_t dst_offset = token_i * n_cols + col;
        const src_t value = src[src_offset];

        if constexpr (std::is_same_v<src_t, float> && std::is_same_v<lowp_t, half>) {
            dst[dst_offset] = ggml_cuda_cast<lowp_t>(value * (scale == nullptr ? 1.0f : *scale));
        } else {
            dst[dst_offset] = ggml_cuda_cast<lowp_t>(value);
        }
    }
}

// Each thread gathers four adjacent columns. The host only selects this kernel
// when the base and row strides satisfy the float4 or paired-half2 alignment requirements.
template<typename src_t, typename lowp_t>
static __global__ void out_prod_id_gather_vec4_kernel(
        const src_t * __restrict__ src, lowp_t * __restrict__ dst,
        const int32_t * __restrict__ route_indices,
        const int64_t n_cols, const int64_t n_tokens,
        const uint3 n_expert_used_fdv,
        const int64_t stride_exp, const int64_t stride_tok,
        const float * scale) {
    const int64_t col = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (col + 3 >= n_cols) {
        return;
    }

    for (int64_t token_i = blockIdx.y; token_i < n_tokens; token_i += gridDim.y) {
        const uint32_t flat = static_cast<uint32_t>(route_indices[token_i]);
        const uint2 route = fast_div_modulo(flat, n_expert_used_fdv);
        const int64_t src_offset = (int64_t) route.y * stride_exp + (int64_t) route.x * stride_tok + col;
        const int64_t dst_offset = token_i * n_cols + col;

        float2 v01;
        float2 v23;
        if constexpr (std::is_same_v<src_t, float>) {
            const float4 v = *reinterpret_cast<const float4 *>(src + src_offset);
            v01 = make_float2(v.x, v.y);
            v23 = make_float2(v.z, v.w);
        } else {
            static_assert(std::is_same_v<src_t, half>);
            const half2 * src_h2 = reinterpret_cast<const half2 *>(src + src_offset);
            v01 = __half22float2(src_h2[0]);
            v23 = __half22float2(src_h2[1]);
        }

        if constexpr (std::is_same_v<lowp_t, half>) {
            if constexpr (std::is_same_v<src_t, half>) {
                half2 * dst_h2 = reinterpret_cast<half2 *>(dst + dst_offset);
                const half2 * src_h2 = reinterpret_cast<const half2 *>(src + src_offset);
                dst_h2[0] = src_h2[0];
                dst_h2[1] = src_h2[1];
            } else {
                const float factor = scale == nullptr ? 1.0f : *scale;
                half2 * dst_h2 = reinterpret_cast<half2 *>(dst + dst_offset);
                dst_h2[0] = __floats2half2_rn(v01.x * factor, v01.y * factor);
                dst_h2[1] = __floats2half2_rn(v23.x * factor, v23.y * factor);
            }
        } else if constexpr (std::is_same_v<lowp_t, nv_bfloat16>) {
#ifdef GGML_USE_MUSA
            dst[dst_offset + 0] = ggml_cuda_cast<nv_bfloat16>(v01.x);
            dst[dst_offset + 1] = ggml_cuda_cast<nv_bfloat16>(v01.y);
            dst[dst_offset + 2] = ggml_cuda_cast<nv_bfloat16>(v23.x);
            dst[dst_offset + 3] = ggml_cuda_cast<nv_bfloat16>(v23.y);
#else
            nv_bfloat162 * dst_bf162 = reinterpret_cast<nv_bfloat162 *>(dst + dst_offset);
            dst_bf162[0] = __float22bfloat162_rn(v01);
            dst_bf162[1] = __float22bfloat162_rn(v23);
#endif // GGML_USE_MUSA
        } else {
            float4 * dst_f4 = reinterpret_cast<float4 *>(dst + dst_offset);
            *dst_f4 = make_float4(v01.x, v01.y, v23.x, v23.y);
        }
    }
}

template<typename src0_t, typename lowp_t>
static void ggml_cuda_out_prod_id_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int32_t * route_indices,
        const std::vector<ggml_cuda_mm_id_tile_spec> & expert_ranges_host,
        const size_t max_expert_tokens,
        const cudaDataType_t data_type, const float * scale) {
    const int64_t cols = src0->ne[0];
    const int64_t n_expert_used = src0->ne[1];
    const int64_t rows = src1->ne[0];

    const int64_t src0_type_size = ggml_type_size(src0->type);
    const int64_t a_stride_exp = src0->nb[1] / src0_type_size;
    const int64_t a_stride_tok = src0->nb[2] / src0_type_size;
    const int64_t b_stride_exp = src1->nb[1] / sizeof(float);
    const int64_t b_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t dst_stride_e = dst->nb[2] / sizeof(float);

    if (max_expert_tokens == 0) {
        return;
    }

    GGML_ASSERT(cols > 0 && rows > 0);
    GGML_ASSERT(cols <= std::numeric_limits<int>::max());
    GGML_ASSERT(rows <= std::numeric_limits<int>::max());

    constexpr size_t workspace_max = 64ull * 1024 * 1024;
    const size_t bytes_per_expert_token = sizeof(lowp_t) *
        (static_cast<size_t>(cols) + static_cast<size_t>(rows));
    GGML_ASSERT(bytes_per_expert_token > 0);
    const size_t max_tile_capacity = std::max<size_t>(1,
        std::min(max_expert_tokens, workspace_max / bytes_per_expert_token));
    GGML_ASSERT(max_tile_capacity <= static_cast<size_t>(std::numeric_limits<int>::max()));

    const size_t a_max_elements = static_cast<size_t>(cols) * max_tile_capacity;
    const size_t b_max_elements = static_cast<size_t>(rows) * max_tile_capacity;
    ggml_cuda_pool_alloc<lowp_t> a_gathered(ctx.pool(), a_max_elements);
    ggml_cuda_pool_alloc<lowp_t> b_gathered(ctx.pool(), b_max_elements);

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const float alpha = 1.0f;
    const float beta = 1.0f;
#if defined(GGML_USE_HGGC)
    static_assert(!std::is_same_v<lowp_t, half>, "HGGC does not support device scalar GEMM parameters");
#else
    cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;
    CUBLAS_CHECK(cublasGetPointerMode(handle, &pointer_mode));
    const cublasPointerMode_t target_pointer_mode =
        std::is_same_v<lowp_t, half> ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST;
    if (pointer_mode != target_pointer_mode) {
        CUBLAS_CHECK(cublasSetPointerMode(handle, target_pointer_mode));
    }
#endif // GGML_USE_HGGC

    const float * gemm_alpha = &alpha;
    const float * gemm_beta = &beta;
    if constexpr (std::is_same_v<lowp_t, half>) {
        GGML_ASSERT(scale != nullptr);
        // B is gathered as scale * src1; undo that factor in GEMM while accumulating tiles.
        gemm_alpha = scale + 1;
        gemm_beta = scale + 2;
    }

    const src0_t * a_base = (const src0_t *) src0->data;
    const float * b_base = (const float *) src1->data;
    float * d_base = (float *) dst->data;

    const uint3 n_expert_used_fdv = init_fastdiv_values(static_cast<uint64_t>(n_expert_used));
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    constexpr int max_grid_y = 65535;

    const bool vectorized_a = cols >= 4 * warp_size && src0->nb[0] == sizeof(src0_t) &&
        cols % 4 == 0 && a_stride_exp % 4 == 0 && a_stride_tok % 4 == 0 &&
        reinterpret_cast<uintptr_t>(a_base) % 16 == 0;
    const bool vectorized_b = rows >= 4 * warp_size && src1->nb[0] == sizeof(float) &&
        rows % 4 == 0 && b_stride_exp % 4 == 0 && b_stride_tok % 4 == 0 &&
        reinterpret_cast<uintptr_t>(b_base) % 16 == 0;
    const auto gather_threads = [warp_size](const int64_t width, const bool vectorized) {
        const int64_t elements_per_thread = vectorized ? 4 : 1;
        const int64_t work_items = (width + elements_per_thread - 1) / elements_per_thread;
        const int64_t n_warps = std::max<int64_t>(1, (work_items + warp_size - 1) / warp_size);
        return static_cast<int>(std::min<int64_t>(256, n_warps * warp_size));
    };
    const int threads_a = gather_threads(cols, vectorized_a);
    const int threads_b = gather_threads(rows, vectorized_b);

    for (size_t expert = 0; expert < expert_ranges_host.size(); ++expert) {
        const ggml_cuda_mm_id_tile_spec & range = expert_ranges_host[expert];
        const size_t expert_routes = static_cast<size_t>(range.col_high - range.col_low);
        if (expert_routes == 0) {
            continue;
        }

        const int64_t dst_offset = static_cast<int64_t>(expert) * dst_stride_e;
        for (size_t token_begin = 0; token_begin < expert_routes; token_begin += max_tile_capacity) {
            const int64_t tile_routes = static_cast<int64_t>(
                std::min(max_tile_capacity, expert_routes - token_begin));
            const dim3 grid_a(
                static_cast<unsigned int>(vectorized_a
                    ? (cols + 4 * threads_a - 1) / (4 * threads_a)
                    : (cols + threads_a - 1) / threads_a),
                static_cast<unsigned int>(std::min<int64_t>(tile_routes, max_grid_y)));
            const dim3 grid_b(
                static_cast<unsigned int>(vectorized_b
                    ? (rows + 4 * threads_b - 1) / (4 * threads_b)
                    : (rows + threads_b - 1) / threads_b),
                static_cast<unsigned int>(std::min<int64_t>(tile_routes, max_grid_y)));
            const int32_t * tile_routes_ptr = route_indices + range.col_low + token_begin;

            if (vectorized_a) {
                out_prod_id_gather_vec4_kernel<src0_t, lowp_t><<<grid_a, threads_a, 0, stream>>>(
                    a_base, a_gathered.ptr, tile_routes_ptr, cols, tile_routes,
                    n_expert_used_fdv, a_stride_exp, a_stride_tok, nullptr);
            } else {
                out_prod_id_gather_kernel<src0_t, lowp_t><<<grid_a, threads_a, 0, stream>>>(
                    a_base, a_gathered.ptr, tile_routes_ptr, cols, tile_routes,
                    n_expert_used_fdv, a_stride_exp, a_stride_tok, nullptr);
            }

            if (vectorized_b) {
                out_prod_id_gather_vec4_kernel<float, lowp_t><<<grid_b, threads_b, 0, stream>>>(
                    b_base, b_gathered.ptr, tile_routes_ptr, rows, tile_routes,
                    n_expert_used_fdv, b_stride_exp, b_stride_tok, scale);
            } else {
                out_prod_id_gather_kernel<float, lowp_t><<<grid_b, threads_b, 0, stream>>>(
                    b_base, b_gathered.ptr, tile_routes_ptr, rows, tile_routes,
                    n_expert_used_fdv, b_stride_exp, b_stride_tok, scale);
            }
            CUDA_CHECK(cudaGetLastError());

            if constexpr (std::is_same_v<lowp_t, float>) {
                CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    static_cast<int>(cols), static_cast<int>(rows), static_cast<int>(tile_routes),
                    gemm_alpha, (const float *) a_gathered.ptr, static_cast<int>(cols),
                            (const float *) b_gathered.ptr, static_cast<int>(rows),
                    gemm_beta, d_base + dst_offset, static_cast<int>(cols)));
            } else {
                CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    static_cast<int>(cols), static_cast<int>(rows), static_cast<int>(tile_routes),
                    gemm_alpha, a_gathered.ptr, data_type, static_cast<int>(cols),
                            b_gathered.ptr, data_type, static_cast<int>(rows),
                    gemm_beta, d_base + dst_offset, CUDA_R_32F, static_cast<int>(cols),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }

#if !defined(GGML_USE_HGGC)
    if (pointer_mode != target_pointer_mode) {
        CUBLAS_CHECK(cublasSetPointerMode(handle, pointer_mode));
    }
#endif // !GGML_USE_HGGC
}

template<typename lowp_t>
static void ggml_cuda_out_prod_id_compute(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int32_t * route_indices,
        const std::vector<ggml_cuda_mm_id_tile_spec> & expert_ranges_host,
        const size_t max_expert_tokens,
        const cudaDataType_t data_type, const float * scale) {
    if (src0->type == GGML_TYPE_F16) {
        ggml_cuda_out_prod_id_impl<half, lowp_t>(
            ctx, src0, src1, dst, route_indices, expert_ranges_host,
            max_expert_tokens, data_type, scale);
    } else {
        GGML_ASSERT(src0->type == GGML_TYPE_F32);
        ggml_cuda_out_prod_id_impl<float, lowp_t>(
            ctx, src0, src1, dst, route_indices, expert_ranges_host,
            max_expert_tokens, data_type, scale);
    }
}

void ggml_cuda_out_prod_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t n_exp_used = src0->ne[1];
    const int64_t n_tokens   = src0->ne[2];
    const int64_t n_expert   = dst->ne[2];

    GGML_ASSERT(ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(ids->nb[1] % sizeof(int32_t) == 0);
    GGML_ASSERT(ids->ne[0] == n_exp_used && ids->ne[1] == n_tokens);
    GGML_ASSERT(src1->ne[1] == n_exp_used && src1->ne[2] == n_tokens);
    GGML_ASSERT(n_exp_used >= 0 && n_tokens >= 0);
    GGML_ASSERT(n_exp_used == 0 || n_tokens <= std::numeric_limits<int64_t>::max() / n_exp_used);
    const int64_t n_routes = n_exp_used * n_tokens;
    GGML_ASSERT(n_routes <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(n_expert > 0 && n_expert <= std::numeric_limits<int>::max());
    GGML_ASSERT(n_tokens < (1 << 22) && n_exp_used < (1 << 10));
    GGML_ASSERT(ids->nb[1] / sizeof(int32_t) <= std::numeric_limits<int>::max());

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));

    if (n_routes == 0) {
        return;
    }

    ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool());
    const bool ids_on_device = ids->buffer && !ggml_backend_buffer_is_host(ids->buffer);
    const int32_t * ids_ptr = (const int32_t *) ids->data;
    if (!ids_on_device) {
        ids_device.alloc(ggml_nbytes(ids) / sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(ids_device.ptr, ids->data, ggml_nbytes(ids),
            cudaMemcpyHostToDevice, stream));
        ids_ptr = ids_device.ptr;
    }

    ggml_cuda_pool_alloc<int32_t> route_indices(ctx.pool(), static_cast<size_t>(n_routes));
    ggml_cuda_pool_alloc<int32_t> ids_src(ctx.pool(), static_cast<size_t>(n_routes));
    const size_t n_tile_specs = static_cast<size_t>(n_expert + 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), n_tile_specs);
    std::vector<ggml_cuda_mm_id_tile_spec> expert_ranges_host;
    std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> expert_tiles_host;
    std::vector<int32_t> expert_offsets_host;
    ggml_cuda_launch_and_collect_mm_id_expert_ranges(
        ids_ptr, ids_src.ptr, route_indices.ptr, tile_spec.ptr, n_tile_specs,
        static_cast<int>(n_expert), static_cast<int>(n_tokens),
        static_cast<int>(n_exp_used), static_cast<int>(n_exp_used),
        static_cast<int>(n_routes), static_cast<int>(ids->nb[1] / sizeof(int32_t)),
        static_cast<int>(n_exp_used), false, true, stream,
        &expert_ranges_host, expert_tiles_host, expert_offsets_host);

    size_t max_expert_tokens = 0;
    size_t total_active_routes = 0;
    for (const ggml_cuda_mm_id_tile_spec & range : expert_ranges_host) {
        GGML_ASSERT(range.col_high <= n_routes);
        const size_t expert_routes = static_cast<size_t>(range.col_high - range.col_low);
        max_expert_tokens = std::max(max_expert_tokens, expert_routes);
        total_active_routes += expert_routes;
    }

    GGML_ASSERT(expert_offsets_host.back() <= n_routes);
    GGML_ASSERT(total_active_routes <= static_cast<size_t>(n_routes));
    if (total_active_routes == 0) {
        return;
    }

    const ggml_prec precision = ggml_prec_get_src(dst, 1);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
#if defined(GGML_USE_HGGC)
    const bool use_fp16 = false;
#else
    const bool use_fp16 = (src0->type == GGML_TYPE_F16 || precision == GGML_PREC_F16) &&
        fast_fp16_hardware_available(cc);
#endif // GGML_USE_HGGC
    const bool use_bf16 = precision == GGML_PREC_BF16 && fast_bf16_hardware_available(cc);

    if (use_fp16) {
        ggml_cuda_pool_alloc<unsigned int> absmax(ctx.pool(), 1);
        ggml_cuda_pool_alloc<float> scales(ctx.pool(), 3);
        ggml_cuda_f16_scale_init(src1, absmax.ptr, scales.ptr, stream, true);
        ggml_cuda_out_prod_id_compute<half>(ctx, src0, src1, dst,
            route_indices.ptr, expert_ranges_host, max_expert_tokens,
            CUDA_R_16F, scales.ptr);
        return;
    }
    if (use_bf16) {
        ggml_cuda_out_prod_id_compute<nv_bfloat16>(ctx, src0, src1, dst,
            route_indices.ptr, expert_ranges_host, max_expert_tokens,
            CUDA_R_16BF, nullptr);
        return;
    }

    ggml_cuda_out_prod_id_compute<float>(ctx, src0, src1, dst,
        route_indices.ptr, expert_ranges_host, max_expert_tokens,
        CUDA_R_32F, nullptr);

}

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2, const size_t s3) {
    const int64_t i2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3 * ne2 + i2;

    ptrs_a[idx] = src0_d + (i3 / dps3) * s03 + (i2 / dps2) * s02;
    ptrs_b[idx] = src1_d +  i3          * s13 +  i2          * s12;
    ptrs_c[idx] = dst_d  +  i3          * s3  +  i2          * s2;
}
