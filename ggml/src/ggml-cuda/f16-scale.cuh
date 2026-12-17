#pragma once

#include "common.cuh"
#include "common-fastdiv.cuh"

#include "cub-compat.cuh"

// Return the power-of-two exponent that keeps round-to-nearest F16 conversion finite.
// For binary16, values at or above 65520 round to infinity; values below it can
// round to the largest finite value (65504).
static __device__ __forceinline__ int ggml_cuda_f16_scale_exponent(const unsigned int absmax_bits) {
    int exponent = 0;
    if (absmax_bits > 0u && absmax_bits < 0x7F800000u) {
        const int exp_adj = (int) ((absmax_bits + 0x00001000u) >> 23);
        exponent = max(-126, min(126, 142 - exp_adj));
    }
    return exponent;
}

static __device__ __forceinline__ void ggml_cuda_f16_scale_values(
        const unsigned int absmax_bits, float * scales) {
    const int exponent = ggml_cuda_f16_scale_exponent(absmax_bits);
    scales[0] = __uint_as_float((unsigned int) (127 + exponent) << 23);
    scales[1] = __uint_as_float((unsigned int) (127 - exponent) << 23);
}

template <bool is_contiguous, bool use_fast_div, int n_warps>
static __global__ void ggml_cuda_f16_scale_absmax_kernel(
        const char * __restrict__ src,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const int64_t n_elements, unsigned int * __restrict__ absmax_bits,
        const uint3 ne0_fdv, const uint3 ne1_fdv, const uint3 ne2_fdv) {
    static_assert(n_warps > 0 && n_warps <= WARP_SIZE,
        "The absmax kernel requires between 1 and 32 warps per block");
#ifdef GGML_CUDA_USE_CUB
    using BlockReduce = cub::BlockReduce<
        unsigned int, n_warps * WARP_SIZE, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
#else
    // Keep a warp-reduction fallback for backends/toolkits where CUB is unavailable.
    __shared__ unsigned int warp_max[n_warps];
#endif // GGML_CUDA_USE_CUB

    unsigned int value_max = 0;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if constexpr (is_contiguous) {
        const float * src_f32 = reinterpret_cast<const float *>(src);
        const uintptr_t src_address = reinterpret_cast<uintptr_t>(src_f32);
        int64_t prefix = (int64_t) (((16 - (src_address & 15)) & 15) / sizeof(float));
        prefix = prefix < n_elements ? prefix : n_elements;

        // Consume a short scalar prefix so every float4 load is 16-byte aligned.
        for (int64_t i = tid; i < prefix; i += stride) {
            const float abs_value = fabsf(src_f32[i]);
            if (isfinite(abs_value)) {
                value_max = max(value_max, __float_as_uint(abs_value));
            }
        }

        const int64_t n_vectors = (n_elements - prefix) / 4;
        const float4 * src_vec = reinterpret_cast<const float4 *>(src_f32 + prefix);
        for (int64_t i = tid; i < n_vectors; i += stride) {
            const float4 v = src_vec[i];
            const float values[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float abs_value = fabsf(values[j]);
                if (isfinite(abs_value)) {
                    value_max = max(value_max, __float_as_uint(abs_value));
                }
            }
        }

        // Handle the final one to three elements without an out-of-bounds vector load.
        const int64_t tail = prefix + n_vectors * 4;
        for (int64_t i = tail + tid; i < n_elements; i += stride) {
            const float abs_value = fabsf(src_f32[i]);
            if (isfinite(abs_value)) {
                value_max = max(value_max, __float_as_uint(abs_value));
            }
        }
    } else {
        for (int64_t i = tid; i < n_elements; i += stride) {
            int64_t i0;
            int64_t i1;
            int64_t i2;
            int64_t i3;
            if constexpr (use_fast_div) {
                const uint32_t flat = static_cast<uint32_t>(i);
                const uint2 d0 = fast_div_modulo(flat, ne0_fdv);
                const uint2 d1 = fast_div_modulo(d0.x, ne1_fdv);
                const uint2 d2 = fast_div_modulo(d1.x, ne2_fdv);
                i0 = d0.y;
                i1 = d1.y;
                i2 = d2.y;
                i3 = d2.x;
            } else {
                i0 = i % ne0;
                i1 = (i / ne0) % ne1;
                i2 = (i / (ne0 * ne1)) % ne2;
                i3 = i / (ne0 * ne1 * ne2);
            }
            const float value = *(const float *) (src + (size_t) i0 * nb0 +
                (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3);

            const float abs_value = fabsf(value);
            if (isfinite(abs_value)) {
                // Positive finite IEEE-754 floats are ordered by their unsigned bit representation.
                value_max = max(value_max, __float_as_uint(abs_value));
            }
        }
    }

#ifdef GGML_CUDA_USE_CUB
    const unsigned int block_max =
        BlockReduce(reduce_storage).Reduce(value_max, ggml_cuda_cub_max_op<unsigned int>{});
    if (threadIdx.x == 0 && block_max != 0) {
        atomicMax(absmax_bits, block_max);
    }
#else
    // Reduce within each warp, then store one maximum per warp.
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value_max = max(value_max, __shfl_xor_sync(0xffffffff, value_max, offset));
    }
    if (lane_id == 0) {
        warp_max[warp_id] = value_max;
    }
    __syncthreads();

    // The first warp reduces the per-warp maxima. No shared-memory atomics
    // are needed because each warp writes to a distinct location.
    if (warp_id == 0) {
        value_max = lane_id < n_warps ? warp_max[lane_id] : 0;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            value_max = max(value_max, __shfl_xor_sync(0xffffffff, value_max, offset));
        }
        if (lane_id == 0 && value_max != 0) {
            atomicMax(absmax_bits, value_max);
        }
    }
#endif // GGML_CUDA_USE_CUB
}

template <bool initialize_beta_one, bool initialize_beta_zero>
static __global__ void ggml_cuda_f16_scale_compute_kernel(
        const unsigned int * absmax_bits, float * scales) {
    ggml_cuda_f16_scale_values(*absmax_bits, scales);
    if constexpr (initialize_beta_one) {
        // OUT_PROD_ID accumulates multiple GEMM tiles and uses device pointer mode.
        scales[2] = 1.0f;
    }
    if constexpr (initialize_beta_zero) {
        // OUT_PROD uses this slot for the overwrite-mode beta.
        scales[3] = 0.0f;
    }
}

template <bool is_contiguous>
static __global__ void ggml_cuda_f16_scale_tensor_kernel(
        char * __restrict__ data,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3,
        const int64_t n_elements, const float * __restrict__ scale) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    const int64_t ne01 = ne0 * ne1;
    const int64_t ne012 = ne01 * ne2;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < n_elements; i += stride) {
        float * value;
        if constexpr (is_contiguous) {
            value = ((float *) data) + i;
        } else {
            const int64_t i3 = i / ne012;
            const int64_t i2 = (i / ne01) % ne2;
            const int64_t i1 = (i / ne0) % ne1;
            const int64_t i0 = i % ne0;
            value = (float *) (data + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);
        }
        *value *= *scale;
    }
}

// Convert an F32 tensor to F16 while applying the scale in the same pass.
template <bool is_contiguous, bool use_fast_div>
static __global__ void ggml_cuda_f16_scale_convert_kernel(
        const char * __restrict__ src, half * __restrict__ dst,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const int64_t n_elements, const float * __restrict__ scale,
        const uint3 ne0_fdv, const uint3 ne1_fdv, const uint3 ne2_fdv) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const float scale_value = *scale;

    if constexpr (is_contiguous) {
        const float * src_f32 = reinterpret_cast<const float *>(src);
        const uintptr_t src_address = reinterpret_cast<uintptr_t>(src_f32);
        int64_t prefix = (int64_t) (((16 - (src_address & 15)) & 15) / sizeof(float));
        prefix = prefix < n_elements ? prefix : n_elements;

        // A float4 load and two half2 stores are used only when both sides align.
        const bool dst_aligned =
            ((reinterpret_cast<uintptr_t>(dst + prefix) & (sizeof(half2) - 1)) == 0);
        if (dst_aligned) {
            for (int64_t i = tid; i < prefix; i += stride) {
                dst[i] = __float2half_rn(src_f32[i] * scale_value);
            }

            const int64_t n_vectors = (n_elements - prefix) / 4;
            const float4 * src_vec = reinterpret_cast<const float4 *>(src_f32 + prefix);
            half2 * dst_h2 = reinterpret_cast<half2 *>(dst + prefix);
            for (int64_t i = tid; i < n_vectors; i += stride) {
                const float4 v = src_vec[i];
                dst_h2[2 * i + 0] = __floats2half2_rn(v.x * scale_value, v.y * scale_value);
                dst_h2[2 * i + 1] = __floats2half2_rn(v.z * scale_value, v.w * scale_value);
            }

            const int64_t tail = prefix + n_vectors * 4;
            for (int64_t i = tail + tid; i < n_elements; i += stride) {
                dst[i] = __float2half_rn(src_f32[i] * scale_value);
            }
        } else {
            // A two-byte destination offset cannot be represented by half2 stores.
            for (int64_t i = tid; i < n_elements; i += stride) {
                dst[i] = __float2half_rn(src_f32[i] * scale_value);
            }
        }
    } else {
        for (int64_t i = tid; i < n_elements; i += stride) {
            int64_t i0;
            int64_t i1;
            int64_t i2;
            int64_t i3;
            if constexpr (use_fast_div) {
                const uint32_t flat = static_cast<uint32_t>(i);
                const uint2 d0 = fast_div_modulo(flat, ne0_fdv);
                const uint2 d1 = fast_div_modulo(d0.x, ne1_fdv);
                const uint2 d2 = fast_div_modulo(d1.x, ne2_fdv);
                i0 = d0.y;
                i1 = d1.y;
                i2 = d2.y;
                i3 = d2.x;
            } else {
                i0 = i % ne0;
                i1 = (i / ne0) % ne1;
                i2 = (i / (ne0 * ne1)) % ne2;
                i3 = i / (ne0 * ne1 * ne2);
            }
            const float value = *(const float *) (src + (size_t) i0 * nb0 +
                (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3);
            dst[i] = __float2half_rn(value * scale_value);
        }
    }
}

static void ggml_cuda_f16_scale_init(
        const ggml_tensor * src, unsigned int * absmax_bits, float * scales, cudaStream_t stream,
        bool initialize_beta_one = false, bool initialize_beta_zero = false) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    const int64_t n_elements = ggml_nelements(src);
    GGML_ASSERT(n_elements > 0);
    constexpr int threads = 256;
    static_assert(threads % WARP_SIZE == 0, "The absmax kernel requires full warps");
    constexpr int n_warps = threads / WARP_SIZE;
    const int blocks = (int) std::min<int64_t>((n_elements + threads - 1) / threads, 4096);
    CUDA_CHECK(cudaMemsetAsync(absmax_bits, 0, sizeof(unsigned int), stream));
    if (ggml_is_contiguous(src)) {
        const uint3 unused_fdv = make_uint3(0, 0, 1);
        ggml_cuda_f16_scale_absmax_kernel<true, true, n_warps><<<blocks, threads, 0, stream>>>(
            (const char *) src->data,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, absmax_bits, unused_fdv, unused_fdv, unused_fdv);
    } else if (n_elements <= std::numeric_limits<int32_t>::max()) {
        const uint3 ne0_fdv = init_fastdiv_values((uint64_t) src->ne[0]);
        const uint3 ne1_fdv = init_fastdiv_values((uint64_t) src->ne[1]);
        const uint3 ne2_fdv = init_fastdiv_values((uint64_t) src->ne[2]);
        ggml_cuda_f16_scale_absmax_kernel<false, true, n_warps><<<blocks, threads, 0, stream>>>(
            (const char *) src->data,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, absmax_bits, ne0_fdv, ne1_fdv, ne2_fdv);
    } else {
        const uint3 unused_fdv = make_uint3(0, 0, 0);
        ggml_cuda_f16_scale_absmax_kernel<false, false, n_warps><<<blocks, threads, 0, stream>>>(
            (const char *) src->data,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, absmax_bits, unused_fdv, unused_fdv, unused_fdv);
    }
    CUDA_CHECK(cudaGetLastError());
    if (initialize_beta_one && initialize_beta_zero) {
        ggml_cuda_f16_scale_compute_kernel<true, true><<<1, 1, 0, stream>>>(absmax_bits, scales);
    } else if (initialize_beta_one) {
        ggml_cuda_f16_scale_compute_kernel<true, false><<<1, 1, 0, stream>>>(absmax_bits, scales);
    } else if (initialize_beta_zero) {
        ggml_cuda_f16_scale_compute_kernel<false, true><<<1, 1, 0, stream>>>(absmax_bits, scales);
    } else {
        ggml_cuda_f16_scale_compute_kernel<false, false><<<1, 1, 0, stream>>>(absmax_bits, scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_f16_scale_tensor(
        ggml_tensor * tensor, const float * scale, cudaStream_t stream) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    const int64_t n_elements = ggml_nelements(tensor);
    if (n_elements == 0) {
        return;
    }
    constexpr int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_elements + threads - 1) / threads, 4096);
    if (ggml_is_contiguous(tensor)) {
        ggml_cuda_f16_scale_tensor_kernel<true><<<blocks, threads, 0, stream>>>(
            (char *) tensor->data,
            tensor->ne[0], tensor->ne[1], tensor->ne[2],
            tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
            n_elements, scale);
    } else {
        ggml_cuda_f16_scale_tensor_kernel<false><<<blocks, threads, 0, stream>>>(
            (char *) tensor->data,
            tensor->ne[0], tensor->ne[1], tensor->ne[2],
            tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
            n_elements, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_f16_scale_convert(
        const ggml_tensor * src, half * dst, const float * scale, cudaStream_t stream) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    const int64_t n_elements = ggml_nelements(src);
    if (n_elements == 0) {
        return;
    }
    constexpr int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_elements + threads - 1) / threads, 4096);
    if (ggml_is_contiguous(src)) {
        const uint3 unused_fdv = make_uint3(0, 0, 1);
        ggml_cuda_f16_scale_convert_kernel<true, true><<<blocks, threads, 0, stream>>>(
            (const char *) src->data, dst,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, scale, unused_fdv, unused_fdv, unused_fdv);
    } else if (n_elements <= std::numeric_limits<int32_t>::max()) {
        const uint3 ne0_fdv = init_fastdiv_values((uint64_t) src->ne[0]);
        const uint3 ne1_fdv = init_fastdiv_values((uint64_t) src->ne[1]);
        const uint3 ne2_fdv = init_fastdiv_values((uint64_t) src->ne[2]);
        ggml_cuda_f16_scale_convert_kernel<false, true><<<blocks, threads, 0, stream>>>(
            (const char *) src->data, dst,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, scale, ne0_fdv, ne1_fdv, ne2_fdv);
    } else {
        const uint3 unused_fdv = make_uint3(0, 0, 0);
        ggml_cuda_f16_scale_convert_kernel<false, false><<<blocks, threads, 0, stream>>>(
            (const char *) src->data, dst,
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            src->ne[0], src->ne[1], src->ne[2],
            n_elements, scale, unused_fdv, unused_fdv, unused_fdv);
    }
    CUDA_CHECK(cudaGetLastError());
}
