#pragma once

#include "common.cuh"

#ifdef GGML_CUDA_USE_CUB
#include <cub/version.cuh>
#include <cub/block/block_reduce.cuh>
#if CUB_VERSION >= 300000
#include <cuda/functional>
#endif // CUB_VERSION >= 300000
#endif // GGML_CUDA_USE_CUB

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

template <bool is_contiguous, int n_warps>
static __global__ void ggml_cuda_f16_scale_absmax_kernel(
        const char * __restrict__ src,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3,
        const int64_t n_elements, unsigned int * __restrict__ absmax_bits) {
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
    const int64_t ne01 = ne0 * ne1;
    const int64_t ne012 = ne01 * ne2;

    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < n_elements; i += stride) {
        float value;
        if constexpr (is_contiguous) {
            value = ((const float *) src)[i];
        } else {
            const int64_t i3 = i / ne012;
            const int64_t i2 = (i / ne01) % ne2;
            const int64_t i1 = (i / ne0) % ne1;
            const int64_t i0 = i % ne0;
            value = *(const float *) (src + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);
        }

        const float abs_value = fabsf(value);
        if (isfinite(abs_value)) {
            // Positive finite IEEE-754 floats are ordered by their unsigned bit representation.
            value_max = max(value_max, __float_as_uint(abs_value));
        }
    }

#ifdef GGML_CUDA_USE_CUB
    // CUB 3.0 removed cub::Max in favor of cuda::maximum.
    // Keep compatibility with CUB 2.x (CUDA 12.8 and earlier).
#if CUB_VERSION >= 300000
    const unsigned int block_max =
        BlockReduce(reduce_storage).Reduce(value_max, cuda::maximum<unsigned int>{});
#else
    const unsigned int block_max =
        BlockReduce(reduce_storage).Reduce(value_max, cub::Max());
#endif // CUB_VERSION >= 300000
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
template <bool is_contiguous>
static __global__ void ggml_cuda_f16_scale_convert_kernel(
        const char * __restrict__ src, half * __restrict__ dst,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3,
        const int64_t n_elements, const float * __restrict__ scale) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    const int64_t ne01 = ne0 * ne1;
    const int64_t ne012 = ne01 * ne2;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < n_elements; i += stride) {
        float value;
        if constexpr (is_contiguous) {
            value = ((const float *) src)[i];
        } else {
            const int64_t i3 = i / ne012;
            const int64_t i2 = (i / ne01) % ne2;
            const int64_t i1 = (i / ne0) % ne1;
            const int64_t i0 = i % ne0;
            value = *(const float *) (src + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);
        }
        dst[i] = __float2half_rn(value * *scale);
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
        ggml_cuda_f16_scale_absmax_kernel<true, n_warps><<<blocks, threads, 0, stream>>>(
            (const char *) src->data,
            src->ne[0], src->ne[1], src->ne[2],
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            n_elements, absmax_bits);
    } else {
        ggml_cuda_f16_scale_absmax_kernel<false, n_warps><<<blocks, threads, 0, stream>>>(
            (const char *) src->data,
            src->ne[0], src->ne[1], src->ne[2],
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            n_elements, absmax_bits);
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
        ggml_cuda_f16_scale_convert_kernel<true><<<blocks, threads, 0, stream>>>(
            (const char *) src->data, dst,
            src->ne[0], src->ne[1], src->ne[2],
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            n_elements, scale);
    } else {
        ggml_cuda_f16_scale_convert_kernel<false><<<blocks, threads, 0, stream>>>(
            (const char *) src->data, dst,
            src->ne[0], src->ne[1], src->ne[2],
            src->nb[0], src->nb[1], src->nb[2], src->nb[3],
            n_elements, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}
