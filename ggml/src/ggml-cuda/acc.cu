#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "acc.cuh"

static __global__ void acc_f32(const float * x, const float * y, float * dst, const int64_t ne,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t s11, const int64_t s12, const int64_t s13, const int64_t offset) {
    const int64_t i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i >= ne) {
        return;
    }

    int64_t src1_idx = i - offset;

    int64_t tmp = src1_idx;
    const int64_t i13 = tmp / s13;
    tmp -= i13 * s13;
    const int64_t i12 = tmp / s12;
    tmp -= i12 * s12;
    const int64_t i11 = tmp / s11;
    tmp -= i11 * s11;
    const int64_t i10 = tmp;

    float val = x[i];
    if (src1_idx >= 0 && i10 < ne10 && i11 < ne11 && i12 < ne12 && i13 < ne13) {
        val += y[((i13*ne12 + i12) * ne11 + i11) * ne10 + i10];
    }
    dst[i] = val;
}

static void acc_f32_cuda(const float * x, const float * y, float * dst, const int64_t n_elements,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t s1, const int64_t s2, const int64_t s3, const int64_t offset, cudaStream_t stream) {
    const int num_blocks = (n_elements + CUDA_ACC_BLOCK_SIZE - 1) / CUDA_ACC_BLOCK_SIZE;
    acc_f32<<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(x, y, dst, n_elements, ne10, ne11, ne12, ne13, s1, s2, s3, offset);
}

static void acc_f32_strided_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_acc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *)  dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    if (!ggml_is_contiguous(src1)) {
        acc_f32_strided_cuda(ctx, dst);
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(dst->nb[0] == ggml_element_size(dst));
    GGML_ASSERT(ggml_is_contiguously_allocated(dst));

    const int64_t s1     = dst->op_params[0] / sizeof(float);
    const int64_t s2     = dst->op_params[1] / sizeof(float);
    const int64_t s3     = dst->op_params[2] / sizeof(float);
    const int64_t offset = dst->op_params[3] / sizeof(float);

    acc_f32_cuda(src0_d, src1_d, dst_d, ggml_nelements(dst), src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], s1, s2, s3, offset, stream);
}

// Handle non-contiguous src1 tensors with strided source accesses.
template<bool use_fast_div>
static __global__ void acc_f32_strided(const float * x, const float * y, float * dst, const int64_t ne,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t nb11, const int64_t nb12, const int64_t nb13,
        const int64_t s11, const int64_t s12, const int64_t s13, const int64_t offset,
        const uint3 fast_s13, const uint3 fast_s12, const uint3 fast_s11) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;

    if (i >= ne) {
        return;
    }

    const int64_t src1_idx = i - offset;
    float val = x[i];

    if (src1_idx >= 0) {
        int64_t i13;
        int64_t i12;
        int64_t i11;
        int64_t i10;

        if constexpr (use_fast_div) {
            const uint2 d13 = fast_div_modulo((uint32_t) src1_idx, fast_s13);
            const uint2 d12 = fast_div_modulo(d13.y, fast_s12);
            const uint2 d11 = fast_div_modulo(d12.y, fast_s11);

            i13 = d13.x;
            i12 = d12.x;
            i11 = d11.x;
            i10 = d11.y;
        } else {
            int64_t tmp = src1_idx;
            i13 = tmp / s13;
            tmp -= i13 * s13;
            i12 = tmp / s12;
            tmp -= i12 * s12;
            i11 = tmp / s11;
            tmp -= i11 * s11;
            i10 = tmp;
        }

        if (i10 < ne10 && i11 < ne11 && i12 < ne12 && i13 < ne13) {
            val += y[i10 + i11*nb11 + i12*nb12 + i13*nb13];
        }
    }

    dst[i] = val;
}

// Scatter-add is used for in-place updates and for the out-of-place fallback.
template<bool use_fast_div>
static __global__ void acc_f32_strided_scatter(const float * y, float * dst, const int64_t n_elements,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t nb11, const int64_t nb12, const int64_t nb13,
        const int64_t s1, const int64_t s2, const int64_t s3, const int64_t offset,
        const uint3 fast_ne10, const uint3 fast_ne11, const uint3 fast_ne12) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;

    if (i >= n_elements) {
        return;
    }

    int64_t i10;
    int64_t i11;
    int64_t i12;
    int64_t i13;

    if constexpr (use_fast_div) {
        const uint2 d10 = fast_ne10.z > (1u << 31)
            ? make_uint2(0, (uint32_t) i) : fast_div_modulo((uint32_t) i, fast_ne10);
        const uint2 d11 = fast_ne11.z > (1u << 31)
            ? make_uint2(0, d10.x) : fast_div_modulo(d10.x, fast_ne11);
        const uint2 d12 = fast_ne12.z > (1u << 31)
            ? make_uint2(0, d11.x) : fast_div_modulo(d11.x, fast_ne12);

        i10 = d10.y;
        i11 = d11.y;
        i12 = d12.y;
        i13 = d12.x;
    } else {
        i10 = i % ne10;
        i11 = (i / ne10) % ne11;
        i12 = (i / (ne10*ne11)) % ne12;
        i13 = i / (ne10*ne11*ne12);
    }

    dst[offset + i10 + i11*s1 + i12*s2 + i13*s3] +=
        y[i10 + i11*nb11 + i12*nb12 + i13*nb13];
}

static void acc_f32_strided_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *)  dst->data;

    cudaStream_t stream = ctx.stream();
    const size_t fs = sizeof(float);

    GGML_ASSERT(dst->nb[0] == ggml_element_size(dst));
    GGML_ASSERT(ggml_is_contiguously_allocated(dst));
    GGML_ASSERT(src1->nb[0] == fs);
    GGML_ASSERT(src1->nb[1] % fs == 0 && src1->nb[2] % fs == 0 && src1->nb[3] % fs == 0);

    const int64_t s1     = dst->op_params[0] / fs;
    const int64_t s2     = dst->op_params[1] / fs;
    const int64_t s3     = dst->op_params[2] / fs;
    const int64_t offset = dst->op_params[3] / fs;

    const int64_t nb11 = src1->nb[1] / fs;
    const int64_t nb12 = src1->nb[2] / fs;
    const int64_t nb13 = src1->nb[3] / fs;
    const int64_t n1 = ggml_nelements(src1);

    if (dst_d == src0_d) {
        if (n1 == 0) {
            return;
        }

        const int num_blocks = (n1 + CUDA_ACC_BLOCK_SIZE - 1) / CUDA_ACC_BLOCK_SIZE;
        if (n1 <= std::numeric_limits<int32_t>::max()) {
            // The shared fastdiv helper is used only for inputs <= INT32_MAX.
            // For a dimension > 2^31, the quotient is therefore always zero.
            const uint3 fast_ne10 = src1->ne[0] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[0]) : init_fastdiv_values(src1->ne[0]);
            const uint3 fast_ne11 = src1->ne[1] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[1]) : init_fastdiv_values(src1->ne[1]);
            const uint3 fast_ne12 = src1->ne[2] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[2]) : init_fastdiv_values(src1->ne[2]);
            acc_f32_strided_scatter<true><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src1_d, dst_d, n1,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, fast_ne10, fast_ne11, fast_ne12);
        } else {
            const uint3 unused_fastdiv = make_uint3(0, 0, 0);
            acc_f32_strided_scatter<false><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src1_d, dst_d, n1,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, unused_fastdiv, unused_fastdiv, unused_fastdiv);
        }
        return;
    }

    // The output-driven kernel is valid when the destination view has non-overlapping,
    // monotonically increasing row and plane strides.
    const bool use_output_driven =
        s1 > 0 && s1 >= src1->ne[0] &&
        s2 > 0 && s2 / s1 >= src1->ne[1] &&
        s3 > 0 && s3 / s2 >= src1->ne[2];

    if (use_output_driven) {
        const int64_t n_elements = ggml_nelements(dst);
        if (n_elements == 0) {
            return;
        }

        const int num_blocks = (n_elements + CUDA_ACC_BLOCK_SIZE - 1) / CUDA_ACC_BLOCK_SIZE;
        if (n_elements <= std::numeric_limits<int32_t>::max() && offset >= 0) {
            GGML_ASSERT(s1 > 0 && s2 > 0 && s3 > 0);
            // For divisors > 2^31, the quotient is always zero for this input range.
            const uint3 fast_s3 = s3 > (int64_t{1} << 31) ? make_uint3(0, 0, 0) : init_fastdiv_values(s3);
            const uint3 fast_s2 = s2 > (int64_t{1} << 31) ? make_uint3(0, 0, 0) : init_fastdiv_values(s2);
            const uint3 fast_s1 = s1 > (int64_t{1} << 31) ? make_uint3(0, 0, 0) : init_fastdiv_values(s1);
            acc_f32_strided<true><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src0_d, src1_d, dst_d, n_elements,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, fast_s3, fast_s2, fast_s1);
        } else {
            const uint3 unused_fastdiv = make_uint3(0, 0, 0);
            acc_f32_strided<false><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src0_d, src1_d, dst_d, n_elements,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, unused_fastdiv, unused_fastdiv, unused_fastdiv);
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst_d, src0_d, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, stream));

        if (n1 == 0) {
            return;
        }

        const int num_blocks = (n1 + CUDA_ACC_BLOCK_SIZE - 1) / CUDA_ACC_BLOCK_SIZE;
        if (n1 <= std::numeric_limits<int32_t>::max()) {
            // The shared fastdiv helper is used only for inputs <= INT32_MAX.
            // For a dimension > 2^31, the quotient is therefore always zero.
            const uint3 fast_ne10 = src1->ne[0] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[0]) : init_fastdiv_values(src1->ne[0]);
            const uint3 fast_ne11 = src1->ne[1] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[1]) : init_fastdiv_values(src1->ne[1]);
            const uint3 fast_ne12 = src1->ne[2] > (int64_t{1} << 31)
                ? make_uint3(0, 0, (uint32_t) src1->ne[2]) : init_fastdiv_values(src1->ne[2]);
            acc_f32_strided_scatter<true><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src1_d, dst_d, n1,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, fast_ne10, fast_ne11, fast_ne12);
        } else {
            const uint3 unused_fastdiv = make_uint3(0, 0, 0);
            acc_f32_strided_scatter<false><<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src1_d, dst_d, n1,
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                nb11, nb12, nb13, s1, s2, s3, offset, unused_fastdiv, unused_fastdiv, unused_fastdiv);
        }
    }
}
