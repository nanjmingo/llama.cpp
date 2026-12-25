#include "common-context.cuh"
#include "common-arch.cuh"
#include "fused-linear-cross-entropy.cuh"
#include "out-prod.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "cub-compat.cuh"

static constexpr int GGML_CUDA_FUSED_LINEAR_CE_THREADS = 256;

static __global__ void ggml_cuda_fused_linear_ce_init_kernel(
        float * running_max, float * running_sum, float * target_logit, int64_t n_tokens) {
    const int64_t token = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (token < n_tokens) {
        running_max[token] = -INFINITY;
        running_sum[token] = 0.0f;
        target_logit[token] = 0.0f;
    }
}

struct ggml_cuda_fce_softmax_pair {
    float max_value;
    float sum_exp;
};

struct ggml_cuda_fce_softmax_pair_reduce {
    __device__ __forceinline__ ggml_cuda_fce_softmax_pair operator()(
            const ggml_cuda_fce_softmax_pair & a,
            const ggml_cuda_fce_softmax_pair & b) const {
        if (a.max_value == -INFINITY) return b;
        if (b.max_value == -INFINITY) return a;
        const float max_value = fmaxf(a.max_value, b.max_value);
        return {
            max_value,
            a.sum_exp * expf(a.max_value - max_value) +
                b.sum_exp * expf(b.max_value - max_value),
        };
    }
};

static __global__ void ggml_cuda_fused_linear_ce_lse_update_kernel(
        const float * logits,
        const int32_t * labels,
        const float * weights,
        float * running_max,
        float * running_sum,
        float * target_logit,
        int64_t n_vocab_tile,
        int64_t n_tokens,
        int64_t vocab_start,
        float softcap) {
    const int64_t token = blockIdx.x;
    if (token >= n_tokens || labels[token] < 0 || weights[token] == 0.0f) {
        return;
    }

#ifdef GGML_CUDA_USE_CUB
    using BlockReduce = cub::BlockReduce<
        ggml_cuda_fce_softmax_pair, GGML_CUDA_FUSED_LINEAR_CE_THREADS,
        cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
#else
    __shared__ ggml_cuda_fce_softmax_pair shared[GGML_CUDA_FUSED_LINEAR_CE_THREADS];
#endif // GGML_CUDA_USE_CUB
    __shared__ float shared_target_logit;

    const float * row = logits + token * n_vocab_tile;
    const int64_t label = labels[token];
    const int64_t target_index =
        label >= vocab_start && label < vocab_start + n_vocab_tile ? label - vocab_start : -1;

    // Each thread streams its strided logits through an online (max, sum-exp)
    // accumulator. No per-thread logits array or second VRAM read is required.
    ggml_cuda_fce_softmax_pair local = { -INFINITY, 0.0f };
    for (int64_t vocab = threadIdx.x; vocab < n_vocab_tile; vocab += blockDim.x) {
        const float raw = row[vocab];
        const float value = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        if (vocab == target_index) {
            shared_target_logit = value;
        }
        if (value == -INFINITY) {
            continue;
        }
        if (local.max_value == -INFINITY) {
            local.max_value = value;
            local.sum_exp = 1.0f;
        } else {
            const float new_max = fmaxf(local.max_value, value);
            local.sum_exp = local.sum_exp * expf(local.max_value - new_max) +
                expf(value - new_max);
            local.max_value = new_max;
        }
    }
    __syncthreads();

#ifdef GGML_CUDA_USE_CUB
    const ggml_cuda_fce_softmax_pair tile =
        BlockReduce(reduce_storage).Reduce(local, ggml_cuda_fce_softmax_pair_reduce{});
#else
    shared[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = ggml_cuda_fce_softmax_pair_reduce{}(
                shared[threadIdx.x], shared[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const ggml_cuda_fce_softmax_pair tile = shared[0];
#endif // GGML_CUDA_USE_CUB

    if (threadIdx.x == 0) {
        const ggml_cuda_fce_softmax_pair previous = { running_max[token], running_sum[token] };
        const ggml_cuda_fce_softmax_pair merged =
            ggml_cuda_fce_softmax_pair_reduce{}(previous, tile);
        running_max[token] = merged.max_value;
        running_sum[token] = merged.sum_exp;
        if (target_index >= 0) {
            target_logit[token] = shared_target_logit;
        }
    }
}

static __global__ void ggml_cuda_fused_linear_ce_finish_kernel(
        const int32_t * labels,
        const float * weights,
        const float * running_max,
        const float * running_sum,
        const float * target_logit,
        float * stats,
        int64_t n_tokens,
        int64_t n_vocab) {
    const int64_t token = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= n_tokens) return;
    const int32_t label = labels[token];
    const float row_weight = weights[token];
    if (label == -1 || row_weight == 0.0f) {
        stats[token] = 0.0f;
        stats[n_tokens + token] = 0.0f;
        return;
    }
    if (label < 0 || label >= n_vocab || !isfinite(row_weight) || row_weight < 0.0f) {
        stats[token] = NAN;
        stats[n_tokens + token] = NAN;
        return;
    }
    const float lse = running_max[token] + logf(running_sum[token]);
    stats[token] = row_weight * (lse - target_logit[token]);
    stats[n_tokens + token] = lse;
}

static __global__ void ggml_cuda_fused_linear_ce_dlogits_scale_kernel(
        const float * weights, const float * token_grad, const int64_t n_tokens,
        float * scale) {
    __shared__ float shared[GGML_CUDA_FUSED_LINEAR_CE_THREADS];
    float value_max = 0.0f;
    for (int64_t token = threadIdx.x; token < n_tokens; token += blockDim.x) {
        float value = fabsf(weights[token] * token_grad[token]);
        if (!isfinite(value)) {
            value = FLT_MAX;
        }
        value_max = fmaxf(value_max, value);
    }
    shared[threadIdx.x] = value_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // |p - 1_y| and the softcap derivative are both bounded by one.
        // Use one when all gradients are zero to keep the later division finite.
        scale[0] = shared[0] > 0.0f && isfinite(shared[0]) ? shared[0] : 1.0f;
    }
}

template <typename output_t>
static __global__ void ggml_cuda_fused_linear_ce_logits_to_grad_kernel(
        const float * logits,
        output_t * d_logits,
        const int32_t * labels,
        const float * weights,
        const float * token_grad,
        const float * lse,
        int64_t n_vocab_tile,
        int64_t n_tokens,
        int64_t vocab_start,
        int64_t n_vocab,
        float softcap,
        const float * d_logits_scale) {
    // x spans vocabulary and y spans tokens: no 64-bit division or modulo
    // is needed to recover coordinates from a flattened element index.
    const int64_t vocab = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t token_block = (int64_t) blockIdx.y +
        (int64_t) blockIdx.z * gridDim.y;
    const int64_t token = token_block * blockDim.y + threadIdx.y;
    if (vocab >= n_vocab_tile || token >= n_tokens) return;

    const int64_t i = token * n_vocab_tile + vocab;
    const int32_t label = labels[token];
    const float row_weight = weights[token];
    if (label < 0 || label >= n_vocab || row_weight == 0.0f || token_grad[token] == 0.0f) {
        if constexpr (std::is_same_v<output_t, half>) {
            d_logits[i] = __float2half_rn(0.0f);
        } else {
            d_logits[i] = 0.0f;
        }
        return;
    }

    const float raw_logit = logits[i];
    float logit = raw_logit;
    float derivative = 1.0f;
    if (softcap > 0.0f) {
        const float tanh_logit = tanhf(raw_logit / softcap);
        logit = softcap * tanh_logit;
        derivative = 1.0f - tanh_logit * tanh_logit;
    }
    const float probability = expf(logit - lse[token]);
    const float grad_value = (probability - (vocab_start + vocab == label ? 1.0f : 0.0f)) *
        row_weight * token_grad[token] * derivative;
    if constexpr (std::is_same_v<output_t, half>) {
        d_logits[i] = __float2half_rn(grad_value / *d_logits_scale);
    } else {
        d_logits[i] = grad_value;
    }
}


static void ggml_cuda_fused_linear_ce_make_tiles(
        const ggml_tensor * weight,
        const ggml_tensor * input,
        const ggml_tensor * op,
        const int64_t vocab_start,
        const int64_t n_vocab_tile,
        float * logits,
        ggml_tensor & weight_tile,
        ggml_tensor & logits_tile) {
    weight_tile = *weight;
    weight_tile.ne[1] = n_vocab_tile;
    weight_tile.ne[2] = 1;
    weight_tile.ne[3] = 1;
    weight_tile.data = (char *) weight->data + vocab_start * weight->nb[1];
    weight_tile.view_src = const_cast<ggml_tensor *>(weight);
    weight_tile.view_offs = (size_t) vocab_start * weight->nb[1];

    logits_tile = {};
    logits_tile.type = GGML_TYPE_F32;
    logits_tile.op = GGML_OP_MUL_MAT;
    logits_tile.src[0] = &weight_tile;
    logits_tile.src[1] = const_cast<ggml_tensor *>(input);
    memcpy(logits_tile.op_params, op->op_params, sizeof(logits_tile.op_params));
    logits_tile.ne[0] = n_vocab_tile;
    logits_tile.ne[1] = input->ne[1];
    logits_tile.ne[2] = 1;
    logits_tile.ne[3] = 1;
    logits_tile.nb[0] = sizeof(float);
    logits_tile.nb[1] = (size_t) n_vocab_tile * sizeof(float);
    logits_tile.nb[2] = logits_tile.nb[1] * (size_t) input->ne[1];
    logits_tile.nb[3] = logits_tile.nb[2];
    logits_tile.data = logits;
}

void ggml_cuda_fused_linear_cross_entropy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * weight  = dst->src[0];
    const ggml_tensor * input   = dst->src[1];
    const ggml_tensor * labels  = dst->src[2];
    const ggml_tensor * weights = dst->src[3];
    const int64_t n_vocab  = weight->ne[1];
    const int64_t n_tokens = input->ne[1];
    const int64_t vocab_chunk = std::min<int64_t>(
        n_vocab, ggml_get_op_params_i32(dst, 13));
    const float softcap = ggml_get_op_params_f32(dst, 12);
    GGML_ASSERT(vocab_chunk > 0);

    ggml_cuda_pool_alloc<float> logits(ctx.pool(), (size_t) vocab_chunk * (size_t) n_tokens);
    ggml_cuda_pool_alloc<float> running_max(ctx.pool(), (size_t) n_tokens);
    ggml_cuda_pool_alloc<float> running_sum(ctx.pool(), (size_t) n_tokens);
    ggml_cuda_pool_alloc<float> target_logit(ctx.pool(), (size_t) n_tokens);
    const cudaStream_t stream = ctx.stream();

    const int init_blocks = (int) ((n_tokens + GGML_CUDA_FUSED_LINEAR_CE_THREADS - 1) /
        GGML_CUDA_FUSED_LINEAR_CE_THREADS);
    ggml_cuda_fused_linear_ce_init_kernel<<<init_blocks, GGML_CUDA_FUSED_LINEAR_CE_THREADS, 0, stream>>>(
        running_max.ptr, running_sum.ptr, target_logit.ptr, n_tokens);
    CUDA_CHECK(cudaGetLastError());

    for (int64_t vocab_start = 0; vocab_start < n_vocab; vocab_start += vocab_chunk) {
        const int64_t n_vocab_tile = std::min(vocab_chunk, n_vocab - vocab_start);

        ggml_tensor weight_tile;
        ggml_tensor logits_tile;
        ggml_cuda_fused_linear_ce_make_tiles(
            weight, input, dst, vocab_start, n_vocab_tile, logits.ptr, weight_tile, logits_tile);

        ggml_cuda_mul_mat_for_fused_linear_cross_entropy(ctx, &weight_tile, input, &logits_tile);
        const int blocks = (int) n_tokens;
        ggml_cuda_fused_linear_ce_lse_update_kernel<<<
            blocks, GGML_CUDA_FUSED_LINEAR_CE_THREADS, 0, stream>>>(
                logits.ptr, (const int32_t *) labels->data, (const float *) weights->data,
                running_max.ptr, running_sum.ptr, target_logit.ptr,
                n_vocab_tile, n_tokens, vocab_start, softcap);
        CUDA_CHECK(cudaGetLastError());
    }

    const int finish_blocks = (int) ((n_tokens + GGML_CUDA_FUSED_LINEAR_CE_THREADS - 1) /
        GGML_CUDA_FUSED_LINEAR_CE_THREADS);
    ggml_cuda_fused_linear_ce_finish_kernel<<<finish_blocks, GGML_CUDA_FUSED_LINEAR_CE_THREADS, 0, stream>>>(
        (const int32_t *) labels->data, (const float *) weights->data,
        running_max.ptr, running_sum.ptr, target_logit.ptr, (float *) dst->data,
        n_tokens, n_vocab);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_fused_linear_cross_entropy_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * weight = dst->src[1];
    const ggml_tensor * input = dst->src[2];
    const ggml_tensor * labels = dst->src[3];
    const ggml_tensor * weights = dst->src[4];
    const ggml_tensor * stats = dst->src[5];
    const int64_t n_embd = weight->ne[0];
    const int64_t n_vocab = weight->ne[1];
    const int64_t n_tokens = input->ne[1];
    const int64_t vocab_chunk = std::min<int64_t>(
        n_vocab, ggml_get_op_params_i32(dst, 13));
    const float softcap = ggml_get_op_params_f32(dst, 12);
    GGML_ASSERT(vocab_chunk > 0);

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    constexpr size_t f16_d_logits_workspace_max = 64ull * 1024 * 1024;
    const size_t f16_d_logits_size = (size_t) vocab_chunk * (size_t) n_tokens * sizeof(half);
#if defined(GGML_USE_HGGC)
    const bool use_f16_d_logits = false;
#else
    const bool use_f16_d_logits = fast_fp16_hardware_available(cc) &&
        f16_d_logits_size <= f16_d_logits_workspace_max &&
        (weight->type == GGML_TYPE_F16 || ggml_is_quantized(weight->type));
#endif // GGML_USE_HGGC

    ggml_cuda_pool_alloc<float> logits(ctx.pool(), (size_t) vocab_chunk * (size_t) n_tokens);
    ggml_cuda_pool_alloc<half> d_logits_f16(ctx.pool());
    ggml_cuda_pool_alloc<float> d_logits_scale(ctx.pool());
    if (use_f16_d_logits) {
        d_logits_f16.alloc((size_t) vocab_chunk * (size_t) n_tokens);
        d_logits_scale.alloc(1);
        ggml_cuda_fused_linear_ce_dlogits_scale_kernel<<<1, GGML_CUDA_FUSED_LINEAR_CE_THREADS, 0, ctx.stream()>>>(
            (const float *) weights->data, (const float *) grad->data,
            n_tokens, d_logits_scale.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    const cudaStream_t stream = ctx.stream();

    for (int64_t vocab_start = 0; vocab_start < n_vocab; vocab_start += vocab_chunk) {
        const int64_t n_vocab_tile = std::min(vocab_chunk, n_vocab - vocab_start);

        ggml_tensor weight_tile;
        ggml_tensor logits_tile;
        ggml_cuda_fused_linear_ce_make_tiles(
            weight, input, dst, vocab_start, n_vocab_tile, logits.ptr, weight_tile, logits_tile);

        ggml_cuda_mul_mat_for_fused_linear_cross_entropy(ctx, &weight_tile, input, &logits_tile);
        const dim3 grad_block(32, 8);
        const uint64_t token_blocks = (uint64_t) ((n_tokens + grad_block.y - 1) / grad_block.y);
        const unsigned int grad_grid_y = (unsigned int) std::min<uint64_t>(token_blocks, 65535);
        const unsigned int grad_grid_z = (unsigned int) ((token_blocks + grad_grid_y - 1) / grad_grid_y);
        const dim3 grad_grid(
            (unsigned int) ((n_vocab_tile + grad_block.x - 1) / grad_block.x),
            grad_grid_y, grad_grid_z);
        if (use_f16_d_logits) {
            ggml_cuda_fused_linear_ce_logits_to_grad_kernel<<<grad_grid, grad_block, 0, stream>>>(
                logits.ptr, d_logits_f16.ptr, (const int32_t *) labels->data,
                (const float *) weights->data, (const float *) grad->data,
                (const float *) stats->data + n_tokens,
                n_vocab_tile, n_tokens, vocab_start, n_vocab, softcap, d_logits_scale.ptr);
        } else {
            ggml_cuda_fused_linear_ce_logits_to_grad_kernel<<<grad_grid, grad_block, 0, stream>>>(
                logits.ptr, logits.ptr, (const int32_t *) labels->data,
                (const float *) weights->data, (const float *) grad->data,
                (const float *) stats->data + n_tokens,
                n_vocab_tile, n_tokens, vocab_start, n_vocab, softcap, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        ggml_tensor logits_transposed = {};
        logits_transposed.type = use_f16_d_logits ? GGML_TYPE_F16 : GGML_TYPE_F32;
        logits_transposed.ne[0] = n_tokens;
        logits_transposed.ne[1] = n_vocab_tile;
        logits_transposed.ne[2] = 1;
        logits_transposed.ne[3] = 1;
        const size_t d_logits_type_size = use_f16_d_logits ? sizeof(half) : sizeof(float);
        logits_transposed.nb[0] = (size_t) n_vocab_tile * d_logits_type_size;
        logits_transposed.nb[1] = d_logits_type_size;
        logits_transposed.nb[2] = logits_transposed.nb[0] * (size_t) n_tokens;
        logits_transposed.nb[3] = logits_transposed.nb[2];
        logits_transposed.data = use_f16_d_logits ? (void *) d_logits_f16.ptr : (void *) logits.ptr;

        GGML_ASSERT(weight_tile.ne[1] == logits_transposed.ne[1]);
        GGML_ASSERT(weight_tile.ne[0] == n_embd);
        GGML_ASSERT(logits_transposed.ne[0] == n_tokens);

        ggml_tensor grad_input_desc = {};
        grad_input_desc.type = GGML_TYPE_F32;
        grad_input_desc.op = GGML_OP_OUT_PROD;
        grad_input_desc.src[0] = &weight_tile;
        grad_input_desc.src[1] = &logits_transposed;
        memcpy(grad_input_desc.op_params, dst->op_params, sizeof(grad_input_desc.op_params));
        grad_input_desc.ne[0] = n_embd;
        grad_input_desc.ne[1] = n_tokens;
        grad_input_desc.ne[2] = 1;
        grad_input_desc.ne[3] = 1;
        grad_input_desc.nb[0] = sizeof(float);
        grad_input_desc.nb[1] = (size_t) n_embd * sizeof(float);
        grad_input_desc.nb[2] = grad_input_desc.nb[1] * (size_t) n_tokens;
        grad_input_desc.nb[3] = grad_input_desc.nb[2];
        grad_input_desc.data = dst->data;

        if (use_f16_d_logits) {
            ggml_cuda_out_prod_f16_scaled(
                ctx, &grad_input_desc, vocab_start != 0, d_logits_scale.ptr);
        } else {
            ggml_cuda_out_prod(ctx, &grad_input_desc, vocab_start != 0);
        }
    }
}
