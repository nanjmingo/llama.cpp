#include "common.cuh"
#include "fused-linear-cross-entropy.cuh"
#include "out-prod.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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

    __shared__ float shared[GGML_CUDA_FUSED_LINEAR_CE_THREADS];
    const float * row = logits + token * n_vocab_tile;
    float local_max = -INFINITY;
    for (int64_t v = threadIdx.x; v < n_vocab_tile; v += blockDim.x) {
        const float raw = row[v];
        const float value = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        local_max = fmaxf(local_max, value);
    }
    shared[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float tile_max = shared[0];

    float local_sum = 0.0f;
    for (int64_t v = threadIdx.x; v < n_vocab_tile; v += blockDim.x) {
        const float raw = row[v];
        const float value = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        local_sum += expf(value - tile_max);
    }
    shared[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float tile_sum = shared[0];

    if (threadIdx.x == 0) {
        const float old_max = running_max[token];
        const float new_max = fmaxf(old_max, tile_max);
        running_sum[token] = running_sum[token] * expf(old_max - new_max) +
            tile_sum * expf(tile_max - new_max);
        running_max[token] = new_max;

        const int64_t label = labels[token];
        if (label >= vocab_start && label < vocab_start + n_vocab_tile) {
            const float raw = row[label - vocab_start];
            target_logit[token] = softcap > 0.0f ?
                softcap * tanhf(raw / softcap) : raw;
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

static __global__ void ggml_cuda_fused_linear_ce_logits_to_grad_kernel(
        float * logits,
        const int32_t * labels,
        const float * weights,
        const float * token_grad,
        const float * lse,
        int64_t n_vocab_tile,
        int64_t n_tokens,
        int64_t vocab_start,
        int64_t n_vocab,
        float softcap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = n_vocab_tile * n_tokens;
    if (i >= n) return;
    const int64_t token = i / n_vocab_tile;
    const int64_t vocab = vocab_start + i % n_vocab_tile;
    const int32_t label = labels[token];
    const float row_weight = weights[token];
    if (label < 0 || label >= n_vocab || row_weight == 0.0f || token_grad[token] == 0.0f) {
        logits[i] = 0.0f;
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
    logits[i] = (probability - (vocab == label ? 1.0f : 0.0f)) *
        row_weight * token_grad[token] * derivative;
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
        ggml_cuda_fused_linear_ce_lse_update_kernel<<<blocks, GGML_CUDA_FUSED_LINEAR_CE_THREADS, 0, stream>>>(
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

    ggml_cuda_pool_alloc<float> logits(ctx.pool(), (size_t) vocab_chunk * (size_t) n_tokens);
    const cudaStream_t stream = ctx.stream();

    for (int64_t vocab_start = 0; vocab_start < n_vocab; vocab_start += vocab_chunk) {
        const int64_t n_vocab_tile = std::min(vocab_chunk, n_vocab - vocab_start);

        ggml_tensor weight_tile;
        ggml_tensor logits_tile;
        ggml_cuda_fused_linear_ce_make_tiles(
            weight, input, dst, vocab_start, n_vocab_tile, logits.ptr, weight_tile, logits_tile);

        ggml_cuda_mul_mat_for_fused_linear_cross_entropy(ctx, &weight_tile, input, &logits_tile);
        const int64_t n_logits = n_vocab_tile * n_tokens;
        const int grad_blocks = (int) ((n_logits + 255) / 256);
        ggml_cuda_fused_linear_ce_logits_to_grad_kernel<<<grad_blocks, 256, 0, stream>>>(
            logits.ptr, (const int32_t *) labels->data, (const float *) weights->data,
            (const float *) grad->data, (const float *) stats->data + n_tokens,
            n_vocab_tile, n_tokens, vocab_start, n_vocab, softcap);
        CUDA_CHECK(cudaGetLastError());

        ggml_tensor logits_transposed = {};
        logits_transposed.type = GGML_TYPE_F32;
        logits_transposed.ne[0] = n_tokens;
        logits_transposed.ne[1] = n_vocab_tile;
        logits_transposed.ne[2] = 1;
        logits_transposed.ne[3] = 1;
        logits_transposed.nb[0] = (size_t) n_vocab_tile * sizeof(float);
        logits_transposed.nb[1] = sizeof(float);
        logits_transposed.nb[2] = logits_transposed.nb[0] * (size_t) n_tokens;
        logits_transposed.nb[3] = logits_transposed.nb[2];
        logits_transposed.data = logits.ptr;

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

        ggml_cuda_out_prod(ctx, &grad_input_desc, vocab_start != 0);
    }
}
