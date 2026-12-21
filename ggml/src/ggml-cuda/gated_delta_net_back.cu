#include "gated_delta_net_back.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

#include <type_traits>

#define GDN_BACK_WARPS_PER_BLOCK 4u

struct ggml_cuda_gated_delta_net_back_kargs {
    uint32_t H;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t K;
    uint32_t s_off;
    uint32_t sq1, sq2, sq3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t neq1, rq3;
    uint32_t off_dk, off_dv, off_dg, off_db, off_ds;
    float   scale;
    uint32_t seg;
    uint32_t n_seg;
};
static_assert(std::is_trivially_copyable_v<ggml_cuda_gated_delta_net_back_kargs>);

static __host__ __device__ constexpr inline
uint32_t gdn_min(const uint32_t a, const uint32_t b) {
    return a < b ? a : b;
}

template <
    const bool KDA,
    const uint32_t S_v
>
__global__ void
gated_delta_net_back_cuda(const float * data_q_ptr,
                          const float * data_k_ptr,
                          const float * data_v_ptr,
                          const float * data_g_ptr,
                          const float * data_beta_ptr,
                          const float * data_state_ptr,
                          const float * data_d_ptr,
                                float * data_dst_ptr,
                                float * ckpt_ptr,
                                float * seg_states_ptr,
                          const ggml_cuda_gated_delta_net_back_kargs args) {

    constexpr const uint32_t warp_size     = gdn_min(S_v, ggml_cuda_get_physical_warp_size());
    constexpr const uint32_t rows_per_lane = S_v / warp_size;
    constexpr const uint64_t state_size    = (uint64_t) S_v * S_v;

    static_assert((S_v % warp_size) == 0, "S_v must be divisible by the logical warp size");
    static_assert((warp_size & (warp_size - 1u)) == 0u, "logical warp size must be a power of two");
    static_assert((S_v % GDN_BACK_WARPS_PER_BLOCK) == 0u, "column tiles must divide S_v");

    const uint32_t lane = threadIdx.x;
    const uint32_t col  = blockIdx.z * GDN_BACK_WARPS_PER_BLOCK + threadIdx.y;

    const uint32_t iv1 = blockIdx.x;
    const uint32_t iv3 = blockIdx.y;
    const uint32_t iq1 = iv1 % args.neq1;
    const uint32_t iq3 = iv3 / args.rq3;

    const uint32_t H        = args.H;
    const uint32_t n_tokens = args.n_tokens;
    const uint32_t K        = args.K;
    const float    scale    = args.scale;

    const uint64_t head_id = (uint64_t) iv3 * H + iv1;
    const uint64_t state_in_base = head_id * state_size;
    const uint64_t state_size_per_snap = state_size * H * args.n_seqs;

    const uint64_t ckpt_head_offset = head_id * args.n_seg * state_size;
    const uint64_t seg_head_offset  = head_id * args.seg * state_size;

    const float * GGML_CUDA_RESTRICT data_q     = data_q_ptr;
    const float * GGML_CUDA_RESTRICT data_k     = data_k_ptr;
    const float * GGML_CUDA_RESTRICT data_v     = data_v_ptr;
    const float * GGML_CUDA_RESTRICT data_g     = data_g_ptr;
    const float * GGML_CUDA_RESTRICT data_beta  = data_beta_ptr;
    const float * GGML_CUDA_RESTRICT data_state = data_state_ptr;
    const float * GGML_CUDA_RESTRICT data_d     = data_d_ptr;
          float * GGML_CUDA_RESTRICT data_dst   = data_dst_ptr;

    float * my_ckpt = ckpt_ptr + ckpt_head_offset + (uint64_t) col * S_v;
    float * my_seg  = seg_states_ptr + seg_head_offset + (uint64_t) col * S_v;

    float m[rows_per_lane];
    float dm[rows_per_lane];
    float p[rows_per_lane];
    float a[rows_per_lane];
    float k_reg[rows_per_lane];

    __shared__ float sh_dq[S_v];
    __shared__ float sh_dk[S_v];
    __shared__ float sh_dg[S_v];
    __shared__ float sh_db;

    ggml_cuda_pdl_sync();

    // Save only the state at each segment boundary.
    {
        const uint64_t s0 = state_in_base;
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * warp_size + lane;
            m[r] = data_state[s0 + (uint64_t) col * S_v + i];
            dm[r] = 0.0f;
        }

        for (uint32_t t = 0; t < n_tokens; ++t) {
            if ((t % args.seg) == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    my_ckpt[(uint64_t) (t / args.seg) * state_size + i] = m[r];
                }
            }

            const uint32_t k_off  = iq3 * args.sq3 + t * args.sq2 + iq1 * args.sq1;
            const uint32_t v_off  = iv3 * args.sv3 + t * args.sv2 + iv1 * args.sv1;
            const uint32_t gb_off = iv3 * args.sb3 + t * args.sb2 + iv1 * args.sb1;
            const float beta_val  = data_beta[gb_off];
            float g_val = 0.0f;

            if constexpr (KDA) {
                const uint32_t g_base = gb_off * S_v;
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    a[r] = expf(data_g[g_base + i]);
                }
            } else {
                g_val = expf(data_g[gb_off]);
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    a[r] = g_val;
                }
            }

            float s = 0.0f;
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                const uint32_t i = r * warp_size + lane;
                k_reg[r] = data_k[k_off + i];
                m[r] *= a[r];
                s = fma(m[r], k_reg[r], s);
            }
            s = warp_reduce_sum<warp_size>(s);

            const float d = beta_val * (data_v[v_off + col] - s);
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                m[r] = fma(k_reg[r], d, m[r]);
            }
        }
    }

    // Recompute each segment and run its backward pass in reverse order.
    for (int32_t is = (int32_t) args.n_seg - 1; is >= 0; --is) {
        const uint32_t t0 = (uint32_t) is * args.seg;
        const uint32_t t1 = gdn_min(t0 + args.seg, n_tokens);

        {
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                const uint32_t i = r * warp_size + lane;
                m[r] = my_ckpt[(uint64_t) is * state_size + i];
            }

            for (uint32_t t = t0; t < t1; ++t) {
                const uint32_t k_off  = iq3 * args.sq3 + t * args.sq2 + iq1 * args.sq1;
                const uint32_t v_off  = iv3 * args.sv3 + t * args.sv2 + iv1 * args.sv1;
                const uint32_t gb_off = iv3 * args.sb3 + t * args.sb2 + iv1 * args.sb1;
                const float beta_val  = data_beta[gb_off];

                if constexpr (KDA) {
                    const uint32_t g_base = gb_off * S_v;
#pragma unroll
                    for (uint32_t r = 0; r < rows_per_lane; ++r) {
                        const uint32_t i = r * warp_size + lane;
                        a[r] = expf(data_g[g_base + i]);
                    }
                } else {
                    const float g_val = expf(data_g[gb_off]);
#pragma unroll
                    for (uint32_t r = 0; r < rows_per_lane; ++r) {
                        a[r] = g_val;
                    }
                }

                float s = 0.0f;
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    k_reg[r] = data_k[k_off + i];
                    m[r] *= a[r];
                    s = fma(m[r], k_reg[r], s);
                }
                s = warp_reduce_sum<warp_size>(s);

                const float d = beta_val * (data_v[v_off + col] - s);
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    m[r] = fma(k_reg[r], d, m[r]);
                    my_seg[(uint64_t) (t - t0) * state_size + i] = m[r];
                }
            }
        }

        for (int32_t t = (int32_t) t1 - 1; t >= (int32_t) t0; --t) {
            if (threadIdx.y == 0u) {
                for (uint32_t i = lane; i < S_v; i += warp_size) {
                    sh_dq[i] = 0.0f;
                    sh_dk[i] = 0.0f;
                    sh_dg[i] = 0.0f;
                }
                if (lane == 0u) {
                    sh_db = 0.0f;
                }
            }
            __syncthreads();

            {
                const uint32_t ut = (uint32_t) t;
                const uint32_t q_off  = iq3 * args.sq3 + ut * args.sq2 + iq1 * args.sq1;
                const uint32_t k_off  = q_off;
                const uint32_t v_off  = iv3 * args.sv3 + ut * args.sv2 + iv1 * args.sv1;
                const uint32_t gb_off = iv3 * args.sb3 + ut * args.sb2 + iv1 * args.sb1;
                const uint32_t do_off = (iv3 * n_tokens * H + iv1) * S_v + ut * S_v * H;
                const uint32_t tv     = iv1 + H * (ut + n_tokens * iv3);
                const float beta_val  = data_beta[gb_off];
                const float do_j      = data_d[do_off + col];
                const float cj        = scale * do_j;
                const float v_j       = data_v[v_off + col];
                const uint64_t seg_offset = (uint64_t) (ut - t0) * state_size;
                const uint64_t prev_offset = (t > (int32_t) t0)
                    ? (uint64_t) (ut - t0 - 1u) * state_size
                    : (uint64_t) is * state_size;
                const uint32_t target_slot = n_tokens - 1u - ut;

                float g_val = 0.0f;
                if constexpr (KDA) {
                    const uint32_t g_base = gb_off * S_v;
#pragma unroll
                    for (uint32_t r = 0; r < rows_per_lane; ++r) {
                        const uint32_t i = r * warp_size + lane;
                        a[r] = expf(data_g[g_base + i]);
                    }
                } else {
                    g_val = expf(data_g[gb_off]);
#pragma unroll
                    for (uint32_t r = 0; r < rows_per_lane; ++r) {
                        a[r] = g_val;
                    }
                }

                float u = 0.0f;
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    m[r] = my_seg[seg_offset + i];
                    p[r] = (t > (int32_t) t0)
                        ? my_seg[prev_offset + i]
                        : my_ckpt[prev_offset + i];
                    k_reg[r] = data_k[k_off + i];
                    u = fma(a[r] * p[r], k_reg[r], u);
                }
                u = warp_reduce_sum<warp_size>(u);

                const float d = beta_val * (v_j - u);
                float dd = 0.0f;
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    atomicAdd(&sh_dq[i], cj * m[r]);
                    dm[r] = fma(cj, data_q[q_off + i], dm[r]);
                    if (target_slot < K) {
                        const uint64_t dss = args.s_off + (uint64_t) target_slot * state_size_per_snap
                                           + state_in_base + (uint64_t) col * S_v + i;
                        dm[r] += data_d[dss];
                    }
                    dd = fma(dm[r], k_reg[r], dd);
                }
                dd = warp_reduce_sum<warp_size>(dd);

                if (lane == 0u) {
                    data_dst[args.off_dv + (uint64_t) tv * S_v + col] = beta_val * dd;
                    atomicAdd(&sh_db, dd * (v_j - u));
                }

                const float du = -beta_val * dd;
                float dg_sum = 0.0f;
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    const uint32_t i = r * warp_size + lane;
                    atomicAdd(&sh_dk[i], d * dm[r] + du * a[r] * p[r]);
                    dm[r] = fma(du, k_reg[r], dm[r]);
                    const float dai = dm[r] * p[r];
                    if constexpr (KDA) {
                        atomicAdd(&sh_dg[i], dai);
                    } else {
                        dg_sum += dai;
                    }
                    dm[r] *= a[r];
                }
                if constexpr (!KDA) {
                    dg_sum = warp_reduce_sum<warp_size>(dg_sum);
                    if (lane == 0u) {
                        atomicAdd(&sh_dg[0], dg_sum);
                    }
                }

                __syncthreads();

                // Reduce the four columns in this CTA before atomically combining column tiles
                // and heads/sequences that share the same q/k gradients.
                if (threadIdx.y == 0u) {
                    const uint32_t q_row = (iq1 + args.neq1 * (ut + n_tokens * iq3)) * S_v;
#pragma unroll
                    for (uint32_t r = 0; r < rows_per_lane; ++r) {
                        const uint32_t i = r * warp_size + lane;
                        atomicAdd(&data_dst[q_row + i], sh_dq[i]);
                        atomicAdd(&data_dst[args.off_dk + q_row + i], sh_dk[i]);
                        if constexpr (KDA) {
                            const uint32_t g_base = gb_off * S_v;
                            atomicAdd(&data_dst[args.off_dg + (uint64_t) tv * S_v + i],
                                      sh_dg[i] * expf(data_g[g_base + i]));
                        }
                    }
                    if (lane == 0u) {
                        if constexpr (!KDA) {
                            atomicAdd(&data_dst[args.off_dg + tv], sh_dg[0] * g_val);
                        }
                        atomicAdd(&data_dst[args.off_db + tv], sh_db);
                    }
                }
                __syncthreads();
            }
        }
    }

    {
        const uint64_t ds_base = args.off_ds + state_in_base + (uint64_t) col * S_v;
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * warp_size + lane;
            data_dst[ds_base + i] = dm[r];
        }
    }
}

template <const bool KDA, const uint32_t S_v>
static __host__ inline void
launch_gated_delta_net_back_impl(const float * data_q,
                                 const float * data_k,
                                 const float * data_v,
                                 const float * data_g,
                                 const float * data_beta,
                                 const float * data_state,
                                 const float * data_d,
                                       float * data_dst,
                                       float * ckpt,
                                       float * seg_states,
                                 const struct ggml_cuda_gated_delta_net_back_kargs& kargs,
                                 cudaStream_t stream) {

    const uint32_t warp_size = gdn_min(S_v,
        (uint32_t) ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size);

    const dim3 grid_dims(kargs.H, kargs.n_seqs,
                         (S_v + GDN_BACK_WARPS_PER_BLOCK - 1u) / GDN_BACK_WARPS_PER_BLOCK);
    const dim3 block_dims(warp_size, GDN_BACK_WARPS_PER_BLOCK, 1);

    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    ggml_cuda_kernel_launch(gated_delta_net_back_cuda<KDA, S_v>, launch_params,
        data_q, data_k, data_v, data_g,
        data_beta, data_state, data_d,
        data_dst, ckpt, seg_states, kargs);
}

template <const bool KDA>
static __host__ inline void
launch_gated_delta_net_back(const float * data_q,
                            const float * data_k,
                            const float * data_v,
                            const float * data_g,
                            const float * data_beta,
                            const float * data_state,
                            const float * data_d,
                                  float * data_dst,
                                  float * ckpt,
                                  float * seg_states,
                            const uint32_t S_v,
                            const struct ggml_cuda_gated_delta_net_back_kargs& kargs,
                            cudaStream_t stream) {

#define GDN_BACK_S_V_SIZES(X) \
    X(16)                     \
    X(32)                     \
    X(64)                     \
    X(128)

#define GDN_BACK_LAUNCH_CASE(X_ARG_S_V)                                                   \
    case (X_ARG_S_V):                                                                     \
        launch_gated_delta_net_back_impl<KDA, (X_ARG_S_V)>(                               \
            data_q, data_k, data_v, data_g, data_beta, data_state, data_d, data_dst,      \
            ckpt, seg_states, kargs, stream);                                             \
        break;

    switch (S_v) {
    GDN_BACK_S_V_SIZES(GDN_BACK_LAUNCH_CASE)
    default:
        GGML_ABORT("unsupported S_v size");
        break;
    }

#undef GDN_BACK_LAUNCH_CASE
#undef GDN_BACK_S_V_SIZES
}

__host__ void
ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];
    ggml_tensor * src_d     = dst->src[6];

    GGML_TENSOR_LOCALS(uint32_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbq, src_q, nb);
    GGML_TENSOR_LOCALS(uint32_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbk, src_k, nb);
    GGML_TENSOR_LOCALS(uint32_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbv, src_v, nb);
    GGML_TENSOR_LOCALS(uint32_t, nbb, src_beta, nb);

    const uint32_t S_v  = nev0;
    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(neq0 == S_v && nek0 == S_v);
    GGML_ASSERT(ggml_is_contiguous(src_state));
    GGML_ASSERT(ggml_is_contiguous(src_d));
    GGML_ASSERT(kda ? (ggml_is_contiguous(src_g) && ggml_is_contiguous(src_beta))
                    : (src_g->ne[0] == 1 && ggml_are_same_stride(src_g, src_beta)));
    GGML_ASSERT(neq1 == nek1);
    GGML_ASSERT(neq3 != 0u && nev3 % neq3 == 0u);

    const float * q_d   = (const float *)src_q->data;
    const float * k_d   = (const float *)src_k->data;
    const float * v_d   = (const float *)src_v->data;
    const float * g_d   = (const float *)src_g->data;
    const float * b_d   = (const float *)src_beta->data;
    const float * s_d   = (const float *)src_state->data;
    const float * d_d   = (const float *)src_d->data;
    float *       dst_d = (float *) dst->data;

    constexpr const auto fsz = static_cast<uint32_t>(sizeof(float));

#define GGML_PAD_ALIGNED_NELEM(src) \
    static_cast<uint32_t>(GGML_PAD(ggml_nelements(src) * fsz, GGML_MEM_ALIGN) / fsz)

    const uint32_t pad_q = GGML_PAD_ALIGNED_NELEM(src_q);
    const uint32_t pad_k = GGML_PAD_ALIGNED_NELEM(src_k);
    const uint32_t pad_v = GGML_PAD_ALIGNED_NELEM(src_v);
    const uint32_t pad_g = GGML_PAD_ALIGNED_NELEM(src_g);
    const uint32_t pad_b = GGML_PAD_ALIGNED_NELEM(src_beta);
#undef GGML_PAD_ALIGNED_NELEM

    const uint32_t H           = nev1;
    const uint32_t n_tokens    = nev2;
    const uint32_t n_seqs      = nev3;
    const uint32_t K           = static_cast<uint32_t>(ggml_get_op_params_i32(dst, 0));

    GGML_ASSERT(H > 0u && n_tokens > 0u && n_seqs > 0u);

    const uint32_t off_dk      = pad_q;
    const uint32_t off_dv      = off_dk + pad_k;
    const uint32_t off_dg      = off_dv + pad_v;
    const uint32_t off_db      = off_dg + pad_g;
    const uint32_t off_ds      = off_db + pad_b;

    const uint32_t seg = [&]() {
        uint32_t value = static_cast<uint32_t>(sqrtf(static_cast<float>(n_tokens)));
        if (value == 0u) {
            value = 1u;
        }
        if ((uint64_t) value * value < n_tokens) {
            ++value;
        }
        return value;
    }();
    const uint32_t n_seg = (n_tokens + seg - 1u) / seg;
    const size_t state_size = (size_t) S_v * S_v;
    const size_t n_ckpt = (size_t) n_seqs * H * n_seg * state_size;
    const size_t n_seg_states = (size_t) n_seqs * H * seg * state_size;

    ggml_cuda_pool_alloc<float> ckpt(ctx.pool(), n_ckpt);
    ggml_cuda_pool_alloc<float> seg_states(ctx.pool(), n_seg_states);

    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(dst_d, 0, ggml_nbytes(dst), stream));

    const ggml_cuda_gated_delta_net_back_kargs kargs = {
        H,
        n_tokens,
        n_seqs,
        K,
        S_v * H * n_tokens * n_seqs,
        nbq1 / fsz, nbq2 / fsz, nbq3 / fsz,
        nbv1 / fsz, nbv2 / fsz, nbv3 / fsz,
        nbb1 / fsz, nbb2 / fsz, nbb3 / fsz,
        neq1,
        nev3 / neq3,
        off_dk, off_dv, off_dg, off_db, off_ds,
        1.0f / sqrtf((float) S_v),
        seg,
        n_seg,
    };

    if (kda) {
        launch_gated_delta_net_back<true>(q_d, k_d, v_d, g_d, b_d, s_d, d_d, dst_d,
                                          ckpt.get(), seg_states.get(), S_v, kargs, stream);
    } else {
        launch_gated_delta_net_back<false>(q_d, k_d, v_d, g_d, b_d, s_d, d_d, dst_d,
                                           ckpt.get(), seg_states.get(), S_v, kargs, stream);
    }
}
