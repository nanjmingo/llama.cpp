#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "f16-scale.cuh"
#include "mmid-utils.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found >= 0 && expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
    ggml_cuda_syncwarp(); // the caller refills the store after this
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format and zeroes the dst rows of the skipped slots.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// tile_spec has (n_tokens*n_expert_used + tile_width - 1) / tile_width + n_experts matrix multiplication tiles in column order,
//   so the tiles of each expert are next to each other. The tiles of the skipped slots (id -1) are empty and come first.
// With tiles_by_col tile_spec instead has n_tokens*n_expert_used elements, element i is the tile that starts at column i or an empty tile.
template <int n_expert_used_template, ggml_type type_dst>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store, const bool tiles_by_col,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst,
        const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // The blocks after the expert blocks zero the dst rows of the skipped slots (id -1), the tokens are dealt out to them in turn.
    if (int(blockIdx.x) > n_experts) {
        if (dst != nullptr) {
            const int nblocks = gridDim.x - n_experts - 1;
            for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
                for (int iex = 0; iex < n_expert_used; ++iex) {
                    if (ids[it*si1 + iex] >= 0) {
                        continue;
                    }
                    dst_t * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                    for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                        dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
                    }
                }
            }
        }
        return;
    }

    // The expert this CUDA block handles, the block after the last expert takes the skipped slots so that they have valid indices.
    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (tiles_by_col) {
        // Every tile_width-th column of an expert starts a tile, counted from its first column. The other columns and the skipped slots get empty tiles.
        for (int i = threadIdx.x; i < n_dumped; i += warp_size) {
            const int col      = nex_prev + i;
            const int col_high = expert >= 0 && fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + n_dumped) : col;
            tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
        }
        return;
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    // The tiles of the skipped slots are empty, no matrix multiplication is done for them.
    while (col_high > int(fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z)) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width) + max(expert, 0)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        return;
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template, ggml_type type_dst>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT((mm_ids_helper<n_expert_used_template, type_dst>), smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    // at most one zeroing block per SM, beyond that a block takes several tokens
    const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + 1 + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used_var, tile_width);
    mm_ids_helper<n_expert_used_template, type_dst><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store, tiles_by_col,
         dst, n_experts, nrows, stride_channel_dst, stride_col_dst);
}

template <ggml_type type_dst>
static void launch_mm_ids_helper_switch_n_expert_used(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    switch (n_expert_used) {
        case  1:
            launch_mm_ids_helper< 1, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  2:
            launch_mm_ids_helper< 2, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 10:
            launch_mm_ids_helper<10, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 16:
            launch_mm_ids_helper<16, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 32:
            launch_mm_ids_helper<32, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            launch_mm_ids_helper< 0, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
    }
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream) {
    switch (type_dst) {
        case GGML_TYPE_F32:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_F32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (float *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case GGML_TYPE_BF16:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_BF16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (nv_bfloat16 *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename dst_t>
static __global__ void mul_mat_id_back_gather_kernel(
        const float * __restrict__ grad,
        const int32_t * __restrict__ pairs,
        dst_t * __restrict__ gathered,
        const int64_t output_offset,
        const int64_t chunk_dim,
        const int64_t grad_nb0,
        const int64_t grad_nb1,
        const int64_t grad_nb2,
        const uint3 n_used_fdv,
        const float * scale,
        const bool vectorize) {
    const int64_t route_idx = blockIdx.y;
    const uint32_t route = static_cast<uint32_t>(pairs[route_idx]);
    const uint2 route_parts = fast_div_modulo(route, n_used_fdv);
    const int64_t used = route_parts.y;
    const int64_t token = route_parts.x;

    const float * grad_route = grad + used * grad_nb1 + token * grad_nb2;
    dst_t * gathered_route = gathered + route_idx * chunk_dim;

    if (vectorize) {
        const int64_t n_vectors = chunk_dim / 4;
        for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n_vectors; i += gridDim.x * blockDim.x) {
            const float4 value = *reinterpret_cast<const float4 *>(
                grad_route + output_offset + i * 4);
            if constexpr (std::is_same_v<dst_t, float>) {
                *reinterpret_cast<float4 *>(gathered_route + i * 4) = value;
            } else if constexpr (std::is_same_v<dst_t, half>) {
                const float factor = scale == nullptr ? 1.0f : *scale;
                half2 * dst_h2 = reinterpret_cast<half2 *>(gathered_route + i * 4);
                dst_h2[0] = __floats2half2_rn(value.x * factor, value.y * factor);
                dst_h2[1] = __floats2half2_rn(value.z * factor, value.w * factor);
            } else {
                static_assert(std::is_same_v<dst_t, nv_bfloat16>);
#ifdef GGML_USE_MUSA
                gathered_route[i * 4 + 0] = ggml_cuda_cast<dst_t>(value.x);
                gathered_route[i * 4 + 1] = ggml_cuda_cast<dst_t>(value.y);
                gathered_route[i * 4 + 2] = ggml_cuda_cast<dst_t>(value.z);
                gathered_route[i * 4 + 3] = ggml_cuda_cast<dst_t>(value.w);
#else
                nv_bfloat162 * dst_bf162 = reinterpret_cast<nv_bfloat162 *>(gathered_route + i * 4);
                dst_bf162[0] = __float22bfloat162_rn(make_float2(value.x, value.y));
                dst_bf162[1] = __float22bfloat162_rn(make_float2(value.z, value.w));
#endif // GGML_USE_MUSA
            }
        }

        const int64_t tail_begin = n_vectors * 4;
        for (int64_t row = tail_begin + blockIdx.x * blockDim.x + threadIdx.x;
             row < chunk_dim; row += gridDim.x * blockDim.x) {
            float value = grad_route[(output_offset + row) * grad_nb0];
            if constexpr (std::is_same_v<dst_t, half>) {
                value *= scale == nullptr ? 1.0f : *scale;
            }
            gathered_route[row] = ggml_cuda_cast<dst_t>(value);
        }
    } else {
        for (int64_t row = blockIdx.x * blockDim.x + threadIdx.x;
             row < chunk_dim; row += gridDim.x * blockDim.x) {
            float value = grad_route[(output_offset + row) * grad_nb0];
            if constexpr (std::is_same_v<dst_t, half>) {
                value *= scale == nullptr ? 1.0f : *scale;
            }
            gathered_route[row] = ggml_cuda_cast<dst_t>(value);
        }
    }
}

template<typename dst_t>
static void mul_mat_id_back_gather(
        const float * grad,
        const int32_t * pairs,
        dst_t * gathered,
        const int64_t output_offset,
        const int64_t chunk_dim,
        const int64_t route_count,
        const int64_t grad_nb0,
        const int64_t grad_nb1,
        const int64_t grad_nb2,
        const uint3 n_used_fdv,
        const float * scale,
        cudaStream_t stream) {
    const bool destination_aligned = std::is_same_v<dst_t, float>
        ? chunk_dim % 4 == 0
        : chunk_dim % 2 == 0;
    const bool vectorize = chunk_dim >= 4 && destination_aligned &&
        output_offset % 4 == 0 && grad_nb0 == 1 && grad_nb1 % 4 == 0 && grad_nb2 % 4 == 0 &&
        (reinterpret_cast<uintptr_t>(grad) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(gathered) & 15) == 0;
    const int64_t work_items = vectorize ? (chunk_dim + 3) / 4 : chunk_dim;
    const dim3 grid((work_items + 255) / 256, route_count, 1);
    mul_mat_id_back_gather_kernel<<<grid, 256, 0, stream>>>(
        grad, pairs, gathered, output_offset, chunk_dim,
        grad_nb0, grad_nb1, grad_nb2, n_used_fdv, scale, vectorize);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void mul_mat_id_back_scatter_store_kernel(
        const float * __restrict__ input_gradient,
        const int32_t * __restrict__ pairs,
        float * __restrict__ dst,
        const int64_t input_dim,
        const int64_t dst_nb1,
        const int64_t dst_nb2,
        const uint3 n_used_fdv,
        const uint3 n_slots_fdv,
        const bool vectorize) {
    const int64_t route_idx = blockIdx.y;
    const uint32_t route = static_cast<uint32_t>(pairs[route_idx]);
    const uint2 route_parts = fast_div_modulo(route, n_used_fdv);
    const int64_t used = route_parts.y;
    const int64_t token = route_parts.x;
    const int64_t slot = fast_div_modulo(static_cast<uint32_t>(used), n_slots_fdv).y;
    float * dst_route = (float *) ((char *) dst + slot * dst_nb1 + token * dst_nb2);
    const float * src_route = input_gradient + route_idx * input_dim;

    if (vectorize) {
        const int64_t n_vectors = input_dim / 4;
        const float4 * src_vec = reinterpret_cast<const float4 *>(src_route);
        float4 * dst_vec = reinterpret_cast<float4 *>(dst_route);
        for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n_vectors; i += gridDim.x * blockDim.x) {
            dst_vec[i] = src_vec[i];
        }
    } else {
        for (int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
             col < input_dim; col += gridDim.x * blockDim.x) {
            dst_route[col] = src_route[col];
        }
    }
}


template<typename compute_t>
static to_t_cuda_t<compute_t> mul_mat_id_back_get_converter(const ggml_type type) {
    if constexpr (std::is_same_v<compute_t, half>) {
        return ggml_get_to_fp16_cuda(type);
    } else if constexpr (std::is_same_v<compute_t, nv_bfloat16>) {
        return ggml_get_to_bf16_cuda(type);
    } else {
        return ggml_get_to_fp32_cuda(type);
    }
}

template<typename compute_t>
static void mul_mat_id_back_convert_weights(
        const void * src,
        compute_t * dst,
        float * staging_f32,
        const int64_t n,
        const to_t_cuda_t<compute_t> convert_src,
        const to_fp32_cuda_t convert_src_f32,
        cudaStream_t stream) {
    if (convert_src != nullptr) {
        convert_src(src, dst, n, stream);
        return;
    }

    GGML_ASSERT(staging_f32 != nullptr && convert_src_f32 != nullptr);
    convert_src_f32(src, staging_f32, n, stream);
    const to_t_cuda_t<compute_t> convert_f32 = mul_mat_id_back_get_converter<compute_t>(GGML_TYPE_F32);
    GGML_ASSERT(convert_f32 != nullptr);
    convert_f32(staging_f32, dst, n, stream);
}

template<typename compute_t>
static void mul_mat_id_back_gemm(
        cublasHandle_t handle,
        const int m, const int n, const int k,
        const float * alpha,
        const compute_t * weights, const int lda,
        const compute_t * gathered, const int ldb,
        const float * beta,
        float * dst, const int ldc,
        const cudaDataType_t data_type) {
    if constexpr (std::is_same_v<compute_t, float>) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            m, n, k, alpha, weights, lda, gathered, ldb, beta, dst, ldc));
    } else {
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            m, n, k,
            alpha, weights, data_type, lda,
                   gathered, data_type, ldb,
            beta, dst, CUDA_R_32F, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

template<typename compute_t>
static void mul_mat_id_back_compute(
        const ggml_tensor * as,
        const std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> & expert_tiles,
        const std::vector<int32_t> & offsets,
        const int32_t * pairs,
        const float * grad_ptr,
        float * dst_ptr,
        const int64_t input_dim,
        const int64_t output_dim,
        const int64_t weight_chunk_capacity,
        const int64_t grad_nb0,
        const int64_t grad_nb1,
        const int64_t grad_nb2,
        const int64_t dst_nb1,
        const int64_t dst_nb2,
        const to_t_cuda_t<compute_t> convert_weights,
        const to_fp32_cuda_t convert_weights_f32,
        compute_t * weights_temp,
        float * weights_f32_temp,
        compute_t * gathered,
        float * input_gradient,
        const float * gather_scale,
        const float * gemm_alpha_scale,
        const cudaDataType_t data_type,
        cublasHandle_t handle,
        cudaStream_t stream,
        const uint3 n_used_fdv,
        const uint3 n_slots_fdv) {
    constexpr ggml_type compute_weight_type = std::is_same_v<compute_t, half> ? GGML_TYPE_F16 :
        std::is_same_v<compute_t, nv_bfloat16> ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const float alpha_host = 1.0f;
    const float beta_zero_host = 0.0f;
    const float beta_one_host = 1.0f;
    GGML_ASSERT((gather_scale == nullptr) == (gemm_alpha_scale == nullptr));
    // F16 gather applies scales[0]; the inverse scale is folded into GEMM alpha.
    const float * const alpha = gemm_alpha_scale == nullptr ? &alpha_host : gemm_alpha_scale;
    const float * const beta_zero = gather_scale == nullptr ? &beta_zero_host : gather_scale + 3;
    const float * const beta_one = gather_scale == nullptr ? &beta_one_host : gather_scale + 2;

    for (size_t expert = 0; expert < expert_tiles.size(); ++expert) {
        const int64_t route_begin = offsets[expert];
        const int64_t route_end = offsets[expert + 1];
        if (route_begin == route_end) {
            continue;
        }

        const char * expert_weights = (const char *) as->data + expert * as->nb[2];
        const bool cache_full_weights = expert_tiles[expert].size() > 1 &&
            weight_chunk_capacity == output_dim && ggml_is_contiguous(as) &&
            as->type != compute_weight_type;
        const compute_t * cached_weights = nullptr;
        if (cache_full_weights) {
            mul_mat_id_back_convert_weights<compute_t>(
                expert_weights, weights_temp, weights_f32_temp, input_dim * output_dim,
                convert_weights, convert_weights_f32, stream);
            cached_weights = weights_temp;
        }

        for (const ggml_cuda_mm_id_tile_spec & route_tile : expert_tiles[expert]) {
            const int64_t tile_route_begin = route_tile.col_low;
            const int64_t route_count = route_tile.col_high - route_tile.col_low;
            const int32_t * route_pairs = pairs + tile_route_begin;

            if constexpr (std::is_same_v<compute_t, float>) {
                mul_mat_id_back_gather(
                    grad_ptr, route_pairs, gathered, 0, output_dim, route_count,
                    grad_nb0, grad_nb1, grad_nb2, n_used_fdv, nullptr, stream);

                if (as->type == GGML_TYPE_F32) {
                    mul_mat_id_back_gemm(
                        handle, static_cast<int>(input_dim), static_cast<int>(route_count),
                        static_cast<int>(output_dim), &alpha_host,
                        (const float *) expert_weights, static_cast<int>(input_dim),
                        gathered, static_cast<int>(output_dim), &beta_zero_host,
                        input_gradient, static_cast<int>(input_dim), data_type);
                    const bool vectorize_scatter = input_dim >= 4 && input_dim % 4 == 0 &&
                        dst_nb1 % 4 == 0 && dst_nb2 % 4 == 0 &&
                        (reinterpret_cast<uintptr_t>(input_gradient) & 15) == 0 &&
                        (reinterpret_cast<uintptr_t>(dst_ptr) & 15) == 0;
                    const int64_t scatter_work_items = vectorize_scatter ? input_dim / 4 : input_dim;
                    const dim3 scatter_grid((scatter_work_items + 255) / 256, route_count, 1);
                    mul_mat_id_back_scatter_store_kernel<<<scatter_grid, 256, 0, stream>>>(
                        input_gradient, route_pairs, dst_ptr, input_dim,
                        dst_nb1, dst_nb2, n_used_fdv, n_slots_fdv, vectorize_scatter);
                    CUDA_CHECK(cudaGetLastError());
                    continue;
                }
            }

            for (int64_t output_offset = 0; output_offset < output_dim; output_offset += weight_chunk_capacity) {
                const int64_t chunk_dim = std::min(weight_chunk_capacity, output_dim - output_offset);
                const char * weight_chunk = expert_weights + output_offset * as->nb[1];
                const float * beta = output_offset == 0 ? beta_zero : beta_one;

                const compute_t * gathered_chunk;
                int gathered_lda;
                if constexpr (std::is_same_v<compute_t, float>) {
                    gathered_chunk = gathered + output_offset;
                    gathered_lda = static_cast<int>(output_dim);
                } else {
                    mul_mat_id_back_gather(
                        grad_ptr, route_pairs, gathered, output_offset, chunk_dim, route_count,
                        grad_nb0, grad_nb1, grad_nb2, n_used_fdv, gather_scale, stream);
                    gathered_chunk = gathered;
                    gathered_lda = static_cast<int>(chunk_dim);
                }

                const compute_t * weights;
                if (as->type == compute_weight_type) {
                    weights = (const compute_t *) weight_chunk;
                } else if (cached_weights != nullptr) {
                    weights = cached_weights + output_offset * input_dim;
                } else {
                    const int64_t n_weights = input_dim * chunk_dim;
                    mul_mat_id_back_convert_weights<compute_t>(
                        weight_chunk, weights_temp, weights_f32_temp, n_weights,
                        convert_weights, convert_weights_f32, stream);
                    weights = weights_temp;
                }

                mul_mat_id_back_gemm(
                    handle, static_cast<int>(input_dim), static_cast<int>(route_count),
                    static_cast<int>(chunk_dim), alpha, weights, static_cast<int>(input_dim),
                    gathered_chunk, gathered_lda, beta, input_gradient,
                    static_cast<int>(input_dim), data_type);
            }

            const bool vectorize_scatter = input_dim >= 4 && input_dim % 4 == 0 &&
                dst_nb1 % 4 == 0 && dst_nb2 % 4 == 0 &&
                (reinterpret_cast<uintptr_t>(input_gradient) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(dst_ptr) & 15) == 0;
            const int64_t scatter_work_items = vectorize_scatter ? input_dim / 4 : input_dim;
            const dim3 scatter_grid((scatter_work_items + 255) / 256, route_count, 1);
            mul_mat_id_back_scatter_store_kernel<<<scatter_grid, 256, 0, stream>>>(
                input_gradient, route_pairs, dst_ptr, input_dim,
                dst_nb1, dst_nb2, n_used_fdv, n_slots_fdv, vectorize_scatter);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void ggml_cuda_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * as = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const ggml_tensor * b_like = dst->src[3];

    GGML_ASSERT(ggml_is_contiguous(as));
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(as->ne[0] == b_like->ne[0] && as->ne[1] == grad->ne[0]);
    GGML_ASSERT(grad->ne[1] == ids->ne[0] && grad->ne[2] == ids->ne[1]);
    GGML_ASSERT(ids->ne[0] % b_like->ne[1] == 0);

    const int64_t input_dim = as->ne[0];
    const int64_t output_dim = as->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_slots = b_like->ne[1];
    const int64_t n_experts = as->ne[2];
    GGML_ASSERT(n_used == 0 || n_tokens <= std::numeric_limits<int64_t>::max() / n_used);
    const int64_t n_routes = n_used * n_tokens;
    GGML_ASSERT(input_dim > 0 && output_dim > 0 && n_slots > 0);
    GGML_ASSERT(n_routes <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(input_dim <= std::numeric_limits<int>::max());
    GGML_ASSERT(output_dim <= std::numeric_limits<int>::max());

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool());
    const bool ids_on_device = ids->buffer && !ggml_backend_buffer_is_host(ids->buffer);
    const int32_t * ids_ptr = (const int32_t *) ids->data;
    if (!ids_on_device) {
        ids_device.alloc(ggml_nbytes(ids) / sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(ids_device.ptr, ids->data, ggml_nbytes(ids), cudaMemcpyHostToDevice, stream));
        ids_ptr = ids_device.ptr;
    }

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));

    if (n_routes == 0) {
        return;
    }
    GGML_ASSERT(n_used <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(n_slots <= std::numeric_limits<int32_t>::max());
    const uint3 n_used_fdv = init_fastdiv_values(static_cast<uint64_t>(n_used));
    const uint3 n_slots_fdv = init_fastdiv_values(static_cast<uint64_t>(n_slots));

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec compute_type = ggml_prec_get_src(dst, 1);
#if defined(GGML_USE_HGGC)
    const bool use_fp16 = false;
#else
    const bool use_fp16 = compute_type == GGML_PREC_F16
        ? fast_fp16_hardware_available(cc)
        : compute_type == GGML_PREC_UNDEFINED && as->type != GGML_TYPE_F32 && as->type != GGML_TYPE_BF16 &&
            fast_fp16_hardware_available(cc);
#endif // GGML_USE_HGGC
    const bool use_bf16 = compute_type == GGML_PREC_BF16
        ? fast_bf16_hardware_available(cc)
        : compute_type == GGML_PREC_UNDEFINED && as->type == GGML_TYPE_BF16 &&
            fast_bf16_hardware_available(cc);
    const bool use_fp32 = !use_fp16 && !use_bf16;

    constexpr int64_t max_route_batch_capacity = 256;
    constexpr size_t max_weight_temp_bytes = 64u * 1024u * 1024u;
    constexpr size_t max_route_temp_bytes = 32u * 1024u * 1024u;
    const auto & device_info = ggml_cuda_info().devices[ctx.device];
    const size_t device_vram = device_info.total_vram;
    GGML_ASSERT(device_vram > 0);
    // Use the virtual device's total VRAM instead of querying transient free VRAM.
    const size_t weight_temp_budget = std::max<size_t>(1, std::min(max_weight_temp_bytes, device_vram / 16));
    const size_t compute_type_size = use_fp16 || use_bf16 ? sizeof(half) : sizeof(float);
    const size_t bytes_per_output = static_cast<size_t>(input_dim) * compute_type_size;
    const int64_t memory_limited_chunk = bytes_per_output == 0 ? output_dim :
        static_cast<int64_t>(weight_temp_budget / bytes_per_output);
    const int64_t weight_chunk_capacity = std::min(output_dim,
        std::max<int64_t>(1, memory_limited_chunk));

    const size_t route_temp_budget = std::max<size_t>(1, std::min(max_route_temp_bytes, device_vram / 32));
    const size_t gathered_dim_per_route = static_cast<size_t>(use_fp32 ? output_dim : weight_chunk_capacity);
    const size_t gathered_bytes_per_route = gathered_dim_per_route * compute_type_size;
    const size_t gradient_bytes_per_route = static_cast<size_t>(input_dim) * sizeof(float);
    const size_t bytes_per_route = gathered_bytes_per_route + gradient_bytes_per_route;
    const int64_t budget_routes = static_cast<int64_t>(std::max<size_t>(
        1, route_temp_budget / std::max<size_t>(1, bytes_per_route)));
    const int64_t max_batch_routes = std::min(n_tokens,
        std::min(max_route_batch_capacity, budget_routes));
    GGML_ASSERT(max_batch_routes > 0 && max_batch_routes <= std::numeric_limits<int>::max());

    ggml_cuda_pool_alloc<int32_t> pairs(ctx.pool(), static_cast<size_t>(n_routes));
    ggml_cuda_pool_alloc<int32_t> ids_src(ctx.pool(), static_cast<size_t>(n_routes));
    const size_t n_tile_specs = static_cast<size_t>(
        (n_routes + max_batch_routes - 1) / max_batch_routes + n_experts);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), n_tile_specs);

    const int si1 = static_cast<int>(ids->nb[1] / sizeof(int32_t));
    std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> expert_tiles;
    std::vector<int32_t> offsets_host;
    ggml_cuda_launch_and_collect_mm_id_expert_ranges(
        ids_ptr, ids_src.ptr, pairs.ptr, tile_spec.ptr, n_tile_specs,
        static_cast<int>(n_experts), static_cast<int>(n_tokens),
        static_cast<int>(n_used), static_cast<int>(n_used),
        static_cast<int>(max_batch_routes), si1, static_cast<int>(n_used),
        false, false, stream, nullptr, expert_tiles, offsets_host);
    for (const auto & tiles : expert_tiles) {
        for (const ggml_cuda_mm_id_tile_spec & tile : tiles) {
            GGML_ASSERT(tile.col_high - tile.col_low <= max_batch_routes);
        }
    }

    const int64_t n_active_routes = offsets_host.back();
    if (n_active_routes == 0) {
        return;
    }

    const float * grad_ptr = (const float *) grad->data;
    float * dst_ptr = (float *) dst->data;
    const to_fp16_cuda_t to_fp16 = use_fp16 && as->type != GGML_TYPE_F16
        ? ggml_get_to_fp16_cuda(as->type) : nullptr;
    const to_bf16_cuda_t to_bf16 = use_bf16 && as->type != GGML_TYPE_BF16
        ? ggml_get_to_bf16_cuda(as->type) : nullptr;
    const bool use_fp32_staging =
        (use_fp16 && as->type != GGML_TYPE_F16 && to_fp16 == nullptr) ||
        (use_bf16 && as->type != GGML_TYPE_BF16 && to_bf16 == nullptr);
    const to_fp32_cuda_t to_fp32 = (use_fp32 && as->type != GGML_TYPE_F32) || use_fp32_staging
        ? ggml_get_to_fp32_cuda(as->type) : nullptr;
    GGML_ASSERT(!use_fp16 || as->type == GGML_TYPE_F16 || to_fp16 != nullptr || to_fp32 != nullptr);
    GGML_ASSERT(!use_bf16 || as->type == GGML_TYPE_BF16 || to_bf16 != nullptr || to_fp32 != nullptr);
    GGML_ASSERT(!use_fp32 || as->type == GGML_TYPE_F32 || to_fp32 != nullptr);

    ggml_cuda_pool_alloc<unsigned int> grad_absmax(ctx.pool());
    ggml_cuda_pool_alloc<float> grad_scales(ctx.pool());
    if (use_fp16) {
        grad_absmax.alloc(1);
        grad_scales.alloc(4);
        ggml_cuda_f16_scale_init(grad, grad_absmax.ptr, grad_scales.ptr, stream, true, true);
    }

    ggml_cuda_pool_alloc<float> weights_f32(ctx.pool());
    ggml_cuda_pool_alloc<half> weights_f16(ctx.pool());
    ggml_cuda_pool_alloc<nv_bfloat16> weights_bf16(ctx.pool());
    if (use_fp16 && as->type != GGML_TYPE_F16) {
        weights_f16.alloc(static_cast<size_t>(input_dim * weight_chunk_capacity));
    } else if (use_bf16 && as->type != GGML_TYPE_BF16) {
        weights_bf16.alloc(static_cast<size_t>(input_dim * weight_chunk_capacity));
    }
    if ((use_fp32 && as->type != GGML_TYPE_F32) || use_fp32_staging) {
        weights_f32.alloc(static_cast<size_t>(input_dim * weight_chunk_capacity));
    }

    ggml_cuda_pool_alloc<float> gathered(ctx.pool());
    ggml_cuda_pool_alloc<half> gathered_f16(ctx.pool());
    ggml_cuda_pool_alloc<nv_bfloat16> gathered_bf16(ctx.pool());
    ggml_cuda_pool_alloc<float> input_gradient(ctx.pool());
    if (use_fp32) {
        gathered.alloc(static_cast<size_t>(max_batch_routes * output_dim));
    } else if (use_fp16) {
        gathered_f16.alloc(static_cast<size_t>(max_batch_routes * weight_chunk_capacity));
    } else if (use_bf16) {
        gathered_bf16.alloc(static_cast<size_t>(max_batch_routes * weight_chunk_capacity));
    }
    input_gradient.alloc(static_cast<size_t>(max_batch_routes * input_dim));

    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
#if !defined(GGML_USE_HGGC)
    cublasPointerMode_t old_pointer_mode = CUBLAS_POINTER_MODE_HOST;
    CUBLAS_CHECK(cublasGetPointerMode(handle, &old_pointer_mode));
    const cublasPointerMode_t target_pointer_mode = use_fp16
        ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST;
    if (old_pointer_mode != target_pointer_mode) {
        CUBLAS_CHECK(cublasSetPointerMode(handle, target_pointer_mode));
    }
#endif // !GGML_USE_HGGC

    const int64_t grad_nb0 = grad->nb[0] / sizeof(float);
    const int64_t grad_nb1 = grad->nb[1] / sizeof(float);
    const int64_t grad_nb2 = grad->nb[2] / sizeof(float);
    const int64_t dst_nb1 = dst->nb[1] / sizeof(float);
    const int64_t dst_nb2 = dst->nb[2] / sizeof(float);

    if (use_fp16) {
        mul_mat_id_back_compute<half>(
            as, expert_tiles, offsets_host, pairs.ptr, grad_ptr, dst_ptr,
            input_dim, output_dim, weight_chunk_capacity,
            grad_nb0, grad_nb1, grad_nb2, dst_nb1, dst_nb2,
            to_fp16, to_fp32, weights_f16.ptr, weights_f32.ptr,
            gathered_f16.ptr, input_gradient.ptr, grad_scales.ptr, grad_scales.ptr + 1,
            CUDA_R_16F, handle, stream, n_used_fdv, n_slots_fdv);
    } else if (use_bf16) {
        mul_mat_id_back_compute<nv_bfloat16>(
            as, expert_tiles, offsets_host, pairs.ptr, grad_ptr, dst_ptr,
            input_dim, output_dim, weight_chunk_capacity,
            grad_nb0, grad_nb1, grad_nb2, dst_nb1, dst_nb2,
            to_bf16, to_fp32, weights_bf16.ptr, weights_f32.ptr,
            gathered_bf16.ptr, input_gradient.ptr, nullptr, nullptr,
            CUDA_R_16BF, handle, stream, n_used_fdv, n_slots_fdv);
    } else {
        mul_mat_id_back_compute<float>(
            as, expert_tiles, offsets_host, pairs.ptr, grad_ptr, dst_ptr,
            input_dim, output_dim, weight_chunk_capacity,
            grad_nb0, grad_nb1, grad_nb2, dst_nb1, dst_nb2,
            to_fp32, to_fp32, weights_f32.ptr, weights_f32.ptr,
            gathered.ptr, input_gradient.ptr, nullptr, nullptr,
            CUDA_R_32F, handle, stream, n_used_fdv, n_slots_fdv);
    }
#if !defined(GGML_USE_HGGC)
    if (old_pointer_mode != target_pointer_mode) {
        CUBLAS_CHECK(cublasSetPointerMode(handle, old_pointer_mode));
    }
#endif // !GGML_USE_HGGC
}

static void ggml_cuda_collect_mm_id_expert_ranges(
        const std::vector<ggml_cuda_mm_id_tile_spec> & tile_specs,
        const int n_experts, const bool require_all_experts,
        std::vector<ggml_cuda_mm_id_tile_spec> * expert_ranges,
        std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> & expert_tiles,
        std::vector<int32_t> & expert_offsets) {
    if (expert_ranges != nullptr) {
        expert_ranges->resize(static_cast<size_t>(n_experts));
    }
    expert_tiles.assign(static_cast<size_t>(n_experts), {});

    std::vector<int32_t> expert_begin(static_cast<size_t>(n_experts), std::numeric_limits<int32_t>::max());
    std::vector<int32_t> expert_end(static_cast<size_t>(n_experts), 0);
    std::vector<bool> expert_found(static_cast<size_t>(n_experts), false);

    for (const ggml_cuda_mm_id_tile_spec & spec : tile_specs) {
        if (spec.expert < 0) {
            continue;
        }
        GGML_ASSERT(spec.expert < n_experts);
        GGML_ASSERT(spec.col_low >= 0 && spec.col_high >= spec.col_low);
        const size_t expert = static_cast<size_t>(spec.expert);
        expert_found[expert] = true;
        expert_begin[expert] = std::min(expert_begin[expert], spec.col_low);
        expert_end[expert] = std::max(expert_end[expert], spec.col_high);
        if (spec.col_high > spec.col_low) {
            expert_tiles[expert].push_back(spec);
        }
    }

    expert_offsets.assign(static_cast<size_t>(n_experts) + 1, 0);
    for (int expert = 0; expert < n_experts; ++expert) {
        const size_t e = static_cast<size_t>(expert);
        GGML_ASSERT(!require_all_experts || expert_found[e]);

        const int32_t begin = expert_found[e] ? expert_begin[e] : expert_offsets[e];
        const int32_t end = expert_found[e] ? expert_end[e] : begin;
        auto & tiles = expert_tiles[e];
        std::sort(tiles.begin(), tiles.end(), [](const auto & a, const auto & b) {
            return a.col_low < b.col_low;
        });

        int32_t next_route = begin;
        for (const ggml_cuda_mm_id_tile_spec & tile : tiles) {
            GGML_ASSERT(tile.col_low == next_route);
            GGML_ASSERT(tile.col_high > tile.col_low);
            next_route = tile.col_high;
        }

        GGML_ASSERT(begin == expert_offsets[e]);
        GGML_ASSERT(next_route == end);
        if (expert_ranges != nullptr) {
            (*expert_ranges)[e] = { expert, begin, end, 0 };
        }
        expert_offsets[e + 1] = end;
    }
}

void ggml_cuda_launch_and_collect_mm_id_expert_ranges(
        const int32_t * ids, int32_t * ids_src, int32_t * ids_dst,
        ggml_cuda_mm_id_tile_spec * tile_spec, const size_t n_tile_specs,
        const int n_experts, const int n_tokens, const int n_expert_used,
        const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        const bool require_all_experts, cudaStream_t stream,
        std::vector<ggml_cuda_mm_id_tile_spec> * expert_ranges,
        std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> & expert_tiles,
        std::vector<int32_t> & expert_offsets) {
    CUDA_CHECK(cudaMemsetAsync(tile_spec, 0xFF,
        n_tile_specs * sizeof(ggml_cuda_mm_id_tile_spec), stream));
    ggml_cuda_launch_mm_ids_helper(
        ids, ids_src, ids_dst, tile_spec, n_experts, n_tokens, n_expert_used,
        nchannels_y, tile_width, si1, sis1, write_inverse,
        /*dst =*/ nullptr, /*nrows =*/ 0, /*stride_channel_dst =*/ 0, /*stride_col_dst =*/ 0, GGML_TYPE_F32, stream);
    CUDA_CHECK(cudaGetLastError());

    std::vector<ggml_cuda_mm_id_tile_spec> tile_specs_host(n_tile_specs);
    CUDA_CHECK(cudaMemcpyAsync(tile_specs_host.data(), tile_spec,
        n_tile_specs * sizeof(ggml_cuda_mm_id_tile_spec), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    ggml_cuda_collect_mm_id_expert_ranges(
        tile_specs_host, n_experts, require_all_experts,
        expert_ranges, expert_tiles, expert_offsets);
}
