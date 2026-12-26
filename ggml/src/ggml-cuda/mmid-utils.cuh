#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mmid.cuh"

void ggml_cuda_launch_and_collect_mm_id_expert_ranges(
        const int32_t * ids, int32_t * ids_src, int32_t * ids_dst,
        ggml_cuda_mm_id_tile_spec * tile_spec, const size_t n_tile_specs,
        const int n_experts, const int n_tokens, const int n_expert_used,
        const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        const bool require_all_experts, cudaStream_t stream,
        std::vector<ggml_cuda_mm_id_tile_spec> * expert_ranges,
        std::vector<std::vector<ggml_cuda_mm_id_tile_spec>> & expert_tiles,
        std::vector<int32_t> & expert_offsets);
