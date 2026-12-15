#pragma once

#ifdef GGML_CUDA_USE_CUB

#include <cub/version.cuh>
#include <cub/block/block_reduce.cuh>

// CUB 3.0 removed cub::Max in favor of cuda::maximum.
#if CUB_VERSION >= 300000

#include <cuda/functional>
template <typename T>
using ggml_cuda_cub_max_op = cuda::maximum<T>;

#else

template <typename T>
using ggml_cuda_cub_max_op = cub::Max;

#endif // CUB_VERSION >= 300000

#endif // GGML_CUDA_USE_CUB
