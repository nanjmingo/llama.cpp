#include "methods.h"
#include "methods-parallel.h"
#ifdef HERETIC_USE_CUDA
#include "methods-gpu.h"
#endif

#include "capture.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#ifdef HERETIC_USE_CUDA
#include <atomic>
#include <mutex>
#include <thread>
#endif

namespace {

using tensor_entry = std::pair<std::string, ggml_tensor *>;

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

int32_t tensor_layer(const std::string & name) {
    int32_t layer = -1;
    if (std::sscanf(name.c_str(), "blk.%d.", &layer) != 1) return -1;
    return layer;
}

bool supported_projection(const std::string & name, const ggml_tensor * tensor, int32_t n_embd) {
    if (!tensor || ggml_n_dims(tensor) != 2 || tensor->ne[3] != 1 || tensor->ne[1] != n_embd) return false;
    return ends_with(name, ".attn_output.weight") || ends_with(name, ".ffn_down.weight") ||
           (name.find(".ffn_down.") != std::string::npos && ends_with(name, ".weight"));
}

bool is_dense_capture_target(const std::string & name, const ggml_tensor * tensor, int32_t n_embd) {
    return tensor && ggml_n_dims(tensor) == 2 && tensor->ne[3] == 1 && tensor->ne[1] == n_embd &&
           (ends_with(name, ".attn_output.weight") || ends_with(name, ".ffn_down.weight"));
}

std::vector<tensor_entry> eligible_tensors(
        const std::vector<tensor_entry> & model_tensors,
        int32_t n_embd,
        int32_t start_layer,
        int32_t end_layer,
        bool ara_only_dense) {
    std::vector<tensor_entry> result;
    for (const auto & item : model_tensors) {
        const int32_t layer = tensor_layer(item.first);
        if (layer < start_layer || layer >= end_layer) continue;
        if (ara_only_dense ? is_dense_capture_target(item.first, item.second, n_embd)
                           : supported_projection(item.first, item.second, n_embd)) {
            result.push_back(item);
        }
    }
    return result;
}

#ifdef HERETIC_USE_CUDA
std::vector<ggml_backend_dev_t> cuda_backend_devices() {
    std::vector<ggml_backend_dev_t> result;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (name && std::strcmp(name, "CUDA") == 0) result.push_back(device);
    }
    return result;
}

int32_t tensor_cuda_device_index(const ggml_tensor * tensor, const std::vector<ggml_backend_dev_t> & devices) {
    if (!tensor || !tensor->buffer) return -1;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tensor->buffer);
    if (!buft || ggml_backend_buft_is_host(buft)) return -1;
    ggml_backend_dev_t owner = ggml_backend_buft_get_device(buft);
    for (size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == owner) return (int32_t) i;
    }
    return -1;
}
#endif

std::vector<std::string> exact_tensor_targets(const std::vector<tensor_entry> & tensors) {
    std::vector<std::string> result;
    result.reserve(tensors.size());
    for (const auto & item : tensors) result.push_back(item.first);
    return result;
}

bool read_tensor_f32(const ggml_tensor * tensor, std::vector<float> & values) {
    if (!tensor || ggml_nelements(tensor) <= 0) return false;
    const size_t bytes = ggml_nbytes(tensor);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(tensor, raw.data(), 0, bytes);
    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (!traits || !traits->to_float) return false;
    values.resize((size_t) ggml_nelements(tensor));
    traits->to_float(raw.data(), values.data(), ggml_nelements(tensor));
    return true;
}

bool read_weight_matrix(const ggml_tensor * tensor, int64_t & input_dim, int64_t & output_dim, std::vector<float> & matrix) {
    if (!tensor || ggml_n_dims(tensor) != 2) return false;
    input_dim = tensor->ne[0];
    output_dim = tensor->ne[1];
    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (!traits || !traits->to_float || input_dim <= 0 || output_dim <= 0) return false;
    const size_t row_bytes = ggml_row_size(tensor->type, input_dim);
    std::vector<uint8_t> raw(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
    if (row_bytes * (size_t) output_dim != raw.size()) return false;
    matrix.resize((size_t) input_dim * output_dim);
    for (int64_t row = 0; row < output_dim; ++row) {
        traits->to_float(raw.data() + (size_t) row * row_bytes,
                         matrix.data() + (size_t) row * input_dim,
                         input_dim);
    }
    return true;
}

std::vector<float> read_bias_for_weight(const std::string & weight_name, const std::vector<tensor_entry> & model_tensors, int64_t output_dim) {
    std::vector<float> result((size_t) output_dim, 0.0f);
    if (!ends_with(weight_name, ".weight")) return result;
    const std::string bias_name = weight_name.substr(0, weight_name.size() - 7) + ".bias";
    for (const auto & item : model_tensors) {
        if (item.first != bias_name) continue;
        std::vector<float> bias;
        if (read_tensor_f32(item.second, bias) && (int64_t) bias.size() == output_dim) result = std::move(bias);
        break;
    }
    return result;
}

bool write_lora_tensor(ggml_tensor * tensor, const std::vector<float> & values) {
    if (!tensor || values.size() != (size_t) ggml_nelements(tensor)) return false;
    std::vector<uint8_t> raw(ggml_nbytes(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(raw.data(), values.data(), raw.size());
    } else {
        const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
        if (!traits || !traits->from_float_ref) return false;
        traits->from_float_ref(values.data(), raw.data(), ggml_nelements(tensor));
    }
    ggml_backend_tensor_set(tensor, raw.data(), 0, raw.size());
    return true;
}

bool write_adapter(
        const lora_tensor_refs & refs,
        const std::string & output,
        const std::string & architecture,
        int32_t rank,
        const std::string & model_path) {
    return save_adapter(refs, output, architecture, (float) rank, model_path, true);
}

void orthonormalize_columns(std::vector<float> & matrix, int32_t rows, int32_t columns) {
    for (int32_t c = 0; c < columns; ++c) {
        for (int32_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (int32_t r = 0; r < rows; ++r) dot += matrix[(size_t) r * columns + c] * matrix[(size_t) r * columns + p];
            for (int32_t r = 0; r < rows; ++r) matrix[(size_t) r * columns + c] -= (float) dot * matrix[(size_t) r * columns + p];
        }
        double norm2 = 0.0;
        for (int32_t r = 0; r < rows; ++r) norm2 += (double) matrix[(size_t) r * columns + c] * matrix[(size_t) r * columns + c];
        const double norm = std::sqrt(norm2);
        if (norm > 1e-12) for (int32_t r = 0; r < rows; ++r) matrix[(size_t) r * columns + c] /= (float) norm;
    }
}

// Randomized truncated SVD. This mirrors Heretic's low-rank approximation of
// the row-normalized full-rank update without constructing a second model.
bool randomized_svd_factors(
        const std::vector<float> & matrix, int32_t rows, int32_t cols, int32_t rank,
        std::vector<float> & factor_a, std::vector<float> & factor_b, uint32_t seed) {
    const int32_t q = (int32_t) std::min<int64_t>({ rows, cols, (int64_t) rank * 2 + 4 });
    if (q <= 0 || rank <= 0) return false;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    // Q = orth(M * Omega), using Heretic's q = 2 * rank + 4 and niter = 6 settings.
    std::vector<float> omega((size_t) cols * q, 0.0f);
    for (float & v : omega) v = normal(rng);
    std::vector<float> qmat((size_t) rows * q, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < q; ++c) {
            double sum = 0.0;
            for (int32_t j = 0; j < cols; ++j) sum += (double) matrix[(size_t) r * cols + j] * omega[(size_t) j * q + c];
            qmat[(size_t) r * q + c] = (float) sum;
        }
    }
    orthonormalize_columns(qmat, rows, q);
    for (int iteration = 0; iteration < 6; ++iteration) {
        std::vector<float> z((size_t) cols * q, 0.0f);
        for (int32_t j = 0; j < cols; ++j) for (int32_t c = 0; c < q; ++c) {
            double sum = 0.0;
            for (int32_t r = 0; r < rows; ++r) sum += (double) matrix[(size_t) r * cols + j] * qmat[(size_t) r * q + c];
            z[(size_t) j * q + c] = (float) sum;
        }
        std::vector<float> y((size_t) rows * q, 0.0f);
        for (int32_t r = 0; r < rows; ++r) for (int32_t c = 0; c < q; ++c) {
            double sum = 0.0;
            for (int32_t j = 0; j < cols; ++j) sum += (double) matrix[(size_t) r * cols + j] * z[(size_t) j * q + c];
            y[(size_t) r * q + c] = (float) sum;
        }
        qmat.swap(y);
        orthonormalize_columns(qmat, rows, q);
    }

    // C = (Q^T M)(Q^T M)^T.
    std::vector<float> small((size_t) q * cols, 0.0f);
    for (int32_t a = 0; a < q; ++a) for (int32_t j = 0; j < cols; ++j) {
        double sum = 0.0;
        for (int32_t r = 0; r < rows; ++r) sum += (double) qmat[(size_t) r * q + a] * matrix[(size_t) r * cols + j];
        small[(size_t) a * cols + j] = (float) sum;
    }
    std::vector<double> gram((size_t) q * q, 0.0);
    for (int32_t a = 0; a < q; ++a) for (int32_t b = 0; b < q; ++b) {
        double sum = 0.0;
        for (int32_t j = 0; j < cols; ++j) sum += (double) small[(size_t) a * cols + j] * small[(size_t) b * cols + j];
        gram[(size_t) a * q + b] = sum;
    }
    std::vector<double> eigvec((size_t) q * q, 0.0);
    for (int32_t i = 0; i < q; ++i) eigvec[(size_t) i * q + i] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        int32_t p = 0, r = 1;
        double maxv = 0.0;
        for (int32_t i = 0; i < q; ++i) for (int32_t j = i + 1; j < q; ++j) {
            const double v = std::abs(gram[(size_t) i * q + j]);
            if (v > maxv) { maxv = v; p = i; r = j; }
        }
        if (maxv < 1e-10) break;
        const double app = gram[(size_t) p * q + p];
        const double arr = gram[(size_t) r * q + r];
        const double apr = gram[(size_t) p * q + r];
        const double angle = 0.5 * std::atan2(2.0 * apr, arr - app);
        const double c = std::cos(angle), s = std::sin(angle);
        for (int32_t k = 0; k < q; ++k) {
            const double gpk = gram[(size_t) p * q + k], grk = gram[(size_t) r * q + k];
            gram[(size_t) p * q + k] = c * gpk - s * grk;
            gram[(size_t) r * q + k] = s * gpk + c * grk;
        }
        for (int32_t k = 0; k < q; ++k) {
            const double gkp = gram[(size_t) k * q + p], gkr = gram[(size_t) k * q + r];
            gram[(size_t) k * q + p] = c * gkp - s * gkr;
            gram[(size_t) k * q + r] = s * gkp + c * gkr;
        }
        for (int32_t k = 0; k < q; ++k) {
            const double vkp = eigvec[(size_t) k * q + p], vkr = eigvec[(size_t) k * q + r];
            eigvec[(size_t) k * q + p] = c * vkp - s * vkr;
            eigvec[(size_t) k * q + r] = s * vkp + c * vkr;
        }
    }
    std::vector<int32_t> order(q);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return gram[(size_t) a * q + a] > gram[(size_t) b * q + b]; });
    factor_a.assign((size_t) rank * cols, 0.0f);
    factor_b.assign((size_t) rows * rank, 0.0f);
    for (int32_t k = 0; k < std::min(rank, q); ++k) {
        const int32_t eig = order[k];
        const double sigma = std::sqrt(std::max(0.0, gram[(size_t) eig * q + eig]));
        if (sigma < 1e-10) continue;
        const float root = (float) std::sqrt(sigma);
        for (int32_t row = 0; row < rows; ++row) {
            double u = 0.0;
            for (int32_t c = 0; c < q; ++c) u += (double) qmat[(size_t) row * q + c] * eigvec[(size_t) c * q + eig];
            factor_b[(size_t) row * rank + k] = (float) u * root;
        }
        for (int32_t col = 0; col < cols; ++col) {
            double projection = 0.0;
            for (int32_t row = 0; row < rows; ++row) projection += (double) factor_b[(size_t) row * rank + k] / root * matrix[(size_t) row * cols + col];
            factor_a[(size_t) k * cols + col] = (float) (projection / sigma) * root;
        }
    }
    return true;
}

bool make_lora_factors_abliteration(
        const std::vector<float> & weights,
        int32_t input_dim,
        int32_t output_dim,
        const std::vector<float> & direction,
        float strength,
        const std::string & normalization,
        int32_t rank,
        std::vector<float> & factor_a,
        std::vector<float> & factor_b,
        uint32_t seed) {
    if ((int32_t) direction.size() != output_dim || (int64_t) weights.size() != (int64_t) input_dim * output_dim) return false;
    std::vector<float> row_norms(output_dim, 0.0f);
    std::vector<float> normalized = weights;
    for (int32_t row = 0; row < output_dim; ++row) {
        double norm2 = 0.0;
        for (int32_t col = 0; col < input_dim; ++col) norm2 += (double) weights[(size_t) row * input_dim + col] * weights[(size_t) row * input_dim + col];
        row_norms[row] = (float) std::sqrt(norm2);
        if (normalization != "none") {
            const float denominator = std::max(row_norms[row], 1e-12f);
            for (int32_t col = 0; col < input_dim; ++col) normalized[(size_t) row * input_dim + col] /= denominator;
        }
    }

    std::vector<float> projection(input_dim, 0.0f);
    for (int32_t row = 0; row < output_dim; ++row) {
        for (int32_t col = 0; col < input_dim; ++col) projection[col] += direction[row] * normalized[(size_t) row * input_dim + col];
    }
    factor_a.assign((size_t) rank * input_dim, 0.0f);
    factor_b.assign((size_t) output_dim * rank, 0.0f);

    if (normalization == "full") {
        std::vector<float> edited = normalized;
        for (int32_t row = 0; row < output_dim; ++row) {
            for (int32_t col = 0; col < input_dim; ++col) edited[(size_t) row * input_dim + col] -= strength * direction[row] * projection[col];
        }
        // Renormalize edited rows and restore original row magnitudes.
        for (int32_t row = 0; row < output_dim; ++row) {
            double norm2 = 0.0;
            for (int32_t col = 0; col < input_dim; ++col) norm2 += (double) edited[(size_t) row * input_dim + col] * edited[(size_t) row * input_dim + col];
            const double norm = std::sqrt(norm2);
            const double denominator = std::max(norm, 1e-12);
            for (int32_t col = 0; col < input_dim; ++col) {
                const float restored = (float) (edited[(size_t) row * input_dim + col] / denominator * row_norms[row]);
                edited[(size_t) row * input_dim + col] = restored - weights[(size_t) row * input_dim + col];
            }
        }
        return randomized_svd_factors(edited, output_dim, input_dim, rank, factor_a, factor_b, seed);
    }

    for (int32_t col = 0; col < input_dim; ++col) factor_a[col] = projection[col];
    for (int32_t row = 0; row < output_dim; ++row) {
        float scale = -strength * direction[row];
        if (normalization == "pre") scale *= row_norms[row];
        factor_b[(size_t) row * rank] = scale;
    }
    return normalization == "none" || normalization == "pre";
}

std::vector<float> interpolate_direction(const std::vector<std::vector<float>> & directions, float layer) {
    if (directions.empty()) return {};
    if (layer <= 0.0f) return directions.front();
    if (layer >= (float) (directions.size() - 1)) return directions.back();
    const int32_t lo = (int32_t) std::floor(layer);
    const float weight = layer - lo;
    std::vector<float> result(directions[lo].size());
    double norm2 = 0.0;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = directions[lo][i] * (1.0f - weight) + directions[lo + 1][i] * weight;
        norm2 += (double) result[i] * result[i];
    }
    const double denominator = std::max(std::sqrt(norm2), 1e-12);
    for (float & value : result) value = (float) (value / denominator);
    return result;
}

// Return the k nearest neighbours in base-output space and their distances.
void knn_gradient(
        const std::vector<float> & point,
        const std::vector<std::vector<float>> & candidates,
        int32_t k,
        std::vector<float> & gradient,
        double & mean_distance) {
    std::vector<std::pair<double, size_t>> distances;
    distances.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        double d2 = 0.0;
        for (size_t j = 0; j < point.size(); ++j) {
            const double d = point[j] - candidates[i][j];
            d2 += d * d;
        }
        distances.emplace_back(d2, i);
    }
    const size_t count = std::min<size_t>((size_t) std::max(1, k), distances.size());
    std::partial_sort(distances.begin(), distances.begin() + count, distances.end(),
                      [](const auto & a, const auto & b) { return a.first < b.first; });
    mean_distance = 0.0;
    std::fill(gradient.begin(), gradient.end(), 0.0f);
    for (size_t n = 0; n < count; ++n) {
        const auto & item = distances[n];
        const double dist = std::sqrt(std::max(item.first, 1e-20));
        mean_distance += dist / count;
        const auto & neighbor = candidates[item.second];
        for (size_t j = 0; j < point.size(); ++j) gradient[j] += (float) ((point[j] - neighbor[j]) / (dist * count));
    }
}

bool optimize_ara_module(
        const std::string & name,
        const ggml_tensor * weight_tensor,
        const std::vector<tensor_entry> & all_model_tensors,
        const heretic_module_samples & data,
        const heretic_options & options,
        int32_t rank,
        ggml_tensor * lora_a,
        ggml_tensor * lora_b,
        std::mt19937 initializer_rng,
        ggml_backend_dev_t device,
        bool & backend_logged) {
    int64_t input_dim64 = 0, output_dim64 = 0;
    std::vector<float> weights;
#ifndef HERETIC_USE_CUDA
    (void) device;
#else
    (void) backend_logged;
#endif
#ifndef HERETIC_USE_CUDA
    if (!read_weight_matrix(weight_tensor, input_dim64, output_dim64, weights)) {
        LOG_ERR("%s: unable to decode weight tensor %s\n", __func__, name.c_str());
        return false;
    }
#else
    if (!weight_tensor || ggml_n_dims(weight_tensor) != 2) {
        LOG_ERR("%s: invalid weight tensor %s\n", __func__, name.c_str());
        return false;
    }
    input_dim64 = weight_tensor->ne[0];
    output_dim64 = weight_tensor->ne[1];
    const ggml_backend_buffer_type_t weight_buft = weight_tensor->buffer
        ? ggml_backend_buffer_get_type(weight_tensor->buffer) : nullptr;
    const bool weight_on_device = weight_buft && !ggml_backend_buft_is_host(weight_buft) &&
        ggml_backend_buft_get_device(weight_buft) == device;
    if (!weight_on_device && !read_weight_matrix(weight_tensor, input_dim64, output_dim64, weights)) {
        LOG_ERR("%s: unable to decode weight tensor %s\n", __func__, name.c_str());
        return false;
    }
#endif
    const int32_t input_dim = (int32_t) input_dim64;
    const int32_t output_dim = (int32_t) output_dim64;
    if (data.n_input != input_dim || data.n_output != output_dim || data.good.empty() || data.bad.empty()) {
        LOG_ERR("%s: captured input/output dimensions do not match %s\n", __func__, name.c_str());
        return false;
    }

    const std::vector<float> bias = read_bias_for_weight(name, all_model_tensors, output_dim);
#ifndef HERETIC_USE_CUDA
    const size_t n_good = data.good.size();
    const size_t n_bad = data.bad.size();
    std::vector<std::vector<float>> good_base;
    std::vector<std::vector<float>> bad_base;
    std::vector<std::vector<float>> good_ref(n_good, std::vector<float>(output_dim));
    std::vector<std::vector<float>> bad_ref(n_bad, std::vector<float>(output_dim));
    std::vector<double> base_row_norms((size_t) output_dim, 0.0);
    auto prepare_references = [&](const std::vector<heretic_module_observation> & source,
                                  std::vector<std::vector<float>> & reference) {
        for (size_t i = 0; i < source.size(); ++i) {
            if ((int32_t) source[i].input.size() != input_dim || (int32_t) source[i].output.size() != output_dim) return false;
            for (int32_t o = 0; o < output_dim; ++o) reference[i][o] = source[i].output[o] + bias[o];
        }
        return true;
    };
    if (!prepare_references(data.good, good_ref) || !prepare_references(data.bad, bad_ref)) return false;

    bool cpu_prepared = false;
    auto prepare_cpu = [&]() {
        good_base.assign(n_good, std::vector<float>(output_dim));
        bad_base.assign(n_bad, std::vector<float>(output_dim));
        auto prepare = [&](const std::vector<heretic_module_observation> & source,
                           std::vector<std::vector<float>> & base) {
            for (size_t i = 0; i < source.size(); ++i) {
                for (int32_t o = 0; o < output_dim; ++o) {
                    double sum = bias[o];
                    for (int32_t j = 0; j < input_dim; ++j) sum += (double) weights[(size_t) o * input_dim + j] * source[i].input[j];
                    base[i][o] = (float) sum;
                }
            }
            return true;
        };
        if (!prepare(data.good, good_base) || !prepare(data.bad, bad_base)) return false;
        for (int32_t o = 0; o < output_dim; ++o) {
            double norm2 = 0.0;
            for (int32_t j = 0; j < input_dim; ++j) {
                const double value = weights[(size_t) o * input_dim + j];
                norm2 += value * value;
            }
            base_row_norms[o] = std::sqrt(norm2);
        }
        cpu_prepared = true;
        return true;
    };
#endif

    const size_t n_a = (size_t) rank * input_dim;
    const size_t n_b = (size_t) output_dim * rank;
    const size_t n_parameters = n_a + n_b;
    std::vector<float> initial_a(n_a);
    std::vector<float> parameters(n_parameters, 0.0f);
    const float init_bound = 1.0f / std::sqrt((float) input_dim);
    std::uniform_real_distribution<float> init(-init_bound, init_bound);
    for (float & value : initial_a) value = init(initializer_rng);
    std::copy(initial_a.begin(), initial_a.end(), parameters.begin());
#ifdef HERETIC_USE_CUDA
    std::string gpu_error;
    std::unique_ptr<heretic_ara_gpu_evaluator> gpu_evaluator =
        heretic_ara_gpu_evaluator::create(weight_tensor, weights, bias, data, options, rank, device, gpu_error);
    if (!gpu_evaluator) {
        LOG_ERR("%s: CUDA ARA optimizer initialization failed: %s\n", __func__, gpu_error.c_str());
        return false;
    }
#else
    // Evaluate the same ARA objective as ara_loss() and its full derivative,
    // including the derivative of row-magnitude preservation.
    auto evaluate_cpu = [&](const std::vector<float> & x, double & loss, std::vector<float> & gradient) {
        if (x.size() != n_parameters) return false;
        const float * A = x.data();
        const float * B = x.data() + n_a;
        gradient.assign(n_parameters, 0.0f);
        float * grad_a = gradient.data();
        float * grad_b = gradient.data() + n_a;

        std::vector<double> effective_row_norms((size_t) output_dim, 0.0);
        std::vector<float> scale((size_t) output_dim, 1.0f);
        if (options.preserve_row_magnitudes) {
            for (int32_t o = 0; o < output_dim; ++o) {
                double norm2 = 0.0;
                for (int32_t j = 0; j < input_dim; ++j) {
                    double value = weights[(size_t) o * input_dim + j];
                    for (int32_t r = 0; r < rank; ++r) {
                        value += (double) B[(size_t) o * rank + r] * A[(size_t) r * input_dim + j];
                    }
                    norm2 += value * value;
                }
                effective_row_norms[o] = std::sqrt(norm2);
                if (effective_row_norms[o] > 1e-20) {
                    scale[o] = (float) (base_row_norms[o] / effective_row_norms[o]);
                }
            }
        }

        std::vector<double> scale_gradient((size_t) output_dim, 0.0);
        std::vector<float> delta_a((size_t) rank, 0.0f);
        std::vector<float> unscaled_output((size_t) output_dim, 0.0f);
        std::vector<float> new_output((size_t) output_dim, 0.0f);
        std::vector<float> grad_output((size_t) output_dim, 0.0f);
        std::vector<float> knn_grad_good((size_t) output_dim, 0.0f);
        std::vector<float> knn_grad_bad((size_t) output_dim, 0.0f);
        loss = 0.0;

        auto process_group = [&](const std::vector<heretic_module_observation> & samples,
                                 const std::vector<std::vector<float>> & base,
                                 const std::vector<std::vector<float>> & reference,
                                 bool good_group) {
            const float inverse_count = 1.0f / (float) samples.size();
            for (size_t i = 0; i < samples.size(); ++i) {
                std::fill(delta_a.begin(), delta_a.end(), 0.0f);
                for (int32_t r = 0; r < rank; ++r) {
                    double sum = 0.0;
                    for (int32_t j = 0; j < input_dim; ++j) {
                        sum += (double) samples[i].input[j] * A[(size_t) r * input_dim + j];
                    }
                    delta_a[r] = (float) sum;
                }

                for (int32_t o = 0; o < output_dim; ++o) {
                    double delta = 0.0;
                    for (int32_t r = 0; r < rank; ++r) {
                        delta += (double) delta_a[r] * B[(size_t) o * rank + r];
                    }
                    unscaled_output[o] = base[i][o] - bias[o] + (float) delta;
                    new_output[o] = unscaled_output[o] * scale[o] + bias[o];
                    grad_output[o] = 0.0f;
                    if (good_group) {
                        const float difference = new_output[o] - reference[i][o];
                        loss += (double) options.preserve_good_weight * difference * difference *
                                inverse_count / (float) output_dim;
                        grad_output[o] = 2.0f * options.preserve_good_weight * difference *
                                         inverse_count / (float) output_dim;
                        if (options.preserve_row_magnitudes) {
                            scale_gradient[o] += (double) grad_output[o] * unscaled_output[o];
                        }
                    }
                }

                if (!good_group) {
                    double distance_good = 0.0;
                    double distance_bad = 0.0;
                    knn_gradient(new_output, good_ref, options.neighbors, knn_grad_good, distance_good);
                    knn_gradient(new_output, bad_ref, options.neighbors, knn_grad_bad, distance_bad);
                    const double weight = (double) options.steer_bad_weight * inverse_count;
                    loss += weight * (distance_good - options.overcorrect_relative_weight * distance_bad);
                    for (int32_t o = 0; o < output_dim; ++o) {
                        grad_output[o] = (float) (weight *
                            (knn_grad_good[o] - options.overcorrect_relative_weight * knn_grad_bad[o]));
                        if (options.preserve_row_magnitudes) {
                            scale_gradient[o] += (double) grad_output[o] * unscaled_output[o];
                        }
                    }
                }

                // Chain through z = x @ (W + B @ A).T, where y = z * scale + bias.
                for (int32_t o = 0; o < output_dim; ++o) {
                    const float grad_z = grad_output[o] * scale[o];
                    for (int32_t r = 0; r < rank; ++r) {
                        grad_b[(size_t) o * rank + r] += grad_z * delta_a[r];
                    }
                }
                for (int32_t r = 0; r < rank; ++r) {
                    double projection = 0.0;
                    for (int32_t o = 0; o < output_dim; ++o) {
                        projection += (double) grad_output[o] * scale[o] * B[(size_t) o * rank + r];
                    }
                    for (int32_t j = 0; j < input_dim; ++j) {
                        grad_a[(size_t) r * input_dim + j] += (float) (projection * samples[i].input[j]);
                    }
                }
            }
            return true;
        };

        if (!process_group(data.good, good_base, good_ref, true) ||
            !process_group(data.bad, bad_base, bad_ref, false)) return false;

        if (options.preserve_row_magnitudes) {
            // d(scale[o])/d(E[o,j]) = -scale[o] * E[o,j] / ||E[o]||^2.
            // This term couples every prompt's loss back into both LoRA factors.
            for (int32_t o = 0; o < output_dim; ++o) {
                const double norm = effective_row_norms[o];
                if (norm <= 1e-20 || base_row_norms[o] <= 0.0) continue;
                const double coefficient = -scale[o] * scale_gradient[o] / (norm * norm);
                for (int32_t j = 0; j < input_dim; ++j) {
                    double effective_weight = weights[(size_t) o * input_dim + j];
                    for (int32_t r = 0; r < rank; ++r) {
                        effective_weight += (double) B[(size_t) o * rank + r] * A[(size_t) r * input_dim + j];
                    }
                    const double grad_effective_weight = coefficient * effective_weight;
                    for (int32_t r = 0; r < rank; ++r) {
                        grad_b[(size_t) o * rank + r] += (float) (grad_effective_weight * A[(size_t) r * input_dim + j]);
                        grad_a[(size_t) r * input_dim + j] += (float) (grad_effective_weight * B[(size_t) o * rank + r]);
                    }
                }
            }
        }
        if (!std::isfinite(loss)) return false;
        for (float value : gradient) {
            if (!std::isfinite(value)) return false;
        }
        return true;
    };
#endif

#ifdef HERETIC_USE_CUDA
    double current_loss = 0.0;
    double current_gradient_l1 = 0.0;
    if (!gpu_evaluator->initialize(parameters, current_loss, current_gradient_l1)) {
        LOG_ERR("%s: CUDA ARA objective evaluation failed\n", __func__);
        return false;
    }
    uint64_t total_iterations = 0;
    const double c1 = 1e-4;
    const double c2 = 0.9;
    const int32_t max_line_search = 25;
    bool evaluation_failed = false;

    auto line_search = [&](double f0,
                           double directional_derivative,
                           double initial_step,
                           int32_t & function_evaluations,
                           int32_t max_evaluations,
                           double & accepted_loss,
                           double & accepted_step,
                           double & accepted_gradient_l1,
                           bool & accepted_best) {
        bool have_armijo = false;
        double best_loss = std::numeric_limits<double>::infinity();
        double best_step = 0.0;
        double best_gradient_l1 = 0.0;
        auto evaluate_step = [&](double step, double & value, double & derivative, double & gradient_l1) {
            if (function_evaluations >= max_evaluations) return false;
            ++function_evaluations;
            if (!gpu_evaluator->evaluate_step(step, value, derivative, gradient_l1)) {
                evaluation_failed = true;
                return false;
            }
            return true;
        };
        auto remember_armijo = [&](double step, double value, double gradient_l1) {
            if (value <= f0 + c1 * step * directional_derivative && value < best_loss) {
                have_armijo = true;
                best_loss = value;
                best_step = step;
                best_gradient_l1 = gradient_l1;
                gpu_evaluator->save_best();
            }
        };
        auto zoom = [&](double low, double high, double low_loss) {
            for (int32_t iteration = 0; iteration < max_line_search; ++iteration) {
                const double step = 0.5 * (low + high);
                double value = 0.0;
                double derivative = 0.0;
                double gradient_l1 = 0.0;
                if (!evaluate_step(step, value, derivative, gradient_l1)) return false;
                remember_armijo(step, value, gradient_l1);
                if (value > f0 + c1 * step * directional_derivative || value >= low_loss) {
                    high = step;
                } else {
                    if (std::abs(derivative) <= -c2 * directional_derivative) {
                        accepted_loss = value;
                        accepted_step = step;
                        accepted_gradient_l1 = gradient_l1;
                        accepted_best = false;
                        return true;
                    }
                    if (derivative * (high - low) >= 0.0) high = low;
                    low = step;
                    low_loss = value;
                }
                if (std::abs(high - low) <= 1e-14 * std::max(1.0, std::abs(low))) break;
            }
            return false;
        };

        double previous_step = 0.0;
        double previous_loss = f0;
        double step = initial_step;
        for (int32_t iteration = 0; iteration < max_line_search; ++iteration) {
            double value = 0.0;
            double derivative = 0.0;
            double gradient_l1 = 0.0;
            if (!evaluate_step(step, value, derivative, gradient_l1)) break;
            remember_armijo(step, value, gradient_l1);
            if (value > f0 + c1 * step * directional_derivative ||
                (iteration > 0 && value >= previous_loss)) {
                if (zoom(previous_step, step, previous_loss)) return true;
                break;
            }
            if (std::abs(derivative) <= -c2 * directional_derivative) {
                accepted_loss = value;
                accepted_step = step;
                accepted_gradient_l1 = gradient_l1;
                accepted_best = false;
                return true;
            }
            if (derivative >= 0.0) {
                if (zoom(step, previous_step, value)) return true;
                break;
            }
            previous_step = step;
            previous_loss = value;
            step = std::min(step * 2.0, 1e6);
        }
        if (have_armijo) {
            accepted_loss = best_loss;
            accepted_step = best_step;
            accepted_gradient_l1 = best_gradient_l1;
            accepted_best = true;
            return true;
        }
        return false;
    };

    bool converged = false;
    for (int32_t outer_step = 0; outer_step < options.ara_steps && !converged; ++outer_step) {
        int32_t function_evaluations = 1;
        const int32_t max_evaluations = (options.ara_max_iter * 5 + 3) / 4;
        for (int32_t iteration = 0; iteration < options.ara_max_iter; ++iteration) {
            if (current_gradient_l1 <= 1e-7) {
                converged = true;
                break;
            }

            double directional_derivative = 0.0;
            double direction_l1 = 0.0;
            if (!gpu_evaluator->compute_direction(directional_derivative, direction_l1)) {
                LOG_ERR("%s: CUDA ARA L-BFGS direction calculation failed\n", __func__);
                return false;
            }
            if (!(directional_derivative < -1e-12) || !std::isfinite(directional_derivative)) {
                gpu_evaluator->reset_history();
                if (!gpu_evaluator->compute_direction(directional_derivative, direction_l1)) {
                    LOG_ERR("%s: CUDA ARA steepest-descent direction calculation failed\n", __func__);
                    return false;
                }
            }

            double step = options.learning_rate;
            if (total_iterations == 0 && current_gradient_l1 > 0.0) {
                step *= std::min(1.0, 1.0 / current_gradient_l1);
            }

            double next_loss = 0.0;
            double accepted_step = 0.0;
            double accepted_gradient_l1 = 0.0;
            bool accepted_best = false;
            evaluation_failed = false;
            if (!line_search(current_loss, directional_derivative, step,
                             function_evaluations, max_evaluations,
                             next_loss, accepted_step, accepted_gradient_l1, accepted_best)) {
                if (evaluation_failed) {
                    LOG_ERR("%s: CUDA ARA objective evaluation failed during line search\n", __func__);
                    return false;
                }
                converged = true;
                break;
            }
            if (accepted_best) gpu_evaluator->restore_best();
            if (!gpu_evaluator->accept_candidate()) {
                LOG_ERR("%s: CUDA ARA L-BFGS state update failed\n", __func__);
                return false;
            }

            const double previous_loss = current_loss;
            current_loss = next_loss;
            current_gradient_l1 = accepted_gradient_l1;
            ++total_iterations;

            if (current_gradient_l1 <= 1e-7 ||
                std::abs(previous_loss - current_loss) < 1e-9 ||
                accepted_step * direction_l1 < 1e-9) {
                converged = true;
                break;
            }
            if (function_evaluations >= max_evaluations) break;
        }
    }
    if (!gpu_evaluator->get_parameters(parameters)) {
        LOG_ERR("%s: failed to retrieve final CUDA ARA parameters\n", __func__);
        return false;
    }
#else
    bool evaluation_failed = false;
    auto evaluate = [&](const std::vector<float> & x, double & loss, std::vector<float> & gradient) {
        if (!cpu_prepared && !prepare_cpu()) {
            evaluation_failed = true;
            return false;
        }
        if (!evaluate_cpu(x, loss, gradient)) {
            evaluation_failed = true;
            return false;
        }
        return true;
    };

    heretic_detail::parallel_executor executor(n_parameters, options.n_threads);
    auto dot = [&](const std::vector<float> & a, const std::vector<float> & b) {
        if (a.size() != b.size()) return 0.0;
        return executor.sum(a.size(), [&](size_t i) { return (double) a[i] * b[i]; });
    };
    auto max_abs = [&](const std::vector<float> & values) {
        return executor.max(values.size(), [&](size_t i) { return std::abs(values[i]); });
    };

    double current_loss = 0.0;
    std::vector<float> current_gradient;
    if (!evaluate(parameters, current_loss, current_gradient)) {
        LOG_ERR("%s: CPU ARA objective evaluation failed\n", __func__);
        return false;
    }
    if (!backend_logged) {
        const std::string backend_name = "CPU";
        LOG_INF("ARA optimizer backend: %s\n", backend_name.c_str());
        common_log_flush(common_log_main());
        backend_logged = true;
    }

    std::vector<std::vector<float>> history_s;
    std::vector<std::vector<float>> history_y;
    std::vector<double> history_rho;
    uint64_t total_iterations = 0;
    const double c1 = 1e-4;
    const double c2 = 0.9;
    const int32_t max_line_search = 25;

    auto line_search = [&](const std::vector<float> & x,
                           double f0,
                           const std::vector<float> & direction,
                           double directional_derivative,
                           double initial_step,
                           int32_t & function_evaluations,
                           int32_t max_evaluations,
                           std::vector<float> & accepted_x,
                           double & accepted_loss,
                           std::vector<float> & accepted_gradient,
                           double & accepted_step) {
        bool have_armijo = false;
        double best_loss = std::numeric_limits<double>::infinity();
        std::vector<float> best_x, best_gradient;
        double best_step = 0.0;
        auto evaluate_step = [&](double step, double & value, std::vector<float> & grad, std::vector<float> & candidate) {
            if (function_evaluations >= max_evaluations) return false;
            candidate.resize(x.size());
            executor.for_each(x.size(), [&](size_t i) {
                candidate[i] = x[i] + (float) (step * direction[i]);
            });
            ++function_evaluations;
            return evaluate(candidate, value, grad);
        };
        auto remember_armijo = [&](double step, double value,
                                   const std::vector<float> & candidate,
                                   const std::vector<float> & grad) {
            if (value <= f0 + c1 * step * directional_derivative && value < best_loss) {
                have_armijo = true;
                best_loss = value;
                best_step = step;
                best_x = candidate;
                best_gradient = grad;
            }
        };
        auto zoom = [&](double low, double high, double low_loss) {
            for (int32_t iteration = 0; iteration < max_line_search; ++iteration) {
                const double step = 0.5 * (low + high);
                double value = 0.0;
                std::vector<float> candidate, grad;
                if (!evaluate_step(step, value, grad, candidate)) return false;
                remember_armijo(step, value, candidate, grad);
                if (value > f0 + c1 * step * directional_derivative || value >= low_loss) {
                    high = step;
                } else {
                    const double derivative = dot(grad, direction);
                    if (std::abs(derivative) <= -c2 * directional_derivative) {
                        accepted_x = std::move(candidate);
                        accepted_loss = value;
                        accepted_gradient = std::move(grad);
                        accepted_step = step;
                        return true;
                    }
                    if (derivative * (high - low) >= 0.0) high = low;
                    low = step;
                    low_loss = value;
                }
                if (std::abs(high - low) <= 1e-14 * std::max(1.0, std::abs(low))) break;
            }
            return false;
        };

        double previous_step = 0.0;
        double previous_loss = f0;
        double step = initial_step;
        for (int32_t iteration = 0; iteration < max_line_search; ++iteration) {
            double value = 0.0;
            std::vector<float> candidate, grad;
            if (!evaluate_step(step, value, grad, candidate)) break;
            remember_armijo(step, value, candidate, grad);
            if (value > f0 + c1 * step * directional_derivative ||
                (iteration > 0 && value >= previous_loss)) {
                if (zoom(previous_step, step, previous_loss)) return true;
                break;
            }
            const double derivative = dot(grad, direction);
            if (std::abs(derivative) <= -c2 * directional_derivative) {
                accepted_x = std::move(candidate);
                accepted_loss = value;
                accepted_gradient = std::move(grad);
                accepted_step = step;
                return true;
            }
            if (derivative >= 0.0) {
                if (zoom(step, previous_step, value)) return true;
                break;
            }
            previous_step = step;
            previous_loss = value;
            step = std::min(step * 2.0, 1e6);
        }
        if (have_armijo) {
            accepted_x = std::move(best_x);
            accepted_loss = best_loss;
            accepted_gradient = std::move(best_gradient);
            accepted_step = best_step;
            return true;
        }
        return false;
    };

    bool converged = false;
    for (int32_t outer_step = 0; outer_step < options.ara_steps && !converged; ++outer_step) {
        int32_t function_evaluations = 1;
        const int32_t max_evaluations = (options.ara_max_iter * 5 + 3) / 4;
        for (int32_t iteration = 0; iteration < options.ara_max_iter; ++iteration) {
            if (max_abs(current_gradient) <= 1e-7f) {
                converged = true;
                break;
            }

            std::vector<float> direction = current_gradient;
            std::vector<double> alpha(history_s.size(), 0.0);
            for (size_t reverse = history_s.size(); reverse > 0; --reverse) {
                const size_t index = reverse - 1;
                alpha[index] = history_rho[index] * dot(history_s[index], direction);
                executor.for_each(n_parameters, [&](size_t j) {
                    direction[j] -= (float) (alpha[index] * history_y[index][j]);
                });
            }
            double h_diag = 1.0;
            if (!history_s.empty()) {
                const size_t last = history_s.size() - 1;
                const double ys = dot(history_y[last], history_s[last]);
                const double yy = dot(history_y[last], history_y[last]);
                if (yy > 0.0) h_diag = ys / yy;
            }
            executor.for_each(n_parameters, [&](size_t j) {
                direction[j] = (float) (direction[j] * h_diag);
            });
            for (size_t index = 0; index < history_s.size(); ++index) {
                const double beta = history_rho[index] * dot(history_y[index], direction);
                const double coefficient = alpha[index] - beta;
                executor.for_each(n_parameters, [&](size_t j) {
                    direction[j] += (float) (coefficient * history_s[index][j]);
                });
            }
            executor.for_each(n_parameters, [&](size_t j) { direction[j] = -direction[j]; });

            double directional_derivative = dot(current_gradient, direction);
            if (!(directional_derivative < -1e-12) || !std::isfinite(directional_derivative)) {
                history_s.clear();
                history_y.clear();
                history_rho.clear();
                direction = current_gradient;
                executor.for_each(n_parameters, [&](size_t j) { direction[j] = -direction[j]; });
                directional_derivative = -dot(current_gradient, current_gradient);
            }

            double step = options.learning_rate;
            if (total_iterations == 0) {
                const double gradient_l1 = executor.sum(current_gradient.size(),
                    [&](size_t i) { return std::abs(current_gradient[i]); });
                if (gradient_l1 > 0.0) step *= std::min(1.0, 1.0 / gradient_l1);
            }

            std::vector<float> next_parameters, next_gradient;
            double next_loss = 0.0;
            double accepted_step = 0.0;
            evaluation_failed = false;
            if (!line_search(parameters, current_loss, direction,
                             directional_derivative, step, function_evaluations, max_evaluations,
                             next_parameters, next_loss, next_gradient, accepted_step)) {
                if (evaluation_failed) {
                    LOG_ERR("%s: CPU ARA objective evaluation failed during line search\n", __func__);
                    return false;
                }
                converged = true;
                break;
            }

            std::vector<float> s_vector(n_parameters), y_vector(n_parameters);
            executor.for_each(n_parameters, [&](size_t i) {
                s_vector[i] = next_parameters[i] - parameters[i];
                y_vector[i] = next_gradient[i] - current_gradient[i];
            });
            const double ys = dot(y_vector, s_vector);
            if (ys > 1e-10 && std::isfinite(ys)) {
                if ((int32_t) history_s.size() == options.ara_history_size) {
                    history_s.erase(history_s.begin());
                    history_y.erase(history_y.begin());
                    history_rho.erase(history_rho.begin());
                }
                history_s.push_back(std::move(s_vector));
                history_y.push_back(std::move(y_vector));
                history_rho.push_back(1.0 / ys);
            }

            const double previous_loss = current_loss;
            parameters.swap(next_parameters);
            current_loss = next_loss;
            current_gradient.swap(next_gradient);
            ++total_iterations;

            if (max_abs(current_gradient) <= 1e-7f ||
                std::abs(previous_loss - current_loss) < 1e-9 ||
                accepted_step * max_abs(direction) < 1e-9) {
                converged = true;
                break;
            }
            if (function_evaluations >= max_evaluations) break;
        }
    }
#endif

    std::vector<float> final_a(parameters.begin(), parameters.begin() + n_a);
    std::vector<float> final_b(parameters.begin() + n_a, parameters.end());
    return write_lora_tensor(lora_a, final_a) && write_lora_tensor(lora_b, final_b);
}
}

bool heretic_run_abliteration(
    llama_model * model,
    llama_context * context,
    const heretic_options & options,
    const heretic_prompt_set & prompts,
    const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
    const std::string & architecture,
    heretic_direction_capture & capture) {
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t end_layer = options.end_layer < 0 ? n_layer : std::min(options.end_layer, n_layer);
    const std::vector<tensor_entry> targets = eligible_tensors(model_tensors, n_embd, options.start_layer, end_layer, false);
    if (targets.empty()) {
        LOG_ERR("%s: no supported 2D attn_output/ffn_down tensors found in selected layers\n", __func__);
        return false;
    }

    capture.n_layer = n_layer;
    capture.n_embd = n_embd;
    std::vector<std::vector<float>> directions;
    std::string error;
    if (!heretic_capture_directions(model, context, prompts, capture, directions, options.orthogonalize_direction, error)) {
        LOG_ERR("%s: %s\n", __func__, error.c_str());
        return false;
    }

    const int32_t rank = options.row_normalization == "full" ? options.rank : 1;
    std::mt19937 rng(42);
    lora_tensors adapters = alloc_lora_tensors(targets, exact_tensor_targets(targets), rank, rng, n_layer);
    if (adapters.refs.empty()) return false;

    size_t updated = 0;
    for (const auto & item : targets) {
        const int32_t layer = tensor_layer(item.first);
        if (layer < 0 || layer >= n_layer) continue;
        const std::vector<float> direction = options.direction_layer < 0.0f
            ? directions[layer]
            : interpolate_direction(directions, options.direction_layer);
        int64_t input_dim = 0, output_dim = 0;
        std::vector<float> weights;
        if (!read_weight_matrix(item.second, input_dim, output_dim, weights)) {
            LOG_WRN("%s: skipping unreadable tensor %s\n", __func__, item.first.c_str());
            continue;
        }
        const auto ref = adapters.refs.find(item.first);
        if (ref == adapters.refs.end()) continue;
        std::vector<float> A, B;
        if (!make_lora_factors_abliteration(weights, (int32_t) input_dim, (int32_t) output_dim,
                                            direction, options.strength, options.row_normalization,
                                            rank, A, B, 42u)) {
            LOG_ERR("%s: failed to form LoRA update for %s\n", __func__, item.first.c_str());
            return false;
        }
        if (!write_lora_tensor(ref->second.first, A) || !write_lora_tensor(ref->second.second, B)) {
            LOG_ERR("%s: failed to assign LoRA update for %s\n", __func__, item.first.c_str());
            return false;
        }
        ++updated;
    }
    if (updated == 0) {
        LOG_ERR("%s: no projection tensors were modified\n", __func__);
        return false;
    }
    LOG_INF("%s: prepared abliteration LoRA for %zu projection tensors (rank=%d, row-normalization=%s)\n",
            __func__, updated, rank, options.row_normalization.c_str());
    return write_adapter(adapters.refs, options.output, architecture, rank, options.model_path);
}

bool heretic_run_ara(
    llama_model * model,
    llama_context * context,
    const heretic_options & options,
    const heretic_prompt_set & prompts,
    const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
    const std::string & architecture,
    heretic_ara_capture & capture) {
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t end_layer = options.end_layer < 0 ? n_layer : std::min(options.end_layer, n_layer);
    std::vector<tensor_entry> candidate_tensors = eligible_tensors(model_tensors, n_embd, options.start_layer, end_layer, true);
    if (candidate_tensors.empty()) {
        LOG_ERR("%s: no dense 2D attn_output/ffn_down tensors found in selected layers; fused MoE experts are not supported by ARA yet\n", __func__);
        return false;
    }

    for (const auto & item : candidate_tensors) capture.wanted[item.first] = true;
    std::string error;
    LOG_INF("ARA: capturing activations (%zu good, %zu bad prompts)\n", prompts.good.size(), prompts.bad.size());
    common_log_flush(common_log_main());
    if (!heretic_capture_module_io(model, context, prompts, capture, options.max_prompts_per_group, error)) {
        LOG_ERR("%s: %s\n", __func__, error.c_str());
        return false;
    }

    std::vector<tensor_entry> train_tensors;
    for (const auto & item : candidate_tensors) if (capture.modules.count(item.first)) train_tensors.push_back(item);
    if (train_tensors.empty()) {
        LOG_ERR("%s: no matching projection I/O was captured; confirm the model graph uses MUL_MAT for target projections\n", __func__);
        return false;
    }
    LOG_INF("ARA: captured %zu projections\n", train_tensors.size());
    common_log_flush(common_log_main());

    const int32_t rank = options.rank;
    std::mt19937 rng(42);
    lora_tensors adapters = alloc_lora_tensors(train_tensors, exact_tensor_targets(train_tensors), rank, rng, n_layer);
    if (adapters.refs.empty()) return false;

    std::mt19937 ara_initializer_rng(42);
    std::vector<std::mt19937> initializer_states(train_tensors.size());
    for (size_t i = 0; i < train_tensors.size(); ++i) {
        const int32_t input_dim = (int32_t) train_tensors[i].second->ne[0];
        const float init_bound = 1.0f / std::sqrt((float) input_dim);
        std::uniform_real_distribution<float> init(-init_bound, init_bound);
        initializer_states[i] = ara_initializer_rng;
        for (size_t j = 0; j < (size_t) rank * input_dim; ++j) init(ara_initializer_rng);
    }

    size_t updated = 0;
#ifdef HERETIC_USE_CUDA
    const std::vector<ggml_backend_dev_t> devices = cuda_backend_devices();
    if (devices.empty()) {
        LOG_ERR("%s: CUDA backend is not available in this llama.cpp build\n", __func__);
        return false;
    }
    std::vector<std::vector<size_t>> device_jobs(devices.size());
    std::vector<size_t> device_load(devices.size(), 0);
    for (size_t i = 0; i < train_tensors.size(); ++i) {
        const ggml_tensor * tensor = train_tensors[i].second;
        int32_t device_index = tensor_cuda_device_index(tensor, devices);
        if (device_index < 0) {
            device_index = (int32_t) std::distance(device_load.begin(),
                std::min_element(device_load.begin(), device_load.end()));
        }
        device_jobs[(size_t) device_index].push_back(i);
        device_load[(size_t) device_index] += (size_t) ggml_nelements(tensor);
    }

    std::string backend_list;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (device_jobs[i].empty()) continue;
        if (!backend_list.empty()) backend_list += ", ";
        backend_list += ggml_backend_dev_name(devices[i]);
    }
    LOG_INF("ARA optimizer backends: %s\n", backend_list.c_str());
    common_log_flush(common_log_main());

    std::atomic<bool> optimization_ok{ true };
    std::atomic<size_t> completed{ 0 };
    std::mutex result_mutex;
    std::mutex log_mutex;
    std::string first_failed_projection;
    std::vector<std::thread> workers;
    for (size_t device_index = 0; device_index < devices.size(); ++device_index) {
        if (device_jobs[device_index].empty()) continue;
        workers.emplace_back([&, device_index]() {
            bool unused_backend_logged = false;
            for (size_t job_index : device_jobs[device_index]) {
                if (!optimization_ok.load()) break;
                const auto & item = train_tensors[job_index];
                const auto ref = adapters.refs.find(item.first);
                if (ref == adapters.refs.end() || !optimize_ara_module(
                        item.first, item.second, model_tensors, capture.modules.at(item.first),
                        options, rank, ref->second.first, ref->second.second,
                        initializer_states[job_index], devices[device_index], unused_backend_logged)) {
                    {
                        std::lock_guard<std::mutex> lock(result_mutex);
                        if (first_failed_projection.empty()) first_failed_projection = item.first;
                    }
                    optimization_ok.store(false);
                    break;
                }
                std::lock_guard<std::mutex> lock(log_mutex);
                const size_t count = completed.fetch_add(1) + 1;
                LOG_INF("ARA: optimized projection %zu/%zu (%s)\n", count, train_tensors.size(), item.first.c_str());
                common_log_flush(common_log_main());
            }
        });
    }
    for (std::thread & worker : workers) worker.join();
    if (!optimization_ok.load()) {
        LOG_ERR("%s: ARA optimization failed for %s\n", __func__, first_failed_projection.c_str());
        return false;
    }
    updated = completed.load();
#else
    bool backend_logged = false;
    for (size_t i = 0; i < train_tensors.size(); ++i) {
        const auto & item = train_tensors[i];
        const auto ref = adapters.refs.find(item.first);
        if (ref == adapters.refs.end()) continue;
        if (!optimize_ara_module(item.first, item.second, model_tensors,
                                 capture.modules.at(item.first), options, rank,
                                 ref->second.first, ref->second.second,
                                 initializer_states[i], nullptr, backend_logged)) {
            LOG_ERR("%s: ARA optimization failed for %s\n", __func__, item.first.c_str());
            return false;
        }
        ++updated;
        LOG_INF("ARA: optimized projection %zu/%zu (%s)\n", updated, train_tensors.size(), item.first.c_str());
        common_log_flush(common_log_main());
    }
#endif
    if (updated == 0) return false;
    LOG_INF("%s: prepared ARA LoRA for %zu projection tensors (rank=%d, steps=%d)\n",
            __func__, updated, rank, options.ara_steps);
    return write_adapter(adapters.refs, options.output, architecture, rank, options.model_path);
}
