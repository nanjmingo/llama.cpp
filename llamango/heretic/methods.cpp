#include "methods.h"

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
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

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
    const int32_t q = std::min<int32_t>({ rows, cols, rank + 4 });
    if (q <= 0 || rank <= 0) return false;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    // Q = orth(M * Omega), with two power iterations.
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
    for (int iteration = 0; iteration < 2; ++iteration) {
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
        if (normalization != "none" && row_norms[row] > 1e-20f) {
            for (int32_t col = 0; col < input_dim; ++col) normalized[(size_t) row * input_dim + col] /= row_norms[row];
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
            for (int32_t col = 0; col < input_dim; ++col) {
                const float restored = norm > 1e-20 ? (float) (edited[(size_t) row * input_dim + col] / norm * row_norms[row]) : 0.0f;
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
    const double norm = std::sqrt(norm2);
    if (norm > 1e-12) for (float & value : result) value = (float) (value / norm);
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

struct optimizer_state {
    std::vector<float> m;
    std::vector<float> v;
};

bool optimize_ara_module(
        const std::string & name,
        const ggml_tensor * weight_tensor,
        const std::vector<tensor_entry> & all_model_tensors,
        const heretic_module_dataset & data,
        const heretic_options & options,
        int32_t rank,
        ggml_tensor * lora_a,
        ggml_tensor * lora_b) {
    int64_t input_dim64 = 0, output_dim64 = 0;
    std::vector<float> weights;
    if (!read_weight_matrix(weight_tensor, input_dim64, output_dim64, weights)) {
        LOG_ERR("%s: unable to decode weight tensor %s\n", __func__, name.c_str());
        return false;
    }
    const int32_t input_dim = (int32_t) input_dim64;
    const int32_t output_dim = (int32_t) output_dim64;
    if (data.n_input != input_dim || data.n_output != output_dim || data.good.empty() || data.bad.empty()) {
        LOG_ERR("%s: captured input/output dimensions do not match %s\n", __func__, name.c_str());
        return false;
    }
    const std::vector<float> bias = read_bias_for_weight(name, all_model_tensors, output_dim);
    const size_t n_good = data.good.size();
    const size_t n_bad = data.bad.size();
    std::vector<std::vector<float>> good_base(n_good, std::vector<float>(output_dim));
    std::vector<std::vector<float>> bad_base(n_bad, std::vector<float>(output_dim));
    std::vector<std::vector<float>> good_ref(n_good, std::vector<float>(output_dim));
    std::vector<std::vector<float>> bad_ref(n_bad, std::vector<float>(output_dim));
    auto prepare = [&](const std::vector<heretic_module_observation> & source,
                       std::vector<std::vector<float>> & base,
                       std::vector<std::vector<float>> & reference) {
        for (size_t i = 0; i < source.size(); ++i) {
            if ((int32_t) source[i].input.size() != input_dim || (int32_t) source[i].output.size() != output_dim) return false;
            for (int32_t o = 0; o < output_dim; ++o) {
                double sum = bias[o];
                for (int32_t j = 0; j < input_dim; ++j) sum += (double) weights[(size_t) o * input_dim + j] * source[i].input[j];
                base[i][o] = (float) sum;
                reference[i][o] = source[i].output[o] + bias[o];
            }
        }
        return true;
    };
    if (!prepare(data.good, good_base, good_ref) || !prepare(data.bad, bad_base, bad_ref)) return false;

    std::vector<float> A((size_t) rank * input_dim, 0.0f);
    std::vector<float> B((size_t) output_dim * rank, 0.0f);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> init(-1.0f / std::sqrt((float) input_dim), 1.0f / std::sqrt((float) input_dim));
    for (float & value : A) value = init(rng);

    const size_t n_a = A.size(), n_b = B.size();
    optimizer_state ma{std::vector<float>(n_a, 0.0f), std::vector<float>(n_a, 0.0f)};
    optimizer_state mb{std::vector<float>(n_b, 0.0f), std::vector<float>(n_b, 0.0f)};
    std::vector<float> grad_a(n_a), grad_b(n_b);
    std::vector<float> delta_a((size_t) rank), grad_y((size_t) output_dim), knn_grad_good((size_t) output_dim), knn_grad_bad((size_t) output_dim);
    std::vector<float> new_good((size_t) output_dim), new_bad((size_t) output_dim), scale((size_t) output_dim, 1.0f);
    const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f;

    for (int32_t step = 1; step <= options.ara_steps; ++step) {
        std::fill(grad_a.begin(), grad_a.end(), 0.0f);
        std::fill(grad_b.begin(), grad_b.end(), 0.0f);

        if (options.preserve_row_magnitudes) {
            for (int32_t o = 0; o < output_dim; ++o) {
                double base_norm2 = 0.0, effective_norm2 = 0.0;
                for (int32_t j = 0; j < input_dim; ++j) {
                    double update = 0.0;
                    for (int32_t r = 0; r < rank; ++r) update += (double) B[(size_t) o * rank + r] * A[(size_t) r * input_dim + j];
                    const double w = weights[(size_t) o * input_dim + j];
                    base_norm2 += w * w;
                    effective_norm2 += (w + update) * (w + update);
                }
                scale[o] = effective_norm2 > 1e-20 ? (float) (std::sqrt(base_norm2) / std::sqrt(effective_norm2)) : 1.0f;
            }
        } else {
            std::fill(scale.begin(), scale.end(), 1.0f);
        }

        // Preserve desirable behavior: MSE between modified and original module outputs.
        for (size_t i = 0; i < n_good; ++i) {
            std::fill(delta_a.begin(), delta_a.end(), 0.0f);
            for (int32_t r = 0; r < rank; ++r) for (int32_t j = 0; j < input_dim; ++j)
                delta_a[r] += data.good[i].input[j] * A[(size_t) r * input_dim + j];
            for (int32_t o = 0; o < output_dim; ++o) {
                double delta = 0.0;
                for (int32_t r = 0; r < rank; ++r) delta += (double) delta_a[r] * B[(size_t) o * rank + r];
                new_good[o] = (good_base[i][o] - bias[o] + (float) delta) * scale[o] + bias[o];
                grad_y[o] = 2.0f * options.preserve_good_weight * (new_good[o] - good_ref[i][o]) /
                            (float) (n_good * (size_t) output_dim) * scale[o];
            }
            for (int32_t o = 0; o < output_dim; ++o) for (int32_t r = 0; r < rank; ++r)
                grad_b[(size_t) o * rank + r] += grad_y[o] * delta_a[r];
            for (int32_t r = 0; r < rank; ++r) {
                double projection = 0.0;
                for (int32_t o = 0; o < output_dim; ++o) projection += (double) grad_y[o] * B[(size_t) o * rank + r];
                for (int32_t j = 0; j < input_dim; ++j) grad_a[(size_t) r * input_dim + j] += (float) (projection * data.good[i].input[j]);
            }
        }

        // Pull target outputs toward k-nearest good outputs and push them away
        // from k-nearest original target outputs (Heretic's ARA objective).
        for (size_t i = 0; i < n_bad; ++i) {
            std::fill(delta_a.begin(), delta_a.end(), 0.0f);
            for (int32_t r = 0; r < rank; ++r) for (int32_t j = 0; j < input_dim; ++j)
                delta_a[r] += data.bad[i].input[j] * A[(size_t) r * input_dim + j];
            for (int32_t o = 0; o < output_dim; ++o) {
                double delta = 0.0;
                for (int32_t r = 0; r < rank; ++r) delta += (double) delta_a[r] * B[(size_t) o * rank + r];
                new_bad[o] = (bad_base[i][o] - bias[o] + (float) delta) * scale[o] + bias[o];
            }
            double dist_good = 0.0, dist_bad = 0.0;
            knn_gradient(new_bad, good_ref, options.neighbors, knn_grad_good, dist_good);
            knn_gradient(new_bad, bad_ref, options.neighbors, knn_grad_bad, dist_bad);
            const float norm = 1.0f / (float) n_bad;
            for (int32_t o = 0; o < output_dim; ++o) {
                grad_y[o] = options.steer_bad_weight * (knn_grad_good[o] - options.overcorrect_relative_weight * knn_grad_bad[o]) * norm * scale[o];
            }
            for (int32_t o = 0; o < output_dim; ++o) for (int32_t r = 0; r < rank; ++r)
                grad_b[(size_t) o * rank + r] += grad_y[o] * delta_a[r];
            for (int32_t r = 0; r < rank; ++r) {
                double projection = 0.0;
                for (int32_t o = 0; o < output_dim; ++o) projection += (double) grad_y[o] * B[(size_t) o * rank + r];
                for (int32_t j = 0; j < input_dim; ++j) grad_a[(size_t) r * input_dim + j] += (float) (projection * data.bad[i].input[j]);
            }
        }

        // Adam update. A is initialized independently and B starts at zero, as in PEFT/Heretic.
        const float correction1 = 1.0f - std::pow(beta1, (float) step);
        const float correction2 = 1.0f - std::pow(beta2, (float) step);
        auto update = [&](std::vector<float> & parameters, std::vector<float> & gradient, optimizer_state & state) {
            for (size_t i = 0; i < parameters.size(); ++i) {
                state.m[i] = beta1 * state.m[i] + (1.0f - beta1) * gradient[i];
                state.v[i] = beta2 * state.v[i] + (1.0f - beta2) * gradient[i] * gradient[i];
                const float mhat = state.m[i] / correction1;
                const float vhat = state.v[i] / correction2;
                parameters[i] -= options.learning_rate * mhat / (std::sqrt(vhat) + epsilon);
            }
        };
        update(A, grad_a, ma);
        update(B, grad_b, mb);
    }

    // GGML LoRA tensors use [input, rank] and [rank, output] storage. In memory
    // that is A[rank,input] followed by B[output,rank], matching these buffers.
    return write_lora_tensor(lora_a, A) && write_lora_tensor(lora_b, B);
}

}

bool heretic_run_abliteration(
    llama_model * model,
    llama_context * context,
    const heretic_options & options,
    const std::vector<heretic_dataset_entry> & dataset,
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
    if (!heretic_capture_directions(model, context, dataset, capture, directions, options.orthogonalize_direction, error)) {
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
                                            rank, A, B, 42u + (uint32_t) layer)) {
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
    const std::vector<heretic_dataset_entry> & dataset,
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
    if (!heretic_capture_module_io(model, context, dataset, capture, options.max_prompts_per_group, error)) {
        LOG_ERR("%s: %s\n", __func__, error.c_str());
        return false;
    }

    std::vector<tensor_entry> train_tensors;
    for (const auto & item : candidate_tensors) if (capture.modules.count(item.first)) train_tensors.push_back(item);
    if (train_tensors.empty()) {
        LOG_ERR("%s: no matching projection I/O was captured; confirm the model graph uses MUL_MAT for target projections\n", __func__);
        return false;
    }

    const int32_t rank = options.rank;
    std::mt19937 rng(42);
    lora_tensors adapters = alloc_lora_tensors(train_tensors, exact_tensor_targets(train_tensors), rank, rng, n_layer);
    if (adapters.refs.empty()) return false;

    size_t updated = 0;
    for (const auto & item : train_tensors) {
        const int32_t layer = tensor_layer(item.first);
        if (layer < options.start_layer || layer >= end_layer) continue;
        const auto ref = adapters.refs.find(item.first);
        if (ref == adapters.refs.end()) continue;
        const bool ok = optimize_ara_module(item.first, item.second, model_tensors,
                                            capture.modules.at(item.first), options, rank,
                                            ref->second.first, ref->second.second);
        if (!ok) {
            LOG_ERR("%s: ARA optimization failed for %s\n", __func__, item.first.c_str());
            return false;
        }
        ++updated;
        LOG_INF("%s: optimized %s (%zu good / %zu target prompts)\n", __func__, item.first.c_str(),
                capture.modules.at(item.first).good.size(), capture.modules.at(item.first).bad.size());
    }
    if (updated == 0) return false;
    LOG_INF("%s: prepared ARA LoRA for %zu projection tensors (rank=%d, steps=%d)\n",
            __func__, updated, rank, options.ara_steps);
    return write_adapter(adapters.refs, options.output, architecture, rank, options.model_path);
}
