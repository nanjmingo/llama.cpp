#include "methods-gpu.h"

#include "capture.h"
#include "methods.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace {

constexpr size_t k_context_size = 32 * 1024 * 1024;
constexpr size_t k_graph_size = 8192;

bool pack_observations(
        const std::vector<heretic_module_observation> & samples,
        int32_t dimension,
        bool inputs,
        std::vector<float> & values) {
    values.resize(samples.size() * (size_t) dimension);
    for (size_t i = 0; i < samples.size(); ++i) {
        const std::vector<float> & source = inputs ? samples[i].input : samples[i].output;
        if ((int32_t) source.size() != dimension) return false;
        std::copy(source.begin(), source.end(), values.begin() + i * (size_t) dimension);
    }
    return true;
}

bool set_tensor(ggml_tensor * tensor, const std::vector<float> & values) {
    if (!tensor || values.size() != (size_t) ggml_nelements(tensor)) return false;
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
    return true;
}

bool set_tensor(ggml_tensor * tensor, const float * values, size_t count) {
    if (!tensor || count != (size_t) ggml_nelements(tensor)) return false;
    ggml_backend_tensor_set(tensor, values, 0, count * sizeof(float));
    return true;
}

ggml_backend_dev_t find_cuda_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (name && std::strcmp(name, "CUDA") == 0) return device;
    }
    return nullptr;
}

bool pack_references(
        const std::vector<heretic_module_observation> & samples,
        const std::vector<float> & bias,
        std::vector<float> & values) {
    const size_t output_dim = bias.size();
    values.resize(samples.size() * output_dim);
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].output.size() != output_dim) return false;
        for (size_t o = 0; o < output_dim; ++o) {
            values[i * output_dim + o] = samples[i].output[o] + bias[o];
        }
    }
    return true;
}

bool get_tensor(ggml_tensor * tensor, std::vector<float> & values) {
    if (!tensor) return false;
    const int64_t count = ggml_nelements(tensor);
    if (count <= 0) return false;
    values.resize((size_t) count);
    ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
    return true;
}

bool precompute_fixed_tensors(
        ggml_backend_t backend,
        int32_t input_dim,
        int32_t output_dim,
        size_t n_good,
        size_t n_bad,
        const std::vector<float> & weights,
        const std::vector<float> & good_inputs,
        const std::vector<float> & bad_inputs,
        const std::vector<float> & good_references,
        const std::vector<float> & bad_references,
        std::vector<float> & base_good,
        std::vector<float> & base_bad,
        std::vector<float> & weight_norm,
        std::vector<float> & good_reference_norm,
        std::vector<float> & bad_reference_norm,
        std::string & error) {
    ggml_init_params params = { k_context_size, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        error = "failed to create CUDA ARA precomputation context";
        return false;
    }

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, output_dim);
    ggml_tensor * input_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, n_good);
    ggml_tensor * input_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, n_bad);
    ggml_tensor * reference_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, output_dim, n_good);
    ggml_tensor * reference_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, output_dim, n_bad);
    if (!weight || !input_good || !input_bad || !reference_good || !reference_bad) {
        error = "failed to allocate CUDA ARA precomputation tensors";
        ggml_free(ctx);
        return false;
    }

    ggml_set_input(weight);
    ggml_set_input(input_good);
    ggml_set_input(input_bad);
    ggml_set_input(reference_good);
    ggml_set_input(reference_bad);

    ggml_tensor * fixed_base_good = ggml_mul_mat(ctx, weight, input_good);
    ggml_tensor * fixed_base_bad = ggml_mul_mat(ctx, weight, input_bad);
    ggml_tensor * fixed_weight_norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, weight)));
    ggml_tensor * fixed_good_reference_norm = ggml_sum_rows(ctx, ggml_sqr(ctx, reference_good));
    ggml_tensor * fixed_bad_reference_norm = ggml_sum_rows(ctx, ggml_sqr(ctx, reference_bad));
    if (!fixed_base_good || !fixed_base_bad || !fixed_weight_norm ||
        !fixed_good_reference_norm || !fixed_bad_reference_norm) {
        error = "failed to construct CUDA ARA precomputation graph";
        ggml_free(ctx);
        return false;
    }
    ggml_set_output(fixed_base_good);
    ggml_set_output(fixed_base_bad);
    ggml_set_output(fixed_weight_norm);
    ggml_set_output(fixed_good_reference_norm);
    ggml_set_output(fixed_bad_reference_norm);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, k_graph_size, true);
    if (!graph) {
        error = "failed to create CUDA ARA precomputation graph";
        ggml_free(ctx);
        return false;
    }
    ggml_build_forward_expand(graph, fixed_base_good);
    ggml_build_forward_expand(graph, fixed_base_bad);
    ggml_build_forward_expand(graph, fixed_weight_norm);
    ggml_build_forward_expand(graph, fixed_good_reference_norm);
    ggml_build_forward_expand(graph, fixed_bad_reference_norm);

    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, node)) {
            error = std::string("CUDA backend does not support ARA precomputation operation ") + ggml_op_name(node->op);
            ggml_free(ctx);
            return false;
        }
    }

    ggml_gallocr_t allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocator || !ggml_gallocr_alloc_graph(allocator, graph) ||
        !set_tensor(weight, weights) || !set_tensor(input_good, good_inputs) ||
        !set_tensor(input_bad, bad_inputs) || !set_tensor(reference_good, good_references) ||
        !set_tensor(reference_bad, bad_references)) {
        error = "failed to allocate or initialize CUDA ARA precomputation graph";
        if (allocator) ggml_gallocr_free(allocator);
        ggml_free(ctx);
        return false;
    }

    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS &&
        get_tensor(fixed_base_good, base_good) && get_tensor(fixed_base_bad, base_bad) &&
        get_tensor(fixed_weight_norm, weight_norm) &&
        get_tensor(fixed_good_reference_norm, good_reference_norm) &&
        get_tensor(fixed_bad_reference_norm, bad_reference_norm);

    if (!computed) error = "failed to compute fixed CUDA ARA tensors";
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    return computed;
}

} // namespace

struct heretic_ara_gpu_evaluator::impl {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_context * context = nullptr;
    ggml_cgraph * backward_graph = nullptr;
    ggml_tensor * parameters_a = nullptr;
    ggml_tensor * parameters_b = nullptr;
    ggml_tensor * reference_good = nullptr;
    ggml_tensor * reference_bad = nullptr;
    ggml_tensor * base_good = nullptr;
    ggml_tensor * base_bad = nullptr;
    ggml_tensor * weight_norm = nullptr;
    ggml_tensor * reference_good_norm = nullptr;
    ggml_tensor * reference_bad_norm = nullptr;
    ggml_tensor * output_bad = nullptr;
    ggml_tensor * loss = nullptr;
    ggml_tensor * gradient_a = nullptr;
    ggml_tensor * gradient_b = nullptr;
    int32_t input_dim = 0;
    int32_t output_dim = 0;
    int32_t rank = 0;
    size_t n_good = 0;
    size_t n_bad = 0;
    size_t n_good_neighbors = 0;
    size_t n_bad_neighbors = 0;
    size_t n_a = 0;
    size_t n_parameters = 0;
    std::string backend_name;

    ~impl() {
        if (allocator) ggml_gallocr_free(allocator);
        if (context) ggml_free(context);
        if (backend) ggml_backend_free(backend);
    }
};

heretic_ara_gpu_evaluator::heretic_ara_gpu_evaluator(std::unique_ptr<impl> state)
    : state_(std::move(state)) {}

heretic_ara_gpu_evaluator::~heretic_ara_gpu_evaluator() = default;

const std::string & heretic_ara_gpu_evaluator::backend_name() const {
    return state_->backend_name;
}

std::unique_ptr<heretic_ara_gpu_evaluator> heretic_ara_gpu_evaluator::create(
        const std::vector<float> & weights,
        const std::vector<float> & bias,
        const heretic_module_samples & data,
        const heretic_options & options,
        int32_t rank,
        std::string & error) {
    ggml_backend_dev_t device = find_cuda_device();
    if (!device) {
        error = "CUDA backend is not available in this llama.cpp build";
        return nullptr;
    }

    auto state = std::make_unique<impl>();
    state->backend = ggml_backend_dev_init(device, nullptr);
    if (!state->backend) {
        error = "failed to initialize CUDA backend";
        return nullptr;
    }
    state->backend_name = ggml_backend_dev_name(device);
    state->input_dim = (int32_t) data.n_input;
    state->output_dim = (int32_t) data.n_output;
    state->rank = rank;
    state->n_good = data.good.size();
    state->n_bad = data.bad.size();
    state->n_a = (size_t) state->input_dim * rank;
    state->n_parameters = state->n_a + (size_t) state->output_dim * rank;
    state->n_good_neighbors = std::min<size_t>((size_t) options.neighbors, state->n_good);
    state->n_bad_neighbors = std::min<size_t>((size_t) options.neighbors, state->n_bad);

    std::vector<float> good_inputs, bad_inputs, good_references, bad_references;
    if (!pack_observations(data.good, state->input_dim, true, good_inputs) ||
        !pack_observations(data.bad, state->input_dim, true, bad_inputs) ||
        !pack_references(data.good, bias, good_references) ||
        !pack_references(data.bad, bias, bad_references)) {
        error = "invalid ARA observation dimensions";
        return nullptr;
    }
    if (weights.size() != (size_t) state->input_dim * state->output_dim ||
        bias.size() != (size_t) state->output_dim || state->n_good == 0 || state->n_bad == 0) {
        error = "invalid ARA weight or observation dimensions";
        return nullptr;
    }

    std::vector<float> base_good_values, base_bad_values, weight_norm_values;
    std::vector<float> good_reference_norm_values, bad_reference_norm_values;
    if (!precompute_fixed_tensors(state->backend, state->input_dim, state->output_dim,
            state->n_good, state->n_bad, weights, good_inputs, bad_inputs,
            good_references, bad_references, base_good_values, base_bad_values,
            weight_norm_values, good_reference_norm_values, bad_reference_norm_values, error)) {
        return nullptr;
    }

    ggml_init_params params = { k_context_size, nullptr, true };
    state->context = ggml_init(params);
    if (!state->context) {
        error = "failed to create CUDA ARA graph context";
        return nullptr;
    }

    ggml_context * ctx = state->context;
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->output_dim);
    ggml_tensor * input_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->n_good);
    ggml_tensor * input_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->n_bad);
    state->reference_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_good);
    state->reference_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_bad);
    state->base_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_good);
    state->base_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_bad);
    state->weight_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->output_dim);
    state->reference_good_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->n_good);
    state->reference_bad_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->n_bad);
    ggml_tensor * bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->output_dim);
    state->parameters_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, rank);
    state->parameters_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, state->output_dim);

    if (!weight || !input_good || !input_bad || !state->reference_good || !state->reference_bad ||
        !state->base_good || !state->base_bad || !state->weight_norm ||
        !state->reference_good_norm || !state->reference_bad_norm ||
        !bias_tensor || !state->parameters_a || !state->parameters_b) {
        error = "failed to allocate CUDA ARA graph tensors";
        return nullptr;
    }

    ggml_set_input(weight);
    ggml_set_input(input_good);
    ggml_set_input(input_bad);
    ggml_set_input(state->reference_good);
    ggml_set_input(state->reference_bad);
    ggml_set_input(state->base_good);
    ggml_set_input(state->base_bad);
    ggml_set_input(state->weight_norm);
    ggml_set_input(state->reference_good_norm);
    ggml_set_input(state->reference_bad_norm);
    ggml_set_input(bias_tensor);
    ggml_set_input(state->parameters_a);
    ggml_set_input(state->parameters_b);
    ggml_set_param(state->parameters_a);
    ggml_set_param(state->parameters_b);
    ggml_set_output(weight);
    ggml_set_output(input_good);
    ggml_set_output(input_bad);
    ggml_set_output(state->reference_good);
    ggml_set_output(state->reference_bad);
    ggml_set_output(state->base_good);
    ggml_set_output(state->base_bad);
    ggml_set_output(state->weight_norm);
    ggml_set_output(state->reference_good_norm);
    ggml_set_output(state->reference_bad_norm);
    ggml_set_output(bias_tensor);
    ggml_set_output(state->parameters_a);
    ggml_set_output(state->parameters_b);

    std::vector<ggml_tensor *> epsilon_inputs;
    ggml_tensor * row_scale = nullptr;
    if (options.preserve_row_magnitudes) {
        ggml_tensor * transposed_a = ggml_cont(ctx, ggml_transpose(ctx, state->parameters_a));
        ggml_tensor * update_t = ggml_mul_mat(ctx, state->parameters_b, transposed_a);
        ggml_tensor * effective_weight = ggml_add(ctx, weight, ggml_transpose(ctx, update_t));
        ggml_tensor * effective_norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, effective_weight)));
        ggml_tensor * epsilon = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        if (!epsilon) {
            error = "failed to create CUDA ARA normalization scalar";
            return nullptr;
        }
        ggml_set_input(epsilon);
        ggml_set_output(epsilon);
        epsilon_inputs.push_back(epsilon);
        row_scale = ggml_reshape_2d(ctx,
            ggml_div(ctx, state->weight_norm, ggml_add(ctx, effective_norm, epsilon)), state->output_dim, 1);
    }

    auto make_output = [&](ggml_tensor * input, ggml_tensor * base) {
        ggml_tensor * low_rank = ggml_mul_mat(ctx, state->parameters_b,
            ggml_mul_mat(ctx, state->parameters_a, input));
        ggml_tensor * output = ggml_add(ctx, base, low_rank);
        if (row_scale) output = ggml_mul(ctx, output, row_scale);
        return ggml_add(ctx, output, bias_tensor);
    };

    ggml_tensor * output_good = make_output(input_good, state->base_good);
    state->output_bad = make_output(input_bad, state->base_bad);
    ggml_set_output(state->output_bad);

    ggml_tensor * good_difference = ggml_sub(ctx, output_good, state->reference_good);
    ggml_tensor * good_loss = ggml_scale(ctx, ggml_sum(ctx, ggml_sqr(ctx, good_difference)),
        options.preserve_good_weight / (float) (state->n_good * (size_t) state->output_dim));

    ggml_tensor * bad_output_3d = ggml_reshape_3d(ctx, state->output_bad, state->output_dim, 1, state->n_bad);
    auto make_knn_loss = [&](ggml_tensor * references, ggml_tensor * reference_norm, size_t n_neighbors) {
        ggml_tensor * bad_norm = ggml_sum_rows(ctx, ggml_sqr(ctx, state->output_bad));
        ggml_tensor * dot = ggml_mul_mat(ctx, references, state->output_bad);
        ggml_tensor * reference_norm_repeated = ggml_repeat(ctx, ggml_transpose(ctx, reference_norm), dot);
        ggml_tensor * bad_norm_repeated = ggml_repeat(ctx, bad_norm, dot);
        ggml_tensor * candidate_distance = ggml_sub(ctx,
            ggml_add(ctx, reference_norm_repeated, bad_norm_repeated), ggml_scale(ctx, dot, 2.0f));
        ggml_tensor * nearest_indices = ggml_top_k(ctx, ggml_scale(ctx, candidate_distance, -1.0f), n_neighbors);
        ggml_tensor * flat_indices = ggml_reshape_2d(ctx, nearest_indices, n_neighbors * state->n_bad, 1);
        ggml_tensor * selected = ggml_reshape_3d(ctx,
            ggml_get_rows(ctx, references, flat_indices), state->output_dim, n_neighbors, state->n_bad);
        ggml_tensor * selected_output = ggml_repeat(ctx, bad_output_3d, selected);
        ggml_tensor * difference = ggml_sub(ctx, selected_output, selected);
        ggml_tensor * squared_distance = ggml_sum_rows(ctx, ggml_sqr(ctx, difference));
        ggml_tensor * epsilon = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        if (!epsilon) return (ggml_tensor *) nullptr;
        ggml_set_input(epsilon);
        ggml_set_output(epsilon);
        epsilon_inputs.push_back(epsilon);
        ggml_tensor * distance = ggml_sqrt(ctx, ggml_add(ctx, squared_distance, epsilon));
        return ggml_scale(ctx, ggml_sum(ctx, distance),
            1.0f / (float) (n_neighbors * state->n_bad));
    };
    ggml_tensor * good_knn_loss = make_knn_loss(state->reference_good, state->reference_good_norm, state->n_good_neighbors);
    ggml_tensor * bad_knn_loss = make_knn_loss(state->reference_bad, state->reference_bad_norm, state->n_bad_neighbors);
    if (!good_knn_loss || !bad_knn_loss) {
        error = "failed to create CUDA ARA kNN graph";
        return nullptr;
    }
    ggml_tensor * steering_loss = ggml_scale(ctx,
        ggml_sub(ctx, good_knn_loss, ggml_scale(ctx, bad_knn_loss, options.overcorrect_relative_weight)),
        options.steer_bad_weight);
    state->loss = ggml_add(ctx, good_loss, steering_loss);
    ggml_set_loss(state->loss);
    ggml_set_output(state->loss);

    ggml_cgraph * forward_train = ggml_new_graph_custom(ctx, k_graph_size, true);
    ggml_build_forward_expand(forward_train, state->loss);
    state->backward_graph = ggml_graph_dup(ctx, forward_train, true);
    if (!state->backward_graph) {
        error = "failed to create CUDA ARA backward graph";
        return nullptr;
    }
    ggml_build_backward_expand(ctx, state->backward_graph, nullptr);
    state->gradient_a = ggml_graph_get_grad(state->backward_graph, state->parameters_a);
    state->gradient_b = ggml_graph_get_grad(state->backward_graph, state->parameters_b);
    if (!state->gradient_a || !state->gradient_b) {
        error = "failed to create CUDA ARA parameter gradients";
        return nullptr;
    }
    ggml_set_output(state->gradient_a);
    ggml_set_output(state->gradient_b);

    for (int i = 0; i < ggml_graph_n_nodes(state->backward_graph); ++i) {
        ggml_tensor * node = ggml_graph_node(state->backward_graph, i);
        if (node->op != GGML_OP_NONE && !ggml_backend_supports_op(state->backend, node)) {
            error = std::string("CUDA backend does not support ARA operation ") + ggml_op_name(node->op);
            return nullptr;
        }
    }

    state->allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(state->backend));
    if (!state->allocator || !ggml_gallocr_alloc_graph(state->allocator, state->backward_graph)) {
        error = "failed to allocate CUDA memory for the ARA optimization graph";
        return nullptr;
    }
    if (!set_tensor(weight, weights) || !set_tensor(input_good, good_inputs) || !set_tensor(input_bad, bad_inputs) ||
        !set_tensor(state->reference_good, good_references) || !set_tensor(state->reference_bad, bad_references) ||
        !set_tensor(state->base_good, base_good_values) || !set_tensor(state->base_bad, base_bad_values) ||
        !set_tensor(state->weight_norm, weight_norm_values) ||
        !set_tensor(state->reference_good_norm, good_reference_norm_values) ||
        !set_tensor(state->reference_bad_norm, bad_reference_norm_values) || !set_tensor(bias_tensor, bias)) {
        error = "failed to initialize CUDA ARA graph inputs";
        return nullptr;
    }
    const float epsilon_value = 1e-20f;
    for (ggml_tensor * epsilon : epsilon_inputs) {
        if (!set_tensor(epsilon, &epsilon_value, 1)) {
            error = "failed to initialize CUDA ARA normalization scalar";
            return nullptr;
        }
    }
    return std::unique_ptr<heretic_ara_gpu_evaluator>(new heretic_ara_gpu_evaluator(std::move(state)));
}

bool heretic_ara_gpu_evaluator::evaluate(
        const std::vector<float> & parameters,
        double & loss,
        std::vector<float> & gradient) {
    impl & state = *state_;
    if (parameters.size() != state.n_parameters) return false;
    if (!set_tensor(state.parameters_a, parameters.data(), state.n_a) ||
        !set_tensor(state.parameters_b, parameters.data() + state.n_a, state.n_parameters - state.n_a)) return false;

    ggml_graph_reset(state.backward_graph);
    if (ggml_backend_graph_compute(state.backend, state.backward_graph) != GGML_STATUS_SUCCESS) return false;

    float loss_value = 0.0f;
    ggml_backend_tensor_get(state.loss, &loss_value, 0, sizeof(loss_value));
    loss = loss_value;
    gradient.resize(state.n_parameters);
    ggml_backend_tensor_get(state.gradient_a, gradient.data(), 0, state.n_a * sizeof(float));
    ggml_backend_tensor_get(state.gradient_b, gradient.data() + state.n_a, 0,
                            (state.n_parameters - state.n_a) * sizeof(float));
    if (!std::isfinite(loss)) return false;
    for (float value : gradient) if (!std::isfinite(value)) return false;
    return true;
}
