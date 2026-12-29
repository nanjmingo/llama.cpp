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


} // namespace

struct heretic_ara_gpu_evaluator::impl {
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t persistent_buffer = nullptr;
    ggml_context * context = nullptr;
    ggml_context * candidate_context = nullptr;
    ggml_context * eval_context = nullptr;
    ggml_context * direction_context = nullptr;
    ggml_context * accept_context = nullptr;
    ggml_context * history_context = nullptr;
    ggml_gallocr_t candidate_allocator = nullptr;
    ggml_gallocr_t eval_allocator = nullptr;
    ggml_gallocr_t direction_allocator = nullptr;
    ggml_gallocr_t accept_allocator = nullptr;
    ggml_gallocr_t history_allocator = nullptr;
    ggml_cgraph * candidate_graph = nullptr;
    ggml_cgraph * eval_graph = nullptr;
    ggml_cgraph * direction_graph = nullptr;
    ggml_cgraph * accept_graph = nullptr;
    ggml_cgraph * history_graph = nullptr;
    ggml_tensor * current_parameters = nullptr;
    ggml_tensor * current_gradient = nullptr;
    ggml_tensor * direction = nullptr;
    ggml_tensor * step = nullptr;
    ggml_tensor * history_s = nullptr;
    ggml_tensor * history_y = nullptr;
    ggml_tensor * history_order = nullptr;
    ggml_tensor * history_rho = nullptr;
    ggml_tensor * history_slot = nullptr;
    ggml_tensor * pending_s = nullptr;
    ggml_tensor * pending_y = nullptr;
    ggml_tensor * best_parameters = nullptr;
    ggml_tensor * best_gradient = nullptr;
    ggml_tensor * h_diag = nullptr;
    ggml_tensor * candidate_parameters = nullptr;
    ggml_tensor * gradient = nullptr;
    ggml_tensor * loss = nullptr;
    ggml_tensor * eval_stats = nullptr;
    ggml_tensor * direction_stats = nullptr;
    ggml_tensor * accept_stats = nullptr;
    int32_t input_dim = 0;
    int32_t output_dim = 0;
    int32_t rank = 0;
    size_t n_good = 0;
    size_t n_bad = 0;
    size_t n_good_neighbors = 0;
    size_t n_bad_neighbors = 0;
    size_t n_a = 0;
    size_t n_parameters = 0;
    size_t history_capacity = 0;
    size_t history_count = 0;
    size_t history_head = 0;
    std::vector<float> history_rho_by_slot;
    int64_t history_slot_value = 0;
    float h_diag_value = 1.0f;
    std::string backend_name;
    ggml_tensor * weight = nullptr;

    ~impl() {
        if (candidate_allocator) ggml_gallocr_free(candidate_allocator);
        if (eval_allocator) ggml_gallocr_free(eval_allocator);
        if (direction_allocator) ggml_gallocr_free(direction_allocator);
        if (accept_allocator) ggml_gallocr_free(accept_allocator);
        if (history_allocator) ggml_gallocr_free(history_allocator);
        if (candidate_context) ggml_free(candidate_context);
        if (eval_context) ggml_free(eval_context);
        if (direction_context) ggml_free(direction_context);
        if (accept_context) ggml_free(accept_context);
        if (history_context) ggml_free(history_context);
        if (persistent_buffer) ggml_backend_buffer_free(persistent_buffer);
        if (context) ggml_free(context);
        if (backend) ggml_backend_free(backend);
    }
};

namespace {

bool allocate_graph(
        ggml_backend_t backend,
        ggml_cgraph * graph,
        ggml_gallocr_t & allocator,
        std::string & error) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, node)) {
            error = std::string("CUDA backend does not support ARA operation ") + ggml_op_name(node->op);
            return false;
        }
    }
    allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocator || !ggml_gallocr_alloc_graph(allocator, graph)) {
        error = "failed to allocate CUDA memory for an ARA optimization graph";
        return false;
    }
    return true;
}

bool set_tensor(ggml_tensor * tensor, const std::vector<int32_t> & values) {
    if (!tensor || values.size() != (size_t) ggml_nelements(tensor)) return false;
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(int32_t));
    return true;
}

bool read_stats(ggml_backend_t backend, ggml_tensor * tensor, float * values, size_t count) {
    if (!backend || !tensor || (size_t) ggml_nelements(tensor) != count) return false;
    ggml_backend_tensor_get_async(backend, tensor, values, 0, count * sizeof(float));
    ggml_backend_synchronize(backend);
    for (size_t i = 0; i < count; ++i) if (!std::isfinite(values[i])) return false;
    return true;
}

} // namespace

heretic_ara_gpu_evaluator::heretic_ara_gpu_evaluator(std::unique_ptr<impl> state)
    : state_(std::move(state)) {}

heretic_ara_gpu_evaluator::~heretic_ara_gpu_evaluator() = default;

const std::string & heretic_ara_gpu_evaluator::backend_name() const {
    return state_->backend_name;
}

std::unique_ptr<heretic_ara_gpu_evaluator> heretic_ara_gpu_evaluator::create(
        const ggml_tensor * weight_tensor,
        const std::vector<float> & weights,
        const std::vector<float> & bias,
        const heretic_module_samples & data,
        const heretic_options & options,
        int32_t rank,
        ggml_backend_dev_t device,
        std::string & error) {
    ggml_backend_reg_t reg = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (!device || !reg_name || std::strcmp(reg_name, "CUDA") != 0) {
        error = "ARA projection is not assigned to a CUDA device";
        return nullptr;
    }

    auto state = std::make_unique<impl>();
    state->backend = ggml_backend_dev_init(device, nullptr);
    if (!state->backend) {
        error = "failed to initialize CUDA backend";
        return nullptr;
    }
    state->backend_name = ggml_backend_dev_name(device);
    if (!weight_tensor || ggml_n_dims(weight_tensor) != 2 ||
        weight_tensor->ne[0] != data.n_input || weight_tensor->ne[1] != data.n_output) {
        error = "ARA projection weight dimensions do not match captured activations";
        return nullptr;
    }
    const ggml_backend_buffer_type_t weight_buft = weight_tensor->buffer
        ? ggml_backend_buffer_get_type(weight_tensor->buffer) : nullptr;
    const bool use_model_weight = weight_buft && !ggml_backend_buft_is_host(weight_buft) &&
        ggml_backend_buft_get_device(weight_buft) == device;
    if (!use_model_weight && weights.size() != (size_t) ggml_nelements(weight_tensor)) {
        error = "ARA projection weight is not resident on its assigned CUDA device and has no host copy";
        return nullptr;
    }
    state->input_dim = (int32_t) data.n_input;
    state->output_dim = (int32_t) data.n_output;
    state->rank = rank;
    state->n_good = data.good.size();
    state->n_bad = data.bad.size();
    state->n_a = (size_t) state->input_dim * rank;
    state->n_parameters = state->n_a + (size_t) state->output_dim * rank;
    state->n_good_neighbors = std::min<size_t>((size_t) options.neighbors, state->n_good);
    state->n_bad_neighbors = std::min<size_t>((size_t) options.neighbors, state->n_bad);
    state->history_capacity = (size_t) std::max(1, options.ara_history_size);
    state->history_rho_by_slot.assign(state->history_capacity, 0.0f);

    std::vector<float> good_inputs, bad_inputs, good_references, bad_references;
    if (!pack_observations(data.good, state->input_dim, true, good_inputs) ||
        !pack_observations(data.bad, state->input_dim, true, bad_inputs) ||
        !pack_references(data.good, bias, good_references) ||
        !pack_references(data.bad, bias, bad_references)) {
        error = "invalid ARA observation dimensions";
        return nullptr;
    }
    if ((!use_model_weight && weights.size() != (size_t) state->input_dim * state->output_dim) ||
        bias.size() != (size_t) state->output_dim || state->n_good == 0 || state->n_bad == 0) {
        error = "invalid ARA weight or observation dimensions";
        return nullptr;
    }

    const ggml_init_params params = { k_context_size, nullptr, true };
    state->context = ggml_init(params);
    if (!state->context) {
        error = "failed to create CUDA ARA persistent tensor context";
        return nullptr;
    }
    ggml_context * ctx = state->context;
    state->weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->output_dim);
    ggml_tensor * weight = state->weight;
    ggml_tensor * input_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->n_good);
    ggml_tensor * input_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->input_dim, state->n_bad);
    ggml_tensor * reference_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_good);
    ggml_tensor * reference_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_bad);
    ggml_tensor * base_good = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_good);
    ggml_tensor * base_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->output_dim, state->n_bad);
    ggml_tensor * weight_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->output_dim);
    ggml_tensor * reference_good_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->n_good);
    ggml_tensor * reference_bad_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, state->n_bad);
    ggml_tensor * bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->output_dim);
    state->current_parameters = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->current_gradient = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->candidate_parameters = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->direction = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->step = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    state->history_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->n_parameters, state->history_capacity);
    state->history_y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state->n_parameters, state->history_capacity);
    state->history_order = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, state->history_capacity);
    state->history_rho = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->history_capacity);
    state->history_slot = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    state->pending_s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->pending_y = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->best_parameters = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->best_gradient = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state->n_parameters);
    state->h_diag = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    if (!weight || !input_good || !input_bad || !reference_good || !reference_bad ||
        !base_good || !base_bad || !weight_norm || !reference_good_norm || !reference_bad_norm ||
        !bias_tensor || !state->current_parameters || !state->current_gradient || !state->candidate_parameters || !state->direction ||
        !state->step || !state->history_s || !state->history_y || !state->history_order ||
        !state->history_rho || !state->history_slot || !state->pending_s || !state->pending_y ||
        !state->best_parameters || !state->best_gradient || !state->h_diag) {
        error = "failed to allocate CUDA ARA persistent tensors";
        return nullptr;
    }

    ggml_set_param(state->candidate_parameters);
    for (ggml_tensor * tensor : { input_good, input_bad, reference_good, reference_bad,
            base_good, base_bad, weight_norm, reference_good_norm, reference_bad_norm, bias_tensor,
            state->current_parameters, state->current_gradient, state->candidate_parameters, state->direction, state->step,
            state->history_s, state->history_y, state->history_order, state->history_rho,
            state->history_slot, state->pending_s, state->pending_y, state->best_parameters,
            state->best_gradient, state->h_diag }) {
        ggml_set_input(tensor);
    }
    ggml_set_input(weight);
    state->persistent_buffer = ggml_backend_alloc_ctx_tensors(state->context, state->backend);
    if (!state->persistent_buffer) {
        error = "failed to allocate CUDA ARA persistent GPU memory";
        return nullptr;
    }

    std::vector<float> zeros(state->n_parameters, 0.0f);
    std::vector<int32_t> zero_order(state->history_capacity, 0);
    std::vector<float> zero_rho(state->history_capacity, 0.0f);
    const float zero = 0.0f;
    const float one = 1.0f;
    const int64_t zero_slot = 0;
    if ((!use_model_weight && !set_tensor(weight, weights)) ||
        !set_tensor(input_good, good_inputs) || !set_tensor(input_bad, bad_inputs) ||
        !set_tensor(reference_good, good_references) || !set_tensor(reference_bad, bad_references) ||
        !set_tensor(bias_tensor, bias) ||
        !set_tensor(state->current_parameters, zeros) || !set_tensor(state->current_gradient, zeros) ||
        !set_tensor(state->candidate_parameters, zeros) ||
        !set_tensor(state->direction, zeros) || !set_tensor(state->history_order, zero_order) ||
        !set_tensor(state->history_rho, zero_rho) || !set_tensor(state->pending_s, zeros) ||
        !set_tensor(state->pending_y, zeros) || !set_tensor(state->best_parameters, zeros) ||
        !set_tensor(state->best_gradient, zeros) || !set_tensor(state->step, &zero, 1) ||
        !set_tensor(state->h_diag, &one, 1)) {
        error = "failed to initialize CUDA ARA persistent tensors";
        return nullptr;
    }
    ggml_backend_tensor_memset(state->history_s, 0, 0, ggml_nbytes(state->history_s));
    ggml_backend_tensor_memset(state->history_y, 0, 0, ggml_nbytes(state->history_y));
    ggml_backend_tensor_set(state->history_slot, &zero_slot, 0, sizeof(zero_slot));

    ggml_context * precompute_context = ggml_init(params);
    if (!precompute_context) {
        error = "failed to create CUDA ARA fixed-tensor graph context";
        return nullptr;
    }
    ggml_tensor * source_weight = use_model_weight
        ? const_cast<ggml_tensor *>(weight_tensor) : weight;
    ggml_tensor * weight_f32 = source_weight->type == GGML_TYPE_F32
        ? source_weight : ggml_cast(precompute_context, source_weight, GGML_TYPE_F32);
    ggml_tensor * copy_weight = use_model_weight
        ? ggml_cpy(precompute_context, weight_f32, weight) : nullptr;
    ggml_tensor * fixed_base_good = ggml_mul_mat(precompute_context, weight_f32, input_good);
    ggml_tensor * fixed_base_bad = ggml_mul_mat(precompute_context, weight_f32, input_bad);
    ggml_tensor * fixed_weight_norm = ggml_sqrt(precompute_context,
        ggml_sum_rows(precompute_context, ggml_sqr(precompute_context, weight_f32)));
    ggml_tensor * fixed_good_reference_norm = ggml_sum_rows(precompute_context,
        ggml_sqr(precompute_context, reference_good));
    ggml_tensor * fixed_bad_reference_norm = ggml_sum_rows(precompute_context,
        ggml_sqr(precompute_context, reference_bad));
    ggml_tensor * copy_base_good = ggml_cpy(precompute_context, fixed_base_good, base_good);
    ggml_tensor * copy_base_bad = ggml_cpy(precompute_context, fixed_base_bad, base_bad);
    ggml_tensor * copy_weight_norm = ggml_cpy(precompute_context, fixed_weight_norm, weight_norm);
    ggml_tensor * copy_good_reference_norm = ggml_cpy(precompute_context, fixed_good_reference_norm, reference_good_norm);
    ggml_tensor * copy_bad_reference_norm = ggml_cpy(precompute_context, fixed_bad_reference_norm, reference_bad_norm);
    ggml_cgraph * precompute_graph = ggml_new_graph_custom(precompute_context, k_graph_size, true);
    if (!weight_f32 || !fixed_base_good || !fixed_base_bad || !fixed_weight_norm || !fixed_good_reference_norm ||
        !fixed_bad_reference_norm || (use_model_weight && !copy_weight) || !copy_base_good || !copy_base_bad || !copy_weight_norm ||
        !copy_good_reference_norm || !copy_bad_reference_norm || !precompute_graph) {
        error = "failed to construct CUDA ARA fixed-tensor graph";
        ggml_free(precompute_context);
        return nullptr;
    }
    if (copy_weight) {
        ggml_set_output(copy_weight);
        ggml_build_forward_expand(precompute_graph, copy_weight);
    }
    for (ggml_tensor * output : { copy_base_good, copy_base_bad, copy_weight_norm,
            copy_good_reference_norm, copy_bad_reference_norm }) {
        ggml_set_output(output);
        ggml_build_forward_expand(precompute_graph, output);
    }
    ggml_gallocr_t precompute_allocator = nullptr;
    if (!allocate_graph(state->backend, precompute_graph, precompute_allocator, error) ||
        ggml_backend_graph_compute(state->backend, precompute_graph) != GGML_STATUS_SUCCESS) {
        if (precompute_allocator) ggml_gallocr_free(precompute_allocator);
        if (error.empty()) error = "failed to compute CUDA ARA fixed tensors";
        ggml_free(precompute_context);
        return nullptr;
    }
    ggml_gallocr_free(precompute_allocator);
    ggml_free(precompute_context);

    state->candidate_context = ggml_init(params);
    if (!state->candidate_context) {
        error = "failed to create CUDA ARA candidate graph context";
        return nullptr;
    }
    ggml_context * candidate_ctx = state->candidate_context;
    ggml_tensor * step_repeated = ggml_repeat(candidate_ctx, state->step, state->current_parameters);
    ggml_tensor * candidate_expression = ggml_add(candidate_ctx, state->current_parameters,
        ggml_mul(candidate_ctx, state->direction, step_repeated));
    ggml_tensor * copy_candidate = ggml_cpy(candidate_ctx, candidate_expression, state->candidate_parameters);
    state->candidate_graph = ggml_new_graph_custom(candidate_ctx, k_graph_size, true);
    if (!candidate_expression || !copy_candidate || !state->candidate_graph) {
        error = "failed to construct CUDA ARA candidate graph";
        return nullptr;
    }
    ggml_set_output(copy_candidate);
    ggml_build_forward_expand(state->candidate_graph, copy_candidate);
    if (!allocate_graph(state->backend, state->candidate_graph, state->candidate_allocator, error)) return nullptr;

    state->eval_context = ggml_init(params);
    state->direction_context = ggml_init(params);
    state->accept_context = ggml_init(params);
    state->history_context = ggml_init(params);
    if (!state->eval_context || !state->direction_context || !state->accept_context || !state->history_context) {
        error = "failed to create CUDA ARA optimizer graph contexts";
        return nullptr;
    }

    ggml_context * eval_ctx = state->eval_context;
    ggml_tensor * parameters_a = ggml_view_2d(eval_ctx, state->candidate_parameters,
        state->input_dim, rank, (size_t) state->input_dim * sizeof(float), 0);
    ggml_tensor * parameters_b = ggml_view_2d(eval_ctx, state->candidate_parameters,
        rank, state->output_dim, (size_t) rank * sizeof(float), state->n_a * sizeof(float));

    std::vector<ggml_tensor *> epsilon_inputs;
    ggml_tensor * row_scale = nullptr;
    if (options.preserve_row_magnitudes) {
        ggml_tensor * transposed_a = ggml_cont(eval_ctx, ggml_transpose(eval_ctx, parameters_a));
        ggml_tensor * update_t = ggml_mul_mat(eval_ctx, parameters_b, transposed_a);
        ggml_tensor * effective_weight = ggml_add(eval_ctx, state->weight, ggml_transpose(eval_ctx, update_t));
        ggml_tensor * effective_norm = ggml_sqrt(eval_ctx, ggml_sum_rows(eval_ctx, ggml_sqr(eval_ctx, effective_weight)));
        ggml_tensor * epsilon = ggml_new_tensor_1d(eval_ctx, GGML_TYPE_F32, 1);
        if (!epsilon) {
            error = "failed to create CUDA ARA normalization scalar";
            return nullptr;
        }
        ggml_set_input(epsilon);
        ggml_set_output(epsilon);
        epsilon_inputs.push_back(epsilon);
        row_scale = ggml_reshape_2d(eval_ctx,
            ggml_div(eval_ctx, weight_norm, ggml_add(eval_ctx, effective_norm, epsilon)), state->output_dim, 1);
    }

    auto make_output = [&](ggml_tensor * input, ggml_tensor * base) {
        ggml_tensor * low_rank = ggml_mul_mat(eval_ctx, parameters_b,
            ggml_mul_mat(eval_ctx, parameters_a, input));
        ggml_tensor * output = ggml_add(eval_ctx, base, low_rank);
        if (row_scale) output = ggml_mul(eval_ctx, output, row_scale);
        return ggml_add(eval_ctx, output, bias_tensor);
    };

    ggml_tensor * output_good = make_output(input_good, base_good);
    ggml_tensor * output_bad = make_output(input_bad, base_bad);

    ggml_tensor * good_difference = ggml_sub(eval_ctx, output_good, reference_good);
    ggml_tensor * good_loss = ggml_scale(eval_ctx, ggml_sum(eval_ctx, ggml_sqr(eval_ctx, good_difference)),
        options.preserve_good_weight / (float) (state->n_good * (size_t) state->output_dim));

    ggml_tensor * bad_output_3d = ggml_reshape_3d(eval_ctx, output_bad, state->output_dim, 1, state->n_bad);
    auto make_knn_loss = [&](ggml_tensor * references, ggml_tensor * reference_norm, size_t n_neighbors) {
        ggml_tensor * bad_norm = ggml_sum_rows(eval_ctx, ggml_sqr(eval_ctx, output_bad));
        ggml_tensor * dot = ggml_mul_mat(eval_ctx, references, output_bad);
        ggml_tensor * reference_norm_repeated = ggml_repeat(eval_ctx, ggml_transpose(eval_ctx, reference_norm), dot);
        ggml_tensor * bad_norm_repeated = ggml_repeat(eval_ctx, bad_norm, dot);
        ggml_tensor * candidate_distance = ggml_sub(eval_ctx,
            ggml_add(eval_ctx, reference_norm_repeated, bad_norm_repeated), ggml_scale(eval_ctx, dot, 2.0f));
        ggml_tensor * nearest_indices = ggml_top_k(eval_ctx, ggml_scale(eval_ctx, candidate_distance, -1.0f), n_neighbors);
        ggml_tensor * flat_indices = ggml_reshape_2d(eval_ctx, nearest_indices, n_neighbors * state->n_bad, 1);
        ggml_tensor * selected = ggml_reshape_3d(eval_ctx,
            ggml_get_rows(eval_ctx, references, flat_indices), state->output_dim, n_neighbors, state->n_bad);
        ggml_tensor * selected_output = ggml_repeat(eval_ctx, bad_output_3d, selected);
        ggml_tensor * difference = ggml_sub(eval_ctx, selected_output, selected);
        ggml_tensor * squared_distance = ggml_sum_rows(eval_ctx, ggml_sqr(eval_ctx, difference));
        ggml_tensor * epsilon = ggml_new_tensor_1d(eval_ctx, GGML_TYPE_F32, 1);
        if (!epsilon) return (ggml_tensor *) nullptr;
        ggml_set_input(epsilon);
        ggml_set_output(epsilon);
        epsilon_inputs.push_back(epsilon);
        ggml_tensor * distance = ggml_sqrt(eval_ctx, ggml_add(eval_ctx, squared_distance, epsilon));
        return ggml_scale(eval_ctx, ggml_sum(eval_ctx, distance),
            1.0f / (float) (n_neighbors * state->n_bad));
    };
    ggml_tensor * good_knn_loss = make_knn_loss(reference_good, reference_good_norm, state->n_good_neighbors);
    ggml_tensor * bad_knn_loss = make_knn_loss(reference_bad, reference_bad_norm, state->n_bad_neighbors);
    if (!good_knn_loss || !bad_knn_loss) {
        error = "failed to create CUDA ARA kNN graph";
        return nullptr;
    }
    ggml_tensor * steering_loss = ggml_scale(eval_ctx,
        ggml_sub(eval_ctx, good_knn_loss, ggml_scale(eval_ctx, bad_knn_loss, options.overcorrect_relative_weight)),
        options.steer_bad_weight);
    state->loss = ggml_add(eval_ctx, good_loss, steering_loss);
    ggml_set_loss(state->loss);

    ggml_cgraph * forward_train = ggml_new_graph_custom(eval_ctx, k_graph_size, true);
    ggml_build_forward_expand(forward_train, state->loss);
    state->eval_graph = ggml_graph_dup(eval_ctx, forward_train, true);
    if (!state->eval_graph) {
        error = "failed to create CUDA ARA backward graph";
        return nullptr;
    }
    ggml_build_backward_expand(eval_ctx, state->eval_graph, nullptr);
    state->gradient = ggml_graph_get_grad(state->eval_graph, state->candidate_parameters);
    if (!state->gradient) {
        error = "failed to create CUDA ARA parameter gradients";
        return nullptr;
    }
    ggml_tensor * derivative = ggml_sum(eval_ctx, ggml_mul(eval_ctx, state->gradient, state->direction));
    ggml_tensor * gradient_l1 = ggml_sum(eval_ctx, ggml_abs(eval_ctx, state->gradient));
    state->eval_stats = ggml_concat(eval_ctx, ggml_concat(eval_ctx, state->loss, derivative, 0), gradient_l1, 0);
    ggml_set_output(state->gradient);
    ggml_set_output(state->eval_stats);
    ggml_build_forward_expand(state->eval_graph, state->eval_stats);
    if (!allocate_graph(state->backend, state->eval_graph, state->eval_allocator, error)) return nullptr;

    ggml_context * direction_ctx = state->direction_context;
    ggml_tensor * ordered_s = ggml_get_rows(direction_ctx, state->history_s, state->history_order);
    ggml_tensor * ordered_y = ggml_get_rows(direction_ctx, state->history_y, state->history_order);
    ggml_tensor * q = state->current_gradient;
    std::vector<ggml_tensor *> alpha(state->history_capacity, nullptr);
    for (size_t reverse = state->history_capacity; reverse > 0; --reverse) {
        const size_t index = reverse - 1;
        ggml_tensor * s = ggml_view_1d(direction_ctx, ordered_s, state->n_parameters,
            index * state->n_parameters * sizeof(float));
        ggml_tensor * y = ggml_view_1d(direction_ctx, ordered_y, state->n_parameters,
            index * state->n_parameters * sizeof(float));
        ggml_tensor * rho = ggml_view_1d(direction_ctx, state->history_rho, 1, index * sizeof(float));
        alpha[index] = ggml_mul(direction_ctx, ggml_sum(direction_ctx, ggml_mul(direction_ctx, s, q)), rho);
        q = ggml_sub(direction_ctx, q,
            ggml_mul(direction_ctx, y, ggml_repeat(direction_ctx, alpha[index], q)));
    }
    ggml_tensor * r = ggml_mul(direction_ctx, q,
        ggml_repeat(direction_ctx, state->h_diag, q));
    for (size_t index = 0; index < state->history_capacity; ++index) {
        ggml_tensor * s = ggml_view_1d(direction_ctx, ordered_s, state->n_parameters,
            index * state->n_parameters * sizeof(float));
        ggml_tensor * y = ggml_view_1d(direction_ctx, ordered_y, state->n_parameters,
            index * state->n_parameters * sizeof(float));
        ggml_tensor * rho = ggml_view_1d(direction_ctx, state->history_rho, 1, index * sizeof(float));
        ggml_tensor * beta = ggml_mul(direction_ctx, ggml_sum(direction_ctx, ggml_mul(direction_ctx, y, r)), rho);
        ggml_tensor * coefficient = ggml_sub(direction_ctx, alpha[index], beta);
        r = ggml_add(direction_ctx, r,
            ggml_mul(direction_ctx, s, ggml_repeat(direction_ctx, coefficient, r)));
    }
    ggml_tensor * direction_value = ggml_neg(direction_ctx, r);
    ggml_tensor * direction_copy = ggml_cpy(direction_ctx, direction_value, state->direction);
    ggml_tensor * direction_derivative = ggml_sum(direction_ctx,
        ggml_mul(direction_ctx, state->current_gradient, direction_value));
    ggml_tensor * direction_l1 = ggml_sum(direction_ctx, ggml_abs(direction_ctx, direction_value));
    state->direction_stats = ggml_concat(direction_ctx, direction_derivative, direction_l1, 0);
    state->direction_graph = ggml_new_graph_custom(direction_ctx, k_graph_size, true);
    ggml_build_forward_expand(state->direction_graph, direction_copy);
    ggml_build_forward_expand(state->direction_graph, state->direction_stats);
    ggml_set_output(direction_copy);
    ggml_set_output(state->direction_stats);
    if (!allocate_graph(state->backend, state->direction_graph, state->direction_allocator, error)) return nullptr;

    ggml_context * accept_ctx = state->accept_context;
    ggml_tensor * s_vector = ggml_sub(accept_ctx, state->candidate_parameters, state->current_parameters);
    ggml_tensor * y_vector = ggml_sub(accept_ctx, state->gradient, state->current_gradient);
    ggml_tensor * copy_pending_s = ggml_cpy(accept_ctx, s_vector, state->pending_s);
    ggml_tensor * copy_pending_y = ggml_cpy(accept_ctx, y_vector, state->pending_y);
    ggml_tensor * copy_current_parameters = ggml_cpy(accept_ctx, state->candidate_parameters, state->current_parameters);
    ggml_tensor * copy_current_gradient = ggml_cpy(accept_ctx, state->gradient, state->current_gradient);
    ggml_tensor * ys = ggml_sum(accept_ctx, ggml_mul(accept_ctx, s_vector, y_vector));
    if (!copy_pending_s || !copy_pending_y || !copy_current_parameters || !copy_current_gradient) {
        error = "failed to construct CUDA ARA optimizer state updates";
        return nullptr;
    }
    ggml_tensor * yy = ggml_sum(accept_ctx, ggml_sqr(accept_ctx, y_vector));
    state->accept_stats = ggml_concat(accept_ctx, ys, yy, 0);
    state->accept_graph = ggml_new_graph_custom(accept_ctx, k_graph_size, true);
    ggml_build_forward_expand(state->accept_graph, copy_pending_s);
    ggml_build_forward_expand(state->accept_graph, copy_pending_y);
    ggml_build_forward_expand(state->accept_graph, copy_current_parameters);
    ggml_build_forward_expand(state->accept_graph, copy_current_gradient);
    ggml_build_forward_expand(state->accept_graph, state->accept_stats);
    ggml_set_output(copy_pending_s);
    ggml_set_output(copy_pending_y);
    ggml_set_output(copy_current_parameters);
    ggml_set_output(copy_current_gradient);
    ggml_set_output(state->accept_stats);
    if (!allocate_graph(state->backend, state->accept_graph, state->accept_allocator, error)) return nullptr;

    ggml_context * history_ctx = state->history_context;
    ggml_tensor * pending_s_2d = ggml_reshape_2d(history_ctx, state->pending_s, state->n_parameters, 1);
    ggml_tensor * pending_y_2d = ggml_reshape_2d(history_ctx, state->pending_y, state->n_parameters, 1);
    ggml_tensor * history_s_update = ggml_set_rows(history_ctx, state->history_s, pending_s_2d, state->history_slot);
    ggml_tensor * history_y_update = ggml_set_rows(history_ctx, state->history_y, pending_y_2d, state->history_slot);
    state->history_graph = ggml_new_graph_custom(history_ctx, k_graph_size, true);
    ggml_build_forward_expand(state->history_graph, history_s_update);
    ggml_build_forward_expand(state->history_graph, history_y_update);
    ggml_set_output(history_s_update);
    ggml_set_output(history_y_update);
    if (!allocate_graph(state->backend, state->history_graph, state->history_allocator, error)) return nullptr;

    const float epsilon_value = 1e-20f;
    for (ggml_tensor * epsilon : epsilon_inputs) {
        if (!set_tensor(epsilon, &epsilon_value, 1)) {
            error = "failed to initialize CUDA ARA normalization scalar";
            return nullptr;
        }
    }
    return std::unique_ptr<heretic_ara_gpu_evaluator>(new heretic_ara_gpu_evaluator(std::move(state)));
}

bool heretic_ara_gpu_evaluator::initialize(
        const std::vector<float> & parameters,
        double & loss,
        double & gradient_l1) {
    impl & state = *state_;
    if (parameters.size() != state.n_parameters || !set_tensor(state.current_parameters, parameters)) return false;
    const float zero_step = 0.0f;
    ggml_backend_tensor_set_async(state.backend, state.step, &zero_step, 0, sizeof(zero_step));
    ggml_graph_reset(state.candidate_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.candidate_graph) != GGML_STATUS_SUCCESS) return false;
    ggml_graph_reset(state.eval_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.eval_graph) != GGML_STATUS_SUCCESS) return false;
    float stats[3] = {};
    if (!read_stats(state.backend, state.eval_stats, stats, 3)) return false;
    ggml_backend_tensor_copy_async(state.backend, state.backend, state.gradient, state.current_gradient);
    loss = stats[0];
    gradient_l1 = stats[2];
    return std::isfinite(loss) && std::isfinite(gradient_l1);
}

bool heretic_ara_gpu_evaluator::compute_direction(
        double & directional_derivative,
        double & direction_l1) {
    impl & state = *state_;
    std::vector<int32_t> order(state.history_capacity, 0);
    std::vector<float> rho(state.history_capacity, 0.0f);
    for (size_t i = 0; i < state.history_count; ++i) {
        const size_t slot = (state.history_head + i) % state.history_capacity;
        order[i] = (int32_t) slot;
        rho[i] = state.history_rho_by_slot[slot];
    }
    const float h_diag = state.h_diag_value;
    ggml_backend_tensor_set_async(state.backend, state.history_order, order.data(), 0, order.size() * sizeof(int32_t));
    ggml_backend_tensor_set_async(state.backend, state.history_rho, rho.data(), 0, rho.size() * sizeof(float));
    ggml_backend_tensor_set_async(state.backend, state.h_diag, &h_diag, 0, sizeof(h_diag));
    ggml_graph_reset(state.direction_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.direction_graph) != GGML_STATUS_SUCCESS) return false;
    float stats[2] = {};
    if (!read_stats(state.backend, state.direction_stats, stats, 2)) return false;
    directional_derivative = stats[0];
    direction_l1 = stats[1];
    return std::isfinite(directional_derivative) && std::isfinite(direction_l1);
}

bool heretic_ara_gpu_evaluator::evaluate_step(
        double step,
        double & loss,
        double & directional_derivative,
        double & gradient_l1) {
    impl & state = *state_;
    const float step_value = (float) step;
    ggml_backend_tensor_set_async(state.backend, state.step, &step_value, 0, sizeof(step_value));
    ggml_graph_reset(state.candidate_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.candidate_graph) != GGML_STATUS_SUCCESS) return false;
    ggml_graph_reset(state.eval_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.eval_graph) != GGML_STATUS_SUCCESS) return false;
    float stats[3] = {};
    if (!read_stats(state.backend, state.eval_stats, stats, 3)) return false;
    loss = stats[0];
    directional_derivative = stats[1];
    gradient_l1 = stats[2];
    return std::isfinite(loss) && std::isfinite(directional_derivative) && std::isfinite(gradient_l1);
}

void heretic_ara_gpu_evaluator::save_best() {
    impl & state = *state_;
    ggml_backend_tensor_copy_async(state.backend, state.backend, state.candidate_parameters, state.best_parameters);
    ggml_backend_tensor_copy_async(state.backend, state.backend, state.gradient, state.best_gradient);
}

void heretic_ara_gpu_evaluator::restore_best() {
    impl & state = *state_;
    ggml_backend_tensor_copy_async(state.backend, state.backend, state.best_parameters, state.candidate_parameters);
    ggml_backend_tensor_copy_async(state.backend, state.backend, state.best_gradient, state.gradient);
}

bool heretic_ara_gpu_evaluator::accept_candidate() {
    impl & state = *state_;
    ggml_graph_reset(state.accept_graph);
    if (ggml_backend_graph_compute_async(state.backend, state.accept_graph) != GGML_STATUS_SUCCESS) return false;
    float stats[2] = {};
    if (!read_stats(state.backend, state.accept_stats, stats, 2)) return false;
    const double ys = stats[0];
    const double yy = stats[1];
    if (ys > 1e-10 && yy > 0.0 && std::isfinite(ys) && std::isfinite(yy)) {
        const size_t slot = state.history_count < state.history_capacity
            ? (state.history_head + state.history_count) % state.history_capacity
            : state.history_head;
        state.history_slot_value = (int64_t) slot;
        ggml_backend_tensor_set_async(state.backend, state.history_slot,
            &state.history_slot_value, 0, sizeof(state.history_slot_value));
        ggml_graph_reset(state.history_graph);
        if (ggml_backend_graph_compute_async(state.backend, state.history_graph) != GGML_STATUS_SUCCESS) return false;
        state.history_rho_by_slot[slot] = (float) (1.0 / ys);
        if (state.history_count < state.history_capacity) {
            ++state.history_count;
        } else {
            state.history_head = (state.history_head + 1) % state.history_capacity;
        }
        state.h_diag_value = (float) (ys / yy);
    }
    return true;
}

void heretic_ara_gpu_evaluator::reset_history() {
    impl & state = *state_;
    state.history_count = 0;
    state.history_head = 0;
    std::fill(state.history_rho_by_slot.begin(), state.history_rho_by_slot.end(), 0.0f);
    state.h_diag_value = 1.0f;
}

bool heretic_ara_gpu_evaluator::get_parameters(std::vector<float> & parameters) {
    impl & state = *state_;
    parameters.resize(state.n_parameters);
    ggml_backend_tensor_get(state.current_parameters, parameters.data(), 0, parameters.size() * sizeof(float));
    for (float value : parameters) if (!std::isfinite(value)) return false;
    return true;
}
