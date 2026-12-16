#include "capture.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace {

int32_t parse_layer(const char * name, const char * prefix) {
    int32_t layer = -1;
    if (!name || std::sscanf(name, prefix, &layer) != 1) return -1;
    return layer;
}

bool read_tensor_row(const ggml_tensor * tensor, int32_t token, std::vector<float> & values) {
    if (!tensor || token < 0 || token >= tensor->ne[1] || tensor->ne[0] <= 0) return false;
    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (!traits || !traits->to_float) return false;
    const int64_t count = tensor->ne[0];
    const size_t row_bytes = ggml_row_size(tensor->type, count);
    std::vector<uint8_t> encoded(row_bytes);
    ggml_backend_tensor_get(tensor, encoded.data(), (size_t) token * tensor->nb[1], row_bytes);
    values.resize((size_t) count);
    traits->to_float(encoded.data(), values.data(), count);
    return true;
}

bool direction_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & state = *static_cast<heretic_direction_capture *>(userdata);
    const int32_t layer = parse_layer(ggml_get_name(tensor), "l_out-%d");
    if (layer < 0 || layer >= state.n_layer) return false;
    if (ask) {
        return tensor->ne[0] == state.n_embd && tensor->ne[1] == state.n_tokens;
    }
    std::vector<float> values;
    if (!read_tensor_row(tensor, state.n_tokens - 1, values) || (int32_t) values.size() != state.n_embd) return true;
    auto & sum = state.target_group ? state.target_sum[layer] : state.control_sum[layer];
    for (int32_t i = 0; i < state.n_embd; ++i) sum[i] += values[i];
    if (state.target_group) ++state.target_count[layer];
    else ++state.control_count[layer];
    return true;
}

bool ara_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & state = *static_cast<heretic_ara_capture *>(userdata);
    if (tensor->op != GGML_OP_MUL_MAT || !tensor->src[0] || !tensor->src[1]) return false;
    const char * source_name = ggml_get_name(tensor->src[0]);
    if (!source_name) return false;
    const auto found = state.wanted.find(source_name);
    if (found == state.wanted.end()) return false;
    if (ask) {
        return tensor->ne[1] == state.n_tokens && tensor->src[1]->ne[1] == state.n_tokens;
    }

    heretic_module_observation observation;
    if (!read_tensor_row(tensor->src[1], state.n_tokens - 1, observation.input) ||
        !read_tensor_row(tensor, state.n_tokens - 1, observation.output)) {
        return true;
    }
    state.current[source_name] = std::move(observation);
    return true;
}

bool decode_prompt(llama_model * model, llama_context * context, const heretic_prompt & prompt, int32_t & token_count, std::string & error) {
    std::vector<llama_token> tokens = common_tokenize(llama_model_get_vocab(model), prompt.text, true, true);
    if (tokens.empty()) {
        error = "prompt file '" + prompt.source_file + "' line " + std::to_string(prompt.line_number) + ": prompt tokenized to an empty sequence";
        return false;
    }
    if (tokens.size() > llama_n_batch(context) || tokens.size() > llama_n_ctx(context)) {
        error = "prompt file '" + prompt.source_file + "' line " + std::to_string(prompt.line_number) + ": prompt exceeds --batch-size or --ctx";
        return false;
    }
    token_count = (int32_t) tokens.size();
    llama_memory_clear(llama_get_memory(context), true);
    if (llama_decode(context, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) != 0) {
        error = "prompt file '" + prompt.source_file + "' line " + std::to_string(prompt.line_number) + ": model forward pass failed";
        return false;
    }
    return true;
}

}

bool heretic_direction_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    return direction_eval_callback(tensor, ask, userdata);
}

bool heretic_ara_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    return ara_eval_callback(tensor, ask, userdata);
}

bool heretic_capture_directions(
    llama_model * model,
    llama_context * context,
    const heretic_prompt_set & prompts,
    heretic_direction_capture & capture,
    std::vector<std::vector<float>> & directions,
    bool orthogonalize_good,
    std::string & error) {
    capture.n_layer = llama_model_n_layer(model);
    capture.n_embd = llama_model_n_embd(model);
    capture.target_sum.assign(capture.n_layer, std::vector<double>(capture.n_embd, 0.0));
    capture.control_sum.assign(capture.n_layer, std::vector<double>(capture.n_embd, 0.0));
    capture.target_count.assign(capture.n_layer, 0);
    capture.control_count.assign(capture.n_layer, 0);

    // Each source file is an explicit group: bad prompts provide the target
    // direction, and good prompts provide the preservation reference.
    const auto capture_group = [&](const std::vector<heretic_prompt> & group, bool is_bad) {
        capture.target_group = is_bad;
        for (const heretic_prompt & prompt : group) {
            if (!decode_prompt(model, context, prompt, capture.n_tokens, error)) return false;
        }
        return true;
    };
    if (!capture_group(prompts.bad, true) || !capture_group(prompts.good, false)) return false;

    directions.assign(capture.n_layer, std::vector<float>(capture.n_embd, 0.0f));
    for (int32_t layer = 0; layer < capture.n_layer; ++layer) {
        if (capture.target_count[layer] == 0 || capture.control_count[layer] == 0) {
            error = "no residual observations for layer " + std::to_string(layer) + "; verify that l_out callbacks are available for this architecture";
            return false;
        }
        std::vector<float> good(capture.n_embd);
        double good_norm2 = 0.0;
        for (int32_t i = 0; i < capture.n_embd; ++i) {
            const double bad_mean = capture.target_sum[layer][i] / capture.target_count[layer];
            good[i] = (float) (capture.control_sum[layer][i] / capture.control_count[layer]);
            directions[layer][i] = (float) (bad_mean - good[i]);
            good_norm2 += (double) good[i] * good[i];
        }
        // Match torch.nn.functional.normalize(..., eps=1e-12) before projection.
        double direction_norm2 = 0.0;
        for (float value : directions[layer]) direction_norm2 += (double) value * value;
        const double direction_denominator = std::max(std::sqrt(direction_norm2), 1e-12);
        for (float & value : directions[layer]) value = (float) (value / direction_denominator);

        if (orthogonalize_good) {
            const double good_denominator = std::max(std::sqrt(good_norm2), 1e-12);
            double projection = 0.0;
            for (int32_t i = 0; i < capture.n_embd; ++i) {
                projection += directions[layer][i] * (good[i] / good_denominator);
            }
            for (int32_t i = 0; i < capture.n_embd; ++i) {
                directions[layer][i] -= (float) (projection * good[i] / good_denominator);
            }
            double projected_norm2 = 0.0;
            for (float value : directions[layer]) projected_norm2 += (double) value * value;
            const double projected_denominator = std::max(std::sqrt(projected_norm2), 1e-12);
            for (float & value : directions[layer]) value = (float) (value / projected_denominator);
        }
    }
    return true;
}

bool heretic_capture_module_io(
    llama_model * model,
    llama_context * context,
    const heretic_prompt_set & prompts,
    heretic_ara_capture & capture,
    int32_t max_per_group,
    std::string & error) {
    const auto capture_group = [&](const std::vector<heretic_prompt> & group, bool is_bad) {
        capture.target_group = is_bad;
        int32_t captured = 0;
        for (const heretic_prompt & prompt : group) {
            if (max_per_group > 0 && captured >= max_per_group) break;
            capture.current.clear();
            if (!decode_prompt(model, context, prompt, capture.n_tokens, error)) return false;
            for (auto & item : capture.current) {
                heretic_module_samples & module = capture.modules[item.first];
                module.name = item.first;
                module.n_input = (int64_t) item.second.input.size();
                module.n_output = (int64_t) item.second.output.size();
                if (is_bad) module.bad.push_back(std::move(item.second));
                else module.good.push_back(std::move(item.second));
            }
            ++captured;
        }
        return true;
    };
    if (!capture_group(prompts.bad, true) || !capture_group(prompts.good, false)) return false;

    if (capture.modules.empty()) {
        error = "ARA did not capture any attn_output/ffn_down matrix operations; the model may use an unsupported graph layout or all target layers may be MoE-fused";
        return false;
    }
    for (const auto & item : capture.modules) {
        if (item.second.good.empty() || item.second.bad.empty()) {
            error = "ARA capture for " + item.first + " is missing good or bad prompts";
            return false;
        }
    }
    return true;
}
