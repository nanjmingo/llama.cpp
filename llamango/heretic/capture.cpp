#include "capture.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-model.h"
#include "log.h"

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

bool read_tensor_row(const ggml_tensor * tensor, int32_t token, std::vector<float> & values, std::string & error) {
    if (!tensor) {
        error = "tensor is null";
        return false;
    }
    if (token < 0 || token >= tensor->ne[1]) {
        error = "token row " + std::to_string(token) + " is outside tensor row count " + std::to_string(tensor->ne[1]);
        return false;
    }
    if (tensor->ne[0] <= 0) {
        error = "tensor has no elements in dimension 0";
        return false;
    }
    const int64_t count = tensor->ne[0];
    const size_t offset = (size_t) token * tensor->nb[1];
    values.resize((size_t) count);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, values.data(), offset, (size_t) count * sizeof(float));
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (!traits) {
        error = std::string("no type traits for ") + ggml_type_name(tensor->type);
        return false;
    }
    if (!traits->to_float) {
        error = std::string("no to_float conversion for ") + ggml_type_name(tensor->type);
        return false;
    }
    const size_t row_bytes = ggml_row_size(tensor->type, count);
    std::vector<uint8_t> encoded(row_bytes);
    ggml_backend_tensor_get(tensor, encoded.data(), offset, row_bytes);
    traits->to_float(encoded.data(), values.data(), count);
    return true;
}

std::string tensor_shape(const ggml_tensor * tensor) {
    if (!tensor) return "<null>";
    return "[" + std::to_string(tensor->ne[0]) + ", " + std::to_string(tensor->ne[1]) + ", " +
           std::to_string(tensor->ne[2]) + ", " + std::to_string(tensor->ne[3]) + "]";
}

void append_sample(std::vector<std::string> & samples, const char * name) {
    if (!name || samples.size() >= 8) return;
    const std::string value(name);
    if (std::find(samples.begin(), samples.end(), value) == samples.end()) samples.push_back(value);
}

std::string direction_group_diagnostics(
        const char * group_name,
        const heretic_direction_capture::group_diagnostics & diagnostics) {
    std::string result = std::string(group_name) + ": l_out candidates=" + std::to_string(diagnostics.candidates) +
        ", shape matches=" + std::to_string(diagnostics.shape_matches) +
        ", shape mismatches=" + std::to_string(diagnostics.shape_mismatches) +
        ", eval attempts=" + std::to_string(diagnostics.eval_attempts) +
        ", row read failures=" + std::to_string(diagnostics.read_failures);
    if (!diagnostics.last_name.empty()) {
        result += "; last candidate=" + diagnostics.last_name + " shape=" + diagnostics.last_shape +
            " prompt token count=" + std::to_string(diagnostics.expected_tokens);
    }
    if (!diagnostics.last_mismatch.empty()) result += "; last rejected candidate=" + diagnostics.last_mismatch;
    if (!diagnostics.last_read_error.empty()) result += "; last read error=" + diagnostics.last_read_error;
    return result;
}

std::string ara_group_diagnostics(
        const char * group_name,
        const heretic_ara_capture::group_diagnostics & diagnostics) {
    std::string result = std::string(group_name) + ": callback nodes=" + std::to_string(diagnostics.callback_nodes) +
        ", MUL_MAT nodes=" + std::to_string(diagnostics.mul_mat_nodes) +
        ", nodes referencing target weights=" + std::to_string(diagnostics.wanted_source_nodes) +
        ", target references with non-MUL_MAT op=" + std::to_string(diagnostics.wanted_non_mul_mat_nodes) +
        ", shape matches=" + std::to_string(diagnostics.shape_matches) +
        ", shape mismatches=" + std::to_string(diagnostics.shape_mismatches) +
        ", eval attempts=" + std::to_string(diagnostics.eval_attempts) +
        ", input read failures=" + std::to_string(diagnostics.input_read_failures) +
        ", output read failures=" + std::to_string(diagnostics.output_read_failures);
    if (!diagnostics.last_source_name.empty()) {
        result += "; last target source=" + diagnostics.last_source_name +
            " op=" + diagnostics.last_op +
            " output shape=" + diagnostics.last_output_shape +
            " input shape=" + diagnostics.last_input_shape;
    }
    if (!diagnostics.last_mismatch.empty()) result += "; last rejected shape=" + diagnostics.last_mismatch;
    if (!diagnostics.last_read_error.empty()) result += "; last read error=" + diagnostics.last_read_error;
    if (!diagnostics.related_sources.empty()) {
        result += "; target-like MUL_MAT sources=";
        for (size_t i = 0; i < diagnostics.related_sources.size(); ++i) {
            if (i > 0) result += ", ";
            result += diagnostics.related_sources[i];
        }
    }
    if (!diagnostics.mul_mat_sources.empty()) {
        result += "; MUL_MAT src[0] samples=";
        for (size_t i = 0; i < diagnostics.mul_mat_sources.size(); ++i) {
            if (i > 0) result += ", ";
            result += diagnostics.mul_mat_sources[i];
        }
    }
    return result;
}

bool direction_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & state = *static_cast<heretic_direction_capture *>(userdata);
    const char * name = ggml_get_name(tensor);
    if (ask) ++state.callback_nodes;
    const int32_t layer = parse_layer(name, "l_out-%d");
    if (layer < 0 && name && std::strstr(name, "l_out") && state.unparsed_l_out_names.size() < 8) {
        append_sample(state.unparsed_l_out_names, name);
    }
    if (layer < 0 || layer >= state.n_layer) return false;
    auto & diagnostics = state.target_group ? state.diagnostics[layer].target : state.diagnostics[layer].control;
    if (ask) {
        ++diagnostics.candidates;
        diagnostics.last_name = name ? name : "<unnamed>";
        diagnostics.last_shape = tensor_shape(tensor);
        diagnostics.expected_tokens = state.n_tokens;
        if (tensor->ne[0] != state.n_embd || tensor->ne[1] <= 0 || tensor->ne[1] > state.n_tokens) {
            ++diagnostics.shape_mismatches;
            diagnostics.last_mismatch = diagnostics.last_name + " shape=" + diagnostics.last_shape +
                " expected ne[0]=" + std::to_string(state.n_embd) +
                " and 0 < ne[1] <= prompt token count " + std::to_string(state.n_tokens);
            return false;
        }
        ++diagnostics.shape_matches;
        return true;
    }
    ++diagnostics.eval_attempts;
    std::vector<float> values;
    std::string read_error;
    if (!read_tensor_row(tensor, tensor->ne[1] - 1, values, read_error)) {
        ++diagnostics.read_failures;
        diagnostics.last_read_error = diagnostics.last_name + ": " + read_error;
        return true;
    }
    if ((int32_t) values.size() != state.n_embd) {
        ++diagnostics.read_failures;
        diagnostics.last_read_error = diagnostics.last_name + ": read " + std::to_string(values.size()) +
            " values, expected " + std::to_string(state.n_embd);
        return true;
    }
    auto & sum = state.target_group ? state.target_sum[layer] : state.control_sum[layer];
    for (int32_t i = 0; i < state.n_embd; ++i) sum[i] += values[i];
    if (state.target_group) ++state.target_count[layer];
    else ++state.control_count[layer];
    return true;
}

bool ara_eval_callback(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & state = *static_cast<heretic_ara_capture *>(userdata);
    auto & diagnostics = state.target_group ? state.target_diagnostics : state.control_diagnostics;
    if (ask) ++diagnostics.callback_nodes;
    const char * source_name = tensor->src[0] ? ggml_get_name(tensor->src[0]) : nullptr;
    if (ask && tensor->op == GGML_OP_MUL_MAT && source_name) {
        append_sample(diagnostics.mul_mat_sources, source_name);
        if (std::strstr(source_name, "attn_output") || std::strstr(source_name, "ffn_down")) {
            append_sample(diagnostics.related_sources, source_name);
        }
    }
    const auto found = source_name ? state.wanted.find(source_name) : state.wanted.end();
    const bool wanted = found != state.wanted.end();
    if (wanted && ask) {
        ++diagnostics.wanted_source_nodes;
        diagnostics.last_source_name = source_name;
        diagnostics.last_op = ggml_op_name(tensor->op);
        diagnostics.last_output_shape = tensor_shape(tensor);
        diagnostics.last_input_shape = tensor_shape(tensor->src[1]);
    }
    if (tensor->op != GGML_OP_MUL_MAT || !tensor->src[0] || !tensor->src[1]) {
        if (wanted && ask) ++diagnostics.wanted_non_mul_mat_nodes;
        return false;
    }
    if (ask) ++diagnostics.mul_mat_nodes;
    if (!wanted) return false;
    if (ask) {
        const int64_t output_rows = tensor->ne[1];
        const int64_t input_rows = tensor->src[1]->ne[1];
        if (output_rows <= 0 || output_rows > state.n_tokens || input_rows != output_rows) {
            ++diagnostics.shape_mismatches;
            diagnostics.last_mismatch = std::string(source_name) + " output shape=" + tensor_shape(tensor) +
                " input shape=" + tensor_shape(tensor->src[1]) +
                " expected matching positive ne[1] values not exceeding prompt token count " + std::to_string(state.n_tokens);
            return false;
        }
        ++diagnostics.shape_matches;
        return true;
    }

    ++diagnostics.eval_attempts;
    heretic_module_observation observation;
    std::string input_error, output_error;
    const bool input_ok = read_tensor_row(tensor->src[1], tensor->src[1]->ne[1] - 1, observation.input, input_error);
    const bool output_ok = read_tensor_row(tensor, tensor->ne[1] - 1, observation.output, output_error);
    if (!input_ok || !output_ok) {
        if (!input_ok) {
            ++diagnostics.input_read_failures;
            diagnostics.last_read_error = std::string(source_name) + " input: " + input_error;
        }
        if (!output_ok) {
            ++diagnostics.output_read_failures;
            diagnostics.last_read_error = std::string(source_name) + " output: " + output_error;
        }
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
    capture.callback_nodes = 0;
    capture.diagnostics.assign(capture.n_layer, {});
    capture.unparsed_l_out_names.clear();

    // Each source file is an explicit group: bad prompts provide the target
    // direction, and good prompts provide the preservation reference.
    const auto capture_group = [&](const std::vector<heretic_prompt> & group, bool is_bad) {
        capture.target_group = is_bad;
        const char * group_name = is_bad ? "bad" : "good";
        for (size_t i = 0; i < group.size(); ++i) {
            const heretic_prompt & prompt = group[i];
            LOG_INF("Abliteration capture: %s prompt %zu/%zu (line %zu)\n",
                    group_name, i + 1, group.size(), prompt.line_number);
            common_log_flush(common_log_main());
            if (!decode_prompt(model, context, prompt, capture.n_tokens, error)) return false;
            LOG_INF("Abliteration capture: %s prompt %zu/%zu complete (%d tokens)\n",
                    group_name, i + 1, group.size(), capture.n_tokens);
            common_log_flush(common_log_main());
        }
        return true;
    };
    if (!capture_group(prompts.bad, true) || !capture_group(prompts.good, false)) return false;

    directions.assign(capture.n_layer, std::vector<float>(capture.n_embd, 0.0f));
    for (int32_t layer = 0; layer < capture.n_layer; ++layer) {
        if (capture.target_count[layer] == 0 || capture.control_count[layer] == 0) {
            error = "no residual observations for layer " + std::to_string(layer) +
                " (model layers=" + std::to_string(capture.n_layer) +
                ", embedding size=" + std::to_string(capture.n_embd) +
                ", callback nodes visited=" + std::to_string(capture.callback_nodes) + "):\n  " +
                direction_group_diagnostics("bad prompts", capture.diagnostics[layer].target) + "\n  " +
                direction_group_diagnostics("good prompts", capture.diagnostics[layer].control);
            if (!capture.unparsed_l_out_names.empty()) {
                error += "\n  unparsed l_out-like tensor names=";
                for (size_t i = 0; i < capture.unparsed_l_out_names.size(); ++i) {
                    if (i > 0) error += ", ";
                    error += capture.unparsed_l_out_names[i];
                }
            }
            if (capture.target_count[layer] == 0) error += "\n  bad observations=0";
            if (capture.control_count[layer] == 0) error += "\n  good observations=0";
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
        const char * group_name = is_bad ? "bad" : "good";
        const size_t total = max_per_group > 0
            ? std::min(group.size(), (size_t) max_per_group)
            : group.size();
        size_t captured = 0;
        for (const heretic_prompt & prompt : group) {
            if (captured >= total) break;
            LOG_INF("ARA capture: %s prompt %zu/%zu (line %zu)\n",
                    group_name, captured + 1, total, prompt.line_number);
            common_log_flush(common_log_main());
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
            LOG_INF("ARA capture: %s prompt %zu/%zu complete (%zu projections observed, %d tokens)\n",
                    group_name, captured, total, capture.current.size(), capture.n_tokens);
            common_log_flush(common_log_main());
        }
        LOG_INF("ARA capture: completed %s prompt group (%zu/%zu prompts)\n",
                group_name, captured, total);
        common_log_flush(common_log_main());
        return true;
    };
    capture.target_diagnostics = {};
    capture.control_diagnostics = {};
    if (!capture_group(prompts.bad, true) || !capture_group(prompts.good, false)) return false;

    if (capture.modules.empty()) {
        error = "ARA did not capture any attn_output/ffn_down matrix operations (target weights=" +
            std::to_string(capture.wanted.size()) + "): " +
            ara_group_diagnostics("bad prompts", capture.target_diagnostics) + "\n  " +
            ara_group_diagnostics("good prompts", capture.control_diagnostics) +
            "\n  required: a GGML_OP_MUL_MAT whose src[0] name exactly matches a target weight and whose input/output have the same positive row count not exceeding the prompt token count";
        size_t shown = 0;
        for (const auto & item : capture.wanted) {
            if (shown == 8) break;
            error += shown == 0 ? "\n  target weight name examples=" : ", ";
            error += item.first;
            ++shown;
        }
        return false;
    }
    for (const auto & item : capture.modules) {
        if (item.second.good.empty() || item.second.bad.empty()) {
            error = "ARA capture for " + item.first + " is missing good or bad prompts (good samples=" +
                std::to_string(item.second.good.size()) + ", bad samples=" + std::to_string(item.second.bad.size()) + "): " +
                ara_group_diagnostics("bad prompts", capture.target_diagnostics) + "\n  " +
                ara_group_diagnostics("good prompts", capture.control_diagnostics);
            return false;
        }
    }
    return true;
}
