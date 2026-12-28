#pragma once

#include "prompt-files.h"
#include "llama.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

bool heretic_direction_eval_callback(ggml_tensor * tensor, bool ask, void * userdata);
bool heretic_ara_eval_callback(ggml_tensor * tensor, bool ask, void * userdata);

struct heretic_direction_capture {
    int32_t n_layer = 0;
    int32_t n_embd = 0;
    int32_t n_tokens = 0;
    bool target_group = false;
    std::vector<std::vector<double>> target_sum;
    std::vector<std::vector<double>> control_sum;
    std::vector<int64_t> target_count;
    std::vector<int64_t> control_count;
    struct group_diagnostics {
        int64_t candidates = 0;
        int64_t shape_matches = 0;
        int64_t shape_mismatches = 0;
        int64_t eval_attempts = 0;
        int64_t read_failures = 0;
        int32_t expected_tokens = 0;
        std::string last_name;
        std::string last_shape;
        std::string last_mismatch;
        std::string last_read_error;
    };
    struct layer_diagnostics {
        group_diagnostics target;
        group_diagnostics control;
    };
    int64_t callback_nodes = 0;
    std::vector<layer_diagnostics> diagnostics;
    std::vector<std::string> unparsed_l_out_names;
};

struct heretic_module_observation {
    std::vector<float> input;
    std::vector<float> output;
};

struct heretic_module_samples {
    std::string name;
    int64_t n_input = 0;
    int64_t n_output = 0;
    std::vector<heretic_module_observation> good;
    std::vector<heretic_module_observation> bad;
};

struct heretic_ara_capture {
    int32_t n_tokens = 0;
    bool target_group = false;
    std::unordered_map<std::string, heretic_module_observation> current;
    std::unordered_map<std::string, heretic_module_samples> modules;
    std::unordered_map<std::string, bool> wanted;
    struct group_diagnostics {
        int64_t callback_nodes = 0;
        int64_t mul_mat_nodes = 0;
        int64_t wanted_source_nodes = 0;
        int64_t wanted_non_mul_mat_nodes = 0;
        int64_t shape_matches = 0;
        int64_t shape_mismatches = 0;
        int64_t eval_attempts = 0;
        int64_t input_read_failures = 0;
        int64_t output_read_failures = 0;
        std::string last_source_name;
        std::string last_op;
        std::string last_output_shape;
        std::string last_input_shape;
        std::string last_mismatch;
        std::string last_read_error;
        std::vector<std::string> related_sources;
        std::vector<std::string> mul_mat_sources;
    };
    group_diagnostics target_diagnostics;
    group_diagnostics control_diagnostics;
};

bool heretic_capture_directions(
    llama_model * model,
    llama_context * context,
    const heretic_prompt_set & prompts,
    heretic_direction_capture & capture,
    std::vector<std::vector<float>> & directions,
    bool orthogonalize_good,
    std::string & error);

bool heretic_capture_module_io(
    llama_model * model,
    llama_context * context,
    const heretic_prompt_set & prompts,
    heretic_ara_capture & capture,
    int32_t max_per_group,
    std::string & error);

