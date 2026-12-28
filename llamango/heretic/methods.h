#pragma once

#include "adapter.h"
#include "capture.h"
#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct heretic_options {
    std::string method;
    std::string good_prompts;
    std::string bad_prompts;
    std::string output;
    std::string model_path;
    int32_t rank = 3;
    int32_t ara_steps = 5;
    int32_t neighbors = 5;
    int32_t start_layer = 0;
    int32_t end_layer = -1;
    int32_t max_prompts_per_group = 0;
    float strength = 1.0f;
    float learning_rate = 1.0f;
    float preserve_good_weight = 1.0f;
    float steer_bad_weight = 0.1f;
    float overcorrect_relative_weight = 0.5f;
    float direction_layer = -1.0f; // negative = per layer
    bool orthogonalize_direction = true;
    bool preserve_row_magnitudes = true;
    std::string row_normalization = "full"; // none|pre|full
    bool apply_chat_template = false;
    int32_t ara_max_iter = 20;
    int32_t ara_history_size = 10;
    std::string ara_device = "auto";
};

bool heretic_run_abliteration(
    llama_model * model,
    llama_context * context,
    const heretic_options & options,
    const heretic_prompt_set & prompts,
    const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
    const std::string & architecture,
    heretic_direction_capture & capture);

bool heretic_run_ara(
    llama_model * model,
    llama_context * context,
    const heretic_options & options,
    const heretic_prompt_set & prompts,
    const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
    const std::string & architecture,
    heretic_ara_capture & capture);
