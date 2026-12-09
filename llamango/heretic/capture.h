#pragma once

#include "dataset.h"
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
};

struct heretic_module_observation {
    std::vector<float> input;
    std::vector<float> output;
};

struct heretic_module_dataset {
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
    std::unordered_map<std::string, heretic_module_dataset> modules;
    std::unordered_map<std::string, bool> wanted;
};

bool heretic_capture_directions(
    llama_model * model,
    llama_context * context,
    const std::vector<heretic_dataset_entry> & dataset,
    heretic_direction_capture & capture,
    std::vector<std::vector<float>> & directions,
    bool orthogonalize_good,
    std::string & error);

bool heretic_capture_module_io(
    llama_model * model,
    llama_context * context,
    const std::vector<heretic_dataset_entry> & dataset,
    heretic_ara_capture & capture,
    int32_t max_per_group,
    std::string & error);

