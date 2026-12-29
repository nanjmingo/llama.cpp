#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"

struct heretic_options;
struct heretic_module_samples;

class heretic_ara_gpu_evaluator {
public:
    ~heretic_ara_gpu_evaluator();
    bool initialize(const std::vector<float> & parameters, double & loss, double & gradient_l1);
    bool compute_direction(double & directional_derivative, double & direction_l1);
    bool evaluate_step(double step, double & loss, double & directional_derivative, double & gradient_l1);
    void save_best();
    void restore_best();
    bool accept_candidate();
    void reset_history();
    bool get_parameters(std::vector<float> & parameters);
    const std::string & backend_name() const;

    static std::unique_ptr<heretic_ara_gpu_evaluator> create(
        const ggml_tensor * weight_tensor,
        const std::vector<float> & weights,
        const std::vector<float> & bias,
        const heretic_module_samples & data,
        const heretic_options & options,
        int32_t rank,
        ggml_backend_dev_t device,
        std::string & error);

private:
    struct impl;
    explicit heretic_ara_gpu_evaluator(std::unique_ptr<impl> state);
    std::unique_ptr<impl> state_;
};
