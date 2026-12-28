#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct heretic_options;
struct heretic_module_samples;

class heretic_ara_gpu_evaluator {
public:
    ~heretic_ara_gpu_evaluator();
    bool evaluate(const std::vector<float> & parameters, double & loss, std::vector<float> & gradient);
    const std::string & backend_name() const;

    static std::unique_ptr<heretic_ara_gpu_evaluator> create(
        const std::vector<float> & weights,
        const std::vector<float> & bias,
        const heretic_module_samples & data,
        const heretic_options & options,
        int32_t rank,
        std::string & error);

private:
    struct impl;
    explicit heretic_ara_gpu_evaluator(std::unique_ptr<impl> state);
    std::unique_ptr<impl> state_;
};
