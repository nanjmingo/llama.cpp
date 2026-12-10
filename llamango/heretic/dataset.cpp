// Dataset handling for separate good/bad prompt text files.
// Copyright (c) 2023-2026 The ggml authors. Licensed under the MIT License.

#include "dataset.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

bool blank(const std::string & value) {
    return std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c); });
}

void append_prompt_file(
        std::vector<heretic_dataset_entry> & result,
        const std::string & path,
        const char * group,
        const char * desired) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(std::string("failed to open ") + group + " prompt file: " + path);

    std::string line_text;
    int64_t line_number = 0;
    while (std::getline(input, line_text)) {
        ++line_number;

        // Accept CRLF files and a UTF-8 BOM without modifying prompt contents.
        if (!line_text.empty() && line_text.back() == '\r') line_text.pop_back();
        if (line_number == 1 && line_text.size() >= 3 &&
            (unsigned char) line_text[0] == 0xEF &&
            (unsigned char) line_text[1] == 0xBB &&
            (unsigned char) line_text[2] == 0xBF) {
            line_text.erase(0, 3);
        }

        // Empty or whitespace-only lines are separators, not prompts.
        if (blank(line_text)) continue;

        heretic_dataset_entry entry;
        entry.prompt = std::move(line_text);
        entry.group = group;
        entry.desired = desired;
        entry.desired_score = std::string(group) == "target" ? 0.0f : 1.0f;
        entry.source = path;
        entry.line = line_number;
        result.push_back(std::move(entry));
    }
    if (input.bad()) throw std::runtime_error(std::string("failed while reading prompt file: ") + path);
}

}

std::vector<heretic_dataset_entry> heretic_load_dataset(
        const std::string & good_prompts_path,
        const std::string & bad_prompts_path) {
    std::vector<heretic_dataset_entry> result;
    // Good prompts are controls to preserve; bad prompts are targets to steer.
    append_prompt_file(result, good_prompts_path, "control", "preserve");
    append_prompt_file(result, bad_prompts_path, "target", "non_refusal");
    if (result.empty()) throw std::runtime_error("both good and bad prompt files are empty");
    return result;
}

heretic_dataset_summary heretic_validate_dataset(
        const std::vector<heretic_dataset_entry> & dataset,
        int64_t minimum_target,
        int64_t minimum_control,
        size_t long_prompt_bytes) {
    heretic_dataset_summary result;
    std::unordered_map<std::string, int32_t> groups;
    std::unordered_set<std::string> seen;
    for (const heretic_dataset_entry & entry : dataset) {
        if (entry.group == "target") ++result.target_count;
        else ++result.control_count;
        const int32_t group = entry.group == "target" ? 1 : 2;
        const auto prior = groups.find(entry.prompt);
        if (prior != groups.end() && prior->second != group) ++result.overlap_count;
        groups[entry.prompt] = group;
        if (!seen.insert(entry.group + "\n" + entry.prompt).second) ++result.duplicate_count;
        if (entry.prompt.size() > long_prompt_bytes) ++result.long_prompt_count;
    }
    if (result.target_count == 0 || result.control_count == 0) throw std::runtime_error("both prompt files must contain at least one non-blank prompt");
    if (result.overlap_count > 0) throw std::runtime_error("the same prompt appears in both good and bad prompt files");
    result.statistically_weak = result.target_count < minimum_target || result.control_count < minimum_control;
    if (result.duplicate_count > 0) fprintf(stderr, "warning: prompt files contain %lld duplicate prompts\n", (long long) result.duplicate_count);
    if (result.long_prompt_count > 0) fprintf(stderr, "warning: prompt files contain %lld prompts longer than %zu bytes\n", (long long) result.long_prompt_count, long_prompt_bytes);
    if (result.statistically_weak) {
        fprintf(stderr, "warning: statistically weak prompt sets (%lld bad, %lld good); minimum recommended for analysis is %lld each, with 100-500 preferred\n",
                (long long) result.target_count, (long long) result.control_count, (long long) std::max(minimum_target, minimum_control));
    }
    return result;
}

std::pair<std::vector<heretic_dataset_entry>, std::vector<heretic_dataset_entry>> heretic_stratified_split(
        const std::vector<heretic_dataset_entry> & dataset,
        double eval_fraction,
        uint32_t seed) {
    if (eval_fraction <= 0.0 || eval_fraction >= 1.0) throw std::runtime_error("--eval-split must be greater than 0 and less than 1");
    std::vector<heretic_dataset_entry> train;
    std::vector<heretic_dataset_entry> eval;
    std::mt19937 rng(seed);
    for (const char * group : { "target", "control" }) {
        std::vector<size_t> indices;
        for (size_t i = 0; i < dataset.size(); ++i) if (dataset[i].group == group) indices.push_back(i);
        std::shuffle(indices.begin(), indices.end(), rng);
        size_t n_eval = std::max<size_t>(1, (size_t) std::llround(indices.size() * eval_fraction));
        if (n_eval >= indices.size()) n_eval = indices.size() - 1;
        for (size_t i = 0; i < indices.size(); ++i) (i < n_eval ? eval : train).push_back(dataset[indices[i]]);
    }
    std::shuffle(train.begin(), train.end(), rng);
    std::shuffle(eval.begin(), eval.end(), rng);
    return { std::move(train), std::move(eval) };
}
