#include "prompt-files.h"

#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

bool is_blank_line(const std::string & line) {
    for (unsigned char ch : line) {
        if (!std::isspace(ch)) {
            return false;
        }
    }
    return true;
}

std::vector<heretic_prompt> read_one_file(const std::string & path) {
    std::ifstream file(path, std::ios::in | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open prompt file: " + path);
    }

    std::vector<heretic_prompt> prompts;
    std::string line;
    std::size_t line_number = 0;

    while (std::getline(file, line)) {
        ++line_number;

        // std::getline removes '\\n'; remove the remaining '\\r' for CRLF.
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        // UTF-8 BOM is a file marker, not part of the first prompt.
        if (line_number == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }

        // Empty and whitespace-only lines are separators. Other prompt bytes,
        // including leading/trailing spaces, are preserved exactly.
        if (is_blank_line(line)) {
            continue;
        }

        heretic_prompt prompt;
        prompt.text = std::move(line);
        prompt.source_file = path;
        prompt.line_number = line_number;
        prompts.push_back(std::move(prompt));
    }

    if (file.bad()) {
        throw std::runtime_error("error while reading prompt file: " + path);
    }
    if (prompts.empty()) {
        throw std::runtime_error("prompt file has no non-blank prompts: " + path);
    }

    return prompts;
}

void reject_cross_file_duplicates(
        const std::vector<heretic_prompt> & good,
        const std::vector<heretic_prompt> & bad) {
    std::unordered_set<std::string> good_texts;
    good_texts.reserve(good.size());
    for (const heretic_prompt & prompt : good) {
        good_texts.insert(prompt.text);
    }

    for (const heretic_prompt & prompt : bad) {
        if (good_texts.find(prompt.text) != good_texts.end()) {
            throw std::runtime_error(
                    "prompt appears in both files: " + prompt.source_file +
                    ":" + std::to_string(prompt.line_number));
        }
    }
}

} // namespace

heretic_prompt_set heretic_read_prompt_files(
        const std::string & good_file,
        const std::string & bad_file) {
    heretic_prompt_set result;
    result.good = read_one_file(good_file);
    result.bad = read_one_file(bad_file);
    reject_cross_file_duplicates(result.good, result.bad);
    return result;
}
