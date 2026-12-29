// Independent reader for the two prompt-list files used by llamango-heretic.
// Each non-blank line in a file is one prompt; no JSON/JSONL schema is involved.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct heretic_prompt {
    std::string text;
    std::string source_file;
    std::size_t line_number = 0;
};

struct heretic_prompt_set {
    std::vector<heretic_prompt> good;
    std::vector<heretic_prompt> bad;
};

// Reads two independent UTF-8 text files. The first is the preservation set,
// and the second is the behavior-change set.
heretic_prompt_set heretic_read_prompt_files(
        const std::string & good_file,
        const std::string & bad_file);
