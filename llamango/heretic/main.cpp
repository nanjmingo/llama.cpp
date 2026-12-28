#include "capture.h"
#include "prompt-files.h"
#include "methods.h"

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llamango.h"
#include "log.h"

#include <algorithm>
#include <clocale>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct llama_backend_scope {
    ~llama_backend_scope() { llama_backend_free(); }
};

void usage(const char * argv0) {
    std::printf(
        "llamango-heretic - GGUF-native ARA / abliteration LoRA tool\n\n"
        "Usage:\n"
        "  %s abliteration --model MODEL.gguf --good-prompts good.txt --bad-prompts bad.txt --output edit.gguf [options] [llama options]\n"
        "  %s ara          --model MODEL.gguf --good-prompts good.txt --bad-prompts bad.txt --output edit.gguf [options] [llama options]\n\n"
        "Prompt files (UTF-8 text, one prompt per line):\n"
        "  --good-prompts: prompts whose behavior should be preserved\n"
        "  --bad-prompts:  prompts whose behavior should be changed\n\n"
        "Tool options:\n"
        "  --rank N                       LoRA rank (abliteration: 3, ARA: 50)\n"
        "  --strength F                   Abliteration strength (default: 1.0)\n"
        "  --row-normalization none|pre|full (default: full)\n"
        "  --no-orthogonalize-direction    Disable direction projection (enabled by default)\n"
        "  --direction-layer F             Use one interpolated residual layer; default is per-layer\n"
        "  --start-layer N --end-layer N   Half-open layer range (end defaults to all layers)\n"
        "  --ara-steps N                   ARA outer L-BFGS steps (default: 5)\n"
        "  --ara-max-iter N                ARA L-BFGS iterations per step (default: 20)\n"
        "  --ara-history-size N            ARA L-BFGS history size (default: 10)\n"
        "  --neighbors N                   ARA k-nearest-neighbor count (default: 5)\n"
        "  --preserve-good-weight F         ARA preservation loss weight (default: 1.0)\n"
        "  --steer-bad-weight F             ARA steering loss weight (default: 0.1)\n"
        "  --overcorrect-weight F           ARA relative overcorrection (default: 0.5)\n"
        "  --learning-rate F                ARA L-BFGS learning rate (default: 1.0)\n"
        "  --max-prompts-per-group N        ARA capture limit per group (default: 0 = all)\n"
        "  --apply-chat-template | --raw-prompts\n\n"
        "llama.cpp options include -ngl, -c, -t, --flash-attn, --device, etc.\n",
        argv0, argv0);
}

void usage(int, char ** argv) {
    usage(argv[0]);
}

std::string take_value(int & i, int argc, char ** argv) {
    if (++i >= argc) throw std::runtime_error(std::string(argv[i - 1]) + " requires a value");
    return argv[i];
}

heretic_options parse_options(int argc, char ** argv, std::vector<std::string> & common_args) {
    if (argc < 2) throw std::runtime_error("missing method");
    heretic_options options;
    options.method = argv[1];
    int start_index = 2;
    if (options.method == "--method") {
        if (argc < 3) throw std::runtime_error("--method requires ara or abliteration");
        options.method = argv[2];
        start_index = 3;
    }
    if (options.method != "ara" && options.method != "abliteration") {
        if (options.method == "--help" || options.method == "-h") {
            usage(argv[0]);
            std::exit(0);
        }
        throw std::runtime_error("method must be 'ara' or 'abliteration'");
    }
    options.rank = options.method == "ara" ? 50 : 3;
    common_args.clear();
    common_args.emplace_back(argv[0]);

    for (int i = start_index; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else if (arg == "--good-prompts") options.good_prompts = take_value(i, argc, argv);
        else if (arg == "--bad-prompts") options.bad_prompts = take_value(i, argc, argv);
        else if (arg == "--output" || arg == "-o") options.output = take_value(i, argc, argv);
        else if (arg == "--rank") options.rank = std::stoi(take_value(i, argc, argv));
        else if (arg == "--strength") options.strength = std::stof(take_value(i, argc, argv));
        else if (arg == "--row-normalization") options.row_normalization = take_value(i, argc, argv);
        else if (arg == "--orthogonalize-direction") options.orthogonalize_direction = true;
        else if (arg == "--no-orthogonalize-direction") options.orthogonalize_direction = false;
        else if (arg == "--direction-layer") options.direction_layer = std::stof(take_value(i, argc, argv));
        else if (arg == "--start-layer") options.start_layer = std::stoi(take_value(i, argc, argv));
        else if (arg == "--end-layer") options.end_layer = std::stoi(take_value(i, argc, argv));
        else if (arg == "--ara-steps") options.ara_steps = std::stoi(take_value(i, argc, argv));
        else if (arg == "--ara-max-iter") options.ara_max_iter = std::stoi(take_value(i, argc, argv));
        else if (arg == "--ara-history-size") options.ara_history_size = std::stoi(take_value(i, argc, argv));
        else if (arg == "--ara-device") throw std::runtime_error("--ara-device was removed; the ARA backend is selected at build time");
        else if (arg == "--neighbors") options.neighbors = std::stoi(take_value(i, argc, argv));
        else if (arg == "--preserve-good-weight") options.preserve_good_weight = std::stof(take_value(i, argc, argv));
        else if (arg == "--steer-bad-weight") options.steer_bad_weight = std::stof(take_value(i, argc, argv));
        else if (arg == "--overcorrect-weight") options.overcorrect_relative_weight = std::stof(take_value(i, argc, argv));
        else if (arg == "--learning-rate") options.learning_rate = std::stof(take_value(i, argc, argv));
        else if (arg == "--max-prompts-per-group") options.max_prompts_per_group = std::stoi(take_value(i, argc, argv));
        else if (arg == "--apply-chat-template") options.apply_chat_template = true;
        else if (arg == "--raw-prompts") options.apply_chat_template = false;
        else if (arg == "--no-row-magnitude-preservation") options.preserve_row_magnitudes = false;
        else if (arg == "--preserve-row-magnitudes") options.preserve_row_magnitudes = true;
        else if (arg.rfind("--", 0) == 0 || arg == "-m" || arg == "-c" || arg == "-ngl" || arg == "-t" || arg == "-b" || arg == "-ub") {
            common_args.push_back(arg);
            // Keep common option values together; common_params_parse consumes its own argv.
            if (arg == "-m" || arg == "-c" || arg == "-ngl" || arg == "-t" || arg == "-b" || arg == "-ub" ||
                arg == "--model" || arg == "--ctx-size" || arg == "--batch-size" || arg == "--ubatch-size" ||
                arg == "--threads" || arg == "--n-gpu-layers" || arg == "--device" || arg == "--split-mode" ||
                arg == "--tensor-split" || arg == "--main-gpu" || arg == "--cache-type-k" || arg == "--cache-type-v" ||
                arg == "--flash-attn" || arg == "--threads-batch" || arg == "--rope-scaling" || arg == "--rope-scale" ||
                arg == "--rope-freq-base" || arg == "--rope-freq-scale" || arg == "--override-kv") {
                common_args.push_back(take_value(i, argc, argv));
            }
        } else {
            common_args.push_back(arg);
        }
    }

    if (options.good_prompts.empty()) throw std::runtime_error("--good-prompts is required");
    if (options.bad_prompts.empty()) throw std::runtime_error("--bad-prompts is required");
    if (options.output.empty()) throw std::runtime_error("--output is required");
    if (options.rank < 1) throw std::runtime_error("--rank must be positive");
    if (options.ara_steps < 1 || options.ara_max_iter < 1 || options.ara_history_size < 1 || options.neighbors < 1) {
        throw std::runtime_error("ARA steps, L-BFGS max iterations, history size, and neighbors must be positive");
    }
    if (options.max_prompts_per_group < 0) throw std::runtime_error("--max-prompts-per-group must be non-negative");
    if (options.row_normalization != "none" && options.row_normalization != "pre" && options.row_normalization != "full") {
        throw std::runtime_error("--row-normalization must be none, pre, or full");
    }
    if (options.start_layer < 0 || (options.end_layer >= 0 && options.end_layer <= options.start_layer)) {
        throw std::runtime_error("invalid layer range");
    }
    if (options.learning_rate <= 0.0f || !std::isfinite(options.learning_rate)) throw std::runtime_error("--learning-rate must be finite and positive");
    if (!std::isfinite(options.strength)) throw std::runtime_error("--strength must be finite");
    if (!std::isfinite(options.direction_layer)) throw std::runtime_error("--direction-layer must be finite");
    if (!std::isfinite(options.preserve_good_weight) || options.preserve_good_weight < 0.0f ||
        !std::isfinite(options.steer_bad_weight) || options.steer_bad_weight < 0.0f ||
        !std::isfinite(options.overcorrect_relative_weight) || options.overcorrect_relative_weight < 0.0f) {
        throw std::runtime_error("ARA loss weights must be finite and non-negative");
    }
    return options;
}

std::string get_architecture(llama_model * model) {
    char value[128] = {};
    const int32_t length = llama_model_meta_val_str(model, "general.architecture", value, sizeof(value));
    if (length <= 0) throw std::runtime_error("model GGUF has no general.architecture metadata");
    return value;
}

heretic_prompt_set format_prompts(
        llama_model * model,
        const heretic_prompt_set & prompts,
        bool apply_chat_template) {
    if (!apply_chat_template) return prompts;
    common_chat_templates_ptr templates = common_chat_templates_init(model, "");
    if (!templates) throw std::runtime_error("model has no usable chat template; use --raw-prompts for preformatted prompts");
    heretic_prompt_set result = prompts;
    const auto format_group = [&](std::vector<heretic_prompt> & group) {
        for (heretic_prompt & prompt : group) {
            common_chat_templates_inputs inputs;
            common_chat_msg message;
            message.role = "user";
            message.content = prompt.text;
            inputs.messages.push_back(std::move(message));
            inputs.add_generation_prompt = true;
            inputs.enable_thinking = false;
            try {
                prompt.text = common_chat_templates_apply(templates.get(), inputs).prompt.str();
            } catch (const std::exception & e) {
                throw std::runtime_error("failed to apply chat template on prompt file '" + prompt.source_file + "' line " + std::to_string(prompt.line_number) + ": " + e.what());
            }
        }
    };
    format_group(result.good);
    format_group(result.bad);
    return result;
}

bool is_dense_ara_target(const std::string & name, const ggml_tensor * tensor, int32_t n_embd, int32_t start_layer, int32_t end_layer) {
    int32_t layer = -1;
    if (std::sscanf(name.c_str(), "blk.%d.", &layer) != 1 || layer < start_layer || layer >= end_layer) return false;
    const auto ends_with = [&name](const char * suffix) {
        const size_t length = std::char_traits<char>::length(suffix);
        return name.size() >= length && name.compare(name.size() - length, length, suffix) == 0;
    };
    return tensor && ggml_n_dims(tensor) == 2 && tensor->ne[1] == n_embd && tensor->ne[3] == 1 &&
           (ends_with(".attn_output.weight") || ends_with(".ffn_down.weight"));
}

}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    try {
        std::vector<std::string> common_args;
        heretic_options options = parse_options(argc, argv, common_args);
        common_params params;
        params.escape = false;
        params.no_extra_bufts = true; // Avoid repacking: LoRA target tensor identity must remain stable.
        params.warmup = false;
        params.n_ctx = 512;
        params.n_batch = 512;
        params.n_ubatch = 512;

        std::vector<char *> common_argv;
        common_argv.reserve(common_args.size());
        for (std::string & arg : common_args) common_argv.push_back(arg.data());
        if (!common_params_parse((int) common_argv.size(), common_argv.data(), params, LLAMA_EXAMPLE_FINETUNE, usage)) {
            return 1;
        }
        if (options.method == "ara" && params.split_mode != LLAMA_SPLIT_MODE_LAYER) {
            throw std::runtime_error("ARA currently supports --split-mode layer only");
        }
        options.n_threads = params.cpuparams.n_threads > 0 ? params.cpuparams.n_threads : common_cpu_get_num_math();
        if (params.model.path.empty()) throw std::runtime_error("--model is required");
        // Prompts are evaluated as one batch so the eval callback sees the final
        // token of each full prompt. This also bounds the temporary activation graph.
        if (params.n_ctx <= 0) params.n_ctx = 512;
        params.n_batch = std::max(params.n_batch, params.n_ctx);
        params.n_ubatch = std::max(params.n_ubatch, params.n_ctx);
        params.n_parallel = 1;
        params.no_op_offload = false;

        heretic_prompt_set prompts = heretic_read_prompt_files(options.good_prompts, options.bad_prompts);
        LOG_INF("loaded %zu good prompts and %zu bad prompts\n", prompts.good.size(), prompts.bad.size());

        common_init();
        llama_backend_init();
        llama_backend_scope backend_scope;
        llama_numa_init(params.numa);

        common_init_result_ptr model_owner = common_init_from_params(params, true);
        if (!model_owner || !model_owner->model()) throw std::runtime_error("failed to load model");
        llama_model * model = model_owner->model();
        options.model_path = params.model.path;
        const std::string architecture = get_architecture(model);
        prompts = format_prompts(model, prompts, options.apply_chat_template);
        const auto & runtime_tensor_map = llamango_internal_get_tensor_map(model);
        std::vector<std::pair<std::string, ggml_tensor *>> model_tensors(runtime_tensor_map.begin(), runtime_tensor_map.end());

        heretic_direction_capture direction_capture;
        heretic_ara_capture ara_capture;
        llama_context_params context_params = common_context_params_to_llama(params);
        if (options.method == "abliteration") {
            direction_capture.n_layer = llama_model_n_layer(model);
            direction_capture.n_embd = llama_model_n_embd(model);
            context_params.cb_eval = heretic_direction_eval_callback;
            context_params.cb_eval_user_data = &direction_capture;
        } else {
            const int32_t n_layer = llama_model_n_layer(model);
            const int32_t n_embd = llama_model_n_embd(model);
            const int32_t end_layer = options.end_layer < 0 ? n_layer : std::min(options.end_layer, n_layer);
            for (const auto & item : model_tensors) {
                if (is_dense_ara_target(item.first, item.second, n_embd, options.start_layer, end_layer)) ara_capture.wanted[item.first] = true;
            }
            context_params.cb_eval = heretic_ara_eval_callback;
            context_params.cb_eval_user_data = &ara_capture;
        }
        std::unique_ptr<llama_context, decltype(&llama_free)> context_owner(
            llama_init_from_model(model, context_params), llama_free);
        if (!context_owner) throw std::runtime_error("failed to create model context");
        llama_context * context = context_owner.get();
        const bool success = options.method == "abliteration"
            ? heretic_run_abliteration(model, context, options, prompts, model_tensors, architecture, direction_capture)
            : heretic_run_ara(model, context, options, prompts, model_tensors, architecture, ara_capture);
        if (!success) return 1;
        return 0;
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
        return 1;
    }
}
