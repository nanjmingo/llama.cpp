
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "json.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-opt.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "adapter.h"
#include "args.h"
#include "dataset-pipeline.h"
#include "schedule.h"
#include "save-worker.h"
#include "checkpoint.h"
#include "training.h"

#include "../../src/llama-adapter.h"
#include "../../src/llama-model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cinttypes>
#include <clocale>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <iomanip>
#include <limits>
#include <system_error>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <cctype>
#include <vector>

namespace {

std::string unique_init_adapter_path(const std::string & output_path) {
    const std::string base = (std::filesystem::path(output_path) / ".adapter-init").string();
    std::string candidate = base + ".gguf";
    for (uint64_t suffix = 1; ; ++suffix) {
        std::error_code ec;
        const bool exists = std::filesystem::exists(candidate, ec);
        if (ec) {
            LOG_ERR("%s: cannot check whether temporary adapter exists: %s\n", __func__, candidate.c_str());
            return {};
        }
        const bool temp_exists = std::filesystem::exists(candidate + ".tmp", ec);
        if (ec) {
            LOG_ERR("%s: cannot check whether temporary adapter exists: %s\n", __func__, (candidate + ".tmp").c_str());
            return {};
        }
        if (!exists && !temp_exists) {
            return candidate;
        }
        candidate = base + "." + std::to_string(suffix) + ".gguf";
    }
}

struct llama_backend_scope {
    ~llama_backend_scope() {
        llama_backend_free();
    }
};

struct remove_file_scope {
    std::string path;

    void remove_now() {
        if (!path.empty()) {
            std::remove(path.c_str());
            path.clear();
        }
    }

    ~remove_file_scope() {
        remove_now();
    }
};

bool has_option(const std::vector<std::string> & args, std::initializer_list<const char *> names) {
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string & arg = args[i];
        const size_t equals = arg.find('=');
        const std::string option = arg.substr(0, equals);
        for (const char * name : names) {
            if (option == name) {
                return true;
            }
        }
    }
    return false;
}

bool model_has_lora_target(const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
                           const std::string & target,
                           int32_t freeze_layers,
                           int32_t model_n_layer) {
    const std::vector<std::string> targets = { target };
    return std::any_of(model_tensors.begin(), model_tensors.end(), [&](const auto & entry) {
        const ggml_tensor * tensor = entry.second;
        return tensor && ggml_n_dims(tensor) >= 2 && tensor->ne[3] == 1 &&
            lora_tensor_matches_targets(entry.first, targets, freeze_layers, model_n_layer);
    });
}

std::vector<std::string> resolve_lora_targets(
        const qlora_params & qparams,
        const std::vector<std::pair<std::string, ggml_tensor *>> & model_tensors,
        int32_t model_n_layer) {
    std::vector<std::string> targets = string_split(qparams.lora_targets, ",");
    if (qparams.lora_targets_specified) {
        return targets;
    }

    targets.erase(std::remove_if(targets.begin(), targets.end(), [&](const std::string & target) {
        return !model_has_lora_target(model_tensors, target, qparams.freeze_layers, model_n_layer);
    }), targets.end());

    const bool has_linear_attn_qkv =
        model_has_lora_target(model_tensors, "attn_qkv", qparams.freeze_layers, model_n_layer) ||
        model_has_lora_target(model_tensors, "attn_qkv_gate", qparams.freeze_layers, model_n_layer);
    const std::vector<std::string> optional_targets = {
        "attn_qkv", "attn_qkv_gate", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_beta_alpha", "ssm_out",
    };
    for (const std::string & target : optional_targets) {
        if (target.compare(0, 4, "ssm_") == 0 && !has_linear_attn_qkv) {
            continue;
        }
        if (model_has_lora_target(model_tensors, target, qparams.freeze_layers, model_n_layer) &&
                std::find(targets.begin(), targets.end(), target) == targets.end()) {
            targets.push_back(target);
        }
    }
    return targets;
}

bool is_shared_kv_lora_tensor(const std::string & name, const llama_hparams & hparams) {
    static const std::string attn_k_suffix = ".attn_k.weight";
    static const std::string attn_v_suffix = ".attn_v.weight";
    if ((name.size() < attn_k_suffix.size() ||
            name.compare(name.size() - attn_k_suffix.size(), attn_k_suffix.size(), attn_k_suffix) != 0) &&
        (name.size() < attn_v_suffix.size() ||
            name.compare(name.size() - attn_v_suffix.size(), attn_v_suffix.size(), attn_v_suffix) != 0)) {
        return false;
    }

    const size_t block_pos = name.find("blk.");
    if (block_pos == std::string::npos) {
        return false;
    }

    const char * layer_start = name.c_str() + block_pos + 4;
    char * layer_end = nullptr;
    const long layer = std::strtol(layer_start, &layer_end, 10);
    if (layer_end == layer_start || *layer_end != '.' || layer < 0 ||
            layer >= static_cast<long>(hparams.n_layer_all)) {
        return false;
    }

    const uint32_t il = static_cast<uint32_t>(layer);
    return hparams.kv_source_impl[il] != il;
}

}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    qlora_params qparams;
    common_params params;
    params.lr.lr0 = 5e-5f;
    params.lr.lr_min = 0.0f;
    params.lr.epochs = 3;
    params.sampling.seed = 42;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.cache_type_k = GGML_TYPE_F32;
    params.cache_type_v = GGML_TYPE_F32;
    params.no_extra_bufts = true;
    bool batch_size_specified = false;
    bool ubatch_size_specified = false;
    {
        std::vector<std::string> common_args_storage;
        std::string parse_error;
        if (!qlora_parse_args(argc, argv, qparams, common_args_storage, parse_error)) {
            LOG_ERR("%s: %s\n", __func__, parse_error.c_str());
            qlora_print_usage(argc, argv);
            return 1;
        }

        const char * batch_env = std::getenv("LLAMA_ARG_BATCH");
        const char * ubatch_env = std::getenv("LLAMA_ARG_UBATCH");
        batch_size_specified = has_option(common_args_storage, {"-b", "--batch-size"}) ||
            (batch_env != nullptr && batch_env[0] != '\0');
        ubatch_size_specified = has_option(common_args_storage, {"-ub", "--ubatch-size"}) ||
            (ubatch_env != nullptr && ubatch_env[0] != '\0');

        std::vector<char *> common_argv;
        common_argv.reserve(common_args_storage.size());
        for (std::string & arg : common_args_storage) {
            common_argv.push_back(arg.data());
        }

        params.escape = false;
        if (!common_params_parse(static_cast<int>(common_argv.size()), common_argv.data(), params,
                                 LLAMA_EXAMPLE_FINETUNE, qlora_print_usage)) {
            return 1;
        }
        if (!params.no_extra_bufts || has_option(common_args_storage, {"--repack"})) {
            LOG_ERR("%s: weight repacking is not supported by QLoRA; do not use --repack or LLAMA_ARG_REPACK\n", __func__);
            return 1;
        }
    }

    qparams.dataset.threads = params.cpuparams.n_threads > 0
        ? static_cast<size_t>(params.cpuparams.n_threads)
        : 0;

    std::error_code output_ec;
    std::filesystem::create_directories(qparams.output_dir, output_ec);
    if (output_ec || !std::filesystem::is_directory(qparams.output_dir, output_ec) || output_ec) {
        LOG_ERR("%s: cannot create output directory '%s'\n", __func__, qparams.output_dir.c_str());
        return 1;
    }
    if (!recover_checkpoint_directories(qparams.output_dir)) {
        LOG_ERR("%s: failed to recover checkpoint output directory '%s'\n", __func__, qparams.output_dir.c_str());
        return 1;
    }

    const bool input_adapter_cli = !params.lora_adapters.empty();
    if (!qparams.resume_from.empty() && input_adapter_cli) {
        LOG_ERR("%s: --resume-from cannot be combined with --lora; the checkpoint supplies its adapter\n", __func__);
        return 1;
    }
    qlora_checkpoint resume_checkpoint;
    qlora_checkpoint * resume = nullptr;
    if (!qparams.resume_from.empty()) {
        if (!load_qlora_checkpoint(qparams.resume_from, resume_checkpoint)) {
            return 1;
        }
        resume = &resume_checkpoint;
    }
    const bool adapter_supplied = input_adapter_cli || resume != nullptr;
    std::vector<lora_adapter_input> input_adapters;
    if (resume) {
        input_adapters.push_back({ (resume_checkpoint.directory / "adapter.gguf").string(), 1.0f });
    } else {
        input_adapters.reserve(params.lora_adapters.size());
        for (const common_adapter_lora_info & adapter : params.lora_adapters) {
            input_adapters.push_back({ adapter.path, adapter.scale });
        }
    }
    params.lora_adapters.clear();

    if (qparams.dataset.input_paths.empty()) {
        LOG_ERR("%s: --train-file is required\n", __func__);
        return 1;
    }
    if (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_ADAMW && qparams.optimizer_state_type != "f32") {
        LOG_ERR("%s: --optimizer-state-type applies only to AdamW; use f32 with SGD\n", __func__);
        return 1;
    }
    if (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_ADAMW && qparams.lora_type != "f32") {
        LOG_ERR("%s: non-F32 LoRA storage currently requires AdamW; use --optimizer adamw\n", __func__);
        return 1;
    }

    params.warmup = false;
    params.no_alloc_kv_cache = true;

    const float lora_alpha = qparams.lora_alpha > 0.0f ? qparams.lora_alpha : static_cast<float>(qparams.lora_rank);

    std::string arch;
    int32_t model_context_length = 0;
    {
        ggml_context * meta_ctx_raw = nullptr;
        ggml_context_ptr meta_ctx;
        gguf_init_params gguf_params = { true, &meta_ctx_raw };
        gguf_context_ptr gguf(gguf_init_from_file(params.model.path.c_str(), gguf_params));
        meta_ctx.reset(meta_ctx_raw);
        if (!gguf) {
            LOG_ERR("%s: failed to open model GGUF: %s\n", __func__, params.model.path.c_str());
            return 1;
        }
        const int key_id = gguf_find_key(gguf.get(), "general.architecture");
        if (key_id >= 0) {
            arch = gguf_get_val_str(gguf.get(), key_id);
        }
        if (!arch.empty()) {
            const std::string context_key = arch + ".context_length";
            const int context_id = gguf_find_key(gguf.get(), context_key.c_str());
            if (context_id >= 0 && gguf_get_kv_type(gguf.get(), context_id) == GGUF_TYPE_UINT32) {
                const uint32_t context_length = gguf_get_val_u32(gguf.get(), context_id);
                if (context_length > 0 && context_length <= static_cast<uint32_t>(INT32_MAX)) {
                    model_context_length = static_cast<int32_t>(context_length);
                }
            }
        }
    }

    if (params.n_ctx == 0 && model_context_length > 0) {
        params.n_ctx = model_context_length;
    }
    if (params.n_ctx > 0) {
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && params.n_ctx % 256 != 0) {
            LOG_ERR("%s: QLoRA with Flash Attention requires the context size to be a multiple of 256 "
                    "(n_ctx=%d). Choose an aligned value with -c/--ctx-size or disable Flash Attention.\n",
                    __func__, params.n_ctx);
            return 1;
        }

        if (!batch_size_specified) {
            params.n_batch = params.n_ctx;
        }
        if (!ubatch_size_specified) {
            params.n_ubatch = params.n_ctx;
        }
    }

    if (adapter_supplied && !arch.empty() &&
            !validate_lora_adapter_rank(input_adapters, arch, qparams.lora_rank)) {
        return 1;
    }

    lora_tensor_refs output_refs;
    lora_tensor_refs training_refs;

    if (resume) {
        LOG_INF("%s: preparing LoRA adapter from checkpoint: %s\n",
                __func__, input_adapters.front().path.c_str());
    } else if (input_adapter_cli) {
        LOG_INF("%s: preparing %zu existing LoRA adapter(s) (optimizer state starts fresh)\n",
                __func__, input_adapters.size());
        for (size_t i = 0; i < input_adapters.size(); ++i) {
            LOG_INF("%s: input adapter %zu: %s (scale %.6g)\n",
                    __func__, i + 1, input_adapters[i].path.c_str(), input_adapters[i].scale);
        }
    }

    common_init();
    llama_backend_init();
    llama_backend_scope backend_scope;
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("%s: failed to load model/context\n", __func__);
        return 1;
    }

    model->prec_policy.prec_src1.clear();
    model->prec_policy.compute_type = qparams.compute_precision;
    LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    if (arch.empty()) {
        char description[256] = {};
        llama_model_desc(model, description, sizeof(description));
        arch = std::string(description);
        arch = arch.substr(0, arch.find_first_of(" /"));
    }

    {
        remove_file_scope temporary_adapter_file;
        temporary_adapter_file.path = unique_init_adapter_path(qparams.output_dir);
        if (temporary_adapter_file.path.empty()) {
            return 1;
        }
        std::vector<std::pair<std::string, ggml_tensor *>> trainable_model_tensors;
        trainable_model_tensors.reserve(model->tensors_by_name.size());
        size_t n_shared_kv_lora_tensors = 0;
        for (const auto & entry : model->tensors_by_name) {
            if (is_shared_kv_lora_tensor(entry.first, model->hparams)) {
                ++n_shared_kv_lora_tensors;
                continue;
            }
            trainable_model_tensors.push_back(entry);
        }
        if (n_shared_kv_lora_tensors > 0) {
            LOG_INF("%s: excluding %zu attn_k/attn_v LoRA target(s) from Shared-KV layers; those projections are unused\n",
                    __func__, n_shared_kv_lora_tensors);
        }

        const std::vector<std::string> targets = resolve_lora_targets(
            qparams, trainable_model_tensors, llama_model_n_layer(model));
        if (targets.empty()) {
            LOG_ERR("%s: no supported default LoRA targets are present in the model\n", __func__);
            return 1;
        }
        if (!qparams.lora_targets_specified) {
            std::ostringstream target_list;
            for (size_t i = 0; i < targets.size(); ++i) {
                if (i > 0) target_list << ',';
                target_list << targets[i];
            }
            LOG_INF("%s: resolved default LoRA targets: %s\n", __func__, target_list.str().c_str());
        }
        const enum ggml_type lora_type = qlora_type_from_name(qparams.lora_type);
        std::mt19937 rng(42);
        lora_tensors prepared;
        if (adapter_supplied) {
            prepared = transform_lora_tensors(
                input_adapters, arch, model->tensors_by_name, targets, qparams.lora_rank,
                lora_alpha, rng, llama_model_n_layer(model), qparams.freeze_layers, lora_type);
        } else {
            prepared = alloc_lora_tensors(
                trainable_model_tensors, targets, qparams.lora_rank, rng,
                llama_model_n_layer(model), qparams.freeze_layers, lora_type);
        }
        for (auto it = prepared.refs.begin(); it != prepared.refs.end();) {
            if (is_shared_kv_lora_tensor(it->first, model->hparams)) {
                it = prepared.refs.erase(it);
            } else {
                ++it;
            }
        }
        if (prepared.refs.empty()) {
            return 1;
        }
        if (!save_adapter(prepared.refs, temporary_adapter_file.path, arch, lora_alpha, params.model.path)) {
            LOG_ERR("%s: cannot write temporary adapter; aborting before training\n", __func__);
            return 1;
        }

        llama_adapter_lora_ptr initial_lora(
            llama_adapter_lora_init(model, temporary_adapter_file.path.c_str()));
        if (!initial_lora) {
            LOG_ERR("%s: failed to load prepared adapter '%s' into the loaded model\n",
                    __func__, temporary_adapter_file.path.c_str());
            return 1;
        }

        llama_init->lora().emplace_back(std::move(initial_lora));
        common_adapter_lora_info adapter_info = {};
        adapter_info.path = temporary_adapter_file.path;
        adapter_info.scale = 1.0f;
        adapter_info.ptr = llama_init->lora().back().get();
        params.lora_adapters.push_back(adapter_info);
        common_set_adapter_lora(ctx, params.lora_adapters);

        llama_adapter_lora * loaded = adapter_info.ptr;
        if (!loaded) {
            LOG_ERR("%s: prepared adapter was not loaded into the model\n", __func__);
            return 1;
        }
        for (auto & kv : loaded->ab_map) {
            output_refs[kv.first] = { kv.second.a, kv.second.b };
            if (lora_tensor_matches_targets(
                    kv.first, targets, qparams.freeze_layers, llama_model_n_layer(model))) {
                ggml_set_param(kv.second.a);
                ggml_set_param(kv.second.b);
                training_refs[kv.first] = { kv.second.a, kv.second.b };
            }
        }
        if (training_refs.empty()) {
            LOG_ERR("%s: no adapter tensors matched --lora-targets; nothing can be trained\n", __func__);
            return 1;
        }
        LOG_INF("%s: adapter has %zu tensor pairs; training %zu and keeping %zu frozen\n",
                __func__, output_refs.size(), training_refs.size(), output_refs.size() - training_refs.size());
        temporary_adapter_file.remove_now();
    }

    if (!train_adapter(qparams, params, model, ctx, output_refs, arch, lora_alpha, resume)) {
        return 1;
    }
    return 0;
}
