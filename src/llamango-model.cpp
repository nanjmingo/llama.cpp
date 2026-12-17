#include "llamango-model.h"
#include "llama-model.h"
#include "llamango.h"

ggml_prec llamango_prec_policy_resolve(ggml_prec requested, ggml_type weight_type) {
    if (requested == GGML_PREC_Q8 && !ggml_is_quantized(weight_type)) {
        return GGML_PREC_F16;
    }

    return requested;
}

const std::vector<std::pair<std::string, ggml_tensor *>> &
llamango_internal_get_tensor_map(const llama_model * model) {
    return llama_internal_get_tensor_map(model);
}
