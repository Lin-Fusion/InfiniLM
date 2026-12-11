#pragma once
#include "runtime/runtime.hpp"

namespace infinilm::models::gemma4 {
// The parity test supplies the callback with LD_PRELOAD. The normal process
// owns no diagnostic buffers and never copies these activations to the host.
#ifdef INFINILM_HAS_METAX_ROPE
extern "C" void infinilm_gemma4_parity_sample(const char *, const void *, size_t, void *) __attribute__((weak));
#endif
inline void sample_media_stage(runtime::Runtime &rt, const char *stage, const runtime::Tensor &values) {
#ifdef INFINILM_HAS_METAX_ROPE
    if (infinilm_gemma4_parity_sample) {
        if (values->dtype() != runtime::DataType::kBFloat16 || !values->is_contiguous()) {
            throw std::runtime_error("Parity sampler expects a contiguous BF16 activation");
        }
        infinilm_gemma4_parity_sample(stage, values->data(), values->numel(), rt.stream());
    }
#endif
}
} // namespace infinilm::models::gemma4
