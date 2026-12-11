#include "../../execution/submit.hpp"
#include "gemma4_attention.hpp"
#include "runtime/runtime.hpp"
#include <base/rotary_embedding.h>

namespace infinilm::models::gemma4 {
#ifdef INFINILM_HAS_METAX_ROPE
extern "C" int gemma4_init_bf16_rope(void *, size_t, size_t, size_t, float, void *);
#endif

Gemma4RotaryEmbedding::Gemma4RotaryEmbedding(infinilm::runtime::Runtime &runtime, size_t dim,
                                             size_t max_len, double theta, double fraction,
                                             infinilm::runtime::DataType dtype) {
#ifdef INFINILM_HAS_METAX_ROPE
    if (runtime.device().type() == infinilm::runtime::Device::Type::kMetax
        && dtype == infinilm::runtime::DataType::kBFloat16) {
        table_ = infinilm::runtime::Tensor::empty_parameter(runtime, {max_len, dim}, dtype);
        const auto active = static_cast<size_t>(fraction * (dim / 2));
        if (gemma4_init_bf16_rope(table_->data(), max_len, dim, active, static_cast<float>(theta), runtime.stream()) != 0) {
            throw std::runtime_error("MetaX rotary cache initialization failed");
        }
        return;
    }
#endif
    throw std::invalid_argument("Gemma 4 rotary embedding requires the MetaX BF16 kernel");
}

infinilm::runtime::Tensor Gemma4RotaryEmbedding::forward(infinilm::runtime::Runtime &runtime,
                                                         const infinilm::runtime::Tensor &x,
                                                         const infinilm::runtime::Tensor &positions) const {
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                                              infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
                                                              positions, x, std::optional<infinilm::runtime::Tensor>{}, table_, static_cast<int64_t>(table_->size(1)), true, int64_t{0}, false);
    return x;
}
} // namespace infinilm::models::gemma4
