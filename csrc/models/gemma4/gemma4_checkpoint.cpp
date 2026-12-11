#include "gemma4_config.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../parallel/topology.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

std::vector<infinilm::runtime::Tensor> gemma4_allocate_kv_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    const Gemma4ParsedConfig &parsed_config,
    infinilm::runtime::DataType kv_cache_dtype,
    const backends::AttentionBackend &attention_backend) {
    if (cache_config == nullptr) {
        return {};
    }
    cache::validate_backend_cache_config(cache_config, attention_backend);
    cache::validate_cache_runtime(runtime, rank_info);

    const size_t num_hidden_layers = parsed_config.num_hidden_layers;
    const parallel::Topology topology(static_cast<size_t>(rank_info.tp_size), rank_info.pp_size, rank_info.pp_stage);
    const auto [local_layer_begin, local_layer_end] = topology.layer_range(num_hidden_layers);

    std::vector<infinilm::runtime::Tensor> kv_cache_vec(num_hidden_layers);
    try {
        switch (attention_backend) {
        case backends::AttentionBackend::STATIC_ATTN: {
            const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
            if (static_cfg == nullptr) {
                throw std::runtime_error("gemma4_allocate_kv_cache_tensors: invalid static kv cache config type");
            }
            if (static_cfg->max_batch_size() != 1) {
                throw std::invalid_argument("Gemma4 static cache requires one physical row");
            }
            for (size_t layer_idx = local_layer_begin; layer_idx < local_layer_end; ++layer_idx) {
                const auto &spec = parsed_config.layers[layer_idx];
                if (spec.is_kv_shared()) {
                    // KV-shared layers reuse the preceding unshared layer's cache tensor.
                    continue;
                }
                kv_cache_vec[layer_idx] = cache::StaticKVCache::create_layer_kv_cache(
                    runtime,
                    rank_info,
                    spec.head_dim,
                    spec.head_dim,
                    spec.num_kv_heads,
                    spec.num_kv_heads,
                    parsed_config.max_position_embeddings,
                    kv_cache_dtype,
                    *static_cfg);
            }
            break;
        }
        default:
            throw std::runtime_error("gemma4_allocate_kv_cache_tensors: unsupported attention backend");
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
    return kv_cache_vec;
}

} // namespace infinilm::models::gemma4
