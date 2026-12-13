#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/dtype.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infinilm::cache {
class CacheConfig;
}

namespace infinilm::engine::distributed {
struct RankInfo;
}

namespace infinilm::runtime {
class Runtime;
class Tensor;
} // namespace infinilm::runtime

namespace infinilm::models::gemma4 {

struct Gemma4LayerSpec {
    size_t layer_idx{0};
    bool is_sliding{true};
    size_t head_dim{256};
    size_t num_kv_heads{1};
    size_t intermediate_size{0};
    int64_t sliding_window{-1};
    size_t kv_source_layer_idx{0};
    bool use_k_eq_v{false};

    // Adjacent TP ranks share a projection shard when heads are replicated.
    size_t kv_shards(size_t tp) const;

    bool is_kv_shared() const noexcept {
        return kv_source_layer_idx != layer_idx;
    }
};

struct Gemma4VisionConfig {
    size_t hidden, intermediate, layers, heads, kv_heads, head_dim, patch, pool, positions;
    double eps, theta;
    bool clipped, standardize;
    uint32_t default_output_length = 0;
};

struct Gemma4AudioConfig {
    size_t hidden, layers, heads, output, channel0, channel1, kernel, chunk, left, right;
    size_t subsample_kernel, stride;
    double eps, cap, invalid, clip, residual;
    bool clipped;
};

struct Gemma4ParsedConfig {
    std::optional<Gemma4AudioConfig> audio;
    std::optional<Gemma4VisionConfig> vision;
    size_t vocab_size{0};
    size_t hidden_size{0};
    size_t num_hidden_layers{0};
    size_t num_attention_heads{0};
    size_t num_key_value_heads{0};
    size_t num_global_key_value_heads{0};
    size_t head_dim{256};
    size_t global_head_dim{512};
    size_t intermediate_size{0};
    double rms_norm_eps{1e-6};
    size_t max_position_embeddings{131072};
    int64_t sliding_window{512};
    size_t num_kv_shared_layers{0};
    bool use_double_wide_mlp{false};
    bool vision_bidirectional{false};
    bool attention_k_eq_v{false};
    bool attention_bias{false};
    size_t hidden_size_per_layer_input{256};
    size_t vocab_size_per_layer_input{262144};
    std::optional<double> final_logit_softcapping;
    bool tie_word_embeddings{true};
    bool enable_moe_block{false};
    size_t num_experts{0};
    size_t top_k_experts{0};
    size_t moe_intermediate_size{0};
    layers::moe::EPConfig ep_config;

    double sliding_rope_theta{10000.0};
    double full_rope_theta{1000000.0};
    double full_partial_rotary_factor{0.25};

    size_t first_kv_shared_layer_idx{0};

    std::vector<Gemma4LayerSpec> layers;
};

Gemma4ParsedConfig parse_gemma4_config(const infinilm::config::ModelConfig &model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::vector<infinilm::runtime::Tensor> gemma4_allocate_kv_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    const Gemma4ParsedConfig &parsed_config,
    infinilm::runtime::DataType kv_cache_dtype,
    const backends::AttentionBackend &attention_backend);

} // namespace infinilm::models::gemma4
