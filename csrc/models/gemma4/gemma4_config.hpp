#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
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

enum class Gemma4KvSharingMode {
    kNone,
    kStore,
    kReuse,
};

struct Gemma4LayerSpec {
    size_t layer_idx{0};
    std::string layer_type{"sliding_attention"};
    bool is_sliding{true};
    size_t head_dim{256};
    size_t num_kv_heads{1};
    size_t intermediate_size{0};
    int64_t sliding_window{-1};
    Gemma4KvSharingMode kv_sharing_mode{Gemma4KvSharingMode::kNone};
    size_t kv_source_layer_idx{0};
    bool use_k_eq_v{false};

    bool is_kv_shared() const noexcept {
        return kv_sharing_mode == Gemma4KvSharingMode::kReuse;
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
    size_t hidden_size_per_layer_input{0};
    size_t vocab_size_per_layer_input{0};
    std::optional<double> final_logit_softcapping;
    bool tie_word_embeddings{true};
    int64_t pad_token_id{0};
    bool enable_moe_block{false};

    double sliding_rope_theta{10000.0};
    double full_rope_theta{1000000.0};
    double full_partial_rotary_factor{0.25};
    std::string full_rope_type{"proportional"};

    bool has_sliding_layers{false};
    bool has_full_layers{false};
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
