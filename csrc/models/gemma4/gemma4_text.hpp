#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include "runtime/tensor.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace infinilm::models::gemma4 {

/**
 * @brief Gemma 4 text feed-forward network using `gelu_pytorch_tanh`.
 */
class Gemma4TextMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4TextMLP(infinilm::runtime::Runtime &runtime,
                  size_t hidden_size,
                  size_t intermediate_size,
                  infinilm::runtime::DataType dtype,
                  const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

/**
 * @brief Single Gemma 4 text decoder layer with 4 sandwich RMSNorms, optional
 *        per-layer input (PLE) gating/projection branch, and `layer_scalar`.
 */
class Gemma4TextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4TextDecoderLayer(infinilm::runtime::Runtime &runtime,
                           const Gemma4ParsedConfig &parsed_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           std::shared_ptr<Gemma4RotaryEmbedding> rotary_emb,
                           infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        const std::optional<infinilm::runtime::Tensor> &per_layer_input,
        infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const;

    size_t layer_idx() const noexcept { return layer_idx_; }

private:
    size_t layer_idx_{0};
    bool has_ple_{false};

    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    std::shared_ptr<Gemma4TextAttention> self_attn_;
    std::shared_ptr<Gemma4TextMLP> mlp_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;

    infinilm::runtime::Tensor layer_scalar_;
};

/**
 * @brief Gemma 4 text transformer backbone owning token embeddings, optional
 *        per-layer input (PLE) projection, shared sliding/full RoPE tables,
 *        hybrid decoder layers, and final RMSNorm.
 */
class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    runtime::Tensor embedding_weight() const { return embed_tokens_->weight(); }

    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const Gemma4ParsedConfig &parsed_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context,
                                      const std::vector<std::pair<size_t, infinilm::runtime::Tensor>> &projected_features = {}) const;

private:
    infinilm::runtime::Tensor compute_per_layer_inputs_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_ids,
        const infinilm::runtime::Tensor &inputs_embeds) const;

    Gemma4ParsedConfig parsed_config_;
    infinilm::runtime::DataType dtype_;
    size_t local_layer_begin_{0};
    size_t local_layer_end_{0};

    std::shared_ptr<Gemma4RotaryEmbedding> sliding_rope_;
    std::shared_ptr<Gemma4RotaryEmbedding> full_rope_;

    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;

    std::vector<std::shared_ptr<Gemma4TextDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4
