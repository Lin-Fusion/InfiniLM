#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../layers/rotary_embedding/rope_scaling_configs.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "runtime/tensor.hpp"
#include <cstddef>
#include <memory>

namespace infinilm::models::gemma4 {

runtime::Tensor audio_position_table(runtime::Runtime &, size_t positions, size_t dim, runtime::DataType dtype);

class Gemma4RotaryEmbedding {
public:
    Gemma4RotaryEmbedding(infinilm::runtime::Runtime &runtime, size_t head_dim, size_t max_len,
                          double theta, double fraction, infinilm::runtime::DataType dtype);
    runtime::Tensor rotate_text(runtime::Runtime &, const runtime::Tensor &, const runtime::Tensor &) const;
    infinilm::runtime::DataType dtype() const { return table_->dtype(); }
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x,
                                      const infinilm::runtime::Tensor &positions) const;

private:
    infinilm::runtime::Tensor table_;
};

/**
 * @brief Scale-free RMSNorm (`with_scale=False` in Gemma 4) backed by a
 *        constant all-ones device weight tensor.
 */
class Gemma4ScaleFreeRMSNorm {
public:
    Gemma4ScaleFreeRMSNorm(infinilm::runtime::Runtime &runtime,
                           size_t normalized_shape,
                           double eps,
                           infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input) const;

private:
    infinilm::runtime::Tensor ones_weight_;
    size_t normalized_shape_;
    double eps_;
};

/**
 * @brief Gemma 4 text self-attention module supporting hybrid sliding/full
 *        layers, different head dimensions, Q/K/V RMSNorm, unified K=V,
 *        proportional RoPE, and cross-layer KV cache sharing.
 */
class Gemma4TextAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4TextAttention(infinilm::runtime::Runtime &runtime,
                        const Gemma4ParsedConfig &parsed_config,
                        size_t layer_idx,
                        const engine::distributed::RankInfo &rank_info,
                        backends::AttentionBackend attention_backend,
                        std::shared_ptr<Gemma4RotaryEmbedding> rotary_emb);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const;

    const Gemma4LayerSpec &spec() const noexcept { return spec_; }

private:
    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const;

    infinilm::runtime::Tensor reshape_and_norm_heads_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &proj_out,
        size_t batch_size,
        size_t seq_len,
        size_t num_heads,
        const infinilm::layers::RMSNorm &norm) const;

    Gemma4LayerSpec spec_;
    backends::AttentionBackend attention_backend_;
    size_t hidden_size_{0};
    size_t num_heads_{0};
    size_t num_kv_heads_{0};
    size_t head_dim_{0};
    infinilm::runtime::Runtime *construction_owner_{nullptr};

    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::BaseLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::BaseLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;

    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<Gemma4ScaleFreeRMSNorm> v_norm_;
    std::shared_ptr<Gemma4RotaryEmbedding> rotary_emb_;
};

} // namespace infinilm::models::gemma4
