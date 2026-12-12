#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_text.hpp"
#include "gemma4_vision.hpp"
#include "runtime/tensor.hpp"
#include <memory>
#include <optional>

namespace infinilm::models::gemma4 {

/**
 * @brief Top-level Gemma 4 container wrapping the language backbone (`model.language_model`).
 */
class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    runtime::Tensor embedding_weight() const { return language_model_->embedding_weight(); }

    Gemma4Model(infinilm::runtime::Runtime &runtime,
                std::shared_ptr<infinilm::config::ModelConfig> model_config,
                const Gemma4ParsedConfig &parsed_config,
                const engine::distributed::RankInfo &rank_info,
                backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<Gemma4AudioEncoder> audio_;
    std::shared_ptr<Gemma4MediaProjector> embed_audio_;
    std::shared_ptr<Gemma4VisionEncoder> vision_;
    std::shared_ptr<Gemma4MediaProjector> embed_vision_;
    std::shared_ptr<Gemma4TextModel> language_model_;
};

/**
 * @brief Gemma 4 causal LM entry point registered for `model_type == "gemma4"`.
 */
class Gemma4ForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4ForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const engine::distributed::RankInfo &rank_info,
                                   backends::AttentionBackend attention_backend,
                                   const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

private:
    infinilm::runtime::Tensor apply_final_logit_softcapping_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &logits) const;

    Gemma4ParsedConfig parsed_config_;
    std::shared_ptr<Gemma4Model> model_;
    std::optional<runtime::DataType> head_output_dtype_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    infinilm::runtime::Tensor last_token_shift_;
    std::optional<double> final_logit_softcapping_;
    infinilm::runtime::Tensor neg_one_;
};

} // namespace infinilm::models::gemma4
