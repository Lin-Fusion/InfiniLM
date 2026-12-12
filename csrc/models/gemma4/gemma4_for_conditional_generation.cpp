#include "gemma4_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <base/add.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/mul.h>
#include <base/sigmoid.h>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::gemma4 {

namespace {

std::optional<infinilm::runtime::DataType> resolve_lm_head_output_dtype(
    const infinilm::config::ModelConfig &model_config,
    const infinilm::runtime::Device &device,
    infinilm::runtime::DataType weight_dtype) {
    const auto &json = model_config.get_config_json();
    std::optional<infinilm::runtime::DataType> requested;
    if (json.contains("lm_head_output_dtype")) {
        const auto &val = json.at("lm_head_output_dtype");
        if (!val.is_string() || val.get<std::string>() != "float32") {
            throw std::invalid_argument("lm_head_output_dtype must be 'float32' when present");
        }
        requested = infinilm::runtime::DataType::kFloat32;
    }
    return infinilm::layers::linear::prepare_lm_head_output_dtype(device, weight_dtype, requested);
}

} // namespace

Gemma4Model::Gemma4Model(infinilm::runtime::Runtime &runtime,
                         std::shared_ptr<infinilm::config::ModelConfig> model_config,
                         const Gemma4ParsedConfig &parsed_config,
                         const engine::distributed::RankInfo &rank_info,
                         backends::AttentionBackend attention_backend) {
    if (parsed_config.audio) {
        const auto &a = *parsed_config.audio;
        audio_ = bind_child("audio_tower", std::make_shared<Gemma4AudioEncoder>(runtime, a, model_config->get_dtype()));
        embed_audio_ = bind_child("embed_audio", std::make_shared<Gemma4MediaProjector>(runtime, a.output, parsed_config.hidden_size, a.eps, model_config->get_dtype()));
    }
    if (parsed_config.vision) {
        const auto &v = *parsed_config.vision;
        const auto dtype = model_config->get_dtype();
        vision_ = bind_child("vision_tower", std::make_shared<Gemma4VisionEncoder>(runtime, v, dtype));
        embed_vision_ = bind_child("embed_vision", std::make_shared<Gemma4MediaProjector>(runtime, v.hidden, parsed_config.hidden_size, v.eps, dtype));
    }
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(
            runtime, std::move(model_config), parsed_config, rank_info, attention_backend));
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    const size_t images = input.pixel_values ? input.pixel_values->size() : 0;
    if (!images && input.audio_features.empty()) {
        return language_model_->forward(input, forward_context);
    }
    if (images && (!vision_ || !input.image_position_ids || input.image_position_ids->size() != images || !input.visual_token_ranges || input.visual_token_ranges->size() != 2 * images)) {
        throw std::invalid_argument("Gemma4 vision needs a token range per image");
    }
    std::vector<std::pair<size_t, infinilm::runtime::Tensor>> projected_features;
    auto &rt = forward_context.require_runtime();
    for (size_t i = 0; i < images; ++i) {
        auto features = embed_vision_->forward(rt, vision_->forward(rt, input.pixel_values->at(i), input.image_position_ids->at(i)));
        auto start = input.visual_token_ranges->at(2 * i), end = input.visual_token_ranges->at(2 * i + 1);
        if (end < start || end - start != features->size(0)) {
            throw std::invalid_argument("Gemma4 image placeholder count mismatch");
        }
        projected_features.emplace_back(start, features);
    }
    for (const auto &[start, mel] : input.audio_features) {
        if (!audio_) {
            throw std::invalid_argument("Gemma4 checkpoint has no audio encoder");
        }
        auto features = embed_audio_->forward(rt, audio_->forward(rt, mel));
        projected_features.emplace_back(start, features);
    }
    std::sort(projected_features.begin(), projected_features.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    return language_model_->forward(input, forward_context, projected_features);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    infinilm::models::validate_runtime_construction(model_config, runtime, rank_info);
    if (ep_config.backend != layers::moe::EPBackend::Disabled) {
        throw std::invalid_argument("Gemma4ForConditionalGeneration: expert parallelism not supported yet");
    }
    if (rank_info.pp_size != 1 || rank_info.pp_stage != 0) {
        throw std::invalid_argument("Gemma4ForConditionalGeneration: pipeline parallelism not supported yet");
    }

    int32_t shift_value = -1;
    infinilm::runtime::Tensor shift_host;
    try {
        model_config_ = model_config;
        parsed_config_ = parse_gemma4_config(*model_config_);
        const auto tp = static_cast<size_t>(rank_info.tp_size);
        if (parsed_config_.vision_bidirectional && (tp == 0 || parsed_config_.num_attention_heads % tp || parsed_config_.num_key_value_heads % tp || parsed_config_.num_global_key_value_heads % tp)) {
            throw std::invalid_argument("Gemma4 TP must divide query, local KV and global KV head counts");
        }
        const auto dtype = model_config_->get_dtype();
        const auto head_output_dtype = resolve_lm_head_output_dtype(*model_config_, runtime.device(), dtype);

        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4Model>(runtime, model_config_, parsed_config_, rank_info, attention_backend));
        head_output_dtype_ = head_output_dtype;
        if (!parsed_config_.tie_word_embeddings) {
            lm_head_ = this->bind_child(
                "lm_head",
                std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, parsed_config_.hidden_size, parsed_config_.vocab_size, false, dtype, head_output_dtype));
        }

        shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);

        final_logit_softcapping_ = parsed_config_.final_logit_softcapping;
        if (final_logit_softcapping_.has_value()) {
            const auto logits_dtype = head_output_dtype.value_or(dtype);
            neg_one_ = infinilm::runtime::Tensor::empty(runtime, {1}, logits_dtype);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime,
                infini::ops::Fill::DefaultConfig(runtime.device().type()),
                neg_one_,
                -1.0,
                neg_one_);
        }

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4ForConditionalGeneration::apply_final_logit_softcapping_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &logits) const {
    if (!final_logit_softcapping_.has_value()) {
        return logits;
    }
    const double cap = *final_logit_softcapping_;
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    const auto device_type = runtime.device().type();

    // tanh(x / cap) = 2 * sigmoid(2 * x / cap) - 1; multiply by cap last to keep full BF16 precision.
    auto scaled = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, policy, infini::ops::Mul::DefaultConfig(device_type), logits, 2.0 / cap, scaled);

    auto sig = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, policy, infini::ops::Sigmoid::DefaultConfig(device_type), scaled, sig);

    auto two_sig = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, policy, infini::ops::Mul::DefaultConfig(device_type), sig, 2.0, two_sig);

    auto tanh_val = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, policy, infini::ops::Add::DefaultConfig(device_type), two_sig, neg_one_, tanh_val);

    auto capped = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, policy, infini::ops::Mul::DefaultConfig(device_type), tanh_val, cap, capped);
    return capped;
}

Gemma4ForConditionalGeneration::Output Gemma4ForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);

    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow({{0, 1, num_requests}});
            auto last_token_positions = infinilm::runtime::Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime,
                infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets,
                last_token_shift_,
                last_token_positions);
            auto packed_hidden = hidden_states->view({hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime,
                infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions,
                packed_hidden,
                gathered_hidden);
            lm_head_input = gathered_hidden->view({1, num_requests, hidden_states->size(2)});
        }
    } else if (!input.sample_all_positions && hidden_states->size(1) > 1) {
        lm_head_input = hidden_states->narrow({{1, hidden_states->size(1) - 1, 1}});
    }

    auto logits = lm_head_ ? lm_head_->forward(runtime, lm_head_input)
                           : layers::linear::dense_projection(runtime, lm_head_input, model_->embedding_weight(), std::nullopt, 1.0F, head_output_dtype_);
    logits = apply_final_logit_softcapping_(runtime, logits);
    return {logits, hidden_states};
}

void Gemma4ForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();
    forward_context.kv_cache_vec.clear();
    forward_context.kv_cache_vec = gemma4_allocate_kv_cache_tensors(
        runtime,
        rank,
        cache_config,
        parsed_config_,
        model_config_->get_kv_cache_dtype(),
        attention_backend);
}

} // namespace infinilm::models::gemma4

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);
