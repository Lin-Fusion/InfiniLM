#include "gemma4_for_conditional_generation.hpp"
#include "gemma4_ops.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../parallel/topology.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <base/add.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/mul.h>
#include <base/sigmoid.h>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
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
            if (parsed_config.vision_bidirectional
                && (static_cfg->max_cache_len() == 0 || static_cfg->max_cache_len() == std::numeric_limits<runtime::Size>::max())) {
                throw std::invalid_argument("Gemma4 vision attention requires an explicit static max_cache_len");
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
    if (images) {
        const auto &ranges = *input.visual_token_ranges;
        auto encoded = vision_->forward(rt, *input.pixel_values, *input.image_position_ids, ranges);
        auto features = embed_vision_->forward(rt, encoded);
        size_t offset = 0;
        for (size_t i = 0; i < images; ++i) {
            const auto start = ranges[2 * i], length = ranges[2 * i + 1] - start;
            projected_features.emplace_back(start, features->narrow({{0, offset, length}}));
            offset += length;
        }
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
    if (rank_info.pp_size != 1 || rank_info.pp_stage != 0) {
        throw std::invalid_argument("Gemma4ForConditionalGeneration: pipeline parallelism not supported yet");
    }

    int32_t shift_value = -1;
    infinilm::runtime::Tensor shift_host;
    try {
        model_config_ = model_config;
        parsed_config_ = parse_gemma4_config(*model_config_);
        if (ep_config.backend != layers::moe::EPBackend::Disabled) {
            if (!parsed_config_.enable_moe_block || ep_config.backend != layers::moe::EPBackend::LocalAllReduce
                || ep_config.ep_size != static_cast<size_t>(rank_info.tp_size)
                || ep_config.ep_rank != static_cast<size_t>(rank_info.tp_rank)
                || !ep_config.ep_size || parsed_config_.num_experts % ep_config.ep_size
                || (ep_config.ep_size > 1 && !rank_info.comm)) {
                throw std::invalid_argument("Gemma4 requires equally sharded local-allreduce experts on the TP group");
            }
            parsed_config_.ep_config = ep_config;
        }
        if (rank_info.tp_size <= 0 || parsed_config_.num_attention_heads % rank_info.tp_size) {
            throw std::invalid_argument("Gemma4 query heads must be divisible by a positive TP size");
        }
        for (const auto &layer : parsed_config_.layers) {
            layer.kv_shards(rank_info.tp_size);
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
            neg_one_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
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
    // Transformers rounds logits / cap and tanh to the logit dtype separately.
    // Keep the sigmoid-based tanh calculation in FP32 between those boundaries.
    using namespace model_ops;
    const auto dtype = logits->dtype();
    const auto fp32 = infinilm::runtime::DataType::kFloat32;
    auto divided = cast(runtime, multiply(runtime, cast(runtime, logits, fp32), 1.0 / cap), dtype);
    auto twice = multiply(runtime, cast(runtime, divided, fp32), 2.0);
    run<infini::ops::Sigmoid>(runtime, twice, twice);
    auto tanh = add(runtime, multiply(runtime, twice, 2.0), neg_one_);
    return multiply(runtime, cast(runtime, tanh, dtype), cap);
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
