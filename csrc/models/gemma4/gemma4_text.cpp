#include "gemma4_text.hpp"
#include "gemma4_ops.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../parallel/topology.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include <base/add.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::gemma4 {

namespace {

double round_scale_to_dtype(double value, infinilm::runtime::DataType dtype) {
    if (dtype == infinilm::runtime::DataType::kBFloat16) {
        return static_cast<double>(
            ::utils::cast<float>(
                ::utils::cast<::bf16_t>(static_cast<float>(value))));
    }
    return value;
}

infinilm::runtime::Tensor scale_tensor(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &input,
                                       double scalar) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()),
        input,
        round_scale_to_dtype(scalar, input->dtype()),
        out);
    return out;
}

// HF rounds the embedding scale buffer to the model dtype, but the two
// per-layer projection scales are Python scalars applied in opmath precision.
runtime::Tensor scale_per_layer_input(runtime::Runtime &rt, const runtime::Tensor &x, double scalar) {
    auto fp32 = model_ops::cast(rt, x, runtime::DataType::kFloat32);
    return model_ops::cast(rt, model_ops::multiply(rt, fp32, scalar), x->dtype());
}

infinilm::runtime::Tensor add_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()),
        a,
        b,
        out);
    return out;
}

infinilm::runtime::Tensor gelu_tanh(infinilm::runtime::Runtime &runtime,
                                    const infinilm::runtime::Tensor &input) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        input,
        std::string("tanh"),
        out);
    return out;
}

infinilm::runtime::Tensor mul_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a,
        b,
        out);
    return out;
}

} // namespace

Gemma4TextMLP::Gemma4TextMLP(infinilm::runtime::Runtime &runtime,
                             size_t hidden_size,
                             size_t intermediate_size,
                             infinilm::runtime::DataType dtype,
                             const engine::distributed::RankInfo &rank_info) {
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    if (intermediate_size % tp_size != 0) {
        throw std::invalid_argument("Gemma4TextMLP: intermediate_size must divide tp_size");
    }
    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, intermediate_size, false, dtype, rank_info.tp_rank, rank_info.tp_size));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, hidden_size, intermediate_size, false, dtype, rank_info.tp_rank, rank_info.tp_size));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, intermediate_size, hidden_size, false, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4TextMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_mut = hidden_states;
    auto gate = gate_proj_->forward(runtime, hidden_mut);
    auto up = up_proj_->forward(runtime, hidden_mut);
    auto gated = mul_tensors(runtime, gelu_tanh(runtime, gate), up);
    return down_proj_->forward(runtime, gated);
}

Gemma4TextDecoderLayer::Gemma4TextDecoderLayer(infinilm::runtime::Runtime &runtime,
                                               const Gemma4ParsedConfig &parsed_config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend attention_backend,
                                               std::shared_ptr<Gemma4RotaryEmbedding> rotary_emb,
                                               infinilm::runtime::DataType dtype)
    : layer_idx_(layer_idx),
      has_ple_(parsed_config.hidden_size_per_layer_input > 0) {
    const size_t hidden = parsed_config.hidden_size;
    const double eps = parsed_config.rms_norm_eps;
    const auto &spec = parsed_config.layers.at(layer_idx);

    input_layernorm_ = this->bind_child(
        "input_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));

    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4TextAttention>(
            runtime, parsed_config, layer_idx, rank_info, attention_backend, std::move(rotary_emb)));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4TextMLP>(runtime, hidden, spec.intermediate_size, dtype, rank_info));
    if (parsed_config.enable_moe_block) {
        moe_ = bind_child("moe", std::make_shared<Gemma4MoE>(runtime, parsed_config, rank_info, dtype));
    }

    if (has_ple_) {
        const size_t ple_dim = parsed_config.hidden_size_per_layer_input;
        per_layer_input_gate_ = this->bind_child(
            "per_layer_input_gate",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, ple_dim, false, dtype));
        per_layer_projection_ = this->bind_child(
            "per_layer_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, ple_dim, hidden, false, dtype));
        post_per_layer_input_norm_ = this->bind_child(
            "post_per_layer_input_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
    }

    layer_scalar_ = this->bind_weight("layer_scalar", infinilm::weights::Weight(runtime, {1}, dtype));
    infinilm::execution::submit<infini::ops::Fill>(
        runtime,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        layer_scalar_,
        1.0,
        layer_scalar_);
}

infinilm::runtime::Tensor Gemma4TextDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const std::optional<infinilm::runtime::Tensor> &per_layer_input,
    infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const {
    auto &runtime = forward_context.require_runtime();

    auto residual = hidden_states;
    auto h = model_ops::rms_norm(runtime, *input_layernorm_, hidden_states);
    h = self_attn_->forward(positions, h, forward_context, visual_token_ranges);
    h = model_ops::rms_norm(runtime, *post_attention_layernorm_, h);
    h = add_tensors(runtime, residual, h);

    residual = h;
    auto mlp_in = model_ops::rms_norm(runtime, *pre_feedforward_layernorm_, h);
    auto mlp_out = mlp_->forward(runtime, mlp_in);
    if (moe_) {
        mlp_out = moe_->forward(runtime, residual, mlp_out);
    }
    mlp_out = model_ops::rms_norm(runtime, *post_feedforward_layernorm_, mlp_out);
    h = add_tensors(runtime, residual, mlp_out);

    if (has_ple_) {
        if (!per_layer_input.has_value() || !*per_layer_input) {
            throw std::invalid_argument("Gemma4TextDecoderLayer requires per_layer_input when PLE is enabled");
        }
        residual = h;
        auto residual_mut = h;
        auto gate = per_layer_input_gate_->forward(runtime, residual_mut);
        gate = mul_tensors(runtime, gelu_tanh(runtime, gate), *per_layer_input);
        auto ple_proj = per_layer_projection_->forward(runtime, gate);
        ple_proj = model_ops::rms_norm(runtime, *post_per_layer_input_norm_, ple_proj);
        h = add_tensors(runtime, residual, ple_proj);
    }

    return mul_tensors(runtime, h, layer_scalar_);
}

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 const Gemma4ParsedConfig &parsed_config,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend)
    : parsed_config_(parsed_config), dtype_(model_config->get_dtype()) {
    runtime.assertOwnerThread();
    embed_tokens_ = this->bind_child(
        "embed_tokens",
        std::make_shared<infinilm::layers::Embedding>(
            runtime, parsed_config_.vocab_size, parsed_config_.hidden_size, std::nullopt, dtype_));

    if (parsed_config_.hidden_size_per_layer_input > 0) {
        const size_t ple_dim = parsed_config_.hidden_size_per_layer_input;
        const size_t total_ple_dim = parsed_config_.num_hidden_layers * ple_dim;
        embed_tokens_per_layer_ = this->bind_child(
            "embed_tokens_per_layer",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, parsed_config_.vocab_size_per_layer_input, total_ple_dim, std::nullopt, dtype_));
        per_layer_model_projection_ = this->bind_child(
            "per_layer_model_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, parsed_config_.hidden_size, total_ple_dim, false, dtype_));
        per_layer_projection_norm_ = this->bind_child(
            "per_layer_projection_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, ple_dim, parsed_config_.rms_norm_eps, dtype_));
    }

    const parallel::Topology topology(
        static_cast<size_t>(rank_info.tp_size), rank_info.pp_size, rank_info.pp_stage);
    std::tie(local_layer_begin_, local_layer_end_) = topology.layer_range(parsed_config_.num_hidden_layers);
    std::map<std::pair<bool, size_t>, std::shared_ptr<Gemma4RotaryEmbedding>> ropes;
    layers_.reserve(local_layer_end_ - local_layer_begin_);
    for (size_t i = local_layer_begin_; i < local_layer_end_; ++i) {
        const auto &spec = parsed_config_.layers.at(i);
        auto &rope = ropes[{spec.is_sliding, spec.head_dim}];
        if (!rope) {
            rope = std::make_shared<Gemma4RotaryEmbedding>(
                runtime, spec.head_dim, parsed_config_.max_position_embeddings,
                spec.is_sliding ? parsed_config_.sliding_rope_theta : parsed_config_.full_rope_theta,
                spec.is_sliding ? 1.0 : parsed_config_.full_partial_rotary_factor, dtype_);
        }
        layers_.push_back(this->bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4TextDecoderLayer>(
                runtime, parsed_config_, i, rank_info, attention_backend, rope, dtype_)));
    }

    norm_ = this->bind_child(
        "norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, parsed_config_.hidden_size, parsed_config_.rms_norm_eps, dtype_));
}

infinilm::runtime::Tensor Gemma4TextModel::compute_per_layer_inputs_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids,
    const infinilm::runtime::Tensor &inputs_embeds) const {
    const size_t batch_size = input_ids->size(0);
    const size_t seq_len = input_ids->size(1);
    const size_t num_layers = parsed_config_.num_hidden_layers;
    const size_t ple_dim = parsed_config_.hidden_size_per_layer_input;

    auto tok_ple = embed_tokens_per_layer_->forward(runtime, input_ids);
    tok_ple = scale_tensor(runtime, tok_ple, std::sqrt(static_cast<double>(ple_dim)))
                  ->view({batch_size, seq_len, num_layers, ple_dim});

    auto embeds_mut = inputs_embeds;
    auto proj = per_layer_model_projection_->forward(runtime, embeds_mut);
    proj = scale_per_layer_input(runtime, proj, 1.0 / std::sqrt(static_cast<double>(parsed_config_.hidden_size)));
    auto proj_3d = proj->view({batch_size * seq_len, num_layers, ple_dim});
    proj_3d = model_ops::rms_norm(runtime, *per_layer_projection_norm_, proj_3d);
    auto proj_4d = proj_3d->view({batch_size, seq_len, num_layers, ple_dim});

    auto combined = add_tensors(runtime, proj_4d, tok_ple);
    return scale_per_layer_input(runtime, combined, 1.0 / std::sqrt(2.0));
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, infinilm::runtime::Tensor>> &projected_features) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value() || !*input.input_ids) {
        throw std::invalid_argument("Gemma4TextModel requires input_ids");
    }
    if (!input.position_ids.has_value() || !*input.position_ids) {
        throw std::invalid_argument("Gemma4TextModel requires position_ids");
    }

    const auto &input_ids = *input.input_ids;
    auto positions = *input.position_ids;

    auto inputs_embeds = embed_tokens_->forward(runtime, input_ids);
    inputs_embeds = scale_tensor(runtime, inputs_embeds, std::sqrt(static_cast<double>(parsed_config_.hidden_size)));

    size_t previous_end = 0;
    for (const auto &[offset, features] : projected_features) {
        const auto seq_len = inputs_embeds->size(1);
        if (inputs_embeds->size(0) != 1 || features->ndim() != 2
            || features->size(1) != parsed_config_.hidden_size || features->dtype() != inputs_embeds->dtype()
            || offset < previous_end || offset > seq_len || features->size(0) > seq_len - offset) {
            throw std::invalid_argument("Gemma4 media feature shape or token range mismatch");
        }
        auto slots = inputs_embeds->squeeze(0)->narrow({{0, offset, features->size(0)}});
        slots->copy_from(runtime, features);
        previous_end = offset + features->size(0);
    }

    std::optional<infinilm::runtime::Tensor> per_layer_inputs;
    if (parsed_config_.hidden_size_per_layer_input > 0) {
        per_layer_inputs = compute_per_layer_inputs_(runtime, input_ids, inputs_embeds);
    }

    const auto *ranges = parsed_config_.vision_bidirectional && input.pixel_values && !input.pixel_values->empty()
                           ? &input.visual_token_ranges.value()
                           : nullptr;
    auto hidden_states = std::move(inputs_embeds);
    const bool last_only = parsed_config_.num_kv_shared_layers > 0 && !input.sample_all_positions
                        && hidden_states->size(0) == 1 && hidden_states->size(1) > 1
                        && (!input.input_offsets || input.input_offsets.value()->numel() == 2)
                        && forward_context.attn_metadata.first_total_sequence_length.has_value();
    for (const auto &layer : layers_) {
        if (last_only && layer->layer_idx() == parsed_config_.first_kv_shared_layer_idx) {
            // All source layers have written their full K/V. Only the last query
            // and its residual stream contribute to the requested logits.
            const auto last = hidden_states->size(1) - 1;
            hidden_states = hidden_states->narrow({{1, last, 1}})->contiguous(runtime);
            positions = positions->narrow({{positions->ndim() - 1, last, 1}});
            if (per_layer_inputs) {
                per_layer_inputs = (*per_layer_inputs)->narrow({{1, last, 1}});
            }
        }
        std::optional<infinilm::runtime::Tensor> layer_ple;
        if (per_layer_inputs.has_value()) {
            layer_ple = (*per_layer_inputs)
                            ->narrow({{2, layer->layer_idx(), 1}})
                            ->squeeze(2)
                            ->contiguous(runtime);
        }
        hidden_states = layer->forward(positions, hidden_states, layer_ple, forward_context, ranges);
    }

    return model_ops::rms_norm(runtime, *norm_, hidden_states);
}

} // namespace infinilm::models::gemma4
