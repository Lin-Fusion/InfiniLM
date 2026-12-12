#include "gemma4_attention.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/copy.h>
#include <base/fill.h>
#include <base/gemm.h>
#include <base/rms_norm.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

std::shared_ptr<infinilm::layers::linear::BaseLinear> make_kv_projection(
    infinilm::runtime::Runtime &runtime,
    size_t in_features,
    size_t kv_heads_total,
    size_t head_dim,
    bool bias,
    infinilm::runtime::DataType dtype,
    const engine::distributed::RankInfo &rank_info) {
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const size_t out_features = kv_heads_total * head_dim;
    if (tp_size > 1 && kv_heads_total >= tp_size) {
        return std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, in_features, out_features, bias, dtype, rank_info.tp_rank, rank_info.tp_size);
    }
    // When kv_heads_total == 1 (or < tp_size), keep full KV projection replicated on every rank.
    return std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
        runtime, in_features, out_features, bias, dtype);
}

void copy_kv_slice_into_cache(infinilm::runtime::Runtime &runtime,
                              const infinilm::runtime::Tensor &src_bhsd,
                              infinilm::runtime::Tensor &kv_cache,
                              size_t kv_slot,
                              size_t batch_size,
                              size_t past_len,
                              size_t seq_len) {
    auto contiguous_src = src_bhsd->contiguous(runtime);
    auto dst_slice = kv_cache->narrow({{0, kv_slot, 1}, {1, 0, batch_size}, {3, past_len, seq_len}})->squeeze(0);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Copy::DefaultConfig(runtime.device().type()),
        contiguous_src,
        false,
        dst_slice);
}

infinilm::runtime::Tensor repeat_kv_heads(infinilm::runtime::Runtime &runtime,
                                          const infinilm::runtime::Tensor &kv_bhsd,
                                          size_t batch_size,
                                          size_t num_kv_heads,
                                          size_t n_rep,
                                          size_t kv_len,
                                          size_t head_dim) {
    if (n_rep == 1) {
        return kv_bhsd->contiguous(runtime)->view({batch_size * num_kv_heads, kv_len, head_dim});
    }
    auto expanded = infinilm::runtime::Tensor::empty(
        runtime, {batch_size, num_kv_heads, n_rep, kv_len, head_dim}, kv_bhsd->dtype());
    auto unsqueezed = kv_bhsd->unsqueeze(2);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Copy::DefaultConfig(runtime.device().type()),
        unsqueezed,
        false,
        expanded);
    return expanded->view({batch_size * num_kv_heads * n_rep, kv_len, head_dim});
}

void apply_sliding_causal_mask(infinilm::runtime::Runtime &runtime,
                               infinilm::runtime::Tensor &scores,
                               size_t seq_len,
                               size_t kv_len,
                               size_t past_len,
                               size_t kv_start,
                               bool is_sliding,
                               int64_t sliding_window, const std::vector<size_t> *ranges) {
    const auto device_type = runtime.device().type();
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    const int64_t d_causal = static_cast<int64_t>(past_len) - static_cast<int64_t>(kv_start);
    const double neg_inf = -std::numeric_limits<double>::infinity();

    // Transformers create_masks_for_vision_model keeps full attention causal.
    if (!ranges) {
        infinilm::execution::submit<infini::ops::Tril>(
            runtime, policy, infini::ops::Tril::DefaultConfig(device_type), scores, d_causal, scores);
    }

    auto mask = infinilm::runtime::Tensor::empty(runtime, {1, seq_len, kv_len}, scores->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, policy, infini::ops::Fill::DefaultConfig(device_type), mask, neg_inf, mask);
    infinilm::execution::submit<infini::ops::Triu>(
        runtime, policy, infini::ops::Triu::DefaultConfig(device_type), mask, d_causal + 1, mask);
    if (ranges) {
        // Clear each same-image block before intersecting with the window below.
        for (size_t i = 0; i < ranges->size(); i += 2) {
            const size_t start = ranges->at(i);
            const size_t length = ranges->at(i + 1) - start;
            auto block = mask->narrow({{1, start, length}, {2, past_len - kv_start + start, length}});
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, policy, infini::ops::Fill::DefaultConfig(device_type), block, 0.0, block);
        }
    }
    infinilm::execution::submit<infini::ops::Add>(
        runtime, policy, infini::ops::Add::DefaultConfig(device_type), scores, mask, scores);

    if (is_sliding && sliding_window > 0) {
        const int64_t d_window_min = d_causal - sliding_window + 1;
        const int64_t min_diag = 1 - static_cast<int64_t>(seq_len);
        if (d_window_min > min_diag) {
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, policy, infini::ops::Triu::DefaultConfig(device_type), scores, d_window_min, scores);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, policy, infini::ops::Fill::DefaultConfig(device_type), mask, neg_inf, mask);
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, policy, infini::ops::Tril::DefaultConfig(device_type), mask, d_window_min - 1, mask);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, policy, infini::ops::Add::DefaultConfig(device_type), scores, mask, scores);
        }
    }
}

infinilm::runtime::Tensor normalize_position_ids(infinilm::runtime::Runtime &runtime,
                                                 const infinilm::runtime::Tensor &positions,
                                                 size_t batch_size,
                                                 size_t seq_len) {
    const auto &pos_shape = positions->shape();
    if (pos_shape.size() == 2) {
        if (pos_shape[0] != batch_size || pos_shape[1] != seq_len) {
            throw std::invalid_argument("Gemma4TextAttention: position_ids [B, S] mismatch");
        }
        return positions->contiguous(runtime);
    }
    if (pos_shape.size() == 1) {
        if (batch_size != 1 || pos_shape[0] != seq_len) {
            throw std::invalid_argument("Gemma4TextAttention: 1D position_ids requires batch_size == 1");
        }
        return positions->contiguous(runtime)->view({1, seq_len});
    }
    throw std::invalid_argument("Gemma4TextAttention: unsupported position_ids rank");
}

} // namespace

Gemma4ScaleFreeRMSNorm::Gemma4ScaleFreeRMSNorm(infinilm::runtime::Runtime &runtime,
                                               size_t normalized_shape,
                                               double eps,
                                               infinilm::runtime::DataType dtype)
    : normalized_shape_(normalized_shape), eps_(eps) {
    ones_weight_ = infinilm::runtime::Tensor::empty(runtime, {normalized_shape}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        ones_weight_,
        1.0,
        ones_weight_);
}

infinilm::runtime::Tensor Gemma4ScaleFreeRMSNorm::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) const {
    auto contiguous_in = input->contiguous(runtime);
    const auto &shape = contiguous_in->shape();
    if (shape.empty() || shape.back() != normalized_shape_) {
        throw std::invalid_argument("Gemma4ScaleFreeRMSNorm: last dimension mismatch");
    }
    const size_t outer = contiguous_in->numel() / normalized_shape_;
    auto in_2d = contiguous_in->view({outer, normalized_shape_});
    auto out_2d = infinilm::runtime::Tensor::empty(runtime, {outer, normalized_shape_}, contiguous_in->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        in_2d,
        ones_weight_,
        static_cast<float>(eps_),
        out_2d);
    return out_2d->view(shape);
}

Gemma4TextAttention::Gemma4TextAttention(infinilm::runtime::Runtime &runtime,
                                         const Gemma4ParsedConfig &parsed_config,
                                         size_t layer_idx,
                                         const engine::distributed::RankInfo &rank_info,
                                         backends::AttentionBackend attention_backend,
                                         std::shared_ptr<Gemma4RotaryEmbedding> rotary_emb)
    : spec_(parsed_config.layers.at(layer_idx)),
      attention_backend_(attention_backend),
      hidden_size_(parsed_config.hidden_size),
      head_dim_(spec_.head_dim),
      construction_owner_(&runtime),
      rotary_emb_(std::move(rotary_emb)) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Gemma4TextAttention construction requires eager Runtime");
    }
    if (!rotary_emb_) {
        throw std::invalid_argument("Gemma4TextAttention requires non-null rotary embedding");
    }
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    if (parsed_config.num_attention_heads % tp_size != 0) {
        throw std::invalid_argument("Gemma4TextAttention: num_attention_heads must divide tp_size");
    }
    if (spec_.num_kv_heads >= tp_size && spec_.num_kv_heads % tp_size != 0) {
        throw std::invalid_argument("Gemma4TextAttention: num_kv_heads must divide tp_size");
    }
    num_heads_ = parsed_config.num_attention_heads / tp_size;
    num_kv_heads_ = spec_.num_kv_heads >= tp_size ? (spec_.num_kv_heads / tp_size) : spec_.num_kv_heads;
    if (num_heads_ % num_kv_heads_ != 0) {
        throw std::invalid_argument("Gemma4TextAttention: local num_heads must divide num_kv_heads");
    }

    const auto dtype = rotary_emb_->dtype();
    const bool bias = parsed_config.attention_bias;
    const size_t total_q_dim = parsed_config.num_attention_heads * head_dim_;

    q_proj_ = this->bind_child(
        "q_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, hidden_size_, total_q_dim, bias, dtype, rank_info.tp_rank, rank_info.tp_size));
    q_norm_ = this->bind_child(
        "q_norm",
        std::make_shared<infinilm::layers::RMSNorm>(
            runtime, head_dim_, parsed_config.rms_norm_eps, dtype));

    if (!spec_.is_kv_shared()) {
        k_proj_ = this->bind_child(
            "k_proj",
            make_kv_projection(runtime, hidden_size_, spec_.num_kv_heads, head_dim_, bias, dtype, rank_info));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, head_dim_, parsed_config.rms_norm_eps, dtype));
        if (!spec_.use_k_eq_v) {
            v_proj_ = this->bind_child(
                "v_proj",
                make_kv_projection(runtime, hidden_size_, spec_.num_kv_heads, head_dim_, bias, dtype, rank_info));
        }
        v_norm_ = std::make_shared<Gemma4ScaleFreeRMSNorm>(runtime, head_dim_, parsed_config.rms_norm_eps, dtype);
    }

    o_proj_ = this->bind_child(
        "o_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, total_q_dim, hidden_size_, bias, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4TextAttention::reshape_and_norm_heads_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &proj_out,
    size_t batch_size,
    size_t seq_len,
    size_t num_heads,
    const infinilm::layers::RMSNorm &norm) const {
    auto in_3d = proj_out->view({batch_size * seq_len, num_heads, head_dim_});
    auto normed = norm.forward(runtime, in_3d);
    return normed->view({batch_size, seq_len, num_heads, head_dim_});
}

infinilm::runtime::Tensor Gemma4TextAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (&runtime != construction_owner_) {
        throw std::invalid_argument("Gemma4TextAttention forward Runtime differs from construction owner");
    }
    if (attention_backend_ != backends::AttentionBackend::STATIC_ATTN) {
        throw std::runtime_error("Gemma4TextAttention: only STATIC_ATTN backend is currently supported");
    }
    return forward_static_(positions, hidden_states, forward_context, visual_token_ranges);
}

infinilm::runtime::Tensor Gemma4TextAttention::forward_static_(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context, const std::vector<size_t> *visual_token_ranges) const {
    auto &runtime = forward_context.require_runtime();
    if (hidden_states->ndim() != 3 || hidden_states->size(2) != hidden_size_) {
        throw std::invalid_argument("Gemma4TextAttention expects [batch, seq_len, hidden_size]");
    }
    if (forward_context.kv_cache_vec.empty()) {
        throw std::runtime_error("Gemma4TextAttention: ForwardContext kv_cache_vec is empty");
    }

    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    auto hidden_mut = hidden_states;
    auto pos_ids = normalize_position_ids(runtime, positions, batch_size, seq_len);

    auto q = reshape_and_norm_heads_(
        runtime, q_proj_->forward(runtime, hidden_mut), batch_size, seq_len, num_heads_, *q_norm_);
    q = rotary_emb_->rotate_text(runtime, q, pos_ids);

    const size_t kv_layer_idx = spec_.is_kv_shared() ? spec_.kv_source_layer_idx : spec_.layer_idx;
    if (kv_layer_idx >= forward_context.kv_cache_vec.size()) {
        throw std::out_of_range("Gemma4TextAttention: KV source layer index out of range");
    }
    auto &kv_cache = forward_context.kv_cache_vec.at(kv_layer_idx);
    if (!kv_cache) {
        throw std::runtime_error("Gemma4TextAttention: target KV cache tensor is null");
    }

    const auto &meta = forward_context.attn_metadata;
    const size_t past_len = meta.first_past_sequence_length.value_or(0);
    const size_t total_len = meta.first_total_sequence_length.value_or(past_len + seq_len);
    // Shared layers may see only the final query of a multi-token prefill.
    const bool last_query = spec_.is_kv_shared() && seq_len == 1 && total_len > past_len;
    if (!last_query && total_len != past_len + seq_len) {
        throw std::invalid_argument("Gemma4TextAttention: total_len != past_len + seq_len");
    }
    if (total_len > kv_cache->size(3)) {
        throw std::out_of_range("Gemma4TextAttention: sequence length exceeds allocated static KV cache");
    }

    if (!spec_.is_kv_shared()) {
        auto k_raw = k_proj_->forward(runtime, hidden_mut);
        auto v_raw = spec_.use_k_eq_v ? k_raw : v_proj_->forward(runtime, hidden_mut);

        auto k = reshape_and_norm_heads_(runtime, k_raw, batch_size, seq_len, num_kv_heads_, *k_norm_);
        k = rotary_emb_->rotate_text(runtime, k, pos_ids);
        auto k_bhsd = k->permute({0, 2, 1, 3});

        auto v_3d = v_raw->view({batch_size * seq_len, num_kv_heads_, head_dim_});
        auto v = v_norm_->forward(runtime, v_3d)->view({batch_size, seq_len, num_kv_heads_, head_dim_});
        auto v_bhsd = v->permute({0, 2, 1, 3});

        copy_kv_slice_into_cache(runtime, k_bhsd, kv_cache, 0, batch_size, past_len, seq_len);
        copy_kv_slice_into_cache(runtime, v_bhsd, kv_cache, 1, batch_size, past_len, seq_len);
    }

    // A cropped query uses the same window as decode at the last position.
    const size_t query_start = total_len - seq_len;
    size_t kv_start = 0;
    if (spec_.is_sliding && spec_.sliding_window > 0 && (query_start + 1) > static_cast<size_t>(spec_.sliding_window)) {
        kv_start = (query_start + 1) - static_cast<size_t>(spec_.sliding_window);
    }
    const size_t kv_len = total_len - kv_start;
    const size_t n_rep = num_heads_ / num_kv_heads_;

    auto k_slice = kv_cache->narrow({{0, 0, 1}, {1, 0, batch_size}, {3, kv_start, kv_len}})
                       ->squeeze(0)
                       ->contiguous(runtime);
    auto v_slice = kv_cache->narrow({{0, 1, 1}, {1, 0, batch_size}, {3, kv_start, kv_len}})
                       ->squeeze(0)
                       ->contiguous(runtime);

    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    const auto device_type = runtime.device().type();
    infinilm::runtime::Tensor attn_out;

    if (seq_len == 1) {
        // Grouped single-token decode avoids KV expansion and masking since all keys in [kv_start, total_len) are valid.
        auto q_grp = q->contiguous(runtime)->view({batch_size * num_kv_heads_, n_rep, head_dim_});
        auto k_t = k_slice->view({batch_size * num_kv_heads_, kv_len, head_dim_})->permute({0, 2, 1});
        auto v_grp = v_slice->view({batch_size * num_kv_heads_, kv_len, head_dim_});

        auto scores = infinilm::runtime::Tensor::empty(
            runtime, {batch_size * num_kv_heads_, n_rep, kv_len}, q->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, policy, infini::ops::Gemm::DefaultConfig(device_type),
            q_grp, k_t, std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f}, std::optional<float>{0.0f},
            std::optional<int>{}, std::optional<int>{}, scores);

        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, policy, infini::ops::Softmax::DefaultConfig(device_type),
            scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);

        auto ctx = infinilm::runtime::Tensor::empty(
            runtime, {batch_size * num_kv_heads_, n_rep, head_dim_}, q->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, policy, infini::ops::Gemm::DefaultConfig(device_type),
            scores, v_grp, std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f}, std::optional<float>{0.0f},
            std::optional<int>{}, std::optional<int>{}, ctx);

        attn_out = ctx->view({batch_size, 1, num_heads_ * head_dim_});
    } else {
        auto q_batched = q->permute({0, 2, 1, 3})
                             ->contiguous(runtime)
                             ->view({batch_size * num_heads_, seq_len, head_dim_});
        auto k_batched = repeat_kv_heads(runtime, k_slice, batch_size, num_kv_heads_, n_rep, kv_len, head_dim_);
        auto v_batched = repeat_kv_heads(runtime, v_slice, batch_size, num_kv_heads_, n_rep, kv_len, head_dim_);
        auto k_t = k_batched->permute({0, 2, 1});

        auto scores = infinilm::runtime::Tensor::empty(
            runtime, {batch_size * num_heads_, seq_len, kv_len}, q->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, policy, infini::ops::Gemm::DefaultConfig(device_type),
            q_batched, k_t, std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f}, std::optional<float>{0.0f},
            std::optional<int>{}, std::optional<int>{}, scores);

        apply_sliding_causal_mask(
            runtime, scores, seq_len, kv_len, query_start, kv_start, spec_.is_sliding, spec_.sliding_window, spec_.is_sliding ? visual_token_ranges : nullptr);

        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, policy, infini::ops::Softmax::DefaultConfig(device_type),
            scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);

        auto ctx = infinilm::runtime::Tensor::empty(
            runtime, {batch_size * num_heads_, seq_len, head_dim_}, q->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, policy, infini::ops::Gemm::DefaultConfig(device_type),
            scores, v_batched, std::optional<infinilm::runtime::Tensor>{},
            std::optional<float>{1.0f}, std::optional<float>{0.0f},
            std::optional<int>{}, std::optional<int>{}, ctx);

        attn_out = ctx->view({batch_size, num_heads_, seq_len, head_dim_})
                       ->permute({0, 2, 1, 3})
                       ->contiguous(runtime)
                       ->view({batch_size, seq_len, num_heads_ * head_dim_});
    }

    return o_proj_->forward(runtime, attn_out);
}

} // namespace infinilm::models::gemma4
