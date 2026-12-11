#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_vision.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../parallel/topology.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

#ifdef INFINILM_HAS_METAX_ROPE
extern "C" int gemma4_audio_positions(void *, size_t, size_t, void *);
#endif
Gemma4AudioEncoder::Gemma4AudioEncoder(runtime::Runtime &rt, const Gemma4AudioConfig &a, runtime::DataType dtype) : cfg_(a) {
    if (rt.device().type() != runtime::Device::Type::kMetax || dtype != runtime::DataType::kBFloat16) {
        throw std::invalid_argument("Gemma4 audio requires MetaX BF16");
    }
    const size_t p = (a.chunk + a.left + a.right) / 2 + 1;
    positions_ = runtime::Tensor::empty_parameter(rt, {p, a.hidden}, dtype);
#ifdef INFINILM_HAS_METAX_ROPE
    if (gemma4_audio_positions(positions_->data(), p, a.hidden, rt.stream())) {
        throw std::runtime_error("Gemma4 audio positions initialization failed");
    }
#else
    throw std::runtime_error("Gemma4 audio position kernel unavailable");
#endif
    auto bind = [&](const std::string &name, const runtime::Shape &shape) { bind_weight(name, weights::Weight(rt, shape, dtype)); };
    size_t in = 1;
    for (size_t i = 0; i < 2; ++i) {
        auto prefix = "subsample_conv_projection.layer" + std::to_string(i) + ".";
        size_t out = i == 0 ? a.channel0 : a.channel1;
        bind(prefix + "conv.weight", {out, in, a.subsample_kernel, a.subsample_kernel});
        bind(prefix + "norm.weight", {out});
        in = out;
    }
    bind("subsample_conv_projection.input_proj_linear.weight", {a.hidden, (a.channel0 / a.stride / a.stride) * a.channel1});
    bind("output_proj.weight", {a.output, a.hidden});
    bind("output_proj.bias", {a.output});
    for (size_t i = 0; i < a.layers; ++i) {
        auto prefix = "layers." + std::to_string(i) + ".";
        auto linear = [&](const std::string &path, size_t in, size_t out) {
            bind(prefix + path + ".linear.weight", {out, in});
            if (a.clipped) {
                for (auto b : {"input_min", "input_max", "output_min", "output_max"}) {
                    bind(prefix + path + "." + b, {});
                }
            }
        };
        for (auto ff : {"feed_forward1.", "feed_forward2."}) {
            std::string f = ff;
            bind(prefix + f + "pre_layer_norm.weight", {a.hidden});
            bind(prefix + f + "post_layer_norm.weight", {a.hidden});
            linear(f + "ffw_layer_1", a.hidden, 4 * a.hidden);
            linear(f + "ffw_layer_2", 4 * a.hidden, a.hidden);
        }
        for (auto norm : {"norm_pre_attn", "norm_post_attn", "norm_out", "lconv1d.pre_layer_norm", "lconv1d.conv_norm"}) {
            bind(prefix + norm + ".weight", {a.hidden});
        }
        for (auto proj : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.post"}) {
            linear(proj, a.hidden, a.hidden);
        }
        bind(prefix + "self_attn.per_dim_scale", {a.hidden / a.heads});
        bind(prefix + "self_attn.relative_k_proj.weight", {a.hidden, a.hidden});
        linear("lconv1d.linear_start", a.hidden, 2 * a.hidden);
        linear("lconv1d.linear_end", a.hidden, a.hidden);
        bind(prefix + "lconv1d.depthwise_conv1d.weight", {a.hidden, 1, a.kernel});
    }
}

Gemma4VisionEncoder::Gemma4VisionEncoder(runtime::Runtime &rt, const Gemma4VisionConfig &v, runtime::DataType dtype)
    : cfg_(v), rope_(rt, v.head_dim / 2, v.positions, v.theta, 1.0, dtype), value_norm_(rt, v.head_dim, v.eps, dtype) {
    auto bind = [&](const std::string &name, const runtime::Shape &shape) {
        bind_weight(name, weights::Weight(rt, shape, dtype));
    };
    bind("patch_embedder.input_proj.weight", {v.hidden, 3 * v.patch * v.patch});
    bind("patch_embedder.position_embedding_table", {2, v.positions, v.hidden});
    if (v.standardize) {
        bind("std_scale", {v.hidden});
        bind("std_bias", {v.hidden});
    }
    for (size_t i = 0; i < v.layers; ++i) {
        auto prefix = "encoder.layers." + std::to_string(i) + ".";
        auto linear = [&](const std::string &name, size_t in, size_t out) {
            auto path = prefix + name + ".";
            bind(path + "linear.weight", {out, in});
            if (v.clipped) {
                for (auto bound : {"input_min", "input_max", "output_min", "output_max"}) {
                    bind(path + bound, {});
                }
            }
        };
        for (auto norm : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            bind(prefix + norm + ".weight", {v.hidden});
        }
        for (auto norm : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}) {
            bind(prefix + norm, {v.head_dim});
        }
        linear("self_attn.q_proj", v.hidden, v.heads * v.head_dim);
        linear("self_attn.k_proj", v.hidden, v.kv_heads * v.head_dim);
        linear("self_attn.v_proj", v.hidden, v.kv_heads * v.head_dim);
        linear("self_attn.o_proj", v.heads * v.head_dim, v.hidden);
        linear("mlp.gate_proj", v.hidden, v.intermediate);
        linear("mlp.up_proj", v.hidden, v.intermediate);
        linear("mlp.down_proj", v.intermediate, v.hidden);
    }
}

Gemma4MediaProjector::Gemma4MediaProjector(runtime::Runtime &rt, size_t in, size_t out, double eps, runtime::DataType dtype)
    : norm_(rt, in, eps, dtype), weight_(bind_weight("embedding_projection.weight", weights::Weight(rt, {out, in}, dtype))) {}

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
