#include "gemma4_config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace infinilm::models::gemma4 {
namespace {

const nlohmann::json &resolve_text_json(const nlohmann::json &root) {
    if (root.contains("text_config") && root.at("text_config").is_object()) {
        return root.at("text_config");
    }
    return root;
}

size_t require_positive_size(const nlohmann::json &obj, const char *key) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        throw std::invalid_argument(std::string("Gemma4 config missing required key: ") + key);
    }
    if (!obj.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string("Gemma4 requires an integer for ") + key);
    }
    const int64_t val = obj.at(key).get<int64_t>();
    if (val <= 0) {
        throw std::invalid_argument(std::string("Gemma4 config requires positive ") + key);
    }
    return static_cast<size_t>(val);
}

size_t get_nonnegative_size_or(const nlohmann::json &obj, const char *key, size_t default_value) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return default_value;
    }
    if (!obj.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string("Gemma4 requires an integer for ") + key);
    }
    const int64_t val = obj.at(key).get<int64_t>();
    if (val < 0) {
        throw std::invalid_argument(std::string("Gemma4 config requires nonnegative ") + key);
    }
    return static_cast<size_t>(val);
}

bool get_bool_or(const nlohmann::json &obj, const char *key, bool default_value) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return default_value;
    }
    return obj.at(key).get<bool>();
}

double get_double_or(const nlohmann::json &obj, const char *key, double default_value) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return default_value;
    }
    return obj.at(key).get<double>();
}

} // namespace

size_t Gemma4LayerSpec::kv_shards(size_t tp) const {
    if (!tp || !num_kv_heads || (num_kv_heads < tp ? tp % num_kv_heads : num_kv_heads % tp)) {
        throw std::invalid_argument("Gemma4 KV heads and TP size must divide one another at layer " + std::to_string(layer_idx));
    }
    return std::min(tp, num_kv_heads);
}

Gemma4ParsedConfig parse_gemma4_config(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &root = model_config.get_config_json();
    const nlohmann::json &text = resolve_text_json(root);

    Gemma4ParsedConfig cfg;
    if (root.contains("vision_config") && !root.at("vision_config").is_null()) {
        const auto &v = root.at("vision_config");
        const auto &rope = v.at("rope_parameters");
        if (v.value("hidden_activation", std::string("gelu_pytorch_tanh")) != "gelu_pytorch_tanh"
            || v.value("attention_bias", false)
            || (rope.at("rope_type") != "default" && rope.at("rope_type") != "axial")) {
            throw std::invalid_argument("Unsupported Gemma4 vision activation, attention bias or rope type");
        }
        cfg.vision = Gemma4VisionConfig{
            require_positive_size(v, "hidden_size"), require_positive_size(v, "intermediate_size"),
            require_positive_size(v, "num_hidden_layers"), require_positive_size(v, "num_attention_heads"),
            require_positive_size(v, "num_key_value_heads"), require_positive_size(v, "head_dim"),
            require_positive_size(v, "patch_size"), require_positive_size(v, "pooling_kernel_size"),
            require_positive_size(v, "position_embedding_size"), v.at("rms_norm_eps").get<double>(),
            rope.at("rope_theta").get<double>(), v.at("use_clipped_linears").get<bool>(),
            v.value("standardize", false)};
        if (v.contains("default_output_length")) {
            auto length = require_positive_size(v, "default_output_length");
            if (length > UINT32_MAX) {
                throw std::invalid_argument("Invalid Gemma4 default vision length");
            }
            cfg.vision->default_output_length = static_cast<uint32_t>(length);
        }
        if (cfg.vision->head_dim % 4 || cfg.vision->heads % cfg.vision->kv_heads || cfg.vision->eps <= 0 || cfg.vision->theta <= 0) {
            throw std::invalid_argument("Invalid Gemma4 vision attention dimensions or normalization parameters");
        }
    }
    if (root.value("has_audio", true) && root.contains("audio_config") && !root.at("audio_config").is_null()) {
        const auto &a = root.at("audio_config");
        const auto channels = a.at("subsampling_conv_channels").get<std::vector<int64_t>>();
        if (channels.size() != 2 || channels[0] <= 0 || channels[1] <= 0 || a.at("hidden_act") != "silu") {
            throw std::invalid_argument("Unsupported Gemma4 audio convolution or activation");
        }
        cfg.audio = Gemma4AudioConfig{require_positive_size(a, "hidden_size"), require_positive_size(a, "num_hidden_layers"),
                                      require_positive_size(a, "num_attention_heads"), require_positive_size(a, "output_proj_dims"),
                                      static_cast<size_t>(channels[0]), static_cast<size_t>(channels[1]), require_positive_size(a, "conv_kernel_size"),
                                      require_positive_size(a, "attention_chunk_size"), require_positive_size(a, "attention_context_left") - 1,
                                      get_nonnegative_size_or(a, "attention_context_right", 0), get_nonnegative_size_or(a, "subsampling_conv_kernel_size", 3),
                                      get_nonnegative_size_or(a, "subsampling_conv_stride", 2), a.at("rms_norm_eps"), a.at("attention_logit_cap"),
                                      a.at("attention_invalid_logits_value"), a.at("gradient_clipping"), a.at("residual_weight"), a.at("use_clipped_linears")};
        auto &ac = *cfg.audio;
        if (ac.hidden % ac.heads || ac.hidden % 2 || !ac.stride || !(ac.subsample_kernel % 2) || ac.channel0 / ac.stride / ac.stride == 0 || ac.cap <= 0 || ac.eps <= 0) {
            throw std::invalid_argument("Invalid Gemma4 audio configuration");
        }
    }
    cfg.vocab_size = require_positive_size(text, "vocab_size");
    cfg.hidden_size = require_positive_size(text, "hidden_size");
    cfg.num_hidden_layers = require_positive_size(text, "num_hidden_layers");
    cfg.num_attention_heads = require_positive_size(text, "num_attention_heads");
    cfg.num_key_value_heads = require_positive_size(text, "num_key_value_heads");
    cfg.num_global_key_value_heads = get_nonnegative_size_or(text, "num_global_key_value_heads", 0);
    cfg.head_dim = get_nonnegative_size_or(text, "head_dim", cfg.head_dim);
    cfg.global_head_dim = get_nonnegative_size_or(text, "global_head_dim", cfg.global_head_dim);
    cfg.intermediate_size = require_positive_size(text, "intermediate_size");
    cfg.rms_norm_eps = get_double_or(text, "rms_norm_eps", 1e-6);
    if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0) {
        throw std::invalid_argument("Gemma4 rms_norm_eps must be finite and positive");
    }
    cfg.max_position_embeddings = get_nonnegative_size_or(text, "max_position_embeddings", 131072);
    if (cfg.max_position_embeddings == 0) {
        throw std::invalid_argument("Gemma4 max_position_embeddings must be positive");
    }
    cfg.sliding_window = get_nonnegative_size_or(text, "sliding_window", cfg.sliding_window);
    if (cfg.sliding_window <= 0) {
        throw std::invalid_argument("Gemma4 sliding_window must be positive");
    }

    cfg.num_kv_shared_layers = get_nonnegative_size_or(text, "num_kv_shared_layers", 0);
    if (cfg.num_kv_shared_layers > cfg.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 num_kv_shared_layers exceeds num_hidden_layers");
    }
    cfg.first_kv_shared_layer_idx = cfg.num_hidden_layers - cfg.num_kv_shared_layers;
    cfg.use_double_wide_mlp = get_bool_or(text, "use_double_wide_mlp", false);
    if (text.contains("hidden_activation") && text.at("hidden_activation") != "gelu_pytorch_tanh") {
        throw std::invalid_argument("Gemma4 FFN and PLE require hidden_activation=gelu_pytorch_tanh");
    }
    if (text.contains("use_bidirectional_attention") && !text.at("use_bidirectional_attention").is_null()) {
        if (text.at("use_bidirectional_attention") != "vision") {
            throw std::invalid_argument("Gemma4 use_bidirectional_attention must be null or vision");
        }
        cfg.vision_bidirectional = true;
    }
    cfg.attention_k_eq_v = get_bool_or(text, "attention_k_eq_v", false);
    cfg.attention_bias = get_bool_or(text, "attention_bias", false);
    cfg.hidden_size_per_layer_input = get_nonnegative_size_or(text, "hidden_size_per_layer_input", cfg.hidden_size_per_layer_input);
    cfg.vocab_size_per_layer_input = get_nonnegative_size_or(text, "vocab_size_per_layer_input", cfg.vocab_size_per_layer_input);
    if (cfg.hidden_size_per_layer_input > 0 && cfg.vocab_size_per_layer_input == 0) {
        throw std::invalid_argument("Gemma4 vocab_size_per_layer_input must be positive when PLE is enabled");
    }

    if (text.contains("final_logit_softcapping") && !text.at("final_logit_softcapping").is_null()) {
        const double cap = text.at("final_logit_softcapping").get<double>();
        if (!std::isfinite(cap) || cap <= 0.0) {
            throw std::invalid_argument("Gemma4 final_logit_softcapping must be finite and positive");
        }
        cfg.final_logit_softcapping = cap;
    }

    if (text.contains("tie_word_embeddings") && !text.at("tie_word_embeddings").is_null()) {
        cfg.tie_word_embeddings = text.at("tie_word_embeddings").get<bool>();
    } else if (root.contains("tie_word_embeddings") && !root.at("tie_word_embeddings").is_null()) {
        cfg.tie_word_embeddings = root.at("tie_word_embeddings").get<bool>();
    }
    if (text.contains("enable_moe_block") && !text.at("enable_moe_block").is_boolean()) {
        throw std::invalid_argument("Gemma4 enable_moe_block must be boolean");
    }
    cfg.enable_moe_block = get_bool_or(text, "enable_moe_block", false);

    if (cfg.enable_moe_block) {
        cfg.num_experts = require_positive_size(text, "num_experts");
        cfg.top_k_experts = require_positive_size(text, "top_k_experts");
        cfg.moe_intermediate_size = require_positive_size(text, "moe_intermediate_size");
        if (cfg.top_k_experts > cfg.num_experts || cfg.num_experts > std::numeric_limits<int32_t>::max()
            || cfg.moe_intermediate_size > std::numeric_limits<size_t>::max() / 2 / cfg.hidden_size / cfg.num_experts) {
            throw std::invalid_argument("Invalid Gemma4 expert dimensions or top-k");
        }
    }

    if (text.contains("rope_parameters") && !text.at("rope_parameters").is_null()) {
        const auto &rope = text.at("rope_parameters");
        if (!rope.is_object()) {
            throw std::invalid_argument("Gemma4 rope_parameters must be an object");
        }
        if (rope.contains("sliding_attention")) {
            const auto &s = rope.at("sliding_attention");
            if (!s.is_object() || (s.contains("rope_type") && s.at("rope_type") != "default")) {
                throw std::invalid_argument("Gemma4 sliding_attention requires rope_type=default");
            }
            cfg.sliding_rope_theta = get_double_or(s, "rope_theta", cfg.sliding_rope_theta);
        }
        if (rope.contains("full_attention")) {
            const auto &f = rope.at("full_attention");
            if (!f.is_object() || (f.contains("rope_type") && f.at("rope_type") != "proportional")) {
                throw std::invalid_argument("Gemma4 full_attention requires rope_type=proportional");
            }
            cfg.full_rope_theta = get_double_or(f, "rope_theta", cfg.full_rope_theta);
            cfg.full_partial_rotary_factor = get_double_or(f, "partial_rotary_factor", cfg.full_partial_rotary_factor);
        }
    }
    if (!std::isfinite(cfg.sliding_rope_theta) || cfg.sliding_rope_theta <= 0.0
        || !std::isfinite(cfg.full_rope_theta) || cfg.full_rope_theta <= 0.0
        || !std::isfinite(cfg.full_partial_rotary_factor)
        || cfg.full_partial_rotary_factor <= 0.0 || cfg.full_partial_rotary_factor > 1.0) {
        throw std::invalid_argument("Gemma4 RoPE parameters are invalid");
    }

    if (!text.contains("layer_types") || !text.at("layer_types").is_array()) {
        throw std::invalid_argument("Gemma4 config requires layer_types array");
    }
    const auto layer_types = text.at("layer_types").get<std::vector<std::string>>();
    if (layer_types.size() != cfg.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 layer_types length must match num_hidden_layers");
    }

    // Transformers serializes only the overridden layers, keyed by decimal index.
    const auto overrides = text.value("per_layer_config", nlohmann::json{});
    if (!overrides.is_null() && !overrides.is_object()) {
        throw std::invalid_argument("Gemma4 per_layer_config must be an object");
    }
    size_t matched = 0;
    std::unordered_map<std::string, size_t> last_unshared_by_type;
    cfg.layers.resize(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto &lt = layer_types[i];
        if (lt != "sliding_attention" && lt != "full_attention") {
            throw std::invalid_argument("Gemma4 unsupported layer_type: " + lt);
        }
        Gemma4LayerSpec spec;
        spec.layer_idx = i;
        spec.is_sliding = lt == "sliding_attention";
        spec.head_dim = spec.is_sliding ? cfg.head_dim : cfg.global_head_dim;
        spec.use_k_eq_v = cfg.attention_k_eq_v && !spec.is_sliding;
        spec.num_kv_heads = spec.use_k_eq_v && cfg.num_global_key_value_heads
                              ? cfg.num_global_key_value_heads
                              : cfg.num_key_value_heads;
        if (const auto layer = overrides.find(std::to_string(i)); layer != overrides.end()) {
            ++matched;
            if (!layer->is_object()) {
                throw std::invalid_argument("Gemma4 per_layer_config entries must be objects");
            }
            for (auto field = layer->begin(); field != layer->end(); ++field) {
                if (field.key() == "head_dim") {
                    spec.head_dim = require_positive_size(*layer, "head_dim");
                } else if (field.key() == "num_key_value_heads") {
                    spec.num_kv_heads = require_positive_size(*layer, "num_key_value_heads");
                } else {
                    throw std::invalid_argument("Unsupported Gemma4 layer override: " + field.key());
                }
            }
        }
        if (!spec.head_dim || spec.head_dim % 2 || !spec.num_kv_heads || cfg.num_attention_heads % spec.num_kv_heads) {
            throw std::invalid_argument("Invalid Gemma4 attention dimensions at layer " + std::to_string(i));
        }
        spec.sliding_window = spec.is_sliding ? cfg.sliding_window : -1;

        if (i >= cfg.first_kv_shared_layer_idx) {
            auto it = last_unshared_by_type.find(lt);
            if (it == last_unshared_by_type.end()) {
                throw std::invalid_argument("Gemma4 KV-shared layer has no preceding unshared producer of type " + lt);
            }
            spec.kv_source_layer_idx = it->second;
            const auto &source = cfg.layers[it->second];
            if (source.head_dim != spec.head_dim || source.num_kv_heads != spec.num_kv_heads) {
                throw std::invalid_argument("Gemma4 shared KV geometry differs from its producer");
            }
        } else {
            last_unshared_by_type[lt] = i;
            spec.kv_source_layer_idx = i;
        }

        spec.intermediate_size = (cfg.use_double_wide_mlp && spec.is_kv_shared())
                                   ? cfg.intermediate_size * 2
                                   : cfg.intermediate_size;
        cfg.layers[i] = std::move(spec);
    }

    if (matched != overrides.size()) {
        throw std::invalid_argument("Invalid Gemma4 per_layer_config layer index");
    }
    return cfg;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 configuration is required");
    }
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4") {
        throw std::runtime_error("infinilm::models::gemma4::create_gemma4_model_config: model_type is not gemma4");
    }

    nlohmann::json &root = model_config->get_config_json();
    if (root.contains("text_config") && root.at("text_config").is_object()) {
        const nlohmann::json &text = root.at("text_config");
        for (auto it = text.begin(); it != text.end(); ++it) {
            if (!root.contains(it.key())) {
                root[it.key()] = it.value();
            }
        }
    }
    if (!root.contains("dtype") && root.contains("torch_dtype")) {
        root["dtype"] = root["torch_dtype"];
    }
    if (!root.contains("torch_dtype") && root.contains("dtype")) {
        root["torch_dtype"] = root["dtype"];
    }

    (void)parse_gemma4_config(*model_config);
    return model_config;
}

} // namespace infinilm::models::gemma4
