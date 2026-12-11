#include "gemma4_vision.hpp"
#include "../../execution/submit.hpp"
#include "gemma4_media_ops.hpp"
#include "gemma4_media_probe.hpp"
#include <base/add.h>
#include <base/cast.h>
#include <base/clamp.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/gemm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/softmax.h>
#include <base/sum.h>
#include <cmath>

namespace infinilm::models::gemma4 {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
#ifdef INFINILM_HAS_METAX_ROPE
extern "C" int gemma4_patch_coordinates(void *, void *, size_t, size_t, void *);
#endif

using namespace media_ops;
namespace {
Tensor expand_heads(Runtime &rt, const Tensor &values, size_t heads) {
    auto kv = values->size(0);
    if (kv == heads) {
        return values;
    }
    auto result = Tensor::empty(rt, {heads, values->size(1), values->size(2)}, values->dtype());
    for (size_t h = 0; h < heads; ++h) {
        result->narrow({{0, h, 1}})->copy_from(rt, values->narrow({{0, h / (heads / kv), 1}}));
    }
    return result;
}
} // namespace

Tensor Gemma4MediaProjector::forward(Runtime &rt, const Tensor &input) const {
    return gemm(rt, norm_.forward(rt, input), weight_->permute({1, 0}));
}

Tensor Gemma4VisionEncoder::forward(Runtime &rt, const Tensor &grid) const {
    const auto &v = cfg_;
    if (rt.device().type() != runtime::Device::Type::kMetax || grid->device() != rt.device() || grid->ndim() != 3 || grid->size(2) != 3 * v.patch * v.patch || !grid->size(0) || !grid->size(1) || grid->size(0) % v.pool || grid->size(1) % v.pool || grid->size(0) > v.positions || grid->size(1) > v.positions) {
        throw std::invalid_argument("Invalid Gemma4 vision patch grid or device");
    }
    const auto rows = grid->size(0), cols = grid->size(1), count = rows * cols;
    auto weight = [&](const std::string &name) { return local_weights_.at(name).tensor(); };
    const auto patch_weight = weight("patch_embedder.input_proj.weight");
    const auto dtype = patch_weight->dtype();
    auto pixels = cast(rt, grid->view({count, grid->size(2)}), dtype);
    auto half = Tensor::empty(rt, {1}, dtype);
    run<infini::ops::Fill>(rt, half, -0.5, half);
    auto hidden = gemm(rt, multiply(rt, add(rt, pixels, half), 2.0), patch_weight->permute({1, 0}));
    auto x = Tensor::empty(rt, {count}, DataType::kInt64);
    auto y = Tensor::empty(rt, {count}, DataType::kInt64);
#ifdef INFINILM_HAS_METAX_ROPE
    if (gemma4_patch_coordinates(x->data(), y->data(), count, cols, rt.stream())) {
        throw std::runtime_error("Gemma4 patch position initialization failed");
    }
#else
    throw std::runtime_error("Gemma4 vision requires the MetaX device kernels");
#endif
    auto table = weight("patch_embedder.position_embedding_table");
    auto embed = [&](const Tensor &axis, size_t n) {
        auto out = Tensor::empty(rt, {count, v.hidden}, dtype);
        run<infini::ops::Embedding>(rt, axis, table->narrow({{0, n, 1}})->squeeze(0), out);
        return out;
    };
    hidden = add(rt, hidden, add(rt, embed(x, 0), embed(y, 1)));
    sample_media_stage(rt, "vision_patch", hidden);
    for (size_t i = 0; i < v.layers; ++i) {
        auto prefix = "encoder.layers." + std::to_string(i) + ".";
        auto norm = [&](const Tensor &values, const std::string &name) {
            const auto size = values->shape().back();
            auto flat = values->view({values->numel() / size, size});
            auto out = Tensor::empty(rt, flat->shape(), dtype);
            run<infini::ops::RmsNorm>(rt, flat, weight(prefix + name + ".weight"), static_cast<float>(v.eps), out);
            return out->view(values->shape());
        };
        auto linear = [&](Tensor values, const std::string &name) {
            auto path = prefix + name + ".";
            auto clip = [&](Tensor t, const std::string &stage) {
                if (!v.clipped) {
                    return t;
                }
                auto out = Tensor::empty(rt, t->shape(), dtype);
                run<infini::ops::Clamp>(rt, t, std::optional<Tensor>{weight(path + stage + "_min")}, std::optional<Tensor>{weight(path + stage + "_max")}, out);
                return out;
            };
            return clip(gemm(rt, clip(values, "input"), weight(path + "linear.weight")->permute({1, 0})), "output");
        };
        auto attention_input = norm(hidden, "input_layernorm");
        auto qk = [&](const std::string &key, size_t heads) {
            auto projected = linear(attention_input, "self_attn." + key + "_proj")->view({count, heads, v.head_dim});
            auto normalized = norm(projected, "self_attn." + key + "_norm");
            for (size_t axis = 0; axis < 2; ++axis) {
                auto part = normalized->narrow({{2, axis * (v.head_dim / 2), v.head_dim / 2}});
                auto contiguous = part->contiguous(rt);
                rope_.forward(rt, contiguous, axis == 0 ? x : y);
                part->copy_from(rt, contiguous);
            }
            return normalized->permute({1, 0, 2})->contiguous(rt);
        };
        auto q = qk("q", v.heads);
        auto k = expand_heads(rt, qk("k", v.kv_heads), v.heads);
        auto values = linear(attention_input, "self_attn.v_proj")->view({count, v.kv_heads, v.head_dim});
        values = expand_heads(rt, value_norm_.forward(rt, values)->permute({1, 0, 2})->contiguous(rt), v.heads);
        auto scores = gemm(rt, q, k->permute({0, 2, 1}));
        run<infini::ops::Softmax>(rt, scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);
        auto context = gemm(rt, scores, values)->permute({1, 0, 2})->contiguous(rt)->view({count, v.heads * v.head_dim});
        hidden = add(rt, hidden, norm(linear(context, "self_attn.o_proj"), "post_attention_layernorm"));
        auto mlp_input = norm(hidden, "pre_feedforward_layernorm");
        auto gate = linear(mlp_input, "mlp.gate_proj");
        run<infini::ops::Gelu>(rt, gate, std::string("tanh"), gate);
        auto product = multiply(rt, gate, linear(mlp_input, "mlp.up_proj"));
        hidden = add(rt, hidden, norm(linear(product, "mlp.down_proj"), "post_feedforward_layernorm"));
        if (i == 0) {
            sample_media_stage(rt, "vision_block", hidden);
        }
    }
    const auto tokens = count / (v.pool * v.pool);
    if (v.pool > 1) {
        auto blocks = hidden->view({rows / v.pool, v.pool, cols / v.pool, v.pool, v.hidden})
                          ->permute({0, 2, 1, 3, 4})
                          ->contiguous(rt)
                          ->view({tokens, v.pool * v.pool, v.hidden});
        auto scaled = multiply(rt, cast(rt, blocks, DataType::kFloat32), 1.0 / (v.pool * v.pool));
        auto pooled = Tensor::empty(rt, {tokens, v.hidden}, DataType::kFloat32);
        run<infini::ops::Sum>(rt, scaled, std::optional<std::vector<int64_t>>{{1}}, false, std::optional<infini::ops::DataType>{}, pooled);
        hidden = cast(rt, pooled, dtype);
    }
    hidden = multiply(rt, cast(rt, hidden, DataType::kFloat32), std::sqrt(static_cast<double>(v.hidden)));
    if (v.standardize) {
        hidden = multiply(rt, add(rt, hidden, cast(rt, weight("std_bias"), DataType::kFloat32), -1.), cast(rt, weight("std_scale"), DataType::kFloat32));
    }
    hidden = cast(rt, hidden, dtype);
    sample_media_stage(rt, "vision_encoder", hidden);
    return hidden;
}
} // namespace infinilm::models::gemma4
