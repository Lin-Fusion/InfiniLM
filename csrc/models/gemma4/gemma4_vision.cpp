#include "gemma4_vision.hpp"
#include "../../execution/submit.hpp"
#include "gemma4_media_ops.hpp"
#include <algorithm>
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
#include <cmath>

namespace infinilm::models::gemma4 {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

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

Tensor Gemma4VisionEncoder::forward(Runtime &rt, const Tensor &grid, const Tensor &positions) const {
    const auto &v = cfg_;
    if (grid->device() != rt.device() || grid->ndim() != 3 || grid->size(2) != 3 * v.patch * v.patch || !grid->size(0) || !grid->size(1) || grid->size(0) % v.pool || grid->size(1) % v.pool || grid->size(0) > v.positions || grid->size(1) > v.positions) {
        throw std::invalid_argument("Invalid Gemma4 vision patch grid or device");
    }
    const auto rows = grid->size(0), cols = grid->size(1), valid = rows * cols;
    // Preserve the processor's padded GEMM shapes. Changing the matrix
    // dimensions can change BF16 accumulation order on the device.
    const auto count = std::max(valid, size_t(v.default_output_length) * v.pool * v.pool);
    auto pad = [&](Tensor input) {
        if (count == valid) {
            return input;
        }
        auto shape = input->shape();
        shape[0] = count;
        auto padded = Tensor::empty(rt, shape, input->dtype());
        run<infini::ops::Fill>(rt, padded, 0., padded);
        padded->narrow({{0, 0, valid}})->copy_from(rt, input);
        return padded;
    };
    auto weight = [&](const std::string &name) { return local_weights_.at(name).tensor(); };
    const auto patch_weight = weight("patch_embedder.input_proj.weight");
    const auto dtype = patch_weight->dtype();
    // The processor supplies FP32 pixels. Center them before narrowing to the weight dtype.
    auto pixels = cast(rt, grid->view({valid, grid->size(2)}), DataType::kFloat32);
    auto half = Tensor::empty(rt, {1}, DataType::kFloat32);
    run<infini::ops::Fill>(rt, half, -0.5, half);
    auto centered = cast(rt, multiply(rt, add(rt, pixels, half), 2.0), dtype);
    auto hidden = gemm(rt, pad(centered), patch_weight->permute({1, 0}));
    if (!positions || positions->device() != rt.device() || positions->dtype() != DataType::kInt64 || positions->shape() != runtime::Shape{2, valid} || !positions->is_contiguous()) {
        throw std::invalid_argument("Invalid Gemma4 patch coordinates");
    }
    auto x = positions->narrow({{0, 0, 1}})->squeeze(0);
    auto y = positions->narrow({{0, 1, 1}})->squeeze(0);
    x = pad(x);
    y = pad(y);
    Tensor mask;
    if (count > valid) {
        mask = Tensor::empty(rt, {count}, dtype);
        run<infini::ops::Fill>(rt, mask, 0., mask);
        auto tail = mask->narrow({{0, valid, count - valid}});
        run<infini::ops::Fill>(rt, tail, -INFINITY, tail);
    }
    auto table = weight("patch_embedder.position_embedding_table");
    auto embed = [&](const Tensor &axis, size_t n) {
        auto out = Tensor::empty(rt, {count, v.hidden}, dtype);
        run<infini::ops::Embedding>(rt, axis, table->narrow({{0, n, 1}})->squeeze(0), out);
        return out;
    };
    hidden = add(rt, hidden, add(rt, embed(x, 0), embed(y, 1)));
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
                // HF rounds both BF16 products before adding on each spatial axis.
                auto rotated = rope_.rotate_text(rt, contiguous->view({1, count, heads, v.head_dim / 2}), axis == 0 ? x : y);
                part->copy_from(rt, rotated->view(part->shape()));
            }
            return normalized->permute({1, 0, 2})->contiguous(rt);
        };
        auto q = qk("q", v.heads);
        auto k = expand_heads(rt, qk("k", v.kv_heads), v.heads);
        auto values = linear(attention_input, "self_attn.v_proj")->view({count, v.kv_heads, v.head_dim});
        values = expand_heads(rt, value_norm_.forward(rt, values)->permute({1, 0, 2})->contiguous(rt), v.heads);
        auto scores = gemm(rt, q, k->permute({0, 2, 1}));
        if (mask) {
            scores = add(rt, scores, mask);
        }
        run<infini::ops::Softmax>(rt, scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);
        auto context = gemm(rt, scores, values)->permute({1, 0, 2})->contiguous(rt)->view({count, v.heads * v.head_dim});
        hidden = add(rt, hidden, norm(linear(context, "self_attn.o_proj"), "post_attention_layernorm"));
        auto mlp_input = norm(hidden, "pre_feedforward_layernorm");
        auto gate = linear(mlp_input, "mlp.gate_proj");
        run<infini::ops::Gelu>(rt, gate, std::string("tanh"), gate);
        auto product = multiply(rt, gate, linear(mlp_input, "mlp.up_proj"));
        hidden = add(rt, hidden, norm(linear(product, "mlp.down_proj"), "post_feedforward_layernorm"));
    }

    const auto tokens = valid / (v.pool * v.pool);
    if (v.pool > 1) {
        // Match HF's FP32 weighted matrix product, including its reduction order.
        const auto capacity = count / (v.pool * v.pool);
        auto weights = Tensor::empty(rt, {count, capacity}, DataType::kFloat32);
        run<infini::ops::Fill>(rt, weights, 0., weights);
        using runtime::Stride;
        // The selected entries map each valid patch (y, x) to its pooled cell.
        auto selected = weights->as_strided(
            {rows / v.pool, cols / v.pool, v.pool, v.pool},
            {Stride(cols * v.pool * capacity + cols / v.pool), Stride(v.pool * capacity + 1),
             Stride(cols * capacity), Stride(capacity)});
        run<infini::ops::Fill>(rt, selected, 1.0 / (v.pool * v.pool), selected);
        auto pooled = gemm(rt, weights->permute({1, 0}), cast(rt, hidden, DataType::kFloat32))
                          ->narrow({{0, 0, tokens}});
        hidden = cast(rt, pooled, dtype);
    } else {
        hidden = hidden->narrow({{0, 0, valid}});
    }
    hidden = multiply(rt, cast(rt, hidden, DataType::kFloat32), std::sqrt(static_cast<double>(v.hidden)));
    if (v.standardize) {
        hidden = multiply(rt, add(rt, hidden, cast(rt, weight("std_bias"), DataType::kFloat32), -1.), cast(rt, weight("std_scale"), DataType::kFloat32));
    }
    hidden = cast(rt, hidden, dtype);
    return hidden;
}
} // namespace infinilm::models::gemma4
