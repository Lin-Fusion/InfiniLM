#include "gemma4_vision.hpp"
#include "../../execution/submit.hpp"
#include "gemma4_ops.hpp"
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

using namespace model_ops;
namespace {
// Keep images in separate GEMM batches even when the KV heads are repeated.
Tensor attention_heads(Runtime &rt, const Tensor &values, size_t batch, size_t width, size_t heads) {
    const auto kv = values->size(1), dim = values->size(2);
    auto split = values->view({batch, width, kv, dim})->permute({0, 2, 1, 3});
    if (kv == heads) {
        return split->contiguous(rt)->view({batch * heads, width, dim});
    }
    auto result = Tensor::empty(rt, {batch, heads, width, dim}, values->dtype());
    for (size_t h = 0; h < heads; ++h) {
        result->narrow({{1, h, 1}})->copy_from(rt, split->narrow({{1, h / (heads / kv), 1}}));
    }
    return result->view({batch * heads, width, dim});
}
} // namespace

Tensor Gemma4MediaProjector::forward(Runtime &rt, const Tensor &input) const {
    return gemm(rt, norm_.forward(rt, input), weight_->permute({1, 0}));
}

Tensor Gemma4VisionEncoder::forward(Runtime &rt, const std::vector<Tensor> &grids, const std::vector<Tensor> &positions, const std::vector<size_t> &ranges) const {
    const auto &v = cfg_;
    const auto batch = grids.size();
    const size_t area = v.pool * v.pool;
    const size_t channels = 3 * v.patch * v.patch;
    size_t width = v.default_output_length * area;
    size_t tokens = 0;
    if (!batch || positions.size() != batch || ranges.size() != 2 * batch) {
        throw std::invalid_argument("Invalid Gemma4 vision batch");
    }
    for (size_t i = 0; i < batch; ++i) {
        const auto &grid = grids[i];
        if (!grid || grid->device() != rt.device() || grid->ndim() != 3 || grid->size(2) != channels || !grid->size(0) || !grid->size(1) || grid->size(0) % v.pool || grid->size(1) % v.pool || grid->size(0) > v.positions || grid->size(1) > v.positions) {
            throw std::invalid_argument("Invalid Gemma4 vision patch grid or device");
        }
        const auto valid = grid->size(0) * grid->size(1);
        const auto &pos = positions[i];
        if (!pos || pos->device() != rt.device() || pos->dtype() != DataType::kInt64 || pos->shape() != runtime::Shape{2, valid} || !pos->is_contiguous()) {
            throw std::invalid_argument("Invalid Gemma4 patch coordinates");
        }
        if (ranges[2 * i + 1] < ranges[2 * i] || ranges[2 * i + 1] - ranges[2 * i] != valid / area) {
            throw std::invalid_argument("Gemma4 image placeholder count mismatch");
        }
        width = std::max(width, valid);
        tokens += valid / area;
    }
    // Flatten the image and patch axes only for token-independent operations.
    const auto count = batch * width;
    auto weight = [&](const std::string &name) { return local_weights_.at(name).tensor(); };
    const auto patch_weight = weight("patch_embedder.input_proj.weight");
    const auto dtype = patch_weight->dtype();
    auto pack = [&](auto get) {
        auto first = get(0);
        if (first->size(0) == count) {
            return first;
        }
        auto shape = first->shape();
        shape[0] = count;
        auto packed = Tensor::empty(rt, shape, first->dtype());
        run<infini::ops::Fill>(rt, packed, 0., packed);
        for (size_t i = 0; i < batch; ++i) {
            auto value = i ? get(i) : first;
            packed->narrow({{0, i * width, value->size(0)}})->copy_from(rt, value);
        }
        return packed;
    };
    auto half = Tensor::empty(rt, {1}, DataType::kFloat32);
    run<infini::ops::Fill>(rt, half, -0.5, half);
    auto centered = pack([&](size_t i) {
        auto pixels = cast(rt, grids[i]->view({positions[i]->size(1), channels}), DataType::kFloat32);
        return cast(rt, multiply(rt, add(rt, pixels, half), 2.0), dtype);
    });
    auto hidden = gemm(rt, centered, patch_weight->permute({1, 0}));
    auto x = pack([&](size_t i) { return positions[i]->narrow({{0, 0, 1}})->squeeze(0); });
    auto y = pack([&](size_t i) { return positions[i]->narrow({{0, 1, 1}})->squeeze(0); });
    Tensor mask;
    if (count > tokens * area) {
        mask = Tensor::empty(rt, {batch, 1, width}, dtype);
        run<infini::ops::Fill>(rt, mask, 0., mask);
        for (size_t i = 0; i < batch; ++i) {
            const auto valid = positions[i]->size(1);
            if (valid < width) {
                auto tail = mask->narrow({{0, i, 1}, {2, valid, width - valid}});
                run<infini::ops::Fill>(rt, tail, -INFINITY, tail);
            }
        }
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
            execution::submit<infini::ops::RmsNorm>(rt, execution::RecordingPolicy::DeviceOnly, rms_config(flat), flat, weight(prefix + name + ".weight"), static_cast<float>(v.eps), out);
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
            return attention_heads(rt, normalized, batch, width, v.heads);
        };
        auto q = qk("q", v.heads);
        auto k = qk("k", v.kv_heads);
        auto values = linear(attention_input, "self_attn.v_proj")->view({count, v.kv_heads, v.head_dim});
        values = attention_heads(rt, value_norm_.forward(rt, values), batch, width, v.heads);
        auto scores = gemm(rt, q, k->permute({0, 2, 1}));
        if (mask) {
            scores = add(rt, scores->view({batch, v.heads * width, width}), mask)->view(scores->shape());
        }
        execution::submit<infini::ops::Softmax>(rt, execution::RecordingPolicy::DeviceOnly, softmax_config(scores), scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);
        auto context = gemm(rt, scores, values)->view({batch, v.heads, width, v.head_dim})->permute({0, 2, 1, 3})->contiguous(rt)->view({count, v.heads * v.head_dim});
        hidden = add(rt, hidden, norm(linear(context, "self_attn.o_proj"), "post_attention_layernorm"));
        auto mlp_input = norm(hidden, "pre_feedforward_layernorm");
        auto gate = linear(mlp_input, "mlp.gate_proj");
        run<infini::ops::Gelu>(rt, gate, std::string("tanh"), gate);
        auto product = multiply(rt, gate, linear(mlp_input, "mlp.up_proj"));
        hidden = add(rt, hidden, norm(linear(product, "mlp.down_proj"), "post_feedforward_layernorm"));
    }

    const auto capacity = width / area;
    if (v.pool > 1) {
        // Match HF's FP32 weighted matrix product independently for each grid.
        auto weights = Tensor::empty(rt, {batch, width, capacity}, DataType::kFloat32);
        run<infini::ops::Fill>(rt, weights, 0., weights);
        using runtime::Stride;
        for (size_t i = 0; i < batch; ++i) {
            const auto rows = grids[i]->size(0), cols = grids[i]->size(1);
            auto selected = weights->narrow({{0, i, 1}})->as_strided({rows / v.pool, cols / v.pool, v.pool, v.pool}, {Stride(cols * v.pool * capacity + cols / v.pool), Stride(v.pool * capacity + 1), Stride(cols * capacity), Stride(capacity)});
            run<infini::ops::Fill>(rt, selected, 1.0 / area, selected);
        }
        auto patches = cast(rt, hidden, DataType::kFloat32)->view({batch, width, v.hidden});
        hidden = gemm(rt, weights->permute({0, 2, 1}), patches)->view({batch * capacity, v.hidden});
    }
    // Discard per-image padding before standardization and projection.
    if (batch == 1) {
        hidden = hidden->narrow({{0, 0, tokens}});
    } else if (tokens < batch * capacity) {
        auto packed = Tensor::empty(rt, {tokens, v.hidden}, hidden->dtype());
        size_t offset = 0;
        for (size_t i = 0; i < batch; ++i) {
            const auto length = positions[i]->size(1) / area;
            packed->narrow({{0, offset, length}})->copy_from(rt, hidden->narrow({{0, i * capacity, length}}));
            offset += length;
        }
        hidden = packed;
    }
    hidden = cast(rt, hidden, dtype);
    hidden = multiply(rt, cast(rt, hidden, DataType::kFloat32), std::sqrt(static_cast<double>(v.hidden)));
    if (v.standardize) {
        hidden = multiply(rt, add(rt, hidden, cast(rt, weight("std_bias"), DataType::kFloat32), -1.), cast(rt, weight("std_scale"), DataType::kFloat32));
    }
    hidden = cast(rt, hidden, dtype);
    return hidden;
}
} // namespace infinilm::models::gemma4
