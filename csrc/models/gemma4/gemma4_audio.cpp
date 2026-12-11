#include "gemma4_audio.hpp"
#include "gemma4_media_ops.hpp"
#include "gemma4_media_probe.hpp"
#include <base/clamp.h>
#include <base/convolution.h>
#include <base/fill.h>
#include <base/layer_norm.h>
#include <base/relu.h>
#include <base/rms_norm.h>
#include <base/sigmoid.h>
#include <base/silu.h>
#include <base/softmax.h>
#include <cmath>

namespace infinilm::models::gemma4 {
using namespace media_ops;
#ifdef INFINILM_HAS_METAX_ROPE
extern "C" int gemma4_audio_query_scales(const void *, void *, size_t, void *);
#endif
namespace {
Tensor filled(Runtime &rt, const runtime::Shape &shape, DataType dtype, double value) {
    auto out = Tensor::empty(rt, shape, dtype);
    run<infini::ops::Fill>(rt, out, value, out);
    return out;
}
Tensor local_attention(Runtime &rt, const Gemma4AudioConfig &a, Tensor q, Tensor k, Tensor values, Tensor relative, Tensor scales) {
    const size_t frames = q->size(0), dim = a.hidden / a.heads, context = a.chunk + a.left + a.right;
    const auto fp32 = DataType::kFloat32;
    auto heads = [&](const Tensor &x) {
        return cast(rt, x, fp32)->view({x->size(0), a.heads, dim})->permute({1, 0, 2})->contiguous(rt);
    };
    q = multiply(rt, multiply(rt, heads(q), 1.0 / (std::sqrt(static_cast<double>(dim)) * std::log(2.0))), scales);
    k = multiply(rt, heads(k), std::log1p(std::exp(1.0)) / std::log(2.0));
    values = heads(values);
    relative = heads(relative)->permute({0, 2, 1});
    auto output = Tensor::empty(rt, {frames, a.hidden}, fp32);
    auto neg_one = filled(rt, {1}, fp32, -1.);
    for (size_t start = 0; start < frames; start += a.chunk) {
        const size_t length = std::min(a.chunk, frames - start);
        const size_t begin = start >= a.left ? start - a.left : 0;
        const size_t end = std::min(frames, start + a.chunk + a.right);
        const size_t width = end - begin, offset = a.left - (start - begin);
        auto query = q->narrow({{1, start, length}})->contiguous(rt);
        auto keys = k->narrow({{1, begin, width}})->contiguous(rt);
        auto ac = gemm(rt, query, keys->permute({0, 2, 1}));
        auto bd = gemm(rt, query, relative);
        // HF _rel_shift pads each row to context+1 and reinterprets at width context.
        auto padded = filled(rt, {a.heads, length, context + 1}, fp32, 0.);
        padded->narrow({{2, 0, bd->size(2)}})->copy_from(rt, bd);
        auto shifted = padded->view({a.heads, length * (context + 1)})->narrow({{1, 0, length * context}})->contiguous(rt)->view({a.heads, length, context})->narrow({{2, offset, width}})->contiguous(rt);
        auto logits = multiply(rt, add(rt, ac, shifted), 2.0 / a.cap);
        run<infini::ops::Sigmoid>(rt, logits, logits);
        logits = multiply(rt, add(rt, multiply(rt, logits, 2.), neg_one), a.cap);
        for (size_t row = 0; row < length; ++row) {
            const size_t pos = start + row;
            // Transformers sliding_window_mask_function uses strict distance bounds.
            const size_t lo = pos >= a.left ? pos - a.left + 1 : 0;
            const size_t hi = std::min(end, pos + std::max<size_t>(1, a.right));
            auto mask = [&](size_t col, size_t n) {
                auto slice = logits->narrow({{1, row, 1}, {2, col, n}});
                run<infini::ops::Fill>(rt, slice, a.invalid, slice);
            };
            if (lo > begin) {
                mask(0, lo - begin);
            }
            if (hi < end) {
                mask(hi - begin, end - hi);
            }
        }
        run<infini::ops::Softmax>(rt, logits, int64_t{-1}, std::optional<infini::ops::DataType>{}, logits);
        auto result = gemm(rt, logits, values->narrow({{1, begin, width}})->contiguous(rt));
        output->narrow({{0, start, length}})->copy_from(rt, result->permute({1, 0, 2})->contiguous(rt)->view({length, a.hidden}));
    }
    return cast(rt, output, DataType::kBFloat16);
}
} // namespace

Tensor Gemma4AudioEncoder::forward(Runtime &rt, const Tensor &mel) const {
    const auto &a = cfg_;
    if (mel->device() != rt.device() || rt.device().type() != runtime::Device::Type::kMetax || mel->ndim() != 2 || !mel->size(0) || !mel->size(1)) {
        throw std::invalid_argument("Invalid Gemma4 audio feature tensor");
    }
    auto w = [&](const std::string &name) { return local_weights_.at(name).tensor(); };
    const auto dtype = positions_->dtype();
    const std::optional<Tensor> none;
    auto hidden = cast(rt, mel, dtype)->view({1, 1, mel->size(0), mel->size(1)});
    for (size_t i = 0; i < 2; ++i) {
        const auto prefix = "subsample_conv_projection.layer" + std::to_string(i) + ".";
        const auto weight = w(prefix + "conv.weight");
        const auto frames = (hidden->size(2) + a.stride - 1) / a.stride;
        const auto bins = (hidden->size(3) + a.stride - 1) / a.stride;
        const auto channels = weight->size(0);
        auto conv = Tensor::empty(rt, {1, channels, frames, bins}, dtype);
        run<infini::ops::Convolution>(rt, hidden, weight, none, std::vector<int64_t>(2, a.stride), std::vector<int64_t>(2, a.subsample_kernel / 2), std::vector<int64_t>{1, 1}, false, std::vector<int64_t>{0, 0}, int64_t{1}, conv);
        auto last = conv->permute({0, 2, 3, 1})->contiguous(rt)->view({frames * bins, channels});
        auto norm = Tensor::empty(rt, last->shape(), dtype);
        run<infini::ops::LayerNorm>(rt, last, w(prefix + "norm.weight"), none, static_cast<float>(a.eps), norm);
        run<infini::ops::Relu>(rt, norm, norm);
        hidden = norm->view({1, frames, bins, channels});
        if (i == 0) {
            hidden = hidden->permute({0, 3, 1, 2})->contiguous(rt);
        }
    }
    auto proj = w("subsample_conv_projection.input_proj_linear.weight");
    if (hidden->size(2) * hidden->size(3) != proj->size(1)) {
        throw std::invalid_argument("Audio mel frequency width does not match the checkpoint");
    }
    const size_t frames = hidden->size(1);
    hidden = gemm(rt, hidden->view({frames, proj->size(1)}), proj->permute({1, 0}));
    sample_media_stage(rt, "audio_subsample", hidden);
    for (size_t i = 0; i < a.layers; ++i) {
        const std::string prefix = "layers." + std::to_string(i) + ".";
        auto weight = [&](const std::string &name) { return w(prefix + name); };
        auto norm = [&](Tensor x, const std::string &name, double eps = 1.e-6) {
            auto out = Tensor::empty(rt, x->shape(), dtype);
            run<infini::ops::RmsNorm>(rt, x, weight(name + ".weight"), static_cast<float>(eps), out);
            return out;
        };
        auto clip = [&](Tensor x) {
            run<infini::ops::Clamp>(rt, x, std::optional<double>{-a.clip}, std::optional<double>{a.clip}, x);
            return x;
        };
        auto linear = [&](Tensor x, const std::string &path) {
            auto limit = [&](Tensor t, const std::string &stage) {
                if (!a.clipped) {
                    return t;
                }
                auto out = Tensor::empty(rt, t->shape(), dtype);
                run<infini::ops::Clamp>(rt, t, std::optional<Tensor>{weight(path + "." + stage + "_min")}, std::optional<Tensor>{weight(path + "." + stage + "_max")}, out);
                return out;
            };
            return limit(gemm(rt, limit(x, "input"), weight(path + ".linear.weight")->permute({1, 0})), "output");
        };
        auto ff = [&](const Tensor &res, const std::string &path) {
            auto clipped = Tensor::empty(rt, res->shape(), dtype);
            run<infini::ops::Clamp>(rt, res, std::optional<double>{-a.clip}, std::optional<double>{a.clip}, clipped);
            auto x = linear(norm(clipped, path + ".pre_layer_norm"), path + ".ffw_layer_1");
            run<infini::ops::Silu>(rt, x, x);
            x = norm(clip(linear(x, path + ".ffw_layer_2")), path + ".post_layer_norm");
            return add(rt, res, multiply(rt, x, a.residual));
        };
        hidden = ff(hidden, "feed_forward1");
        auto attn_in = Tensor::empty(rt, hidden->shape(), dtype);
        run<infini::ops::Clamp>(rt, hidden, std::optional<double>{-a.clip}, std::optional<double>{a.clip}, attn_in);
        attn_in = norm(attn_in, "norm_pre_attn");
        auto rel = gemm(rt, positions_, weight("self_attn.relative_k_proj.weight")->permute({1, 0}));
        auto per_dim = weight("self_attn.per_dim_scale");
        auto scales = Tensor::empty(rt, per_dim->shape(), DataType::kFloat32);
#ifdef INFINILM_HAS_METAX_ROPE
        if (gemma4_audio_query_scales(per_dim->data(), scales->data(), per_dim->numel(), rt.stream())) {
            throw std::runtime_error("Gemma4 audio query scaling failed");
        }
#else
        throw std::runtime_error("Gemma4 audio query scaling unavailable");
#endif
        auto context = local_attention(rt, a, linear(attn_in, "self_attn.q_proj"), linear(attn_in, "self_attn.k_proj"), linear(attn_in, "self_attn.v_proj"), rel, scales);
        hidden = add(rt, hidden, norm(clip(linear(context, "self_attn.post")), "norm_post_attn"));
        auto glu = linear(norm(hidden, "lconv1d.pre_layer_norm", a.eps), "lconv1d.linear_start");
        auto gate = glu->narrow({{1, a.hidden, a.hidden}})->contiguous(rt);
        run<infini::ops::Sigmoid>(rt, gate, gate);
        auto signal = multiply(rt, glu->narrow({{1, 0, a.hidden}})->contiguous(rt), gate);
        auto padded = filled(rt, {1, a.hidden, frames + a.kernel - 1}, dtype, 0.);
        padded->squeeze(0)->narrow({{1, a.kernel - 1, frames}})->copy_from(rt, signal->permute({1, 0}));
        auto conv = Tensor::empty(rt, {1, a.hidden, frames}, dtype);
        run<infini::ops::Convolution>(rt, padded, weight("lconv1d.depthwise_conv1d.weight"), none, std::vector<int64_t>{1}, std::vector<int64_t>{0}, std::vector<int64_t>{1}, false, std::vector<int64_t>{0}, static_cast<int64_t>(a.hidden), conv);
        auto x = norm(clip(conv->squeeze(0)->permute({1, 0})->contiguous(rt)), "lconv1d.conv_norm", a.eps);
        run<infini::ops::Silu>(rt, x, x);
        hidden = add(rt, hidden, linear(x, "lconv1d.linear_end"));
        hidden = norm(clip(ff(hidden, "feed_forward2")), "norm_out");
        if (i == 0) {
            sample_media_stage(rt, "audio_block", hidden);
        }
    }
    hidden = add(rt, gemm(rt, hidden, w("output_proj.weight")->permute({1, 0})), w("output_proj.bias"));
    sample_media_stage(rt, "audio_encoder", hidden);
    return hidden;
}
} // namespace infinilm::models::gemma4
