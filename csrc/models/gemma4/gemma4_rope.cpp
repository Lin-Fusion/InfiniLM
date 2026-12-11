#include "gemma4_attention.hpp"
#include "gemma4_media_ops.hpp"
#include <base/cos.h>
#include <base/embedding.h>
#include <base/exp.h>
#include <base/fill.h>
#include <base/pow.h>
#include <base/rotary_embedding.h>
#include <base/sin.h>
#include <cmath>
#include <numeric>

namespace infinilm::models::gemma4 {
namespace {
using namespace media_ops;

// Only the integer-valued position indices originate on the host.
Tensor indices(Runtime &rt, size_t count, bool descending = false) {
    std::vector<float> values(count);
    if (descending) {
        std::iota(values.rbegin(), values.rend(), 0.f);
    } else {
        std::iota(values.begin(), values.end(), 0.f);
    }
    auto host = Tensor::from_blob(values.data(), {count}, DataType::kFloat32,
                                  runtime::Device{runtime::Device::Type::kCpu});
    auto out = Tensor::empty(rt, {count}, DataType::kFloat32);
    out->copy_from(rt, host);
    return out;
}

Tensor inverse_frequencies(Runtime &rt, size_t half, float theta, size_t denominator) {
    auto frequencies = multiply(rt, indices(rt, half), -std::log(theta) / static_cast<float>(denominator));
    run<infini::ops::Exp>(rt, frequencies, frequencies);
    return frequencies;
}

Tensor position_table(Runtime &rt, const Tensor &frequencies, size_t length, DataType dtype, bool relative) {
    const size_t half = frequencies->numel();
    auto positions = indices(rt, length, relative);
    auto table = Tensor::empty_parameter(rt, {length, 2 * half}, dtype);
    // Bound temporary FP32 storage even for the full text context.
    constexpr size_t chunk = 4096;
    for (size_t start = 0; start < length; start += chunk) {
        const size_t n = std::min(chunk, length - start);
        auto rows = positions->narrow({{0, start, n}})->view({n, 1});
        auto phase = Tensor::empty(rt, {n, half}, DataType::kFloat32);
        run<infini::ops::Mul>(rt, rows, frequencies, phase);
        if (relative) {
            phase = cast(rt, cast(rt, phase, dtype), DataType::kFloat32);
        }
        auto trig = Tensor::empty(rt, {n, half}, DataType::kFloat32);
        run<infini::ops::Sin>(rt, phase, trig);
        table->narrow({{0, start, n}, {1, relative ? 0 : half, half}})->copy_from(rt, cast(rt, trig, dtype));
        run<infini::ops::Cos>(rt, phase, trig);
        table->narrow({{0, start, n}, {1, relative ? half : 0, half}})->copy_from(rt, cast(rt, trig, dtype));
    }
    return table;
}
} // namespace

runtime::Tensor audio_position_table(runtime::Runtime &rt, size_t positions, size_t dim, runtime::DataType dtype) {
    const size_t half = dim / 2;
    if (dim % 2 || !half || !positions) {
        throw std::invalid_argument("Invalid audio position table dimensions");
    }
    auto inv = inverse_frequencies(rt, half, 10000.f, std::max<size_t>(1, half - 1));
    // HF stores inv_timescales as a model buffer and rounds phases before sin/cos.
    return position_table(rt, cast(rt, cast(rt, inv, dtype), DataType::kFloat32), positions, dtype, true);
}

Gemma4RotaryEmbedding::Gemma4RotaryEmbedding(runtime::Runtime &rt, size_t dim, size_t max_len,
                                             double theta, double fraction, runtime::DataType dtype) {
    const size_t half = dim / 2;
    if (dim % 2 || !half || !max_len || !(fraction >= 0 && fraction <= 1) || !(theta > 0)) {
        throw std::invalid_argument("Invalid rotary position table parameters");
    }
    auto exponent = multiply(rt, indices(rt, half), 1.f / static_cast<float>(half));
    auto bases = Tensor::empty(rt, {half}, DataType::kFloat32);
    run<infini::ops::Fill>(rt, bases, theta, bases);
    auto inv = Tensor::empty(rt, {half}, DataType::kFloat32);
    run<infini::ops::Pow>(rt, bases, exponent, inv);
    run<infini::ops::Pow>(rt, inv, -1., inv);
    const auto active = static_cast<size_t>(fraction * half);
    if (active < half) {
        auto inactive = inv->narrow({{0, active, half - active}});
        run<infini::ops::Fill>(rt, inactive, 0., inactive);
    }
    table_ = position_table(rt, inv, max_len, dtype, false);
}

runtime::Tensor Gemma4RotaryEmbedding::rotate_text(Runtime &rt, const Tensor &x, const Tensor &positions) const {
    // HF eager rounds the two products to the model dtype before adding.
    const size_t dim = table_->size(1), half = dim / 2;
    const auto count = positions->numel();
    auto trig = Tensor::empty(rt, {count, dim}, x->dtype());
    run<infini::ops::Embedding>(rt, positions->view({count}), table_, trig);
    auto by_head = trig->view({x->size(0), x->size(1), 1, dim});
    auto cos = by_head->narrow({{3, 0, half}});
    auto sin = by_head->narrow({{3, half, half}});
    auto left = x->narrow({{3, 0, half}});
    auto right = x->narrow({{3, half, half}});
    auto a = add(rt, multiply(rt, left, cos), multiply(rt, right, sin), -1.);
    auto b = add(rt, multiply(rt, right, cos), multiply(rt, left, sin));
    auto out = Tensor::empty(rt, x->shape(), x->dtype());
    out->narrow({{3, 0, half}})->copy_from(rt, a);
    out->narrow({{3, half, half}})->copy_from(rt, b);
    return out;
}

infinilm::runtime::Tensor Gemma4RotaryEmbedding::forward(infinilm::runtime::Runtime &runtime,
                                                         const infinilm::runtime::Tensor &x,
                                                         const infinilm::runtime::Tensor &positions) const {
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                                              infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
                                                              positions, x, std::optional<infinilm::runtime::Tensor>{}, table_, static_cast<int64_t>(table_->size(1)), true, int64_t{0}, false);
    return x;
}
} // namespace infinilm::models::gemma4
