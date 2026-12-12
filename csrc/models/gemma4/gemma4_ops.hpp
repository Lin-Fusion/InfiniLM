#pragma once
#include "../../execution/submit.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include <base/add.h>
#include <base/cast.h>
#include <base/convolution.h>
#include <base/gemm.h>
#include <base/layer_norm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/softmax.h>
namespace infinilm::models::gemma4::model_ops {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
template <typename Op, typename... Args>
void run(Runtime &rt, Args &&...args) {
    auto config = Op::DefaultConfig(rt.device().type());
    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config, std::forward<Args>(args)...);
}

template <class Config, class Mode>
Config automatic(Mode mode) {
    Config config{mode};
    config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    return config;
}

inline Tensor rms_norm(Runtime &rt, const Tensor &input, const Tensor &weight, float eps) {
    using Op = infini::ops::RmsNorm;
    using Config = infini::ops::RmsNormConfig;
    using execution::detail::view;
    auto out = Tensor::empty(rt, input->shape(), input->dtype());
    const auto stable = automatic<Config>(Config::Reduction::StableFp32);
    if (input->dtype() == DataType::kBFloat16 && Op::CanMake(stable, view(input), view(weight), eps, view(out))) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, stable, input, weight, eps, out);
    } else {
        run<Op>(rt, input, weight, eps, out);
    }
    return out;
}

inline Tensor rms_norm(Runtime &rt, const layers::RMSNorm &norm, const Tensor &input) {
    auto out = rms_norm(rt, input, norm.weight(), static_cast<float>(norm.eps()));
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

inline void softmax(Runtime &rt, const Tensor &scores) {
    using Op = infini::ops::Softmax;
    using Config = infini::ops::SoftmaxConfig;
    using execution::detail::view;
    const auto type = scores->dtype();
    const std::optional<infini::ops::DataType> dtype;
    const auto recompute = automatic<Config>(Config::Precision::Fp32Recompute);
    if ((type == DataType::kBFloat16 || type == DataType::kFloat16)
        && Op::CanMake(recompute, view(scores), int64_t{-1}, dtype, view(scores))) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, recompute, scores, int64_t{-1}, dtype, scores);
    } else {
        run<Op>(rt, scores, int64_t{-1}, dtype, scores);
    }
}

inline void layer_norm(Runtime &rt, const Tensor &input, const Tensor &weight, float eps, const Tensor &out) {
    using Op = infini::ops::LayerNorm;
    using Config = infini::ops::LayerNormConfig;
    using execution::detail::view;
    const std::optional<Tensor> bias;
    const auto welford = automatic<Config>(Config::Reduction::Welford);
    if (Op::CanMake(welford, view(input), view(weight), view(bias), eps, view(out))) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, welford, input, weight, bias, eps, out);
    } else {
        run<Op>(rt, input, weight, bias, eps, out);
    }
}

inline void convolution_2d(Runtime &rt, const Tensor &input, const Tensor &weight, int64_t step, int64_t pad, const Tensor &out) {
    using Op = infini::ops::Convolution;
    using Config = infini::ops::ConvolutionConfig;
    using execution::detail::view;
    const std::optional<Tensor> bias;
    const std::vector<int64_t> stride(2, step), padding(2, pad), dilation{1, 1}, output_padding{0, 0};
    const auto precomp = automatic<Config>(Config::Algorithm::ImplicitPrecompGemm);
    if (Op::CanMake(precomp, view(input), view(weight), view(bias), stride, padding, dilation, false, output_padding, int64_t{1}, view(out))) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, precomp, input, weight, bias, stride, padding, dilation, false, output_padding, int64_t{1}, out);
    } else {
        run<Op>(rt, input, weight, bias, stride, padding, dilation, false, output_padding, int64_t{1}, out);
    }
}

inline Tensor gemm(Runtime &rt, const Tensor &x, const Tensor &w) {
    auto shape = x->shape();
    shape.back() = w->shape().back();
    auto out = Tensor::empty(rt, shape, x->dtype());
    // Request full FP32 for media attention and pooling when supported.
    using Config = infini::ops::GemmConfig;
    Config precise{Config::Fp32Precision::FullFp32};
    precise.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    const bool full = x->dtype() == DataType::kFloat32 && infini::ops::Gemm::CanMake(precise, execution::detail::view(x), execution::detail::view(w), execution::detail::view(out));
    Config config{full ? Config::Fp32Precision::FullFp32 : Config::Fp32Precision::DefaultFast};
    config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    execution::submit<infini::ops::Gemm>(rt, execution::RecordingPolicy::DeviceOnly, config, x, w, std::optional<Tensor>{}, std::optional<float>{1}, std::optional<float>{0}, std::optional<int>{}, std::optional<int>{}, out);
    return out;
}
inline Tensor cast(Runtime &rt, const Tensor &x, DataType dtype) {
    if (x->dtype() == dtype) {
        return x;
    }
    auto out = Tensor::empty(rt, x->shape(), dtype);
    run<infini::ops::Cast>(rt, x, out);
    return out;
}
inline Tensor add(Runtime &rt, const Tensor &x, const Tensor &other, double alpha = 1) {
    auto out = Tensor::empty(rt, x->shape(), x->dtype());
    run<infini::ops::Add>(rt, x, other, alpha, out);
    return out;
}
template <typename T>
Tensor multiply(Runtime &rt, const Tensor &x, T other) {
    auto out = Tensor::empty(rt, x->shape(), x->dtype());
    run<infini::ops::Mul>(rt, x, other, out);
    return out;
}
} // namespace infinilm::models::gemma4::model_ops
