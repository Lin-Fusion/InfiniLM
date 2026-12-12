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

inline auto rms_config(const Tensor &input) {
    using Config = infini::ops::RmsNormConfig;
    return automatic<Config>(input->dtype() == DataType::kBFloat16 ? Config::Reduction::StableFp32 : Config::Reduction::Default);
}

inline auto softmax_config(const Tensor &scores) {
    using Config = infini::ops::SoftmaxConfig;
    const auto type = scores->dtype();
    return automatic<Config>(type == DataType::kBFloat16 || type == DataType::kFloat16 ? Config::Precision::Fp32Recompute : Config::Precision::Default);
}

inline auto layer_norm_config() {
    using Config = infini::ops::LayerNormConfig;
    return automatic<Config>(Config::Reduction::Welford);
}

inline auto convolution_config() {
    using Config = infini::ops::ConvolutionConfig;
    return automatic<Config>(Config::Algorithm::ImplicitPrecompGemm);
}

inline Tensor rms_norm(Runtime &rt, const layers::RMSNorm &norm, const Tensor &input) {
    return norm.forward(rt, input, execution::RecordingPolicy::DeviceOnly, rms_config(input));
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
