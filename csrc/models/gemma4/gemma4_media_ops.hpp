#pragma once
#include "../../execution/submit.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include <base/add.h>
#include <base/cast.h>
#include <base/gemm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
namespace infinilm::models::gemma4::media_ops {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
template <typename Op, typename... Args>
void run(Runtime &rt, Args &&...args) {
    auto config = Op::DefaultConfig(rt.device().type());
    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config, std::forward<Args>(args)...);
}

inline infini::ops::EagerConfig eager_config() {
    infini::ops::EagerConfig config;
    config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    return config;
}

template <typename Op, typename... Args>
void run_eager(Runtime &rt, Args &&...args) {
    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, eager_config(), std::forward<Args>(args)...);
}

inline Tensor rms_norm(Runtime &rt, const layers::RMSNorm &norm, const Tensor &input) {
    auto out = Tensor::empty(rt, input->shape(), input->dtype());
    run_eager<infini::ops::RmsNorm>(rt, input, norm.weight(), static_cast<float>(norm.eps()), out);
    return out;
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
} // namespace infinilm::models::gemma4::media_ops
