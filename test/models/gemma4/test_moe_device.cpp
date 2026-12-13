// Link the built LM extension and exercise the production layer on one MetaX device.
#include "models/gemma4/gemma4_moe.hpp"
#include "models/gemma4/gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

using namespace infinilm;
using namespace infinilm::runtime;
using namespace infinilm::models::gemma4;

namespace {
constexpr size_t hidden = 128;
using Values = std::vector<float>;

Tensor upload(Runtime &rt, const Values &data, const Shape &shape, DataType dtype) {
    auto tensor = Tensor::empty(rt, shape, DataType::kFloat32);
    assert(data.size() == tensor->numel());
    rt.memcpyH2D(tensor->data(), data.data(), data.size() * sizeof(float), false);
    return model_ops::cast(rt, tensor, dtype);
}

// A one-hot input selects a column of known logits. Each expert writes a
// separate channel so post-normalization cannot conceal a routing mistake.
void configure(Runtime &rt, Gemma4MoE &layer, const Gemma4ParsedConfig &cfg,
               const Values &probabilities, const Values &scales, bool poison) {
    const auto width = cfg.moe_intermediate_size;
    const auto experts = cfg.num_experts;
    const float inv_norm = std::sqrt(1.f + 1.f / hidden);
    const float gelu = .5f * (1.f + std::tanh(std::sqrt(2.f / std::acos(-1.f)) * 1.044715f));
    Values proj(experts * hidden), gate(experts * 2 * width * hidden), down(experts * hidden * width);
    for (size_t e = 0; e < experts; ++e) {
        for (size_t col = 0; col < 2; ++col) {
            proj[e * hidden + col] = std::log(probabilities[col * experts + e]) * std::sqrt(float(hidden)) * inv_norm;
            gate[(2 * e) * width * hidden + col] = inv_norm;
            gate[(2 * e + 1) * width * hidden + col] = inv_norm;
        }
        down[(e * hidden + e) * width] = 1.f / gelu;
    }
    if (poison) {
        down[0] = std::numeric_limits<float>::infinity();
        down[width] = std::numeric_limits<float>::quiet_NaN();
    }
    auto dtype = layer.state_dict().at("router.scale")->dtype();
    auto load = [&](const char *key, const Values &data, const Shape &shape) {
        layer.load_parameter(rt, key, upload(rt, data, shape, dtype));
    };
    load("experts.gate_up_proj", gate, {experts, 2 * width, hidden});
    load("experts.down_proj", down, {experts, hidden, width});
    load("router.proj.weight", proj, {experts, hidden});
    load("router.per_expert_scale", scales, {experts});
    for (auto key : {"router.scale", "pre_feedforward_layernorm_2.weight",
                     "post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_2.weight"}) {
        load(key, Values(hidden, 1.f), {hidden});
    }
}

void check(Runtime &rt, Gemma4MoE &layer, size_t tokens, const Values &even, const Values &odd, bool shared) {
    Values x(tokens * hidden), mlp(tokens * hidden);
    for (size_t i = 0; i < tokens; ++i) {
        x[i * hidden + i % 2] = 1;
        mlp[i * hidden + hidden - 1] = shared;
    }
    auto dtype = layer.state_dict().at("router.scale")->dtype();
    auto out = layer.forward(rt, upload(rt, x, {1, tokens, hidden}, dtype), upload(rt, mlp, {1, tokens, hidden}, dtype));
    assert(out->dtype() == dtype);
    out = model_ops::cast(rt, out, DataType::kFloat32);
    const auto tolerance = dtype == DataType::kFloat32 ? 1e-4f : .02f;
    Values actual(x.size());
    rt.memcpyD2H(actual.data(), out->data(), actual.size() * sizeof(float));
    for (size_t i = 0; i < tokens; ++i) {
        const auto &route = i % 2 ? odd : even;
        float variance = 0;
        for (float value : route) {
            variance += value * value / hidden;
        }
        for (size_t j = 0; j < hidden; ++j) {
            float ref = j < route.size() ? route[j] / std::sqrt(variance + 1.f) : 0.f;
            if (shared && j == hidden - 1) {
                ref += 1.f / std::sqrt(1.f + 1.f / hidden);
            }
            assert(std::abs(actual[i * hidden + j] - ref) < tolerance);
        }
    }
}
} // namespace

int main() {
    Device device{Device::Type::kMetax, 0};
    auto runtime = Runtime::create(device);
    auto &rt = *runtime->activate();
    rt.enableOwnerDrainFailStop();
    engine::distributed::RankInfo rank(device);
    Gemma4ParsedConfig cfg;
    cfg.enable_moe_block = true;
    cfg.hidden_size = hidden;
    cfg.rms_norm_eps = 1;
    cfg.num_experts = 3;
    cfg.top_k_experts = 2;
    cfg.moe_intermediate_size = 512;
    Gemma4MoE layer(rt, cfg, rank, DataType::kFloat32);
    configure(rt, layer, cfg, {.6f, .3f, .1f, .3f, .1f, .6f}, {2, .5f, 10}, false);
    check(rt, layer, 1, {4.f / 3, 1.f / 6}, {}, false);
    configure(rt, layer, cfg, {.24f, .04f, .72f, .45f, .45f, .1f}, {1, 10, 100}, false);
    // 257 rows cross the 256 MiB gather boundary. The two alternating
    // routes have IDs {2,0}, {0,1} and channel sums 75.25 and 5.5.
    check(rt, layer, 257, {.25f, 0, 75}, {.5f, 5}, true);

    // One-member collective for each logical placement. Check contributions
    // independently, without claiming coverage of inter-device transport.
    infinicclUniqueId id{};
    assert(infinicclGetUniqueId(&id) == infinicclSuccess);
    assert(infinicclCommInitRank(&rank.comm, 1, id, 0) == infinicclSuccess);
    cfg.num_experts = 4;
    cfg.moe_intermediate_size = 17;
    cfg.ep_config = {layers::moe::EPBackend::LocalAllReduce, 0, 2};
    Gemma4MoE left(rt, cfg, rank, DataType::kFloat32);
    cfg.ep_config.ep_rank = 1;
    Gemma4MoE right(rt, cfg, rank, DataType::kFloat32);
    Gemma4MoE bf16(rt, cfg, rank, DataType::kBFloat16);
    for (auto *part : {&left, &right, &bf16}) {
        configure(rt, *part, cfg, {.05f, .05f, .6f, .3f, .05f, .3f, .6f, .05f}, {1, 1, 1, 1}, true);
    }
    check(rt, left, 1, {}, {}, true);
    check(rt, right, 2, {0, 0, 2.f / 3, 1.f / 3}, {0, 0, 2.f / 3}, false);
    check(rt, bf16, 2, {0, 0, 2.f / 3, 1.f / 3}, {0, 0, 2.f / 3}, true);
    check(rt, left, 2, {}, {0, 1.f / 3}, false);
    check(rt, layer, 1, {.25f, 0, 75}, {}, false);
    check(rt, layer, 257, {.25f, 0, 75}, {.5f, 5}, true);
    assert(infinicclCommDestroy(rank.comm) == infinicclSuccess);
}
