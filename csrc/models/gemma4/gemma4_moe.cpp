#include "gemma4_moe.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_ops.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/sum.h>
#include <base/take.h>
#include <base/topk_softmax.h>
#include <cmath>
#include <numeric>

namespace infinilm::models::gemma4 {
using namespace model_ops;
namespace {
// Placement metadata is constant for the lifetime of the model. Token
// assignments and all expert activations stay on the runtime device.
template <typename T>
Tensor placement_table(Runtime &rt, std::vector<T> values, DataType type) {
    auto src = Tensor::from_blob(values.data(), {values.size()}, type, runtime::Device{runtime::Device::Type::kCpu});
    auto out = Tensor::empty(rt, {values.size()}, type);
    out->copy_from(rt, src);
    return out;
}

Tensor gather(Runtime &rt, const Tensor &data, const Tensor &ids) {
    auto out = Tensor::empty(rt, ids->shape(), data->dtype());
    run<infini::ops::Take>(rt, data, ids, out);
    return out;
}

// Select a bounded batch of packed expert matrices without inspecting
// router indices on the host.
Tensor select_matrices(Runtime &rt, const Tensor &table, const Tensor &ids, size_t tiles) {
    const size_t elements = table->size(1) * table->size(2) / tiles;
    auto selected = Tensor::empty(rt, {ids->numel(), elements}, table->dtype());
    run<infini::ops::Embedding>(rt, ids, table->view({table->size(0) * tiles, elements}), selected);
    return selected;
}
} // namespace

Gemma4MoE::Gemma4MoE(Runtime &rt, const Gemma4ParsedConfig &cfg, const engine::distributed::RankInfo &rank, DataType dtype)
    : hidden_(cfg.hidden_size), width_(cfg.moe_intermediate_size), top_k_(cfg.top_k_experts),
      router_norm_(rt, hidden_, cfg.rms_norm_eps, dtype), eps_(cfg.rms_norm_eps) {
    // Embedding launches one block per row. Split large matrices into row
    // groups so even single-token decode can use multiple blocks per expert.
    const size_t tiles = std::gcd(hidden_ * width_, size_t{256});
    std::vector<int64_t> offsets(tiles);
    std::iota(offsets.begin(), offsets.end(), 0);
    tile_offsets_ = placement_table(rt, std::move(offsets), DataType::kInt64);
    const auto &ep = cfg.ep_config;
    const auto count = cfg.num_experts;
    const auto placement = layers::moe::make_expert_placement(ep, count);
    auto parameter = [&](const std::string &key, const runtime::Shape &shape) {
        return bind_weight(key, weights::Weight(rt, shape, dtype));
    };
    scale_ = parameter("router.scale", {hidden_});
    projection_ = parameter("router.proj.weight", {count, hidden_});
    expert_scale_ = parameter("router.per_expert_scale", {count});
    pre_routed_ = parameter("pre_feedforward_layernorm_2.weight", {hidden_});
    post_shared_ = parameter("post_feedforward_layernorm_1.weight", {hidden_});
    post_routed_ = parameter("post_feedforward_layernorm_2.weight", {hidden_});
    gate_up_ = bind_weight("experts.gate_up_proj", weights::Weight(rt, {count, 2 * width_, hidden_}, dtype, 0, ep.ep_rank, ep.ep_size));
    down_ = bind_weight("experts.down_proj", weights::Weight(rt, {count, hidden_, width_}, dtype, 0, ep.ep_rank, ep.ep_size));
    // Bound the packed gate/up gather independently of prefill length.
    constexpr size_t budget = 256 * 1024 * 1024;
    batch_ = std::max<size_t>(1, budget / gate_up_->element_size() / hidden_ / width_ / 2 / top_k_);
    if (ep.ep_size > 1) {
        comm_ = rank.comm;
        std::vector<int64_t> local_ids(count);
        std::vector<int64_t> owned(count);
        for (size_t e = placement.local_expert_start; e < placement.local_expert_end; ++e) {
            local_ids[e] = placement.global_to_local(e);
            owned[e] = 1;
        }
        local_ids_ = placement_table(rt, std::move(local_ids), DataType::kInt64);
        ownership_ = placement_table(rt, std::move(owned), DataType::kInt64);
        std::vector<int64_t> rows(batch_ * top_k_);
        std::iota(rows.begin(), rows.end(), 1);
        route_rows_ = placement_table(rt, std::move(rows), DataType::kInt64);
    }
}

Tensor Gemma4MoE::experts(Runtime &rt, const Tensor &input, const Tensor &indices, const Tensor &weights) const {
    const auto tokens = input->size(0);
    const auto dtype = input->dtype();
    auto output = Tensor::empty(rt, {tokens, hidden_}, DataType::kFloat32);
    for (size_t start = 0; start < tokens; start += batch_) {
        const auto count = std::min(batch_, tokens - start);
        const auto routes = count * top_k_;
        auto global_ids = indices->narrow({{0, start, count}})->view({routes});
        auto ids = comm_ ? gather(rt, local_ids_, global_ids) : global_ids;
        auto x = input->narrow({{0, start, count}})->view({count, 1, hidden_});
        const size_t tiles = tile_offsets_->numel();
        auto offsets = Tensor::empty(rt, {routes, tiles}, DataType::kInt64);
        run<infini::ops::Add>(rt, tile_offsets_, ids->view({routes, 1}), static_cast<double>(tiles), offsets);
        auto tile_ids = offsets->view({routes * tiles});
        auto packed = select_matrices(rt, gate_up_, tile_ids, tiles);
        auto pair = gemm(rt, x, packed->view({count, top_k_ * 2 * width_, hidden_})->permute({0, 2, 1}))
                        ->view({routes, 2 * width_});
        packed = Tensor{};
        auto gate = pair->narrow({{1, 0, width_}})->contiguous(rt);
        auto up = pair->narrow({{1, width_, width_}})->contiguous(rt);
        auto activated = Tensor::empty(rt, gate->shape(), dtype);
        run<infini::ops::Gelu>(rt, gate, std::string("tanh"), activated);
        auto gated = multiply(rt, activated, up)->view({routes, 1, width_});
        auto down = select_matrices(rt, down_, tile_ids, tiles);
        auto values = gemm(rt, gated, down->view({routes, hidden_, width_})->permute({0, 2, 1}));
        if (comm_) {
            // Select a zero row before weighting. Only integer indices are masked:
            // multiplying a remote placeholder's NaN or infinity by zero is unsafe.
            auto owned = gather(rt, ownership_, global_ids);
            auto rows = multiply(rt, route_rows_->narrow({{0, 0, routes}}), owned);
            auto table = Tensor::empty(rt, {routes + 1, hidden_}, dtype);
            auto zero = table->narrow({{0, 0, 1}});
            run<infini::ops::Fill>(rt, zero, 0., zero);
            table->narrow({{0, 1, routes}})->copy_from(rt, values->view({routes, hidden_}));
            auto selected = Tensor::empty(rt, {routes, hidden_}, dtype);
            run<infini::ops::Embedding>(rt, rows, table, selected);
            values = selected->view({routes, 1, hidden_});
        }
        auto coeff = weights->narrow({{0, start, count}})->view({routes, 1, 1});
        auto weighted = multiply(rt, cast(rt, values, DataType::kFloat32), coeff);
        auto dst = output->narrow({{0, start, count}});
        run<infini::ops::Sum>(rt, weighted->view({count, top_k_, hidden_}),
                              std::optional<std::vector<int64_t>>{{1}}, false, std::optional<infini::ops::DataType>{}, dst);
    }
    if (comm_) {
        engine::distributed::allreduce_(rt, output, output, infinicclSum, comm_);
    }
    return cast(rt, output, dtype);
}

Tensor Gemma4MoE::forward(Runtime &rt, const Tensor &residual, const Tensor &shared) const {
    auto flat = residual->view({residual->numel() / hidden_, hidden_});
    auto norm = router_norm_.forward(rt, flat);
    auto scaled = multiply(rt, norm, scale_);
    auto router_input = cast(rt, multiply(rt, cast(rt, scaled, DataType::kFloat32), 1.0 / std::sqrt(double(hidden_))), flat->dtype());
    auto scores = gemm(rt, router_input, projection_->permute({1, 0}));
    auto weights = Tensor::empty(rt, {flat->size(0), top_k_}, DataType::kFloat32);
    auto ids = Tensor::empty(rt, weights->shape(), DataType::kInt64);
    auto scratch = Tensor::empty(rt, weights->shape(), DataType::kInt32);
    run<infini::ops::TopkSoftmax>(rt, scores, std::optional<Tensor>{}, std::optional<Tensor>{}, true, weights, ids, scratch);
    auto factors = cast(rt, expert_scale_, DataType::kFloat32);
    weights = multiply(rt, weights, gather(rt, factors, ids));
    auto routed = experts(rt, rms_norm(rt, flat, pre_routed_, eps_), ids, weights);
    auto shared_out = rms_norm(rt, shared, post_shared_, eps_);
    return add(rt, shared_out, rms_norm(rt, routed, post_routed_, eps_)->view(shared->shape()));
}

} // namespace infinilm::models::gemma4
