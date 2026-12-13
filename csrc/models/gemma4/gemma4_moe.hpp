#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"

namespace infinilm::models::gemma4 {

// The shared MLP lives in the decoder. Only the routed branch owns
// an expert axis, and only that axis is sharded for local-allreduce.
class Gemma4MoE : public weights::ModelWeights {
public:
    Gemma4MoE(runtime::Runtime &rt, const Gemma4ParsedConfig &config,
              const engine::distributed::RankInfo &rank, runtime::DataType dtype);
    runtime::Tensor forward(runtime::Runtime &rt, const runtime::Tensor &residual,
                            const runtime::Tensor &shared) const;

private:
    runtime::Tensor experts(runtime::Runtime &rt, const runtime::Tensor &input,
                            const runtime::Tensor &indices, const runtime::Tensor &weights) const;
    size_t hidden_, width_, top_k_, batch_;
    Gemma4ScaleFreeRMSNorm router_norm_;
    runtime::Tensor scale_, projection_, expert_scale_, gate_up_, down_;
    runtime::Tensor pre_routed_, post_shared_, post_routed_;
    float eps_;
    infinicclComm_t comm_{};
    runtime::Tensor local_ids_, ownership_, route_rows_, tile_offsets_;
};

} // namespace infinilm::models::gemma4
