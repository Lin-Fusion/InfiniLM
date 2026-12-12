#pragma once
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"

namespace infinilm::models::gemma4 {

class Gemma4VisionEncoder : public weights::ModelWeights {
public:
    Gemma4VisionEncoder(runtime::Runtime &, const Gemma4VisionConfig &, runtime::DataType);
    runtime::Tensor forward(runtime::Runtime &, const std::vector<runtime::Tensor> &grids, const std::vector<runtime::Tensor> &positions, const std::vector<size_t> &ranges) const;

private:
    Gemma4VisionConfig cfg_;
    Gemma4RotaryEmbedding rope_;
    Gemma4ScaleFreeRMSNorm value_norm_;
};

class Gemma4MediaProjector : public weights::ModelWeights {
public:
    Gemma4MediaProjector(runtime::Runtime &, size_t in, size_t out, double eps, runtime::DataType);
    runtime::Tensor forward(runtime::Runtime &, const runtime::Tensor &) const;

private:
    Gemma4ScaleFreeRMSNorm norm_;
    runtime::Tensor weight_;
};
} // namespace infinilm::models::gemma4
