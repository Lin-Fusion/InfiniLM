#pragma once
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
namespace infinilm::models::gemma4 {
class Gemma4AudioEncoder : public weights::ModelWeights {
public:
    Gemma4AudioEncoder(runtime::Runtime &, const Gemma4AudioConfig &, runtime::DataType);
    runtime::Tensor forward(runtime::Runtime &, const runtime::Tensor &) const;

private:
    Gemma4AudioConfig cfg_;
    runtime::Tensor positions_;
};
} // namespace infinilm::models::gemma4
