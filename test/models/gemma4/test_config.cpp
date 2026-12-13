// Read the unmodified Gemma4TextConfig JSON fixture documented in gemma4-c550.md.
#include "models/gemma4/gemma4_config.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>

using namespace infinilm::models::gemma4;
using nlohmann::json;

static Gemma4ParsedConfig parse(const json &text) {
    infinilm::config::ModelConfig model;
    model.get_config_json()["text_config"] = text;
    return parse_gemma4_config(model);
}

template <class F>
void expect_invalid(F check) {
    try {
        check();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Invalid Gemma4 configuration accepted");
}

int main() {
    json text;
    std::cin >> text;
    const auto config = parse(text);
    assert(config.layers.size() == 3);
    assert(config.layers[0].head_dim == 128 && config.layers[0].num_kv_heads == 1);
    assert(config.layers[1].head_dim == 64 && config.layers[1].num_kv_heads == 2);
    assert(config.layers[2].head_dim == 128 && config.layers[2].num_kv_heads == 1);
    assert(config.hidden_size_per_layer_input == 0 && !config.enable_moe_block);
    auto routed = text;
    routed["enable_moe_block"] = true;
    routed["num_experts"] = 9;
    routed["top_k_experts"] = 3;
    routed["moe_intermediate_size"] = 97;
    const auto moe = parse(routed);
    assert(moe.enable_moe_block && moe.num_experts == 9 && moe.top_k_experts == 3);
    assert(moe.moe_intermediate_size == 97 && moe.hidden_size_per_layer_input == 0);
    assert(moe.layers.front().intermediate_size == config.layers.front().intermediate_size);
    for (const char *field : {"num_experts", "top_k_experts", "moe_intermediate_size"}) {
        auto invalid = routed;
        invalid.erase(field);
        expect_invalid([&] { parse(invalid); });
        for (const json &value : json::array({true, 1.5, 0, -1, "1"})) {
            invalid[field] = value;
            expect_invalid([&] { parse(invalid); });
        }
    }
    routed["top_k_experts"] = routed["num_experts"];
    assert(parse(routed).top_k_experts == moe.num_experts);
    routed["top_k_experts"] = 10;
    expect_invalid([&] { parse(routed); });
    routed["enable_moe_block"] = "false";
    expect_invalid([&] { parse(routed); });
    const auto &kv = config.layers[1];
    assert(kv.kv_shards(1) == 1 && kv.kv_shards(2) == 2 && kv.kv_shards(4) == 2);
    expect_invalid([&] { kv.kv_shards(3); });
    expect_invalid([&] { kv.kv_shards(0); });

    text["per_layer_config"]["2"]["head_dim"] = 96;
    assert(parse(text).layers[2].head_dim == 96);
    text["num_kv_shared_layers"] = 1;
    expect_invalid([&] { parse(text); });
    text["per_layer_config"]["2"]["head_dim"] = 128;
    assert(parse(text).layers[2].kv_source_layer_idx == 0);
    for (const json &value : json::array({true, 0.5, -1, "1"})) {
        text["num_kv_shared_layers"] = value;
        expect_invalid([&] { parse(text); });
    }
    text.erase("num_kv_shared_layers");
    text.erase("hidden_size_per_layer_input");
    text.erase("vocab_size_per_layer_input");
    text.erase("per_layer_config");
    const auto defaults = parse(text);
    assert(defaults.layers[0].head_dim == 512);
    assert(defaults.hidden_size_per_layer_input == 256 && defaults.vocab_size_per_layer_input == 262144);
    for (const auto &invalid : {"3", "-1", "01", "other"}) {
        text["per_layer_config"] = {{invalid, {{"head_dim", 64}}}};
        expect_invalid([&] { parse(text); });
    }
    for (const json &entry : json::array({{{"unknown", 1}}, {{"head_dim", 3}}, {{"head_dim", 2.5}}, {{"num_key_value_heads", 3}}})) {
        text["per_layer_config"] = {{"1", entry}};
        expect_invalid([&] { parse(text); });
    }
}
