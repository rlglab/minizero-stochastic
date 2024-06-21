#pragma once

#include "alphazero_network.h"
#include <algorithm>
#include <memory>
#include <vector>

namespace stochastic {

class STAlphaZeroNetworkOutput : public minizero::network::AlphaZeroNetworkOutput {
public:
    float afterstate_value_;

    STAlphaZeroNetworkOutput(int policy_size)
        : AlphaZeroNetworkOutput(policy_size)
    {
        afterstate_value_ = 0.0f;
    }
};

class STAlphaZeroNetwork : public minizero::network::AlphaZeroNetwork {
public:
    STAlphaZeroNetwork()
        : AlphaZeroNetwork() {}

    std::vector<std::shared_ptr<minizero::network::NetworkOutput>> forward()
    {
        assert(batch_size_ > 0);
        auto forward_result = network_.forward(std::vector<torch::jit::IValue>{torch::cat(tensor_input_).to(getDevice())}).toGenericDict();

        auto policy_output = forward_result.at("policy").toTensor().to(at::kCPU);
        auto policy_logits_output = forward_result.at("policy_logit").toTensor().to(at::kCPU);
        auto value_output = forward_result.at("value").toTensor().to(at::kCPU);
        auto afterstate_value_output = forward_result.at("afterstate_value").toTensor().to(at::kCPU);
        assert(policy_output.numel() == batch_size_ * getActionSize());
        assert(policy_logits_output.numel() == batch_size_ * getActionSize());
        assert(value_output.numel() == batch_size_ * getDiscreteValueSize());
        assert(afterstate_value_output.numel() == batch_size_ * getDiscreteValueSize());

        const int policy_size = getActionSize();
        std::vector<std::shared_ptr<minizero::network::NetworkOutput>> network_outputs;
        for (int i = 0; i < batch_size_; ++i) {
            network_outputs.emplace_back(std::make_shared<STAlphaZeroNetworkOutput>(policy_size));
            auto alphazero_network_output = std::static_pointer_cast<STAlphaZeroNetworkOutput>(network_outputs.back());

            // state policy & policy logits
            std::copy(policy_output.data_ptr<float>() + i * policy_size,
                      policy_output.data_ptr<float>() + (i + 1) * policy_size,
                      alphazero_network_output->policy_.begin());
            std::copy(policy_logits_output.data_ptr<float>() + i * policy_size,
                      policy_logits_output.data_ptr<float>() + (i + 1) * policy_size,
                      alphazero_network_output->policy_logits_.begin());

            // state value
            if (getDiscreteValueSize() == 1) {
                alphazero_network_output->value_ = value_output[i].item<float>();
            } else {
                int start_value = -getDiscreteValueSize() / 2;
                alphazero_network_output->value_ = std::accumulate(value_output.data_ptr<float>() + i * getDiscreteValueSize(),
                                                                   value_output.data_ptr<float>() + (i + 1) * getDiscreteValueSize(),
                                                                   0.0f,
                                                                   [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                alphazero_network_output->value_ = minizero::utils::invertValue(alphazero_network_output->value_);
            }

            // afterstate value
            if (getDiscreteValueSize() == 1) {
                alphazero_network_output->afterstate_value_ = afterstate_value_output[i].item<float>();
            } else {
                int start_value = -getDiscreteValueSize() / 2;
                alphazero_network_output->afterstate_value_ = std::accumulate(afterstate_value_output.data_ptr<float>() + i * getDiscreteValueSize(),
                                                                              afterstate_value_output.data_ptr<float>() + (i + 1) * getDiscreteValueSize(),
                                                                              0.0f,
                                                                              [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                alphazero_network_output->afterstate_value_ = minizero::utils::invertValue(alphazero_network_output->afterstate_value_);
            }
        }
        clear();
        return network_outputs;
    }
};

} // namespace stochastic
