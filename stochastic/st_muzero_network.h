#pragma once

#include "muzero_network.h"
#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace stochastic {

class STMuZeroNetworkOutput : public minizero::network::MuZeroNetworkOutput {
public:
    float afterstate_value_;
    std::vector<float> chance_;
    std::vector<float> chance_logits_;
    std::vector<float> hidden_afterstate_;

    STMuZeroNetworkOutput(int policy_size, int hidden_state_size, int chance_event_size)
        : MuZeroNetworkOutput(policy_size, hidden_state_size)
    {
        afterstate_value_ = 0.0f;
        chance_.resize(chance_event_size, 0.0f);
        chance_logits_.resize(chance_event_size, 0.0f);
        hidden_afterstate_.resize(hidden_state_size, 0.0f);
    }
};

class STMuZeroNetwork : public minizero::network::MuZeroNetwork {
public:
    STMuZeroNetwork()
        : MuZeroNetwork()
    {
        num_chance_event_feature_channels_ = -1;
        chance_event_size_ = -1;
        recurrent_state_input_batch_id_.clear();
        recurrent_afterstate_input_batch_id_.clear();
        recurrent_state_tensor_feature_input_.clear();
        recurrent_state_tensor_feature_input_.reserve(kReserved_batch_size);
        recurrent_state_tensor_action_input_.clear();
        recurrent_state_tensor_action_input_.reserve(kReserved_batch_size);
        recurrent_afterstate_tensor_feature_input_.clear();
        recurrent_afterstate_tensor_feature_input_.reserve(kReserved_batch_size);
        recurrent_afterstate_tensor_event_input_.clear();
        recurrent_afterstate_tensor_event_input_.reserve(kReserved_batch_size);
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        MuZeroNetwork::loadModel(nn_file_name, gpu_id);

        recurrent_state_input_batch_id_.clear();
        recurrent_afterstate_input_batch_id_.clear();
        std::vector<torch::jit::IValue> dummy;
        num_chance_event_feature_channels_ = network_.get_method("get_num_chance_event_feature_channels")(dummy).toInt();
        chance_event_size_ = network_.get_method("get_chance_event_size")(dummy).toInt();
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << MuZeroNetwork::toString();
        oss << "Number of chance event feature channels: " << num_chance_event_feature_channels_ << std::endl;
        oss << "Chance event size: " << chance_event_size_ << std::endl;
        return oss.str();
    }

    int pushBackRecurrentData(std::vector<float> features, std::vector<float> actions)
    {
        assert(getNumActionFeatureChannels() != getNumChanceEventFeatureChannels());
        if (static_cast<int>(actions.size()) == getNumActionFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth()) {
            return pushBackRecurrentStateData(features, actions);
        } else if (static_cast<int>(actions.size()) == getNumChanceEventFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth()) {
            return pushBackRecurrentAfterstateData(features, actions);
        }
        assert(false);
        return -1;
    }

    int pushBackRecurrentStateData(std::vector<float> features, std::vector<float> actions)
    {
        assert(static_cast<int>(features.size()) == getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());
        assert(static_cast<int>(actions.size()) == getNumActionFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        int index, input_index;
        {
            std::lock_guard<std::mutex> lock(recurrent_mutex_);
            index = recurrent_input_batch_size_++;
            input_index = recurrent_state_input_batch_id_.size();
            recurrent_state_input_batch_id_.push_back(index);
            recurrent_state_tensor_feature_input_.resize(recurrent_state_input_batch_id_.size());
            recurrent_state_tensor_action_input_.resize(recurrent_state_input_batch_id_.size());
        }
        recurrent_state_tensor_feature_input_[input_index] = torch::from_blob(features.data(), {1, getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
        recurrent_state_tensor_action_input_[input_index] = torch::from_blob(actions.data(), {1, getNumActionFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
        return index;
    }

    int pushBackRecurrentAfterstateData(std::vector<float> features, std::vector<float> events)
    {
        assert(static_cast<int>(features.size()) == getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());
        assert(static_cast<int>(events.size()) == getNumChanceEventFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        int index, input_index;
        {
            std::lock_guard<std::mutex> lock(recurrent_mutex_);
            index = recurrent_input_batch_size_++;
            input_index = recurrent_afterstate_input_batch_id_.size();
            recurrent_afterstate_input_batch_id_.push_back(index);
            recurrent_afterstate_tensor_feature_input_.resize(recurrent_afterstate_input_batch_id_.size());
            recurrent_afterstate_tensor_event_input_.resize(recurrent_afterstate_input_batch_id_.size());
        }
        recurrent_afterstate_tensor_feature_input_[input_index] = torch::from_blob(features.data(), {1, getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
        recurrent_afterstate_tensor_event_input_[input_index] = torch::from_blob(events.data(), {1, getNumChanceEventFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
        return index;
    }

    inline std::vector<std::shared_ptr<minizero::network::NetworkOutput>> initialInference()
    {
        assert(initial_input_batch_size_ > 0);
        auto outputs = forward("initial_inference", {torch::cat(initial_tensor_input_).to(getDevice())}, initial_input_batch_size_);
        initial_tensor_input_.clear();
        initial_tensor_input_.reserve(kReserved_batch_size);
        initial_input_batch_size_ = 0;
        return outputs;
    }

    inline std::vector<std::shared_ptr<minizero::network::NetworkOutput>> recurrentInference()
    {
        assert(recurrent_input_batch_size_ > 0 && recurrent_input_batch_size_ == static_cast<int>(recurrent_state_input_batch_id_.size() + recurrent_afterstate_input_batch_id_.size()));
        std::vector<std::shared_ptr<minizero::network::NetworkOutput>> outputs(recurrent_input_batch_size_);
        if (recurrent_state_input_batch_id_.size()) {
            auto state_outputs = forward("recurrent_inference_state",
                                         {{torch::cat(recurrent_state_tensor_feature_input_).to(getDevice())}, {torch::cat(recurrent_state_tensor_action_input_).to(getDevice())}},
                                         recurrent_state_input_batch_id_.size());
            for (size_t i = 0; i < recurrent_state_input_batch_id_.size(); i++) { outputs[recurrent_state_input_batch_id_[i]] = state_outputs[i]; }
            recurrent_state_tensor_feature_input_.clear();
            recurrent_state_tensor_feature_input_.reserve(kReserved_batch_size);
            recurrent_state_tensor_action_input_.clear();
            recurrent_state_tensor_action_input_.reserve(kReserved_batch_size);
            recurrent_state_input_batch_id_.clear();
        }
        if (recurrent_afterstate_input_batch_id_.size()) {
            auto afterstate_outputs = forward("recurrent_inference_afterstate",
                                              {{torch::cat(recurrent_afterstate_tensor_feature_input_).to(getDevice())}, {torch::cat(recurrent_afterstate_tensor_event_input_).to(getDevice())}},
                                              recurrent_afterstate_input_batch_id_.size());
            for (size_t i = 0; i < recurrent_afterstate_input_batch_id_.size(); i++) { outputs[recurrent_afterstate_input_batch_id_[i]] = afterstate_outputs[i]; }
            recurrent_afterstate_tensor_feature_input_.clear();
            recurrent_afterstate_tensor_feature_input_.reserve(kReserved_batch_size);
            recurrent_afterstate_tensor_event_input_.clear();
            recurrent_afterstate_tensor_event_input_.reserve(kReserved_batch_size);
            recurrent_afterstate_input_batch_id_.clear();
        }
        recurrent_input_batch_size_ = 0;
        return outputs;
    }

    inline int getNumChanceEventFeatureChannels() const { return num_chance_event_feature_channels_; }
    inline int getChanceEventSize() const { return chance_event_size_; }

protected:
    std::vector<std::shared_ptr<minizero::network::NetworkOutput>> forward(const std::string& method, const std::vector<torch::jit::IValue>& inputs, int batch_size)
    {
        assert(network_.find_method(method));

        auto forward_result = network_.get_method(method)(inputs).toGenericDict();
        auto get_forward_result = [&](const std::string& tag) {
            return (forward_result.contains(tag) ? forward_result.at(tag).toTensor().to(at::kCPU) : torch::zeros(0));
        };

        auto policy_output = get_forward_result("policy");
        auto policy_logits_output = get_forward_result("policy_logit");
        auto value_output = get_forward_result("value");
        auto reward_output = get_forward_result("reward");
        auto hidden_state_output = get_forward_result("hidden_state");

        auto chance_output = get_forward_result("chance");
        auto chance_logits_output = get_forward_result("chance_logit");
        auto afterstate_value_output = get_forward_result("afterstate_value");
        auto hidden_afterstate_output = get_forward_result("hidden_afterstate");

        bool is_state = forward_result.contains("hidden_state");
        bool is_afterstate = forward_result.contains("hidden_afterstate");
        if (is_state) {
            assert(policy_output.numel() == batch_size * getActionSize());
            assert(policy_logits_output.numel() == batch_size * getActionSize());
            assert(value_output.numel() == batch_size * ((getNetworkTypeName() == "muzero_atari" || getDiscreteValueSize() > 1) ? getDiscreteValueSize() : 1));
            assert(!forward_result.contains("reward") || (forward_result.contains("reward") && reward_output.numel() == batch_size * getDiscreteValueSize()));
            assert(hidden_state_output.numel() == batch_size * getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());
        } else if (is_afterstate) {
            assert(chance_output.numel() == batch_size * getChanceEventSize());
            assert(chance_logits_output.numel() == batch_size * getChanceEventSize());
            assert(afterstate_value_output.numel() == batch_size * ((getNetworkTypeName() == "muzero_atari" || getDiscreteValueSize() > 1) ? getDiscreteValueSize() : 1));
            assert(!forward_result.contains("reward") || (forward_result.contains("reward") && reward_output.numel() == batch_size * getDiscreteValueSize()));
            assert(hidden_afterstate_output.numel() == batch_size * getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());
        } else {
            assert(false);
        }

        const int policy_size = getActionSize(), chance_event_size = getChanceEventSize(), discrete_value_size = getDiscreteValueSize();
        const int hidden_state_size = getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        auto calculateDiscreteValue = [=](float* begin, float* end) -> float {
            float sum = 0.0f;
            int start_value = -discrete_value_size / 2;
            while (begin != end) { sum += *(begin++) * start_value++; }
            return minizero::utils::invertValue(sum);
        };
        std::vector<std::shared_ptr<minizero::network::NetworkOutput>> network_outputs;
        for (int i = 0; i < batch_size; ++i) {
            network_outputs.emplace_back(std::make_shared<STMuZeroNetworkOutput>(policy_size, hidden_state_size, chance_event_size));
            auto muzero_network_output = std::static_pointer_cast<STMuZeroNetworkOutput>(network_outputs.back());
            if (is_state) {
                std::copy(policy_output.data_ptr<float>() + i * policy_size,
                          policy_output.data_ptr<float>() + (i + 1) * policy_size,
                          muzero_network_output->policy_.begin());
                std::copy(policy_logits_output.data_ptr<float>() + i * policy_size,
                          policy_logits_output.data_ptr<float>() + (i + 1) * policy_size,
                          muzero_network_output->policy_logits_.begin());
                std::copy(hidden_state_output.data_ptr<float>() + i * hidden_state_size,
                          hidden_state_output.data_ptr<float>() + (i + 1) * hidden_state_size,
                          muzero_network_output->hidden_state_.begin());
                if (discrete_value_size > 1) {
                    muzero_network_output->value_ = calculateDiscreteValue(value_output.data_ptr<float>() + i * discrete_value_size,
                                                                           value_output.data_ptr<float>() + (i + 1) * discrete_value_size);
                } else {
                    muzero_network_output->value_ = value_output[i].item<float>();
                }
                if (forward_result.contains("reward")) {
                    muzero_network_output->reward_ = calculateDiscreteValue(reward_output.data_ptr<float>() + i * discrete_value_size,
                                                                            reward_output.data_ptr<float>() + (i + 1) * discrete_value_size);
                }
            } else if (is_afterstate) {
                std::copy(chance_output.data_ptr<float>() + i * chance_event_size,
                          chance_output.data_ptr<float>() + (i + 1) * chance_event_size,
                          muzero_network_output->chance_.begin());
                std::copy(chance_logits_output.data_ptr<float>() + i * chance_event_size,
                          chance_logits_output.data_ptr<float>() + (i + 1) * chance_event_size,
                          muzero_network_output->chance_logits_.begin());
                std::copy(hidden_afterstate_output.data_ptr<float>() + i * hidden_state_size,
                          hidden_afterstate_output.data_ptr<float>() + (i + 1) * hidden_state_size,
                          muzero_network_output->hidden_afterstate_.begin());
                if (discrete_value_size > 1) {
                    muzero_network_output->afterstate_value_ = calculateDiscreteValue(afterstate_value_output.data_ptr<float>() + i * discrete_value_size,
                                                                                      afterstate_value_output.data_ptr<float>() + (i + 1) * discrete_value_size);
                } else {
                    muzero_network_output->afterstate_value_ = afterstate_value_output[i].item<float>();
                }
                if (forward_result.contains("reward")) {
                    muzero_network_output->reward_ = calculateDiscreteValue(reward_output.data_ptr<float>() + i * discrete_value_size,
                                                                            reward_output.data_ptr<float>() + (i + 1) * discrete_value_size);
                }
            }
        }

        return network_outputs;
    }

    int num_chance_event_feature_channels_;
    int chance_event_size_;
    std::vector<int> recurrent_state_input_batch_id_;
    std::vector<int> recurrent_afterstate_input_batch_id_;
    std::vector<torch::Tensor> recurrent_state_tensor_feature_input_;
    std::vector<torch::Tensor> recurrent_state_tensor_action_input_;
    std::vector<torch::Tensor> recurrent_afterstate_tensor_feature_input_;
    std::vector<torch::Tensor> recurrent_afterstate_tensor_event_input_;
};

} // namespace stochastic
