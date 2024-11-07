#pragma once

#include "network.h"
#include "st_alphazero_network.h"
#include "st_muzero_network.h"
#include <memory>
#include <string>

namespace stochastic {

inline std::shared_ptr<minizero::network::Network> createNetwork(const std::string& nn_file_name, const int gpu_id)
{
    minizero::network::Network base_network;
    base_network.loadModel(nn_file_name, -1);

    std::shared_ptr<minizero::network::Network> network;
    if (base_network.getNetworkTypeName() == "alphazero") {
        network = std::make_shared<STAlphaZeroNetwork>();
        std::dynamic_pointer_cast<STAlphaZeroNetwork>(network)->loadModel(nn_file_name, gpu_id);
    } else if (base_network.getNetworkTypeName() == "muzero" || base_network.getNetworkTypeName() == "muzero_atari") {
        network = std::make_shared<STMuZeroNetwork>();
        std::dynamic_pointer_cast<STMuZeroNetwork>(network)->loadModel(nn_file_name, gpu_id);
    } else {
        // should not be here
        assert(false);
    }

    return network;
}

} // namespace stochastic
