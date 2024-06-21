#include "st_actor_group.h"
#include "st_create_network.h"
#include <algorithm>
#include <memory>
#include <torch/cuda.h>

namespace stochastic {

using namespace minizero;
using namespace minizero::actor;
using namespace minizero::network;

void STSlaveThread::doGPUJob()
{
    if (id_ >= static_cast<int>(getSharedData()->networks_.size())) { return; }

    std::shared_ptr<Network>& network = getSharedData()->networks_[id_];
    if (network->getNetworkTypeName() == "alphazero") {
        std::shared_ptr<STAlphaZeroNetwork> az_network = std::static_pointer_cast<STAlphaZeroNetwork>(network);
        if (az_network->getBatchSize() > 0) { getSharedData()->network_outputs_[id_] = az_network->forward(); }
    } else if (network->getNetworkTypeName() == "muzero" || network->getNetworkTypeName() == "muzero_atari") {
        // TODO: MuZero
        assert(false);
    }
}

void STActorGroup::createActors()
{
    assert(getSharedData()->networks_.size() > 0);
    std::shared_ptr<Network>& network = getSharedData()->networks_[0];
    uint64_t tree_node_size = static_cast<uint64_t>(config::actor_num_simulation + 1) * std::max(network->getActionSize(), Environment().getMaxChanceEventSize());
    for (int i = 0; i < config::zero_num_parallel_games; ++i) {
        getSharedData()->actors_.emplace_back(std::make_shared<STActor>(tree_node_size));
        getSharedData()->actors_.back()->setNetwork(getSharedData()->networks_[i % getSharedData()->networks_.size()]);
        getSharedData()->actors_.back()->reset();
    }
}

void STActorGroup::createNeuralNetworks()
{
    int num_networks = std::min(static_cast<int>(torch::cuda::device_count()), config::zero_num_parallel_games);
    assert(num_networks > 0);
    getSharedData()->networks_.resize(num_networks);
    getSharedData()->network_outputs_.resize(num_networks);
    for (int gpu_id = 0; gpu_id < num_networks; ++gpu_id) {
        getSharedData()->networks_[gpu_id] = createNetwork(config::nn_file_name, gpu_id);
    }
}

} // namespace stochastic
