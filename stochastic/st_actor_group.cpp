#include "st_actor_group.h"
#include <algorithm>
#include <memory>

namespace stochastic {

using namespace minizero;
using namespace minizero::actor;
using namespace minizero::network;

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

} // namespace stochastic
