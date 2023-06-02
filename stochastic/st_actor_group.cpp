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
    getSharedData()->game_index_ = 0;
    getSharedData()->actors_game_index_.resize(config::actor_num_parallel_games);
    for (size_t actor_id = 0; actor_id < getSharedData()->actors_.size(); ++actor_id) { getSharedData()->resetActor(actor_id); }
    for (int i = 0; i < config::actor_num_parallel_games; ++i) {
        getSharedData()->actors_.emplace_back(std::make_shared<STActor>(tree_node_size));
        getSharedData()->actors_.back()->setNetwork(getSharedData()->networks_[i % getSharedData()->networks_.size()]);
        getSharedData()->actors_.back()->reset();
    }
}

} // namespace stochastic
