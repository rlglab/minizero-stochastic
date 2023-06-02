#pragma once

#include "st_mcts.h"
#include "zero_actor.h"
#include <memory>
#include <vector>

namespace stochastic {

class STActor : public minizero::actor::ZeroActor {
public:
    STActor(uint64_t tree_node_size)
        : minizero::actor::ZeroActor(tree_node_size)
    {
    }

    void beforeNNEvaluation() override;
    void afterNNEvaluation(const std::shared_ptr<minizero::network::NetworkOutput>& network_output) override;

    std::shared_ptr<minizero::actor::Search> createSearch() override { return std::make_shared<STMCTS>(tree_node_size_); }
    std::shared_ptr<STMCTS> getMCTS() { return std::static_pointer_cast<STMCTS>(search_); }
    const std::shared_ptr<STMCTS> getMCTS() const { return std::static_pointer_cast<STMCTS>(search_); }

protected:
    std::vector<minizero::actor::MCTS::ActionCandidate> calculateAlphaZeroChanceEvent(const Environment& env_transition);
    Environment getEnvironmentTransition(const std::vector<minizero::actor::MCTSNode*>& node_path) override;
};

} // namespace stochastic
