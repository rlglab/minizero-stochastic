#pragma once

#include "st_create_network.h"
#include "st_mcts.h"
#include "zero_actor.h"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace stochastic {

class STActor : public minizero::actor::ZeroActor {
public:
    STActor(uint64_t tree_node_size)
        : minizero::actor::ZeroActor(tree_node_size), alphazero_network_(nullptr), muzero_network_(nullptr), game_index_(0) {}

    void reset() override;
    void resetSearch() override;
    void beforeNNEvaluation() override;
    void afterNNEvaluation(const std::shared_ptr<minizero::network::NetworkOutput>& network_output) override;

    void setNetwork(const std::shared_ptr<minizero::network::Network>& network) override;
    std::string getRecord(const std::unordered_map<std::string, std::string>& tags = {}) const override;
    std::shared_ptr<minizero::actor::Search> createSearch() override { return std::make_shared<STMCTS>(tree_node_size_); }
    std::shared_ptr<STMCTS> getMCTS() { return std::static_pointer_cast<STMCTS>(search_); }
    const std::shared_ptr<STMCTS> getMCTS() const { return std::static_pointer_cast<STMCTS>(search_); }

protected:
    std::vector<minizero::actor::MCTS::ActionCandidate> calculateAlphaZeroChanceEvent(const Environment& env_transition);
    std::vector<minizero::actor::MCTS::ActionCandidate> calculateMuZeroChanceEvent(minizero::actor::MCTSNode* leaf_node, const std::shared_ptr<minizero::network::MuZeroNetworkOutput>& muzero_output);
    Environment getEnvironmentTransition(const std::vector<minizero::actor::MCTSNode*>& node_path) override;

    std::shared_ptr<STAlphaZeroNetwork> alphazero_network_;
    std::shared_ptr<STMuZeroNetwork> muzero_network_;
    int game_index_;
};

} // namespace stochastic
