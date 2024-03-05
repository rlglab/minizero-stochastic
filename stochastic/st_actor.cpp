#include "st_actor.h"
#include <algorithm>
#include <memory>
#include <vector>

namespace stochastic {

using namespace minizero;
using namespace minizero::actor;
using namespace minizero::network;

void STActor::beforeNNEvaluation()
{
    nn_evaluation_batch_id_ = -1;
    mcts_search_data_.node_path_ = selection();
    if (alphazero_network_) {
        MCTSNode* leaf_node = mcts_search_data_.node_path_.back();
        Environment env_transition = getEnvironmentTransition(mcts_search_data_.node_path_);
        if (static_cast<STMCTSNode*>(leaf_node)->getNodeType() == NodeType::kDicisionNode) {
            feature_rotation_ = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
            nn_evaluation_batch_id_ = alphazero_network_->pushBack(env_transition.getFeatures(feature_rotation_));
        } else {
            nn_evaluation_batch_id_ = 0; // TODO: fix this
        }
    } else if (muzero_network_) {
        // TODO
    } else {
        assert(false);
    }
}

void STActor::afterNNEvaluation(const std::shared_ptr<NetworkOutput>& network_output)
{
    const std::vector<MCTSNode*>& node_path = mcts_search_data_.node_path_;
    MCTSNode* leaf_node = node_path.back();
    if (alphazero_network_) {
        Environment env_transition = getEnvironmentTransition(node_path);
        if (!env_transition.isTerminal()) {
            if (static_cast<STMCTSNode*>(leaf_node)->getNodeType() == NodeType::kDicisionNode) { // action policy from network
                std::shared_ptr<AlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<AlphaZeroNetworkOutput>(network_output);
                getMCTS()->expand(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_));
                getMCTS()->backup(node_path, alphazero_output->value_, env_transition.getReward());
            } else { // chance event from environment
                getMCTS()->expand(leaf_node, calculateAlphaZeroChanceEvent(env_transition));
                getMCTS()->backup(node_path, node_path[node_path.size() - 2]->getValue() - env_transition.getReward(), env_transition.getReward()); // TODO
            }
        } else {
            getMCTS()->backup(node_path, 0, env_transition.getReward()); // TODO
        }
    } else if (muzero_network_) {
        // TODO
    } else {
        assert(false);
    }
    if (leaf_node == getMCTS()->getRootNode()) { addNoiseToNodeChildren(leaf_node); }
    if (isSearchDone()) { handleSearchDone(); }
    if (config::actor_use_gumbel) { gumbel_zero_.sequentialHalving(getMCTS()); }
}

std::vector<MCTS::ActionCandidate> STActor::calculateAlphaZeroChanceEvent(const Environment& env_transition)
{
    assert(alphazero_network_);
    std::vector<MCTS::ActionCandidate> chance_events;
    for (Action event : env_transition.getLegalChanceEvents()) {
        chance_events.push_back(MCTS::ActionCandidate(event, env_transition.getChanceEventProbability(event), 0));
    }
    sort(chance_events.begin(), chance_events.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
        return lhs.policy_ > rhs.policy_;
    });
    return chance_events;
}

Environment STActor::getEnvironmentTransition(const std::vector<MCTSNode*>& node_path)
{
    Environment env = env_;
    for (size_t i = 1; i < node_path.size(); ++i) {
        STMCTSNode* node = static_cast<STMCTSNode*>(node_path[i]);
        if (node->getNodeType() == NodeType::kDicisionNode) {
            env.actChanceEvent(node->getAction());
        } else {
            env.act(node->getAction(), false);
        }
    }
    return env;
}

} // namespace stochastic
