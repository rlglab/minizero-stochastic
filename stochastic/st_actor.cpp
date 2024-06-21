#include "st_actor.h"
#include "st_alphazero_network.h"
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
            feature_rotation_ = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
            nn_evaluation_batch_id_ = alphazero_network_->pushBack(env_transition.getFeatures(feature_rotation_));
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
            std::shared_ptr<STAlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<STAlphaZeroNetworkOutput>(network_output);
            if (static_cast<STMCTSNode*>(leaf_node)->getNodeType() == NodeType::kDicisionNode) { // action policy from network
                getMCTS()->expand(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_));
                getMCTS()->backup(node_path, alphazero_output->value_, 0);
            } else { // chance event from environment
                getMCTS()->expand(leaf_node, calculateAlphaZeroChanceEvent(env_transition));
                getMCTS()->backup(node_path, alphazero_output->afterstate_value_, env_transition.getReward());
            }
        } else {
            getMCTS()->backup(node_path, 0, 0);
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
