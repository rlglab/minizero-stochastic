#include "st_actor.h"
#include "st_alphazero_network.h"
#include "st_muzero_network.h"
#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace stochastic {

using namespace minizero;
using namespace minizero::actor;
using namespace minizero::network;

void STActor::reset()
{
    ZeroActor::reset();
    game_index_++;
}

void STActor::resetSearch()
{
    ZeroActor::resetSearch();
    getMCTS()->getRootNode()->setAction(Action{});
}

void STActor::beforeNNEvaluation()
{
    nn_evaluation_batch_id_ = -1;
    mcts_search_data_.node_path_ = selection();
    if (alphazero_network_) {
        Environment env_transition = getEnvironmentTransition(mcts_search_data_.node_path_);
        feature_rotation_ = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
        nn_evaluation_batch_id_ = alphazero_network_->pushBack(env_transition.getFeatures(feature_rotation_));
    } else if (muzero_network_) {
        const std::vector<MCTSNode*>& node_path = mcts_search_data_.node_path_;
        STMCTSNode* leaf_node = static_cast<STMCTSNode*>(node_path.back());
        if (getMCTS()->getNumSimulation() == 0) { // initial inference for root node
            assert(leaf_node->getNodeType() == NodeType::kDicisionNode); // by representation network
            nn_evaluation_batch_id_ = muzero_network_->pushBackInitialData(env_.getFeatures());
        } else { // recurrent inference for non-root nodes
            STMCTSNode* parent_node = static_cast<STMCTSNode*>(node_path[node_path.size() - 2]);
            assert(parent_node && parent_node->getHiddenStateDataIndex() != -1);
            const std::vector<float>& hidden_state = getMCTS()->getTreeHiddenStateData().getData(parent_node->getHiddenStateDataIndex()).hidden_state_;
            if (leaf_node->getNodeType() == NodeType::kDicisionNode) { // by dynamics network
                nn_evaluation_batch_id_ = muzero_network_->pushBackRecurrentData(hidden_state /* afterstate */, env_.getChanceEventFeatures(leaf_node->getAction()));
            } else { // by afterstate_dynamics network
                nn_evaluation_batch_id_ = muzero_network_->pushBackRecurrentData(hidden_state, env_.getActionFeatures(leaf_node->getAction()));
            }
        }
    } else {
        assert(false);
    }
}

void STActor::afterNNEvaluation(const std::shared_ptr<NetworkOutput>& network_output)
{
    const std::vector<MCTSNode*>& node_path = mcts_search_data_.node_path_;
    STMCTSNode* leaf_node = static_cast<STMCTSNode*>(node_path.back());
    if (alphazero_network_) {
        Environment env_transition = getEnvironmentTransition(node_path);
        if (!env_transition.isTerminal()) {
            std::shared_ptr<STAlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<STAlphaZeroNetworkOutput>(network_output);
            if (leaf_node->getNodeType() == NodeType::kDicisionNode) { // action policy from network
                getMCTS()->expand(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_));
                getMCTS()->backup(node_path, alphazero_output->value_, env_transition.getReward());
            } else { // chance event from environment
                getMCTS()->expand(leaf_node, calculateAlphaZeroChanceEvent(env_transition));
                getMCTS()->backup(node_path, alphazero_output->afterstate_value_, 0);
            }
        } else {
            getMCTS()->backup(node_path, 0, 0);
        }
    } else if (muzero_network_) {
        std::shared_ptr<STMuZeroNetworkOutput> muzero_output = std::static_pointer_cast<STMuZeroNetworkOutput>(network_output);
        if (leaf_node->getNodeType() == NodeType::kDicisionNode) { // action policy from representation network or dynamics network
            getMCTS()->expand(leaf_node, calculateMuZeroActionPolicy(leaf_node, muzero_output));
            getMCTS()->backup(node_path, muzero_output->value_, muzero_output->reward_);
            leaf_node->setHiddenStateDataIndex(getMCTS()->getTreeHiddenStateData().store(HiddenStateData(muzero_output->hidden_state_)));
        } else { // chance event districution from afterstate_dynamics network
            getMCTS()->expand(leaf_node, calculateMuZeroChanceEvent(leaf_node, muzero_output));
            getMCTS()->backup(node_path, muzero_output->afterstate_value_, 0);
            leaf_node->setHiddenStateDataIndex(getMCTS()->getTreeHiddenStateData().store(HiddenStateData(muzero_output->hidden_afterstate_)));
        }
    } else {
        assert(false);
    }
    if (leaf_node == getMCTS()->getRootNode()) { addNoiseToNodeChildren(leaf_node); }
    if (isSearchDone()) { handleSearchDone(); }
    if (config::actor_use_gumbel) { gumbel_zero_.sequentialHalving(getMCTS()); }
}

void STActor::setNetwork(const std::shared_ptr<minizero::network::Network>& network)
{
    ZeroActor::setNetwork(network);
    alphazero_network_ = std::static_pointer_cast<STAlphaZeroNetwork>(ZeroActor::alphazero_network_);
    muzero_network_ = std::static_pointer_cast<STMuZeroNetwork>(ZeroActor::muzero_network_);
}

std::string STActor::getRecord(const std::unordered_map<std::string, std::string>& tags) const
{
    std::unordered_map<std::string, std::string> extended_tags = tags;
    extended_tags["IDX"] = std::to_string(game_index_);
    return ZeroActor::getRecord(extended_tags);
}

std::vector<MCTS::ActionCandidate> STActor::calculateAlphaZeroChanceEvent(const Environment& env_transition)
{
    assert(alphazero_network_);
    std::vector<MCTS::ActionCandidate> chance_events;
    for (Action event : env_transition.getLegalChanceEvents()) {
        chance_events.push_back(MCTS::ActionCandidate(event, env_transition.getChanceEventProbability(event), 0));
    }
    std::shuffle(chance_events.begin(), chance_events.end(), utils::Random::generator_);
    return chance_events;
}

std::vector<MCTS::ActionCandidate> STActor::calculateMuZeroChanceEvent(MCTSNode* leaf_node, const std::shared_ptr<MuZeroNetworkOutput>& network_output)
{
    assert(muzero_network_);
    std::shared_ptr<STMuZeroNetworkOutput> muzero_output = std::static_pointer_cast<STMuZeroNetworkOutput>(network_output);
    assert(muzero_output->chance_.size() == static_cast<size_t>(env_.getChanceEventSize()));
    std::vector<MCTS::ActionCandidate> chance_events;
    for (size_t event_id = 0; event_id < muzero_output->chance_.size(); ++event_id) {
        const Action event(event_id + env_.getPolicySize(), env::Player::kPlayerNone);
        chance_events.push_back(MCTS::ActionCandidate(event, muzero_output->chance_[event_id], muzero_output->chance_logits_[event_id]));
    }
    std::shuffle(chance_events.begin(), chance_events.end(), utils::Random::generator_);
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
