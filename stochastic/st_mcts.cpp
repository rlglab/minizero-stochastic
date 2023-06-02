#include "st_mcts.h"
#include <limits>
#include <vector>

namespace stochastic {

using namespace minizero;
using namespace minizero::actor;

void STMCTSNode::reset()
{
    MCTSNode::reset();
    node_type_ = NodeType::kDicisionNode;
}

std::vector<MCTSNode*> STMCTS::selectFromNode(MCTSNode* start_node)
{
    assert(start_node);
    MCTSNode* node = start_node;
    std::vector<MCTSNode*> node_path{node};
    while (!node->isLeaf()) {
        if (static_cast<STMCTSNode*>(node)->getNodeType() == NodeType::kDicisionNode) {
            node = selectChildByPUCTScore(node);
        } else { // chance node
            node = selectChildByQuasiRandomSampling(node);
        }
        node_path.push_back(node);
    }
    return node_path;
}

void STMCTS::expand(minizero::actor::MCTSNode* leaf_node, const std::vector<ActionCandidate>& action_candidates)
{
    MCTS::expand(leaf_node, action_candidates);
    if (static_cast<STMCTSNode*>(leaf_node)->getNodeType() == NodeType::kDicisionNode) {
        for (int i = 0; i < leaf_node->getNumChildren(); ++i) {
            STMCTSNode* child = static_cast<STMCTSNode*>(leaf_node->getChild(i));
            child->setNodeType(NodeType::kChanceNode);
        }
    }
}

void STMCTS::backup(const std::vector<MCTSNode*>& node_path, const float value, const float reward /* = 0.0f */)
{
    return MCTS::backup(node_path, value, reward);
}

MCTSNode* STMCTS::selectChildByQuasiRandomSampling(const MCTSNode* node) const
{
    assert(node && !node->isLeaf() && static_cast<const STMCTSNode*>(node)->getNodeType() == NodeType::kChanceNode);
    MCTSNode* selected = nullptr;
    float best_score = -std::numeric_limits<float>::max();
    for (int i = 0; i < node->getNumChildren(); ++i) {
        MCTSNode* child = node->getChild(i);
        float score = child->getPolicy() / (1 + child->getCount());
        if (score <= best_score) { continue; }
        best_score = score;
        selected = child;
    }
    assert(selected != nullptr);
    return selected;
}

} // namespace stochastic
