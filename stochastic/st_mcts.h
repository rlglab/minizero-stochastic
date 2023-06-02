#pragma once

#include "mcts.h"
#include <vector>

namespace stochastic {

enum class NodeType {
    kDicisionNode = 0,
    kChanceNode = 1
};

class STMCTSNode : public minizero::actor::MCTSNode {
public:
    STMCTSNode() {}

    void reset() override;

    // setter
    inline void setNodeType(NodeType node_type) { node_type_ = node_type; }
    inline void setFirstChild(STMCTSNode* first_child) { minizero::actor::TreeNode::setFirstChild(first_child); }

    // getter
    inline NodeType getNodeType() const { return node_type_; }
    inline virtual STMCTSNode* getChild(int index) const override { return (index < num_children_ ? static_cast<STMCTSNode*>(first_child_) + index : nullptr); }

private:
    NodeType node_type_;
};

class STMCTS : public minizero::actor::MCTS {
public:
    STMCTS(uint64_t tree_node_size)
        : minizero::actor::MCTS(tree_node_size) {}

    std::vector<minizero::actor::MCTSNode*> selectFromNode(minizero::actor::MCTSNode* start_node) override;
    void expand(minizero::actor::MCTSNode* leaf_node, const std::vector<ActionCandidate>& action_candidates) override;
    void backup(const std::vector<minizero::actor::MCTSNode*>& node_path, const float value, const float reward = 0.0f) override;

    inline STMCTSNode* getRootNode() { return static_cast<STMCTSNode*>(minizero::actor::Tree::getRootNode()); }
    inline const STMCTSNode* getRootNode() const { return static_cast<const STMCTSNode*>(minizero::actor::Tree::getRootNode()); }

protected:
    minizero::actor::TreeNode* createTreeNodes(uint64_t tree_node_size) override { return new STMCTSNode[tree_node_size]; }
    minizero::actor::TreeNode* getNodeIndex(int index) override { return getRootNode() + index; }

    minizero::actor::MCTSNode* selectChildByQuasiRandomSampling(const minizero::actor::MCTSNode* node) const;
};

} // namespace stochastic
