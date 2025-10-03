#include "st_mode_handler.h"
#include "st_actor_group.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace stochastic {

using namespace minizero::env;

void STModeHandler::runSelfPlay()
{
    STActorGroup ag;
    ag.run();
}

void STModeHandler::runMuZeroInferenceAnalysis()
{
#if PUZZLE2048
    using namespace minizero::env::puzzle2048;

    std::shared_ptr<STMuZeroNetwork> network = std::static_pointer_cast<STMuZeroNetwork>(createNetwork(config::nn_file_name, 0));
    uint64_t tree_node_size = static_cast<uint64_t>(config::actor_num_simulation + 1) * std::max(network->getActionSize(), Environment().getChanceEventSize());
    std::shared_ptr<STActor> actor_ = std::make_shared<STActor>(tree_node_size);
    actor_->setNetwork(network);
    actor_->reset();

    auto filter_value = [](float value) -> float { return value >= 0.0001 ? value : 0; };
    auto round_value = [](float value) -> float { return value >= 1 ? static_cast<int>(value * 10) / 10.f : value; };

    std::string line;
    while (std::getline(std::cin, line) && line.size()) {
        EnvironmentLoader env_loader;
        env_loader.loadFromString(line);
        const auto& action_pairs = env_loader.getActionPairs();
        Environment env;
        env.reset(std::stoi(env_loader.getTag("SD")));
        for (size_t i = 0; i < action_pairs.size(); ++i) {
            Action action = action_pairs[i].first;
            auto features = env.getFeatures();
            network->pushBackInitialData(features);
            auto state_output = std::static_pointer_cast<STMuZeroNetworkOutput>(network->initialInference()[0]);
            network->pushBackRecurrentStateData(state_output->hidden_state_, env.getActionFeatures(action));
            auto afterstate_output = std::static_pointer_cast<STMuZeroNetworkOutput>(network->recurrentInference()[0]);

            std::cout << env.toString();
            env.act(action, false);
            std::cout << "policy:";
            int best = std::max_element(state_output->policy_.begin(), state_output->policy_.end()) - state_output->policy_.begin();
            std::cout << " (" << action.toConsoleString() << "; " << best << ":" << round_value(state_output->policy_[best] * 100) << "%"
                      << ")";
            for (size_t i = 0; i < state_output->policy_.size(); i++) { std::printf(" %.4f", filter_value(state_output->policy_[i])); }
            std::cout << std::endl;
            std::cout << "value: " << state_output->value_ << std::endl;
            std::cout << std::endl;

            std::cout << env.toString();
            env.actChanceEvent();
            std::cout << "chance:";
            std::cout << " (" << Puzzle2048ChanceEvent(env.getChanceEventHistory().back()).toConsoleString() << ";";
            std::vector<std::pair<int, float>> chance; // event ID, probability
            for (size_t i = 0; i < afterstate_output->chance_.size(); i++) { chance.push_back({static_cast<int>(i), afterstate_output->chance_[i]}); }
            std::sort(chance.begin(), chance.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            float acc = 0;
            for (size_t j = 0; j < chance.size(); j++) {
                acc += chance[j].second;
                std::cout << " " << chance[j].first << ":" << round_value(chance[j].second * 100) << "%";
                if (j >= 2 && acc >= 0.95f) { break; }
            }
            std::cout << ")";
            for (size_t i = 0; i < afterstate_output->chance_.size(); i++) { std::cout << " " << filter_value(afterstate_output->chance_[i]); }
            std::cout << std::endl;
            std::cout << "afterstate value: " << afterstate_output->afterstate_value_ << std::endl;
            std::cout << std::endl;
        }
        std::cout << env.toString();
        std::cout << "terminal" << std::endl;
    }
#else
    std::cerr << "MuZero inference analysis is only available for Puzzle2048 environment." << std::endl;
#endif
}

void STModeHandler::runEnvTest()
{
#if PUZZLE2048
    using namespace minizero::env::puzzle2048;
    // auto printFeatures = [](const std::vector<float>& features) {
    //     int count = 0;
    //     for (float f : features) {
    //         std::cout << f << ' ';
    //         if (++count % 16 == 0) { std::cout << std::endl; }
    //     }
    // };

    Environment env;
    env.reset();
    while (!env.isTerminal()) {
        std::vector<Action> legal_actions = env.getLegalActions();
        int action = utils::Random::randInt() % legal_actions.size();
        std::cout << env.toString() << legal_actions[action].toConsoleString() << std::endl;
        env.act(legal_actions[action], false);
        // printFeatures(env.getActionFeatures(legal_actions[action]));
        std::cout << env.toString();
        env.actChanceEvent();
        std::cout << Puzzle2048ChanceEvent(env.getChanceEventHistory().back()).toConsoleString() << std::endl;
        // printFeatures(env.getChanceEventFeatures(env.getChanceEventHistory().back()));
    }
    std::cout << env.toString() << std::endl;

    EnvironmentLoader env_loader;
    env_loader.loadFromEnvironment(env);
    std::cout << env_loader.toString() << std::endl;
#else
    minizero::console::ModeHandler::runEnvTest();
#endif
}

} // namespace stochastic
