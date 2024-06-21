#include "st_data_loader.h"
#include <algorithm>
#include <fstream>
#include <utility>
#include <vector>

namespace stochastic {

using namespace minizero;
using namespace minizero::learner;
using namespace minizero::utils;

void STDataLoaderThread::setAlphaZeroTrainingData(int batch_index)
{
    // random pickup one position
    std::pair<int, int> p = getSharedData()->replay_buffer_.sampleEnvAndPos();
    int env_id = p.first, pos = p.second;

    // AlphaZero training data
    const EnvironmentLoader& env_loader = getSharedData()->replay_buffer_.env_loaders_[env_id];
    Rotation rotation = static_cast<Rotation>(Random::randInt() % static_cast<int>(Rotation::kRotateSize));
    float loss_scale = getSharedData()->replay_buffer_.getLossScale(p);
    std::vector<float> features = env_loader.getFeatures(pos, rotation);
    std::vector<float> policy = env_loader.getPolicy(pos, rotation);
    std::vector<float> value = env_loader.getValue(pos);
    // for stochastic AlphaZero
    std::vector<float> afterstate_features = env_loader.getAfterstateFeatures(pos, rotation);
    std::vector<float> afterstate_value = env_loader.getAfterstateValue(pos);

    // write data to data_ptr
    getSharedData()->getDataPtr()->loss_scale_[batch_index] = loss_scale;
    getSharedData()->getDataPtr()->sampled_index_[2 * batch_index] = p.first;
    getSharedData()->getDataPtr()->sampled_index_[2 * batch_index + 1] = p.second;
    std::copy(features.begin(), features.end(), getSharedData()->getDataPtr()->features_ + features.size() * batch_index);
    std::copy(policy.begin(), policy.end(), getSharedData()->getDataPtr()->policy_ + policy.size() * batch_index);
    std::copy(value.begin(), value.end(), getSharedData()->getDataPtr()->value_ + value.size() * batch_index);
    std::copy(afterstate_features.begin(), afterstate_features.end(), getSharedData()->getDataPtr()->afterstate_features_ + afterstate_features.size() * batch_index);
    std::copy(afterstate_value.begin(), afterstate_value.end(), getSharedData()->getDataPtr()->afterstate_value_ + afterstate_value.size() * batch_index);
}

} // namespace stochastic
