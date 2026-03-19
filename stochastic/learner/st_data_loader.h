#pragma once

#include "data_loader.h"
#include "st_configuration.h"
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace stochastic {

#if defined(PUZZLE2048) || defined(TETRISBLOCKPUZZLE)
// only use STEnvLoader for long trajectory games to optimize the board storage
#define STENVLOADER

class STEnvLoader : public EnvironmentLoader {
public:
    STEnvLoader() : EnvironmentLoader() {}
    bool loadFromString(const std::string& content) override;
    std::vector<float> getFeatures(const int pos, minizero::utils::Rotation rotation = minizero::utils::Rotation::kRotationNone) const override;
    std::vector<float> getAfterstateFeatures(const int pos, minizero::utils::Rotation rotation = minizero::utils::Rotation::kRotationNone) const override;

private:
    class STEnv {
    public:
        void resize(size_t size);
        void set(size_t pos, const Environment& env);
        void get(size_t pos, Environment& env) const;
#if PUZZLE2048
        std::vector<minizero::env::puzzle2048::Bitboard> boards_;
#elif TETRISBLOCKPUZZLE
        std::vector<minizero::env::tetrisblockpuzzle::Bitboard> boards_;
        std::vector<std::vector<int>> holding_blocks_;
        std::vector<std::deque<int>> preview_holding_blocks_;
#else
        struct EnvRecord {
            Environment env_;
            int action_count_;
            int event_count_;
            int observation_count_;
        };
        std::vector<EnvRecord> envs_;
        std::vector<Action> actions_;
        std::vector<Action> events_;
        std::vector<std::string> observations_;
#endif
    };

    STEnv env_;
};

#else
typedef EnvironmentLoader STEnvLoader;
#endif

class STBatchDataPtr : public minizero::learner::BatchDataPtr {
public:
    STBatchDataPtr() {}
    virtual ~STBatchDataPtr() = default;
};

class STReplayBuffer : public minizero::learner::ReplayBuffer {
public:
    STReplayBuffer();

    std::mutex mutex_;
    int num_data_;
    float game_priority_sum_;
    std::deque<float> game_priorities_;
    std::deque<std::deque<float>> position_priorities_;
    std::deque<STEnvLoader> env_loaders_;

    void addData(const STEnvLoader& env_loader);
    std::pair<int, int> sampleEnvAndPos();
    int sampleIndex(const std::deque<float>& weight);
    float getLossScale(const std::pair<int, int>& p);
};

class STDataLoaderSharedData : public minizero::learner::DataLoaderSharedData {
public:
    void createDataPtr() override { data_ptr_ = std::make_shared<STBatchDataPtr>(); }
    inline std::shared_ptr<STBatchDataPtr> getDataPtr() { return std::static_pointer_cast<STBatchDataPtr>(data_ptr_); }

    STReplayBuffer replay_buffer_;
};

class STDataLoaderThread : public minizero::learner::DataLoaderThread {
public:
    STDataLoaderThread(int id, std::shared_ptr<minizero::utils::BaseSharedData> shared_data)
        : DataLoaderThread(id, shared_data) {}

protected:
    bool addEnvironmentLoader() override;
    void setAlphaZeroTrainingData(int batch_index) override;
    void setMuZeroTrainingData(int batch_index) override;

    inline std::shared_ptr<STDataLoaderSharedData> getSharedData() { return std::static_pointer_cast<STDataLoaderSharedData>(shared_data_); }
};

class STDataLoader : public minizero::learner::DataLoader {
public:
    STDataLoader(const std::string& conf_file_name) : DataLoader("")
    {
        minizero::config::ConfigureLoader cl;
        stochastic::setConfiguration(cl);
        cl.loadFromFile(conf_file_name);
    }

    void loadDataFromFile(const std::string& file_name) override;
    void sampleData() override;
    void updatePriority(int* sampled_index, float* batch_values) override;

    void createSharedData() override { shared_data_ = std::make_shared<STDataLoaderSharedData>(); }
    std::shared_ptr<minizero::utils::BaseSlaveThread> newSlaveThread(int id) override { return std::make_shared<STDataLoaderThread>(id, shared_data_); }
    inline std::shared_ptr<STDataLoaderSharedData> getSharedData() { return std::static_pointer_cast<STDataLoaderSharedData>(shared_data_); }
};

} // namespace stochastic
