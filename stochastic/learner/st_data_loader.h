#pragma once

#include "data_loader.h"
#include "st_configuration.h"
#include <memory>
#include <string>

namespace stochastic {

class STBatchDataPtr : public minizero::learner::BatchDataPtr {
public:
    STBatchDataPtr() {}
    virtual ~STBatchDataPtr() = default;
};

class STDataLoaderSharedData : public minizero::learner::DataLoaderSharedData {
public:
    void createDataPtr() override { data_ptr_ = std::make_shared<STBatchDataPtr>(); }
    inline std::shared_ptr<STBatchDataPtr> getDataPtr() { return std::static_pointer_cast<STBatchDataPtr>(data_ptr_); }
};

class STDataLoaderThread : public minizero::learner::DataLoaderThread {
public:
    STDataLoaderThread(int id, std::shared_ptr<minizero::utils::BaseSharedData> shared_data)
        : DataLoaderThread(id, shared_data) {}

protected:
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

    void createSharedData() override { shared_data_ = std::make_shared<STDataLoaderSharedData>(); }
    std::shared_ptr<minizero::utils::BaseSlaveThread> newSlaveThread(int id) override { return std::make_shared<STDataLoaderThread>(id, shared_data_); }
    inline std::shared_ptr<STDataLoaderSharedData> getSharedData() { return std::static_pointer_cast<STDataLoaderSharedData>(shared_data_); }
};

} // namespace stochastic
