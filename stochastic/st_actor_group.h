#pragma once

#include "actor_group.h"
#include "st_actor.h"
#include <memory>
#include <string>

namespace stochastic {

class STSlaveThread : public minizero::actor::SlaveThread {
public:
    STSlaveThread(int id, std::shared_ptr<minizero::utils::BaseSharedData> shared_data)
        : SlaveThread(id, shared_data) {}

protected:
    void doGPUJob() override;
};

class STActorGroup : public minizero::actor::ActorGroup {
public:
    STActorGroup() {}

protected:
    void handleCommand(const std::string& command_prefix, const std::string& command) override;
    void createNeuralNetworks() override;
    void createActors() override;
    std::shared_ptr<minizero::utils::BaseSlaveThread> newSlaveThread(int id) override { return std::make_shared<STSlaveThread>(id, shared_data_); }
};

} // namespace stochastic
