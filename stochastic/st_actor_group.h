#pragma once

#include "actor_group.h"
#include "st_actor.h"

namespace stochastic {

class STActorGroup : public minizero::actor::ActorGroup {
public:
    STActorGroup() {}

protected:
    void createActors() override;
};

} // namespace stochastic
