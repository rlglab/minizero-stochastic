#include "st_mode_handler.h"
#include "st_actor_group.h"

namespace stochastic {

void STModeHandler::runSelfPlay()
{
    STActorGroup ag;
    ag.run();
}

} // namespace stochastic
