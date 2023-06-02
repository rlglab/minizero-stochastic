#pragma once

#include "mode_handler.h"

namespace stochastic {

class STModeHandler : public minizero::console::ModeHandler {
public:
    STModeHandler() {}

protected:
    void runSelfPlay() override;
};

} // namespace stochastic
