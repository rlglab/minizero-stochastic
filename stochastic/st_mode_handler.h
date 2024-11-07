#pragma once

#include "mode_handler.h"
#include "st_configuration.h"

namespace stochastic {

class STModeHandler : public minizero::console::ModeHandler {
public:
    STModeHandler()
    {
        RegisterFunction("muzero_inference_analysis", this, &STModeHandler::runMuZeroInferenceAnalysis);
    }

protected:
    void setDefaultConfiguration(minizero::config::ConfigureLoader& cl) override { stochastic::setConfiguration(cl); }
    void runSelfPlay() override;
    void runEnvTest() override;
    void runMuZeroInferenceAnalysis();
};

} // namespace stochastic
