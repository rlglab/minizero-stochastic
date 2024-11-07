#pragma once

#include "configuration.h"
#include "configure_loader.h"
#include <string>

namespace stochastic {

// learner parameters
extern float learner_event_loss_scale;

void setConfiguration(minizero::config::ConfigureLoader& cl);

} // namespace stochastic
