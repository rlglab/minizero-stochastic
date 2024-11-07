#include "st_configuration.h"

namespace stochastic {

// learner parameters
float learner_event_loss_scale = 0.25f;

void setConfiguration(minizero::config::ConfigureLoader& cl)
{
    minizero::config::setConfiguration(cl);

    // learner parameters
    cl.addParameter("learner_event_loss_scale", learner_event_loss_scale, "hyperparameter for scaling of the event loss", "Learner");
}

} // namespace stochastic
