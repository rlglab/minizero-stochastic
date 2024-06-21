import torch
import torch.nn as nn
import torch.nn.functional as F
from minizero.minizero.network.py.network_unit import ResidualBlock, PolicyNetwork, ValueNetwork, DiscreteValueNetwork
from minizero.minizero.network.py.alphazero_network import AlphaZeroNetwork


class STAlphaZeroNetwork(AlphaZeroNetwork):
    def __init__(self,
                 game_name,
                 num_input_channels,
                 input_channel_height,
                 input_channel_width,
                 num_hidden_channels,
                 hidden_channel_height,
                 hidden_channel_width,
                 num_blocks,
                 action_size,
                 num_value_hidden_channels,
                 discrete_value_size):
        super(STAlphaZeroNetwork, self).__init__(game_name,
                                                 num_input_channels,
                                                 input_channel_height,
                                                 input_channel_width,
                                                 num_hidden_channels,
                                                 hidden_channel_height,
                                                 hidden_channel_width,
                                                 num_blocks,
                                                 action_size,
                                                 num_value_hidden_channels,
                                                 discrete_value_size)

        if self.discrete_value_size == 1:
            self.afterstate_value = ValueNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width, num_value_hidden_channels)
        else:
            self.afterstate_value = DiscreteValueNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width, num_value_hidden_channels, discrete_value_size)

    def forward(self, state):
        x = self.conv(state)
        x = self.bn(x)
        x = F.relu(x)
        for residual_block in self.residual_blocks:
            x = residual_block(x)

        # policy
        policy_logit = self.policy(x)
        policy = torch.softmax(policy_logit, dim=1)

        # value & afterstate_value
        if self.discrete_value_size == 1:
            value = self.value(x)
            afterstate_value = self.afterstate_value(x)
            return {"policy_logit": policy_logit,
                    "policy": policy,
                    "value": value,
                    "afterstate_value": afterstate_value}
        else:
            value_logit = self.value(x)
            value = torch.softmax(value_logit, dim=1)
            afterstate_value_logit = self.afterstate_value(x)
            afterstate_value = torch.softmax(afterstate_value_logit, dim=1)
            return {"policy_logit": policy_logit,
                    "policy": policy,
                    "value_logit": value_logit,
                    "value": value,
                    "afterstate_value_logit": afterstate_value_logit,
                    "afterstate_value": afterstate_value}
