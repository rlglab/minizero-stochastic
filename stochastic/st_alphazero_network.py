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

        policy = self.policy(x)
        value = self.value(x)
        afterstate_value = self.afterstate_value(x)

        output = {}
        output.update(self.process_softmax_output("policy", policy, True))
        output.update(self.process_softmax_output("value", value, self.discrete_value_size > 1))
        output.update(self.process_softmax_output("afterstate_value", afterstate_value, self.discrete_value_size > 1))
        return output

    def process_softmax_output(self, tag: str, output: torch.Tensor, softmax: bool):
        return {tag + "_logit": output, tag: torch.softmax(output, dim=1)} if softmax else {tag: output}
