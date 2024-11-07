import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from minizero.minizero.network.py.network_unit import ResidualBlock, PolicyNetwork, ValueNetwork, DiscreteValueNetwork
from minizero.minizero.network.py.muzero_network import MuZeroNetwork, MuZeroRepresentationNetwork


class STMuZeroDynamicsNetwork(nn.Module):
    def __init__(self, num_channels, channel_height, channel_width, num_action_feature_channels, num_blocks, reward_size):
        super(STMuZeroDynamicsNetwork, self).__init__()
        self.conv = nn.Conv2d(num_channels + num_action_feature_channels, num_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_channels)
        self.residual_blocks = nn.ModuleList([ResidualBlock(num_channels) for _ in range(num_blocks)])
        if reward_size == 1:
            self.reward_network = ValueNetwork(num_channels, channel_height, channel_width, num_channels)
        elif reward_size > 1:
            self.reward_network = DiscreteValueNetwork(num_channels, channel_height, channel_width, num_channels, reward_size)
        else:
            self.reward_network = None

    def forward(self, hidden_state, action_plane):
        x = torch.cat((hidden_state, action_plane), dim=1)
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        for residual_block in self.residual_blocks:
            x = residual_block(x)
        reward_output = self.reward_network(x) if self.reward_network is not None else None  # reward, reward_logit, or None
        return x, reward_output


class STMuZeroPredictionNetwork(nn.Module):
    def __init__(self, num_channels, channel_height, channel_width, action_size, num_value_hidden_channels, value_size):
        super(STMuZeroPredictionNetwork, self).__init__()
        self.policy = PolicyNetwork(num_channels, channel_height, channel_width, action_size)
        if value_size == 1:
            self.value = ValueNetwork(num_channels, channel_height, channel_width, num_value_hidden_channels)
        else:
            self.value = DiscreteValueNetwork(num_channels, channel_height, channel_width, num_value_hidden_channels, value_size)

    def forward(self, hidden_state):
        policy_logit = self.policy(hidden_state)
        value_output = self.value(hidden_state)  # value or value_logit
        return policy_logit, value_output


class STMuZeroChanceEventEncoderNetwork(nn.Module):
    def __init__(self, num_channels, channel_height, channel_width, num_action_feature_channels, num_blocks, chance_event_size):
        super(STMuZeroChanceEventEncoderNetwork, self).__init__()
        self.conv = nn.Conv2d(num_channels + num_action_feature_channels + num_channels, num_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_channels)
        self.residual_blocks = nn.ModuleList([ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.policy = PolicyNetwork(num_channels, channel_height, channel_width, chance_event_size)
        # self.policy = PolicyNetwork(num_channels + num_action_feature_channels + num_channels, channel_height, channel_width, chance_event_size)

    def forward(self, state, action_plane, next_state):
        assert state.size(2) == action_plane.size(2) and state.size(3) == action_plane.size(3)
        x = torch.cat((state, action_plane, next_state), dim=1)
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        for residual_block in self.residual_blocks:
            x = residual_block(x)
        event_logit = self.policy(x)
        return event_logit


class STMuZeroNetwork(MuZeroNetwork):
    def __init__(self,
                 game_name,
                 num_input_channels,
                 input_channel_height,
                 input_channel_width,
                 num_hidden_channels,
                 hidden_channel_height,
                 hidden_channel_width,
                 num_action_feature_channels,
                 num_blocks,
                 action_size,
                 num_value_hidden_channels,
                 discrete_value_size,
                 num_chance_event_feature_channels,
                 chance_event_size):
        super(STMuZeroNetwork, self).__init__(game_name,
                                              num_input_channels,
                                              input_channel_height,
                                              input_channel_width,
                                              num_hidden_channels,
                                              hidden_channel_height,
                                              hidden_channel_width,
                                              num_action_feature_channels,
                                              num_blocks,
                                              action_size,
                                              num_value_hidden_channels,
                                              discrete_value_size)
        self.num_chance_event_feature_channels = num_chance_event_feature_channels
        self.chance_event_size = chance_event_size

        self.representation_network = MuZeroRepresentationNetwork(num_input_channels, num_hidden_channels, num_blocks)
        self.prediction_network = STMuZeroPredictionNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width, action_size, num_value_hidden_channels, discrete_value_size)
        self.afterstate_dynamics_network = STMuZeroDynamicsNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width, num_action_feature_channels, num_blocks, 0)
        self.afterstate_prediction_network = STMuZeroPredictionNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width,
                                                                       chance_event_size, num_value_hidden_channels, discrete_value_size)
        self.dynamics_network = STMuZeroDynamicsNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width,
                                                        num_chance_event_feature_channels, num_blocks, discrete_value_size)
        self.chance_event_encoder_network = STMuZeroChanceEventEncoderNetwork(num_input_channels, input_channel_height, input_channel_width,
                                                                              num_action_feature_channels, num_blocks, chance_event_size)

    @torch.jit.export
    def get_num_chance_event_feature_channels(self):
        return self.num_chance_event_feature_channels

    @torch.jit.export
    def get_chance_event_size(self):
        return self.chance_event_size

    @torch.jit.export
    def initial_inference(self, state):
        # representation + prediction
        hidden_state = self.representation_network(state)
        hidden_state = self.scale_hidden_state(hidden_state)
        policy, value = self.prediction_network(hidden_state)
        return self.pack_inference_output("hidden_state", hidden_state, "policy", policy, "value", value, "reward", None)

    @torch.jit.export
    def recurrent_inference(self, hidden_state, action_plane):
        assert self.action_size != self.chance_event_size  # otherwise, it is unable to distinguish between action_plane and event_plane here
        if action_plane.size(1) == self.action_size:
            # afterstate_dynamics + afterstate_prediction
            return self.recurrent_inference_state(hidden_state, action_plane)
        elif action_plane.size(1) == self.chance_event_size:
            # dynamics + prediction
            return self.recurrent_inference_afterstate(hidden_state, action_plane)
        assert False

    @torch.jit.export
    def recurrent_inference_state(self, hidden_state, action_plane):
        # afterstate_dynamics + afterstate_prediction
        next_hidden_afterstate, _ = self.afterstate_dynamics_network(hidden_state, action_plane)
        next_hidden_afterstate = self.scale_hidden_state(next_hidden_afterstate)
        chance, afterstate_value = self.afterstate_prediction_network(next_hidden_afterstate)
        return self.pack_inference_output("hidden_afterstate", next_hidden_afterstate, "chance", chance, "afterstate_value", afterstate_value, "reward", None)

    @torch.jit.export
    def recurrent_inference_afterstate(self, hidden_afterstate, event_plane):
        # dynamics + prediction
        next_hidden_state, reward = self.dynamics_network(hidden_afterstate, event_plane)
        next_hidden_state = self.scale_hidden_state(next_hidden_state)
        policy, value = self.prediction_network(next_hidden_state)
        return self.pack_inference_output("hidden_state", next_hidden_state, "policy", policy, "value", value, "reward", reward)

    def pack_inference_output(self,
                              hidden_state_tag: str, hidden_state: torch.Tensor,
                              policy_tag: str, policy_output: torch.Tensor,
                              value_tag: str, value_output: torch.Tensor,
                              reward_tag: str, reward_output: Optional[torch.Tensor]):
        output = {hidden_state_tag: hidden_state}
        output.update(self.process_softmax_output(policy_tag, policy_output, True))
        output.update(self.process_softmax_output(value_tag, value_output, self.discrete_value_size > 1))
        if reward_output is not None:
            output.update(self.process_softmax_output(reward_tag, reward_output, self.discrete_value_size > 1))
        return output

    def process_softmax_output(self, tag: str, output: torch.Tensor, softmax: bool):
        return {tag + "_logit": output, tag: torch.softmax(output, dim=1)} if softmax else {tag: output}

    def forward(self, state, action_plane=torch.empty(0)):
        assert self.action_size != self.chance_event_size  # otherwise, it is unable to distinguish between action_plane and event_plane here
        if action_plane.numel() == 0:
            return self.initial_inference(state)
        elif action_plane.size(1) == self.action_size:
            return self.recurrent_inference_state(state, action_plane)
        elif action_plane.size(1) == self.chance_event_size:
            return self.recurrent_inference_afterstate(state, action_plane)
        assert False

    def encode_chance_event(self, state, action_plane, next_state):
        assert state.size(2) == action_plane.size(2) and state.size(3) == action_plane.size(3)  # the size of state and action_plane should be the same
        event_logit = self.chance_event_encoder_network(state, action_plane, next_state)
        event = torch.nn.functional.gumbel_softmax(event_logit, tau=1.0, dim=1, hard=False)
        event_code = torch.nn.functional.one_hot(torch.argmax(event, dim=1), num_classes=event.size(1)).to(torch.float)
        event_code = event + (event_code - event).detach()
        return {"event_logit": event_logit, "event": event, "event_code": event_code}
