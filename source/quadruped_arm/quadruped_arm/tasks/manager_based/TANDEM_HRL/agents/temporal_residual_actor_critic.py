"""Exact-source feed-forward actor with a bounded learned recurrent residual."""
from __future__ import annotations

from typing import Any, NoReturn

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.modules import ActorCriticRecurrent
from rsl_rl.networks import HiddenState, Memory
from rsl_rl.utils import unpad_trajectories


def _activation(name: str) -> nn.Module:
    if name.lower() == "elu":
        return nn.ELU()
    if name.lower() == "relu":
        return nn.ReLU()
    if name.lower() == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def _mlp(input_dim: int, hidden_dims: list[int] | tuple[int, ...], output_dim: int, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, int(width)), _activation(activation)))
        previous = int(width)
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


class TANDEMTemporalResidualActorCritic(ActorCriticRecurrent):
    """Frozen source policy plus a zero-init GRU residual and temporal critic."""

    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 0.15,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 64,
        rnn_num_layers: int = 1,
        residual_scale: float = 0.25,
        **kwargs: dict[str, Any],
    ) -> None:
        nn.Module.__init__(self)
        if kwargs:
            print("TANDEMTemporalResidualActorCritic ignored arguments: " + str(kwargs.keys()))
        if actor_obs_normalization or critic_obs_normalization:
            raise ValueError("Temporal residual requires source-exact unnormalized observations")
        self.obs_groups = obs_groups
        self.residual_scale = float(residual_scale)
        actor_dim = sum(obs[name].shape[-1] for name in obs_groups["policy"])
        critic_dim = sum(obs[name].shape[-1] for name in obs_groups["critic"])

        self.base_actor = _mlp(actor_dim, actor_hidden_dims, num_actions, activation)
        self.base_critic = _mlp(critic_dim, critic_hidden_dims, 1, activation)
        self.memory_a = Memory(actor_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.memory_c = Memory(critic_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.residual_actor = nn.Linear(rnn_hidden_dim, num_actions)
        self.residual_critic = nn.Linear(rnn_hidden_dim, 1)
        nn.init.zeros_(self.residual_actor.weight)
        nn.init.zeros_(self.residual_actor.bias)
        nn.init.zeros_(self.residual_critic.weight)
        nn.init.zeros_(self.residual_critic.bias)

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions), requires_grad=False)
        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)
        for parameter in self.base_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in self.base_critic.parameters():
            parameter.requires_grad_(False)

    @property
    def actor(self) -> nn.Module:
        return self.base_actor

    @property
    def critic(self) -> nn.Module:
        return self.base_critic

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def forward(self) -> NoReturn:
        raise NotImplementedError

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[name] for name in self.obs_groups["policy"]], dim=-1)

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[name] for name in self.obs_groups["critic"]], dim=-1)

    def _mean(self, actor_obs: torch.Tensor, masks=None, hidden_state: HiddenState = None) -> torch.Tensor:
        temporal = self.memory_a(actor_obs, masks, hidden_state).squeeze(0)
        residual = self.residual_scale * torch.tanh(self.residual_actor(temporal))
        base_obs = unpad_trajectories(actor_obs, masks) if masks is not None else actor_obs
        return self.base_actor(base_obs) + residual

    def act(self, obs: TensorDict, masks=None, hidden_state: HiddenState = None) -> torch.Tensor:
        actor_obs = self.get_actor_obs(obs)
        mean = self._mean(actor_obs, masks, hidden_state)
        self.distribution = Normal(mean, self.std.expand_as(mean))
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        return self._mean(self.get_actor_obs(obs))

    def evaluate(self, obs: TensorDict, masks=None, hidden_state: HiddenState = None) -> torch.Tensor:
        critic_obs = self.get_critic_obs(obs)
        temporal = self.memory_c(critic_obs, masks, hidden_state).squeeze(0)
        base_obs = unpad_trajectories(critic_obs, masks) if masks is not None else critic_obs
        return self.base_critic(base_obs) + self.residual_critic(temporal)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def get_hidden_states(self) -> tuple[HiddenState, HiddenState]:
        return self.memory_a.hidden_state, self.memory_c.hidden_state

    def reset(self, dones: torch.Tensor | None = None) -> None:
        self.memory_a.reset(dones)
        self.memory_c.reset(dones)

    def update_normalization(self, obs: TensorDict) -> None:
        return None

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True) -> bool:
        if any(key.startswith("base_actor.") for key in state_dict):
            nn.Module.load_state_dict(self, state_dict, strict=strict)
            return True
        mapped = self.state_dict()
        for key, value in state_dict.items():
            target = None
            if key.startswith("actor."):
                target = "base_actor." + key[len("actor."):]
            elif key.startswith("critic."):
                target = "base_critic." + key[len("critic."):]
            elif key in ("std", "log_std"):
                target = "std"
                value = value.exp() if key == "log_std" else value
            if target is not None and target in mapped and mapped[target].shape == value.shape:
                mapped[target].copy_(value)
        nn.Module.load_state_dict(self, mapped, strict=False)
        return True
