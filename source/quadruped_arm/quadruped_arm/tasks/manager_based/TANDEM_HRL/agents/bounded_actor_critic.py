"""PPO actor with an intrinsically bounded deterministic mean."""

from __future__ import annotations

import torch
from torch.distributions import Normal

from rsl_rl.modules import ActorCritic


class TANDEMBoundedMeanActorCritic(ActorCritic):
    """Normal policy whose mean is differentiably bounded to +/-1.6.

    Logic-TARS uses a 5 rad/s wheel action scale.  The 1.6 normalized bound
    therefore gives Task A an 8 rad/s command envelope while retaining a
    valid Gaussian likelihood for PPO.  Exploration samples are additionally
    clipped by the runner to the same range.
    """

    action_mean_limit = 1.6

    def _bounded_mean(self, raw_mean: torch.Tensor) -> torch.Tensor:
        limit = float(self.action_mean_limit)
        return limit * torch.tanh(raw_mean / limit)

    def _update_distribution(self, obs) -> None:
        if self.state_dependent_std:
            mean_and_std = self.actor(obs)
            if self.noise_std_type == "scalar":
                raw_mean, std = torch.unbind(mean_and_std, dim=-2)
            elif self.noise_std_type == "log":
                raw_mean, log_std = torch.unbind(mean_and_std, dim=-2)
                std = torch.exp(log_std)
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}")
        else:
            raw_mean = self.actor(obs)
            if self.noise_std_type == "scalar":
                std = self.std.expand_as(raw_mean)
            elif self.noise_std_type == "log":
                std = torch.exp(self.log_std).expand_as(raw_mean)
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}")
        self.distribution = Normal(self._bounded_mean(raw_mean), std)

    def act_inference(self, obs) -> torch.Tensor:
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        output = self.actor(obs)
        if self.state_dependent_std:
            output = output[..., 0, :]
        return self._bounded_mean(output)
