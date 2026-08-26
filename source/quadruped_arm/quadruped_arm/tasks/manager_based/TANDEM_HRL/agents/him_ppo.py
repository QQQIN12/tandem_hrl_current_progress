"""HIMPPO auxiliary estimator update adapted to current RSL-RL storage."""

from __future__ import annotations

import torch

from rsl_rl.algorithms import PPO


class TANDEMHIMPPO(PPO):
    """PPO plus HIMLoco velocity/contrastive estimator learning."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._him_histories: list[torch.Tensor] = []
        self._him_next_critics: list[torch.Tensor] = []
        self._him_dones: list[torch.Tensor] = []

    def act(self, obs):
        actor_obs = self.policy.get_actor_obs(obs)
        self._him_histories.append(
            self.policy.get_him_history(actor_obs).detach()
        )
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self._him_next_critics.append(self.policy.get_critic_obs(obs).detach())
        self._him_dones.append(dones.detach().bool())
        super().process_env_step(obs, rewards, dones, extras)

    def _update_him_estimator(self) -> tuple[float, float]:
        histories = torch.cat(self._him_histories, dim=0)
        next_critics = torch.cat(self._him_next_critics, dim=0)
        dones = torch.cat(self._him_dones, dim=0)
        # Isaac Lab auto-resets terminated environments and does not expose the
        # source runner's terminal privileged tensor. Excluding those samples is
        # the explicit version adapter; reset observations are never mislabeled.
        histories = histories[~dones]
        next_critics = next_critics[~dones]
        if histories.shape[0] == 0:
            return 0.0, 0.0
        estimation_total = 0.0
        swap_total = 0.0
        updates = 0
        mini_batch_size = max(1, histories.shape[0] // self.num_mini_batches)
        for _ in range(self.num_learning_epochs):
            order = torch.randperm(histories.shape[0], device=histories.device)
            for start in range(0, histories.shape[0], mini_batch_size):
                ids = order[start : start + mini_batch_size]
                estimation, swap = self.policy.estimator.update(
                    histories[ids],
                    next_critics[ids],
                    learning_rate=self.learning_rate,
                )
                estimation_total += estimation
                swap_total += swap
                updates += 1
        return estimation_total / updates, swap_total / updates

    def update(self) -> dict[str, float]:
        estimation_loss, swap_loss = self._update_him_estimator()
        losses = super().update()
        losses["him_estimation"] = estimation_loss
        losses["him_swap"] = swap_loss
        self._him_histories.clear()
        self._him_next_critics.clear()
        self._him_dones.clear()
        return losses
