# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict

from rsl_rl.modules import ActorCritic, ActorCriticRecurrent
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable


class TANDEMAnchoredPPO:
    """PPO with a frozen source-policy KL anchor for conservative adaptation."""

    policy: ActorCritic | ActorCriticRecurrent
    """The actor critic module."""

    def __init__(
        self,
        policy: ActorCritic | ActorCriticRecurrent,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        device: str = "cpu",
        normalize_advantage_per_mini_batch: bool = False,
        anchor_kl_coef: float = 0.05,
        ppo_env_partition_modulus: int = 1,
        ppo_env_remainders: tuple[int, ...] = (0,),
        anchor_env_remainders: tuple[int, ...] = (0,),
        anchor_action_indices: tuple[int, ...] = (),
        actor_trainable_action_indices: tuple[int, ...] = (),
        actor_trainable_input_columns: tuple[int, ...] = (),
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if isinstance(policy, ActorCriticRecurrent):
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)

        # Create optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Create rollout storage
        self.storage: RolloutStorage | None = None
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.anchor_kl_coef = float(anchor_kl_coef)
        self.ppo_env_partition_modulus = int(ppo_env_partition_modulus)
        self.ppo_env_remainders = tuple(int(x) for x in ppo_env_remainders)
        self.anchor_env_remainders = tuple(int(x) for x in anchor_env_remainders)
        self.anchor_action_indices = tuple(int(x) for x in anchor_action_indices)
        self.actor_trainable_action_indices = tuple(
            int(x) for x in actor_trainable_action_indices
        )
        self.actor_trainable_input_columns = tuple(
            int(x) for x in actor_trainable_input_columns
        )
        if len(set(self.anchor_action_indices)) != len(self.anchor_action_indices):
            raise ValueError("anchor_action_indices must be unique")
        if any(index < 0 for index in self.anchor_action_indices):
            raise ValueError("anchor_action_indices must be nonnegative")
        if len(set(self.actor_trainable_action_indices)) != len(
            self.actor_trainable_action_indices
        ):
            raise ValueError("actor_trainable_action_indices must be unique")
        if any(index < 0 for index in self.actor_trainable_action_indices):
            raise ValueError("actor_trainable_action_indices must be nonnegative")
        if len(set(self.actor_trainable_input_columns)) != len(
            self.actor_trainable_input_columns
        ):
            raise ValueError("actor_trainable_input_columns must be unique")
        if any(index < 0 for index in self.actor_trainable_input_columns):
            raise ValueError("actor_trainable_input_columns must be nonnegative")
        if self.actor_trainable_action_indices and self.actor_trainable_input_columns:
            raise ValueError(
                "actor output-row and input-column restrictions are mutually exclusive"
            )
        if self.ppo_env_partition_modulus <= 0:
            raise ValueError("ppo_env_partition_modulus must be positive")
        for remainder in self.ppo_env_remainders + self.anchor_env_remainders:
            if remainder < 0 or remainder >= self.ppo_env_partition_modulus:
                raise ValueError(
                    f"Invalid environment remainder {remainder} for modulus "
                    f"{self.ppo_env_partition_modulus}"
                )
        self._partitioned_update = self.ppo_env_partition_modulus > 1
        if self._partitioned_update and isinstance(policy, ActorCriticRecurrent):
            raise ValueError("Partitioned PPO currently supports feed-forward policies only")
        if self._partitioned_update and (self.rnd or self.symmetry):
            raise ValueError("Partitioned PPO does not support RND or symmetry augmentation")
        self.anchor_policy = None

    def set_anchor_from_current_policy(self) -> None:
        """Freeze an exact copy of the currently loaded policy as the KL anchor."""
        self.anchor_policy = copy.deepcopy(self.policy).to(self.device)
        self.anchor_policy.eval()
        for parameter in self.anchor_policy.parameters():
            parameter.requires_grad_(False)
        if self.actor_trainable_action_indices:
            self._configure_actor_output_row_training()
        if self.actor_trainable_input_columns:
            self._configure_actor_input_column_training()
        print(
            "[INFO] TANDEMAnchoredPPO froze the loaded policy as anchor "
            f"(anchor_kl_coef={self.anchor_kl_coef:g}, "
            f"partition_modulus={self.ppo_env_partition_modulus}, "
            f"ppo_remainders={self.ppo_env_remainders}, "
            f"anchor_remainders={self.anchor_env_remainders}, "
            f"anchor_action_indices={self.anchor_action_indices or 'all'}, "
            f"actor_trainable_action_indices={self.actor_trainable_action_indices or 'all'}, "
            f"actor_trainable_input_columns={self.actor_trainable_input_columns or 'all'})."
        )

    def _configure_actor_output_row_training(self) -> None:
        """Freeze the actor except selected rows of its final action head."""
        if isinstance(self.policy, ActorCriticRecurrent):
            raise ValueError("Output-row-only training supports feed-forward policies only")
        linear_layers = [
            module for module in self.policy.actor.modules()
            if isinstance(module, nn.Linear)
        ]
        if not linear_layers:
            raise RuntimeError("Could not locate actor output linear layer")
        output = linear_layers[-1]
        action_dim = int(output.out_features)
        if max(self.actor_trainable_action_indices) >= action_dim:
            raise ValueError(
                "actor_trainable_action_indices exceed actor output dimension "
                f"{action_dim}"
            )
        for parameter in self.policy.actor.parameters():
            parameter.requires_grad_(False)
        output.weight.requires_grad_(True)
        if output.bias is not None:
            output.bias.requires_grad_(True)
        row_mask = output.weight.new_zeros((action_dim, 1))
        row_mask[list(self.actor_trainable_action_indices)] = 1.0
        output.weight.register_hook(lambda grad: grad * row_mask)
        if output.bias is not None:
            bias_mask = output.bias.new_zeros(action_dim)
            bias_mask[list(self.actor_trainable_action_indices)] = 1.0
            output.bias.register_hook(lambda grad: grad * bias_mask)
        noise_parameter = getattr(self.policy, "std", None)
        if noise_parameter is None:
            noise_parameter = getattr(self.policy, "log_std", None)
        if noise_parameter is not None:
            noise_parameter.requires_grad_(True)
            noise_mask = noise_parameter.new_zeros(action_dim)
            noise_mask[list(self.actor_trainable_action_indices)] = 1.0
            noise_parameter.register_hook(lambda grad: grad * noise_mask)
        self.optimizer = optim.Adam(
            (parameter for parameter in self.policy.parameters() if parameter.requires_grad),
            lr=self.learning_rate,
        )
        print(
            "[INFO] TANDEMAnchoredPPO actor optimization restricted to final "
            f"action rows {self.actor_trainable_action_indices}; critic remains trainable."
        )

    def _configure_actor_input_column_training(self) -> None:
        """Freeze the actor except selected columns of its first linear layer."""
        if isinstance(self.policy, ActorCriticRecurrent):
            raise ValueError("Input-column-only training supports feed-forward policies only")
        linear_layers = [
            module for module in self.policy.actor.modules()
            if isinstance(module, nn.Linear)
        ]
        if not linear_layers:
            raise RuntimeError("Could not locate actor input linear layer")
        first = linear_layers[0]
        input_dim = int(first.in_features)
        if max(self.actor_trainable_input_columns) >= input_dim:
            raise ValueError(
                "actor_trainable_input_columns exceed actor input dimension "
                f"{input_dim}"
            )
        for parameter in self.policy.actor.parameters():
            parameter.requires_grad_(False)
        first.weight.requires_grad_(True)
        column_mask = first.weight.new_zeros((1, input_dim))
        column_mask[:, list(self.actor_trainable_input_columns)] = 1.0
        first.weight.register_hook(lambda grad: grad * column_mask)
        noise_parameter = getattr(self.policy, "std", None)
        if noise_parameter is None:
            noise_parameter = getattr(self.policy, "log_std", None)
        if noise_parameter is not None:
            noise_parameter.requires_grad_(False)
        self.optimizer = optim.Adam(
            (parameter for parameter in self.policy.parameters() if parameter.requires_grad),
            lr=self.learning_rate,
        )
        print(
            "[INFO] TANDEMAnchoredPPO actor optimization restricted to first-layer "
            f"input columns {self.actor_trainable_input_columns}; all legacy actor "
            "parameters and action-noise parameters remain frozen; critic remains trainable."
        )

    def _partition_mask(
        self, env_ids: torch.Tensor, remainders: tuple[int, ...]
    ) -> torch.Tensor:
        mask = torch.zeros_like(env_ids, dtype=torch.bool)
        for remainder in remainders:
            mask |= (env_ids % self.ppo_env_partition_modulus) == remainder
        return mask

    def _partitioned_mini_batch_generator(self):
        """Upstream feed-forward generator plus the original environment ids."""

        storage = self.storage
        batch_size = storage.num_envs * storage.num_transitions_per_env
        mini_batch_size = batch_size // self.num_mini_batches
        indices = torch.randperm(
            self.num_mini_batches * mini_batch_size,
            requires_grad=False,
            device=self.device,
        )
        observations = storage.observations.flatten(0, 1)
        actions = storage.actions.flatten(0, 1)
        values = storage.values.flatten(0, 1)
        returns = storage.returns.flatten(0, 1)
        old_actions_log_prob = storage.actions_log_prob.flatten(0, 1)
        advantages = storage.advantages.flatten(0, 1)
        old_mu = storage.mu.flatten(0, 1)
        old_sigma = storage.sigma.flatten(0, 1)
        env_ids = torch.arange(storage.num_envs, device=self.device).repeat(
            storage.num_transitions_per_env
        )
        for _ in range(self.num_learning_epochs):
            for index in range(self.num_mini_batches):
                start = index * mini_batch_size
                stop = (index + 1) * mini_batch_size
                batch_idx = indices[start:stop]
                yield (
                    observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                    (None, None),
                    None,
                    env_ids[batch_idx],
                )

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
    ) -> None:
        # Create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # Compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        # Record observations before env.step()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        # Update the normalizers
        self.policy.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        # Compute value for the last step
        last_values = self.policy.evaluate(obs).detach()
        if not self._partitioned_update:
            self.storage.compute_returns(
                last_values, self.gamma, self.lam,
                normalize_advantage=not self.normalize_advantage_per_mini_batch,
            )
            return
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=False
        )
        env_ids = torch.arange(self.storage.num_envs, device=self.device)
        ppo_mask = self._partition_mask(env_ids, self.ppo_env_remainders)
        selected = self.storage.advantages[:, ppo_mask]
        if not self.normalize_advantage_per_mini_batch:
            selected = (selected - selected.mean()) / (selected.std() + 1.0e-8)
        self.storage.advantages.zero_()
        self.storage.advantages[:, ppo_mask] = selected

    def update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_anchor_kl = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self._partitioned_update:
            generator = self._partitioned_mini_batch_generator()
        elif self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hidden_states_batch,
            masks_batch,
            *partition_tail,
            ) = batch
            env_ids_batch = partition_tail[0] if partition_tail else None
            num_aug = 1  # Number of augmentations per sample. Starts at 1 for no augmentation.
            original_batch_size = obs_batch.batch_size[0]

            if env_ids_batch is None:
                ppo_mask = torch.ones(
                    original_batch_size, dtype=torch.bool, device=self.device
                )
                anchor_mask = ppo_mask
            else:
                ppo_mask = self._partition_mask(
                    env_ids_batch, self.ppo_env_remainders
                )
                anchor_mask = self._partition_mask(
                    env_ids_batch, self.anchor_env_remainders
                )
                if not bool(ppo_mask.any()) or not bool(anchor_mask.any()):
                    raise RuntimeError("Partitioned minibatch lacks PPO or anchor samples")

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # Compute number of augmentations per sample
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.policy.act(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            # Note: We only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl[ppo_mask])

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped)[ppo_mask].mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).squeeze(-1)[ppo_mask].mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).squeeze(-1)[ppo_mask].mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch[ppo_mask].mean()
            )

            if self.anchor_kl_coef > 0.0:
                if self.anchor_policy is None:
                    raise RuntimeError(
                        "TANDEMAnchoredPPO requires set_anchor_from_current_policy() "
                        "after loading the source checkpoint."
                    )
                with torch.inference_mode():
                    self.anchor_policy.act(obs_batch[:original_batch_size][anchor_mask])
                    anchor_mu = self.anchor_policy.action_mean
                    anchor_sigma = self.anchor_policy.action_std
                current_mu = mu_batch[anchor_mask]
                current_sigma = sigma_batch[anchor_mask]
                if self.anchor_action_indices:
                    if max(self.anchor_action_indices) >= current_mu.shape[-1]:
                        raise RuntimeError(
                            "anchor_action_indices exceed policy action dimension "
                            f"{current_mu.shape[-1]}"
                        )
                    indices = torch.as_tensor(
                        self.anchor_action_indices,
                        dtype=torch.long,
                        device=current_mu.device,
                    )
                    anchor_mu = anchor_mu.index_select(-1, indices)
                    anchor_sigma = anchor_sigma.index_select(-1, indices)
                    current_mu = current_mu.index_select(-1, indices)
                    current_sigma = current_sigma.index_select(-1, indices)
                anchor_kl = torch.sum(
                    torch.log(current_sigma / anchor_sigma + 1.0e-5)
                    + (
                        torch.square(anchor_sigma)
                        + torch.square(anchor_mu - current_mu)
                    )
                    / (2.0 * torch.square(current_sigma))
                    - 0.5,
                    dim=-1,
                ).mean()
                loss += self.anchor_kl_coef * anchor_kl
            else:
                anchor_kl = torch.zeros((), device=self.device)

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    # Compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the action_batch from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            # TODO: Move this processing to inside RND module.
            if self.rnd:
                # Extract the rnd_state
                # TODO: Check if we still need torch no grad. It is just an affine transformation.
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch[ppo_mask].mean().item()
            mean_anchor_kl += anchor_kl.item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_anchor_kl /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "anchor_kl": mean_anchor_kl,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # Update the offset for the next parameter
                offset += numel
