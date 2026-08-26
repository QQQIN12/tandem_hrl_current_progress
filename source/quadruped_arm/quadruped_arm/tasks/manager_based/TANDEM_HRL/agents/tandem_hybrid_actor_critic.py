"""Hybrid stochastic policy for TANDEM's learned Task/Skill hierarchy.

The environment consumes a compact 16-D tensor, but ten entries represent
categorical Task/Skill choices and two entries represent binary termination
decisions.  Treating all sixteen entries as independent Gaussians gives PPO a
likelihood that does not match the actions actually executed by the simulator.
This module keeps the environment-facing tensor contract while using the
corresponding Categorical, Normal, and Bernoulli distributions internally.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Normal

from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP


class TANDEMHybridActorCritic(ActorCritic):
    """RSL-RL actor-critic with a dwell-aware mixed action likelihood."""

    TASK_DIM = 4
    SKILL_DIM = 6
    CONTINUOUS_DIM = 4
    TERMINATION_DIM = 2
    ACTION_DIM = TASK_DIM + SKILL_DIM + CONTINUOUS_DIM + TERMINATION_DIM

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_hidden_dims: list[int] = [256, 256, 128],
        critic_hidden_dims: list[int] = [256, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 0.30,
        task_min_dwell_fraction: float = 0.08,
        skill_min_dwell_fraction: float = 0.08,
        task_max_dwell_fraction: float = 1.0,
        skill_max_dwell_fraction: float = 1.0,
        valid_task_ids: tuple[int, ...] = (0, 1, 2, 3),
        valid_skill_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
        active_continuous_dims: tuple[int, ...] = (0, 1, 2, 3),
        task_prior_logits: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        skill_prior_logits: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        modular_task_a_experts: bool = False,
        route_align_task_sign_invariant: bool = False,
        route_align_skill_sign_equivariant: bool = False,
        separate_task_decision_trunk: bool = False,
        factorized_task_family: bool = False,
        separate_route_skill_trunk: bool = False,
        factorized_skill_family: bool = False,
        separate_terrain_task_trunk: bool = False,
        separate_terrain_skill_trunk: bool = False,
        coupled_task_skill_decisions: bool = False,
        **kwargs,
    ):
        inferred_skill_dim = int(num_actions) - (
            self.TASK_DIM + self.CONTINUOUS_DIM + self.TERMINATION_DIM
        )
        if inferred_skill_dim not in (6, 7):
            raise ValueError(
                "TANDEMHybridActorCritic supports six- or seven-Skill layouts; "
                f"got {num_actions} total actions"
            )
        self.SKILL_DIM = inferred_skill_dim
        self.ACTION_DIM = int(num_actions)
        if self.SKILL_DIM == 7 and 5 in valid_skill_ids and 6 not in valid_skill_ids:
            valid_skill_ids = tuple(valid_skill_ids) + (6,)
        if self.SKILL_DIM == 7 and len(skill_prior_logits) == 6:
            skill_prior_logits = tuple(skill_prior_logits) + (skill_prior_logits[5],)
        super().__init__(
            obs,
            obs_groups,
            num_actions,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            **kwargs,
        )
        actor_obs_dim = sum(obs[name].shape[-1] for name in obs_groups["policy"])
        latent_dim = actor_hidden_dims[-1]
        trunk_dims = actor_hidden_dims[:-1]
        self.actor = MLP(actor_obs_dim, latent_dim, trunk_dims, activation)
        self.task_head = nn.Linear(latent_dim, self.TASK_DIM)
        self.skill_head = nn.Linear(latent_dim, self.SKILL_DIM)
        self.continuous_head = nn.Linear(latent_dim, self.CONTINUOUS_DIM)
        self.termination_head = nn.Linear(latent_dim, self.TERMINATION_DIM)
        self.modular_task_a_experts = bool(modular_task_a_experts)
        self.route_align_task_sign_invariant = bool(
            route_align_task_sign_invariant
        )
        self.route_align_skill_sign_equivariant = bool(
            route_align_skill_sign_equivariant
        )
        self.separate_task_decision_trunk = bool(separate_task_decision_trunk)
        self.factorized_task_family = bool(factorized_task_family)
        self.separate_route_skill_trunk = bool(separate_route_skill_trunk)
        self.factorized_skill_family = bool(factorized_skill_family)
        self.separate_terrain_task_trunk = bool(separate_terrain_task_trunk)
        self.separate_terrain_skill_trunk = bool(separate_terrain_skill_trunk)
        self.coupled_task_skill_decisions = bool(coupled_task_skill_decisions)
        self.normalization_update_mode = "all"
        if self.modular_task_a_experts:
            self.heading_actor = MLP(
                actor_obs_dim, latent_dim, trunk_dims, activation
            )
            self.heading_task_head = nn.Linear(latent_dim, self.TASK_DIM)
            self.heading_skill_head = nn.Linear(latent_dim, self.SKILL_DIM)
            self.heading_continuous_head = nn.Linear(
                latent_dim, self.CONTINUOUS_DIM
            )
            self.heading_termination_head = nn.Linear(
                latent_dim, self.TERMINATION_DIM
            )
            # The family gate intentionally sees only deployable heading state:
            # body yaw rate plus route sin/cos(yaw). Feeding the full expert
            # latents allowed PPO to memorize absolute route position in the
            # flat drive/turn curriculum and fail at the real -141 m start.
            self.expert_gate = nn.Sequential(
                nn.Linear(3, 32),
                nn.ELU(),
                nn.Linear(32, 2),
            )
            nn.init.zeros_(self.expert_gate[-1].weight)
            nn.init.zeros_(self.expert_gate[-1].bias)
            self.register_buffer(
                "heading_obs_mean", torch.zeros(1, actor_obs_dim)
            )
            self.register_buffer(
                "heading_obs_std", torch.ones(1, actor_obs_dim)
            )
        if len(task_prior_logits) != self.TASK_DIM or len(skill_prior_logits) != self.SKILL_DIM:
            raise ValueError("Task/Skill prior logits have the wrong dimensions")
        with torch.no_grad():
            self.task_head.bias.copy_(torch.tensor(task_prior_logits, dtype=self.task_head.bias.dtype))
            self.skill_head.bias.copy_(torch.tensor(skill_prior_logits, dtype=self.skill_head.bias.dtype))
        if self.separate_task_decision_trunk:
            # Parameter-isolated Task representation prevents Skill/termination
            # curricula from overwriting the learned Task decision boundary.
            self.task_actor = copy.deepcopy(self.actor)
            self.task_decision_head = copy.deepcopy(self.task_head)
            self.task_actor_obs_normalizer = copy.deepcopy(
                self.actor_obs_normalizer
            )
        if self.separate_route_skill_trunk:
            # Keep the already learned straight/left/right representation
            # isolated from terrain-Skill PPO updates.
            self.route_skill_actor = copy.deepcopy(self.actor)
            self.route_skill_decision_head = copy.deepcopy(self.skill_head)
            self.route_skill_actor_obs_normalizer = copy.deepcopy(
                self.actor_obs_normalizer
            )
        if self.separate_terrain_task_trunk:
            self.terrain_task_actor = copy.deepcopy(self.actor)
            self.terrain_task_decision_head = copy.deepcopy(self.task_head)
            self.terrain_task_actor_obs_normalizer = copy.deepcopy(
                self.actor_obs_normalizer
            )
        if self.separate_terrain_skill_trunk:
            # Terrain-Skill selection must be a function of deployable local
            # geometry, not terrain-row identity, world position, or motion
            # state that changes between randomized rows and the fixed route.
            self.terrain_skill_actor = copy.deepcopy(self.actor)
            self.terrain_skill_decision_head = copy.deepcopy(self.skill_head)
            self.terrain_skill_actor_obs_normalizer = copy.deepcopy(
                self.actor_obs_normalizer
            )
        nn.init.zeros_(self.termination_head.weight)
        nn.init.constant_(self.termination_head.bias, -2.0)

        # Replace the parent's sixteen Gaussian scales with scales only for
        # the four genuinely continuous subgoal/skill-parameter coordinates.
        if hasattr(self, "std"):
            self.std = nn.Parameter(
                init_noise_std * torch.ones(self.CONTINUOUS_DIM)
            )
        else:
            self.log_std = nn.Parameter(
                torch.log(init_noise_std * torch.ones(self.CONTINUOUS_DIM))
            )

        self._last_actor_obs: torch.Tensor | None = None
        self._last_raw_actor_obs: torch.Tensor | None = None
        self.task_min_dwell_fraction = float(task_min_dwell_fraction)
        self.skill_min_dwell_fraction = float(skill_min_dwell_fraction)
        self.task_max_dwell_fraction = float(task_max_dwell_fraction)
        self.skill_max_dwell_fraction = float(skill_max_dwell_fraction)
        if not 0.0 <= self.task_min_dwell_fraction <= self.task_max_dwell_fraction:
            raise ValueError("Task dwell fractions must satisfy 0 <= min <= max")
        if not 0.0 <= self.skill_min_dwell_fraction <= self.skill_max_dwell_fraction:
            raise ValueError("Skill dwell fractions must satisfy 0 <= min <= max")
        if not valid_task_ids or min(valid_task_ids) < 0 or max(valid_task_ids) >= self.TASK_DIM:
            raise ValueError("valid_task_ids must be a non-empty subset of [0, 3]")
        if not valid_skill_ids or min(valid_skill_ids) < 0 or max(valid_skill_ids) >= self.SKILL_DIM:
            raise ValueError(
                f"valid_skill_ids must be a non-empty subset of [0, {self.SKILL_DIM - 1}]"
            )
        if active_continuous_dims and (
            min(active_continuous_dims) < 0 or max(active_continuous_dims) >= self.CONTINUOUS_DIM
        ):
            raise ValueError("active_continuous_dims must be a subset of [0, 3]")
        task_mask = torch.full((self.TASK_DIM,), -torch.inf)
        task_mask[list(valid_task_ids)] = 0.0
        skill_mask = torch.full((self.SKILL_DIM,), -torch.inf)
        skill_mask[list(valid_skill_ids)] = 0.0
        continuous_mask = torch.zeros(self.CONTINUOUS_DIM)
        continuous_mask[list(active_continuous_dims)] = 1.0
        # These are runtime configuration, not learned checkpoint state. This
        # lets a curriculum checkpoint expand to more Task/Skill IDs safely.
        self.register_buffer("task_logit_mask", task_mask, persistent=False)
        self.register_buffer("skill_logit_mask", skill_mask, persistent=False)
        self.register_buffer(
            "continuous_likelihood_mask", continuous_mask, persistent=False
        )
        self._task_distribution: Categorical | None = None
        self._skill_distribution: Categorical | None = None
        self._continuous_distribution: Normal | None = None
        self._termination_distribution: Bernoulli | None = None
        self._action_mean: torch.Tensor | None = None
        self._action_std: torch.Tensor | None = None
        self._entropy: torch.Tensor | None = None

    def _continuous_std(self, mean: torch.Tensor) -> torch.Tensor:
        if self.noise_std_type == "scalar":
            value = self.std.clamp_min(1.0e-4)
        else:
            value = torch.exp(self.log_std).clamp_min(1.0e-4)
        return value.expand_as(mean)

    @staticmethod
    def _one_hot(index: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
        return F.one_hot(index, num_classes=width).to(dtype=dtype)

    @staticmethod
    def _terrain_task_raw(raw_actor_obs: torch.Tensor) -> torch.Tensor:
        """Keep only the deployable local height scan for terrain Tasks."""

        terrain_task_raw = torch.zeros_like(raw_actor_obs)
        terrain_task_raw[:, 68:84] = raw_actor_obs[:, 68:84]
        return terrain_task_raw

    def update_normalization(self, obs) -> None:
        """Update every independent actor normalizer from its actual input.

        RSL-RL only knows about the parent's actor/critic normalizers.  The
        separately learned terrain-Task and route-Skill trunks therefore kept
        stale copied statistics, which can saturate their logits and suppress
        categorical PPO exploration.  Update those statistics explicitly.
        """

        raw_actor_obs = self.get_actor_obs(obs)
        if self.normalization_update_mode == "all":
            super().update_normalization(obs)
        elif self.normalization_update_mode != "terrain_task_only":
            raise RuntimeError(
                "Unknown normalization update mode: "
                f"{self.normalization_update_mode}"
            )
        if self.separate_terrain_task_trunk:
            self.terrain_task_actor_obs_normalizer.update(
                self._terrain_task_raw(raw_actor_obs)
            )
        if (
            self.normalization_update_mode == "all"
            and self.separate_terrain_skill_trunk
        ):
            self.terrain_skill_actor_obs_normalizer.update(
                self._terrain_task_raw(raw_actor_obs)
            )
        if (
            self.normalization_update_mode == "all"
            and self.separate_route_skill_trunk
        ):
            self.route_skill_actor_obs_normalizer.update(raw_actor_obs)

    def set_normalization_update_mode(self, mode: str) -> None:
        """Limit a head-only stage to the normalizer it actually trains."""

        if mode not in ("all", "terrain_task_only"):
            raise ValueError(f"Unsupported normalization update mode: {mode}")
        self.normalization_update_mode = mode

    def reset_terrain_task_normalizer(self) -> None:
        """Reset a stale copied terrain-Task normalizer before a fresh stage."""

        normalizer = self.terrain_task_actor_obs_normalizer
        normalizer._mean.zero_()
        normalizer._var.fill_(1.0)
        normalizer._std.fill_(1.0)
        normalizer.count.zero_()

    def _actor_outputs(
        self,
        actor_obs: torch.Tensor,
        raw_actor_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        terrain_latent = self.actor(actor_obs)
        terrain_task = self.task_head(terrain_latent)
        if self.separate_terrain_task_trunk:
            if raw_actor_obs is None:
                raise RuntimeError(
                    "Separate terrain Task trunk requires raw observations"
                )
            # Terrain Tasks use only the local deployable height scan.
            # Proprioception created a stationary-versus-moving shortcut even
            # though this Task label is purely about nearby geometry.
            terrain_task_raw = self._terrain_task_raw(raw_actor_obs)
            terrain_task_obs = self.terrain_task_actor_obs_normalizer(
                terrain_task_raw
            )
            terrain_task = self.terrain_task_decision_head(
                self.terrain_task_actor(terrain_task_obs)
            )
        terrain_skill = self.skill_head(terrain_latent)
        if self.separate_terrain_skill_trunk:
            if raw_actor_obs is None:
                raise RuntimeError(
                    "Separate terrain Skill trunk requires raw observations"
                )
            terrain_skill_raw = self._terrain_task_raw(raw_actor_obs)
            terrain_skill_obs = self.terrain_skill_actor_obs_normalizer(
                terrain_skill_raw
            )
            terrain_skill = self.terrain_skill_decision_head(
                self.terrain_skill_actor(terrain_skill_obs)
            )
        terrain_continuous = self.continuous_head(terrain_latent)
        terrain_termination = self.termination_head(terrain_latent)
        route_skill = terrain_skill
        if self.route_align_skill_sign_equivariant:
            if raw_actor_obs is None:
                raise RuntimeError(
                    "Sign-equivariant Task-A Skills require raw observations"
                )
            # Route direction is a causal function of signed heading error.
            # Feeding terrain, action history, and hierarchy memory allowed
            # the supervised head to validate well on teacher rollouts while
            # collapsing one direction during autonomous deployment.
            route_skill_raw = torch.zeros_like(raw_actor_obs)
            route_skill_raw[:, 63] = raw_actor_obs[:, 63]
            route_skill_raw[:, 64] = raw_actor_obs[:, 64]
            mirrored_raw = route_skill_raw.clone()
            mirrored_raw[:, 63] *= -1.0
            if self.separate_route_skill_trunk:
                route_obs = self.route_skill_actor_obs_normalizer(
                    route_skill_raw
                )
                route_skill = self.route_skill_decision_head(
                    self.route_skill_actor(route_obs)
                )
                mirrored_obs = self.route_skill_actor_obs_normalizer(
                    mirrored_raw
                )
                mirrored_skill = self.route_skill_decision_head(
                    self.route_skill_actor(mirrored_obs)
                )
            else:
                mirrored_obs = self.actor_obs_normalizer(mirrored_raw)
                mirrored_skill = self.skill_head(self.actor(mirrored_obs))
            equivariant_rows = []
            for index in range(self.SKILL_DIM):
                mirror_index = 4 if index == 3 else 3 if index == 4 else index
                equivariant_rows.append(
                    0.5
                    * (
                        route_skill[:, index]
                        + mirrored_skill[:, mirror_index]
                    )
                )
            route_skill = torch.stack(equivariant_rows, dim=-1)
            if not self.factorized_skill_family:
                terrain_skill = route_skill
        route_family = None
        if self.route_align_task_sign_invariant:
            # Task 2 means "route alignment is needed" and is invariant to
            # whether correction is left or right.  Preserve signed features
            # for the Skill head, which must still choose Skill 3 versus 4.
            # Task-A route-family selection is a function of absolute yaw,
            # not yaw-rate.  Feeding yaw-rate creates a causal self-lock:
            # selecting a Turn Skill generates the feature that keeps Task 2
            # active even after the heading error has crossed the dead band.
            if raw_actor_obs is None:
                raise RuntimeError(
                    "Sign-invariant Task-A routing requires raw observations"
                )
            # Route alignment is a yaw-only Task-family decision.  Strip
            # terrain, absolute progress, action history, and hierarchy memory
            # so this branch cannot relearn a position/terrain shortcut.
            task_raw = torch.zeros_like(raw_actor_obs)
            task_raw[:, 63] = raw_actor_obs[:, 63].abs()
            task_raw[:, 64] = raw_actor_obs[:, 64]
            if self.separate_task_decision_trunk:
                route_task = self.task_decision_head(
                    self.task_actor(task_raw)
                )
            else:
                route_task = self.task_head(self.actor(task_raw))
            if self.factorized_task_family:
                route_family = F.log_softmax(route_task[:, (0, 2)], dim=-1)
                terrain_family = F.log_softmax(
                    terrain_task[:, (0, 1)], dim=-1
                )
                terrain_task = torch.stack(
                    (
                        route_family[:, 0] + terrain_family[:, 0],
                        terrain_family[:, 1],
                        terrain_family[:, 0] + route_family[:, 1],
                        torch.full_like(route_family[:, 0], -20.0),
                    ),
                    dim=-1,
                )
            else:
                terrain_task = route_task
        if self.factorized_skill_family:
            if route_family is None:
                raise RuntimeError(
                    "Factorized Skill family requires factorized Task family"
                )
            route_skill_local = F.log_softmax(
                route_skill[:, (3, 4)], dim=-1
            )
            disabled = torch.full_like(route_family[:, 0], -20.0)
            if self.SKILL_DIM == 7:
                # Conditional learned decomposition:
                #   adverse terrain -> directional traversal Skill 5/6;
                #   ordinary terrain -> Forward or signed route correction.
                # This prevents a small yaw error at an obstacle from
                # suppressing the learned terrain family while keeping every
                # branch probability supplied by a learned head.
                adverse_skill_local = F.log_softmax(
                    terrain_skill[:, (5, 6)], dim=-1
                )
                terrain_skill_parts = [
                    disabled,
                    terrain_family[:, 0] + route_family[:, 0],
                    disabled,
                    terrain_family[:, 0]
                    + route_family[:, 1]
                    + route_skill_local[:, 0],
                    terrain_family[:, 0]
                    + route_family[:, 1]
                    + route_skill_local[:, 1],
                    terrain_family[:, 1] + adverse_skill_local[:, 0],
                    terrain_family[:, 1] + adverse_skill_local[:, 1],
                ]
            else:
                terrain_indices = (1, 2, 5)
                terrain_skill_local = F.log_softmax(
                    terrain_skill[:, terrain_indices], dim=-1
                )
                terrain_skill_parts = [
                    disabled,
                    route_family[:, 0] + terrain_skill_local[:, 0],
                    route_family[:, 0] + terrain_skill_local[:, 1],
                    route_family[:, 1] + route_skill_local[:, 0],
                    route_family[:, 1] + route_skill_local[:, 1],
                    route_family[:, 0] + terrain_skill_local[:, 2],
                ]
            terrain_skill = torch.stack(terrain_skill_parts, dim=-1)
        if not self.modular_task_a_experts:
            return (
                terrain_task,
                terrain_skill,
                terrain_continuous,
                terrain_termination,
            )
        if raw_actor_obs is None:
            raise RuntimeError("Modular Task-A experts require raw actor observations")
        heading_obs = (raw_actor_obs - self.heading_obs_mean) / self.heading_obs_std.clamp_min(
            1.0e-6
        )
        heading_latent = self.heading_actor(heading_obs)
        heading_task = self.heading_task_head(heading_latent)
        heading_skill = self.heading_skill_head(heading_latent)
        heading_continuous = self.heading_continuous_head(heading_latent)
        heading_termination = self.heading_termination_head(heading_latent)
        # 96-D Task-A observation contract: root_ang_vel_b.z=5 and the route
        # packet stores sin(yaw), cos(yaw) at 63, 64.
        gate_logits = self.expert_gate(raw_actor_obs[:, (5, 63, 64)])
        log_gate = F.log_softmax(gate_logits, dim=-1)
        gate = log_gate.exp()
        terrain_gate = log_gate[:, 0]
        heading_gate = log_gate[:, 1]

        # Treat each branch as a disjoint conditional expert. Raw logits from
        # independently trained policies have arbitrary offsets/temperatures,
        # so normalize locally and let the learned gate own the cross-expert
        # comparison. Traversal owns drive/slope/stairs; heading owns turns.
        # Keeping drive in both branches would add its probability twice and
        # systematically suppress the rare terrain Skills.
        terrain_task_local = F.log_softmax(terrain_task[:, (0, 1)], dim=-1)
        terrain_indices = (1, 2, 5, 6) if self.SKILL_DIM == 7 else (1, 2, 5)
        terrain_skill_local = F.log_softmax(
            terrain_skill[:, terrain_indices], dim=-1
        )
        heading_skill_local = F.log_softmax(heading_skill[:, (3, 4)], dim=-1)

        task_logits = torch.stack(
            (
                terrain_task_local[:, 0] + terrain_gate,
                terrain_task_local[:, 1] + terrain_gate,
                heading_gate,
                torch.zeros_like(terrain_gate),
            ),
            dim=-1,
        )
        skill_logit_parts = [
            torch.zeros_like(terrain_gate),
            terrain_skill_local[:, 0] + terrain_gate,
            terrain_skill_local[:, 1] + terrain_gate,
            heading_skill_local[:, 0] + heading_gate,
            heading_skill_local[:, 1] + heading_gate,
            terrain_skill_local[:, 2] + terrain_gate,
        ]
        if self.SKILL_DIM == 7:
            skill_logit_parts.append(terrain_skill_local[:, 3] + terrain_gate)
        skill_logits = torch.stack(skill_logit_parts, dim=-1)
        continuous = (
            gate[:, 0:1] * terrain_continuous
            + gate[:, 1:2] * heading_continuous
        )
        termination = (
            gate[:, 0:1] * terrain_termination
            + gate[:, 1:2] * heading_termination
        )
        return task_logits, skill_logits, continuous, termination

    def _build_distributions(
        self,
        actor_obs: torch.Tensor,
        actions: torch.Tensor | None = None,
        raw_actor_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        task_logits, skill_logits, continuous_mean, termination_logits = (
            self._actor_outputs(actor_obs, raw_actor_obs)
        )
        task = Categorical(logits=task_logits + self.task_logit_mask)
        skill = Categorical(logits=skill_logits + self.skill_logit_mask)
        continuous = Normal(continuous_mean, self._continuous_std(continuous_mean))
        termination = Bernoulli(logits=termination_logits)

        if actions is None:
            task_id = task.sample()
            skill_id = skill.sample()
            continuous_action = continuous.sample()
            termination_bit = termination.sample()
        else:
            task_id = actions[:, : self.TASK_DIM].argmax(dim=-1)
            skill_id = actions[
                :, self.TASK_DIM : self.TASK_DIM + self.SKILL_DIM
            ].argmax(dim=-1)
            continuous_start = self.TASK_DIM + self.SKILL_DIM
            continuous_action = actions[
                :, continuous_start : continuous_start + self.CONTINUOUS_DIM
            ]
            termination_bit = (
                actions[:, -self.TERMINATION_DIM :] > 0.0
            ).to(actor_obs.dtype)

        task_code = self._one_hot(task_id, self.TASK_DIM, actor_obs.dtype)
        skill_code = self._one_hot(skill_id, self.SKILL_DIM, actor_obs.dtype)
        termination_action = 2.0 * termination_bit - 1.0

        task_prob = task.probs
        skill_prob = skill.probs
        termination_prob = termination.probs
        self._task_distribution = task
        self._skill_distribution = skill
        self._continuous_distribution = continuous
        self._termination_distribution = termination
        self._action_mean = torch.cat(
            (
                task_prob,
                skill_prob,
                continuous_mean,
                2.0 * termination_prob - 1.0,
            ),
            dim=-1,
        )
        self._action_std = torch.cat(
            (
                torch.sqrt(task_prob * (1.0 - task_prob) + 1.0e-6),
                torch.sqrt(skill_prob * (1.0 - skill_prob) + 1.0e-6),
                continuous.stddev,
                2.0
                * torch.sqrt(
                    termination_prob * (1.0 - termination_prob) + 1.0e-6
                ),
            ),
            dim=-1,
        )
        self._entropy = (
            task.entropy()
            + skill.entropy()
            + continuous.entropy().sum(dim=-1)
            + termination.entropy().sum(dim=-1)
        )
        return torch.cat(
            (task_code, skill_code, continuous_action, termination_action), dim=-1
        )

    @property
    def action_mean(self) -> torch.Tensor:
        return self._action_mean

    @property
    def action_std(self) -> torch.Tensor:
        return self._action_std

    @property
    def entropy(self) -> torch.Tensor:
        return self._entropy

    def act(self, obs, **kwargs) -> torch.Tensor:
        raw_actor_obs = self.get_actor_obs(obs)
        actor_obs = self.actor_obs_normalizer(raw_actor_obs)
        self._last_actor_obs = actor_obs
        self._last_raw_actor_obs = raw_actor_obs
        if torch.is_grad_enabled():
            with torch.no_grad():
                return self._build_distributions(
                    actor_obs, raw_actor_obs=raw_actor_obs
                )
        return self._build_distributions(
            actor_obs, raw_actor_obs=raw_actor_obs
        )

    def act_inference(self, obs) -> torch.Tensor:
        raw_actor_obs = self.get_actor_obs(obs)
        actor_obs = self.actor_obs_normalizer(raw_actor_obs)
        task_logits, skill_logits, continuous, termination_logits = (
            self._actor_outputs(actor_obs, raw_actor_obs)
        )
        task_id = (task_logits + self.task_logit_mask).argmax(dim=-1)
        skill_id = (skill_logits + self.skill_logit_mask).argmax(dim=-1)
        termination = torch.where(
            termination_logits > 0.0,
            torch.ones_like(termination_logits),
            -torch.ones_like(termination_logits),
        )
        return torch.cat(
            (
                self._one_hot(task_id, self.TASK_DIM, actor_obs.dtype),
                self._one_hot(skill_id, self.SKILL_DIM, actor_obs.dtype),
                continuous,
                termination,
            ),
            dim=-1,
        )

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if self._last_actor_obs is None or self._last_raw_actor_obs is None:
            raise RuntimeError("act() must be called before get_actions_log_prob()")
        self._build_distributions(
            self._last_actor_obs,
            actions=actions,
            raw_actor_obs=self._last_raw_actor_obs,
        )
        task_id = actions[:, : self.TASK_DIM].argmax(dim=-1)
        continuous_start = self.TASK_DIM + self.SKILL_DIM
        skill_id = actions[:, self.TASK_DIM : continuous_start].argmax(dim=-1)
        termination_bit = (
            actions[:, -self.TERMINATION_DIM :] > 0.0
        ).to(actions.dtype)
        # Task-A's observation ends with normalized task/skill dwell.  An
        # option candidate and its termination sample have no environment
        # effect before minimum dwell, while maximum dwell forces a new
        # categorical decision regardless of the termination sample.  Masking
        # those likelihood terms makes PPO match the semi-Markov action that
        # was actually executed rather than crediting ignored proposals.
        task_dwell = self._last_raw_actor_obs[:, -2]
        skill_dwell = self._last_raw_actor_obs[:, -1]
        task_can_terminate = (
            (task_dwell >= self.task_min_dwell_fraction)
            & (task_dwell < self.task_max_dwell_fraction)
        ).to(actions.dtype)
        skill_can_terminate = (
            (skill_dwell >= self.skill_min_dwell_fraction)
            & (skill_dwell < self.skill_max_dwell_fraction)
        ).to(actions.dtype)
        task_forced = (task_dwell >= self.task_max_dwell_fraction).to(
            actions.dtype
        )
        skill_forced = (skill_dwell >= self.skill_max_dwell_fraction).to(
            actions.dtype
        )
        if self.coupled_task_skill_decisions:
            joint_can_terminate = task_can_terminate * skill_can_terminate
            joint_forced = torch.maximum(task_forced, skill_forced)
            joint_termination_bit = torch.maximum(
                termination_bit[:, 0], termination_bit[:, 1]
            )
            joint_decision = torch.maximum(
                joint_can_terminate * joint_termination_bit,
                joint_forced,
            )
            task_can_terminate = joint_can_terminate
            skill_can_terminate = joint_can_terminate
            task_forced = joint_forced
            skill_forced = joint_forced
        task_decision = torch.maximum(
            task_can_terminate * termination_bit[:, 0],
            task_forced,
        )
        skill_decision = torch.maximum(
            skill_can_terminate * termination_bit[:, 1],
            skill_forced,
        )
        if self.coupled_task_skill_decisions:
            task_decision = joint_decision
            skill_decision = joint_decision
        termination_log_prob = self._termination_distribution.log_prob(
            termination_bit
        )
        if self.coupled_task_skill_decisions:
            termination_probability = self._termination_distribution.probs
            joint_probability = 1.0 - (
                (1.0 - termination_probability[:, 0])
                * (1.0 - termination_probability[:, 1])
            )
            task_categorical_weight = torch.maximum(
                task_can_terminate * joint_probability, task_forced
            )
            skill_categorical_weight = task_categorical_weight
        else:
            task_categorical_weight = torch.maximum(
                task_can_terminate * self._termination_distribution.probs[:, 0],
                task_forced,
            )
            skill_categorical_weight = torch.maximum(
                skill_can_terminate * self._termination_distribution.probs[:, 1],
                skill_forced,
            )
        self._entropy = (
            (self._continuous_distribution.entropy() * self.continuous_likelihood_mask).sum(dim=-1)
            + task_can_terminate * self._termination_distribution.entropy()[:, 0]
            + skill_can_terminate * self._termination_distribution.entropy()[:, 1]
            + task_categorical_weight * self._task_distribution.entropy()
            + skill_categorical_weight * self._skill_distribution.entropy()
        )
        return (
            task_decision * self._task_distribution.log_prob(task_id)
            + skill_decision * self._skill_distribution.log_prob(skill_id)
            + (
                self._continuous_distribution.log_prob(
                    actions[
                        :, continuous_start : continuous_start + self.CONTINUOUS_DIM
                    ]
                )
                * self.continuous_likelihood_mask
            ).sum(dim=-1)
            + task_can_terminate * termination_log_prob[:, 0]
            + skill_can_terminate * termination_log_prob[:, 1]
        )
