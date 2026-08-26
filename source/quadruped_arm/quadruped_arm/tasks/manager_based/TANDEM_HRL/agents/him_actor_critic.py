"""Isaac Lab adapter of HIMLoco's estimator-based actor-critic."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.modules import ActorCritic


# Accepted Logic-TARS B2-W action ABI:
# [FR legs, FL legs, RR legs, RL legs, FL, FR, RL, RR wheels].
# Upstream HIMLoco ABI:
# [FL, FR, RL, RR], each [hip, thigh, calf, wheel].
ACCEPTED_B2W_TO_HIM_SOURCE_ACTION = (
    3, 4, 5, 12,
    0, 1, 2, 13,
    9, 10, 11, 14,
    6, 7, 8, 15,
)


def accepted_b2w_observation_to_him_actor_input(
    observation: torch.Tensor,
) -> torch.Tensor:
    """Map the accepted 53-D flat ABI into a neutral 76-D HIM actor input."""

    if observation.shape[-1] != 53:
        raise ValueError(f"Expected accepted B2-W observation53, got {observation.shape}")
    mapped = observation.new_zeros(*observation.shape[:-1], 76)
    mapped[..., :9] = observation[..., :9]
    # Position: source-interleaved FL, FR, RL, RR; wheel angles stay zero.
    mapped[..., 9:12] = observation[..., 12:15]
    mapped[..., 13:16] = observation[..., 9:12]
    mapped[..., 17:20] = observation[..., 18:21]
    mapped[..., 21:24] = observation[..., 15:18]
    # Velocity: wheel order in the accepted checkpoint is FL, FR, RL, RR.
    mapped[..., 25:28] = observation[..., 24:27]
    mapped[..., 28] = observation[..., 33]
    mapped[..., 29:32] = observation[..., 21:24]
    mapped[..., 32] = observation[..., 34]
    mapped[..., 33:36] = observation[..., 30:33]
    mapped[..., 36] = observation[..., 35]
    mapped[..., 37:40] = observation[..., 27:30]
    mapped[..., 40] = observation[..., 36]
    for target_index, accepted_index in enumerate(ACCEPTED_B2W_TO_HIM_SOURCE_ACTION):
        mapped[..., 41 + target_index] = observation[..., 37 + accepted_index]
    # 57:76 are learned velocity/terrain estimates and are neutral at transfer.
    return mapped


def transplant_accepted_b2w_input_weight(
    source: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Return a 53->76 first-layer transplant with exact behavior preservation."""

    if source.ndim != 2 or source.shape[1] != 53:
        raise ValueError(f"Expected source input weight (*,53), got {source.shape}")
    if target.ndim != 2 or target.shape != (source.shape[0], 76):
        raise ValueError(f"Expected target input weight ({source.shape[0]},76), got {target.shape}")
    # If y=Mx, source W*x is preserved by placing each source column on the
    # corresponding y channel.  The assignment below is the weight-space dual
    # of accepted_b2w_observation_to_him_actor_input.
    merged = target.clone().zero_()
    merged[:, :9] = source[:, :9]
    merged[:, 9:12] = source[:, 12:15]
    merged[:, 13:16] = source[:, 9:12]
    merged[:, 17:20] = source[:, 18:21]
    merged[:, 21:24] = source[:, 15:18]
    merged[:, 25:28] = source[:, 24:27]
    merged[:, 28] = source[:, 33]
    merged[:, 29:32] = source[:, 21:24]
    merged[:, 32] = source[:, 34]
    merged[:, 33:36] = source[:, 30:33]
    merged[:, 36] = source[:, 35]
    merged[:, 37:40] = source[:, 27:30]
    merged[:, 40] = source[:, 36]
    for target_index, accepted_index in enumerate(ACCEPTED_B2W_TO_HIM_SOURCE_ACTION):
        merged[:, 41 + target_index] = source[:, 37 + accepted_index]
    return merged


def transplant_accepted_b2w_output(source: torch.Tensor) -> torch.Tensor:
    """Permute accepted B2-W actor rows into the upstream HIMLoco action ABI."""

    if source.shape[0] != 16:
        raise ValueError(f"Expected 16 accepted action rows, got {source.shape}")
    return source[list(ACCEPTED_B2W_TO_HIM_SOURCE_ACTION)].clone()


def _activation(name: str) -> nn.Module:
    if name == "elu":
        return nn.ELU()
    if name == "relu":
        return nn.ReLU()
    if name == "selu":
        return nn.SELU()
    if name == "silu":
        return nn.SiLU()
    if name == "lrelu":
        return nn.LeakyReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported HIMLoco activation: {name}")


class TANDEMHIMEstimator(nn.Module):
    """Velocity plus contrastive terrain estimator from upstream HIMLoco."""

    def __init__(
        self,
        temporal_steps: int = 6,
        num_one_step_obs: int = 57,
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 10.0,
        num_prototypes: int = 32,
        temperature: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_one_step_obs = num_one_step_obs
        self.max_grad_norm = max_grad_norm
        self.temperature = temperature
        self.encoder = nn.Sequential(
            nn.Linear(temporal_steps * num_one_step_obs, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 19),
        )
        self.target = nn.Sequential(
            nn.Linear(num_one_step_obs, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 16),
        )
        self.proto = nn.Embedding(num_prototypes, 16)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = self.encoder(history.detach())
        return parts[..., :3].detach(), F.normalize(parts[..., 3:], dim=-1).detach()

    @staticmethod
    @torch.no_grad()
    def _sinkhorn(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
        q = torch.exp(scores / eps).T
        k, batch = q.shape
        q /= q.sum()
        for _ in range(iters):
            q /= q.sum(dim=1, keepdim=True)
            q /= k
            q /= q.sum(dim=0, keepdim=True)
            q /= batch
        return (q * batch).T

    def update(
        self,
        history: torch.Tensor,
        next_critic_obs: torch.Tensor,
        learning_rate: float,
    ) -> tuple[float, float]:
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        true_velocity = next_critic_obs[:, 57:60].detach()
        next_proprio = next_critic_obs[:, 3:60].detach()
        source_parts = self.encoder(history)
        predicted_velocity = source_parts[:, :3]
        source_latent = F.normalize(source_parts[:, 3:], dim=-1)
        target_latent = F.normalize(self.target(next_proprio), dim=-1)
        with torch.no_grad():
            self.proto.weight.copy_(F.normalize(self.proto.weight.data, dim=-1))
        source_scores = source_latent @ self.proto.weight.T
        target_scores = target_latent @ self.proto.weight.T
        with torch.no_grad():
            source_assign = self._sinkhorn(source_scores)
            target_assign = self._sinkhorn(target_scores)
        source_logp = F.log_softmax(source_scores / self.temperature, dim=-1)
        target_logp = F.log_softmax(target_scores / self.temperature, dim=-1)
        swap_loss = -0.5 * (
            source_assign * target_logp + target_assign * source_logp
        ).mean()
        estimation_loss = F.mse_loss(predicted_velocity, true_velocity)
        loss = estimation_loss + swap_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return estimation_loss.item(), swap_loss.item()


class TANDEMHIMActorCritic(ActorCritic):
    """HIMLoco actor with a 57D current frame and learned 19D estimate."""

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions: int,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_noise_std=1.0,
        **kwargs,
    ) -> None:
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
        actor_dim = self.get_actor_obs(obs).shape[-1]
        critic_dim = self.get_critic_obs(obs).shape[-1]
        if actor_dim != 342 or critic_dim != 262 or num_actions != 16:
            raise ValueError(
                "TANDEMHIMActorCritic requires actor342/critic262/action16, "
                f"got {actor_dim}/{critic_dim}/{num_actions}"
            )
        self.estimator = TANDEMHIMEstimator()
        dims = [76, *actor_hidden_dims, num_actions]
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(_activation(activation))
        self.actor = nn.Sequential(*layers)
        print(f"HIM Actor MLP: {self.actor}")
        print(f"HIM Estimator: {self.estimator.encoder}")

    @staticmethod
    def _source_order(history: torch.Tensor) -> torch.Tensor:
        # Isaac Lab stores oldest-to-newest; upstream HIMLoco stores current first.
        return history.reshape(-1, 6, 57).flip(1).reshape(-1, 342)

    def _actor_input(self, history: torch.Tensor) -> torch.Tensor:
        history = self.get_him_history(history)
        with torch.no_grad():
            velocity, latent = self.estimator(history)
        return torch.cat((history[:, :57], velocity, latent), dim=-1)

    def get_him_history(self, actor_observation: torch.Tensor) -> torch.Tensor:
        """Return current-first 342-D HIM history used by the estimator."""

        return self._source_order(actor_observation)

    def _update_distribution(self, history: torch.Tensor) -> None:
        mean = self.actor(self._actor_input(history))
        self.distribution = Normal(mean, self.std.expand_as(mean))

    def act_inference(self, obs) -> torch.Tensor:
        history = self.actor_obs_normalizer(self.get_actor_obs(obs))
        return self.actor(self._actor_input(history))


class TANDEMPerceptiveHIMActorCritic(TANDEMHIMActorCritic):
    """HIMLoco temporal actor with a current 17x11 stair-height encoder.

    Each of the six manager frames is 244-D (57-D HIM proprio + 187-D scan).
    Only proprio is passed to the exact HIM estimator; the newest scan is
    encoded independently and appended after the 76-D transferred actor input.
    """

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions: int,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_noise_std=1.0,
        height_hidden_dims=(128, 64),
        **kwargs,
    ) -> None:
        ActorCritic.__init__(
            self,
            obs,
            obs_groups,
            num_actions,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            **kwargs,
        )
        actor_dim = self.get_actor_obs(obs).shape[-1]
        critic_dim = self.get_critic_obs(obs).shape[-1]
        if actor_dim != 1464 or critic_dim != 262 or num_actions != 16:
            raise ValueError(
                "TANDEMPerceptiveHIMActorCritic requires "
                "actor1464/critic262/action16, "
                f"got {actor_dim}/{critic_dim}/{num_actions}"
            )
        self.estimator = TANDEMHIMEstimator()
        height_dims = [187, *height_hidden_dims]
        height_layers: list[nn.Module] = []
        for index in range(len(height_dims) - 1):
            height_layers.append(nn.Linear(height_dims[index], height_dims[index + 1]))
            height_layers.append(_activation(activation))
        self.height_encoder = nn.Sequential(*height_layers)
        height_latent_dim = height_dims[-1]
        dims = [76 + height_latent_dim, *actor_hidden_dims, num_actions]
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(_activation(activation))
        self.actor = nn.Sequential(*layers)
        print(f"Perceptive HIM Actor MLP: {self.actor}")
        print(f"Perceptive HIM Height Encoder: {self.height_encoder}")

    def _split_perceptive_history(
        self, actor_observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frames = actor_observation.reshape(-1, 6, 244).flip(1)
        him_history = frames[:, :, :57].reshape(-1, 342)
        current_height = frames[:, 0, 57:244]
        return him_history, current_height

    def get_him_history(self, actor_observation: torch.Tensor) -> torch.Tensor:
        history, _ = self._split_perceptive_history(actor_observation)
        return history

    def _actor_input(self, actor_observation: torch.Tensor) -> torch.Tensor:
        history, current_height = self._split_perceptive_history(actor_observation)
        with torch.no_grad():
            velocity, latent = self.estimator(history)
        height_latent = self.height_encoder(current_height)
        return torch.cat(
            (history[:, :57], velocity, latent, height_latent), dim=-1
        )
