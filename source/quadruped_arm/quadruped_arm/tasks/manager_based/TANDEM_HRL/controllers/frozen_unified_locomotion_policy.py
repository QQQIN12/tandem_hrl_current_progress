"""Frozen compact locomotion actor used behind the learned HRL command layer."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..mdp.observations import canonical_yaw_locomotion_state


class FrozenUnifiedLocomotionPolicyProvider:
    """Run the validated 73-D -> compact-16 locomotion policy.

    The provider owns no actuator targets.  It only returns the learned
    12-leg + 4-support action to ``SupportWBCAction``; the measured physical
    wheel basis remains the sole wheel-command owner.
    """

    def __init__(self, env, checkpoint_path: str) -> None:
        self.env = env
        self.device = env.device
        self.checkpoint_path = self._resolve_checkpoint(checkpoint_path)
        self._actor, self._obs_mean, self._obs_std = self._load_actor()
        self._last_action = torch.zeros(
            env.num_envs, self.action_dim, device=self.device
        )
        env.tandem_unified_lower_action = self._last_action
        env.tandem_lower_policy_checkpoint = str(self.checkpoint_path)
        env.tandem_lower_policy_observation_dim = torch.full(
            (env.num_envs,), self.observation_dim, device=self.device
        )

    @staticmethod
    def _resolve_checkpoint(value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Unified locomotion checkpoint not found: {path}"
            )
        return path

    def _load_actor(self) -> tuple[nn.Sequential, torch.Tensor, torch.Tensor]:
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise RuntimeError("Unified checkpoint has no model_state_dict")
        input_weight = state.get("actor.0.weight")
        if not torch.is_tensor(input_weight) or input_weight.ndim != 2:
            raise RuntimeError("Unified checkpoint has no actor input layer")
        self.observation_dim = int(input_weight.shape[1])
        if self.observation_dim not in (73, 89):
            raise RuntimeError(
                "Unified checkpoint observation dim must be 73 or 89, got "
                f"{self.observation_dim}"
            )
        output_weight = state.get("actor.4.weight")
        if not torch.is_tensor(output_weight) or output_weight.ndim != 2:
            raise RuntimeError("Unified checkpoint has no actor output layer")
        self.action_dim = int(output_weight.shape[0])
        if self.action_dim not in (16, 20):
            raise RuntimeError(
                "Unified checkpoint action dim must be 16 or 20, got "
                f"{self.action_dim}"
            )
        expected = {
            "actor.0.weight": (256, self.observation_dim),
            "actor.0.bias": (256,),
            "actor.2.weight": (128, 256),
            "actor.2.bias": (128,),
            "actor.4.weight": (self.action_dim, 128),
            "actor.4.bias": (self.action_dim,),
            "actor_obs_normalizer._mean": (1, self.observation_dim),
            "actor_obs_normalizer._std": (1, self.observation_dim),
        }
        for key, shape in expected.items():
            value = state.get(key)
            actual = None if value is None else tuple(value.shape)
            if actual != shape:
                raise RuntimeError(
                    f"Unified checkpoint contract mismatch for {key}: "
                    f"expected {shape}, got {actual}"
                )
        actor = nn.Sequential(
            nn.Linear(self.observation_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.action_dim),
        ).to(self.device)
        actor.load_state_dict(
            {
                key.removeprefix("actor."): value
                for key, value in state.items()
                if key.startswith("actor.")
            },
            strict=True,
        )
        actor.eval()
        actor.requires_grad_(False)
        return (
            actor,
            state["actor_obs_normalizer._mean"].to(self.device),
            state["actor_obs_normalizer._std"].to(self.device),
        )

    def _observation(self) -> torch.Tensor:
        state = canonical_yaw_locomotion_state(
            self.env, last_compact_action=self._last_action
        )
        if self.observation_dim == 73:
            return state
        sensor = self.env.scene["height_scanner"]
        hits = sensor.data.ray_hits_w[..., 2]
        relative = self.env.scene["robot"].data.root_pos_w[:, 2:3] - hits.reshape(
            self.env.num_envs, -1
        )
        relative = torch.nan_to_num(
            relative, nan=0.0, posinf=2.0, neginf=-2.0
        ).clamp(-1.0, 2.0)
        height = F.adaptive_avg_pool1d(
            relative.unsqueeze(1), 16
        ).squeeze(1)
        return torch.cat((state, height), dim=1)

    def process_actions(self) -> torch.Tensor:
        observation = self._observation()
        if observation.shape != (self.env.num_envs, self.observation_dim):
            raise RuntimeError(
                "Unified lower observation contract mismatch: "
                f"expected {(self.env.num_envs, self.observation_dim)}, "
                f"got {tuple(observation.shape)}"
            )
        normalized = (observation - self._obs_mean) / self._obs_std.clamp_min(
            1.0e-6
        )
        with torch.inference_mode():
            action = self._actor(normalized).clamp(-1.0, 1.0)
        self._last_action.copy_(action)
        return self._last_action

    def reset(self, env_ids=None) -> None:
        self._last_action[env_ids] = 0.0
