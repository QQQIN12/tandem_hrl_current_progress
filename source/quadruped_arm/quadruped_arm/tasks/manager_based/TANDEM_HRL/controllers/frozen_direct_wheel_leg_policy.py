"""Frozen 53-D direct wheel-leg PPO executor for upper-level HRL tasks."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..mdp.atec_skill import (
    LEG_JOINTS,
    WHEEL_JOINTS,
    atec_wheel_leg_canonical_policy_state,
    atec_wheel_leg_policy_state,
)


class FrozenDirectWheelLegPolicyProvider:
    """Own direct leg-position and wheel-velocity targets from a frozen PPO."""

    LEG_SCALES = (0.125, 0.25, 0.25) * 4
    LEG_MIRROR = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
    LEG_MIRROR_SIGNS = (-1.0, 1.0, 1.0) * 4
    WHEEL_MIRROR = (1, 0, 3, 2)
    WHEEL_SCALE = 5.0

    def __init__(
        self,
        env,
        checkpoint_path: str,
        skill_checkpoint_paths: tuple[str, ...] = (),
        policy_canonical: bool = True,
        skill_policy_canonical: tuple[bool, ...] = (),
    ) -> None:
        self.env = env
        self.device = env.device
        self.robot = env.scene["robot"]
        configured_paths = tuple(skill_checkpoint_paths)
        if configured_paths and len(configured_paths) != 6:
            raise ValueError(
                "Direct locomotion Skill bank requires exactly 6 checkpoints"
            )
        if not configured_paths:
            if not checkpoint_path:
                raise ValueError("Direct locomotion policy checkpoint is empty")
            configured_paths = (checkpoint_path,) * 6
        configured_canonical = tuple(bool(value) for value in skill_policy_canonical)
        if configured_canonical and len(configured_canonical) != 6:
            raise ValueError(
                "Direct locomotion Skill bank requires exactly 6 frame flags"
            )
        if not configured_canonical:
            configured_canonical = (bool(policy_canonical),) * 6
        self.skill_policy_canonical = configured_canonical
        self.checkpoint_paths = tuple(
            self._resolve_checkpoint(value) for value in configured_paths
        )
        self.checkpoint_path = self.checkpoint_paths[0]
        self.leg_ids, _ = self.robot.find_joints(
            list(LEG_JOINTS), preserve_order=True
        )
        self.wheel_ids, _ = self.robot.find_joints(
            list(WHEEL_JOINTS), preserve_order=True
        )
        if len(self.leg_ids) != 12 or len(self.wheel_ids) != 4:
            raise RuntimeError("Frozen direct policy requires 12 legs and 4 wheels")
        loaded = {}
        for path in dict.fromkeys(self.checkpoint_paths):
            loaded[path] = self._load_actor(path)
        self.skill_models = tuple(loaded[path] for path in self.checkpoint_paths)
        self.last_action = torch.zeros(env.num_envs, 16, device=self.device)
        self.physical_action = torch.zeros_like(self.last_action)
        self.previous_skill_ids = torch.zeros(
            env.num_envs, dtype=torch.long, device=self.device
        )
        self.leg_scale = self.last_action.new_tensor(self.LEG_SCALES).view(1, 12)
        self.leg_offset = self.robot.data.default_joint_pos[:, self.leg_ids].clone()
        env.tandem_direct_lower_action = self.last_action
        env.tandem_lower_policy_checkpoint = str(self.checkpoint_path)
        env.tandem_lower_skill_policy_checkpoints = tuple(
            str(path) for path in self.checkpoint_paths
        )
        env.tandem_lower_skill_policy_canonical = self.skill_policy_canonical
        env.tandem_lower_policy_observation_dim = torch.full(
            (env.num_envs,), 53, device=self.device
        )

    @staticmethod
    def _resolve_checkpoint(value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Direct locomotion checkpoint not found: {path}")
        return path

    def _load_actor(
        self, checkpoint_path: Path
    ) -> tuple[nn.Sequential, torch.Tensor, torch.Tensor]:
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise RuntimeError("Direct checkpoint has no model_state_dict")
        weight_keys = sorted(
            (
                key
                for key, value in state.items()
                if key.startswith("actor.")
                and key.endswith(".weight")
                and torch.is_tensor(value)
                and value.ndim == 2
            ),
            key=lambda key: int(key.split(".")[1]),
        )
        if not weight_keys:
            raise RuntimeError("Direct checkpoint has no actor linear layers")
        if int(state[weight_keys[0]].shape[1]) != 53:
            raise RuntimeError("Direct checkpoint actor input must be 53-D")
        if int(state[weight_keys[-1]].shape[0]) != 16:
            raise RuntimeError("Direct checkpoint actor output must be 16-D")
        modules: list[nn.Module] = []
        for index, key in enumerate(weight_keys):
            weight = state[key]
            modules.append(nn.Linear(int(weight.shape[1]), int(weight.shape[0])))
            if index + 1 < len(weight_keys):
                modules.append(nn.ELU())
        actor = nn.Sequential(*modules).to(self.device)
        actor_state = {
            key.removeprefix("actor."): value
            for key, value in state.items()
            if key.startswith("actor.")
        }
        actor.load_state_dict(actor_state, strict=True)
        actor.eval()
        actor.requires_grad_(False)
        mean = state.get("actor_obs_normalizer._mean")
        std = state.get("actor_obs_normalizer._std")
        if not torch.is_tensor(mean) or tuple(mean.shape) != (1, 53):
            raise RuntimeError("Direct checkpoint has no 53-D actor normalizer mean")
        if not torch.is_tensor(std) or tuple(std.shape) != (1, 53):
            raise RuntimeError("Direct checkpoint has no 53-D actor normalizer std")
        return actor, mean.to(self.device), std.to(self.device)

    def process_actions(self) -> torch.Tensor:
        skill_ids = getattr(self.env, "tandem_hrl_skill_id", None)
        if skill_ids is None:
            skill_ids = torch.zeros(
                self.env.num_envs, dtype=torch.long, device=self.device
            )
        skill_ids = skill_ids.to(device=self.device, dtype=torch.long).clamp(0, 5)
        switched = skill_ids != self.previous_skill_ids
        self.last_action[switched] = 0.0
        self.previous_skill_ids.copy_(skill_ids)
        canonical_observation = atec_wheel_leg_canonical_policy_state(
            self.env, previous_action=self.last_action
        )
        signed_observation = atec_wheel_leg_policy_state(self.env)
        # The standard observation helper reads the manager action, which is
        # the upper hierarchy packet in Task A.  Replace its previous-action
        # slice with the actual lower actor state to preserve the 53-D training
        # contract for asymmetric policies.
        signed_observation[:, -16:] = self.last_action
        action = torch.zeros(
            self.env.num_envs,
            16,
            device=self.device,
            dtype=canonical_observation.dtype,
        )
        with torch.inference_mode():
            for skill_id, (actor, obs_mean, obs_std) in enumerate(
                self.skill_models
            ):
                selected = skill_ids == skill_id
                if not torch.any(selected):
                    continue
                observation = (
                    canonical_observation
                    if self.skill_policy_canonical[skill_id]
                    else signed_observation
                )
                normalized = (
                    observation[selected] - obs_mean
                ) / obs_std.clamp_min(1.0e-6)
                action[selected] = actor(normalized).clamp(-1.0, 1.0)
        self.last_action.copy_(action)
        negative = self.env.command_manager.get_command("locomotion")[:, 2] < 0.0
        canonical_flags = action.new_tensor(
            self.skill_policy_canonical, dtype=torch.bool
        )
        mirror_required = negative & canonical_flags[skill_ids]
        leg_signs = action.new_tensor(self.LEG_MIRROR_SIGNS).view(1, 12)
        mirrored_leg = action[:, list(self.LEG_MIRROR)] * leg_signs
        mirrored_wheel = action[:, 12:16][:, list(self.WHEEL_MIRROR)]
        self.physical_action[:, :12] = torch.where(
            mirror_required.unsqueeze(1), mirrored_leg, action[:, :12]
        )
        self.physical_action[:, 12:16] = torch.where(
            mirror_required.unsqueeze(1), mirrored_wheel, action[:, 12:16]
        )
        return self.physical_action

    def apply_actions(self) -> None:
        leg_target = self.leg_offset + self.physical_action[:, :12] * self.leg_scale
        wheel_target = self.physical_action[:, 12:16] * self.WHEEL_SCALE
        self.robot.set_joint_position_target(leg_target, joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(wheel_target, joint_ids=self.wheel_ids)
        self.env.tandem_base_joint_velocity_target = wheel_target.detach().clone()

    def reset(self, env_ids=None) -> None:
        self.last_action[env_ids] = 0.0
        self.physical_action[env_ids] = 0.0
        self.previous_skill_ids[env_ids] = 0
