"""Deterministic DreamWaQ M20 teacher adapter for B2-W stair probes.

This module is deliberately an evaluation/training-teacher bridge, not an
accepted Skill.  M20 and B2-W use opposite joint axes, so observations and
actions are converted in residual coordinates instead of loading the actor as
if both robots had the same articulation ABI.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


M20_LEG_ACTION_IDS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
M20_WHEEL_ACTION_IDS = (3, 7, 11, 15)


class DreamWaQM20Teacher(nn.Module):
    """Exact deterministic actor/VAE means from the public M20 checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(285, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
        )
        self.mean_latent = nn.Linear(64, 16)
        self.mean_velocity = nn.Linear(64, 3)
        self.actor = nn.Sequential(
            nn.Linear(76, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )

    def load_public_checkpoint(self, checkpoint: str | Path) -> None:
        payload = torch.load(
            str(Path(checkpoint).expanduser().resolve()),
            map_location="cpu",
            weights_only=False,
        )
        source = payload.get("model_state_dict", payload)
        mapping = {
            "encoder.0.weight": "vae.encoder.0.weight",
            "encoder.0.bias": "vae.encoder.0.bias",
            "encoder.2.weight": "vae.encoder.2.weight",
            "encoder.2.bias": "vae.encoder.2.bias",
            "mean_latent.weight": "vae.encode_mean_latent.weight",
            "mean_latent.bias": "vae.encode_mean_latent.bias",
            "mean_velocity.weight": "vae.encode_mean_vel.weight",
            "mean_velocity.bias": "vae.encode_mean_vel.bias",
            "actor.0.weight": "actor.0.weight",
            "actor.0.bias": "actor.0.bias",
            "actor.2.weight": "actor.2.weight",
            "actor.2.bias": "actor.2.bias",
            "actor.4.weight": "actor.4.weight",
            "actor.4.bias": "actor.4.bias",
            "actor.6.weight": "actor.6.weight",
            "actor.6.bias": "actor.6.bias",
        }
        target = self.state_dict()
        converted = {}
        for target_key, source_key in mapping.items():
            if source_key not in source:
                raise KeyError(f"M20 checkpoint is missing {source_key!r}")
            value = source[source_key]
            if value.shape != target[target_key].shape:
                raise ValueError(
                    f"M20 tensor {source_key!r} has shape {tuple(value.shape)}, "
                    f"expected {tuple(target[target_key].shape)}"
                )
            converted[target_key] = value
        self.load_state_dict(converted, strict=True)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _b2w_frame_to_m20(frame: torch.Tensor) -> torch.Tensor:
        if frame.shape[-1] != 57:
            raise ValueError(f"Expected a 57-D B2-W HIM frame, got {frame.shape}")
        converted = torch.empty_like(frame)
        # M20 order: command, angular velocity, gravity, joint error, joint
        # velocity, previous action.  B2-W HIM order starts with ang/gravity.
        command_scale = frame.new_tensor((2.0, 2.0, 0.25))
        converted[..., 0:3] = frame[..., 6:9] * command_scale
        converted[..., 3:6] = frame[..., 0:3]
        converted[..., 6:9] = frame[..., 3:6]
        # B2-W USD uses +X/+Y axes; M20 URDF uses -X/-Y.  Both policies use
        # residual actions around their own default poses, so the affine
        # default-pose offset cancels and the residual/velocity sign flips.
        converted[..., 9:25] = -frame[..., 9:25]
        converted[..., 25:41] = -frame[..., 25:41]
        converted[..., 41:57] = -frame[..., 41:57]
        return converted

    def forward(self, perceptive_history: torch.Tensor) -> torch.Tensor:
        if perceptive_history.shape[-1] != 1464:
            raise ValueError(
                "DreamWaQ teacher requires six 244-D perceptive frames, got "
                f"{perceptive_history.shape}"
            )
        # Isaac Lab history is oldest-to-newest. DreamWaQ stores five previous
        # frames oldest-to-newest and supplies the sixth/current frame directly.
        frames = perceptive_history.reshape(-1, 6, 244)[..., :57]
        m20_frames = self._b2w_frame_to_m20(frames)
        encoded = self.encoder(m20_frames[:, :5].reshape(-1, 285))
        actor_input = torch.cat(
            (
                self.mean_velocity(encoded),
                self.mean_latent(encoded),
                m20_frames[:, 5],
            ),
            dim=-1,
        )
        m20_action = self.actor(actor_input)
        # Every M20 joint axis is opposite to the corresponding B2-W USD axis.
        return -m20_action
