"""Yaw-equivariant joint actions for the direct wheel-leg PPO."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointVelocityAction
from isaaclab.envs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    JointVelocityActionCfg,
)
from isaaclab.utils import configclass


class _CanonicalYawMixin:
    """Swap left/right canonical coordinates for negative yaw commands."""

    mirror_indices: tuple[int, ...]
    mirror_signs: tuple[float, ...]

    def process_actions(self, actions: torch.Tensor) -> None:
        command = self._env.command_manager.get_command("locomotion")
        negative = command[:, 2] < 0.0
        signs = actions.new_tensor(self.mirror_signs).view(1, -1)
        mirrored = actions[:, list(self.mirror_indices)] * signs
        physical_actions = torch.where(negative.unsqueeze(1), mirrored, actions)
        super().process_actions(physical_actions)


class TANDEMCanonicalYawLegPositionAction(
    _CanonicalYawMixin, JointPositionAction
):
    # Resolved ATEC leg order is FR, FL, RR, RL, three joints per leg.
    mirror_indices = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
    # Sagittal reflection reverses hip-ab/adduction coordinates; thigh and
    # calf flexion coordinates retain their signs.
    mirror_signs = (-1.0, 1.0, 1.0) * 4


class TANDEMCanonicalYawWheelVelocityAction(
    _CanonicalYawMixin, JointVelocityAction
):
    # Resolved wheel order is FL, FR, RL, RR.
    mirror_indices = (1, 0, 3, 2)
    mirror_signs = (1.0, 1.0, 1.0, 1.0)


@configclass
class TANDEMCanonicalYawLegPositionActionCfg(JointPositionActionCfg):
    class_type: type = TANDEMCanonicalYawLegPositionAction


@configclass
class TANDEMCanonicalYawWheelVelocityActionCfg(JointVelocityActionCfg):
    class_type: type = TANDEMCanonicalYawWheelVelocityAction
