"""Physical gripper action term for the Phase 2 grasp-skill contract.

The navigation task deliberately remains a two-dimensional ``vx/wz`` task.
This term is only used by the separate grasp-skill environment.  A normalized
action of ``-1`` means open and ``+1`` means close; the term writes the two
Piper finger joint targets as ``(+aperture, -aperture)``.  It never moves the
object and it does not infer grasp success from the action value.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import Optional

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


@configclass
class TANDEMGripperActionCfg(ActionTermCfg):
    """One-dimensional normalized physical gripper command."""

    class_type: Optional[type] = None
    asset_name: str = "robot"
    joint_names: list[str] = ["joint7", "joint8"]
    open_aperture: float = 0.034
    max_closure_delta: float = 1.0

    def __post_init__(self):
        if self.class_type is None:
            self.class_type = TANDEMGripperAction


class TANDEMGripperAction(ActionTerm):
    """Write symmetric Piper finger targets without declaring success."""

    cfg: TANDEMGripperActionCfg

    def __init__(self, cfg: TANDEMGripperActionCfg, env) -> None:
        super().__init__(cfg, env)
        if len(cfg.joint_names) != 2:
            raise ValueError("TANDEM gripper action requires exactly two finger joints")
        if cfg.open_aperture <= 0.0:
            raise ValueError("open_aperture must be positive")
        if cfg.max_closure_delta <= 0.0:
            raise ValueError("max_closure_delta must be positive")

        joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if len(joint_ids) != 2:
            raise RuntimeError(
                f"TANDEM gripper joint contract requires {cfg.joint_names}, got {joint_ids}"
            )
        self._joint_ids = torch.as_tensor(
            joint_ids, device=self.device, dtype=torch.long
        )
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._closure = torch.zeros(self.num_envs, device=self.device)
        self._target = torch.zeros(self.num_envs, 2, device=self.device)
        self._env.tandem_gripper_closure = self._closure.clone()
        self._env.tandem_gripper_target = self._target.clone()

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape[-1] != 1:
            raise ValueError(
                f"Expected one normalized gripper action, got {actions.shape[-1]}"
            )
        normalized = torch.nan_to_num(
            actions, nan=-1.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        requested = 0.5 * (normalized[:, 0] + 1.0)
        delta = (
            requested - self._closure
        ).clamp(-self.cfg.max_closure_delta, self.cfg.max_closure_delta)
        self._raw_actions.copy_(normalized)
        self._processed_actions[:, 0] = self._closure + delta

    def apply_actions(self) -> None:
        self._closure.copy_(self._processed_actions[:, 0].clamp(0.0, 1.0))
        aperture = self.cfg.open_aperture * (1.0 - self._closure)
        target = torch.stack((aperture, -aperture), dim=1)
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        target = torch.maximum(torch.minimum(target, limits[..., 1]), limits[..., 0])
        self._target.copy_(target)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        self._env.tandem_gripper_closure.copy_(self._closure.detach())
        self._env.tandem_gripper_target.copy_(self._target.detach())

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._raw_actions[ids] = -1.0
        self._processed_actions[ids] = 0.0
        self._closure[ids] = 0.0
        self._target[ids] = 0.0
        self._env.tandem_gripper_closure[ids] = 0.0
        self._env.tandem_gripper_target[ids] = 0.0

