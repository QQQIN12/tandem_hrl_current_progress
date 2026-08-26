"""Action terms for the isolated stationary-grasp skill gate.

The base lock owns no policy dimensions.  It holds the validated reset leg
posture and writes an exact zero velocity target to every wheel.  This makes
the temporary Phase-2 ablation explicit: the grasp policy owns only the six
arm coordinates and one gripper coordinate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import Optional

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


@configclass
class TANDEMStationaryBaseActionCfg(ActionTermCfg):
    """Zero-dimensional fixed-stance and zero-wheel-speed controller."""

    class_type: Optional[type] = None
    asset_name: str = "robot"
    leg_joint_names: list[str] = MISSING  # type: ignore[assignment]
    wheel_joint_names: list[str] = MISSING  # type: ignore[assignment]

    def __post_init__(self):
        if self.class_type is None:
            self.class_type = TANDEMStationaryBaseAction


class TANDEMStationaryBaseAction(ActionTerm):
    """Hold the reset stance while commanding all wheel speeds to zero."""

    cfg: TANDEMStationaryBaseActionCfg

    def __init__(self, cfg: TANDEMStationaryBaseActionCfg, env) -> None:
        super().__init__(cfg, env)
        leg_ids, _ = self._asset.find_joints(
            cfg.leg_joint_names, preserve_order=True
        )
        wheel_ids, _ = self._asset.find_joints(
            cfg.wheel_joint_names, preserve_order=True
        )
        if len(leg_ids) != 12 or len(wheel_ids) != 4:
            raise RuntimeError(
                "Stationary base contract requires 12 leg and 4 wheel joints"
            )
        self._leg_ids = torch.as_tensor(
            leg_ids, device=self.device, dtype=torch.long
        )
        self._wheel_ids = torch.as_tensor(
            wheel_ids, device=self.device, dtype=torch.long
        )
        self._raw_actions = torch.empty(self.num_envs, 0, device=self.device)
        self._processed_actions = torch.empty_like(self._raw_actions)
        self._leg_target = self._asset.data.default_joint_pos[
            :, self._leg_ids
        ].clone()
        self._wheel_target = torch.zeros(
            self.num_envs, 4, device=self.device
        )
        self._publish_contract()

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != (self.num_envs, 0):
            raise ValueError(
                "Stationary base owns zero policy dimensions, got "
                f"{tuple(actions.shape)}"
            )

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(
            self._leg_target, joint_ids=self._leg_ids
        )
        self._wheel_target.zero_()
        self._asset.set_joint_velocity_target(
            self._wheel_target, joint_ids=self._wheel_ids
        )
        self._publish_contract()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._leg_target[ids] = self._asset.data.default_joint_pos[ids][
            :, self._leg_ids
        ]
        self._wheel_target[ids] = 0.0
        self._publish_contract()

    def _publish_contract(self) -> None:
        self._env.tandem_stationary_base_locked = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._env.tandem_stationary_wheel_target = (
            self._wheel_target.detach().clone()
        )
        self._env.tandem_stationary_leg_target = (
            self._leg_target.detach().clone()
        )
