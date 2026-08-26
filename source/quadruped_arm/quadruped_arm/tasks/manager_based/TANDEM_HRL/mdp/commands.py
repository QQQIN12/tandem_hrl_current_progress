"""Command distributions used to train reusable locomotion Skills."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


class SkillVelocityCommand(UniformVelocityCommand):
    """Sample straight, yaw-only, arc, and stationary command modes."""

    cfg: SkillVelocityCommandCfg

    @staticmethod
    def _minimum_magnitude(values: torch.Tensor, minimum: float) -> torch.Tensor:
        signs = torch.where(values >= 0.0, 1.0, -1.0)
        return signs * values.abs().clamp_min(minimum)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        super()._resample_command(env_ids)
        count = len(env_ids)
        selector = torch.rand(count, device=self.device)
        standing = selector < self.cfg.stationary_fraction
        yaw_only = (
            selector >= self.cfg.stationary_fraction
        ) & (
            selector
            < self.cfg.stationary_fraction + self.cfg.yaw_only_fraction
        )
        straight = (
            selector
            >= self.cfg.stationary_fraction + self.cfg.yaw_only_fraction
        ) & (
            selector
            < self.cfg.stationary_fraction
            + self.cfg.yaw_only_fraction
            + self.cfg.straight_fraction
        )
        arc = ~(standing | yaw_only | straight)

        if self.cfg.partitioned_straight_arc:
            # Fixed environment partitions make the straight replay subset
            # auditable and allow a frozen-policy anchor to apply only there.
            # Remainders 0/1 are straight; 2/3 are balanced signed arcs.
            env_tensor = torch.as_tensor(env_ids, device=self.device)
            remainder = env_tensor % 4
            standing = torch.zeros(count, dtype=torch.bool, device=self.device)
            yaw_only = torch.zeros_like(standing)
            straight = remainder < 2
            arc = ~straight

        selected = self.vel_command_b[env_ids]
        selected[standing] = 0.0
        selected[yaw_only, 0:2] = 0.0
        selected[yaw_only, 2] = self._minimum_magnitude(
            selected[yaw_only, 2], self.cfg.minimum_yaw_speed
        )
        selected[straight, 0] = self._minimum_magnitude(
            selected[straight, 0], self.cfg.minimum_linear_speed
        )
        selected[straight, 1:3] = 0.0
        selected[arc, 0] = self._minimum_magnitude(
            selected[arc, 0], self.cfg.minimum_linear_speed
        )
        selected[arc, 2] = self._minimum_magnitude(
            selected[arc, 2], self.cfg.minimum_yaw_speed
        )
        if self.cfg.paired_yaw_signs:
            # Deterministically balance mirrored yaw commands by environment
            # id.  Magnitudes remain sampled by the command curriculum.
            env_tensor = torch.as_tensor(env_ids, device=self.device)
            yaw_active = selected[:, 2].abs() > 0.0
            signs = torch.where(env_tensor % 2 == 0, 1.0, -1.0)
            selected[yaw_active, 2] = (
                selected[yaw_active, 2].abs() * signs[yaw_active]
            )
        self.vel_command_b[env_ids] = selected
        self.is_standing_env[env_ids] = standing


@configclass
class SkillVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SkillVelocityCommand
    stationary_fraction: float = 0.10
    yaw_only_fraction: float = 0.30
    straight_fraction: float = 0.30
    minimum_linear_speed: float = 0.16
    minimum_yaw_speed: float = 0.22
    paired_yaw_signs: bool = False
    partitioned_straight_arc: bool = False


class RouteTrackingSkillVelocityCommand(SkillVelocityCommand):
    """Expose continuous route feedback through the existing velocity command.

    The adapter does not select a terrain mode or an action.  It maps measured
    cross-track and heading error to a bounded yaw-rate command, which remains
    part of the established 243-D observation.  The PPO actor still produces
    every leg and wheel action.
    """

    cfg: "RouteTrackingSkillVelocityCommandCfg"

    def _update_command(self) -> None:
        super()._update_command()
        local_y = (
            self.robot.data.root_pos_w[:, 1]
            - self._env.scene.env_origins[:, 1]
        )
        heading = self.robot.data.heading_w
        yaw_rate = -(
            float(self.cfg.route_lateral_gain) * local_y
            + float(self.cfg.route_heading_gain) * heading
        )
        yaw_rate = yaw_rate.clamp(
            -float(self.cfg.maximum_yaw_rate),
            float(self.cfg.maximum_yaw_rate),
        )
        moving = ~self.is_standing_env
        self.vel_command_b[:, 2] = torch.where(
            moving, yaw_rate, torch.zeros_like(yaw_rate)
        )


@configclass
class RouteTrackingSkillVelocityCommandCfg(SkillVelocityCommandCfg):
    class_type: type = RouteTrackingSkillVelocityCommand
    route_lateral_gain: float = 0.35
    route_heading_gain: float = 0.80
    maximum_yaw_rate: float = 0.60


class PostLiftRouteTrackingSkillVelocityCommand(SkillVelocityCommand):
    """Apply a conservative route command only after measured riser mounting."""

    cfg: "PostLiftRouteTrackingSkillVelocityCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reset_root_z = self.robot.data.root_pos_w[:, 2].clone()
        self.reset_terrain_z = self._center_terrain_height().clone()
        self.seen_tall_riser = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.post_lift_active = torch.zeros_like(self.seen_tall_riser)

    def _scan(self) -> torch.Tensor:
        hits = self._env.scene["height_scanner"].data.ray_hits_w[..., 2]
        if hits.reshape(self.num_envs, -1).shape[1] != 187:
            raise RuntimeError(
                "Post-lift route command requires a 17x11 height scanner"
            )
        return torch.nan_to_num(
            hits.reshape(self.num_envs, 11, 17),
            nan=-10.0,
            posinf=-10.0,
            neginf=-10.0,
        )

    def _center_terrain_height(self) -> torch.Tensor:
        scan = self._scan()
        return torch.median(
            scan[:, :, 7:10].reshape(self.num_envs, -1), dim=1
        ).values

    def _front_terrain_height(self) -> torch.Tensor:
        return self._scan()[:, 3:8, 9:17].amax(dim=(1, 2))

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device)
        )
        extras = super().reset(ids)
        self.reset_root_z[ids] = self.robot.data.root_pos_w[ids, 2]
        self.reset_terrain_z[ids] = self._center_terrain_height()[ids]
        self.seen_tall_riser[ids] = False
        self.post_lift_active[ids] = False
        return extras

    def _update_command(self) -> None:
        super()._update_command()
        ahead_rise = (
            self._front_terrain_height() - self.reset_terrain_z
        ).clamp_min(0.0)
        self.seen_tall_riser |= (
            ahead_rise >= float(self.cfg.minimum_ahead_rise)
        )
        root_gain = self.robot.data.root_pos_w[:, 2] - self.reset_root_z
        self.post_lift_active |= self.seen_tall_riser & (
            root_gain >= float(self.cfg.activation_height_gain)
        )
        local_y = (
            self.robot.data.root_pos_w[:, 1]
            - self._env.scene.env_origins[:, 1]
        )
        heading = self.robot.data.heading_w
        yaw_rate = -(
            float(self.cfg.route_lateral_gain) * local_y
            + float(self.cfg.route_heading_gain) * heading
        ).clamp(
            -float(self.cfg.maximum_yaw_rate),
            float(self.cfg.maximum_yaw_rate),
        )
        active = self.post_lift_active & ~self.is_standing_env
        self.vel_command_b[:, 2] = torch.where(
            active, yaw_rate, torch.zeros_like(yaw_rate)
        )


@configclass
class PostLiftRouteTrackingSkillVelocityCommandCfg(SkillVelocityCommandCfg):
    class_type: type = PostLiftRouteTrackingSkillVelocityCommand
    minimum_ahead_rise: float = 0.13
    activation_height_gain: float = 0.04
    route_lateral_gain: float = 0.15
    route_heading_gain: float = 0.40
    maximum_yaw_rate: float = 0.18


class LogicModeBasedVelocityCommand(UniformVelocityCommand):
    """Exact five-mode command sampler from Logic-TARS B2-W rough omni."""

    cfg: "LogicModeBasedVelocityCommandCfg"

    def __init__(self, cfg, env):
        cfg.heading_command = False
        if len(cfg.mode_probs) != 5 or any(p < 0.0 for p in cfg.mode_probs):
            raise ValueError(f"invalid Logic-TARS mode_probs: {cfg.mode_probs}")
        if sum(cfg.mode_probs) <= 0.0:
            raise ValueError("Logic-TARS mode probabilities must sum positive")
        super().__init__(cfg, env)
        self._mode_probs = torch.tensor(
            cfg.mode_probs, dtype=torch.float, device=self.device
        )
        self._mode_probs /= self._mode_probs.sum()

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        count = len(env_ids)
        mode = torch.distributions.Categorical(self._mode_probs).sample((count,))
        vx = torch.zeros(count, device=self.device)
        vy = torch.zeros(count, device=self.device)
        wz = torch.zeros(count, device=self.device)
        ranges = self.cfg.ranges

        def sample(mask, bounds, target):
            number = int(mask.sum().item())
            if number:
                target[mask] = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(
                    number, device=self.device
                )

        sample(mode == 0, ranges.lin_vel_x, vx)
        sample(mode == 1, ranges.lin_vel_y, vy)
        sample(mode == 2, ranges.ang_vel_z, wz)
        mixed = mode == 3
        sample(mixed, ranges.lin_vel_x, vx)
        sample(mixed, ranges.lin_vel_y, vy)
        sample(mixed, ranges.ang_vel_z, wz)
        self.vel_command_b[env_ids, 0] = vx
        self.vel_command_b[env_ids, 1] = vy
        self.vel_command_b[env_ids, 2] = wz
        self.vel_command_b[env_ids, :2] *= (
            torch.norm(self.vel_command_b[env_ids, :2], dim=1) > 0.2
        ).unsqueeze(1)
        self.is_standing_env[env_ids] = mode == 4


@configclass
class LogicModeBasedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = LogicModeBasedVelocityCommand
    mode_probs: tuple[float, float, float, float, float] = (
        0.25,
        0.25,
        0.25,
        0.20,
        0.05,
    )
