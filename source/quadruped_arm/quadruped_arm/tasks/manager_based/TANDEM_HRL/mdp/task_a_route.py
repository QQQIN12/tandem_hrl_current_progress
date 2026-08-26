"""ATEC Task-A route observations, rewards, and termination for learned HRL."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.sensors import ContactSensor
from isaaclab.utils import math as math_utils

from .geometry import yaw_from_quaternion
from .observations import (
    _contact_state,
    _resolved_joint_ids,
    canonical_yaw_locomotion_state,
)


TASK_A_START_X = -141.0
TASK_A_GOAL_X = 145.0
TASK_A_THRESHOLDS = (-115.0, -35.0, 45.0, 125.0, 140.0)
TASK_A_SEGMENT_REWARDS = (2.0, 4.0, 8.0, 8.0, 4.0)


# Logic-TARS B2-W rough-omni reward terms.  Keep these functions separate from
# Task-A shaping so the public locomotion objective can be reproduced without
# silently inheriting the older TANDEM/HIM hybrid reward contract.
def logic_b2w_track_lin_vel_xy_exp(
    env, std: float, command_name: str, asset_cfg
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    error = torch.sum(
        torch.square(
            env.command_manager.get_command(command_name)[:, :2]
            - asset.data.root_lin_vel_b[:, :2]
        ),
        dim=1,
    )
    reward = torch.exp(-error / std**2)
    return reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_track_ang_vel_z_exp(
    env, std: float, command_name: str, asset_cfg
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    error = torch.square(
        env.command_manager.get_command(command_name)[:, 2]
        - asset.data.root_ang_vel_b[:, 2]
    )
    reward = torch.exp(-error / std**2)
    return reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_forward_velocity_reward(
    env, command_name: str, asset_cfg
) -> torch.Tensor:
    """Exact positive-command forward-speed term from the public stair stage."""

    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    velocity = asset.data.root_lin_vel_b[:, 0].clamp(-0.30, 0.70)
    return velocity * (command > 0.1)


def logic_b2w_lin_vel_x_command_error_l1(
    env, command_name: str, asset_cfg
) -> torch.Tensor:
    """Exact positive-command speed error from the public stair stage."""

    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    error = torch.abs(command - asset.data.root_lin_vel_b[:, 0]).clamp_max(1.0)
    return error * (command > 0.1)


def logic_b2w_joint_power(env, asset_cfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(
            asset.data.joint_vel[:, asset_cfg.joint_ids]
            * asset.data.applied_torque[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )


def logic_b2w_stand_still(
    env, command_name: str, command_threshold: float, asset_cfg
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    deviation = torch.sum(
        torch.abs(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    deviation *= (
        torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
        < command_threshold
    )
    return deviation * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_joint_pos_penalty(
    env,
    command_name: str,
    asset_cfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command_norm = torch.linalg.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    body_speed = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    deviation = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(
            command_norm > command_threshold, body_speed > velocity_threshold
        ),
        deviation,
        stand_still_scale * deviation,
    )
    return reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_wheel_vel_penalty(
    env,
    sensor_cfg,
    command_name: str,
    velocity_threshold: float,
    command_threshold: float,
    asset_cfg,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command_norm = torch.linalg.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    body_speed = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    wheel_speed = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    running = torch.sum(in_air * wheel_speed, dim=1)
    standing = torch.sum(wheel_speed, dim=1)
    return torch.where(
        torch.logical_or(
            command_norm > command_threshold, body_speed > velocity_threshold
        ),
        running,
        standing,
    )


def logic_b2w_joint_mirror(env, asset_cfg, mirror_joints) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cache_name = "tandem_logic_b2w_joint_mirror_cache"
    pairs = getattr(env, cache_name, None)
    if pairs is None:
        pairs = [
            [asset.find_joints(pattern) for pattern in pair]
            for pair in mirror_joints
        ]
        setattr(env, cache_name, pairs)
    reward = torch.zeros(env.num_envs, device=env.device)
    for pair in pairs:
        reward += torch.sum(
            torch.square(
                asset.data.joint_pos[:, pair[0][0]]
                - asset.data.joint_pos[:, pair[1][0]]
            ),
            dim=-1,
        )
    if mirror_joints:
        reward /= len(mirror_joints)
    return reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_feet_contact_without_cmd(
    env, command_name: str, sensor_cfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.compute_first_contact(env.step_dt)[
        :, sensor_cfg.body_ids
    ]
    reward = torch.sum(contact, dim=-1).float()
    reward *= (
        torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
        < 0.1
    )
    return reward * (
        torch.clamp(
            -env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 0.7
        )
        / 0.7
    )


def logic_b2w_feet_height_body(
    env,
    command_name: str,
    asset_cfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    position_world = (
        asset.data.body_pos_w[:, asset_cfg.body_ids, :]
        - asset.data.root_pos_w.unsqueeze(1)
    )
    velocity_world = (
        asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
        - asset.data.root_lin_vel_w.unsqueeze(1)
    )
    position_body = torch.zeros_like(position_world)
    velocity_body = torch.zeros_like(velocity_world)
    for index in range(len(asset_cfg.body_ids)):
        position_body[:, index, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, position_world[:, index, :]
        )
        velocity_body[:, index, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, velocity_world[:, index, :]
        )
    error = torch.square(position_body[:, :, 2] - target_height)
    swing = torch.tanh(
        tanh_mult * torch.linalg.norm(velocity_body[:, :, :2], dim=2)
    )
    reward = torch.sum(error * swing, dim=1)
    reward *= (
        torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
        > 0.1
    )
    return reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )


def logic_b2w_upward(env, asset_cfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.square(1.0 - asset.data.projected_gravity_b[:, 2])


def logic_b2w_terrain_levels_vel(
    env, env_ids, command_name: str, asset_cfg
) -> torch.Tensor:
    """Isaac Lab terrain curriculum with the local command-term name adapter."""

    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    # Isaac Lab invokes curriculum terms during the initial environment reset,
    # before the robot root state has been placed at its terrain origin.  Using
    # that pre-reset distance promotes every environment by one level and turns
    # a requested L0--L1 start into L1--L2.  Report the initialized level on
    # that one call and begin promotion/demotion only after simulation starts.
    if env.common_step_counter == 0:
        return torch.mean(terrain.terrain_levels.float())
    command = env.command_manager.get_command(command_name)
    distance = torch.norm(
        asset.data.root_pos_w[env_ids, :2]
        - env.scene.env_origins[env_ids, :2],
        dim=1,
    )
    default_promotion_distance = terrain.cfg.terrain_generator.size[0] / 2
    promotion_distance = float(
        getattr(
            env.cfg,
            "tandem_terrain_promotion_distance_m",
            default_promotion_distance,
        )
    )
    move_up = distance > promotion_distance
    move_down = distance < (
        torch.norm(command[env_ids, :2], dim=1)
        * env.max_episode_length_s
        * 0.5
    )
    move_down &= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def _logic_b2w_last_episode_termination(env, name: str, env_ids) -> torch.Tensor:
    manager = env.termination_manager
    index = manager._term_name_to_term_idx[name]
    return manager._last_episode_dones[env_ids, index]


def logic_b2w_last_riser_success(env, env_ids) -> torch.Tensor:
    return _logic_b2w_last_episode_termination(
        env, "terrain_first_riser_success", env_ids
    ).float().mean()


def logic_b2w_last_riser_illegal_contact(env, env_ids) -> torch.Tensor:
    return _logic_b2w_last_episode_termination(
        env, "logic_illegal_contact", env_ids
    ).float().mean()


def logic_b2w_safe_riser_terrain_levels(env, env_ids) -> torch.Tensor:
    """Promote only a clean measured riser success; demote every failure.

    The curriculum runs before manager reset, so the individual termination
    buffers still describe the episode that just ended.  A simultaneous
    success and illegal contact is deliberately a failure, not progress.
    Terrain level remains training state and is never an actor observation.
    """

    terrain = env.scene.terrain
    if env.common_step_counter == 0:
        return torch.mean(terrain.terrain_levels.float())
    success = _logic_b2w_last_episode_termination(
        env, "terrain_first_riser_success", env_ids
    )
    illegal = _logic_b2w_last_episode_termination(
        env, "logic_illegal_contact", env_ids
    )
    move_up = success & ~illegal
    move_down = ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def logic_b2w_streak_safe_riser_terrain_levels(
    env, env_ids, required_clean_successes: int = 3
) -> torch.Tensor:
    """Promote only after repeated clean successes; demote every non-success."""

    if int(required_clean_successes) < 1:
        raise ValueError("required_clean_successes must be positive")
    terrain = env.scene.terrain
    streak = getattr(env, "tandem_riser_clean_success_streak", None)
    if streak is None:
        streak = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        env.tandem_riser_clean_success_streak = streak
    if env.common_step_counter == 0:
        streak[env_ids] = 0
        return torch.mean(terrain.terrain_levels.float())
    success = _logic_b2w_last_episode_termination(
        env, "terrain_first_riser_success", env_ids
    )
    illegal = _logic_b2w_last_episode_termination(
        env, "logic_illegal_contact", env_ids
    )
    clean = success & ~illegal
    streak[env_ids] = torch.where(
        clean, streak[env_ids] + 1, torch.zeros_like(streak[env_ids])
    )
    move_up = clean & (streak[env_ids] >= int(required_clean_successes))
    move_down = ~clean
    streak[env_ids] = torch.where(
        move_up, torch.zeros_like(streak[env_ids]), streak[env_ids]
    )
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def _task_a_longitudinal_height_profile(env) -> torch.Tensor:
    """Return the 17-point x profile from the source-order 11x17 scan."""

    sensor = env.scene["height_scanner"]
    hits = sensor.data.ray_hits_w[..., 2]
    if hits.reshape(env.num_envs, -1).shape[1] != 187:
        raise RuntimeError("Task-A hierarchy requires a 17x11 height scanner")
    relative = (
        env.scene["robot"].data.root_pos_w[:, 2, None, None]
        - hits.reshape(env.num_envs, 11, 17)
    )
    relative = torch.nan_to_num(
        relative, nan=0.0, posinf=2.0, neginf=-2.0
    ).clamp(-1.0, 2.0)
    return torch.median(relative, dim=1).values


def task_a_height_features(env, output_dim: int = 16) -> torch.Tensor:
    """Encode deployable terrain geometry without row or chassis-height cues.

    The previous adaptive average pooled a flattened 17x11 grid into 16 bins.
    Because 187 is not divisible by 16, that representation mixed adjacent
    longitudinal rows and generalized poorly from one stair level to another.
    Adjacent differences of the lateral-median profile retain slope and riser
    geometry while cancelling absolute chassis height.  A held-out-terrain
    diagnostic measured 97.6% balanced accuracy versus 78.6% for the old
    representation; this remains perception, not a scripted Skill decision.
    """

    gradient = torch.diff(_task_a_longitudinal_height_profile(env), dim=1)
    if int(output_dim) != gradient.shape[1]:
        gradient = F.adaptive_avg_pool1d(
            gradient.unsqueeze(1), int(output_dim)
        ).squeeze(1)
    return gradient.clamp(-1.0, 1.0)


def task_a_local_adverse_mask(
    env, height_range_threshold: float = 0.05
) -> torch.Tensor:
    """Detect locally visible slope/stair structure from deployable rays."""

    height = _task_a_longitudinal_height_profile(env)
    return (height.amax(dim=1) - height.amin(dim=1)) > float(
        height_range_threshold
    )


def task_a_local_direction_masks(
    env,
    min_signed_change: float = 0.035,
    min_coherence: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Classify locally rising/falling geometry from deployable height rays.

    A generated Task-A pyramid tile contains both an ascent and a descent, so
    its fixed spawn-row label is not a valid Skill target after the robot moves
    within that tile.  The signed end-to-end profile change provides the local
    direction, while coherence rejects rough noise whose adjacent gradients
    cancel.  No simulator terrain id is used.
    """

    gradient = task_a_height_features(env)
    signed_change = gradient.sum(dim=1)
    total_variation = gradient.abs().sum(dim=1)
    coherent = signed_change.abs() / total_variation.clamp_min(1.0e-6)
    structured = (signed_change.abs() >= float(min_signed_change)) & (
        coherent >= float(min_coherence)
    )
    # Grid source order is reversed along travel x: a negative signed change
    # is locally rising geometry.  A paired fixed-start obstacle test on the
    # deployed route measured Skill 5 advancing 8.153 m while Skill 6 moved
    # only 0.002 m, so Skill 5 owns rising and Skill 6 owns falling geometry.
    rising = structured & (signed_change < 0.0)
    falling = structured & (signed_change > 0.0)
    return rising, falling, structured


def task_a_rough_locomotion_state(env) -> torch.Tensor:
    """89-D lower state: validated 73-D proprioception plus terrain rays."""

    return torch.cat(
        (canonical_yaw_locomotion_state(env), task_a_height_features(env)),
        dim=1,
    )


def _hierarchy_memory(env) -> torch.Tensor:
    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if task_id is None or skill_id is None:
        num_skill_options = int(
            getattr(env.cfg.actions.hierarchy, "num_skill_options", 6)
        )
        return torch.zeros(
            env.num_envs, 6 + num_skill_options, device=env.device
        )
    num_skill_options = int(
        getattr(env.cfg.actions.hierarchy, "num_skill_options", 6)
    )
    return torch.cat(
        (
            F.one_hot(task_id, num_classes=4).float(),
            F.one_hot(skill_id, num_classes=num_skill_options).float(),
            env.tandem_hrl_task_dwell.float().clamp_max(100.0).unsqueeze(1)
            / 100.0,
            env.tandem_hrl_skill_dwell.float().clamp_max(50.0).unsqueeze(1)
            / 50.0,
        ),
        dim=1,
    )


def task_a_learned_hierarchy_state(env) -> torch.Tensor:
    """Deployable state for learned Task/Skill selection and termination."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _resolved_joint_ids(env)
    x = robot.data.root_pos_w[:, 0]
    y = robot.data.root_pos_w[:, 1]
    yaw = yaw_from_quaternion(robot.data.root_quat_w)
    max_x = getattr(env, "tandem_task_a_max_x", x)
    stall_steps = getattr(
        env,
        "tandem_task_a_stall_steps",
        torch.zeros(env.num_envs, device=env.device),
    )
    route_length = TASK_A_GOAL_X - TASK_A_START_X
    route = torch.stack(
        (
            ((x - TASK_A_START_X) / route_length).clamp(-0.1, 1.1),
            ((TASK_A_GOAL_X - x) / route_length).clamp(-0.1, 1.1),
            (y / 4.0).clamp(-1.0, 1.0),
            torch.sin(yaw),
            torch.cos(yaw),
            ((max_x - x) / 2.0).clamp(0.0, 1.0),
            (stall_steps.float() / 150.0).clamp(0.0, 1.0),
            (robot.data.root_pos_w[:, 2] / 1.5).clamp(0.0, 2.0),
        ),
        dim=1,
    )
    action = env.action_manager.action
    if action.shape[1] < 16:
        action = F.pad(action, (0, 16 - action.shape[1]))
    action = action[:, :16].clamp(-1.0, 1.0)
    return torch.cat(
        (
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            robot.data.joint_pos[:, leg_ids]
            - robot.data.default_joint_pos[:, leg_ids],
            0.05 * robot.data.joint_vel[:, leg_ids],
            0.05 * robot.data.joint_vel[:, wheel_ids],
            action,
            _contact_state(env),
            env.command_manager.get_command("locomotion"),
            route,
            task_a_height_features(env),
            _hierarchy_memory(env),
        ),
        dim=1,
    )


class TaskASegmentedProgress(ManagerTermBase):
    """Monotonic segment-weighted progress matching the public Task-A score."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.thresholds = torch.tensor(
            TASK_A_THRESHOLDS, device=env.device
        )
        self.segment_rewards = torch.tensor(
            TASK_A_SEGMENT_REWARDS, device=env.device
        )
        self.segment_starts = torch.cat(
            (self.thresholds.new_tensor((TASK_A_START_X,)), self.thresholds[:-1])
        )
        self.segment_lengths = self.thresholds - self.segment_starts
        self.max_x = torch.full(
            (env.num_envs,), TASK_A_START_X, device=env.device
        )
        self.previous_value = torch.zeros(env.num_envs, device=env.device)
        self.stall_steps = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        env.tandem_task_a_max_x = self.max_x
        env.tandem_task_a_stall_steps = self.stall_steps

    def _value(self, x: torch.Tensor) -> torch.Tensor:
        fraction = (
            (x.unsqueeze(1) - self.segment_starts) / self.segment_lengths
        ).clamp(0.0, 1.0)
        return (fraction * self.segment_rewards).sum(dim=1)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        x = self._env.scene["robot"].data.root_pos_w[:, 0]
        self.max_x[ids] = x[ids]
        self.previous_value[ids] = self._value(x)[ids]
        self.stall_steps[ids] = 0

    def __call__(self, env) -> torch.Tensor:
        x = env.scene["robot"].data.root_pos_w[:, 0]
        previous_max = self.max_x.clone()
        self.max_x.copy_(torch.maximum(self.max_x, x))
        advanced = self.max_x > previous_max + 1.0e-5
        self.stall_steps.copy_(
            torch.where(
                advanced,
                torch.zeros_like(self.stall_steps),
                self.stall_steps + 1,
            )
        )
        value = self._value(self.max_x)
        reward = (value - self.previous_value).clamp_min(0.0)
        self.previous_value.copy_(value)
        return torch.where(advanced, reward, torch.zeros_like(reward))


def task_a_centerline_cost(env, half_width: float = 4.0) -> torch.Tensor:
    y = env.scene["robot"].data.root_pos_w[:, 1]
    return (y / float(half_width)).square().clamp_max(4.0)


def task_a_tilt_excess_l2(
    env, threshold_rad: float = 0.50, maximum_rad: float = 1.00
) -> torch.Tensor:
    """Penalize only measured base-tilt excursions beyond a safety corridor."""

    projected = env.scene["robot"].data.projected_gravity_b[:, :2]
    sine_tilt = torch.linalg.vector_norm(projected, dim=1).clamp(0.0, 1.0)
    tilt = torch.asin(sine_tilt)
    scale = max(float(maximum_rad) - float(threshold_rad), 1.0e-6)
    excess = ((tilt - float(threshold_rad)) / scale).clamp(0.0, 1.0)
    return excess.square()


class TaskATiltPeakIncrementCost(ManagerTermBase):
    """Charge only increases in episode maximum tilt-excess risk."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.maximum_risk = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self._env.device)
        self.maximum_risk[ids] = 0.0

    def __call__(
        self, env, threshold_rad: float = 0.50, maximum_rad: float = 1.00
    ) -> torch.Tensor:
        projected = env.scene["robot"].data.projected_gravity_b[:, :2]
        tilt = torch.asin(torch.linalg.vector_norm(projected, dim=1).clamp(0.0, 1.0))
        scale = max(float(maximum_rad) - float(threshold_rad), 1.0e-6)
        risk = (((tilt - float(threshold_rad)) / scale).clamp(0.0, 1.0)).square()
        increment = (risk - self.maximum_risk).clamp_min(0.0)
        self.maximum_risk.copy_(torch.maximum(self.maximum_risk, risk.detach()))
        return increment


class TaskAFrontTiltImpactPeakIncrementCost(ManagerTermBase):
    """Charge increases in front-foot impact risk only while tilt is elevated.

    The risk couples the previous policy step's downward foot velocity with
    the current contact load and current base tilt.  FL and FR are reduced by
    a max, so the objective is left-right symmetric and cannot shift the
    measured failure from one front foot to the other for free.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        body_names = tuple(cfg.params.get("body_names", ("FL_foot", "FR_foot")))
        asset_name = str(cfg.params.get("asset_name", "robot"))
        sensor_name = str(cfg.params.get("sensor_name", "contact_forces"))
        self.robot = env.scene[asset_name]
        self.contact_sensor: ContactSensor = env.scene.sensors[sensor_name]
        self.robot_body_ids, robot_names = self.robot.find_bodies(
            list(body_names), preserve_order=True
        )
        self.sensor_body_ids, sensor_names = self.contact_sensor.find_bodies(
            list(body_names), preserve_order=True
        )
        if tuple(robot_names) != body_names or tuple(sensor_names) != body_names:
            raise RuntimeError(
                "front tilt-impact body contract mismatch: "
                f"requested={body_names}, robot={tuple(robot_names)}, "
                f"sensor={tuple(sensor_names)}"
            )
        self.previous_vz_w = self.robot.data.body_lin_vel_w[
            :, self.robot_body_ids, 2
        ].clone()
        self.maximum_risk = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        current_vz = self.robot.data.body_lin_vel_w[:, self.robot_body_ids, 2]
        self.previous_vz_w[ids] = current_vz[ids]
        self.maximum_risk[ids] = 0.0

    def __call__(
        self,
        env,
        downward_threshold_mps: float = 0.20,
        downward_maximum_mps: float = 0.45,
        force_threshold_n: float = 250.0,
        force_maximum_n: float = 450.0,
        tilt_threshold_rad: float = 0.35,
        tilt_maximum_rad: float = 0.75,
        asset_name: str = "robot",
        sensor_name: str = "contact_forces",
        body_names: tuple[str, ...] = ("FL_foot", "FR_foot"),
    ) -> torch.Tensor:
        force_history = getattr(
            self.contact_sensor.data, "net_forces_w_history", None
        )
        if force_history is None:
            force_norm = torch.linalg.vector_norm(
                self.contact_sensor.data.net_forces_w[:, self.sensor_body_ids],
                dim=-1,
            )
        else:
            force_norm = torch.linalg.vector_norm(
                force_history[:, :, self.sensor_body_ids], dim=-1
            ).amax(dim=1)
        downward_scale = max(
            float(downward_maximum_mps) - float(downward_threshold_mps), 1.0e-6
        )
        downward = (
            (-self.previous_vz_w - float(downward_threshold_mps))
            / downward_scale
        ).clamp(0.0, 1.0)
        force_scale = max(
            float(force_maximum_n) - float(force_threshold_n), 1.0e-6
        )
        force_excess = (
            (force_norm - float(force_threshold_n)) / force_scale
        ).clamp(0.0, 1.0)
        projected = self.robot.data.projected_gravity_b[:, :2]
        tilt = torch.asin(
            torch.linalg.vector_norm(projected, dim=1).clamp(0.0, 1.0)
        )
        tilt_scale = max(
            float(tilt_maximum_rad) - float(tilt_threshold_rad), 1.0e-6
        )
        tilt_excess = (
            (tilt - float(tilt_threshold_rad)) / tilt_scale
        ).clamp(0.0, 1.0)
        risk = (downward.square() * force_excess).amax(dim=1) * tilt_excess
        increment = (risk - self.maximum_risk).clamp_min(0.0)
        self.maximum_risk.copy_(torch.maximum(self.maximum_risk, risk.detach()))
        self.previous_vz_w.copy_(
            self.robot.data.body_lin_vel_w[:, self.robot_body_ids, 2].detach()
        )
        return increment


def task_a_route_yaw_excess_l2(
    env,
    threshold_rad: float = 0.35,
    maximum_rad: float = 1.00,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    """Penalize only route-heading excursions beyond the measured safe band."""

    error = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    scale = max(float(maximum_rad) - float(threshold_rad), 1.0e-6)
    excess = ((error.abs() - float(threshold_rad)) / scale).clamp(0.0, 1.0)
    return excess.square()


def task_a_route_heading_error(
    env, cross_track_gain: float = 0.08, max_target_yaw: float = 0.30
) -> torch.Tensor:
    """Heading error to a bounded centerline-recovery target.

    Positive lateral displacement requests a negative target yaw and vice
    versa.  This is a training/evaluation state feature, not a runtime Skill
    selector; PPO still chooses Task, Skill, and termination.
    """

    robot = env.scene["robot"]
    yaw = yaw_from_quaternion(robot.data.root_quat_w)
    lateral = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    target_yaw = (-float(cross_track_gain) * lateral).clamp(
        -float(max_target_yaw), float(max_target_yaw)
    )
    return torch.atan2(torch.sin(yaw - target_yaw), torch.cos(yaw - target_yaw))


def task_a_heading_reward(
    env,
    sigma: float = 0.45,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    error = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    return torch.exp(-error.square() / float(sigma) ** 2)


def task_a_yaw_correction_reward(
    env,
    scale: float = 0.08,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    """Reward angular velocity that reduces bounded route-heading error."""

    yaw = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    wz = env.scene["robot"].data.root_ang_vel_b[:, 2]
    return (-yaw * wz / float(scale)).clamp(-1.0, 1.0)


class TaskARouteRecoveryProgress(ManagerTermBase):
    """Potential-based progress toward the deployable route centerline.

    The target heading points back toward the centerline, so a policy is not
    penalized for the temporary signed yaw needed to remove cross-track error.
    Only the decrease in the geometric potential is rewarded; there is no
    scripted steering action, terrain label, or fixed left/right preference.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.previous_potential = torch.zeros(env.num_envs, device=env.device)

    @staticmethod
    def _potential(
        env,
        lateral_scale: float,
        heading_scale: float,
        cross_track_gain: float,
        max_target_yaw: float,
    ) -> torch.Tensor:
        lateral = (
            env.scene["robot"].data.root_pos_w[:, 1]
            - env.scene.env_origins[:, 1]
        )
        heading = task_a_route_heading_error(
            env,
            cross_track_gain=cross_track_gain,
            max_target_yaw=max_target_yaw,
        )
        lateral_normalized = lateral / max(float(lateral_scale), 1.0e-6)
        heading_normalized = heading / max(float(heading_scale), 1.0e-6)
        return torch.sqrt(
            lateral_normalized.square()
            + heading_normalized.square()
            + 1.0e-8
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        params = self.cfg.params
        potential = self._potential(
            self._env,
            lateral_scale=float(params.get("lateral_scale", 0.50)),
            heading_scale=float(params.get("heading_scale", 0.25)),
            cross_track_gain=float(params.get("cross_track_gain", 0.35)),
            max_target_yaw=float(params.get("max_target_yaw", 0.30)),
        )
        self.previous_potential[ids] = potential[ids]

    def __call__(
        self,
        env,
        lateral_scale: float = 0.50,
        heading_scale: float = 0.25,
        cross_track_gain: float = 0.35,
        max_target_yaw: float = 0.30,
        maximum_rate: float = 3.0,
    ) -> torch.Tensor:
        potential = self._potential(
            env,
            lateral_scale=lateral_scale,
            heading_scale=heading_scale,
            cross_track_gain=cross_track_gain,
            max_target_yaw=max_target_yaw,
        )
        rate = (self.previous_potential - potential) / max(
            float(env.step_dt), 1.0e-6
        )
        self.previous_potential.copy_(potential)
        # Reward-manager reset ordering differs across Isaac Lab releases.
        # Explicitly zero the first transition so a reset cannot create a
        # synthetic recovery reward even if reset() is called one phase later.
        first_transition = env.episode_length_buf <= 1
        return torch.where(
            first_transition,
            torch.zeros_like(rate),
            rate.clamp(-float(maximum_rate), float(maximum_rate)),
        )


class TaskAAttitudeRecoveryProgress(ManagerTermBase):
    """Potential decrease toward a state where another learned Skill can resume.

    The term never selects a Skill or terminates an option.  It only rewards
    simultaneous reduction of tilt, roll/pitch angular speed, route lateral
    offset, and route yaw.  All components are sign-symmetric.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.previous_potential = torch.zeros(env.num_envs, device=env.device)

    @staticmethod
    def _potential(
        env,
        tilt_scale_rad: float,
        angular_speed_scale_radps: float,
        lateral_scale_m: float,
        yaw_scale_rad: float,
        angular_weight: float,
        lateral_weight: float,
        yaw_weight: float,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        angular_speed = torch.linalg.vector_norm(
            robot.data.root_ang_vel_b[:, :2], dim=1
        )
        lateral = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
        yaw = yaw_from_quaternion(robot.data.root_quat_w)
        return (
            (tilt / max(float(tilt_scale_rad), 1.0e-6)).square()
            + float(angular_weight)
            * (
                angular_speed
                / max(float(angular_speed_scale_radps), 1.0e-6)
            ).square()
            + float(lateral_weight)
            * (lateral / max(float(lateral_scale_m), 1.0e-6)).square()
            + float(yaw_weight)
            * (yaw / max(float(yaw_scale_rad), 1.0e-6)).square()
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        params = self.cfg.params
        potential = self._potential(
            self._env,
            tilt_scale_rad=float(params.get("tilt_scale_rad", 0.35)),
            angular_speed_scale_radps=float(
                params.get("angular_speed_scale_radps", 0.80)
            ),
            lateral_scale_m=float(params.get("lateral_scale_m", 0.50)),
            yaw_scale_rad=float(params.get("yaw_scale_rad", 0.35)),
            angular_weight=float(params.get("angular_weight", 0.25)),
            lateral_weight=float(params.get("lateral_weight", 0.15)),
            yaw_weight=float(params.get("yaw_weight", 0.15)),
        )
        self.previous_potential[ids] = potential[ids]

    def __call__(
        self,
        env,
        tilt_scale_rad: float = 0.35,
        angular_speed_scale_radps: float = 0.80,
        lateral_scale_m: float = 0.50,
        yaw_scale_rad: float = 0.35,
        angular_weight: float = 0.25,
        lateral_weight: float = 0.15,
        yaw_weight: float = 0.15,
        maximum_rate: float = 3.0,
    ) -> torch.Tensor:
        potential = self._potential(
            env,
            tilt_scale_rad=tilt_scale_rad,
            angular_speed_scale_radps=angular_speed_scale_radps,
            lateral_scale_m=lateral_scale_m,
            yaw_scale_rad=yaw_scale_rad,
            angular_weight=angular_weight,
            lateral_weight=lateral_weight,
            yaw_weight=yaw_weight,
        )
        rate = (self.previous_potential - potential) / max(
            float(env.step_dt), 1.0e-6
        )
        self.previous_potential.copy_(potential)
        first_transition = env.episode_length_buf <= 1
        return torch.where(
            first_transition,
            torch.zeros_like(rate),
            rate.clamp(-float(maximum_rate), float(maximum_rate)),
        )


def task_a_turn_direction_alignment(env, deadband: float = 0.02) -> torch.Tensor:
    """Ground learned left/right option semantics during PPO training."""

    yaw = yaw_from_quaternion(env.scene["robot"].data.root_quat_w)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    active = yaw.abs() > float(deadband)
    correct = ((yaw < 0.0) & (skill_id == 3)) | (
        (yaw > 0.0) & (skill_id == 4)
    )
    return torch.where(
        active,
        torch.where(correct, torch.ones_like(yaw), -torch.ones_like(yaw)),
        torch.zeros_like(yaw),
    )


def task_a_drive_turn_alignment(
    env,
    turn_threshold: float = 0.10,
    drive_threshold: float = 0.04,
    drive_importance: float = 1.0,
) -> torch.Tensor:
    """Ground the learned drive-vs-turn hierarchy without scripting rollout.

    The signal is available only while training. At deployment the PPO heads
    independently choose Task, Skill, and termination from deployable state.
    """

    yaw = yaw_from_quaternion(env.scene["robot"].data.root_quat_w)
    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(task_id) or not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    turn_active = yaw.abs() > float(turn_threshold)
    drive_active = yaw.abs() < float(drive_threshold)
    correct_turn = (task_id == 2) & (
        ((yaw < 0.0) & (skill_id == 3))
        | ((yaw > 0.0) & (skill_id == 4))
    )
    correct_drive = (task_id == 0) & (skill_id == 1)
    active = turn_active | drive_active
    correct = torch.where(turn_active, correct_turn, correct_drive)
    importance = torch.where(
        drive_active,
        torch.full_like(yaw, float(drive_importance)),
        torch.ones_like(yaw),
    )
    return importance * torch.where(
        active,
        torch.where(correct, torch.ones_like(yaw), -torch.ones_like(yaw)),
        torch.zeros_like(yaw),
    )


def task_a_drive_turn_task_alignment(
    env,
    turn_threshold: float = 0.10,
    drive_threshold: float = 0.04,
    drive_importance: float = 2.0,
) -> torch.Tensor:
    """Factorized Task credit for learned drive-versus-align selection."""

    yaw = yaw_from_quaternion(env.scene["robot"].data.root_quat_w)
    task_id = getattr(env, "tandem_hrl_task_id", None)
    if not torch.is_tensor(task_id):
        return torch.zeros(env.num_envs, device=env.device)
    turn_active = yaw.abs() > float(turn_threshold)
    drive_active = yaw.abs() < float(drive_threshold)
    active = turn_active | drive_active
    correct = torch.where(turn_active, task_id == 2, task_id == 0)
    importance = torch.where(
        drive_active,
        torch.full_like(yaw, float(drive_importance)),
        torch.ones_like(yaw),
    )
    return importance * torch.where(
        active,
        torch.where(correct, torch.ones_like(yaw), -torch.ones_like(yaw)),
        torch.zeros_like(yaw),
    )


def task_a_drive_turn_skill_alignment(
    env,
    turn_threshold: float = 0.10,
    drive_threshold: float = 0.04,
    drive_importance: float = 2.0,
) -> torch.Tensor:
    """Factorized Skill credit for drive, left, and right selection."""

    yaw = yaw_from_quaternion(env.scene["robot"].data.root_quat_w)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    turn_active = yaw.abs() > float(turn_threshold)
    drive_active = yaw.abs() < float(drive_threshold)
    correct_turn = ((yaw < 0.0) & (skill_id == 3)) | (
        (yaw > 0.0) & (skill_id == 4)
    )
    correct = torch.where(turn_active, correct_turn, skill_id == 1)
    active = turn_active | drive_active
    importance = torch.where(
        drive_active,
        torch.full_like(yaw, float(drive_importance)),
        torch.ones_like(yaw),
    )
    return importance * torch.where(
        active,
        torch.where(correct, torch.ones_like(yaw), -torch.ones_like(yaw)),
        torch.zeros_like(yaw),
    )


def task_a_joint_option_alignment(
    env,
    turn_threshold: float = 0.10,
    adverse_importance: float = 3.0,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    """Give PPO one non-contradictory Task-A option target per state.

    Heading recovery takes priority while yaw error is material.  Once the
    chassis is aligned, the terrain family selects ordinary, slope, or stair
    traversal.  Terrain labels are privileged training signals only; the
    deployed actor must infer the same partition from its ray scan and
    proprioception.
    """

    yaw = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(task_id) or not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    rising, falling, structured = task_a_local_direction_masks(env)
    turn = yaw.abs() > float(turn_threshold)
    correct_turn = (task_id == 2) & (
        ((yaw < 0.0) & (skill_id == 3))
        | ((yaw > 0.0) & (skill_id == 4))
    )
    correct_terrain = (task_id == 0) & (skill_id == 1)
    # Qualification showed the dedicated Slope actor was only 20/32 on the
    # uphill rows and produced ~39 rad/s wheel spikes.  The frozen upward and
    # downward terrain experts are both safer and more successful, so the
    # Task-A capability map follows measured behavior rather than checkpoint
    # names: Skill 5 owns rising geometry and Skill 6 falling geometry.
    correct_terrain = torch.where(
        rising, (task_id == 1) & (skill_id == 5), correct_terrain
    )
    correct_terrain = torch.where(
        falling, (task_id == 1) & (skill_id == 6), correct_terrain
    )
    correct = torch.where(turn, correct_turn, correct_terrain)
    importance = torch.where(
        ~turn & structured,
        torch.full_like(yaw, float(adverse_importance)),
        torch.ones_like(yaw),
    )
    return torch.where(correct, importance, -importance)


def task_a_joint_task_alignment(
    env,
    turn_threshold: float = 0.10,
    adverse_importance: float = 3.0,
    turn_importance: float = 5.0,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    """Factorized credit for the Task head using the full Task-A target."""

    yaw = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    task_id = getattr(env, "tandem_hrl_task_id", None)
    if not torch.is_tensor(task_id):
        return torch.zeros(env.num_envs, device=env.device)
    _, _, structured = task_a_local_direction_masks(env)
    turn = yaw.abs() > float(turn_threshold)
    target = torch.where(
        turn,
        torch.full_like(task_id, 2),
        torch.where(
            structured, torch.ones_like(task_id), torch.zeros_like(task_id)
        ),
    )
    importance = torch.where(
        turn,
        torch.full_like(yaw, float(turn_importance)),
        torch.where(
            structured,
            torch.full_like(yaw, float(adverse_importance)),
            torch.ones_like(yaw),
        ),
    )
    return torch.where(task_id == target, importance, -importance)


def task_a_joint_skill_alignment(
    env,
    turn_threshold: float = 0.10,
    adverse_importance: float = 3.0,
    turn_importance: float = 5.0,
    cross_track_gain: float = 0.08,
    max_target_yaw: float = 0.30,
) -> torch.Tensor:
    """Factorized credit for the Skill head using the full Task-A target."""

    yaw = task_a_route_heading_error(env, cross_track_gain, max_target_yaw)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    rising, falling, structured = task_a_local_direction_masks(env)
    turn = yaw.abs() > float(turn_threshold)
    turn_target = torch.where(
        yaw < 0.0,
        torch.full_like(skill_id, 3),
        torch.full_like(skill_id, 4),
    )
    terrain_target = torch.ones_like(skill_id)
    terrain_target = torch.where(
        rising, torch.full_like(skill_id, 5), terrain_target
    )
    terrain_target = torch.where(
        falling, torch.full_like(skill_id, 6), terrain_target
    )
    target = torch.where(turn, turn_target, terrain_target)
    importance = torch.where(
        turn,
        torch.full_like(yaw, float(turn_importance)),
        torch.where(
            structured,
            torch.full_like(yaw, float(adverse_importance)),
            torch.ones_like(yaw),
        ),
    )
    return torch.where(skill_id == target, importance, -importance)


def task_a_forward_motion(env, scale: float = 0.18) -> torch.Tensor:
    vx = env.scene["robot"].data.root_lin_vel_b[:, 0]
    return torch.tanh(vx / float(scale))


def task_a_world_x_progress(env, speed_limit: float = 0.40) -> torch.Tensor:
    """Signed mission-axis speed for the flat-to-rough entry curriculum."""

    vx = env.scene["robot"].data.root_lin_vel_w[:, 0]
    return vx.clamp(-float(speed_limit), float(speed_limit))


def task_a_local_lateral_offset_cost(
    env, half_width: float = 0.50
) -> torch.Tensor:
    """Penalize leaving the local stair corridor, independent of env layout."""

    root_y = env.scene["robot"].data.root_pos_w[:, 1]
    local_y = root_y - env.scene.env_origins[:, 1]
    width = max(float(half_width), 1.0e-6)
    return (local_y / width).square().clamp_max(4.0)


def task_a_stair_local_x_reached(env, boundary_x: float = 0.0) -> torch.Tensor:
    """Training-only stair checkpoint relative to each generated tile origin."""
    robot_x = env.scene["robot"].data.root_pos_w[:, 0]
    local_x = robot_x - env.scene.env_origins[:, 0]
    return (local_x >= float(boundary_x)).to(dtype=robot_x.dtype)


def task_a_stair_local_x_reached_bool(
    env, boundary_x: float = 0.0
) -> torch.Tensor:
    """Boolean termination adapter for the existing local-x checkpoint."""

    return task_a_stair_local_x_reached(env, boundary_x=boundary_x).bool()


def task_a_stair_vertical_motion(
    env,
    boundary_x: float = 1.30,
    exit_x: float = 2.10,
    speed_limit: float = 0.35,
) -> torch.Tensor:
    """Signed chassis climb speed while the first riser is in reach.

    Unlike an absolute-height bonus, signed vertical velocity does not reward
    repeatedly hopping in place: ascent and descent cancel over a cycle.  The
    local-x gate keeps this training-only shaping away from flat traversal.
    """

    robot = env.scene["robot"]
    local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    active = (local_x >= float(boundary_x)) & (local_x <= float(exit_x))
    vz = robot.data.root_lin_vel_w[:, 2].clamp(
        -float(speed_limit), float(speed_limit)
    )
    return vz * active.to(vz.dtype)


class TaskAFrontFootLift(ManagerTermBase):
    """Reward measured front-foot swing clearance near the first riser.

    This adapts the public ATEC/ManiPLoco foot-clearance idea to generated
    stairs by measuring lift relative to each episode's reset pose instead of
    using an invalid absolute world-height target.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        body_ids, body_names = env.scene["robot"].find_bodies(
            ["FL_foot", "FR_foot"], preserve_order=True
        )
        if len(body_ids) != 2:
            raise RuntimeError(
                f"Task-A front-foot lift expected FL/FR feet, got {body_names}"
            )
        self.body_ids = body_ids
        self.reset_z = env.scene["robot"].data.body_pos_w[:, body_ids, 2].clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        current = self._env.scene["robot"].data.body_pos_w[:, self.body_ids, 2]
        self.reset_z[ids] = current[ids]

    def __call__(
        self,
        env,
        target_lift: float = 0.08,
        boundary_x: float = 1.25,
        exit_x: float = 2.05,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        active = (local_x >= float(boundary_x)) & (local_x <= float(exit_x))
        lift = robot.data.body_pos_w[:, self.body_ids, 2] - self.reset_z
        # Wheel-feet can retain rolling contact while mounting a riser, so a
        # binary aerial-phase gate (appropriate for point feet) would erase
        # the learning signal.  Use bounded physical lift progress instead.
        score = (lift / max(float(target_lift), 1.0e-6)).clamp(0.0, 1.0)
        score = score.amax(dim=1)
        return score * active.to(score.dtype)


def task_a_feet_height_body(
    env,
    command_name: str,
    asset_cfg,
    target_height: float = -0.4,
    tanh_mult: float = 2.0,
    boundary_x: float = 1.10,
    exit_x: float = 3.60,
) -> torch.Tensor:
    """ATEC B2 body-frame swing-height cost, active only on the stair region.

    The core calculation and public parameters are copied from ATEC's
    ``feet_height_body`` reward.  The local-X gate is the only Task-A adapter:
    it keeps the high-clearance target off the flat approach and exit.
    """

    robot = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    foot_pos_rel = (
        robot.data.body_pos_w[:, body_ids, :]
        - robot.data.root_pos_w.unsqueeze(1)
    )
    foot_vel_rel = (
        robot.data.body_lin_vel_w[:, body_ids, :]
        - robot.data.root_lin_vel_w.unsqueeze(1)
    )
    foot_pos_b = torch.zeros_like(foot_pos_rel)
    foot_vel_b = torch.zeros_like(foot_vel_rel)
    for index in range(len(body_ids)):
        foot_pos_b[:, index, :] = math_utils.quat_apply_inverse(
            robot.data.root_quat_w, foot_pos_rel[:, index, :]
        )
        foot_vel_b[:, index, :] = math_utils.quat_apply_inverse(
            robot.data.root_quat_w, foot_vel_rel[:, index, :]
        )
    height_error = torch.square(foot_pos_b[:, :, 2] - float(target_height))
    swing = torch.tanh(
        float(tanh_mult) * torch.linalg.vector_norm(foot_vel_b[:, :, :2], dim=2)
    )
    cost = torch.sum(height_error * swing, dim=1)
    moving = torch.linalg.vector_norm(
        env.command_manager.get_command(command_name), dim=1
    ) > 0.1
    local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    stair_region = (local_x >= float(boundary_x)) & (local_x <= float(exit_x))
    upright_scale = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return cost * moving.to(cost.dtype) * stair_region.to(cost.dtype) * upright_scale


class TaskAFirstRiserReached(ManagerTermBase):
    """One-shot outcome reward for moving onto, rather than into, a riser."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        root_z = env.scene["robot"].data.root_pos_w[:, 2]
        self.reset_z = root_z.clone()
        self.fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        self.reset_z[ids] = self._env.scene["robot"].data.root_pos_w[ids, 2]
        self.fired[ids] = False

    def __call__(
        self,
        env,
        boundary_x: float = 1.75,
        minimum_height_gain: float = 0.035,
        maximum_tilt: float = 0.45,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        height_gain = robot.data.root_pos_w[:, 2] - self.reset_z
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        reached = (
            (local_x >= float(boundary_x))
            & (height_gain >= float(minimum_height_gain))
            & (tilt <= float(maximum_tilt))
        )
        pulse = reached & ~self.fired
        self.fired |= reached
        return pulse.to(robot.data.root_pos_w.dtype)


class TaskATerrainRiserReached(ManagerTermBase):
    """One-shot proof that terrain under the chassis rose past a stair edge.

    Root-height gain is not sufficient evidence on a wheel-leg robot because
    the legs can extend or compress while the chassis remains at one world
    height.  This term instead measures the median center rays of the existing
    17x11 height scanner and combines them with local forward progress.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.reset_terrain_z = self._center_terrain_height(env).clone()
        self.reset_root_z = env.scene["robot"].data.root_pos_w[:, 2].clone()
        self.fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    @staticmethod
    def _center_terrain_height(env) -> torch.Tensor:
        hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
        if hits.reshape(env.num_envs, -1).shape[1] != 187:
            raise RuntimeError("Task-A terrain-riser outcome requires a 17x11 scanner")
        scan = hits.reshape(env.num_envs, 11, 17)
        center = torch.nanmedian(
            scan[:, :, 7:10].reshape(env.num_envs, -1), dim=1
        ).values
        return torch.nan_to_num(center, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        center = self._center_terrain_height(self._env)
        self.reset_terrain_z[ids] = center[ids]
        self.reset_root_z[ids] = self._env.scene["robot"].data.root_pos_w[ids, 2]
        self.fired[ids] = False

    def __call__(
        self,
        env,
        boundary_x: float = 1.50,
        minimum_terrain_gain: float = 0.025,
        minimum_root_height_gain: float = 0.0,
        minimum_root_to_terrain_gain_ratio: float = 0.0,
        maximum_tilt: float = 0.50,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        terrain_gain = self._center_terrain_height(env) - self.reset_terrain_z
        root_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        reached = (
            (local_x >= float(boundary_x))
            & (terrain_gain >= float(minimum_terrain_gain))
            & (root_gain >= float(minimum_root_height_gain))
            & (
                root_gain
                >= float(minimum_root_to_terrain_gain_ratio) * terrain_gain
            )
            & (tilt <= float(maximum_tilt))
        )
        pulse = reached & ~self.fired
        self.fired |= reached
        return pulse.to(robot.data.root_pos_w.dtype)


class TaskATerrainRiserReachedBool(ManagerTermBase):
    """Boolean curriculum success based on terrain under the chassis.

    This is the termination counterpart of :class:`TaskATerrainRiserReached`.
    It deliberately avoids root-height-only success, which a wheel-leg robot
    can satisfy by extending its legs in front of a riser without crossing it.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.reset_terrain_z = self._center_terrain_height(env).clone()
        self.reset_root_z = env.scene["robot"].data.root_pos_w[:, 2].clone()

    @staticmethod
    def _center_terrain_height(env) -> torch.Tensor:
        hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
        if hits.reshape(env.num_envs, -1).shape[1] != 187:
            raise RuntimeError(
                "Task-A terrain-riser success requires a 17x11 scanner"
            )
        scan = hits.reshape(env.num_envs, 11, 17)
        center = torch.nanmedian(
            scan[:, :, 7:10].reshape(env.num_envs, -1), dim=1
        ).values
        return torch.nan_to_num(center, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        center = self._center_terrain_height(self._env)
        self.reset_terrain_z[ids] = center[ids]
        self.reset_root_z[ids] = self._env.scene["robot"].data.root_pos_w[ids, 2]

    def __call__(
        self,
        env,
        boundary_x: float = 1.50,
        minimum_terrain_gain: float = 0.008,
        minimum_root_height_gain: float = 0.0,
        minimum_root_to_terrain_gain_ratio: float = 0.0,
        maximum_tilt: float = 0.50,
        maximum_lateral_offset: float = 0.50,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        local_y = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
        terrain_gain = self._center_terrain_height(env) - self.reset_terrain_z
        root_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        tilt = torch.linalg.vector_norm(
            robot.data.projected_gravity_b[:, :2], dim=1
        )
        return (
            (local_x >= float(boundary_x))
            & (local_y.abs() <= float(maximum_lateral_offset))
            & (terrain_gain >= float(minimum_terrain_gain))
            & (root_gain >= float(minimum_root_height_gain))
            & (
                root_gain
                >= float(minimum_root_to_terrain_gain_ratio) * terrain_gain
            )
            & (tilt <= float(maximum_tilt))
        )


class TaskAChassisLiftAheadCost(ManagerTermBase):
    """Penalize failure to raise the chassis for visible terrain ahead."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.reset_terrain_z = self._center_terrain_height(env).clone()
        self.reset_root_z = env.scene["robot"].data.root_pos_w[:, 2].clone()

    @staticmethod
    def _scan(env) -> torch.Tensor:
        hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
        if hits.reshape(env.num_envs, -1).shape[1] != 187:
            raise RuntimeError("Task-A chassis-lift cost requires a 17x11 scanner")
        return torch.nan_to_num(
            hits.reshape(env.num_envs, 11, 17),
            nan=-10.0,
            posinf=-10.0,
            neginf=-10.0,
        )

    @classmethod
    def _center_terrain_height(cls, env) -> torch.Tensor:
        scan = cls._scan(env)
        return torch.median(
            scan[:, :, 7:10].reshape(env.num_envs, -1), dim=1
        ).values

    @classmethod
    def _front_terrain_height(cls, env) -> torch.Tensor:
        scan = cls._scan(env)
        # Source x order is reversed; 9:17 is ahead of forward travel.
        return scan[:, 3:8, 9:17].amax(dim=(1, 2))

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        self.reset_terrain_z[ids] = self._center_terrain_height(self._env)[ids]
        self.reset_root_z[ids] = self._env.scene["robot"].data.root_pos_w[ids, 2]

    def __call__(
        self,
        env,
        root_to_terrain_gain_ratio: float = 0.60,
        tolerance: float = 0.01,
        normalization_height: float = 0.20,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        terrain_gain_ahead = (
            self._front_terrain_height(env) - self.reset_terrain_z
        ).clamp_min(0.0)
        required_root_gain = float(root_to_terrain_gain_ratio) * terrain_gain_ahead
        root_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        deficit = torch.relu(required_root_gain - root_gain - float(tolerance))
        return torch.square(
            deficit / max(float(normalization_height), 1.0e-6)
        ).clamp_max(1.0)


class TaskAFrontWheelBodyLift(ManagerTermBase):
    """Reward front-wheel retraction relative to the chassis before step-up.

    Wheel feet commonly keep rolling contact on B2-W, so point-foot aerial
    time is nearly always zero. Measuring foot world height is also wrong on
    stairs because it rewards lifting the whole chassis.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        body_ids, body_names = env.scene["robot"].find_bodies(
            ["FL_foot", "FR_foot"], preserve_order=True
        )
        if len(body_ids) != 2:
            raise RuntimeError(
                f"Task-A front-wheel lift expected FL/FR feet, got {body_names}"
            )
        self.body_ids = body_ids
        robot = env.scene["robot"]
        self.reset_relative_z = (
            robot.data.body_pos_w[:, body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        ).clone()
        self.reset_root_z = robot.data.root_pos_w[:, 2].clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        robot = self._env.scene["robot"]
        relative_z = (
            robot.data.body_pos_w[:, self.body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        )
        self.reset_relative_z[ids] = relative_z[ids]
        self.reset_root_z[ids] = robot.data.root_pos_w[ids, 2]

    def __call__(
        self,
        env,
        target_lift: float = 0.06,
        completion_height_gain: float = 0.015,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        relative_z = (
            robot.data.body_pos_w[:, self.body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        )
        lift = relative_z - self.reset_relative_z
        score = (lift / max(float(target_lift), 1.0e-6)).clamp(0.0, 1.0)
        score = score.mean(dim=1)
        height_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        active = height_gain < float(completion_height_gain)
        return score * active.to(score.dtype)


class TaskAFrontWheelLiftForVisibleRiser(ManagerTermBase):
    """Reward front-wheel retraction only when the scanner sees a tall riser."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        body_ids, body_names = env.scene["robot"].find_bodies(
            ["FL_foot", "FR_foot"], preserve_order=True
        )
        if len(body_ids) != 2:
            raise RuntimeError(
                "Task-A visible-riser lift expected FL/FR feet, "
                f"got {body_names}"
            )
        self.body_ids = body_ids
        robot = env.scene["robot"]
        self.reset_relative_z = (
            robot.data.body_pos_w[:, body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        ).clone()
        self.reset_root_z = robot.data.root_pos_w[:, 2].clone()
        self.reset_terrain_z = self._center_terrain_height(env).clone()

    @staticmethod
    def _scan(env) -> torch.Tensor:
        hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
        if hits.reshape(env.num_envs, -1).shape[1] != 187:
            raise RuntimeError(
                "Task-A visible-riser lift requires a 17x11 scanner"
            )
        return torch.nan_to_num(
            hits.reshape(env.num_envs, 11, 17),
            nan=-10.0,
            posinf=-10.0,
            neginf=-10.0,
        )

    @classmethod
    def _center_terrain_height(cls, env) -> torch.Tensor:
        scan = cls._scan(env)
        return torch.median(
            scan[:, :, 7:10].reshape(env.num_envs, -1), dim=1
        ).values

    @classmethod
    def _front_terrain_height(cls, env) -> torch.Tensor:
        scan = cls._scan(env)
        return scan[:, 3:8, 9:17].amax(dim=(1, 2))

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        robot = self._env.scene["robot"]
        relative_z = (
            robot.data.body_pos_w[:, self.body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        )
        self.reset_relative_z[ids] = relative_z[ids]
        self.reset_root_z[ids] = robot.data.root_pos_w[ids, 2]
        self.reset_terrain_z[ids] = self._center_terrain_height(self._env)[ids]

    def __call__(
        self,
        env,
        target_lift: float = 0.45,
        minimum_ahead_rise: float = 0.13,
        completion_height_gain: float = 0.04,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        relative_z = (
            robot.data.body_pos_w[:, self.body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
        )
        lift = relative_z - self.reset_relative_z
        score = (lift / max(float(target_lift), 1.0e-6)).clamp(0.0, 1.0)
        score = score.mean(dim=1)
        ahead_rise = (
            self._front_terrain_height(env) - self.reset_terrain_z
        ).clamp_min(0.0)
        root_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        active = (
            (ahead_rise >= float(minimum_ahead_rise))
            & (root_gain < float(completion_height_gain))
        )
        return score * active.to(score.dtype)


class TaskAPostLiftRouteStabilityCost(ManagerTermBase):
    """Penalize route drift only after a scanned tall riser has been mounted.

    The activation latch is driven by measured scanner geometry and root-height
    gain. It never reads terrain rows or labels and does not select a scripted
    phase or action. Smooth-L1 costs retain a recovery gradient after the robot
    has left the narrow success corridor.
    """

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        self.reset_root_z = robot.data.root_pos_w[:, 2].clone()
        self.reset_terrain_z = (
            TaskAFrontWheelLiftForVisibleRiser._center_terrain_height(env).clone()
        )
        self.seen_tall_riser = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self.post_lift_active = torch.zeros_like(self.seen_tall_riser)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        robot = self._env.scene["robot"]
        self.reset_root_z[ids] = robot.data.root_pos_w[ids, 2]
        center_terrain = (
            TaskAFrontWheelLiftForVisibleRiser._center_terrain_height(self._env)
        )
        self.reset_terrain_z[ids] = center_terrain[ids]
        self.seen_tall_riser[ids] = False
        self.post_lift_active[ids] = False

    @staticmethod
    def _smooth_l1_normalized(value: torch.Tensor, scale: float) -> torch.Tensor:
        normalized = value.abs() / max(float(scale), 1.0e-6)
        return torch.where(
            normalized <= 1.0,
            0.5 * normalized.square(),
            normalized - 0.5,
        )

    def __call__(
        self,
        env,
        minimum_ahead_rise: float = 0.13,
        activation_height_gain: float = 0.04,
        lateral_scale: float = 0.50,
        yaw_scale: float = 0.35,
        cross_track_gain: float = 0.0,
        maximum_target_yaw: float = 0.35,
        maximum_cost: float = 8.0,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        ahead_rise = (
            TaskAFrontWheelLiftForVisibleRiser._front_terrain_height(env)
            - self.reset_terrain_z
        ).clamp_min(0.0)
        self.seen_tall_riser |= ahead_rise >= float(minimum_ahead_rise)
        root_gain = robot.data.root_pos_w[:, 2] - self.reset_root_z
        self.post_lift_active |= self.seen_tall_riser & (
            root_gain >= float(activation_height_gain)
        )

        local_y = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
        yaw = yaw_from_quaternion(robot.data.root_quat_w)
        target_yaw = (-float(cross_track_gain) * local_y).clamp(
            -float(maximum_target_yaw), float(maximum_target_yaw)
        )
        heading_error = torch.atan2(
            torch.sin(yaw - target_yaw), torch.cos(yaw - target_yaw)
        )
        cost = self._smooth_l1_normalized(local_y, lateral_scale)
        cost += self._smooth_l1_normalized(heading_error, yaw_scale)
        cost = cost.clamp_max(float(maximum_cost))
        return cost * self.post_lift_active.to(cost.dtype)


class TaskAFirstStepOutcome(ManagerTermBase):
    """One-shot geometry-independent outcome for mounting the first step."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        root_pos = env.scene["robot"].data.root_pos_w
        self.reset_x = root_pos[:, 0].clone()
        self.reset_z = root_pos[:, 2].clone()
        self.fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        root_pos = self._env.scene["robot"].data.root_pos_w
        self.reset_x[ids] = root_pos[ids, 0]
        self.reset_z[ids] = root_pos[ids, 2]
        self.fired[ids] = False

    def __call__(
        self,
        env,
        minimum_forward_displacement: float = 0.20,
        minimum_height_gain: float = 0.012,
        maximum_tilt: float = 0.45,
        minimum_support_contacts: int = 2,
        maximum_lateral_offset: float | None = None,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        forward = robot.data.root_pos_w[:, 0] - self.reset_x
        height_gain = robot.data.root_pos_w[:, 2] - self.reset_z
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        supported = (_contact_state(env) > 0.0).sum(dim=1) >= int(
            minimum_support_contacts
        )
        if maximum_lateral_offset is None:
            within_corridor = torch.ones_like(supported)
        else:
            local_y = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
            within_corridor = local_y.abs() <= float(maximum_lateral_offset)
        reached = (
            (forward >= float(minimum_forward_displacement))
            & (height_gain >= float(minimum_height_gain))
            & (tilt <= float(maximum_tilt))
            & supported
            & within_corridor
        )
        pulse = reached & ~self.fired
        self.fired |= reached
        return pulse.to(robot.data.root_pos_w.dtype)


class TaskAFirstStepReached(ManagerTermBase):
    """Terminate a first-step curriculum immediately after physical success."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        root_pos = env.scene["robot"].data.root_pos_w
        self.reset_x = root_pos[:, 0].clone()
        self.reset_z = root_pos[:, 2].clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._env.device)
        )
        root_pos = self._env.scene["robot"].data.root_pos_w
        self.reset_x[ids] = root_pos[ids, 0]
        self.reset_z[ids] = root_pos[ids, 2]

    def __call__(
        self,
        env,
        minimum_forward_displacement: float = 0.20,
        minimum_height_gain: float = 0.012,
        maximum_tilt: float = 0.45,
        minimum_support_contacts: int = 2,
        maximum_lateral_offset: float | None = None,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        forward = robot.data.root_pos_w[:, 0] - self.reset_x
        height_gain = robot.data.root_pos_w[:, 2] - self.reset_z
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        supported = (_contact_state(env) > 0.0).sum(dim=1) >= int(
            minimum_support_contacts
        )
        if maximum_lateral_offset is None:
            within_corridor = torch.ones_like(supported)
        else:
            local_y = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
            within_corridor = local_y.abs() <= float(maximum_lateral_offset)
        return (
            (forward >= float(minimum_forward_displacement))
            & (height_gain >= float(minimum_height_gain))
            & (tilt <= float(maximum_tilt))
            & supported
            & within_corridor
        )


def task_a_forward_stall_cost(env, minimum_speed: float = 0.08) -> torch.Tensor:
    """Dense cost for the safe-but-stationary loophole in traversal curricula."""
    vx = env.scene["robot"].data.root_lin_vel_b[:, 0]
    limit = max(float(minimum_speed), 1.0e-6)
    return ((limit - vx) / limit).clamp(0.0, 1.0)


def task_a_forward_stalled_bool(
    env,
    minimum_speed: float = 0.05,
    reset_speed: float = 0.08,
    ema_alpha: float = 0.05,
    warmup_steps: int = 100,
    grace_steps: int = 50,
) -> torch.Tensor:
    """Terminate training rollouts that remain stationary under a forward command.

    This is a training outcome definition, not a deployment controller. The
    counter resets on episode reset and whenever forward speed recovers.
    """

    counter_name = "tandem_task_a_forward_stall_termination_steps"
    ema_name = "tandem_task_a_forward_stall_velocity_ema"
    counter = getattr(env, counter_name, None)
    if not torch.is_tensor(counter) or counter.shape[0] != env.num_envs:
        counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        setattr(env, counter_name, counter)
    velocity_ema = getattr(env, ema_name, None)
    if not torch.is_tensor(velocity_ema) or velocity_ema.shape[0] != env.num_envs:
        velocity_ema = torch.zeros(env.num_envs, device=env.device)
        setattr(env, ema_name, velocity_ema)
    episode_steps = env.episode_length_buf
    vx = env.scene["robot"].data.root_lin_vel_w[:, 0]
    reset = episode_steps <= 1
    alpha = min(max(float(ema_alpha), 0.0), 1.0)
    velocity_ema.copy_((1.0 - alpha) * velocity_ema + alpha * vx)
    velocity_ema.copy_(torch.where(reset, vx, velocity_ema))
    active = (
        (episode_steps >= int(warmup_steps))
        & (velocity_ema < float(minimum_speed))
    )
    recovered = velocity_ema > float(reset_speed)
    counter.copy_(
        torch.where(
            reset | recovered,
            torch.zeros_like(counter),
            torch.where(active, counter + 1, counter),
        )
    )
    return counter >= int(grace_steps)


def task_a_rough_entry_crossed(env, boundary_x: float = 0.25) -> torch.Tensor:
    """Sparse outcome signal once the chassis is safely inside the rough cell."""

    x = env.scene["robot"].data.root_pos_w[:, 0]
    return (x >= float(boundary_x)).to(dtype=x.dtype)


def task_a_stall_cost(env, grace_steps: int = 60) -> torch.Tensor:
    stall = getattr(env, "tandem_task_a_stall_steps", None)
    if stall is None:
        return torch.zeros(env.num_envs, device=env.device)
    return ((stall.float() - float(grace_steps)) / 120.0).clamp(0.0, 1.0)


def task_a_goal_reward(env) -> torch.Tensor:
    return (env.scene["robot"].data.root_pos_w[:, 0] > TASK_A_GOAL_X).float()


def task_a_task_skill_consistency(env) -> torch.Tensor:
    """Reward coherent learned Task/Skill pairs without prescribing a sequence.

    Task 0 owns general traversal, Task 1 owns adverse-terrain traversal,
    Task 2 owns route alignment, and Task 3 owns hold/recovery. Mission progress still
    decides which pair is useful in the current state; this term only prevents
    the Task head from becoming an action-irrelevant label.
    """

    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(task_id) or not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    consistent = (
        ((task_id == 0) & (skill_id == 1))
        | (
            (task_id == 1)
            & (
                (skill_id == 1)
                | (skill_id == 2)
                | (skill_id == 5)
                | (skill_id == 6)
            )
        )
        | ((task_id == 2) & ((skill_id == 3) | (skill_id == 4)))
        | ((task_id == 3) & (skill_id == 0))
    )
    return consistent.float()


def task_a_terrain_skill_alignment(env) -> torch.Tensor:
    """Dense local-geometry reward for the learned traversal gate.

    A 20 m pyramid row contains both rising and falling geometry; the fixed
    environment spawn row therefore cannot label the active Skill.  Use only
    the same local height rays available to the deployable actor.
    """

    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if not torch.is_tensor(task_id) or not torch.is_tensor(skill_id):
        return torch.zeros(env.num_envs, device=env.device)
    rising, falling, structured = task_a_local_direction_masks(env)
    match = (task_id == 0) & (skill_id == 1)
    match = torch.where(
        rising, (task_id == 1) & (skill_id == 5), match
    )
    match = torch.where(
        falling, (task_id == 1) & (skill_id == 6), match
    )
    importance = torch.where(structured, 1.0, 0.1)
    return torch.where(match, importance, -importance)


def task_a_forward_slope_alignment(env) -> torch.Tensor:
    """Backward-compatible alias for older stage-1 configurations."""

    return task_a_terrain_skill_alignment(env)


def task_a_reached(env) -> torch.Tensor:
    return env.scene["robot"].data.root_pos_w[:, 0] > TASK_A_GOAL_X
