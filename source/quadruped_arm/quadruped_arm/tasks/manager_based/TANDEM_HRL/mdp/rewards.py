"""Reward terms for the privileged navigation Skill gate."""

from __future__ import annotations

import torch

from .geometry import navigation_error
from .observations import (
    FOOT_SENSORS,
    contact_loads,
    upper_teacher_command_target,
)


def _tilt(env) -> torch.Tensor:
    gravity = env.scene["robot"].data.projected_gravity_b
    return torch.asin(
        torch.sqrt(gravity[:, 0].square() + gravity[:, 1].square()).clamp(
            0.0, 1.0
        )
    )


def support_count(env) -> torch.Tensor:
    supported = []
    for name in FOOT_SENSORS:
        sensor = env.scene[name]
        forces = sensor.data.force_matrix_w
        if forces is None:
            forces = sensor.data.net_forces_w
        magnitude = torch.linalg.vector_norm(
            forces.reshape(forces.shape[0], -1, 3), dim=-1
        ).amax(dim=1)
        supported.append(magnitude > 1.0)
    return torch.stack(supported, dim=1).sum(dim=1).float()


def navigation_progress(env) -> torch.Tensor:
    """Potential decrease; positive only when the base approaches the stance."""

    _, distance, _ = navigation_error(env)
    if not hasattr(env, "tandem_previous_navigation_distance"):
        env.tandem_previous_navigation_distance = distance.detach().clone()
    reset = env.episode_length_buf <= 1
    previous = torch.where(
        reset, distance, env.tandem_previous_navigation_distance
    )
    progress = previous - distance
    env.tandem_previous_navigation_distance[:] = distance.detach()
    return progress.clamp(-0.10, 0.10)


def navigation_target_pose(
    env, distance_sigma: float = 0.35, yaw_sigma: float = 0.45
) -> torch.Tensor:
    _, distance, yaw_error = navigation_error(env)
    position_score = torch.exp(-distance.square() / distance_sigma**2)
    yaw_score = torch.exp(-yaw_error.square() / yaw_sigma**2)
    return position_score * (0.25 + 0.75 * yaw_score)


def navigation_velocity_profile(
    env,
    maximum_speed: float = 0.45,
    distance_scale: float = 0.35,
    velocity_sigma: float = 0.16,
    lateral_sigma: float = 0.20,
) -> torch.Tensor:
    """Reward progress with a distance-dependent braking profile."""

    delta_b, distance, _ = navigation_error(env)
    direction = delta_b / distance.unsqueeze(1).clamp_min(1.0e-4)
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    toward = torch.sum(velocity * direction, dim=1)
    lateral = velocity[:, 0] * direction[:, 1] - velocity[:, 1] * direction[:, 0]
    desired = maximum_speed * torch.tanh(distance / distance_scale)
    tracking = torch.exp(-(toward - desired).square() / velocity_sigma**2)
    lateral_score = torch.exp(-lateral.square() / lateral_sigma**2)
    direction_score = torch.tanh(toward / 0.12)
    return 0.75 * direction_score + 0.25 * tracking * lateral_score


def navigation_heading_alignment(
    env, heading_sigma: float = 0.60, final_radius: float = 0.25
) -> torch.Tensor:
    delta_b, distance, yaw_error = navigation_error(env)
    bearing = torch.atan2(delta_b[:, 1], delta_b[:, 0])
    reverse = bearing.abs() > (0.5 * torch.pi)
    reverse_error = torch.atan2(
        torch.sin(bearing - torch.sign(bearing) * torch.pi),
        torch.cos(bearing - torch.sign(bearing) * torch.pi),
    )
    steering_error = torch.where(reverse, reverse_error, bearing)
    pose_error = torch.where(distance <= final_radius, yaw_error, steering_error)
    return torch.exp(-pose_error.square() / heading_sigma**2)


def navigation_braking(env, radius: float = 0.22) -> torch.Tensor:
    _, distance, _ = navigation_error(env)
    robot = env.scene["robot"]
    speed_squared = torch.sum(robot.data.root_lin_vel_b[:, :2].square(), dim=1)
    near_weight = (1.0 - distance / radius).clamp(0.0, 1.0)
    return near_weight * speed_squared


def upper_command_teacher_action(
    env,
    distance_scale: float = 0.35,
    heading_gain: float = 2.5,
    yaw_gain: float = 1.0,
) -> torch.Tensor:
    """Build a privileged geometric command target for upper credit shaping.

    The target is expressed in the same normalized two-dimensional action
    space as ``TANDEMCommandAction``.  It is a training reward target only;
    it never writes a command or joint target and is absent from deployment.
    """

    target = upper_teacher_command_target(
        env,
        distance_scale=distance_scale,
        heading_gain=heading_gain,
        yaw_gain=yaw_gain,
    )
    env.tandem_upper_teacher_action = target.detach().clone()
    return target


def upper_command_teacher_match(
    env,
    sigma: float = 0.35,
    distance_scale: float = 0.35,
    heading_gain: float = 2.5,
    yaw_gain: float = 1.0,
) -> torch.Tensor:
    """Reward upper PPO for matching the privileged command target."""

    teacher = upper_command_teacher_action(
        env,
        distance_scale=distance_scale,
        heading_gain=heading_gain,
        yaw_gain=yaw_gain,
    )
    action = env.action_manager.action[:, :2].clamp(-1.0, 1.0)
    error = torch.sum((action - teacher).square(), dim=1)
    env.tandem_upper_teacher_error = error.detach().clone()
    return torch.exp(-error / max(float(sigma) ** 2, 1.0e-6))


def hierarchy_switch_cost(env) -> torch.Tensor:
    """Penalize option chatter without prescribing an option sequence."""

    task_switch = getattr(env, "tandem_hrl_task_switch", None)
    skill_switch = getattr(env, "tandem_hrl_skill_switch", None)
    if task_switch is None or skill_switch is None:
        return torch.zeros(env.num_envs, device=env.device)
    return task_switch.float() + 0.5 * skill_switch.float()


def hierarchy_command_teacher_match(
    env,
    sigma: float = 0.35,
    max_vx: float = 0.25,
    max_wz: float = 0.35,
    active_forward_floor: float = 0.0,
    stop_distance: float = 0.0,
) -> torch.Tensor:
    """Curriculum shaping on the realized command, never on option IDs."""

    teacher = upper_teacher_command_target(
        env,
        active_forward_floor=active_forward_floor,
        stop_distance=stop_distance,
    )
    command = env.command_manager.get_command("locomotion")
    realized = torch.stack(
        (command[:, 0] / max(float(max_vx), 1.0e-6), command[:, 2] / max(float(max_wz), 1.0e-6)),
        dim=1,
    ).clamp(-1.0, 1.0)
    error = torch.sum((realized - teacher).square(), dim=1)
    return torch.exp(-error / max(float(sigma) ** 2, 1.0e-6))


def navigation_arrival(
    env,
    distance_threshold: float = 0.10,
    yaw_threshold: float = 0.18,
    tilt_threshold: float = 0.35,
) -> torch.Tensor:
    _, distance, yaw_error = navigation_error(env)
    robot = env.scene["robot"]
    speed = torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=1)
    return (
        (distance <= distance_threshold)
        & (yaw_error.abs() <= yaw_threshold)
        & (_tilt(env) <= tilt_threshold)
        & (speed <= 0.20)
        & (support_count(env) >= 3.0)
    ).float()


def base_stability(env) -> torch.Tensor:
    robot = env.scene["robot"]
    tilt_cost = _tilt(env).square()
    # World-frame base height is not a valid stability target on generated
    # terrain: each cell can have a different vertical origin and the desired
    # clearance changes over relief, slopes, and stairs.  Penalize dynamics
    # that precede a fall instead.  With the usual -8 reward weight these
    # coefficients reproduce the public rough-locomotion penalties of about
    # -2 for vertical velocity and -0.05 for roll/pitch angular velocity.
    vertical_velocity_cost = robot.data.root_lin_vel_b[:, 2].square()
    angular_xy_cost = torch.sum(
        robot.data.root_ang_vel_b[:, :2].square(), dim=1
    )
    support_cost = (4.0 - support_count(env)).clamp_min(0.0)
    return (
        tilt_cost
        + 0.25 * vertical_velocity_cost
        + 0.00625 * angular_xy_cost
        + 0.08 * support_cost
    )


def action_rate_l2(env) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(delta.square(), dim=1)


def locomotion_standing_action_l2(
    env, command_threshold: float = 0.03
) -> torch.Tensor:
    """Drive the deterministic policy mean toward neutral only when standing."""

    command = env.command_manager.get_command("locomotion")
    standing = (
        torch.linalg.vector_norm(command[:, :2], dim=1) <= command_threshold
    ) & (command[:, 2].abs() <= command_threshold)
    action_cost = torch.mean(env.action_manager.action.square(), dim=1)
    return torch.where(standing, action_cost, torch.zeros_like(action_cost))


def locomotion_velocity_tracking(
    env,
    tracking_scale: float = 0.20,
    active_threshold: float = 0.05,
) -> torch.Tensor:
    """Track commanded velocity without rewarding an active command at rest."""

    command = env.command_manager.get_command("locomotion")
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    error_squared = torch.sum((velocity - command[:, :2]).square(), dim=1)
    score = 1.0 / (1.0 + error_squared / tracking_scale**2)
    command_squared = torch.sum(command[:, :2].square(), dim=1)
    standing_score = 1.0 / (1.0 + command_squared / tracking_scale**2)
    active = torch.sqrt(command_squared) > active_threshold
    return torch.where(active, score - standing_score, score)


def locomotion_planar_velocity_error_l2(
    env, error_limit: float = 0.80
) -> torch.Tensor:
    """Unsaturated planar command error for mixed locomotion curricula.

    The bounded tracking score is useful near the target, but by itself it can
    make large translation errors nearly indistinguishable.  This explicit
    cost keeps straight, arc, and pure-yaw samples comparable and prevents the
    policy from buying yaw authority with uncontrolled chassis drift.
    """

    command = env.command_manager.get_command("locomotion")
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    error = (velocity - command[:, :2]).clamp(
        -float(error_limit), float(error_limit)
    )
    return torch.sum(error.square(), dim=1)


def locomotion_yaw_tracking(
    env,
    tracking_scale: float = 0.30,
    active_threshold: float = 0.08,
) -> torch.Tensor:
    """Track yaw rate using improvement over the zero-yaw baseline."""

    command = env.command_manager.get_command("locomotion")
    yaw_velocity = env.scene["robot"].data.root_ang_vel_b[:, 2]
    error_squared = (yaw_velocity - command[:, 2]).square()
    score = 1.0 / (1.0 + error_squared / tracking_scale**2)
    standing_score = 1.0 / (
        1.0 + command[:, 2].square() / tracking_scale**2
    )
    active = command[:, 2].abs() > active_threshold
    return torch.where(active, score - standing_score, score)


def locomotion_yaw_error_l2(
    env, error_limit: float = 0.60
) -> torch.Tensor:
    """Explicit yaw-rate error cost that cannot be gamed by overspeed."""

    command = env.command_manager.get_command("locomotion")
    yaw_velocity = env.scene["robot"].data.root_ang_vel_b[:, 2]
    error = (yaw_velocity - command[:, 2]).clamp(
        -float(error_limit), float(error_limit)
    )
    return error.square()


def locomotion_relative_yaw_error_l2(
    env,
    active_threshold: float = 0.04,
    relative_error_limit: float = 2.0,
) -> torch.Tensor:
    """Yaw error normalized by command magnitude for low-speed curricula."""

    command = env.command_manager.get_command("locomotion")[:, 2]
    yaw_velocity = env.scene["robot"].data.root_ang_vel_b[:, 2]
    active = command.abs() > active_threshold
    scale = command.abs().clamp_min(active_threshold)
    relative_error = ((yaw_velocity - command) / scale).clamp(
        -float(relative_error_limit), float(relative_error_limit)
    )
    return torch.where(
        active, relative_error.square(), torch.zeros_like(relative_error)
    )


def locomotion_command_alignment(
    env,
    linear_threshold: float = 0.05,
    yaw_threshold: float = 0.08,
    linear_product_scale: float = 0.04,
    yaw_product_scale: float = 0.08,
) -> torch.Tensor:
    command = env.command_manager.get_command("locomotion")
    robot = env.scene["robot"]
    linear_product = torch.sum(
        command[:, :2] * robot.data.root_lin_vel_b[:, :2], dim=1
    )
    yaw_product = command[:, 2] * robot.data.root_ang_vel_b[:, 2]
    linear_score = torch.tanh(
        linear_product / max(float(linear_product_scale), 1.0e-6)
    )
    yaw_score = torch.tanh(
        yaw_product / max(float(yaw_product_scale), 1.0e-6)
    )
    linear_active = (
        torch.linalg.vector_norm(command[:, :2], dim=1) > linear_threshold
    )
    yaw_active = command[:, 2].abs() > yaw_threshold
    active_count = linear_active.float() + yaw_active.float()
    score = (
        linear_score * linear_active.float()
        + yaw_score * yaw_active.float()
    )
    return score / active_count.clamp_min(1.0)


def locomotion_yaw_signed_progress(
    env, active_threshold: float = 0.04
) -> torch.Tensor:
    """Dense bounded progress in the requested yaw direction."""

    command = env.command_manager.get_command("locomotion")[:, 2]
    actual = env.scene["robot"].data.root_ang_vel_b[:, 2]
    active = command.abs() > float(active_threshold)
    progress = actual * torch.sign(command) / command.abs().clamp_min(1.0e-3)
    return progress.clamp(-1.0, 1.0) * active.to(progress.dtype)


def yaw_only_linear_drift_l2(
    env, active_threshold: float = 0.04
) -> torch.Tensor:
    """Penalize translation while a pure-yaw command is active."""

    command = env.command_manager.get_command("locomotion")
    yaw_active = command[:, 2].abs() > float(active_threshold)
    linear_command_small = torch.linalg.vector_norm(
        command[:, :2], dim=1
    ) < float(active_threshold)
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    return torch.sum(velocity.square(), dim=1) * (
        yaw_active & linear_command_small
    ).to(velocity.dtype)


def yaw_only_linear_drift_l1(
    env, active_threshold: float = 0.04, error_limit: float = 0.80
) -> torch.Tensor:
    """Penalize pure-yaw body translation with a non-vanishing near-zero slope."""

    command = env.command_manager.get_command("locomotion")
    yaw_active = command[:, 2].abs() > float(active_threshold)
    linear_command_small = torch.linalg.vector_norm(
        command[:, :2], dim=1
    ) < float(active_threshold)
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    bounded = velocity.abs().clamp_max(float(error_limit))
    return torch.sum(bounded, dim=1) * (
        yaw_active & linear_command_small
    ).to(velocity.dtype)


def stationary_base_velocity_l1(
    env, command_threshold: float = 0.04, velocity_limit: float = 0.80
) -> torch.Tensor:
    """Penalize residual planar and yaw velocity only under a zero command."""

    command = env.command_manager.get_command("locomotion")
    stationary = torch.linalg.vector_norm(command, dim=1) < float(
        command_threshold
    )
    robot = env.scene["robot"]
    planar = robot.data.root_lin_vel_b[:, :2].abs().clamp_max(
        float(velocity_limit)
    ).sum(dim=1)
    yaw = robot.data.root_ang_vel_b[:, 2].abs().clamp_max(
        float(velocity_limit)
    )
    return (planar + yaw) * stationary.to(planar.dtype)


def stationary_lateral_velocity_l1(
    env, command_threshold: float = 0.04, velocity_limit: float = 0.80
) -> torch.Tensor:
    """Penalize zero-command lateral oscillation without reweighting yaw braking."""

    command = env.command_manager.get_command("locomotion")
    stationary = torch.linalg.vector_norm(command, dim=1) < float(
        command_threshold
    )
    lateral = env.scene["robot"].data.root_lin_vel_b[:, 1].abs().clamp_max(
        float(velocity_limit)
    )
    return lateral * stationary.to(lateral.dtype)


def yaw_load_redistribution(
    env,
    target_effective_support: float = 3.0,
    tracking_scale: float = 0.45,
    command_threshold: float = 0.12,
    upright_scale: float = 0.35,
    yaw_error_scale: float = 0.10,
) -> torch.Tensor:
    """Reward learned load transfer that releases skid-steer yaw constraints."""

    loads = contact_loads(env).clamp_min(0.0)
    total = loads.sum(dim=1)
    effective_support = total.square() / loads.square().sum(dim=1).clamp_min(1.0)
    support_score = torch.exp(
        -(effective_support - target_effective_support).square()
        / tracking_scale**2
    )
    upright_score = torch.exp(-_tilt(env).square() / upright_scale**2)
    command = env.command_manager.get_command("locomotion")
    active = command[:, 2].abs() > command_threshold
    yaw_error = (
        env.scene["robot"].data.root_ang_vel_b[:, 2] - command[:, 2]
    )
    tracking_gate = torch.exp(
        -yaw_error.square() / max(float(yaw_error_scale) ** 2, 1.0e-6)
    )
    return support_score * upright_score * tracking_gate * active.float()


def support_fraction(env) -> torch.Tensor:
    return 0.25 * support_count(env)


def leg_residual_l2(env) -> torch.Tensor:
    return torch.sum(env.action_manager.action[:, :12].square(), dim=1)


def wheel_coordinate_l2(env) -> torch.Tensor:
    action = env.action_manager.action
    if action.shape[1] < 16:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(action[:, 12:16].square(), dim=1)


def wheel_speed_excess_l2(
    env, wheel_joint_names: tuple[str, ...], speed_limit: float = 12.0
) -> torch.Tensor:
    """Penalize measured wheel speed only above the deployable envelope."""
    robot = env.scene["robot"]
    cache_name = "_tandem_wheel_speed_excess_ids"
    joint_ids = getattr(env, cache_name, None)
    if joint_ids is None:
        joint_ids, _ = robot.find_joints(list(wheel_joint_names), preserve_order=True)
        setattr(env, cache_name, joint_ids)
    excess = (robot.data.joint_vel[:, joint_ids].abs() - float(speed_limit)).clamp_min(0.0)
    return torch.sum(excess.square(), dim=1)


def wheel_command_excess_normalized_l2(
    env, raw_action_limit: float = 2.0
) -> torch.Tensor:
    """Penalize learned wheel commands above a normalized deployable limit.

    The official wheel action scale is five, so the default raw limit of two
    corresponds to a 10 rad/s command.  Normalization keeps this term
    dimensionless and avoids a reward magnitude that depends quadratically on
    the chosen physical unit scale.
    """
    action = env.action_manager.action
    if action.shape[1] < 16:
        return torch.zeros(env.num_envs, device=env.device)
    limit = max(float(raw_action_limit), 1.0e-6)
    excess = (action[:, 12:16].abs() - limit).clamp_min(0.0) / limit
    return torch.mean(excess.square(), dim=1)


def support_allocation_l2(env) -> torch.Tensor:
    """Regularise the separate learned support-allocation head."""
    action = env.action_manager.action
    support = action[:, 12:16] if action.shape[1] == 16 else action[:, 16:20]
    return torch.sum(support.square(), dim=1)
