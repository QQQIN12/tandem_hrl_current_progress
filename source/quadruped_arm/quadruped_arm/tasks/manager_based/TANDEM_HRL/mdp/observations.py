"""Compact privileged observations shared by Task and Skill learning."""

from __future__ import annotations

import torch

from .geometry import navigation_error


LEG_JOINTS = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
WHEEL_JOINTS = (
    "FL_foot_wheel_joint", "FR_foot_wheel_joint",
    "RL_foot_wheel_joint", "RR_foot_wheel_joint",
)
OFFICIAL_B2W_WHEEL_JOINTS = (
    "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
)
FOOT_SENSORS = (
    "FL_foot_contact", "FR_foot_contact",
    "RL_foot_contact", "RR_foot_contact",
)


def _resolved_joint_ids(env) -> tuple[list[int], list[int]]:
    if not hasattr(env, "tandem_navigation_leg_ids"):
        robot = env.scene["robot"]
        leg_ids, _ = robot.find_joints(list(LEG_JOINTS), preserve_order=True)
        wheel_ids = []
        for wheel_names in (WHEEL_JOINTS, OFFICIAL_B2W_WHEEL_JOINTS):
            try:
                candidate_ids, _ = robot.find_joints(
                    list(wheel_names), preserve_order=True
                )
            except ValueError:
                continue
            if len(candidate_ids) == 4:
                wheel_ids = candidate_ids
                break
        if len(leg_ids) != 12 or len(wheel_ids) != 4:
            raise RuntimeError(
                "TANDEM observation requires 12 B2 leg and 4 B2-W wheel joints"
            )
        env.tandem_navigation_leg_ids = leg_ids
        env.tandem_navigation_wheel_ids = wheel_ids
    return env.tandem_navigation_leg_ids, env.tandem_navigation_wheel_ids


def contact_loads(env) -> torch.Tensor:
    """Return per-wheel contact-force magnitudes in FL, FR, RL, RR order."""

    loads = []
    for name in FOOT_SENSORS:
        sensor = env.scene[name]
        forces = sensor.data.force_matrix_w
        if forces is None:
            forces = sensor.data.net_forces_w
        magnitude = torch.linalg.vector_norm(
            forces.reshape(forces.shape[0], -1, 3), dim=-1
        ).amax(dim=1)
        loads.append(magnitude)
    return torch.stack(loads, dim=1)


def _contact_state(env) -> torch.Tensor:
    """Preserve binary contacts and add a small continuous load residual."""

    loads = contact_loads(env)
    mean_load = loads.mean(dim=1, keepdim=True).clamp_min(1.0)
    relative_load = (loads / mean_load).clamp(0.0, 2.0)
    contact = (loads > 1.0).float()
    return contact * (1.0 + 0.20 * (relative_load - 1.0))


def privileged_navigation_state(env) -> torch.Tensor:
    """State for the learned approach Skill without visual shortcuts."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _resolved_joint_ids(env)
    delta_b, distance, yaw_error = navigation_error(env)
    leg_pos = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_vel = 0.05 * robot.data.joint_vel[:, leg_ids]
    wheel_vel = 0.05 * robot.data.joint_vel[:, wheel_ids]
    # Keep the 67-D state contract used by existing locomotion checkpoints.
    # The new support head is observable through contact/WBC diagnostics and
    # is intentionally excluded from the recurrent action history here.
    last_action = env.action_manager.action[:, :16].clamp(-1.0, 1.0)
    diagnostics = getattr(env, "tandem_wbc_diagnostics", None)
    if diagnostics is None:
        executor_state = torch.zeros(env.num_envs, 7, device=env.device)
    else:
        executor_state = torch.cat(
            (
                0.01 * diagnostics.wheel_command,
                diagnostics.leg_correction_norm.unsqueeze(1),
                diagnostics.policy_leg_residual_norm.unsqueeze(1),
                diagnostics.support_position_error_norm.unsqueeze(1),
            ),
            dim=1,
        )
    return torch.cat(
        (
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            leg_pos,
            leg_vel,
            wheel_vel,
            last_action,
            executor_state,
            _contact_state(env),
            delta_b,
            distance.unsqueeze(1),
            torch.sin(yaw_error).unsqueeze(1),
            torch.cos(yaw_error).unsqueeze(1),
        ),
        dim=1,
    )


def privileged_locomotion_state(env) -> torch.Tensor:
    """State and requested body twist for the reusable learned Skill."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _resolved_joint_ids(env)
    leg_pos = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_vel = 0.05 * robot.data.joint_vel[:, leg_ids]
    wheel_vel = 0.05 * robot.data.joint_vel[:, wheel_ids]
    last_action = env.action_manager.action[:, :16].clamp(-1.0, 1.0)
    diagnostics = getattr(env, "tandem_wbc_diagnostics", None)
    if diagnostics is None:
        executor_state = torch.zeros(env.num_envs, 7, device=env.device)
    else:
        executor_state = torch.cat(
            (
                0.01 * diagnostics.wheel_command,
                diagnostics.leg_correction_norm.unsqueeze(1),
                diagnostics.policy_leg_residual_norm.unsqueeze(1),
                diagnostics.support_position_error_norm.unsqueeze(1),
            ),
            dim=1,
        )
    command = env.command_manager.get_command("locomotion")
    return torch.cat(
        (
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            leg_pos,
            leg_vel,
            wheel_vel,
            last_action,
            executor_state,
            _contact_state(env),
            command,
        ),
        dim=1,
    )


def canonical_yaw_locomotion_state(
    env,
    gait_cycle_s: float = 0.80,
    last_compact_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mirror negative-yaw states into one canonical learned-control frame.

    The action layer maps canonical PPO magnitudes back to the commanded yaw
    sign.  Canonical observations therefore make positive and negative turns
    share one policy instead of allowing two unrelated magnitude conventions.
    A phase clock and all four support-history channels give a feed-forward
    actor enough state to learn sustained alternating load transfer.
    """

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _resolved_joint_ids(env)
    command = env.command_manager.get_command("locomotion")
    yaw_sign = torch.where(command[:, 2] < 0.0, -1.0, 1.0)
    negative = command[:, 2] < 0.0

    def swap_leg_sides(values: torch.Tensor) -> torch.Tensor:
        # Leg order is FR, FL, RR, RL with three joints per leg.
        mirrored = values[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
        return torch.where(negative.unsqueeze(1), mirrored, values)

    def swap_wheel_sides(values: torch.Tensor) -> torch.Tensor:
        # Wheel/contact order is FL, FR, RL, RR.
        mirrored = values[:, [1, 0, 3, 2]]
        return torch.where(negative.unsqueeze(1), mirrored, values)

    root_lin = robot.data.root_lin_vel_b.clone()
    root_lin[:, 1] *= yaw_sign
    root_ang = robot.data.root_ang_vel_b.clone()
    root_ang[:, 0] *= yaw_sign
    root_ang[:, 2] *= yaw_sign
    gravity = robot.data.projected_gravity_b.clone()
    gravity[:, 1] *= yaw_sign

    leg_pos = swap_leg_sides(
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_vel = 0.05 * swap_leg_sides(robot.data.joint_vel[:, leg_ids])
    rolling_signs = robot.data.joint_vel.new_tensor((1.0, 1.0, -1.0, -1.0))
    wheel_vel = 0.05 * swap_wheel_sides(
        robot.data.joint_vel[:, wheel_ids] * rolling_signs.view(1, 4)
    )

    action = (
        last_compact_action
        if last_compact_action is not None
        else env.action_manager.action
    ).clamp(-1.0, 1.0)
    if action.shape[1] == 16:
        # Compact boundary is [12 leg, 4 support]; reconstruct the canonical
        # 20-channel history with zero wheel-policy slots for checkpoint/state
        # compatibility.  Actual wheel commands remain in executor_state.
        action = torch.cat(
            (
                action[:, :12],
                torch.zeros(env.num_envs, 4, device=env.device),
                action[:, 12:16],
            ),
            dim=1,
        )
    elif action.shape[1] < 20:
        action = torch.nn.functional.pad(action, (0, 20 - action.shape[1]))
    leg_action = swap_leg_sides(action[:, :12])
    wheel_action = swap_wheel_sides(action[:, 12:16])
    support_action = action[:, 16:20]
    action_state = torch.cat((leg_action, wheel_action, support_action), dim=1)

    diagnostics = getattr(env, "tandem_wbc_diagnostics", None)
    if diagnostics is None:
        executor_state = torch.zeros(env.num_envs, 7, device=env.device)
    else:
        wheel_command = swap_wheel_sides(0.01 * diagnostics.wheel_command)
        executor_state = torch.cat(
            (
                wheel_command,
                diagnostics.leg_correction_norm.unsqueeze(1),
                diagnostics.policy_leg_residual_norm.unsqueeze(1),
                diagnostics.support_position_error_norm.unsqueeze(1),
            ),
            dim=1,
        )
    contact_state = swap_wheel_sides(_contact_state(env))
    canonical_command = command.clone()
    canonical_command[:, 1] *= yaw_sign
    canonical_command[:, 2] = canonical_command[:, 2].abs()

    cycle = max(float(gait_cycle_s), 1.0e-3)
    phase = (
        env.episode_length_buf.to(dtype=root_lin.dtype)
        * float(env.step_dt)
        * (2.0 * torch.pi / cycle)
    )
    phase_state = torch.stack((torch.sin(phase), torch.cos(phase)), dim=1)
    return torch.cat(
        (
            root_lin,
            root_ang,
            gravity,
            leg_pos,
            leg_vel,
            wheel_vel,
            action_state,
            executor_state,
            contact_state,
            canonical_command,
            phase_state,
        ),
        dim=1,
    )


def upper_teacher_command_target(
    env,
    distance_scale: float = 0.35,
    heading_gain: float = 2.5,
    yaw_gain: float = 1.0,
    active_forward_floor: float = 0.0,
    stop_distance: float = 0.0,
) -> torch.Tensor:
    """Compute the analytic upper command target without writing an action."""

    delta_b, distance, yaw_error = navigation_error(env)
    bearing = torch.atan2(delta_b[:, 1], delta_b[:, 0])
    distance_gate = (distance / max(float(distance_scale), 1.0e-4)).clamp(
        0.0, 1.0
    )
    forward_alignment = torch.cos(bearing).clamp(0.0, 1.0)
    target_vx = distance_gate * forward_alignment
    if active_forward_floor > 0.0:
        moving = distance > float(stop_distance)
        target_vx = torch.where(
            moving & (target_vx > 1.0e-4),
            target_vx.clamp_min(float(active_forward_floor)),
            torch.zeros_like(target_vx),
        )
    target_wz = (
        float(heading_gain) * bearing + float(yaw_gain) * yaw_error
    ).clamp(-1.0, 1.0)
    return torch.stack((target_vx, target_wz), dim=1)


def privileged_upper_navigation_state(env) -> torch.Tensor:
    """Upper-HRL state with explicit command ownership.

    The lower executor is frozen and contributes no policy action dimensions,
    so the upper policy observes its own two normalized command actions and
    the command packet actually consumed by BASE_V2.  This avoids reusing the
    legacy 16-channel lower-policy history for the upper task.
    """

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _resolved_joint_ids(env)
    delta_b, distance, yaw_error = navigation_error(env)
    leg_pos = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_vel = 0.05 * robot.data.joint_vel[:, leg_ids]
    wheel_vel = 0.05 * robot.data.joint_vel[:, wheel_ids]
    action = getattr(env.action_manager, "action", None)
    if not torch.is_tensor(action) or action.shape[1] < 2:
        upper_action = torch.zeros(env.num_envs, 2, device=env.device)
    else:
        upper_action = action[:, :2].clamp(-1.0, 1.0)

    diagnostics = getattr(env, "tandem_wbc_diagnostics", None)
    if diagnostics is None:
        executor_state = torch.zeros(env.num_envs, 7, device=env.device)
    else:
        executor_state = torch.cat(
            (
                0.01 * diagnostics.wheel_command,
                diagnostics.leg_correction_norm.unsqueeze(1),
                diagnostics.policy_leg_residual_norm.unsqueeze(1),
                diagnostics.support_position_error_norm.unsqueeze(1),
            ),
            dim=1,
        )
    command = env.command_manager.get_command("locomotion")
    return torch.cat(
        (
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            leg_pos,
            leg_vel,
            wheel_vel,
            upper_action,
            executor_state,
            _contact_state(env),
            command,
            delta_b,
            distance.unsqueeze(1),
            torch.sin(yaw_error).unsqueeze(1),
            torch.cos(yaw_error).unsqueeze(1),
        ),
        dim=1,
    )


def privileged_upper_teacher_critic_state(env) -> torch.Tensor:
    """Asymmetric critic state: deployable upper state plus teacher target.

    The actor never receives this group.  The target is a value/credit hint
    only; it does not write the command action or lower executor buffers.
    """

    student_state = privileged_upper_navigation_state(env)
    teacher_target = upper_teacher_command_target(env)
    return torch.cat((student_state, teacher_target), dim=1)


def learned_hierarchy_navigation_state(env) -> torch.Tensor:
    """Navigation state plus the learned semi-Markov option memory."""

    state = privileged_upper_navigation_state(env)
    task_id = getattr(env, "tandem_hrl_task_id", None)
    skill_id = getattr(env, "tandem_hrl_skill_id", None)
    if task_id is None or skill_id is None:
        hierarchy = torch.zeros(env.num_envs, 12, device=env.device)
    else:
        task_one_hot = torch.nn.functional.one_hot(task_id, num_classes=4).float()
        skill_one_hot = torch.nn.functional.one_hot(skill_id, num_classes=6).float()
        task_dwell = env.tandem_hrl_task_dwell.float().clamp_max(100.0) / 100.0
        skill_dwell = env.tandem_hrl_skill_dwell.float().clamp_max(50.0) / 50.0
        hierarchy = torch.cat(
            (task_one_hot, skill_one_hot, task_dwell.unsqueeze(1), skill_dwell.unsqueeze(1)),
            dim=1,
        )
    return torch.cat((state, hierarchy), dim=1)
