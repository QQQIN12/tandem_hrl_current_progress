"""ATEC-style observation and fixed-action terms for learned locomotion Skills."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import MISSING

import torch
import torch.nn.functional as F
from torch import nn
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .geometry import yaw_from_quaternion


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
ARM_JOINTS = (
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "joint7", "joint8",
)


def _joint_ids(env) -> tuple[list[int], list[int]]:
    if not hasattr(env, "tandem_atec_leg_ids"):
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
            raise RuntimeError("ATEC-style Skill requires 12 leg and 4 wheel joints")
        env.tandem_atec_leg_ids = leg_ids
        env.tandem_atec_wheel_ids = wheel_ids
    return env.tandem_atec_leg_ids, env.tandem_atec_wheel_ids


def atec_pure_leg_policy_state(env) -> torch.Tensor:
    """45-D deployable state with an explicit, transferable slice contract."""

    robot = env.scene["robot"]
    leg_ids, _ = _joint_ids(env)
    command = env.command_manager.get_command("locomotion")
    leg_position = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_velocity = 0.05 * robot.data.joint_vel[:, leg_ids]
    # Match the public ATEC/RSL-RL contract: the previous action is the actual
    # policy coordinate, not an additional [-1, 1] projection.
    previous_leg_action = env.action_manager.action[:, :12]
    state = torch.cat(
        (
            0.25 * robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            leg_position,
            leg_velocity,
            previous_leg_action,
        ),
        dim=1,
    )
    if state.shape[1] != 45:
        raise RuntimeError(f"PureLegSkill observation must be 45-D, got {state.shape[1]}")
    return state


def atec_pure_leg_route_policy_state(env) -> torch.Tensor:
    """47-D public leg state with observable periodic route-yaw error."""

    yaw = yaw_from_quaternion(env.scene["robot"].data.root_quat_w)
    route_heading = torch.stack((torch.sin(yaw), torch.cos(yaw) - 1.0), dim=1)
    state = torch.cat((atec_pure_leg_policy_state(env), route_heading), dim=1)
    if state.shape[1] != 47:
        raise RuntimeError(
            f"Route-aware PureLegSkill observation must be 47-D, got {state.shape[1]}"
        )
    return state


def atec_wheel_leg_policy_state(env) -> torch.Tensor:
    """53-D wheel-leg state matching the ATEC 45-to-53 transfer layout."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _joint_ids(env)
    command = env.command_manager.get_command("locomotion")
    leg_position = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_velocity = 0.05 * robot.data.joint_vel[:, leg_ids]
    wheel_velocity = 0.05 * robot.data.joint_vel[:, wheel_ids]
    previous_action = env.action_manager.action[:, :16]
    state = torch.cat(
        (
            0.25 * robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            leg_position,
            leg_velocity,
            wheel_velocity,
            previous_action[:, :12],
            previous_action[:, 12:16],
        ),
        dim=1,
    )
    if state.shape[1] != 53:
        raise RuntimeError(f"WheelLegSkill observation must be 53-D, got {state.shape[1]}")
    return state


def atec_wheel_leg_canonical_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
    canonicalize_negative_yaw: bool = True,
) -> torch.Tensor:
    """53-D state mirrored into the positive-yaw policy frame."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _joint_ids(env)
    command = env.command_manager.get_command("locomotion")
    negative = command[:, 2] < 0.0
    if not canonicalize_negative_yaw:
        negative = torch.zeros_like(negative)
    yaw_sign = torch.where(negative, -1.0, 1.0)

    def mirror_legs(values: torch.Tensor) -> torch.Tensor:
        signs = values.new_tensor((-1.0, 1.0, 1.0) * 4).view(1, -1)
        swapped = (
            values[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
            * signs
        )
        return torch.where(negative.unsqueeze(1), swapped, values)

    def mirror_wheels(values: torch.Tensor) -> torch.Tensor:
        swapped = values[:, [1, 0, 3, 2]]
        return torch.where(negative.unsqueeze(1), swapped, values)

    root_ang = robot.data.root_ang_vel_b.clone()
    root_ang[:, 0] *= yaw_sign
    root_ang[:, 2] *= yaw_sign
    gravity = robot.data.projected_gravity_b.clone()
    gravity[:, 1] *= yaw_sign
    canonical_command = command.clone()
    canonical_command[:, 1] *= yaw_sign
    canonical_command[:, 2] = torch.where(
        negative, canonical_command[:, 2].abs(), canonical_command[:, 2]
    )
    leg_position = mirror_legs(
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_velocity = 0.05 * mirror_legs(robot.data.joint_vel[:, leg_ids])
    wheel_velocity = 0.05 * mirror_wheels(robot.data.joint_vel[:, wheel_ids])
    # The manager's action tensor is the actor's canonical action, before the
    # action terms mirror it into physical joint coordinates.
    previous_action = (
        env.action_manager.action[:, :16]
        if previous_action is None
        else previous_action
    )
    state = torch.cat(
        (
            0.25 * root_ang,
            gravity,
            canonical_command,
            leg_position,
            leg_velocity,
            wheel_velocity,
            previous_action[:, :12],
            previous_action[:, 12:16],
        ),
        dim=1,
    )
    if state.shape[1] != 53:
        raise RuntimeError(
            f"Canonical WheelLegSkill observation must be 53-D, got {state.shape[1]}"
        )
    return state


def atec_wheel_leg_feedback_policy_state(env) -> torch.Tensor:
    """56-D canonical actor state with measured body linear velocity.

    The first 53 columns preserve the accepted direct-policy contract.  The
    final three close the velocity-control loop while allowing an exact
    zero-column warm start from a 53-D checkpoint.
    """

    robot = env.scene["robot"]
    command = env.command_manager.get_command("locomotion")
    yaw_sign = torch.where(command[:, 2] < 0.0, -1.0, 1.0)
    root_lin = robot.data.root_lin_vel_b.clone()
    root_lin[:, 1] *= yaw_sign
    state = torch.cat(
        (atec_wheel_leg_canonical_policy_state(env), root_lin), dim=1
    )
    if state.shape[1] != 56:
        raise RuntimeError(
            f"Feedback WheelLegSkill observation must be 56-D, got {state.shape[1]}"
        )
    return state


def atec_wheel_teacher_policy_state(env) -> torch.Tensor:
    """53-D state for a 4-D learned wheel teacher with fixed default legs."""

    robot = env.scene["robot"]
    leg_ids, wheel_ids = _joint_ids(env)
    command = env.command_manager.get_command("locomotion")
    leg_position = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    leg_velocity = 0.05 * robot.data.joint_vel[:, leg_ids]
    wheel_velocity = 0.05 * robot.data.joint_vel[:, wheel_ids]
    previous_wheel_action = env.action_manager.action[:, :4]
    zero_leg_action = torch.zeros(
        env.num_envs, 12, device=env.device, dtype=previous_wheel_action.dtype
    )
    state = torch.cat(
        (
            0.25 * robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            leg_position,
            leg_velocity,
            wheel_velocity,
            zero_leg_action,
            previous_wheel_action,
        ),
        dim=1,
    )
    if state.shape[1] != 53:
        raise RuntimeError(f"WheelTeacher observation must be 53-D, got {state.shape[1]}")
    return state


def atec_pure_leg_critic_state(env) -> torch.Tensor:
    """Asymmetric critic state; the actor remains deployable and teacher-free."""

    robot = env.scene["robot"]
    return torch.cat(
        (
            atec_pure_leg_policy_state(env),
            robot.data.root_lin_vel_b,
            robot.data.root_pos_w[:, 2:3],
        ),
        dim=1,
    )


def atec_pure_leg_route_critic_state(env) -> torch.Tensor:
    """Route-aware actor state plus asymmetric velocity and height."""

    robot = env.scene["robot"]
    return torch.cat(
        (
            atec_pure_leg_route_policy_state(env),
            robot.data.root_lin_vel_b,
            robot.data.root_pos_w[:, 2:3],
        ),
        dim=1,
    )


def atec_wheel_leg_critic_state(env) -> torch.Tensor:
    """Asymmetric wheel-leg critic state with true base velocity and height."""

    robot = env.scene["robot"]
    return torch.cat(
        (
            atec_wheel_leg_policy_state(env),
            robot.data.root_lin_vel_b,
            robot.data.root_pos_w[:, 2:3],
        ),
        dim=1,
    )


def atec_wheel_leg_canonical_critic_state(env) -> torch.Tensor:
    """57-D critic state in the same canonical yaw frame as the actor."""

    robot = env.scene["robot"]
    command = env.command_manager.get_command("locomotion")
    yaw_sign = torch.where(command[:, 2] < 0.0, -1.0, 1.0)
    root_lin = robot.data.root_lin_vel_b.clone()
    root_lin[:, 1] *= yaw_sign
    return torch.cat(
        (
            atec_wheel_leg_canonical_policy_state(env),
            root_lin,
            robot.data.root_pos_w[:, 2:3],
        ),
        dim=1,
    )


def atec_wheel_leg_rough_critic_state(
    env,
    height_feature_dim: int = 32,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """Terrain-invariant privileged critic for the deployable 53-D actor.

    The actor contract stays identical to the public B2W policy.  Only the
    critic receives a compressed ray scan and true body velocity.  In
    particular, do not append ``root_pos_w.z``: generated terrain tiles have
    different world origins, so world Z is not a local base-height feature.
    """

    robot = env.scene["robot"]
    command = env.command_manager.get_command("locomotion")
    yaw_sign = torch.where(command[:, 2] < 0.0, -1.0, 1.0)
    root_lin = robot.data.root_lin_vel_b.clone()
    root_lin[:, 1] *= yaw_sign

    sensor = env.scene["height_scanner"]
    hits_z = sensor.data.ray_hits_w[..., 2].reshape(env.num_envs, -1)
    local_clearance = robot.data.root_pos_w[:, 2:3] - hits_z
    local_clearance = torch.nan_to_num(
        local_clearance, nan=0.0, posinf=2.0, neginf=-1.0
    ).clamp(-1.0, 2.0)
    terrain_features = F.adaptive_avg_pool1d(
        local_clearance.unsqueeze(1), int(height_feature_dim)
    ).squeeze(1)
    return torch.cat(
        (
            atec_wheel_leg_canonical_policy_state(
                env, previous_action=previous_action
            ),
            root_lin,
            terrain_features,
        ),
        dim=1,
    )


def atec_wheel_leg_terrain_policy_state(
    env,
    height_feature_dim: int = 32,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """88-D deployable terrain-aware locomotion state.

    Reuse the established canonical 53-D contract, measured body velocity,
    and the same compressed height scan already validated by the asymmetric
    critic.  No privileged simulator-only label or terrain ID is included.
    """

    state = atec_wheel_leg_rough_critic_state(
        env,
        height_feature_dim=height_feature_dim,
        previous_action=previous_action,
    )
    expected = 56 + int(height_feature_dim)
    if state.shape[1] != expected:
        raise RuntimeError(
            f"Terrain-aware WheelLegSkill observation must be {expected}-D, "
            f"got {state.shape[1]}"
        )
    return state


def atec_wheel_leg_full_terrain_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """243-D deployable state with the complete 17x11 height scan.

    The compressed 88-D variant is useful for a light high-level selector,
    but stair-edge contact is a low-level control problem.  Preserve every
    ray used by the public Isaac Lab scanner instead of averaging six nearby
    samples into one feature.
    """

    state = atec_wheel_leg_rough_critic_state(
        env,
        height_feature_dim=187,
        previous_action=previous_action,
    )
    if state.shape[1] != 243:
        raise RuntimeError(
            "Full-terrain WheelLegSkill observation must be 243-D, "
            f"got {state.shape[1]}"
        )
    return state


MJLAB_B2W_SOURCE_LEG_JOINTS = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
MJLAB_B2W_SOURCE_WHEEL_JOINTS = (
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
)
MJLAB_B2W_SOURCE_INTERLEAVED_JOINTS = tuple(
    joint
    for leg, wheel in zip(
        ("FL", "FR", "RL", "RR"),
        MJLAB_B2W_SOURCE_WHEEL_JOINTS,
        strict=True,
    )
    for joint in (
        f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint", wheel
    )
)
MJLAB_B2W_MANAGER_TO_SOURCE_ACTION = (
    3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14
)


def atec_mjlab_b2w_stairs_policy_state(
    env,
    apply_source_noise: bool = False,
) -> torch.Tensor:
    """Exact 242-D actor ABI of unitree_rl_mjlab's B2-W stair PPO.

    The only translation is from the official ATEC B2-W manager joint/action
    order to the source MuJoCo order.  Observation scales, phase, full 17x11
    scan ordering, and previous-action coordinates remain source-exact.
    """

    robot = env.scene["robot"]
    leg_ids, leg_names = robot.find_joints(
        list(MJLAB_B2W_SOURCE_LEG_JOINTS), preserve_order=True
    )
    joint_ids, joint_names = robot.find_joints(
        list(MJLAB_B2W_SOURCE_INTERLEAVED_JOINTS), preserve_order=True
    )
    if tuple(leg_names) != MJLAB_B2W_SOURCE_LEG_JOINTS:
        raise RuntimeError(f"mjlab B2-W leg order mismatch: {leg_names}")
    if tuple(joint_names) != MJLAB_B2W_SOURCE_INTERLEAVED_JOINTS:
        raise RuntimeError(f"mjlab B2-W joint order mismatch: {joint_names}")

    command = env.command_manager.get_command("locomotion")
    phase_scalar = (
        (env.episode_length_buf.float() * float(env.step_dt)) % 0.6
    ) / 0.6
    phase = torch.stack(
        (
            torch.sin(phase_scalar * 2.0 * torch.pi),
            torch.cos(phase_scalar * 2.0 * torch.pi),
        ),
        dim=1,
    )
    phase[torch.linalg.vector_norm(command, dim=1) < 0.1] = 0.0
    joint_position = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    joint_velocity = robot.data.joint_vel[:, joint_ids]
    previous_manager_action = env.action_manager.action[:, :16]
    previous_source_action = previous_manager_action[
        :, MJLAB_B2W_MANAGER_TO_SOURCE_ACTION
    ]
    hits_z = env.scene["height_scanner"].data.ray_hits_w[..., 2].reshape(
        env.num_envs, -1
    )
    # Diagnostic-only frame adapter.  The public MJCF is spawned at z=0.58 m
    # while the official ATEC USD needs z=0.78 m for the same wheel-ground
    # contact pose.  Keep the production default at zero until an A/B rollout
    # demonstrates that this 0.20 m model-frame difference belongs in the
    # source observation ABI.
    configured_height_offset = os.environ.get(
        "TANDEM_MJLAB_HEIGHT_SCAN_FRAME_OFFSET_M"
    )
    height_frame_offset = float(
        configured_height_offset
        if configured_height_offset is not None
        else getattr(env.cfg, "tandem_mjlab_height_scan_frame_offset_m", 0.0)
    )
    height_scan = (
        robot.data.root_pos_w[:, 2:3] - hits_z - height_frame_offset
    )
    height_scan = torch.nan_to_num(
        height_scan, nan=5.0, posinf=5.0, neginf=5.0
    )
    state = torch.cat(
        (
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            phase,
            joint_position,
            joint_velocity,
            previous_source_action,
            0.2 * height_scan,
        ),
        dim=1,
    )
    if state.shape[1] != 242:
        raise RuntimeError(f"mjlab B2-W stair actor requires 242-D, got {state.shape}")
    if apply_source_noise and getattr(env.cfg, "tandem_mjlab_source_noise", False):
        noise = torch.zeros_like(state)
        noise[:, 0:3].uniform_(-0.2, 0.2)
        noise[:, 3:6].uniform_(-0.05, 0.05)
        noise[:, 11:23].uniform_(-0.01, 0.01)
        noise[:, 23:39].uniform_(-1.5, 1.5)
        # Source height noise is applied before the observation term scale 1/5.
        noise[:, 55:242].uniform_(-0.02, 0.02)
        state = state + noise
    return state


def mjlab_b2w_track_linear_velocity(
    env, command_name: str = "locomotion", std: float = 0.5
) -> torch.Tensor:
    """Exact mjlab linear tracking kernel, including vertical velocity."""

    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_lin_vel_b
    error = (command[:, :2] - actual[:, :2]).square().sum(dim=1)
    error = error + actual[:, 2].square()
    return torch.exp(-error / float(std) ** 2)


def mjlab_b2w_track_angular_velocity(
    env, command_name: str = "locomotion", std: float = 2.0**-0.5
) -> torch.Tensor:
    """Exact mjlab angular tracking kernel, including roll/pitch rates."""

    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_ang_vel_b
    error = (command[:, 2] - actual[:, 2]).square()
    error = error + actual[:, :2].square().sum(dim=1)
    return torch.exp(-error / float(std) ** 2)


def mjlab_b2w_body_orientation_l2(env) -> torch.Tensor:
    return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=1)


def mjlab_b2w_body_ang_vel_xy_l2(env) -> torch.Tensor:
    return env.scene["robot"].data.root_ang_vel_b[:, :2].square().sum(dim=1)


def mjlab_b2w_variable_posture(
    env,
    command_name: str = "locomotion",
    walking_threshold: float = 0.1,
    running_threshold: float = 1.5,
) -> torch.Tensor:
    """Source B2-W speed-dependent positive posture reward."""

    robot = env.scene["robot"]
    joint_ids, joint_names = robot.find_joints(
        list(MJLAB_B2W_SOURCE_LEG_JOINTS), preserve_order=True
    )
    if tuple(joint_names) != MJLAB_B2W_SOURCE_LEG_JOINTS:
        raise RuntimeError(f"mjlab posture joint order mismatch: {joint_names}")
    command = env.command_manager.get_command(command_name)
    speed = torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()
    standing_std = robot.data.joint_pos.new_tensor((0.05, 0.10, 0.15) * 4)
    walking_std = robot.data.joint_pos.new_tensor((0.10, 0.20, 0.25) * 4)
    running_std = robot.data.joint_pos.new_tensor((0.15, 0.30, 0.40) * 4)
    std = torch.where(
        (speed < float(walking_threshold)).unsqueeze(1),
        standing_std.unsqueeze(0),
        torch.where(
            (speed < float(running_threshold)).unsqueeze(1),
            walking_std.unsqueeze(0),
            running_std.unsqueeze(0),
        ),
    )
    error = (
        robot.data.joint_pos[:, joint_ids]
        - robot.data.default_joint_pos[:, joint_ids]
    )
    return torch.exp(-torch.mean(error.square() / std.square(), dim=1))


def atec_wheel_leg_himloco_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """HIMLoco-compatible 57-D wheel-leg proprioceptive frame.

    Layout follows HIMLoco-for-Go2W: angular velocity, projected gravity,
    command, 16 joint-position errors (wheel positions are zero), 16 joint
    velocities, and the previous 16-D action.  History stacking is configured
    by the observation group, not hidden inside this function.
    """

    robot = env.scene["robot"]
    source_joint_names = (
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_foot_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FR_foot_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RL_foot_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_foot_joint",
    )
    source_ids, _ = robot.find_joints(list(source_joint_names), preserve_order=True)
    if len(source_ids) != 16:
        raise RuntimeError("HIMLoco source ordering requires all 16 B2-W joints")
    command = env.command_manager.get_command("locomotion")
    if previous_action is None:
        previous_action = env.action_manager.action
    if previous_action.shape[1] < 16:
        previous_action = F.pad(previous_action, (0, 16 - previous_action.shape[1]))
    joint_error = (
        robot.data.joint_pos[:, source_ids]
        - robot.data.default_joint_pos[:, source_ids]
    )
    # Continuous wheel angle has no meaningful default error in the source.
    joint_error = joint_error.clone()
    joint_error[:, (3, 7, 11, 15)] = 0.0
    joint_velocity = robot.data.joint_vel[:, source_ids]
    # Environment actions use FR/FL/RR/RL legs then FR/FL/RR/RL wheels.
    # Upstream HIMLoco observations use FL/FR/RL/RR with each wheel interleaved.
    manager_to_source = (3, 4, 5, 13, 0, 1, 2, 12, 9, 10, 11, 15, 6, 7, 8, 14)
    previous_action = previous_action[:, manager_to_source]
    state = torch.cat(
        (
            0.25 * robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            joint_error,
            0.05 * joint_velocity,
            previous_action[:, :16],
        ),
        dim=1,
    )
    if state.shape[1] != 57:
        raise RuntimeError(
            f"HIMLoco B2-W policy frame must be 57-D, got {state.shape[1]}"
        )
    if getattr(env.cfg, "tandem_himloco_source_noise", False):
        step = int(getattr(env, "common_step_counter", -1))
        if getattr(env, "_tandem_him_frame_noise_step", None) != step:
            noise = torch.zeros_like(state)
            noise[:, 0:3].uniform_(-0.05, 0.05)
            noise[:, 3:6].uniform_(-0.05, 0.05)
            noise[:, 9:25].uniform_(-0.01, 0.01)
            noise[:, 25:41].uniform_(-0.075, 0.075)
            env._tandem_him_frame_noise = noise
            env._tandem_him_frame_noise_step = step
        state = state + env._tandem_him_frame_noise
    return state


def atec_wheel_leg_himloco_critic_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """262-D asymmetric critic state from the active HIMLoco Go2W task."""

    robot = env.scene["robot"]
    frame = atec_wheel_leg_himloco_policy_state(
        env, previous_action=previous_action
    )
    height_sensor = env.scene["height_scanner"]
    hits_z = height_sensor.data.ray_hits_w[..., 2].reshape(env.num_envs, -1)
    heights = (
        robot.data.root_pos_w[:, 2:3] - 0.5 - hits_z
    ).clamp(-1.0, 1.0) * 5.0
    heights = torch.nan_to_num(heights, nan=0.0, posinf=5.0, neginf=-5.0)
    if getattr(env.cfg, "tandem_himloco_source_noise", False):
        step = int(getattr(env, "common_step_counter", -1))
        if getattr(env, "_tandem_him_height_noise_step", None) != step:
            env._tandem_him_height_noise = torch.empty_like(heights).uniform_(
                -0.5, 0.5
            )
            env._tandem_him_height_noise_step = step
        heights = heights + env._tandem_him_height_noise
    if heights.shape[1] != 187:
        raise RuntimeError(
            f"HIMLoco critic requires a 17x11 height scan, got {heights.shape[1]} rays"
        )
    contact_sensor = env.scene["contact_forces"]
    body_names = list(getattr(contact_sensor, "body_names", ()))
    foot_names = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    if not all(name in body_names for name in foot_names):
        legacy_names = (
            "FL_foot_wheel", "FR_foot_wheel", "RL_foot_wheel", "RR_foot_wheel"
        )
        if not all(name in body_names for name in legacy_names):
            raise RuntimeError(
                "HIMLoco critic cannot resolve four wheel-foot contact bodies"
            )
        foot_names = legacy_names
    foot_ids = [body_names.index(name) for name in foot_names]
    foot_forces = contact_sensor.data.net_forces_w[:, foot_ids, :].reshape(
        env.num_envs, 12
    )
    # Upstream contact_force_range=[0, 50] is normalized to [-1, 1].
    foot_forces = (foot_forces - 25.0) * 0.04
    # Isaac Lab's event manager does not retain the applied disturbance as an
    # observation tensor.  Preserve the upstream three-channel ABI with zeros;
    # this is an explicit version adapter, not an unobserved actor input.
    disturbance = torch.zeros(env.num_envs, 3, device=robot.device)
    state = torch.cat(
        (
            frame,
            2.0 * robot.data.root_lin_vel_b,
            disturbance,
            heights,
            foot_forces,
        ),
        dim=1,
    )
    if state.shape[1] != 262:
        raise RuntimeError(
            f"HIMLoco B2-W critic state must be 262-D, got {state.shape[1]}"
        )
    return state


def atec_wheel_leg_perceptive_himloco_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """244-D deployable perceptive frame: HIMLoco proprio plus 17x11 scan.

    The first 57 values preserve the exact HIMLoco/B2-W actor ABI.  The
    remaining 187 values reuse the same normalized height scan already exposed
    to the asymmetric critic.  Observation history is applied by the manager,
    so a policy can retain the mature temporal estimator while observing stair
    edges and drops instead of inferring them from contact alone.
    """

    frame = atec_wheel_leg_himloco_policy_state(
        env, previous_action=previous_action
    )
    critic = atec_wheel_leg_himloco_critic_state(
        env, previous_action=previous_action
    )
    # critic = frame57 + root velocity3 + disturbance3 + heights187 + contacts12
    heights = critic[:, 63:250]
    state = torch.cat((frame, heights), dim=1)
    if state.shape[1] != 244:
        raise RuntimeError(
            f"Perceptive HIMLoco policy frame must be 244-D, got {state.shape[1]}"
        )
    return state


def himloco_hip_default_l2(env, asset_cfg) -> torch.Tensor:
    """Exact HIMLoco hip-default squared error on the four B2-W hips."""

    robot = env.scene[asset_cfg.name]
    error = (
        robot.data.joint_pos[:, asset_cfg.joint_ids]
        - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.sum(torch.square(error), dim=1)


def himloco_tracking_lin_vel_exp(
    env, command_name: str, tracking_sigma: float
) -> torch.Tensor:
    """Exact source kernel using body-frame xy velocity and sigma as denominator."""

    robot = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    error = torch.sum(
        torch.square(command[:, :2] - robot.data.root_lin_vel_b[:, :2]), dim=1
    )
    return torch.exp(-error / tracking_sigma)


def himloco_tracking_ang_vel_exp(
    env, command_name: str, tracking_sigma: float
) -> torch.Tensor:
    """Exact source yaw-rate tracking kernel."""

    robot = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    error = torch.square(command[:, 2] - robot.data.root_ang_vel_b[:, 2])
    return torch.exp(-error / tracking_sigma)


def himloco_leg_deviation_by_command_l1(
    env,
    command_name: str,
    moving: bool,
    command_threshold: float,
    asset_cfg,
) -> torch.Tensor:
    """HIMLoco stand_still/run_still term, excluding continuous wheel angles."""

    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.sum(
        torch.abs(
            robot.data.joint_pos[:, asset_cfg.joint_ids]
            - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    is_moving = torch.norm(command[:, :2], dim=1) > command_threshold
    active = is_moving if moving else ~is_moving
    return error * active


def himloco_collision_count(
    env,
    threshold: float,
    sensor_cfg,
) -> torch.Tensor:
    """Count HIMLoco thigh/calf/base contacts above the source threshold."""

    sensor = env.scene[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.sum((torch.norm(forces, dim=-1) > threshold).float(), dim=1)


def himloco_feet_stumble(env, sensor_cfg) -> torch.Tensor:
    """Source vertical-surface test: horizontal foot force exceeds 3x vertical."""

    sensor = env.scene[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.any(
        torch.norm(forces[..., :2], dim=-1) > 3.0 * torch.abs(forces[..., 2]),
        dim=1,
    ).float()


def himloco_terrain_levels(env, env_ids) -> torch.Tensor:
    """Upstream terrain curriculum using the project's locomotion command name."""

    robot = env.scene["robot"]
    terrain = env.scene.terrain
    command = env.command_manager.get_command("locomotion")
    distance = torch.norm(
        robot.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
        dim=1,
    )
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < (
        torch.norm(command[env_ids, :2], dim=1)
        * env.max_episode_length_s
        * 0.5
    )
    move_down &= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def atec_wheel_leg_full_terrain_route_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """246-D full-scan state with observable route-frame alignment error.

    Height scans and body rates reveal local contact geometry but do not reveal
    accumulated world yaw or cross-track error on a symmetric stair.  Append a
    deployable route-frame lateral offset plus periodic heading error so PPO can
    learn closed-loop corridor correction instead of receiving an unobservable
    penalty.
    """

    robot = env.scene["robot"]
    local_y = robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    lateral = (local_y / 0.50).clamp(-2.0, 2.0).unsqueeze(1)
    yaw = yaw_from_quaternion(robot.data.root_quat_w)
    route_error = torch.stack((torch.sin(yaw), torch.cos(yaw) - 1.0), dim=1)
    state = torch.cat(
        (
            atec_wheel_leg_full_terrain_policy_state(
                env, previous_action=previous_action
            ),
            lateral,
            route_error,
        ),
        dim=1,
    )
    if state.shape[1] != 246:
        raise RuntimeError(
            "Full-terrain route WheelLegSkill observation must be 246-D, "
            f"got {state.shape[1]}"
        )
    return state


def atec_wheel_leg_full_terrain_command_canonical_route_policy_state(
    env,
    previous_action: torch.Tensor | None = None,
) -> torch.Tensor:
    """246-D route state fully reflected into the positive-command frame.

    The inherited 53-D proprioceptive state already canonicalizes negative
    yaw commands.  Complete that contract by reflecting the lateral scan and
    route-frame errors as well.  At zero or positive yaw command this function
    is exactly identical to the existing route246 observation.
    """

    state = atec_wheel_leg_full_terrain_route_policy_state(
        env, previous_action=previous_action
    )
    command = env.command_manager.get_command("locomotion")
    negative = command[:, 2] < 0.0
    if bool(negative.any()):
        canonical = state.clone()
        scan = canonical[:, 56:243].reshape(-1, 11, 17)
        canonical[:, 56:243] = torch.where(
            negative.view(-1, 1, 1), scan.flip(dims=(1,)), scan
        ).reshape(-1, 187)
        sign = torch.where(negative, -1.0, 1.0)
        canonical[:, 243] *= sign
        canonical[:, 244] *= sign
        state = canonical
    if state.shape[1] != 246:
        raise RuntimeError(
            "Command-canonical route WheelLegSkill observation must be 246-D, "
            f"got {state.shape[1]}"
        )
    return state


def atec_wheel_teacher_critic_state(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return torch.cat(
        (
            atec_wheel_teacher_policy_state(env),
            robot.data.root_lin_vel_b,
            robot.data.root_pos_w[:, 2:3],
        ),
        dim=1,
    )


def learned_wheel_teacher_match(
    env,
    wheel_action_start: int = 0,
    wheel_radius: float = 0.11,
    track_width: float = 0.4693,
    wheel_action_scale: float = 3.0,
    max_wheel_speed: float = 3.0,
    yaw_gain: float = 1.0,
    sigma: float = 0.20,
) -> torch.Tensor:
    """Reward a learned wheel policy for matching a training-only kinematic teacher."""

    command = env.command_manager.get_command("locomotion")
    vx = command[:, 0]
    # The articulated wheel-leg contact needs a calibrated differential
    # larger than ideal rigid differential-drive kinematics.  Straight-stage
    # callers retain the default gain of one; the learned omni teacher uses
    # the measured operational gain explicitly.
    wz = command[:, 2] * float(yaw_gain)
    left = (vx - 0.5 * float(track_width) * wz) / float(wheel_radius)
    right = (vx + 0.5 * float(track_width) * wz) / float(wheel_radius)
    physical_target = torch.stack((left, right, left, right), dim=1).clamp(
        -float(max_wheel_speed), float(max_wheel_speed)
    )
    normalized_target = physical_target / float(wheel_action_scale)
    start = int(wheel_action_start)
    wheel_action = env.action_manager.action[:, start : start + 4]
    if wheel_action.shape[1] != 4:
        raise RuntimeError("Wheel teacher reward requires four wheel action channels")
    error = torch.mean((wheel_action - normalized_target).square(), dim=1)
    return torch.exp(-error / max(float(sigma) ** 2, 1.0e-6))


class TANDEMFixedJointTargetAction(ActionTerm):
    """Zero-dimensional action term that holds joints at a fixed target."""

    cfg: "TANDEMFixedJointTargetActionCfg"

    def __init__(self, cfg: "TANDEMFixedJointTargetActionCfg", env) -> None:
        super().__init__(cfg, env)
        joint_ids, joint_names = self._asset.find_joints(
            cfg.joint_names, preserve_order=True
        )
        if len(joint_ids) != len(cfg.joint_names):
            raise RuntimeError(
                f"Fixed joint contract expected {cfg.joint_names}, got {joint_names}"
            )
        self._joint_ids = joint_ids
        self._raw_actions = torch.zeros(self.num_envs, 0, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        if cfg.control_mode == "position":
            self._target = self._asset.data.default_joint_pos[:, joint_ids].clone()
        elif cfg.control_mode == "velocity":
            self._target = torch.full(
                (self.num_envs, len(joint_ids)),
                float(cfg.velocity_target),
                device=self.device,
            )
        else:
            raise ValueError("control_mode must be 'position' or 'velocity'")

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
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Fixed joint action expects shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )

    def apply_actions(self) -> None:
        if self.cfg.control_mode == "position":
            self._asset.set_joint_position_target(
                self._target, joint_ids=self._joint_ids
            )
        else:
            self._asset.set_joint_velocity_target(
                self._target, joint_ids=self._joint_ids
            )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if self.cfg.control_mode == "position":
            if env_ids is None:
                ids = torch.arange(
                    self.num_envs, device=self.device, dtype=torch.long
                )
            else:
                ids = torch.as_tensor(
                    env_ids, device=self.device, dtype=torch.long
                )
            self._target[ids] = self._asset.data.default_joint_pos[
                ids
            ][:, self._joint_ids]


@configclass
class TANDEMFixedJointTargetActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = TANDEMFixedJointTargetAction
    joint_names: list[str] = MISSING  # type: ignore[assignment]
    control_mode: str = "position"
    velocity_target: float = 0.0


class TANDEMFrozenATECSkillBankAction(ActionTerm):
    """Route learned HRL skill IDs to independently frozen 16-D PPO actors."""

    cfg: "TANDEMFrozenATECSkillBankActionCfg"

    def __init__(self, cfg: "TANDEMFrozenATECSkillBankActionCfg", env) -> None:
        super().__init__(cfg, env)
        self._leg_ids, _ = self._asset.find_joints(
            cfg.leg_joint_names, preserve_order=True
        )
        self._wheel_ids, _ = self._asset.find_joints(
            cfg.wheel_joint_names, preserve_order=True
        )
        self._arm_ids, _ = self._asset.find_joints(
            cfg.arm_joint_names, preserve_order=True
        )
        if len(self._leg_ids) != 12 or len(self._wheel_ids) != 4:
            raise RuntimeError("ATEC skill bank requires 12 leg and 4 wheel joints")
        self._actors = {
            "forward": self._load_actor("forward", cfg.forward_checkpoint),
            "slope": self._load_actor("slope", cfg.slope_checkpoint),
            "stairs": self._load_actor("stairs", cfg.stairs_checkpoint),
            "left": self._load_actor("left", cfg.left_checkpoint),
            "right": self._load_actor("right", cfg.right_checkpoint),
        }
        if cfg.stairs_down_checkpoint:
            self._actors["stairs_down"] = self._load_actor(
                "stairs_down", cfg.stairs_down_checkpoint
            )
        if cfg.stop_checkpoint:
            self._actors["stop"] = self._load_actor("stop", cfg.stop_checkpoint)
        self._raw_actions = torch.zeros(self.num_envs, 0, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._last_policy_action = torch.zeros(
            self.num_envs, 16, device=self.device
        )
        self._last_applied_policy_action = torch.zeros_like(
            self._last_policy_action
        )
        # The public 53-D lower-policy contract uses ActionManager.action as
        # its previous-action term.  Isaac Lab stores the raw policy output
        # there before an individual action term applies its per-channel
        # clip.  Preserve that exact coordinate here; feeding the clipped
        # wheel action back to the actor is an ABI change and is a candidate
        # cause of the transferred actor's first-rough-boundary stall.
        # This history belongs to one frozen option and must never cross a
        # Skill boundary.
        self._previous_skill_id = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._leg_target = self._asset.data.default_joint_pos[
            :, self._leg_ids
        ].clone()
        self._wheel_target = torch.zeros(
            self.num_envs, 4, device=self.device
        )
        # Evaluation telemetry: commanded wheel velocity must be compared with
        # measured joint velocity.  A single measured peak cannot distinguish
        # an aggressive policy command from collision/airborne overspeed.
        env.tandem_hrl_wheel_velocity_target = self._wheel_target
        env.tandem_hrl_raw_skill_action_max = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_skill_action_clipped_fraction = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_right_turn_command_adapter_active = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_right_turn_policy_command = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        env.tandem_hrl_forward_command_adapter_active = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_forward_policy_command = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        env.tandem_hrl_left_turn_command_adapter_active = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_left_turn_policy_command = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self._arm_target = self._asset.data.default_joint_pos[
            :, self._arm_ids
        ].clone()
        # Preserve the historical telemetry name for the action actually
        # handed to the physical adapter, and expose the source-exact raw
        # previous-action coordinate separately.
        env.tandem_hrl_skill_bank_action = self._last_applied_policy_action
        env.tandem_hrl_skill_bank_raw_action = self._last_policy_action
        env.tandem_hrl_skill_switch_history_reset = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_heading_assist_blend = torch.zeros(
            self.num_envs, device=self.device
        )
        env.tandem_hrl_heading_assist_error = torch.zeros(
            self.num_envs, device=self.device
        )
        self._rough_stall_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        env.tandem_hrl_rough_stall_assist = torch.zeros(
            self.num_envs, device=self.device
        )

    def _load_actor(self, name: str, checkpoint: str) -> nn.Sequential:
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        state = payload.get("model_state_dict", payload)
        weights = sorted(
            (
                (int(key.split(".")[1]), value)
                for key, value in state.items()
                if key.startswith("actor.") and key.endswith(".weight")
            ),
            key=lambda item: item[0],
        )
        if (
            not weights
            or weights[0][1].shape[1] not in (45, 53, 88, 243, 246)
            or weights[-1][1].shape[0] not in (12, 16)
        ):
            raise RuntimeError(
                "Frozen ATEC actor must be 45-D -> 12-D or "
                f"53/88/243/246-D -> 16-D: {checkpoint}"
            )
        observation_dim = int(weights[0][1].shape[1])
        action_dim = int(weights[-1][1].shape[0])
        if (
            self.cfg.expected_observation_dim > 0
            and observation_dim != self.cfg.expected_observation_dim
        ):
            raise RuntimeError(
                f"Skill {name!r} violates {self.cfg.policy_contract!r}: expected "
                f"{self.cfg.expected_observation_dim}-D observation, got "
                f"{observation_dim}-D from {checkpoint}"
            )
        if (
            self.cfg.expected_action_dim > 0
            and action_dim != self.cfg.expected_action_dim
        ):
            raise RuntimeError(
                f"Skill {name!r} violates {self.cfg.policy_contract!r}: expected "
                f"{self.cfg.expected_action_dim}-D action, got {action_dim}-D "
                f"from {checkpoint}"
            )
        modules: list[nn.Module] = []
        for index, (_, weight) in enumerate(weights):
            modules.append(nn.Linear(weight.shape[1], weight.shape[0]))
            if index + 1 < len(weights):
                modules.append(nn.ELU())
        actor = nn.Sequential(*modules).to(self.device)
        actor_state = {
            key.removeprefix("actor."): value.to(self.device)
            for key, value in state.items()
            if key.startswith("actor.")
        }
        actor.load_state_dict(actor_state, strict=True)
        actor.tandem_observation_dim = int(weights[0][1].shape[1])
        actor.tandem_action_dim = int(weights[-1][1].shape[0])
        actor.eval()
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        return actor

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
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Skill-bank executor expects shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        skill_id = getattr(self._env, "tandem_hrl_skill_id", None)
        if not torch.is_tensor(skill_id):
            raise RuntimeError("Hierarchy skill ID is unavailable to skill bank")
        switched = skill_id != self._previous_skill_id
        self._last_policy_action[switched] = 0.0
        self._last_applied_policy_action[switched] = 0.0
        self._rough_stall_steps[switched] = 0
        self._previous_skill_id.copy_(skill_id)
        self._env.tandem_hrl_skill_switch_history_reset[:] = switched.float()
        wheel_leg_policy_observation = atec_wheel_leg_canonical_policy_state(
            self._env,
            previous_action=self._last_policy_action,
            canonicalize_negative_yaw=self.cfg.mirror_negative_yaw,
        )
        pure_leg_observation = torch.cat(
            (
                0.25 * self._asset.data.root_ang_vel_b,
                self._asset.data.projected_gravity_b,
                self._env.command_manager.get_command(self.cfg.command_name),
                self._asset.data.joint_pos[:, self._leg_ids]
                - self._asset.data.default_joint_pos[:, self._leg_ids],
                0.05 * self._asset.data.joint_vel[:, self._leg_ids],
                self._last_policy_action[:, :12],
            ),
            dim=1,
        )
        if pure_leg_observation.shape[1] != 45:
            raise RuntimeError(
                "Frozen pure-leg skill observation must be 45-D, got "
                f"{pure_leg_observation.shape[1]}"
            )
        needs_terrain = any(
            int(getattr(actor, "tandem_observation_dim", 53)) == 88
            for actor in self._actors.values()
        )
        needs_full_terrain = any(
            int(getattr(actor, "tandem_observation_dim", 53)) == 243
            for actor in self._actors.values()
        )
        needs_full_terrain_route = any(
            int(getattr(actor, "tandem_observation_dim", 53)) == 246
            for actor in self._actors.values()
        )
        terrain_observation = (
            atec_wheel_leg_terrain_policy_state(
                self._env, previous_action=self._last_policy_action
            )
            if needs_terrain
            else None
        )
        full_terrain_observation = (
            atec_wheel_leg_full_terrain_policy_state(
                self._env, previous_action=self._last_policy_action
            )
            if needs_full_terrain
            else None
        )
        full_terrain_route_observation = (
            atec_wheel_leg_full_terrain_route_policy_state(
                self._env, previous_action=self._last_policy_action
            )
            if needs_full_terrain_route
            else None
        )

        def actor_observation(actor: nn.Sequential) -> torch.Tensor:
            observation_dim = int(getattr(actor, "tandem_observation_dim", 53))
            if observation_dim == 45:
                return pure_leg_observation
            if observation_dim == 88:
                if terrain_observation is None:
                    raise RuntimeError("Terrain-aware actor observation unavailable")
                return terrain_observation
            if observation_dim == 243:
                if full_terrain_observation is None:
                    raise RuntimeError(
                        "Full-terrain actor observation unavailable"
                    )
                return full_terrain_observation
            if observation_dim == 246:
                if full_terrain_route_observation is None:
                    raise RuntimeError(
                        "Full-terrain route actor observation unavailable"
                    )
                return full_terrain_route_observation
            return wheel_leg_policy_observation

        def pad_actor_action(name: str, raw: torch.Tensor) -> torch.Tensor:
            if raw.shape[1] == 16:
                return raw
            if raw.shape[1] != 12:
                raise RuntimeError(
                    f"Frozen {name} actor returned unsupported shape {raw.shape}"
                )
            if name == "forward":
                wheel_target = float(self.cfg.forward_wheel_target_radps)
            elif name == "stairs":
                wheel_target = float(self.cfg.stairs_wheel_target_radps)
            else:
                wheel_target = 0.0
            wheel_value = wheel_target / max(float(self.cfg.wheel_scale), 1.0e-6)
            wheels = raw.new_full((self.num_envs, 4), wheel_value)
            return torch.cat((raw, wheels), dim=1)

        def contract_clip(
            raw: torch.Tensor, wheel_action_clip: float | None = None
        ) -> torch.Tensor:
            qualified_wheel_clip = (
                float(self.cfg.actor_wheel_action_clip)
                if wheel_action_clip is None
                else float(wheel_action_clip)
            )
            return torch.cat(
                (
                    raw[:, :12].clamp(
                        -float(self.cfg.actor_leg_action_clip),
                        float(self.cfg.actor_leg_action_clip),
                    ),
                    raw[:, 12:16].clamp(
                        -qualified_wheel_clip,
                        qualified_wheel_clip,
                    ),
                ),
                dim=1,
            )

        stop_actor_observation = None
        if "stop" in self._actors:
            stop_actor_observation = actor_observation(self._actors["stop"])
            if int(getattr(self._actors["stop"], "tandem_observation_dim", 0)) == 53:
                stop_actor_observation = stop_actor_observation.clone()
                stop_mask = skill_id == 0
                stop_actor_observation[:, 6:9] = torch.where(
                    stop_mask.unsqueeze(1),
                    torch.zeros_like(stop_actor_observation[:, 6:9]),
                    stop_actor_observation[:, 6:9],
                )

        right_actor_observation = actor_observation(self._actors["right"])
        external_command = self._env.command_manager.get_command(
            self.cfg.command_name
        )
        adapter_active = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        internal_right_command = external_command.clone()
        if self.cfg.right_turn_command_adapter_enabled:
            if self.cfg.mirror_negative_yaw:
                raise RuntimeError(
                    "RightTurnCommandAdapter requires a signed official actor; "
                    "mirror_negative_yaw must be False"
                )
            if int(getattr(self._actors["right"], "tandem_observation_dim", 0)) != 53:
                raise RuntimeError(
                    "RightTurnCommandAdapter is qualified only for the 53-D official actor"
                )
            adapter_active = (skill_id == 4) & (
                external_command[:, 2]
                <= -float(self.cfg.right_turn_adapter_min_abs_wz)
            )
            internal_right_command[:, 0] = torch.where(
                adapter_active,
                internal_right_command.new_full(
                    (self.num_envs,), float(self.cfg.right_turn_adapter_vx)
                ),
                internal_right_command[:, 0],
            )
            internal_right_command[:, 1] = torch.where(
                adapter_active,
                internal_right_command.new_full(
                    (self.num_envs,), float(self.cfg.right_turn_adapter_vy)
                ),
                internal_right_command[:, 1],
            )
            measured_wz = self._asset.data.root_ang_vel_b[:, 2]
            qualified_right_wz = (
                float(self.cfg.right_turn_adapter_wz)
                + float(self.cfg.right_turn_adapter_yaw_kp)
                * (external_command[:, 2] - measured_wz)
            ).clamp(
                -float(self.cfg.right_turn_adapter_wz_abs_max),
                float(self.cfg.right_turn_adapter_wz_abs_max),
            )
            internal_right_command[:, 2] = torch.where(
                adapter_active,
                qualified_right_wz,
                internal_right_command[:, 2],
            )
            right_actor_observation = right_actor_observation.clone()
            right_actor_observation[:, 6:9] = internal_right_command
        self._env.tandem_hrl_right_turn_command_adapter_active[:] = (
            adapter_active.float()
        )
        self._env.tandem_hrl_right_turn_policy_command[:] = (
            internal_right_command.detach()
        )

        forward_actor_observation = actor_observation(self._actors["forward"])
        forward_adapter_active = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        internal_forward_command = external_command.clone()
        if self.cfg.forward_command_adapter_enabled:
            if int(getattr(self._actors["forward"], "tandem_observation_dim", 0)) != 53:
                raise RuntimeError(
                    "ForwardCommandAdapter is qualified only for the 53-D official actor"
                )
            forward_adapter_active = (skill_id == 1) & (
                external_command[:, 0]
                >= float(self.cfg.forward_adapter_min_vx)
            )
            for command_index, adapter_value in enumerate(
                (
                    self.cfg.forward_adapter_vx,
                    self.cfg.forward_adapter_vy,
                    self.cfg.forward_adapter_wz,
                )
            ):
                internal_forward_command[:, command_index] = torch.where(
                    forward_adapter_active,
                    internal_forward_command.new_full(
                        (self.num_envs,), float(adapter_value)
                    ),
                    internal_forward_command[:, command_index],
                )
            forward_actor_observation = forward_actor_observation.clone()
            forward_actor_observation[:, 6:9] = internal_forward_command
        self._env.tandem_hrl_forward_command_adapter_active[:] = (
            forward_adapter_active.float()
        )
        self._env.tandem_hrl_forward_policy_command[:] = (
            internal_forward_command.detach()
        )

        left_actor_observation = actor_observation(self._actors["left"])
        left_adapter_active = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        internal_left_command = external_command.clone()
        if self.cfg.left_turn_command_adapter_enabled:
            if int(getattr(self._actors["left"], "tandem_observation_dim", 0)) != 53:
                raise RuntimeError(
                    "LeftTurnCommandAdapter is qualified only for the 53-D official actor"
                )
            left_adapter_active = (skill_id == 3) & (
                external_command[:, 2]
                >= float(self.cfg.left_turn_adapter_min_abs_wz)
            )
            measured_wz = self._asset.data.root_ang_vel_b[:, 2]
            qualified_left_wz = (
                float(self.cfg.left_turn_adapter_wz)
                + float(self.cfg.left_turn_adapter_yaw_kp)
                * (external_command[:, 2] - measured_wz)
            ).clamp(
                -float(self.cfg.left_turn_adapter_wz_abs_max),
                float(self.cfg.left_turn_adapter_wz_abs_max),
            )
            for command_index, adapter_value in enumerate(
                (
                    self.cfg.left_turn_adapter_vx,
                    self.cfg.left_turn_adapter_vy,
                    qualified_left_wz,
                )
            ):
                if isinstance(adapter_value, torch.Tensor):
                    qualified_value = adapter_value
                else:
                    qualified_value = internal_left_command.new_full(
                        (self.num_envs,), float(adapter_value)
                    )
                internal_left_command[:, command_index] = torch.where(
                    left_adapter_active,
                    qualified_value,
                    internal_left_command[:, command_index],
                )
            left_actor_observation = left_actor_observation.clone()
            left_actor_observation[:, 6:9] = internal_left_command
        self._env.tandem_hrl_left_turn_command_adapter_active[:] = (
            left_adapter_active.float()
        )
        self._env.tandem_hrl_left_turn_policy_command[:] = (
            internal_left_command.detach()
        )

        with torch.no_grad():
            if stop_actor_observation is None:
                stop_raw = torch.zeros(
                    self.num_envs, 16, device=self.device
                )
            else:
                stop_raw = pad_actor_action(
                    "stop", self._actors["stop"](stop_actor_observation)
                )
            forward_raw = pad_actor_action(
                "forward",
                self._actors["forward"](forward_actor_observation),
            )
            slope_raw = pad_actor_action(
                "slope", self._actors["slope"](actor_observation(self._actors["slope"]))
            )
            stairs_raw = pad_actor_action(
                "stairs", self._actors["stairs"](actor_observation(self._actors["stairs"]))
            )
            if "stairs_down" in self._actors:
                stairs_down_raw = pad_actor_action(
                    "stairs_down",
                    self._actors["stairs_down"](
                        actor_observation(self._actors["stairs_down"])
                    ),
                )
            else:
                stairs_down_raw = torch.zeros_like(stairs_raw)
            left_raw = pad_actor_action(
                "left", self._actors["left"](left_actor_observation)
            )
            right_raw = pad_actor_action(
                "right", self._actors["right"](right_actor_observation)
            )
            # Provisional low-speed Task-A safety envelope.  The reference
            # DirectWheelLeg runner used an unbounded Gaussian, but that lets
            # short-trained means request wheel speeds far above the 0.4 m/s
            # mission regime.  Newly trained bounded actors will replace this
            # compatibility clamp after passing frozen physical gates.
            if self.cfg.forward_action_transform == "bounded_tanh_1p6":
                forward = 1.6 * torch.tanh(forward_raw / 1.6)
            elif self.cfg.forward_action_transform == "safety_clip_1":
                forward = forward_raw.clamp(-1.0, 1.0)
            elif self.cfg.forward_action_transform == "per_channel_clip":
                forward = contract_clip(forward_raw)
            else:
                raise ValueError(
                    "forward_action_transform must be bounded_tanh_1p6, "
                    "safety_clip_1, or per_channel_clip"
                )
            slope = contract_clip(slope_raw)
            stairs = contract_clip(stairs_raw)
            stairs_down = contract_clip(stairs_down_raw)
            left = contract_clip(left_raw, self.cfg.turn_actor_wheel_action_clip)
            right = contract_clip(right_raw, self.cfg.turn_actor_wheel_action_clip)
            stop = contract_clip(stop_raw)
            if self.cfg.heading_assist_enabled:
                # Evaluate the accepted TurnLeft PPO actor inside its original
                # pure-yaw command envelope.  Sign symmetry is applied below.
                turn_observation = wheel_leg_policy_observation.clone()
                turn_observation[:, 6:9] = 0.0
                turn_observation[:, 8] = float(self.cfg.heading_assist_turn_wz)
                assist_turn = self._actors["left"](turn_observation).clamp(
                    -1.0, 1.0
                )
            else:
                assist_turn = left
        selected = torch.zeros_like(forward)
        selected = torch.where((skill_id == 0).unsqueeze(1), stop, selected)
        selected = torch.where(
            (skill_id == 1).unsqueeze(1),
            forward,
            selected,
        )
        selected = torch.where((skill_id == 2).unsqueeze(1), slope, selected)
        selected = torch.where((skill_id == 3).unsqueeze(1), left, selected)
        selected = torch.where((skill_id == 4).unsqueeze(1), right, selected)
        selected = torch.where((skill_id == 5).unsqueeze(1), stairs, selected)
        selected = torch.where((skill_id == 6).unsqueeze(1), stairs_down, selected)
        raw_selected = torch.zeros_like(forward_raw)
        raw_selected = torch.where(
            (skill_id == 0).unsqueeze(1), stop_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 1).unsqueeze(1), forward_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 2).unsqueeze(1), slope_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 3).unsqueeze(1), left_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 4).unsqueeze(1), right_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 5).unsqueeze(1), stairs_raw, raw_selected
        )
        raw_selected = torch.where(
            (skill_id == 6).unsqueeze(1), stairs_down_raw, raw_selected
        )
        self._env.tandem_hrl_raw_skill_action_max[:] = raw_selected.abs().amax(
            dim=1
        )
        self._env.tandem_hrl_skill_action_clipped_fraction[:] = (
            raw_selected.abs() > 1.0
        ).float().mean(dim=1)
        # RSL-RL's runner clips the policy output before ActionManager sees it.
        # The source 53-D observation therefore contains the globally clipped
        # previous action, while per-channel execution limits are applied only
        # afterwards by the individual action terms.
        self._last_policy_action[:] = raw_selected.clamp(
            -float(self.cfg.policy_action_clip),
            float(self.cfg.policy_action_clip),
        )
        self._last_applied_policy_action[:] = selected

        command = self._env.command_manager.get_command(self.cfg.command_name)
        negative = command[:, 2] < 0.0
        if not self.cfg.mirror_negative_yaw:
            negative = torch.zeros_like(negative)
        leg_signs = selected.new_tensor((-1.0, 1.0, 1.0) * 4).view(1, -1)
        mirrored_legs = selected[:, :12][
            :, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        ] * leg_signs
        mirrored_wheels = selected[:, 12:16][:, [1, 0, 3, 2]]
        physical_legs = torch.where(
            negative.unsqueeze(1), mirrored_legs, selected[:, :12]
        )
        physical_wheels = torch.where(
            negative.unsqueeze(1), mirrored_wheels, selected[:, 12:16]
        )
        rough_assist = torch.zeros(self.num_envs, device=self.device)
        if self.cfg.rough_stall_assist_enabled:
            traversal = (
                (skill_id == 1)
                | (skill_id == 2)
                | (skill_id == 5)
                | (skill_id == 6)
            )
            actual_vx = self._asset.data.root_lin_vel_b[:, 0]
            commanded = command[:, 0] > 0.20
            stalled = (
                traversal
                & commanded
                & (actual_vx < float(self.cfg.rough_stall_speed_threshold))
            )
            recovered = actual_vx > float(self.cfg.rough_stall_reset_speed)
            self._rough_stall_steps[:] = torch.where(
                stalled,
                self._rough_stall_steps + 1,
                torch.where(
                    recovered,
                    torch.zeros_like(self._rough_stall_steps),
                    self._rough_stall_steps,
                ),
            )
            ramp = max(int(self.cfg.rough_stall_ramp_steps), 1)
            rough_assist = (
                (
                    self._rough_stall_steps.float()
                    - float(self.cfg.rough_stall_grace_steps)
                )
                / float(ramp)
            ).clamp(0.0, 1.0)
            rough_assist = rough_assist * float(
                self.cfg.rough_stall_max_leg_blend
            )
            rough_assist = torch.where(
                traversal & commanded,
                rough_assist,
                torch.zeros_like(rough_assist),
            )

            stairs_legs = stairs[:, :12]
            stairs_wheels = stairs[:, 12:16]
            stairs_mirrored_legs = stairs_legs[
                :, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
            ] * leg_signs
            stairs_mirrored_wheels = stairs_wheels[:, [1, 0, 3, 2]]
            stairs_physical_legs = torch.where(
                negative.unsqueeze(1), stairs_mirrored_legs, stairs_legs
            )
            stairs_physical_wheels = torch.where(
                negative.unsqueeze(1), stairs_mirrored_wheels, stairs_wheels
            )
            mix = rough_assist.unsqueeze(1)
            physical_legs = torch.lerp(
                physical_legs, stairs_physical_legs, mix
            )
            # Preserve the selected rough wheel pattern and add only bounded
            # authority; blending to the stairs wheels was less reliable in
            # the fixed-transition diagnostic.
            wheel_gain = 1.0 + rough_assist.unsqueeze(1) * float(
                self.cfg.rough_stall_wheel_boost
            )
            physical_wheels = physical_wheels * wheel_gain
        self._env.tandem_hrl_rough_stall_assist[:] = rough_assist.detach()
        assist_blend = torch.zeros(self.num_envs, device=self.device)
        assist_error = torch.zeros_like(assist_blend)
        if self.cfg.heading_assist_enabled:
            yaw = yaw_from_quaternion(self._asset.data.root_quat_w)
            lateral = self._asset.data.root_pos_w[:, 1] - self._env.scene.env_origins[:, 1]
            target_yaw = (-float(self.cfg.heading_assist_cross_track_gain) * lateral).clamp(
                -float(self.cfg.heading_assist_max_target_yaw),
                float(self.cfg.heading_assist_max_target_yaw),
            )
            assist_error = torch.atan2(
                torch.sin(yaw - target_yaw), torch.cos(yaw - target_yaw)
            )
            error_span = max(
                float(self.cfg.heading_assist_full_error)
                - float(self.cfg.heading_assist_deadband),
                1.0e-6,
            )
            assist_blend = (
                (assist_error.abs() - float(self.cfg.heading_assist_deadband))
                / error_span
            ).clamp(0.0, 1.0) * float(self.cfg.heading_assist_max_blend)
            traversal = (
                (skill_id == 1)
                | (skill_id == 2)
                | (skill_id == 5)
                | (skill_id == 6)
            )
            assist_blend = torch.where(traversal, assist_blend, torch.zeros_like(assist_blend))

            assist_right = assist_error > 0.0
            assist_leg_signs = assist_turn.new_tensor((-1.0, 1.0, 1.0) * 4).view(1, -1)
            assist_mirrored_legs = assist_turn[:, :12][
                :, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
            ] * assist_leg_signs
            assist_mirrored_wheels = assist_turn[:, 12:16][:, [1, 0, 3, 2]]
            assist_physical_legs = torch.where(
                assist_right.unsqueeze(1), assist_mirrored_legs, assist_turn[:, :12]
            )
            assist_physical_wheels = torch.where(
                assist_right.unsqueeze(1), assist_mirrored_wheels, assist_turn[:, 12:16]
            )
            mix = assist_blend.unsqueeze(1)
            physical_legs = torch.lerp(physical_legs, assist_physical_legs, mix)
            physical_wheels = torch.lerp(physical_wheels, assist_physical_wheels, mix)
        self._env.tandem_hrl_heading_assist_blend[:] = assist_blend.detach()
        self._env.tandem_hrl_heading_assist_error[:] = assist_error.detach()
        leg_scale = selected.new_tensor((0.125, 0.25, 0.25) * 4).view(1, -1)
        self._leg_target[:] = (
            self._asset.data.default_joint_pos[:, self._leg_ids]
            + physical_legs * leg_scale
        )
        self._wheel_target[:] = (
            physical_wheels * float(self.cfg.wheel_scale)
        ).clamp(
            -float(self.cfg.max_wheel_target_radps),
            float(self.cfg.max_wheel_target_radps),
        )

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._leg_target, joint_ids=self._leg_ids)
        self._asset.set_joint_velocity_target(self._wheel_target, joint_ids=self._wheel_ids)
        self._asset.set_joint_position_target(self._arm_target, joint_ids=self._arm_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = (
            torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        self._last_policy_action[ids] = 0.0
        self._last_applied_policy_action[ids] = 0.0
        self._previous_skill_id[ids] = 0
        self._leg_target[ids] = self._asset.data.default_joint_pos[ids][:, self._leg_ids]
        self._wheel_target[ids] = 0.0
        self._arm_target[ids] = self._asset.data.default_joint_pos[ids][:, self._arm_ids]
        self._env.tandem_hrl_heading_assist_blend[ids] = 0.0
        self._env.tandem_hrl_heading_assist_error[ids] = 0.0
        self._rough_stall_steps[ids] = 0
        self._env.tandem_hrl_rough_stall_assist[ids] = 0.0
        self._env.tandem_hrl_raw_skill_action_max[ids] = 0.0
        self._env.tandem_hrl_skill_action_clipped_fraction[ids] = 0.0
        self._env.tandem_hrl_skill_switch_history_reset[ids] = 0.0
        self._env.tandem_hrl_right_turn_command_adapter_active[ids] = 0.0
        self._env.tandem_hrl_right_turn_policy_command[ids] = 0.0
        self._env.tandem_hrl_forward_command_adapter_active[ids] = 0.0
        self._env.tandem_hrl_forward_policy_command[ids] = 0.0
        self._env.tandem_hrl_left_turn_command_adapter_active[ids] = 0.0
        self._env.tandem_hrl_left_turn_policy_command[ids] = 0.0


@configclass
class TANDEMFrozenATECSkillBankActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = TANDEMFrozenATECSkillBankAction
    command_name: str = "locomotion"
    leg_joint_names: list[str] = MISSING  # type: ignore[assignment]
    wheel_joint_names: list[str] = MISSING  # type: ignore[assignment]
    arm_joint_names: list[str] = MISSING  # type: ignore[assignment]
    # Legacy banks may omit Stop and retain their historical zero-action path.
    # The official B2-W manifest requires a learned Stop checkpoint.
    stop_checkpoint: str = ""
    forward_checkpoint: str = MISSING  # type: ignore[assignment]
    slope_checkpoint: str = MISSING  # type: ignore[assignment]
    stairs_checkpoint: str = MISSING  # type: ignore[assignment]
    # Optional seventh Skill for Task A's inverted-pyramid stairs-down rows.
    # Legacy six-Skill environments leave this empty and retain a 16-D upper action.
    stairs_down_checkpoint: str = ""
    left_checkpoint: str = MISSING  # type: ignore[assignment]
    right_checkpoint: str = MISSING  # type: ignore[assignment]
    # Non-zero dimensions make a Skill Bank fail closed instead of silently
    # grafting a checkpoint trained under a different observation/action ABI.
    # Legacy banks leave these at zero and retain their mixed actor support.
    policy_contract: str = "legacy_mixed_atec_skill_bank"
    expected_observation_dim: int = 0
    expected_action_dim: int = 0
    wheel_scale: float = 5.0
    forward_wheel_target_radps: float = 3.0
    stairs_wheel_target_radps: float = 1.5
    # This is a task-level control envelope, not the B2-W motor's 50 rad/s
    # absolute capability.  Task A commands about 0.4 m/s (3.6 rad/s ideal
    # rolling at r=0.11 m), so retain rough-terrain authority without allowing
    # the unbounded Gaussian PPO output to request tens of rad/s.
    max_wheel_target_radps: float = 8.0
    forward_action_transform: str = "safety_clip_1"
    actor_leg_action_clip: float = 1.0
    actor_wheel_action_clip: float = 1.0
    # Source Logic-TARS/RSL-RL runner-level action clip.  This is distinct from
    # the narrower per-channel physical execution envelopes above.
    policy_action_clip: float = 5.0
    # Separate raw-action envelope for signed turn actors.  The public action
    # term multiplies wheel channels by 5, so 1.7 maps to an 8.5 rad/s target.
    turn_actor_wheel_action_clip: float = 1.7
    # Versioned command-space adapter for the independently learned signed
    # RightTurn PPO actor.  The external HRL target remains pure yaw; only the
    # actor observation receives the qualified bias, and telemetry exposes it.
    right_turn_command_adapter_enabled: bool = False
    right_turn_adapter_vx: float = -0.30
    right_turn_adapter_vy: float = 0.15
    right_turn_adapter_min_abs_wz: float = 0.30
    right_turn_adapter_wz: float = -0.25
    right_turn_adapter_yaw_kp: float = 1.0
    right_turn_adapter_wz_abs_max: float = 0.32
    # Versioned command-space adapter for the independently learned Forward
    # PPO actor.  This is intentionally limited to Skill 1 and leaves the
    # external HRL command unchanged.  It must be enabled by an accepted
    # manifest only after the corresponding physical gate has passed.
    forward_command_adapter_enabled: bool = False
    forward_adapter_vx: float = 0.50
    forward_adapter_vy: float = 0.0
    forward_adapter_wz: float = 0.075
    forward_adapter_min_vx: float = 0.20
    # Versioned command-space adapter for the independently learned LeftTurn
    # PPO actor.  It preserves the requested yaw rate and only compensates the
    # actor's planar command bias.  Accepted manifests must enable it explicitly.
    left_turn_command_adapter_enabled: bool = False
    left_turn_adapter_vx: float = -0.30
    left_turn_adapter_vy: float = -0.10
    left_turn_adapter_min_abs_wz: float = 0.30
    left_turn_adapter_wz: float = 0.25
    left_turn_adapter_yaw_kp: float = 1.0
    left_turn_adapter_wz_abs_max: float = 0.32
    # Legacy ZYB turn actors were trained in a canonical positive-yaw frame.
    # A single official omni actor already observes and executes both yaw
    # signs, so mirroring it again would invert the learned right-turn action.
    mirror_negative_yaw: bool = True
    # Optional low-level path-tracking residual.  It never changes learned
    # Task/Skill/termination decisions and is kept off unless an environment
    # explicitly enables the assisted Task-A evaluation path.
    heading_assist_enabled: bool = False
    heading_assist_turn_wz: float = 0.05
    heading_assist_deadband: float = 0.03
    heading_assist_full_error: float = 0.30
    heading_assist_max_blend: float = 0.35
    heading_assist_cross_track_gain: float = 0.08
    heading_assist_max_target_yaw: float = 0.30
    rough_stall_assist_enabled: bool = False
    rough_stall_speed_threshold: float = 0.04
    rough_stall_reset_speed: float = 0.10
    rough_stall_grace_steps: int = 30
    rough_stall_ramp_steps: int = 80
    rough_stall_max_leg_blend: float = 0.45
    rough_stall_wheel_boost: float = 0.35
