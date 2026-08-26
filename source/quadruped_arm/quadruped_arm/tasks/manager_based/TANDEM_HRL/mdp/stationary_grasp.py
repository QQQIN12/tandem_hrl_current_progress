"""Privileged state and reward signals for stationary grasp training."""

from __future__ import annotations

import torch
import isaaclab.utils.math as math_utils


ARM_JOINTS = tuple(f"joint{index}" for index in range(1, 7))
FINGER_JOINTS = ("joint7", "joint8")
FINGER_BODIES = ("link7", "link8")


def _ids(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(env, "tandem_stationary_grasp_ids"):
        robot = env.scene["robot"]
        arm_ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
        finger_ids, _ = robot.find_joints(
            FINGER_JOINTS, preserve_order=True
        )
        finger_body_ids, _ = robot.find_bodies(
            FINGER_BODIES, preserve_order=True
        )
        env.tandem_stationary_grasp_ids = (
            torch.as_tensor(arm_ids, device=env.device, dtype=torch.long),
            torch.as_tensor(finger_ids, device=env.device, dtype=torch.long),
            torch.as_tensor(
                finger_body_ids, device=env.device, dtype=torch.long
            ),
        )
    return env.tandem_stationary_grasp_ids


def _contact_force(sensor) -> torch.Tensor:
    forces = sensor.data.force_matrix_w
    if forces is None:
        forces = sensor.data.net_forces_w
    magnitude = torch.linalg.vector_norm(
        forces.reshape(forces.shape[0], -1, 3), dim=-1
    )
    return magnitude.amax(dim=1)


def stationary_grasp_geometry(env) -> dict[str, torch.Tensor]:
    """Return common grasp geometry without mutating simulation state."""

    robot = env.scene["robot"]
    grasp_object = env.scene["grasp_object"]
    arm_ids, finger_ids, finger_body_ids = _ids(env)
    finger_pos_w = robot.data.body_pos_w[:, finger_body_ids]
    gripper_center_w = finger_pos_w.mean(dim=1)
    object_pos_w = grasp_object.data.root_pos_w
    object_delta_w = object_pos_w - gripper_center_w
    object_delta_b = math_utils.quat_apply_inverse(
        robot.data.root_quat_w, object_delta_w
    )
    left_force = _contact_force(env.scene["left_finger_object_contact"])
    right_force = _contact_force(env.scene["right_finger_object_contact"])
    lift = object_pos_w[:, 2] - grasp_object.data.default_root_state[:, 2]
    return {
        "arm_pos": robot.data.joint_pos[:, arm_ids],
        "arm_vel": robot.data.joint_vel[:, arm_ids],
        "finger_pos": robot.data.joint_pos[:, finger_ids],
        "finger_vel": robot.data.joint_vel[:, finger_ids],
        "object_delta_b": object_delta_b,
        "object_quat_w": grasp_object.data.root_quat_w,
        "left_force": left_force,
        "right_force": right_force,
        "lift": lift,
    }


def stationary_grasp_state(env) -> torch.Tensor:
    """Privileged actor state for the temporary grasp-only skill gate."""

    robot = env.scene["robot"]
    geometry = stationary_grasp_geometry(env)
    action = env.action_manager.action
    if action.shape[1] != 7:
        raise RuntimeError(
            f"Stationary grasp requires seven policy actions, got {action.shape[1]}"
        )
    phase = (
        env.episode_length_buf.float()
        / max(float(env.max_episode_length), 1.0)
    ).clamp(0.0, 1.0)
    contact = torch.stack(
        (geometry["left_force"], geometry["right_force"]), dim=1
    ).clamp(0.0, 5.0) / 5.0
    default_arm = robot.data.default_joint_pos[:, _ids(env)[0]]
    return torch.cat(
        (
            geometry["arm_pos"] - default_arm,
            0.05 * geometry["arm_vel"],
            geometry["finger_pos"],
            0.05 * geometry["finger_vel"],
            5.0 * geometry["object_delta_b"],
            geometry["object_quat_w"],
            contact,
            10.0 * geometry["lift"].unsqueeze(1),
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            action.clamp(-1.0, 1.0),
            phase.unsqueeze(1),
        ),
        dim=1,
    )


def stationary_residual_grasp_state(env) -> torch.Tensor:
    """Stationary state plus explicit nominal-controller phase and latch."""

    state = stationary_grasp_state(env)
    reference_step = getattr(env, "tandem_grasp_reference_step", None)
    retention = getattr(env, "tandem_grasp_retention_latched", None)
    if not torch.is_tensor(reference_step):
        reference_step = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )
    if not torch.is_tensor(retention):
        retention = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
    return torch.cat(
        (
            state,
            (reference_step.float() / 260.0).clamp(0.0, 1.0).unsqueeze(1),
            retention.float().unsqueeze(1),
        ),
        dim=1,
    )


def grasp_approach(env, distance_scale: float = 0.12) -> torch.Tensor:
    distance = torch.linalg.vector_norm(
        stationary_grasp_geometry(env)["object_delta_b"], dim=1
    )
    scale = max(float(distance_scale), 1.0e-4)
    return torch.exp(-distance.square() / scale**2)


def bilateral_contact(env, force_threshold: float = 0.20) -> torch.Tensor:
    geometry = stationary_grasp_geometry(env)
    return (
        (geometry["left_force"] >= float(force_threshold))
        & (geometry["right_force"] >= float(force_threshold))
    ).float()


def contact_balance(env, force_threshold: float = 0.20) -> torch.Tensor:
    geometry = stationary_grasp_geometry(env)
    left = geometry["left_force"]
    right = geometry["right_force"]
    bilateral = (
        (left >= float(force_threshold))
        & (right >= float(force_threshold))
    )
    balance = torch.minimum(left, right) / torch.maximum(
        left, right
    ).clamp_min(1.0e-6)
    return balance * bilateral.float()


def object_lift_progress(env, target_height: float = 0.07) -> torch.Tensor:
    lift = stationary_grasp_geometry(env)["lift"].clamp_min(0.0)
    return (lift / max(float(target_height), 1.0e-4)).clamp(0.0, 1.0)


def object_lift_success(env, threshold: float = 0.02) -> torch.Tensor:
    geometry = stationary_grasp_geometry(env)
    bilateral = bilateral_contact(env).bool()
    return (bilateral & (geometry["lift"] >= float(threshold))).float()


def base_motion_cost(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return (
        robot.data.root_lin_vel_b.square().sum(dim=1)
        + 0.25 * robot.data.root_ang_vel_b.square().sum(dim=1)
    )


def stationary_action_rate(env) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    return delta.square().sum(dim=1)
