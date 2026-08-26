"""Learned-HRL Task-D observations, curriculum rewards, and success gates."""

from __future__ import annotations

import torch

from isaaclab.utils.math import quat_apply_inverse

from .observations import privileged_locomotion_state


def reset_task_d_buffers(env, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    box_x = env.scene["taskd_box"].data.root_pos_w[env_ids, 0]
    if not hasattr(env, "tandem_taskd_prev_box_x"):
        env.tandem_taskd_prev_box_x = env.scene["taskd_box"].data.root_pos_w[:, 0].clone()
    env.tandem_taskd_prev_box_x[env_ids] = box_x


def learned_hierarchy_task_d_state(env) -> torch.Tensor:
    base = privileged_locomotion_state(env)
    robot = env.scene["robot"]
    box = env.scene["taskd_box"]
    delta_w = box.data.root_pos_w - robot.data.root_pos_w
    delta_b = quat_apply_inverse(robot.data.root_quat_w, delta_w)
    distance = torch.linalg.vector_norm(delta_b[:, :2], dim=1, keepdim=True)
    relative_velocity_b = quat_apply_inverse(
        robot.data.root_quat_w, box.data.root_lin_vel_w - robot.data.root_lin_vel_w
    )
    task_id = env.tandem_hrl_task_id
    skill_id = env.tandem_hrl_skill_id
    task_one_hot = torch.nn.functional.one_hot(task_id, num_classes=4).float()
    skill_one_hot = torch.nn.functional.one_hot(skill_id, num_classes=6).float()
    dwell = torch.stack(
        (
            env.tandem_hrl_task_dwell.float().clamp_max(100.0) / 100.0,
            env.tandem_hrl_skill_dwell.float().clamp_max(50.0) / 50.0,
        ),
        dim=1,
    )
    relation = torch.cat(
        (
            delta_b[:, :2],
            distance,
            relative_velocity_b[:, :2],
            robot.data.root_pos_w[:, :1] - env.scene.env_origins[:, :1],
            box.data.root_pos_w[:, :1] - env.scene.env_origins[:, :1],
        ),
        dim=1,
    )
    return torch.cat((base, relation, task_one_hot, skill_one_hot, dwell), dim=1)


def task_d_box_progress(env) -> torch.Tensor:
    box_x = env.scene["taskd_box"].data.root_pos_w[:, 0]
    if not hasattr(env, "tandem_taskd_prev_box_x"):
        env.tandem_taskd_prev_box_x = box_x.clone()
    delta = (box_x - env.tandem_taskd_prev_box_x).clamp(-0.03, 0.08)
    env.tandem_taskd_prev_box_x[:] = box_x
    return delta


def task_d_alignment(env) -> torch.Tensor:
    robot = env.scene["robot"]
    box = env.scene["taskd_box"]
    delta_b = quat_apply_inverse(robot.data.root_quat_w, box.data.root_pos_w - robot.data.root_pos_w)
    norm = torch.linalg.vector_norm(delta_b[:, :2], dim=1).clamp_min(1.0e-5)
    return (delta_b[:, 0] / norm).clamp(-1.0, 1.0)


def task_d_proximity(env, sigma: float = 1.0) -> torch.Tensor:
    robot_xy = env.scene["robot"].data.root_pos_w[:, :2]
    box_xy = env.scene["taskd_box"].data.root_pos_w[:, :2]
    distance_sq = torch.sum((box_xy - robot_xy).square(), dim=1)
    return torch.exp(-distance_sq / max(float(sigma) ** 2, 1.0e-6))


def task_d_robot_progress(env) -> torch.Tensor:
    robot_x = env.scene["robot"].data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    return (robot_x / 2.0).clamp(-0.5, 1.0)


def task_d_command_teacher_match(env, sigma: float = 0.4) -> torch.Tensor:
    """Command-only teacher shaping; it never selects or terminates options."""

    robot = env.scene["robot"]
    box = env.scene["taskd_box"]
    delta_b = quat_apply_inverse(robot.data.root_quat_w, box.data.root_pos_w - robot.data.root_pos_w)
    bearing = torch.atan2(delta_b[:, 1], delta_b[:, 0])
    distance = torch.linalg.vector_norm(delta_b[:, :2], dim=1)
    target_vx = torch.where(distance > 0.42, torch.full_like(distance, 0.18), torch.full_like(distance, 0.10))
    target_wz = (1.5 * bearing).clamp(-0.10, 0.10)
    command = env.command_manager.get_command("locomotion")
    error = ((command[:, 0] - target_vx) / 0.25).square() + ((command[:, 2] - target_wz) / 0.10).square()
    return torch.exp(-error / max(float(sigma) ** 2, 1.0e-6))


def task_d_success(env, robot_x: float = 0.55, box_x: float = 1.45) -> torch.Tensor:
    """Easy-stage push completion with the robot remaining behind the box.

    The previous robot threshold (1.8 m) was ahead of the box threshold
    (1.45 m), contradicting the contact geometry of a forward push.  Later
    official curricula must replace this short flat-stage gate with their own
    platform/final-passage criteria.
    """
    origin_x = env.scene.env_origins[:, 0]
    robot = env.scene["robot"].data.root_pos_w[:, 0] - origin_x
    box = env.scene["taskd_box"].data.root_pos_w[:, 0] - origin_x
    return (robot > float(robot_x)) & (box > float(box_x))


def task_d_success_reward(env, robot_x: float = 0.55, box_x: float = 1.45) -> torch.Tensor:
    return task_d_success(env, robot_x=robot_x, box_x=box_x).float()
