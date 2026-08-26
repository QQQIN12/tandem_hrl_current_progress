"""Physical observations and shaping for the conditional static-place Skill."""

from __future__ import annotations

import torch
import isaaclab.utils.math as math_utils

from .grasp_events import _asset_position_w, _filter_forces
from .stationary_grasp import (
    bilateral_contact,
    stationary_grasp_state,
)


def _active(env) -> torch.Tensor:
    active = getattr(env, "tandem_place_started", None)
    if not torch.is_tensor(active):
        return torch.zeros(env.num_envs, device=env.device)
    return active.float()


def static_place_geometry(env) -> dict[str, torch.Tensor]:
    robot = env.scene["robot"]
    obj = env.scene["grasp_object"]
    object_pos = obj.data.root_pos_w
    target_pos = _asset_position_w(env, "target_platform")
    delta_w = target_pos - object_pos
    delta_b = math_utils.quat_apply_inverse(robot.data.root_quat_w, delta_w)
    forces = _filter_forces(env.scene["target_platform_contact"], 3)
    object_force = forces[:, 0]
    finger_force = forces[:, 1:3].amax(dim=1)
    half_xy = object_pos.new_tensor((0.11, 0.10))
    inside = torch.all(
        torch.abs(object_pos[:, :2] - target_pos[:, :2]) <= half_xy, dim=1
    )
    object_bottom = object_pos[:, 2] - 0.039
    platform_top = target_pos[:, 2] + 0.030
    support = (
        (object_force >= 0.20)
        & inside
        & (torch.abs(object_bottom - platform_top) <= 0.025)
    )
    closure = getattr(env, "tandem_gripper_closure", None)
    if not torch.is_tensor(closure):
        closure = torch.ones(env.num_envs, device=env.device)
    return {
        "delta_b": delta_b,
        "xy_error": torch.linalg.vector_norm(delta_w[:, :2], dim=1),
        "object_lin_vel": obj.data.root_lin_vel_w,
        "object_ang_vel": obj.data.root_ang_vel_w,
        "object_force": object_force,
        "finger_platform_force": finger_force,
        "support": support,
        "closure": closure,
    }


def stationary_residual_place_state(env) -> torch.Tensor:
    # Remove the normalized episode clock from the old state. The C1 actor sees
    # physical target-relative state, not scripted phase/task ID.
    base = stationary_grasp_state(env)[:, :-1]
    geometry = static_place_geometry(env)
    return torch.cat(
        (
            base,
            5.0 * geometry["delta_b"],
            0.10 * geometry["object_lin_vel"],
            0.05 * geometry["object_ang_vel"],
            (geometry["object_force"].clamp(0.0, 5.0) / 5.0).unsqueeze(1),
            (geometry["finger_platform_force"].clamp(0.0, 5.0) / 5.0).unsqueeze(1),
        ),
        dim=1,
    )


def place_target_alignment(env, scale: float = 0.08) -> torch.Tensor:
    error = static_place_geometry(env)["xy_error"]
    return _active(env) * torch.exp(-error.square() / float(scale) ** 2)


def place_target_support(env) -> torch.Tensor:
    return _active(env) * static_place_geometry(env)["support"].float()


def place_release_on_support(env) -> torch.Tensor:
    geometry = static_place_geometry(env)
    released = (
        geometry["support"]
        & (geometry["closure"] <= 0.15)
        & (~bilateral_contact(env).bool())
    )
    return _active(env) * released.float()


def place_settled(env) -> torch.Tensor:
    geometry = static_place_geometry(env)
    lin = torch.linalg.vector_norm(geometry["object_lin_vel"], dim=1)
    ang = torch.linalg.vector_norm(geometry["object_ang_vel"], dim=1)
    valid = (
        geometry["support"]
        & (geometry["xy_error"] <= 0.05)
        & (lin <= 0.03)
        & (ang <= 0.15)
        & (geometry["closure"] <= 0.15)
    )
    return _active(env) * valid.float()


def place_finger_platform_collision(env) -> torch.Tensor:
    force = static_place_geometry(env)["finger_platform_force"]
    return _active(env) * (force >= 0.20).float()
