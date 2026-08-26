"""Reset and contact-material events for the privileged-state mainline."""

from __future__ import annotations

import math

import isaaclab.utils.math as math_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import EventCfg

from .physics_contract import (
    FINGER_SIMULATION_MATERIAL,
    WHEEL_GROUND_MATERIAL,
)


VALIDATED_GRASP_ROOT_POS_QUAT = (
    -0.07504852861166, -0.029101470485329628, 0.4648195207118988,
    0.9992600679397583, -0.0037987774703651667,
    0.02776569314301014, -0.02634468674659729,
)
VALIDATED_GRASP_ARM_JOINTS = (
    0.18182969093322754, 0.060447730123996735,
    -0.16221418976783752, -0.4481600224971771,
    0.47896885871887207, 1.051141381263733,
)
VALIDATED_GRASP_FINGER_JOINTS = (
    0.021914713084697723, -0.01606983318924904,
)
VALIDATED_GRASP_OBJECT_POS_QUAT = (
    -0.4300658106803894, 0.01216363999992609, 0.7898164391517639,
    0.9514074921607971, -0.2943119704723358,
    0.005560349673032761, -0.09040530771017075,
)


def reset_validated_grasp_fixture(env, env_ids: torch.Tensor):
    """Apply the seed83/seed85 validated physical C0 handoff at reset only."""

    robot = env.scene["robot"]
    grasp_object = env.scene["grasp_object"]
    count = len(env_ids)
    root = robot.data.root_pos_w.new_tensor(
        VALIDATED_GRASP_ROOT_POS_QUAT
    ).view(1, 7).repeat(count, 1)
    root[:, :3] += env.scene.env_origins[env_ids]
    robot.write_root_pose_to_sim(root, env_ids=env_ids)
    robot.write_root_velocity_to_sim(
        torch.zeros(count, 6, device=robot.device), env_ids=env_ids
    )

    arm_ids, _ = robot.find_joints(
        [f"joint{index}" for index in range(1, 7)], preserve_order=True
    )
    finger_ids, _ = robot.find_joints(
        ["joint7", "joint8"], preserve_order=True
    )
    arm_ids = torch.as_tensor(arm_ids, device=robot.device, dtype=torch.long)
    finger_ids = torch.as_tensor(
        finger_ids, device=robot.device, dtype=torch.long
    )
    joint_position = robot.data.default_joint_pos[env_ids].clone()
    joint_velocity = torch.zeros_like(joint_position)
    joint_position[:, arm_ids] = joint_position.new_tensor(
        VALIDATED_GRASP_ARM_JOINTS
    )
    joint_position[:, finger_ids] = joint_position.new_tensor(
        VALIDATED_GRASP_FINGER_JOINTS
    )
    robot.write_joint_state_to_sim(
        joint_position, joint_velocity, env_ids=env_ids
    )
    robot.set_joint_position_target(joint_position, env_ids=env_ids)

    object_pose = grasp_object.data.root_pos_w.new_tensor(
        VALIDATED_GRASP_OBJECT_POS_QUAT
    ).view(1, 7).repeat(count, 1)
    object_pose[:, :3] += env.scene.env_origins[env_ids]
    grasp_object.write_root_pose_to_sim(object_pose, env_ids=env_ids)
    grasp_object.write_root_velocity_to_sim(
        torch.zeros(count, 6, device=grasp_object.device), env_ids=env_ids
    )

    if not hasattr(env, "tandem_validated_grasp_reset"):
        env.tandem_validated_grasp_reset = torch.zeros(
            env.num_envs, device=robot.device, dtype=torch.bool
        )
    env.tandem_validated_grasp_reset[env_ids] = True


def reset_mainline_root(
    env,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    exclusion_asset_names: tuple[str, ...],
    exclusion_radii: tuple[float, ...],
    max_resample_attempts: int = 32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Sample a collision-free base pose without moving task assets."""

    if len(exclusion_asset_names) != len(exclusion_radii):
        raise ValueError("Exclusion assets and radii must have equal length")
    asset = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    pose_keys = ("x", "y", "z", "roll", "pitch", "yaw")
    pose_bounds = torch.tensor(
        [pose_range.get(key, (0.0, 0.0)) for key in pose_keys],
        device=asset.device,
    )

    def sample_pose(count: int) -> torch.Tensor:
        return math_utils.sample_uniform(
            pose_bounds[:, 0],
            pose_bounds[:, 1],
            (count, len(pose_keys)),
            device=asset.device,
        )

    pose_samples = sample_pose(len(env_ids))
    valid = torch.zeros(len(env_ids), dtype=torch.bool, device=asset.device)
    min_clearance = torch.zeros(
        len(env_ids), dtype=root_states.dtype, device=asset.device
    )
    for _ in range(max(1, int(max_resample_attempts))):
        positions = (
            root_states[:, :3]
            + env.scene.env_origins[env_ids]
            + pose_samples[:, :3]
        )
        clearances = []
        for asset_name, radius in zip(exclusion_asset_names, exclusion_radii):
            obstacle = env.scene[asset_name]
            obstacle_data = getattr(obstacle, "data", None)
            obstacle_position = getattr(obstacle_data, "root_pos_w", None)
            if isinstance(obstacle_position, torch.Tensor):
                obstacle_xy = obstacle_position[env_ids, :2]
            else:
                obstacle_cfg = getattr(obstacle, "cfg", None)
                if obstacle_cfg is None:
                    obstacle_cfg = getattr(env.scene.cfg, asset_name)
                obstacle_xy = (
                    env.scene.env_origins[env_ids, :2]
                    + positions.new_tensor(obstacle_cfg.init_state.pos[:2]).view(1, 2)
                )
            clearances.append(
                torch.linalg.vector_norm(positions[:, :2] - obstacle_xy, dim=1)
                - float(radius)
            )
        min_clearance = torch.stack(clearances, dim=1).amin(dim=1)
        valid = min_clearance >= 0.0
        if torch.all(valid):
            break
        invalid = ~valid
        pose_samples[invalid] = sample_pose(int(invalid.sum().item()))

    invalid = ~valid
    if torch.any(invalid):
        pose_samples[invalid, :3] = 0.0
        min_clearance[invalid] = 0.0

    positions = (
        root_states[:, :3]
        + env.scene.env_origins[env_ids]
        + pose_samples[:, :3]
    )
    orientation_delta = math_utils.quat_from_euler_xyz(
        pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
    )
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientation_delta)
    velocity_keys = ("x", "y", "z", "roll", "pitch", "yaw")
    velocity_bounds = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in velocity_keys],
        device=asset.device,
    )
    velocity_samples = math_utils.sample_uniform(
        velocity_bounds[:, 0],
        velocity_bounds[:, 1],
        (len(env_ids), len(velocity_keys)),
        device=asset.device,
    )
    asset.write_root_pose_to_sim(
        torch.cat((positions, orientations), dim=1), env_ids=env_ids
    )
    asset.write_root_velocity_to_sim(
        root_states[:, 7:13] + velocity_samples, env_ids=env_ids
    )

    if not hasattr(env, "tandem_mainline_start_offset"):
        env.tandem_mainline_start_offset = torch.zeros(
            env.num_envs, 3, device=asset.device
        )
        env.tandem_mainline_start_clearance = torch.zeros(
            env.num_envs, device=asset.device
        )
        env.tandem_mainline_start_sample_valid = torch.zeros(
            env.num_envs, device=asset.device
        )
    env.tandem_mainline_start_offset[env_ids] = pose_samples[:, :3]
    env.tandem_mainline_start_clearance[env_ids] = min_clearance
    env.tandem_mainline_start_sample_valid[env_ids] = valid.float()


@configclass
class TANDEMMainlineEventCfg(EventCfg):
    """Natural object start and random feasible robot start."""

    reset_root = EventTerm(
        func=reset_mainline_root,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {
                "x": (-1.00, 1.00),
                "y": (-0.90, 0.90),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "exclusion_asset_names": ("source_platform", "target_platform"),
            "exclusion_radii": (0.32, 0.42),
            "max_resample_attempts": 32,
        },
    )
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("grasp_object"),
            "pose_range": {
                "x": (-0.030, 0.030),
                "y": (-0.025, 0.025),
                "yaw": (-0.35, 0.35),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_left_finger_open = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint7"]),
            "position_range": (0.032, 0.034),
            "velocity_range": (0.0, 0.0),
        },
    )
    reset_right_finger_open = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["joint8"]),
            "position_range": (-0.034, -0.032),
            "velocity_range": (0.0, 0.0),
        },
    )
    wheel_contact_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
            ),
            "static_friction_range": (
                WHEEL_GROUND_MATERIAL.static_friction,
                WHEEL_GROUND_MATERIAL.static_friction,
            ),
            "dynamic_friction_range": (
                WHEEL_GROUND_MATERIAL.dynamic_friction,
                WHEEL_GROUND_MATERIAL.dynamic_friction,
            ),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
            "make_consistent": True,
        },
    )
    finger_contact_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["link7", "link8"]
            ),
            "static_friction_range": (
                FINGER_SIMULATION_MATERIAL.static_friction,
                FINGER_SIMULATION_MATERIAL.static_friction,
            ),
            "dynamic_friction_range": (
                FINGER_SIMULATION_MATERIAL.dynamic_friction,
                FINGER_SIMULATION_MATERIAL.dynamic_friction,
            ),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
            "make_consistent": True,
        },
    )
    push = None
