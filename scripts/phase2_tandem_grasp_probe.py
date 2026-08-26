"""Finite, non-learning probe for the Phase 2 single-object grasp contract.

This script deliberately uses a fixed-base scene and direct joint position
targets only to establish the physical event vocabulary.  It does not move
the object, attach a constraint, teleport anything, or train a policy.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--num_steps", type=int, default=180)
parser.add_argument(
    "--q",
    type=str,
    default="0.0,1.20,-1.00,-0.50,-0.55,0.0",
    help="six Piper arm joint targets in joint1..joint6 order",
)
parser.add_argument(
    "--gripper",
    type=str,
    default="0.032,-0.032",
    help="joint7,joint8 target positions",
)
parser.add_argument(
    "--q_sequence",
    type=str,
    default=None,
    help="optional @-separated six-joint waypoints; overrides --q",
)
parser.add_argument(
    "--root_xy",
    type=str,
    default=None,
    help="optional fixed root x,y offset used only for reachability diagnosis",
)
parser.add_argument(
    "--root_yaw",
    type=float,
    default=0.0,
    help="fixed root yaw in radians used with --root_xy",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from quadruped_arm.tasks.manager_based.TANDEM_HRL.physical_scene_env_cfg import (  # noqa: E402
    TANDEMPhysicalSceneEnvCfg,
)


def _floats(value: str, count: int) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(values) != count:
        raise ValueError(f"expected {count} comma-separated values, got {len(values)}")
    return values


def _force_magnitude(sensor) -> torch.Tensor:
    forces = sensor.data.force_matrix_w
    if forces is None:
        forces = sensor.data.net_forces_w
    return torch.linalg.vector_norm(
        forces.reshape(forces.shape[0], -1, 3), dim=-1
    ).amax(dim=1)


def main() -> None:
    cfg = TANDEMPhysicalSceneEnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = int(args_cli.num_envs)
    cfg.scene.env_spacing = 4.0
    cfg.scene.robot.spawn.articulation_props.fix_root_link = True
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    cfg.episode_length_s = 1.0e6
    if args_cli.root_xy is not None:
        root_x, root_y = _floats(args_cli.root_xy, 2)
        cfg.events.reset_root.params["pose_range"] = {
            "x": (root_x, root_x),
            "y": (root_y, root_y),
            "yaw": (float(args_cli.root_yaw), float(args_cli.root_yaw)),
        }
    if hasattr(cfg.events, "push"):
        cfg.events.push = None
    # The probe owns every target.  Removing action terms makes that ownership
    # explicit and prevents an action manager from overwriting the targets.
    cfg.actions.leg_pos = None
    cfg.actions.wheel_vel = None
    cfg.actions.arm_ik = None

    print("PHASE2_GRASP_PROBE_MARKER cfg_ready", flush=True)
    env = ManagerBasedRLEnv(cfg)
    print("PHASE2_GRASP_PROBE_MARKER env_constructed", flush=True)
    try:
        env.reset()
        robot = env.scene["robot"]
        arm_ids, _ = robot.find_joints(
            ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            preserve_order=True,
        )
        gripper_ids, _ = robot.find_joints(
            ["joint7", "joint8"], preserve_order=True
        )
        link_ids, _ = robot.find_bodies(
            ["link6", "link7", "link8"], preserve_order=True
        )
        arm_ids = torch.as_tensor(arm_ids, device=env.device, dtype=torch.long)
        gripper_ids = torch.as_tensor(
            gripper_ids, device=env.device, dtype=torch.long
        )
        link_ids = torch.as_tensor(link_ids, device=env.device, dtype=torch.long)
        q_strings = (
            args_cli.q_sequence.split("@")
            if args_cli.q_sequence
            else [args_cli.q]
        )
        q_waypoints = [
            torch.tensor(
                _floats(value, 6), device=env.device, dtype=torch.float32
            ).view(1, 6).repeat(env.num_envs, 1)
            for value in q_strings
        ]
        gripper = torch.tensor(
            _floats(args_cli.gripper, 2), device=env.device, dtype=torch.float32
        ).view(1, 2).repeat(env.num_envs, 1)
        zero_action = torch.zeros(
            env.num_envs, env.action_manager.total_action_dim, device=env.device
        )

        object_asset = env.scene["grasp_object"]
        object_start = object_asset.data.root_pos_w.detach().clone()
        print(
            "PHASE2_GRASP_PROBE_RESET "
            f"root_pos={robot.data.root_pos_w[0].cpu().tolist()} "
            f"object_pos={object_start[0].cpu().tolist()} "
            f"arm_q={robot.data.joint_pos[0, arm_ids].cpu().tolist()} "
            f"gripper_q={robot.data.joint_pos[0, gripper_ids].cpu().tolist()} "
            f"action_dim={env.action_manager.total_action_dim}",
            flush=True,
        )
        for name, jid in zip(("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"), arm_ids.tolist()):
            limits = robot.data.joint_pos_limits[0, jid].detach().cpu().tolist()
            print(f"PHASE2_GRASP_PROBE_LIMIT joint={name} limits={limits}", flush=True)

        robot.set_joint_position_target(gripper, joint_ids=gripper_ids)
        for waypoint_id, q in enumerate(q_waypoints):
            robot.set_joint_position_target(q, joint_ids=arm_ids)
            for _ in range(int(args_cli.num_steps)):
                env.step(zero_action)

            link_pos = robot.data.body_pos_w[:, link_ids].detach()
            object_pos = object_asset.data.root_pos_w.detach()
            finger_left = _force_magnitude(
                env.scene["left_finger_object_contact"]
            )
            finger_right = _force_magnitude(
                env.scene["right_finger_object_contact"]
            )
            wrist = _force_magnitude(env.scene["wrist_object_contact"])
            object_delta = torch.linalg.vector_norm(
                object_pos - object_start, dim=1
            )
            print(
                "PHASE2_GRASP_PROBE_RESULT "
                f"status=0 waypoint={waypoint_id} steps={args_cli.num_steps} "
                f"root_pos={robot.data.root_pos_w[0].cpu().tolist()} "
                f"link_pos={link_pos[0].cpu().tolist()} "
                f"object_pos={object_pos[0].cpu().tolist()} "
                f"object_delta_m={object_delta[0].item():.6f} "
                f"finger_left_force={finger_left[0].item():.6f} "
                f"finger_right_force={finger_right[0].item():.6f} "
                f"wrist_force={wrist[0].item():.6f} "
                f"final_arm_q={robot.data.joint_pos[0, arm_ids].cpu().tolist()} "
                f"final_gripper_q={robot.data.joint_pos[0, gripper_ids].cpu().tolist()}",
                flush=True,
            )
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
