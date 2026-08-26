"""Validate the seven-action stationary-grasp ownership contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv

from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.stationary_grasp_env_cfg import (
    TANDEMStationaryGraspEnvCfg,
)


def _tilt(robot) -> torch.Tensor:
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.linalg.vector_norm(gravity[:, :2], dim=1).clamp(0.0, 1.0)
    )


def main() -> None:
    cfg = TANDEMStationaryGraspEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 4.0
    # Multi-environment material randomization requires replicated physics in
    # this IsaacLab build; the one-environment reference probe did not expose
    # that manager constraint.
    cfg.scene.replicate_physics = True
    cfg.sim.device = args.device
    cfg.seed = args.seed
    print("TANDEM_STATIONARY_GRASP_MARKER cfg_ready", flush=True)

    env = ManagerBasedRLEnv(cfg=cfg)
    print("TANDEM_STATIONARY_GRASP_MARKER env_constructed", flush=True)
    env.reset()
    print("TANDEM_STATIONARY_GRASP_MARKER reset_complete", flush=True)

    if env.action_manager.total_action_dim != 7:
        raise RuntimeError(
            "Stationary grasp action ownership mismatch: "
            f"{env.action_manager.total_action_dim}"
        )
    command = env.command_manager.get_command("locomotion")
    command_abs_max = float(command.abs().max().item())
    if command_abs_max > 1.0e-8:
        raise RuntimeError(
            f"Stationary grasp received non-zero base command: {command_abs_max}"
        )

    robot = env.scene["robot"]
    wheel_ids, _ = robot.find_joints(
        [
            "FL_foot_wheel_joint",
            "FR_foot_wheel_joint",
            "RL_foot_wheel_joint",
            "RR_foot_wheel_joint",
        ],
        preserve_order=True,
    )
    wheel_ids = torch.as_tensor(
        wheel_ids, device=env.device, dtype=torch.long
    )
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    start_position = robot.data.root_pos_w.clone()
    max_target = 0.0
    max_wheel_speed = 0.0
    max_tilt = 0.0
    min_height = float("inf")
    max_base_drift = 0.0

    actions = torch.zeros(
        env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    actions[:, -1] = -1.0
    for _ in range(args.steps):
        env.step(actions)
        tracker.update()
        target = getattr(env, "tandem_stationary_wheel_target", None)
        if not torch.is_tensor(target):
            raise RuntimeError("Stationary wheel-target diagnostic is missing")
        max_target = max(max_target, float(target.abs().max().item()))
        max_wheel_speed = max(
            max_wheel_speed,
            float(robot.data.joint_vel[:, wheel_ids].abs().max().item()),
        )
        max_tilt = max(max_tilt, float(_tilt(robot).max().item()))
        min_height = min(
            min_height, float(robot.data.root_pos_w[:, 2].min().item())
        )
        drift = torch.linalg.vector_norm(
            robot.data.root_pos_w[:, :2] - start_position[:, :2], dim=1
        )
        max_base_drift = max(max_base_drift, float(drift.max().item()))

    if max_target > 1.0e-8:
        raise RuntimeError(f"Wheel target was not locked at zero: {max_target}")
    if bool(tracker.secure_memory.any().item()):
        raise RuntimeError("Open-gripper negative control produced secure grasp")
    if bool(tracker.lift_memory.any().item()):
        raise RuntimeError("Open-gripper negative control produced lift")

    summary = {
        "status": "complete",
        "test_kind": "stationary_grasp_action_and_negative_event_contract",
        "seed": args.seed,
        "num_envs": env.num_envs,
        "steps": args.steps,
        "action_dim": env.action_manager.total_action_dim,
        "policy_action_layout": ["arm_joint_target_6", "gripper_closure_1"],
        "base_policy_action_dim": 0,
        "base_command_abs_max": command_abs_max,
        "wheel_target_abs_max": max_target,
        "actual_wheel_speed_abs_max_radps": max_wheel_speed,
        "max_base_tilt_rad": max_tilt,
        "min_base_height_m": min_height,
        "max_base_xy_drift_m": max_base_drift,
        "negative_secure_count": int(tracker.secure_memory.sum().item()),
        "negative_lift_count": int(tracker.lift_memory.sum().item()),
        "physics_parameter_sweep": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "TANDEM_STATIONARY_GRASP_MARKER complete "
        f"wheel_target_abs_max={max_target:.9f} "
        f"wheel_speed_abs_max={max_wheel_speed:.6f} "
        f"tilt_max={max_tilt:.6f} drift_max={max_base_drift:.6f}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
