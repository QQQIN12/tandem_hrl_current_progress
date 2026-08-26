"""Evaluate the archived learned B2-W lower policy on the real Task-A course."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--start_offset_x", type=float, default=42.0)
parser.add_argument("--command_vx", type=float, default=0.25)
parser.add_argument("--lower_actuator_envelope", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.navigation_skill_env_cfg import (  # noqa: E402
    UpperNavigationSkillActionsCfg,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.controllers.frozen_base_adapter import (  # noqa: E402
    apply_validated_lower_actuator_envelope,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.task_a_env_cfg import (  # noqa: E402
    TANDEMTaskALearnedHRLEvalEnvCfg,
)


cfg = TANDEMTaskALearnedHRLEvalEnvCfg()
cfg.seed = 42
cfg.scene.num_envs = 1
cfg.scene.terrain.max_init_terrain_level = 0
cfg.actions = UpperNavigationSkillActionsCfg()
cfg.actions.base_command.max_vx = 0.25
cfg.actions.base_command.max_wz = 0.10
cfg.actions.base_executor.lower_policy_checkpoint = args.checkpoint
if args.lower_actuator_envelope:
    apply_validated_lower_actuator_envelope(cfg.scene.robot)
cfg.events.reset_root.params["pose_range"] = {
    "x": (args.start_offset_x, args.start_offset_x),
    "y": (0.0, 0.0),
    "yaw": (0.0, 0.0),
}
cfg.events.reset_root.params["velocity_range"] = {
    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
}

env = ManagerBasedRLEnv(cfg)
try:
    env.reset()
    robot = env.scene["robot"]
    wheel_ids, _ = robot.find_joints(
        cfg.actions.base_executor.wheel_joint_names, preserve_order=True
    )
    actions = torch.zeros(
        env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    actions[:, 0] = float(args.command_vx) / float(cfg.actions.base_command.max_vx)
    start_x = float(robot.data.root_pos_w[0, 0].item())
    max_x = start_x
    max_actual_wheel = 0.0
    max_target_wheel = 0.0
    max_tilt = 0.0
    terminal = False
    terminal_step = -1
    for step in range(1, int(args.steps) + 1):
        _, _, terminated, truncated, _ = env.step(actions)
        x = float(robot.data.root_pos_w[0, 0].item())
        max_x = max(max_x, x)
        actual = float(robot.data.joint_vel[0, wheel_ids].abs().max().item())
        target = float(env.tandem_base_wheel_target[0].abs().max().item())
        gravity_xy = torch.linalg.vector_norm(
            robot.data.projected_gravity_b[0, :2]
        ).clamp(0.0, 1.0)
        tilt = float(torch.asin(gravity_xy).item())
        max_actual_wheel = max(max_actual_wheel, actual)
        max_target_wheel = max(max_target_wheel, target)
        max_tilt = max(max_tilt, tilt)
        terminal = bool((terminated | truncated)[0].item())
        if step == 1 or step % 100 == 0 or terminal:
            print(
                "BASE_V2_TASK_A_PROGRESS "
                f"step={step} x={x:.6f} max_x={max_x:.6f} "
                f"vx={float(robot.data.root_lin_vel_b[0, 0].item()):.6f} "
                f"yaw_rate={float(robot.data.root_ang_vel_b[0, 2].item()):.6f} "
                f"tilt={tilt:.6f} actual_wheel={actual:.6f} "
                f"target_wheel={target:.6f} terminal={terminal}",
                flush=True,
            )
        if terminal:
            terminal_step = step
            break
    print(
        "BASE_V2_TASK_A_SUMMARY "
        f"start_x={start_x:.6f} final_x={float(robot.data.root_pos_w[0, 0].item()):.6f} "
        f"max_x={max_x:.6f} progress={max_x - start_x:.6f} "
        f"max_actual_wheel={max_actual_wheel:.6f} "
        f"max_target_wheel={max_target_wheel:.6f} max_tilt={max_tilt:.6f} "
        f"terminal={terminal} terminal_step={terminal_step}",
        flush=True,
    )
finally:
    env.close()
    app.close()
