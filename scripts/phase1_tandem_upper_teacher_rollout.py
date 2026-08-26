"""Direct analytic-teacher rollout for the upper HRL command contract.

This is a causal control check, not a learned-policy result.  The analytic
teacher emits the same two normalized command dimensions that the deployable
upper student owns.  The lower executor, actuator envelope, and scene remain
unchanged.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TANDEM-HRL-UpperTeacherNavigationSkill-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--out_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_UPPER_TEACHER_ROLLOUT_MARKER app_ready", flush=True)

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.geometry import (  # noqa: E402
    navigation_error,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.rewards import (  # noqa: E402
    upper_command_teacher_action,
)


def _tilt(robot):
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.sqrt(gravity[:, 0].square() + gravity[:, 1].square()).clamp(
            0.0, 1.0
        )
    )


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = 42
cfg.sim.device = args.device
cfg.commands.locomotion.debug_vis = False
cfg.commands.ee_goal.debug_vis = False
env = ManagerBasedRLEnv(cfg)
print(
    "TANDEM_UPPER_TEACHER_ROLLOUT_MAPPING "
    f"action_dim={env.action_manager.total_action_dim} task={args.task}",
    flush=True,
)

rows = []
trace_rows = []
try:
    print("TANDEM_UPPER_TEACHER_ROLLOUT_MARKER before_env_reset", flush=True)
    env.reset()
    print("TANDEM_UPPER_TEACHER_ROLLOUT_MARKER after_env_reset", flush=True)
    robot = env.scene["robot"]
    wheel_ids, wheel_names = robot.find_joints(
        list(cfg.actions.base_executor.wheel_joint_names),
        preserve_order=True,
    )
    _, distance_start, _ = navigation_error(env)
    distance_start = distance_start.detach().clone()
    max_teacher_error = torch.zeros(env.num_envs, device=env.device)
    max_wheel_target = torch.zeros(env.num_envs, device=env.device)
    max_joint_target = torch.zeros(env.num_envs, device=env.device)
    max_wheel_actual = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros(env.num_envs, device=env.device)
    safety = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    for step in range(int(args.steps)):
        if step == 0:
            print(
                "TANDEM_UPPER_TEACHER_ROLLOUT_MARKER before_first_step",
                flush=True,
            )
        with torch.inference_mode():
            teacher_action = upper_command_teacher_action(env)
            teacher_action = teacher_action.clamp(-1.0, 1.0)
            expected = teacher_action.detach().clone()
            _, _, terminated, truncated, _ = env.step(teacher_action)
        if step == 0:
            print(
                "TANDEM_UPPER_TEACHER_ROLLOUT_MARKER after_first_step",
                flush=True,
            )
        actual_action = env.action_manager.action[:, :2].clamp(-1.0, 1.0)
        max_teacher_error = torch.maximum(
            max_teacher_error,
            (actual_action - expected).abs().amax(dim=1),
        )
        max_wheel_target = torch.maximum(
            max_wheel_target,
            env.tandem_base_wheel_target.abs().amax(dim=1),
        )
        max_joint_target = torch.maximum(
            max_joint_target,
            env.tandem_base_joint_velocity_target.abs().amax(dim=1),
        )
        wheel_actual = robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
        max_wheel_actual = torch.maximum(max_wheel_actual, wheel_actual)
        tilt = _tilt(robot)
        max_tilt = torch.maximum(max_tilt, tilt)
        safety += (terminated | truncated).to(dtype=torch.long)
        if step % 5 == 0:
            _, distance, yaw_error = navigation_error(env)
            trace_rows.append(
                {
                    "step": step,
                    "distance_mean": float(distance.mean().item()),
                    "distance_min": float(distance.min().item()),
                    "yaw_error_abs_mean": float(yaw_error.abs().mean().item()),
                    "teacher_vx_mean": float(expected[:, 0].mean().item()),
                    "teacher_wz_mean": float(expected[:, 1].mean().item()),
                    "wheel_target_max": float(env.tandem_base_wheel_target.abs().max().item()),
                    "wheel_actual_max": float(wheel_actual.max().item()),
                    "tilt_max": float(tilt.max().item()),
                }
            )

    _, distance_final, yaw_final = navigation_error(env)
    lower_ignored = getattr(env, "tandem_leg_policy_ignored")
    wheel_ignored = getattr(env, "tandem_wheel_policy_ignored")
    print(
        "TANDEM_UPPER_TEACHER_ROLLOUT "
        f"status=0 steps={args.steps} action_dim={env.action_manager.total_action_dim} "
        f"lower_policy_dims={env.action_manager.total_action_dim - 2} "
        f"lower_ignored_min={float(lower_ignored.min().item()):.1f} "
        f"wheel_ignored_min={float(wheel_ignored.min().item()):.1f} "
        f"teacher_error_max={float(max_teacher_error.max().item()):.9f} "
        f"wheel_target_max={float(max_wheel_target.max().item()):.6f} "
        f"wheel_joint_target_max={float(max_joint_target.max().item()):.6f} "
        f"wheel_actual_max={float(max_wheel_actual.max().item()):.6f} "
        f"tilt_max={float(max_tilt.max().item()):.6f} "
        f"distance_start_mean={float(distance_start.mean().item()):.6f} "
        f"distance_final_mean={float(distance_final.mean().item()):.6f} "
        f"distance_final_min={float(distance_final.min().item()):.6f} "
        f"yaw_final_abs_mean={float(yaw_final.abs().mean().item()):.6f} "
        f"safety_rows={int(safety.sum().item())}",
        flush=True,
    )
    for env_id in range(env.num_envs):
        rows.append(
            {
                "env_id": env_id,
                "action_dim": env.action_manager.total_action_dim,
                "lower_policy_dims": env.action_manager.total_action_dim - 2,
                "distance_start": float(distance_start[env_id].item()),
                "distance_final": float(distance_final[env_id].item()),
                "yaw_final_abs": float(yaw_final[env_id].abs().item()),
                "teacher_error_max": float(max_teacher_error[env_id].item()),
                "wheel_target_max": float(max_wheel_target[env_id].item()),
                "wheel_joint_target_max": float(max_joint_target[env_id].item()),
                "wheel_actual_max": float(max_wheel_actual[env_id].item()),
                "tilt_max": float(max_tilt[env_id].item()),
                "safety_rows": int(safety[env_id].item()),
                "lower_policy_ignored": float(lower_ignored[env_id].item()),
                "wheel_policy_ignored": float(wheel_ignored[env_id].item()),
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "upper_teacher_rollout_per_env.csv"
    trace_path = args.out_dir / "upper_teacher_rollout_trace.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)
    print(
        "TANDEM_UPPER_TEACHER_ROLLOUT_ARTIFACTS "
        f"per_env={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
