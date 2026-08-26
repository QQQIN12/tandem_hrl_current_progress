"""Student-only regression for the upper command PPO gate.

The checkpoint can emit only the two normalized command actions.  The lower
BASE_V2 wheel adapter and frozen leg/support executor remain outside the
policy action vector; this test records both the navigation signal and the
ownership/safety invariants.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--task", default="TANDEM-HRL-UpperNavigationSkill-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--out_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_UPPER_POLICY_REGRESSION_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.geometry import (  # noqa: E402
    navigation_error,
)


def _tilt(robot):
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.sqrt(gravity[:, 0].square() + gravity[:, 1].square()).clamp(
            0.0, 1.0
        )
    )


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = 42
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.out_dir)
raw_env = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(
    env,
    runner_cfg.to_dict(),
    log_dir=None,
    device=runner_cfg.device,
)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base_env = env.unwrapped
wheel_ids, wheel_names = base_env.scene["robot"].find_joints(
    list(cfg.actions.base_executor.wheel_joint_names), preserve_order=True
)
print(
    "TANDEM_UPPER_POLICY_REGRESSION_MAPPING "
    f"action_dim={env.num_actions} lower_policy_dims={env.num_actions - 2} "
    f"wheel_ids={wheel_ids} wheel_names={wheel_names} "
    f"checkpoint={args.checkpoint}",
    flush=True,
)

all_rows = []
trace_rows = []
try:
    print("TANDEM_UPPER_POLICY_REGRESSION_MARKER before_env_reset", flush=True)
    env.reset()
    print("TANDEM_UPPER_POLICY_REGRESSION_MARKER after_env_reset", flush=True)
    obs = env.get_observations()
    print("TANDEM_UPPER_POLICY_REGRESSION_MARKER observations_ready", flush=True)
    robot = base_env.scene["robot"]
    delta_start, distance_start_tensor, _ = navigation_error(base_env)
    del delta_start
    distance_start = distance_start_tensor.detach().clone()
    max_action = torch.zeros(base_env.num_envs, device=base_env.device)
    max_command = torch.zeros_like(max_action)
    max_actual = torch.zeros_like(max_action)
    max_target = torch.zeros_like(max_action)
    max_tilt = torch.zeros_like(max_action)
    command_error = torch.zeros_like(max_action)
    safety = torch.zeros_like(max_action, dtype=torch.long)
    action_abs = torch.zeros_like(max_action)
    teacher_error_max = torch.zeros_like(max_action)
    for step in range(int(args.steps)):
        if step == 0:
            print("TANDEM_UPPER_POLICY_REGRESSION_MARKER before_first_step", flush=True)
        with torch.inference_mode():
            actions = policy(obs)
            # Use the same bare ManagerBasedRLEnv step that passed the
            # deterministic command smoke.  RSL-RL remains responsible only
            # for checkpoint loading/inference here; this avoids conflating a
            # wrapper lifecycle issue with policy behavior.
            obs, _, terminated, truncated, _ = base_env.step(actions)
            policy_nn.reset(terminated | truncated)
        if step == 0:
            print("TANDEM_UPPER_POLICY_REGRESSION_MARKER after_first_step", flush=True)
        packet = base_env.tandem_hrl_command_packet
        expected_packet = torch.stack(
            (
                actions[:, 0].clamp(-1.0, 1.0) * 0.25,
                torch.zeros(base_env.num_envs, device=base_env.device),
                actions[:, 1].clamp(-1.0, 1.0) * 0.10,
            ),
            dim=1,
        )
        command_error = torch.maximum(
            command_error, (packet - expected_packet).abs().amax(dim=1)
        )
        action_abs = torch.maximum(action_abs, actions.abs().amax(dim=1))
        max_action = torch.maximum(
            max_action, base_env.tandem_hrl_command_action.abs().amax(dim=1)
        )
        max_command = torch.maximum(
            max_command, base_env.tandem_base_wheel_target.abs().amax(dim=1)
        )
        actual = robot.data.joint_vel[:, wheel_ids]
        actual_peak = actual.abs().amax(dim=1)
        max_actual = torch.maximum(max_actual, actual_peak)
        max_target = torch.maximum(
            max_target, base_env.tandem_base_joint_velocity_target.abs().amax(dim=1)
        )
        current_teacher_error = getattr(
            base_env,
            "tandem_upper_teacher_error",
            torch.zeros_like(max_action),
        )
        teacher_error_max = torch.maximum(
            teacher_error_max, current_teacher_error
        )
        tilt = _tilt(robot)
        max_tilt = torch.maximum(max_tilt, tilt)
        safety += (terminated | truncated).to(dtype=torch.long)
        if step % 5 == 0:
            _, distance, yaw_error = navigation_error(base_env)
            trace_rows.append(
                {
                    "step": step,
                    "distance_mean": float(distance.mean().item()),
                    "distance_min": float(distance.min().item()),
                    "yaw_error_abs_mean": float(yaw_error.abs().mean().item()),
                    "command_vx_mean": float(packet[:, 0].mean().item()),
                    "command_wz_mean": float(packet[:, 2].mean().item()),
                    "action_abs_max": float(actions.abs().max().item()),
                    "wheel_target_max": float(base_env.tandem_base_wheel_target.abs().max().item()),
                    "wheel_actual_max": float(actual_peak.max().item()),
                    "tilt_max": float(tilt.max().item()),
                }
            )

    _, distance_final_tensor, yaw_final = navigation_error(base_env)
    distance_final = distance_final_tensor.detach().clone()
    lower_ignored = base_env.tandem_leg_policy_ignored
    wheel_ignored = base_env.tandem_wheel_policy_ignored
    print(
        "TANDEM_UPPER_POLICY_REGRESSION "
        f"status=0 steps={args.steps} action_dim={env.num_actions} "
        f"lower_policy_dims={env.num_actions - 2} "
        f"lower_ignored_min={float(lower_ignored.min().item()):.1f} "
        f"wheel_ignored_min={float(wheel_ignored.min().item()):.1f} "
        f"action_abs_max={float(action_abs.max().item()):.6f} "
        f"command_error_max={float(command_error.max().item()):.9f} "
        f"wheel_target_max={float(max_command.max().item()):.6f} "
        f"wheel_joint_target_max={float(max_target.max().item()):.6f} "
        f"wheel_actual_max={float(max_actual.max().item()):.6f} "
        f"tilt_max={float(max_tilt.max().item()):.6f} "
        f"distance_start_mean={float(distance_start.mean().item()):.6f} "
        f"distance_final_mean={float(distance_final.mean().item()):.6f} "
        f"distance_final_min={float(distance_final.min().item()):.6f} "
        f"yaw_final_abs_mean={float(yaw_final.abs().mean().item()):.6f} "
        f"teacher_error_max={float(teacher_error_max.max().item()):.6f} "
        f"safety_rows={int(safety.sum().item())}",
        flush=True,
    )
    for env_id in range(base_env.num_envs):
        all_rows.append(
            {
                "env_id": env_id,
                "checkpoint": str(args.checkpoint),
                "action_dim": env.num_actions,
                "lower_policy_dims": env.num_actions - 2,
                "distance_start": float(distance_start[env_id].item()),
                "distance_final": float(distance_final[env_id].item()),
                "yaw_final_abs": float(yaw_final[env_id].abs().item()),
                "teacher_error_max": float(teacher_error_max[env_id].item()),
                "action_abs_max": float(action_abs[env_id].item()),
                "command_error_max": float(command_error[env_id].item()),
                "wheel_target_max": float(max_command[env_id].item()),
                "wheel_joint_target_max": float(max_target[env_id].item()),
                "wheel_actual_max": float(max_actual[env_id].item()),
                "tilt_max": float(max_tilt[env_id].item()),
                "safety_rows": int(safety[env_id].item()),
                "lower_policy_ignored": float(lower_ignored[env_id].item()),
                "wheel_policy_ignored": float(wheel_ignored[env_id].item()),
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "upper_policy_regression_per_env.csv"
    trace_path = args.out_dir / "upper_policy_regression_trace.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)
    print(
        "TANDEM_UPPER_POLICY_REGRESSION_ARTIFACTS "
        f"per_env={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
