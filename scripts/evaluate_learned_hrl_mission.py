"""Deterministic mission and option-usage evaluation for TANDEM learned HRL."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=720)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_init_terrain_level", type=int, default=None)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument(
    "--progress_every",
    type=int,
    default=1000,
    help="Emit live pose and hierarchy state every N control steps; 0 disables it.",
)
parser.add_argument("--teacher_actions", action="store_true")
parser.add_argument(
    "--task_a_start_offset_x",
    type=float,
    default=None,
    help="Diagnostic-only local x reset offset for Task A.",
)
parser.add_argument(
    "--teacher_force_skill",
    type=int,
    choices=(1, 2, 5),
    default=None,
    help="Diagnostic-only fixed traversal Skill for Task-A teacher actions.",
)
parser.add_argument(
    "--teacher_turn_threshold", type=float, default=0.10
)
parser.add_argument(
    "--forward_checkpoint",
    type=str,
    default=None,
    help="Diagnostic-only override for the frozen Task-A forward PPO Skill.",
)
parser.add_argument(
    "--max_wheel_target_radps",
    type=float,
    default=None,
    help="Override the Task-A low-level wheel target envelope for an A/B diagnostic.",
)
parser.add_argument(
    "--forward_action_transform",
    choices=("safety_clip_1", "bounded_tanh_1p6"),
    default=None,
    help="Match the frozen forward actor's training-time output transform.",
)
parser.add_argument(
    "--stop_on_terminal",
    action="store_true",
    help="Stop at the first success or physical failure to avoid reset-contaminated route metrics.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.geometry import (  # noqa: E402
    navigation_error,
    yaw_from_quaternion,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.task_a_route import (  # noqa: E402
    TASK_A_GOAL_X,
    TASK_A_START_X,
)


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
if args.task_a_start_offset_x is not None:
    if "TaskA" not in args.task:
        raise ValueError("--task_a_start_offset_x is only valid for Task A")
    offset = float(args.task_a_start_offset_x)
    cfg.events.reset_root.params["pose_range"]["x"] = (offset, offset)
if args.forward_checkpoint is not None:
    if "TaskA" not in args.task:
        raise ValueError("--forward_checkpoint is only valid for Task A")
    cfg.actions.base_executor.forward_checkpoint = args.forward_checkpoint
if args.max_wheel_target_radps is not None:
    if "TaskA" not in args.task:
        raise ValueError("--max_wheel_target_radps is only valid for Task A")
    cfg.actions.base_executor.max_wheel_target_radps = float(
        args.max_wheel_target_radps
    )
if args.forward_action_transform is not None:
    if "TaskA" not in args.task:
        raise ValueError("--forward_action_transform is only valid for Task A")
    cfg.actions.base_executor.forward_action_transform = (
        args.forward_action_transform
    )
if args.max_init_terrain_level is not None:
    cfg.scene.terrain.max_init_terrain_level = int(args.max_init_terrain_level)
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
raw_env = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base = env.unwrapped
robot = base.scene["robot"]
terrain_levels = getattr(base.scene.terrain, "terrain_levels", None)
if not torch.is_tensor(terrain_levels):
    terrain_levels = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
terrain_levels = terrain_levels.reshape(-1).to(torch.long)
terrain_origins = getattr(base.scene.terrain, "terrain_origins", None)
if torch.is_tensor(terrain_origins):
    route_origins_xy = terrain_origins.reshape(-1, 3)[:, :2]
    route_origin_x = torch.unique(route_origins_xy[:, 0], sorted=True)
    route_boundaries = 0.5 * (route_origin_x[:-1] + route_origin_x[1:])
else:
    route_origins_xy = None
    route_boundaries = None
wheel_ids, _ = robot.find_joints(
    ["FL_foot_wheel_joint", "FR_foot_wheel_joint", "RL_foot_wheel_joint", "RR_foot_wheel_joint"],
    preserve_order=True,
)
success_name = "success" if "TaskD" in args.task else "reached"

try:
    obs = env.get_observations()
    print("LEARNED_HRL_EVAL_MARKER observations_ready", flush=True)
    ever_success = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    ever_failure = torch.zeros_like(ever_success)
    max_tilt = torch.zeros(base.num_envs, device=base.device)
    max_wheel = torch.zeros_like(max_tilt)
    max_wheel_target = torch.zeros_like(max_tilt)
    max_raw_skill_action = torch.zeros_like(max_tilt)
    skill_action_clipped_fraction_sum = torch.zeros_like(max_tilt)
    wheel_abs_sum = torch.zeros_like(max_tilt)
    wheel_sq_sum = torch.zeros_like(max_tilt)
    wheel_over_10_count = torch.zeros_like(max_tilt)
    wheel_over_15_count = torch.zeros_like(max_tilt)
    wheel_over_10_low_body_count = torch.zeros_like(max_tilt)
    wheel_speed_samples = []
    task_counts = torch.zeros(4, dtype=torch.long, device=base.device)
    skill_counts = torch.zeros(6, dtype=torch.long, device=base.device)
    terrain_skill_counts = torch.zeros(16, 6, dtype=torch.long, device=base.device)
    terrain_failure_counts = torch.zeros(16, dtype=torch.long, device=base.device)
    route_skill_counts = torch.zeros(16, 6, dtype=torch.long, device=base.device)
    route_failure_counts = torch.zeros(16, dtype=torch.long, device=base.device)
    task_switches = 0
    skill_switches = 0
    turn_correct_steps = 0
    turn_incorrect_steps = 0
    first_turn_correct = 0
    first_turn_incorrect = 0
    drive_turn_correct_steps = 0
    drive_turn_incorrect_steps = 0
    executed_steps = 0
    first_terminal_step = -1
    first_terminal_x = float("nan")
    first_terminal_y = float("nan")
    first_terminal_yaw = float("nan")
    first_terminal_route_level = -1
    first_terminal_kind = "none"
    if "TaskA" in args.task:
        initial_x = robot.data.root_pos_w[:, 0].clone()
        initial_yaw = yaw_from_quaternion(robot.data.root_quat_w).clone()
        initial_abs_yaw = initial_yaw.abs()
        max_x = initial_x.clone()
        max_abs_y = robot.data.root_pos_w[:, 1].abs().clone()
        max_abs_yaw = yaw_from_quaternion(robot.data.root_quat_w).abs().clone()
        initial_distance = (TASK_A_GOAL_X - robot.data.root_pos_w[:, 0]).abs()
        min_distance = initial_distance.clone()
    else:
        initial_distance = torch.zeros(base.num_envs, device=base.device)
        min_distance = initial_distance.clone()
    command_vx_sum = torch.zeros(base.num_envs, device=base.device)
    command_wz_sum = torch.zeros_like(command_vx_sum)
    actual_vx_sum = torch.zeros_like(command_vx_sum)
    actual_wz_sum = torch.zeros_like(command_vx_sum)
    for step in range(int(args.steps)):
        pre_step_x = robot.data.root_pos_w[:, 0].clone()
        pre_step_y = robot.data.root_pos_w[:, 1].clone()
        pre_step_yaw = yaw_from_quaternion(robot.data.root_quat_w).clone()
        if route_boundaries is not None and "TaskA" in args.task:
            pre_step_route_level = torch.bucketize(
                pre_step_x.contiguous(), route_boundaries
            ).clamp(0, 15)
        else:
            pre_step_route_level = terrain_levels.clamp(0, 15)
        with torch.inference_mode():
            if args.teacher_actions and "TaskA" in args.task:
                # Diagnostic teacher for Task A only.  It checks whether the
                # frozen PPO Skill bank can traverse the route when given the
                # intended option.  This is never a deployable/final policy.
                slope = (pre_step_route_level == 7) | (pre_step_route_level == 9)
                stairs = (pre_step_route_level == 11) | (pre_step_route_level == 13)
                turning = pre_step_yaw.abs() > float(args.teacher_turn_threshold)
                task_id = torch.zeros(
                    base.num_envs, dtype=torch.long, device=base.device
                )
                skill_id = torch.ones_like(task_id)
                task_id = torch.where(slope | stairs, 1, task_id)
                skill_id = torch.where(slope, 2, skill_id)
                skill_id = torch.where(stairs, 5, skill_id)
                if args.teacher_force_skill is not None:
                    forced_skill = int(args.teacher_force_skill)
                    task_id.fill_(0 if forced_skill == 1 else 1)
                    skill_id.fill_(forced_skill)
                task_id = torch.where(turning, 2, task_id)
                turn_skill = torch.where(
                    pre_step_yaw < 0.0,
                    torch.full_like(skill_id, 3),
                    torch.full_like(skill_id, 4),
                )
                skill_id = torch.where(turning, turn_skill, skill_id)
                actions = torch.full(
                    (base.num_envs, 16), -1.0, device=base.device
                )
                rows = torch.arange(base.num_envs, device=base.device)
                actions[rows, task_id] = 1.0
                actions[rows, 4 + skill_id] = 1.0
                actions[:, 10:14] = 0.0
                # Request a new option whenever the semi-Markov dwell permits;
                # the hierarchy action term still enforces its minimum dwell.
                actions[:, 14:16] = 1.0
            else:
                actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        executed_steps = step + 1
        if step == 0:
            print("LEARNED_HRL_EVAL_MARKER first_step_ready", flush=True)
        manager = base.termination_manager
        success = manager.get_term(success_name).bool()
        if step == 0:
            print("LEARNED_HRL_EVAL_MARKER termination_ready", flush=True)
        failures = dones.bool() & ~success & ~manager.time_outs.bool()
        terrain_failure_counts += torch.bincount(
            terrain_levels[failures].clamp(0, 15), minlength=16
        )
        if route_boundaries is not None and "TaskA" in args.task:
            route_level = torch.bucketize(
                robot.data.root_pos_w[:, 0].contiguous(), route_boundaries
            ).clamp(0, 15)
        else:
            route_level = terrain_levels.clamp(0, 15)
        route_failure_counts += torch.bincount(
            route_level[failures], minlength=16
        )
        ever_success |= success
        ever_failure |= failures
        terminal = success | failures
        if bool(terminal.any()) and first_terminal_step < 0:
            terminal_index = int(terminal.nonzero(as_tuple=False)[0, 0].item())
            first_terminal_step = step + 1
            # ManagerBasedRLEnv may reset a terminal environment inside
            # env.step(), so use the last pre-step pose for failure location.
            first_terminal_x = float(pre_step_x[terminal_index].item())
            first_terminal_y = float(pre_step_y[terminal_index].item())
            first_terminal_yaw = float(pre_step_yaw[terminal_index].item())
            first_terminal_route_level = int(
                pre_step_route_level[terminal_index].item()
            )
            first_terminal_kind = "success" if bool(success[terminal_index]) else "failure"
        tilt = torch.asin(
            torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1).clamp(0.0, 1.0)
        )
        max_tilt = torch.maximum(max_tilt, tilt)
        wheel_abs = robot.data.joint_vel[:, wheel_ids].abs()
        max_wheel = torch.maximum(max_wheel, wheel_abs.amax(dim=1))
        wheel_abs_sum += wheel_abs.sum(dim=1)
        wheel_sq_sum += wheel_abs.square().sum(dim=1)
        wheel_over_10_count += (wheel_abs > 10.0).sum(dim=1)
        wheel_over_15_count += (wheel_abs > 15.0).sum(dim=1)
        low_body_speed = robot.data.root_lin_vel_b[:, 0].abs() < 0.8
        wheel_over_10_low_body_count += (
            (wheel_abs > 10.0) & low_body_speed.unsqueeze(1)
        ).sum(dim=1)
        if step % 10 == 0:
            wheel_speed_samples.append(wheel_abs.detach().reshape(-1))
        wheel_target = getattr(base, "tandem_hrl_wheel_velocity_target", None)
        if torch.is_tensor(wheel_target):
            max_wheel_target = torch.maximum(
                max_wheel_target, wheel_target.abs().amax(dim=1)
            )
        raw_skill_action_max = getattr(base, "tandem_hrl_raw_skill_action_max", None)
        if torch.is_tensor(raw_skill_action_max):
            max_raw_skill_action = torch.maximum(
                max_raw_skill_action, raw_skill_action_max
            )
        clipped_fraction = getattr(
            base, "tandem_hrl_skill_action_clipped_fraction", None
        )
        if torch.is_tensor(clipped_fraction):
            skill_action_clipped_fraction_sum += clipped_fraction
        task_counts += torch.bincount(base.tandem_hrl_task_id, minlength=4)
        skill_counts += torch.bincount(base.tandem_hrl_skill_id, minlength=6)
        left = base.tandem_hrl_skill_id == 3
        right = base.tandem_hrl_skill_id == 4
        # The selected option is based on the observation before env.step().
        # Score it against that same pre-step yaw, and exclude the same
        # deadband used by the training reward. Scoring post-step yaw turns a
        # correct zero-crossing action into an apparent wrong-direction action.
        turn_active = pre_step_yaw.abs() > 0.02
        turn_correct_steps += int(
            (
                turn_active
                & ((left & (pre_step_yaw < 0.0)) | (right & (pre_step_yaw > 0.0)))
            ).sum().item()
        )
        turn_incorrect_steps += int(
            (
                turn_active
                & ((left & (pre_step_yaw > 0.0)) | (right & (pre_step_yaw < 0.0)))
            ).sum().item()
        )
        if step == 0:
            first_turn_correct = int(
                (
                    turn_active
                    & ((left & (pre_step_yaw < 0.0)) | (right & (pre_step_yaw > 0.0)))
                ).sum().item()
            )
            first_turn_incorrect = int(
                (
                    turn_active
                    & ((left & (pre_step_yaw > 0.0)) | (right & (pre_step_yaw < 0.0)))
                ).sum().item()
            )
        drive_turn_active = (pre_step_yaw.abs() > 0.10) | (
            pre_step_yaw.abs() < 0.04
        )
        correct_drive_turn = torch.where(
            pre_step_yaw.abs() > 0.10,
            (base.tandem_hrl_task_id == 2)
            & (
                (left & (pre_step_yaw < 0.0))
                | (right & (pre_step_yaw > 0.0))
            ),
            (base.tandem_hrl_task_id == 0)
            & (base.tandem_hrl_skill_id == 1),
        )
        drive_turn_correct_steps += int(
            (drive_turn_active & correct_drive_turn).sum().item()
        )
        drive_turn_incorrect_steps += int(
            (drive_turn_active & ~correct_drive_turn).sum().item()
        )
        flat_index = terrain_levels.clamp(0, 15) * 6 + base.tandem_hrl_skill_id
        terrain_skill_counts += torch.bincount(flat_index, minlength=96).reshape(16, 6)
        route_flat_index = route_level * 6 + base.tandem_hrl_skill_id
        route_skill_counts += torch.bincount(
            route_flat_index, minlength=96
        ).reshape(16, 6)
        task_switches += int(base.tandem_hrl_task_switch.sum().item())
        skill_switches += int(base.tandem_hrl_skill_switch.sum().item())
        command = base.command_manager.get_command("locomotion")
        command_vx_sum += command[:, 0]
        command_wz_sum += command[:, 2]
        actual_vx_sum += robot.data.root_lin_vel_b[:, 0]
        actual_wz_sum += robot.data.root_ang_vel_b[:, 2]
        if "TaskA" in args.task:
            max_x = torch.maximum(max_x, robot.data.root_pos_w[:, 0])
            max_abs_y = torch.maximum(max_abs_y, robot.data.root_pos_w[:, 1].abs())
            max_abs_yaw = torch.maximum(
                max_abs_yaw,
                yaw_from_quaternion(robot.data.root_quat_w).abs(),
            )
            distance = (TASK_A_GOAL_X - robot.data.root_pos_w[:, 0]).abs()
            min_distance = torch.minimum(min_distance, distance)
        if args.progress_every > 0 and (
            executed_steps == 1 or executed_steps % int(args.progress_every) == 0
        ):
            sample = 0
            sample_yaw = yaw_from_quaternion(robot.data.root_quat_w)[sample]
            print(
                "LEARNED_HRL_PROGRESS "
                f"step={executed_steps} "
                f"x={float(robot.data.root_pos_w[sample, 0].item()):.3f} "
                f"max_x={float(max_x[sample].item()) if 'TaskA' in args.task else float('nan'):.3f} "
                f"y={float(robot.data.root_pos_w[sample, 1].item()):.3f} "
                f"yaw={float(sample_yaw.item()):.3f} "
                f"route_level={int(route_level[sample].item())} "
                f"task={int(base.tandem_hrl_task_id[sample].item())} "
                f"skill={int(base.tandem_hrl_skill_id[sample].item())} "
                f"terminal={bool(terminal[sample].item())}",
                flush=True,
            )
        if args.stop_on_terminal and bool(terminal.any()):
            break

    total_options = float(executed_steps * base.num_envs)
    wheel_sample_count = float(max(executed_steps * 4, 1))
    wheel_over_10_fraction = wheel_over_10_count / wheel_sample_count
    wheel_over_15_fraction = wheel_over_15_count / wheel_sample_count
    wheel_over_10_low_body_fraction = (
        wheel_over_10_low_body_count / wheel_sample_count
    )
    # Provisional plausibility gate, not a claim about the motor's absolute
    # capability.  It rejects sustained overspeed relative to this low-speed
    # task while allowing isolated collision/airborne transients.
    provisional_wheel_gate = (
        (wheel_over_15_fraction <= 0.01)
        & (wheel_over_10_low_body_fraction <= 0.02)
    )
    sampled_wheel_speed = torch.cat(wheel_speed_samples) if wheel_speed_samples else max_wheel
    wheel_speed_p95 = float(torch.quantile(sampled_wheel_speed, 0.95).item())
    wheel_speed_p99 = float(torch.quantile(sampled_wheel_speed, 0.99).item())
    row = {
        "task": args.task,
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "num_envs": base.num_envs,
        "steps": executed_steps,
        "success_count": int(ever_success.sum().item()),
        "success_rate": float(ever_success.float().mean().item()),
        "failure_count": int(ever_failure.sum().item()),
        "no_failure_rate": float((~ever_failure).float().mean().item()),
        "max_tilt": float(max_tilt.max().item()),
        "max_wheel_speed": float(max_wheel.max().item()),
        "max_wheel_target": float(max_wheel_target.max().item()),
        "max_raw_skill_action": float(max_raw_skill_action.max().item()),
        "mean_skill_action_clipped_fraction": float(
            (skill_action_clipped_fraction_sum / executed_steps).mean().item()
        ),
        "mean_abs_wheel_speed": float(
            (wheel_abs_sum / wheel_sample_count).mean().item()
        ),
        "rms_wheel_speed": float(
            torch.sqrt(wheel_sq_sum / wheel_sample_count).mean().item()
        ),
        "wheel_speed_p95": wheel_speed_p95,
        "wheel_speed_p99": wheel_speed_p99,
        "wheel_speed_over_10_fraction": float(wheel_over_10_fraction.mean().item()),
        "wheel_speed_over_15_fraction": float(wheel_over_15_fraction.mean().item()),
        "wheel_speed_over_10_low_body_fraction": float(
            wheel_over_10_low_body_fraction.mean().item()
        ),
        "provisional_wheel_gate_pass_rate": float(
            provisional_wheel_gate.float().mean().item()
        ),
        "provisional_accepted_success_rate": float(
            (ever_success & provisional_wheel_gate).float().mean().item()
        ),
        "task_switches": task_switches,
        "skill_switches": skill_switches,
        "turn_correct_steps": turn_correct_steps,
        "turn_incorrect_steps": turn_incorrect_steps,
        "turn_direction_accuracy": (
            turn_correct_steps / max(turn_correct_steps + turn_incorrect_steps, 1)
        ),
        "first_turn_direction_accuracy": (
            first_turn_correct / max(first_turn_correct + first_turn_incorrect, 1)
        ),
        "drive_turn_alignment_accuracy": (
            drive_turn_correct_steps
            / max(drive_turn_correct_steps + drive_turn_incorrect_steps, 1)
        ),
        "initial_distance_mean": float(initial_distance.mean().item()),
        "minimum_distance_mean": float(min_distance.mean().item()),
        "minimum_distance_worst": float(min_distance.max().item()),
        "mean_command_vx": float((command_vx_sum / executed_steps).mean().item()),
        "mean_command_wz": float((command_wz_sum / executed_steps).mean().item()),
        "mean_actual_vx": float((actual_vx_sum / executed_steps).mean().item()),
        "mean_actual_wz": float((actual_wz_sum / executed_steps).mean().item()),
        "first_terminal_step": first_terminal_step,
        "first_terminal_x": first_terminal_x,
        "first_terminal_y": first_terminal_y,
        "first_terminal_yaw": first_terminal_yaw,
        "first_terminal_route_level": first_terminal_route_level,
        "first_terminal_kind": first_terminal_kind,
    }
    if "TaskA" in args.task:
        final_abs_yaw = yaw_from_quaternion(robot.data.root_quat_w).abs()
        row.update(
            {
                "initial_x_mean": float(initial_x.mean().item()),
                "final_x_mean": float(robot.data.root_pos_w[:, 0].mean().item()),
                "max_x_mean": float(max_x.mean().item()),
                "max_progress_mean": float((max_x - initial_x).mean().item()),
                "final_y_mean": float(robot.data.root_pos_w[:, 1].mean().item()),
                "max_abs_y": float(max_abs_y.max().item()),
                "max_abs_yaw": float(max_abs_yaw.max().item()),
                "initial_abs_yaw_mean": float(initial_abs_yaw.mean().item()),
                "final_abs_yaw_mean": float(final_abs_yaw.mean().item()),
                "yaw_improved_rate": float(
                    (final_abs_yaw < initial_abs_yaw).float().mean().item()
                ),
                "final_abs_yaw_below_005_rate": float(
                    (final_abs_yaw < 0.05).float().mean().item()
                ),
            }
        )
    for index, value in enumerate(task_counts.tolist()):
        row[f"task_{index}_fraction"] = value / total_options
    for index, value in enumerate(skill_counts.tolist()):
        row[f"skill_{index}_fraction"] = value / total_options
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    yaw_summary = (
        f"yaw_improved_rate={row['yaw_improved_rate']:.4f} "
        f"final_abs_yaw_below_005_rate={row['final_abs_yaw_below_005_rate']:.4f} "
        if "TaskA" in args.task
        else ""
    )
    print(
        "LEARNED_HRL_EVAL "
        f"task={args.task} success={row['success_count']}/{base.num_envs} "
        f"no_failure={row['no_failure_rate']:.4f} max_tilt={row['max_tilt']:.4f} "
        f"max_wheel_speed={row['max_wheel_speed']:.4f} "
        f"max_wheel_target={row['max_wheel_target']:.4f} "
        f"max_raw_skill_action={row['max_raw_skill_action']:.4f} "
        f"skill_clip_fraction={row['mean_skill_action_clipped_fraction']:.4f} "
        f"wheel_p99={row['wheel_speed_p99']:.4f} "
        f"wheel_gate={row['provisional_wheel_gate_pass_rate']:.4f} "
        f"turn_direction_accuracy={row['turn_direction_accuracy']:.4f} "
        f"first_turn_direction_accuracy={row['first_turn_direction_accuracy']:.4f} "
        f"drive_turn_alignment_accuracy={row['drive_turn_alignment_accuracy']:.4f} "
        f"{yaw_summary}"
        f"task_counts={task_counts.tolist()} skill_counts={skill_counts.tolist()} "
        f"terrain_skill_counts={terrain_skill_counts.tolist()} "
        f"terrain_failure_counts={terrain_failure_counts.tolist()} "
        f"route_skill_counts={route_skill_counts.tolist()} "
        f"route_failure_counts={route_failure_counts.tolist()} "
        f"task_switches={task_switches} skill_switches={skill_switches} out={args.out_csv}",
        flush=True,
    )
except BaseException as exc:
    print(f"LEARNED_HRL_EVAL_EXCEPTION {type(exc).__name__}: {exc}", flush=True)
    raise
finally:
    env.close()
    app.close()
