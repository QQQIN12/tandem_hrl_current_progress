"""Wheel action-source diagnostic for unified SlopeTraversal columns."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243Skill-v0",
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--envs_per_column", type=int, default=1)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--command_wz",
    type=float,
    default=0.0,
    help="Fixed yaw-rate command for continuous-tracking diagnostics.",
)
parser.add_argument(
    "--keep_reset_perturbations",
    action="store_true",
    help="Keep the task config's bounded reset pose and velocity ranges.",
)
parser.add_argument(
    "--fixed_yaw",
    type=float,
    default=None,
    help="With deterministic resets, set an exact initial route-yaw offset.",
)
parser.add_argument(
    "--fixed_lateral",
    type=float,
    default=None,
    help="With deterministic resets, set an exact initial route lateral offset.",
)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--out_json", type=Path, required=True)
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


NUM_COLUMNS = 20
SLOPE_DOWN_COLUMNS = frozenset((2, 3, 4, 6, 8, 13, 17, 19))


def terrain_family(column: int) -> str:
    return "slope_down" if column in SLOPE_DOWN_COLUMNS else "slope_regular"


def yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    return torch.atan2(
        2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
        1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
    )


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = NUM_COLUMNS * int(args.envs_per_column)
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
cfg.seed = int(args.seed)
cfg.commands.locomotion.minimum_linear_speed = 0.40
cfg.commands.locomotion.minimum_yaw_speed = 0.0
cfg.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
cfg.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
cfg.commands.locomotion.ranges.ang_vel_z = (
    float(args.command_wz), float(args.command_wz)
)
if abs(float(args.command_wz)) > 0.0:
    # SkillVelocityCommand's straight mode explicitly zeros yaw after uniform
    # sampling.  Disable categorical overrides so this diagnostic actually
    # supplies the requested simultaneous vx/wz command.
    cfg.commands.locomotion.stationary_fraction = 0.0
    cfg.commands.locomotion.yaw_only_fraction = 0.0
    cfg.commands.locomotion.straight_fraction = 0.0
    cfg.commands.locomotion.paired_yaw_signs = False
for event_name in (
    "logic_randomize_material",
    "logic_randomize_base_mass",
    "logic_randomize_other_mass",
    "logic_randomize_com",
    "logic_external_wrench",
    "logic_randomize_gains",
    "logic_push",
):
    setattr(cfg.events, event_name, None)
if not args.keep_reset_perturbations:
    fixed_yaw = 0.0 if args.fixed_yaw is None else float(args.fixed_yaw)
    fixed_lateral = (
        0.0 if args.fixed_lateral is None else float(args.fixed_lateral)
    )
    cfg.events.logic_reset_base.params["pose_range"] = {
        "x": (1.0, 1.0),
        "y": (fixed_lateral, fixed_lateral),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (fixed_yaw, fixed_yaw),
    }
    cfg.events.logic_reset_base.params["velocity_range"] = {
        axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    }
cfg.episode_length_s = max(
    float(cfg.episode_length_s),
    float(args.steps) * float(cfg.decimation) * float(cfg.sim.dt) + 1.0,
)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base = env.unwrapped
robot = base.scene["robot"]

try:
    terrain = base.scene.terrain
    assigned_levels = torch.zeros(
        base.num_envs,
        dtype=terrain.terrain_levels.dtype,
        device=base.device,
    )
    assigned_columns = torch.tensor(
        [column for column in range(NUM_COLUMNS) for _ in range(int(args.envs_per_column))],
        dtype=terrain.terrain_types.dtype,
        device=base.device,
    )
    terrain.terrain_levels[:] = assigned_levels
    terrain.terrain_types[:] = assigned_columns
    terrain.env_origins[:] = terrain.terrain_origins[assigned_levels, assigned_columns]
    obs, _ = env.reset()
    initial_command = base.command_manager.get_command("locomotion").clone()
    expected_command = initial_command.new_tensor(
        (0.40, 0.0, float(args.command_wz))
    ).view(1, 3)
    command_contract_error = float(
        (initial_command[:, :3] - expected_command).abs().max().item()
    )
    if command_contract_error > 1.0e-6:
        raise RuntimeError(
            "fixed command contract was not applied: "
            f"max error={command_contract_error}"
        )
    initial_x = robot.data.root_pos_w[:, 0].clone()
    initial_y = robot.data.root_pos_w[:, 1].clone()
    initial_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    initial_lin_vel = robot.data.root_lin_vel_w.clone()
    initial_ang_vel = robot.data.root_ang_vel_w.clone()
    initial_signature = torch.cat(
        (
            (robot.data.root_pos_w[:, :3] - terrain.env_origins[:, :3]),
            initial_yaw.unsqueeze(1),
            initial_lin_vel,
            initial_ang_vel,
        ),
        dim=1,
    )
    max_progress = torch.zeros(base.num_envs, device=base.device)
    max_abs_y = torch.zeros_like(max_progress)
    max_abs_yaw = torch.zeros_like(max_progress)
    max_abs_route_y = torch.zeros_like(max_progress)
    max_abs_route_yaw = torch.zeros_like(max_progress)
    max_tilt = torch.zeros_like(max_progress)
    sum_vx = torch.zeros_like(max_progress)
    sum_wz = torch.zeros_like(max_progress)
    samples = torch.zeros_like(max_progress)
    first_done = torch.full(
        (base.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    failed = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    active = torch.ones_like(failed)
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    wheel_samples = torch.full(
        (base.num_envs, int(args.steps), 4), torch.nan, device=base.device
    )
    wheel_raw_action_samples = torch.full_like(wheel_samples, torch.nan)
    wheel_processed_action_samples = torch.full_like(wheel_samples, torch.nan)
    wheel_torque_samples = torch.full_like(wheel_samples, torch.nan)
    wheel_action_term = base.action_manager.get_term("wheel_vel")

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            action = policy(obs)
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)
        progress = robot.data.root_pos_w[:, 0] - initial_x
        lateral = (robot.data.root_pos_w[:, 1] - initial_y).abs()
        yaw_delta = torch.atan2(
            torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w) - initial_yaw),
            torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w) - initial_yaw),
        ).abs()
        route_y = robot.data.root_pos_w[:, 1] - terrain.env_origins[:, 1]
        route_yaw = torch.atan2(
            torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w)),
            torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w)),
        )
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        max_progress[before] = torch.maximum(max_progress[before], progress[before])
        max_abs_y[before] = torch.maximum(max_abs_y[before], lateral[before])
        max_abs_yaw[before] = torch.maximum(max_abs_yaw[before], yaw_delta[before])
        max_abs_route_y[before] = torch.maximum(max_abs_route_y[before], route_y[before].abs())
        max_abs_route_yaw[before] = torch.maximum(max_abs_route_yaw[before], route_yaw[before].abs())
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        sum_vx[before] += robot.data.root_lin_vel_b[before, 0]
        sum_wz[before] += robot.data.root_ang_vel_b[before, 2]
        samples[before] += 1.0
        wheel_samples[before, step] = robot.data.joint_vel[before][:, wheel_ids].abs()
        wheel_raw_action_samples[before, step] = action[before, -4:].abs()
        wheel_processed_action_samples[before, step] = (
            wheel_action_term.processed_actions[before].abs()
        )
        wheel_torque_samples[before, step] = (
            robot.data.applied_torque[before][:, wheel_ids].abs()
        )
        newly_done = before & dones.bool()
        failed |= newly_done & ~base.termination_manager.time_outs.bool()
        first_done[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    wheel_flat = wheel_samples.reshape(base.num_envs, -1)
    wheel_p99 = torch.nanquantile(wheel_flat, 0.99, dim=1)
    wheel_peak = torch.nan_to_num(wheel_flat, nan=0.0).amax(dim=1)
    raw_action_flat = wheel_raw_action_samples.reshape(base.num_envs, -1)
    processed_action_flat = wheel_processed_action_samples.reshape(base.num_envs, -1)
    wheel_torque_flat = wheel_torque_samples.reshape(base.num_envs, -1)
    raw_action_p99 = torch.nanquantile(raw_action_flat, 0.99, dim=1)
    raw_action_peak = torch.nan_to_num(raw_action_flat, nan=0.0).amax(dim=1)
    processed_action_p99 = torch.nanquantile(processed_action_flat, 0.99, dim=1)
    processed_action_peak = torch.nan_to_num(processed_action_flat, nan=0.0).amax(dim=1)
    wheel_torque_p99 = torch.nanquantile(wheel_torque_flat, 0.99, dim=1)
    wheel_torque_peak = torch.nan_to_num(wheel_torque_flat, nan=0.0).amax(dim=1)
    rows = []
    for env_id, column in enumerate(assigned_columns.tolist()):
        family = terrain_family(int(column))
        tilt_limit = 0.60
        mean_vx = float((sum_vx[env_id] / samples[env_id].clamp_min(1.0)).item())
        mean_wz = float((sum_wz[env_id] / samples[env_id].clamp_min(1.0)).item())
        row = {
            "seed": int(args.seed),
            "env_id": env_id,
            "terrain_level": 0,
            "terrain_column": int(column),
            "terrain_type": int(column),
            "terrain_family": family,
            "initial_local_x_m": float(initial_signature[env_id, 0].item()),
            "initial_local_y_m": float(initial_signature[env_id, 1].item()),
            "initial_local_z_m": float(initial_signature[env_id, 2].item()),
            "initial_yaw_rad": float(initial_signature[env_id, 3].item()),
            "initial_vx_mps": float(initial_signature[env_id, 4].item()),
            "initial_vy_mps": float(initial_signature[env_id, 5].item()),
            "initial_vz_mps": float(initial_signature[env_id, 6].item()),
            "initial_roll_rate_radps": float(initial_signature[env_id, 7].item()),
            "initial_pitch_rate_radps": float(initial_signature[env_id, 8].item()),
            "initial_yaw_rate_radps": float(initial_signature[env_id, 9].item()),
            "steps_survived": int(first_done[env_id].item()),
            "failed": int(failed[env_id].item()),
            "max_progress_m": float(max_progress[env_id].item()),
            "mean_vx_mps": mean_vx,
            "command_wz_radps": float(args.command_wz),
            "observed_initial_command_wz_radps": float(
                initial_command[env_id, 2].item()
            ),
            "mean_wz_radps": mean_wz,
            "mean_wz_abs_error_radps": abs(mean_wz - float(args.command_wz)),
            "max_abs_lateral_m": float(max_abs_y[env_id].item()),
            "max_abs_yaw_rad": float(max_abs_yaw[env_id].item()),
            "max_abs_route_lateral_m": float(max_abs_route_y[env_id].item()),
            "max_abs_route_yaw_rad": float(max_abs_route_yaw[env_id].item()),
            "final_route_lateral_m": float(
                (robot.data.root_pos_w[env_id, 1] - terrain.env_origins[env_id, 1]).item()
            ),
            "final_route_yaw_rad": float(
                torch.atan2(
                    torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w)[env_id]),
                    torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w)[env_id]),
                ).item()
            ),
            "max_tilt_rad": float(max_tilt[env_id].item()),
            "wheel_p99_radps": float(wheel_p99[env_id].item()),
            "wheel_peak_radps": float(wheel_peak[env_id].item()),
            "wheel_raw_action_p99": float(raw_action_p99[env_id].item()),
            "wheel_raw_action_peak": float(raw_action_peak[env_id].item()),
            "wheel_processed_command_p99_radps": float(processed_action_p99[env_id].item()),
            "wheel_processed_command_peak_radps": float(processed_action_peak[env_id].item()),
            "wheel_applied_torque_p99_nm": float(wheel_torque_p99[env_id].item()),
            "wheel_applied_torque_peak_nm": float(wheel_torque_peak[env_id].item()),
        }
        row["completed_segment"] = int(
            not row["failed"]
            and (
                row["steps_survived"] == int(args.steps)
                or row["max_progress_m"] >= 5.0
            )
        )
        row["pass"] = int(
            not row["failed"]
            and row["completed_segment"]
            and row["max_progress_m"] >= 1.0
            and row["mean_vx_mps"] >= 0.08
            and row["max_abs_lateral_m"] <= 1.0
            and row["max_abs_yaw_rad"] <= 0.60
            and row["max_tilt_rad"] <= tilt_limit
        )
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    per_column = {}
    for column in range(NUM_COLUMNS):
        selected = [row for row in rows if row["terrain_column"] == column]
        signature_fields = (
            "initial_local_x_m", "initial_local_y_m", "initial_local_z_m",
            "initial_yaw_rad", "initial_vx_mps", "initial_vy_mps",
            "initial_vz_mps", "initial_roll_rate_radps",
            "initial_pitch_rate_radps", "initial_yaw_rate_radps",
        )
        unique_initial_signatures = len(
            {
                tuple(round(float(row[field]), 6) for field in signature_fields)
                for row in selected
            }
        )
        per_column[str(column)] = {
            "family": terrain_family(column),
            "pass": sum(row["pass"] for row in selected),
            "total": len(selected),
            "failures": sum(row["failed"] for row in selected),
            "unique_initial_signatures": unique_initial_signatures,
            "progress_median_m": sorted(row["max_progress_m"] for row in selected)[len(selected) // 2],
            "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in selected),
            "wheel_raw_action_p99_max": max(row["wheel_raw_action_p99"] for row in selected),
            "wheel_processed_command_p99_max_radps": max(row["wheel_processed_command_p99_radps"] for row in selected),
        }
    summary = {
        "checkpoint": args.checkpoint.name,
        "seed": int(args.seed),
        "command_wz_radps": float(args.command_wz),
        "observed_initial_command_wz_min_radps": float(
            initial_command[:, 2].min().item()
        ),
        "observed_initial_command_wz_max_radps": float(
            initial_command[:, 2].max().item()
        ),
        "command_contract_max_error": command_contract_error,
        "steps": int(args.steps),
        "terrain_level": 0,
        "num_columns": NUM_COLUMNS,
        "envs_per_column": int(args.envs_per_column),
        "family_assignment": {
            "method": "IsaacLab_random_terrain_generator_replay",
            "terrain_generator_seed": 5,
            "slope_down_columns": sorted(SLOPE_DOWN_COLUMNS),
            "slope_regular_columns": sorted(set(range(NUM_COLUMNS)) - SLOPE_DOWN_COLUMNS),
        },
        "keep_reset_perturbations": bool(args.keep_reset_perturbations),
        "fixed_yaw": args.fixed_yaw,
        "fixed_lateral": args.fixed_lateral,
        "pass": sum(row["pass"] for row in rows),
        "total": len(rows),
        "failures": sum(row["failed"] for row in rows),
        "max_lateral_m": max(row["max_abs_lateral_m"] for row in rows),
        "max_yaw_rad": max(row["max_abs_yaw_rad"] for row in rows),
        "max_tilt_rad": max(row["max_tilt_rad"] for row in rows),
        "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in rows),
        "wheel_peak_radps": max(row["wheel_peak_radps"] for row in rows),
        "wheel_raw_action_p99_max": max(row["wheel_raw_action_p99"] for row in rows),
        "wheel_raw_action_peak_max": max(row["wheel_raw_action_peak"] for row in rows),
        "wheel_processed_command_p99_max_radps": max(row["wheel_processed_command_p99_radps"] for row in rows),
        "wheel_processed_command_peak_max_radps": max(row["wheel_processed_command_peak_radps"] for row in rows),
        "wheel_applied_torque_p99_max_nm": max(row["wheel_applied_torque_p99_nm"] for row in rows),
        "wheel_applied_torque_peak_max_nm": max(row["wheel_applied_torque_peak_nm"] for row in rows),
        "per_column": per_column,
        "out_csv": str(args.out_csv),
        "out_json": str(args.out_json),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("UNIFIED_SLOPE243_WHEEL_ACTIONS " + json.dumps(summary), flush=True)
finally:
    env.close()
    app.close()
