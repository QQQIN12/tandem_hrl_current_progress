"""Fixed-seed per-terrain evaluation for one frozen Task-A Skill."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-Learned-v0"
)
parser.add_argument("--skill_id", type=int, required=True, choices=range(1, 7))
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--fixed_drive_vx",
    type=float,
    default=None,
    help="Diagnostic override for the hierarchy's frozen traversal command.",
)
parser.add_argument(
    "--only_levels",
    default="",
    help="Optional comma-separated terrain levels forced across the batch.",
)
parser.add_argument(
    "--override_checkpoint",
    type=Path,
    default=None,
    help="Diagnostic: route every frozen Skill to one compatible 53D->16D actor.",
)
parser.add_argument("--out_csv", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
if args.override_checkpoint is not None:
    checkpoint = str(args.override_checkpoint.resolve())
    cfg.actions.base_executor.forward_checkpoint = checkpoint
    cfg.actions.base_executor.slope_checkpoint = checkpoint
    cfg.actions.base_executor.stairs_checkpoint = checkpoint
    cfg.actions.base_executor.left_checkpoint = checkpoint
    cfg.actions.base_executor.right_checkpoint = checkpoint
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.terrain.max_init_terrain_level = 14
cfg.seed = int(args.seed)
if args.fixed_drive_vx is not None:
    cfg.actions.hierarchy.fixed_drive_vx = float(args.fixed_drive_vx)
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]

try:
    if args.only_levels:
        requested_levels = tuple(
            int(value) for value in args.only_levels.split(",") if value.strip()
        )
        if not requested_levels or any(value < 0 or value > 14 for value in requested_levels):
            raise ValueError("--only_levels must be a comma-separated subset of 0..14")
        terrain = base.scene.terrain
        assigned = torch.tensor(
            [requested_levels[index % len(requested_levels)] for index in range(base.num_envs)],
            dtype=terrain.terrain_levels.dtype,
            device=base.device,
        )
        terrain.terrain_levels[:] = assigned
        terrain.env_origins[:] = terrain.terrain_origins[
            assigned, terrain.terrain_types
        ]
        env.reset()
    env.get_observations()
    initial_x = robot.data.root_pos_w[:, 0].clone()
    initial_yaw = torch.atan2(
        2.0
        * (
            robot.data.root_quat_w[:, 0] * robot.data.root_quat_w[:, 3]
            + robot.data.root_quat_w[:, 1] * robot.data.root_quat_w[:, 2]
        ),
        1.0
        - 2.0
        * (
            robot.data.root_quat_w[:, 2].square()
            + robot.data.root_quat_w[:, 3].square()
        ),
    )
    initial_levels = base.scene.terrain.terrain_levels.clone().reshape(-1)
    maximum_progress = torch.zeros(base.num_envs, device=base.device)
    sum_vx = torch.zeros_like(maximum_progress)
    sum_wz = torch.zeros_like(maximum_progress)
    max_tilt = torch.zeros_like(maximum_progress)
    max_wheel_velocity = torch.zeros_like(maximum_progress)
    max_wheel_target = torch.zeros_like(maximum_progress)
    wheel_velocity_samples = torch.full(
        (base.num_envs, int(args.steps), 4),
        torch.nan,
        device=base.device,
    )
    wheel_target_samples = torch.full_like(wheel_velocity_samples, torch.nan)
    first_done_step = torch.full(
        (base.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    failed = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    completed = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    active = torch.ones_like(failed)
    action_dim = int(base.action_manager.action.shape[1])
    actions = torch.full((base.num_envs, action_dim), -1.0, device=base.device)
    task_id = 0 if args.skill_id == 1 else (2 if args.skill_id in (3, 4) else 1)
    actions[:, task_id] = 1.0
    actions[:, 4 + args.skill_id] = 1.0
    actions[:, -2:] = -1.0
    wheel_ids = []
    for wheel_names in (
        ["FL_foot_wheel_joint", "FR_foot_wheel_joint", "RL_foot_wheel_joint", "RR_foot_wheel_joint"],
        ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"],
    ):
        try:
            candidate_ids, _ = robot.find_joints(wheel_names, preserve_order=True)
        except ValueError:
            continue
        if len(candidate_ids) == 4:
            wheel_ids = candidate_ids
            break
    if len(wheel_ids) != 4:
        raise RuntimeError("Could not resolve the four B2-W wheel joints")

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            _, _, dones, _ = env.step(actions)
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        wheel_velocity_all = robot.data.joint_vel[:, wheel_ids].abs()
        wheel_velocity_samples[before, step, :] = wheel_velocity_all[before]
        wheel_velocity = wheel_velocity_all.amax(dim=1)
        max_wheel_velocity[before] = torch.maximum(
            max_wheel_velocity[before], wheel_velocity[before]
        )
        target = getattr(base, "tandem_hrl_wheel_velocity_target", None)
        if torch.is_tensor(target):
            wheel_target_samples[before, step, :] = target[before].abs()
            target_max = target.abs().amax(dim=1)
            max_wheel_target[before] = torch.maximum(
                max_wheel_target[before], target_max[before]
            )
        sum_vx[before] += robot.data.root_lin_vel_b[before, 0]
        sum_wz[before] += robot.data.root_ang_vel_b[before, 2]
        progress = robot.data.root_pos_w[:, 0] - initial_x
        maximum_progress[before] = torch.maximum(
            maximum_progress[before], progress[before]
        )
        newly_done = before & dones.bool()
        reached = base.termination_manager.get_term("reached").bool()
        completed |= newly_done & reached
        failed |= (
            newly_done
            & ~base.termination_manager.time_outs.bool()
            & ~reached
        )
        first_done_step[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    rows = []
    wheel_velocity_flat = wheel_velocity_samples.reshape(base.num_envs, -1)
    wheel_target_flat = wheel_target_samples.reshape(base.num_envs, -1)
    wheel_velocity_p95 = torch.nanquantile(wheel_velocity_flat, 0.95, dim=1)
    wheel_velocity_p99 = torch.nanquantile(wheel_velocity_flat, 0.99, dim=1)
    wheel_target_p99 = torch.nanquantile(wheel_target_flat, 0.99, dim=1)
    for env_id in range(base.num_envs):
        duration = max(int(first_done_step[env_id].item()), 1)
        row = {
            "seed": args.seed,
            "env_id": env_id,
            "skill_id": args.skill_id,
            "terrain_level": int(initial_levels[env_id].item()),
            "steps_survived": duration,
            "failed": int(failed[env_id].item()),
            "completed": int(completed[env_id].item()),
            "max_progress_m": float(maximum_progress[env_id].item()),
            "mean_vx_mps": float(sum_vx[env_id].item() / duration),
            "mean_wz_radps": float(sum_wz[env_id].item() / duration),
            "max_tilt_rad": float(max_tilt[env_id].item()),
            "max_wheel_velocity_radps": float(max_wheel_velocity[env_id].item()),
            "wheel_velocity_p95_radps": float(wheel_velocity_p95[env_id].item()),
            "wheel_velocity_p99_radps": float(wheel_velocity_p99[env_id].item()),
            "max_wheel_target_radps": float(max_wheel_target[env_id].item()),
            "wheel_target_p99_radps": float(wheel_target_p99[env_id].item()),
        }
        if args.skill_id in (3, 4):
            signed_wz = row["mean_wz_radps"] * (1.0 if args.skill_id == 3 else -1.0)
            row["pass"] = int(
                not row["failed"]
                and (row["steps_survived"] == int(args.steps) or row["completed"])
                and signed_wz >= 0.15
                and row["max_tilt_rad"] <= 0.35
            )
        else:
            terrain_level = row["terrain_level"]
            # A 0.39--0.40 Task-A grade implies about 0.37--0.38 rad of
            # surface-relative body pitch.  Use a terrain-aware stability
            # margin below the environment's 0.65 rad termination threshold.
            tilt_limit = 0.60 if 6 <= terrain_level <= 13 else 0.35
            row["pass"] = int(
                not row["failed"]
                and (row["steps_survived"] == int(args.steps) or row["completed"])
                and row["max_progress_m"] >= 1.0
                and row["mean_vx_mps"] >= 0.08
                and row["max_tilt_rad"] <= tilt_limit
            )
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passes = sum(row["pass"] for row in rows)
    failures = sum(row["failed"] for row in rows)
    print(
        "TASK_A_SKILL_SEGMENTS status=0 "
        f"skill={args.skill_id} seed={args.seed} pass={passes}/{base.num_envs} "
        f"failures={failures} min_progress={min(r['max_progress_m'] for r in rows):.4f} "
        f"vx_mean={sum(r['mean_vx_mps'] for r in rows)/len(rows):.4f} "
        f"wz_mean={sum(r['mean_wz_radps'] for r in rows)/len(rows):.4f} "
        f"max_tilt={max(r['max_tilt_rad'] for r in rows):.4f} "
        f"max_wheel={max(r['max_wheel_velocity_radps'] for r in rows):.4f} "
        f"out={args.out_csv}",
        flush=True,
    )
finally:
    env.close()
    app.close()
