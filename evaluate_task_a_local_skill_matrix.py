"""Fixed-seed local terrain matrix for the frozen Task-A Skill bank."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRouteGrounded-v0"
)
parser.add_argument(
    "--skill_id",
    type=int,
    default=0,
    choices=(0, 1, 2, 5),
    help="Force one Skill, or 0 to compare Skills 1/2/5 in one batched run.",
)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--reset_x_min", type=float, default=0.0)
parser.add_argument("--reset_x_max", type=float, default=3.5)
parser.add_argument("--reset_y_min", type=float, default=-0.20)
parser.add_argument("--reset_y_max", type=float, default=0.20)
parser.add_argument(
    "--skill_checkpoint",
    type=Path,
    default=None,
    help="Optional compatible low-level checkpoint for the forced Skill slot.",
)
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
cfg.seed = int(args.seed)
cfg.scene.num_envs = int(args.num_envs)
if args.skill_checkpoint is not None:
    if args.skill_id == 2:
        cfg.actions.base_executor.slope_checkpoint = str(
            args.skill_checkpoint.resolve()
        )
    elif args.skill_id == 5:
        cfg.actions.base_executor.stairs_checkpoint = str(
            args.skill_checkpoint.resolve()
        )
    else:
        raise ValueError("--skill_checkpoint requires --skill_id 2 or 5")
# Put every Skill on the same structure-rich local distribution used by the
# terrain selector instead of spending the short probe on approach flats.
cfg.events.reset_root.params["pose_range"]["x"] = (
    float(args.reset_x_min),
    float(args.reset_x_max),
)
cfg.events.reset_root.params["pose_range"]["y"] = (
    float(args.reset_y_min),
    float(args.reset_y_max),
)
cfg.events.reset_root.params["pose_range"]["yaw"] = (-0.03, 0.03)
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]
wheel_joint_ids, _ = robot.find_joints(
    list(cfg.actions.base_executor.wheel_joint_names), preserve_order=True
)

try:
    env.reset()
    levels = base.scene.terrain.terrain_levels.reshape(-1).clone().long()
    start_x = robot.data.root_pos_w[:, 0].clone()
    start_y = (
        robot.data.root_pos_w[:, 1] - base.scene.env_origins[:, 1]
    ).clone()
    max_x = start_x.clone()
    active = torch.ones(args.num_envs, dtype=torch.bool, device=base.device)
    failed = torch.zeros_like(active)
    active_history: list[torch.Tensor] = []
    wheel_velocity_history: list[torch.Tensor] = []
    actions = torch.full((args.num_envs, 16), -1.0, device=base.device)
    env_ids = torch.arange(args.num_envs, device=base.device)
    if args.skill_id == 0:
        skill_ids = torch.tensor((1, 2, 5), device=base.device)[env_ids % 3]
    else:
        skill_ids = torch.full(
            (args.num_envs,), args.skill_id, device=base.device, dtype=torch.long
        )
    task_ids = torch.where(skill_ids == 1, 0, 1)
    actions[env_ids, task_ids] = 1.0
    actions[env_ids, 4 + skill_ids] = 1.0

    for _ in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            _, _, dones, _ = env.step(actions)
        active_history.append(before)
        wheel_velocity_history.append(
            robot.data.joint_vel[:, wheel_joint_ids].abs().clone()
        )
        max_x[before] = torch.maximum(
            max_x[before], robot.data.root_pos_w[before, 0]
        )
        newly_done = before & dones.bool()
        reached = base.termination_manager.get_term("reached").bool()
        timeout = base.termination_manager.time_outs.bool()
        failed |= newly_done & ~reached & ~timeout
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    progress = max_x - start_x
    active_steps = torch.stack(active_history)
    wheel_velocity = torch.stack(wheel_velocity_history)
    for skill_id in (1, 2, 5):
        if args.skill_id not in (0, skill_id):
            continue
        skill_mask = skill_ids == skill_id
        count = int(skill_mask.sum().item())
        failures = int(failed[skill_mask].sum().item())
        wheel_mask = active_steps[:, skill_mask]
        skill_wheel_velocity = wheel_velocity[:, skill_mask][wheel_mask]
        print(
            "TASK_A_LOCAL_SKILL_SUMMARY "
            f"skill={skill_id} n={count} "
            f"failure_rate={failures / count:.6f} "
            f"progress_mean={progress[skill_mask].mean().item():.6f} "
            f"progress_min={progress[skill_mask].min().item():.6f} "
            f"wheel_p99={torch.quantile(skill_wheel_velocity, 0.99).item():.6f} "
            f"wheel_max={skill_wheel_velocity.max().item():.6f}",
            flush=True,
        )
        for group_name, group_levels in (
            ("ordinary", (0, 1, 2, 3, 4, 5, 6, 8, 14)),
            ("inverted_exit", (7, 9, 11, 13)),
            ("regular_stairs", (10, 12)),
        ):
            level_mask = torch.zeros_like(skill_mask)
            for level in group_levels:
                level_mask |= levels == level
            group_mask = skill_mask & level_mask
            count = int(group_mask.sum().item())
            if count == 0:
                continue
            failures = int(failed[group_mask].sum().item())
            group_wheel_mask = active_steps[:, group_mask]
            group_wheel_velocity = wheel_velocity[:, group_mask][
                group_wheel_mask
            ]
            print(
                "TASK_A_LOCAL_SKILL_GROUP "
                f"skill={skill_id} group={group_name} n={count} "
                f"failure_rate={failures / count:.6f} "
                f"progress_mean={progress[group_mask].mean().item():.6f} "
                f"progress_min={progress[group_mask].min().item():.6f} "
                f"wheel_p99={torch.quantile(group_wheel_velocity, 0.99).item():.6f} "
                f"wheel_max={group_wheel_velocity.max().item():.6f}",
                flush=True,
            )
        for lateral_name, lateral_mask in (
            ("center_abs_y_lt2", start_y.abs() < 2.0),
            (
                "mid_abs_y_2to5",
                (start_y.abs() >= 2.0) & (start_y.abs() < 5.0),
            ),
            (
                "outer_abs_y_5to7",
                (start_y.abs() >= 5.0) & (start_y.abs() < 7.0),
            ),
            ("edge_abs_y_ge7", start_y.abs() >= 7.0),
        ):
            mask = skill_mask & lateral_mask
            count = int(mask.sum().item())
            if count == 0:
                continue
            failures = int(failed[mask].sum().item())
            print(
                "TASK_A_LOCAL_SKILL_LATERAL "
                f"skill={skill_id} group={lateral_name} n={count} "
                f"failure_rate={failures / count:.6f} "
                f"progress_mean={progress[mask].mean().item():.6f} "
                f"progress_min={progress[mask].min().item():.6f}",
                flush=True,
            )
            for terrain_name, terrain_levels in (
                ("inverted_exit", (7, 9, 11, 13)),
                ("regular_stairs", (10, 12)),
            ):
                terrain_mask = torch.zeros_like(skill_mask)
                for terrain_level in terrain_levels:
                    terrain_mask |= levels == terrain_level
                crossed_mask = mask & terrain_mask
                crossed_count = int(crossed_mask.sum().item())
                if crossed_count == 0:
                    continue
                crossed_failures = int(failed[crossed_mask].sum().item())
                print(
                    "TASK_A_LOCAL_SKILL_LATERAL_TERRAIN "
                    f"skill={skill_id} lateral={lateral_name} "
                    f"terrain={terrain_name} n={crossed_count} "
                    f"failure_rate={crossed_failures / crossed_count:.6f} "
                    f"progress_mean={progress[crossed_mask].mean().item():.6f} "
                    f"progress_min={progress[crossed_mask].min().item():.6f}",
                    flush=True,
                )
        for level in range(15):
            mask = skill_mask & (levels == level)
            count = int(mask.sum().item())
            if count == 0:
                continue
            failures = int(failed[mask].sum().item())
            print(
                "TASK_A_LOCAL_SKILL "
                f"skill={skill_id} level={level} n={count} "
                f"failure_rate={failures / count:.6f} "
                f"progress_mean={progress[mask].mean().item():.6f} "
                f"progress_min={progress[mask].min().item():.6f}",
                flush=True,
            )
finally:
    env.close()
    app.close()
