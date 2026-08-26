"""Outcome-based deterministic evaluation for the learned B2-W HIM terrain Skill."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoStairsTransferSkill-v0",
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--dreamwaq_teacher_checkpoint", type=Path)
parser.add_argument(
    "--teacher_leg_blend",
    type=float,
    default=0.0,
    help="Training/probe-only M20 leg blend; zero is the deployable baseline.",
)
parser.add_argument(
    "--teacher_wheel_blend",
    type=float,
    default=0.0,
    help="Training/probe-only M20 wheel blend; zero retains B2-W locomotion.",
)
parser.add_argument(
    "--teacher_action_clip",
    type=float,
    default=1.5,
    help="Absolute source-policy coordinate limit before blending.",
)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--minimum_traversal_progress_m", type=float, default=3.0)
parser.add_argument("--maximum_traversal_tilt_rad", type=float, default=0.65)
parser.add_argument(
    "--maximum_wheel_p99_radps",
    type=float,
    default=12.0,
    help=(
        "Conservative diagnostic line from the accepted flat B2-W reference; "
        "this is not a physical failure gate for stair traversal."
    ),
)
parser.add_argument(
    "--maximum_wheel_velocity_radps",
    type=float,
    default=50.0,
    help=(
        "B2-W physical wheel-speed gate. The 50 rad/s default is the Unitree "
        "published maximum and matches the public B2-W Isaac actuator config."
    ),
)
parser.add_argument(
    "--wheel_action_clip",
    type=float,
    default=None,
    help="Optional symmetric policy-coordinate safety clip for wheel actions.",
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
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.him_actor_critic import (  # noqa: E402
    TANDEMHIMActorCritic,
    TANDEMPerceptiveHIMActorCritic,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.him_ppo import (  # noqa: E402
    TANDEMHIMPPO,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.dreamwaq_m20_teacher import (  # noqa: E402
    DreamWaQM20Teacher,
    M20_LEG_ACTION_IDS,
    M20_WHEEL_ACTION_IDS,
)
import rsl_rl.runners.on_policy_runner as rsl_runner_module  # noqa: E402


setattr(rsl_runner_module, "TANDEMHIMActorCritic", TANDEMHIMActorCritic)
setattr(
    rsl_runner_module,
    "TANDEMPerceptiveHIMActorCritic",
    TANDEMPerceptiveHIMActorCritic,
)
setattr(rsl_runner_module, "TANDEMHIMPPO", TANDEMHIMPPO)


class HIMActionOrderVecEnvWrapper(RslRlVecEnvWrapper):
    """Convert the upstream interleaved policy order to the B2-W manager order."""

    def step(self, actions: torch.Tensor):
        order = (4, 5, 6, 0, 1, 2, 12, 13, 14, 8, 9, 10, 7, 3, 15, 11)
        return super().step(actions[:, order])


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.tandem_himloco_source_noise = False
if args.wheel_action_clip is not None:
    clip = float(args.wheel_action_clip)
    if clip <= 0.0:
        raise ValueError("wheel_action_clip must be positive")
    cfg.actions.wheel_vel.clip = {".*": (-clip, clip)}
raw = gym.make(args.task, cfg=cfg)
env = HIMActionOrderVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]
runner = OnPolicyRunner(
    env,
    runner_cfg.to_dict(),
    log_dir=None,
    device=runner_cfg.device,
)
runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=base.device)
teacher = None
if args.dreamwaq_teacher_checkpoint is not None:
    teacher = DreamWaQM20Teacher()
    teacher.load_public_checkpoint(args.dreamwaq_teacher_checkpoint)
    teacher.to(base.device)
for option_name in ("teacher_leg_blend", "teacher_wheel_blend"):
    value = float(getattr(args, option_name))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{option_name} must be in [0, 1]")
if (args.teacher_leg_blend > 0.0 or args.teacher_wheel_blend > 0.0) and teacher is None:
    raise ValueError("teacher blending requires --dreamwaq_teacher_checkpoint")

try:
    observations = env.get_observations()
    initial_position = robot.data.root_pos_w.clone()
    initial_local_x = initial_position[:, 0] - base.scene.env_origins[:, 0]
    initial_hits_z = base.scene["height_scanner"].data.ray_hits_w[..., 2]
    initial_scan = initial_hits_z.reshape(base.num_envs, 17, 11)
    initial_center_height = torch.nanmedian(
        initial_scan[:, 7:10, :].reshape(base.num_envs, -1), dim=1
    ).values
    initial_ahead_height = torch.nanmedian(
        initial_scan[:, 10:17, :].reshape(base.num_envs, -1), dim=1
    ).values
    initial_ahead_delta = torch.nan_to_num(
        initial_ahead_height - initial_center_height,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    maximum_ahead_delta = initial_ahead_delta.clone()
    minimum_ahead_delta = initial_ahead_delta.clone()
    maximum_center_terrain_gain = torch.zeros(
        base.num_envs, device=base.device
    )
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    failed = torch.zeros_like(active)
    first_done_step = torch.full(
        (base.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    maximum_progress = torch.zeros(base.num_envs, device=base.device)
    maximum_local_x = initial_local_x.clone()
    maximum_height_gain = torch.zeros_like(maximum_progress)
    maximum_tilt = torch.zeros_like(maximum_progress)
    sum_vx = torch.zeros_like(maximum_progress)
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    wheel_samples = torch.full(
        (base.num_envs, int(args.steps), 4),
        torch.nan,
        device=base.device,
    )

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            actions = policy(observations)
            if teacher is not None and (
                args.teacher_leg_blend > 0.0 or args.teacher_wheel_blend > 0.0
            ):
                teacher_actions = teacher(observations["policy"]).clamp(
                    -float(args.teacher_action_clip),
                    float(args.teacher_action_clip),
                )
                leg_ids = torch.as_tensor(
                    M20_LEG_ACTION_IDS, device=actions.device, dtype=torch.long
                )
                blend = float(args.teacher_leg_blend)
                actions[:, leg_ids] = (
                    (1.0 - blend) * actions[:, leg_ids]
                    + blend * teacher_actions[:, leg_ids]
                )
                teacher_wheel_ids = torch.as_tensor(
                    M20_WHEEL_ACTION_IDS, device=actions.device, dtype=torch.long
                )
                wheel_blend = float(args.teacher_wheel_blend)
                actions[:, teacher_wheel_ids] = (
                    (1.0 - wheel_blend) * actions[:, teacher_wheel_ids]
                    + wheel_blend * teacher_actions[:, teacher_wheel_ids]
                )
            observations, _, dones, _ = env.step(actions)
        displacement = robot.data.root_pos_w - initial_position
        progress = displacement[:, 0]
        local_x = robot.data.root_pos_w[:, 0] - base.scene.env_origins[:, 0]
        height_gain = displacement[:, 2]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        maximum_progress[before] = torch.maximum(
            maximum_progress[before], progress[before]
        )
        maximum_local_x[before] = torch.maximum(
            maximum_local_x[before], local_x[before]
        )
        maximum_height_gain[before] = torch.maximum(
            maximum_height_gain[before], height_gain[before]
        )
        maximum_tilt[before] = torch.maximum(maximum_tilt[before], tilt[before])
        hits_z = base.scene["height_scanner"].data.ray_hits_w[..., 2]
        scan = hits_z.reshape(base.num_envs, 17, 11)
        center_height = torch.nanmedian(
            scan[:, 7:10, :].reshape(base.num_envs, -1), dim=1
        ).values
        center_terrain_gain = torch.nan_to_num(
            center_height - initial_center_height,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        maximum_center_terrain_gain[before] = torch.maximum(
            maximum_center_terrain_gain[before], center_terrain_gain[before]
        )
        ahead_height = torch.nanmedian(
            scan[:, 10:17, :].reshape(base.num_envs, -1), dim=1
        ).values
        ahead_delta = torch.nan_to_num(
            ahead_height - center_height,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        maximum_ahead_delta[before] = torch.maximum(
            maximum_ahead_delta[before], ahead_delta[before]
        )
        minimum_ahead_delta[before] = torch.minimum(
            minimum_ahead_delta[before], ahead_delta[before]
        )
        sum_vx[before] += robot.data.root_lin_vel_b[before, 0]
        wheel_samples[before, step] = robot.data.joint_vel[:, wheel_ids][before].abs()
        newly_done = before & dones.bool()
        failed |= newly_done & ~base.termination_manager.time_outs.bool()
        first_done_step[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    flattened_wheels = wheel_samples.reshape(base.num_envs, -1)
    wheel_p95 = torch.nanquantile(flattened_wheels, 0.95, dim=1)
    wheel_p99 = torch.nanquantile(flattened_wheels, 0.99, dim=1)
    wheel_max = torch.nan_to_num(flattened_wheels, nan=0.0).amax(dim=1)
    terrain_types = base.scene.terrain.terrain_types.reshape(-1)
    terrain_levels = base.scene.terrain.terrain_levels.reshape(-1)
    rows = []
    for env_id in range(base.num_envs):
        duration = max(int(first_done_step[env_id].item()), 1)
        row = {
            "seed": int(args.seed),
            "env_id": env_id,
            "terrain_type": int(terrain_types[env_id].item()),
            "terrain_level": int(terrain_levels[env_id].item()),
            "initial_ahead_height_delta_m": float(
                initial_ahead_delta[env_id].item()
            ),
            "maximum_ahead_height_delta_m": float(
                maximum_ahead_delta[env_id].item()
            ),
            "minimum_ahead_height_delta_m": float(
                minimum_ahead_delta[env_id].item()
            ),
            "steps_survived": duration,
            "failed": int(failed[env_id].item()),
            "initial_local_x_m": float(initial_local_x[env_id].item()),
            "maximum_local_x_m": float(maximum_local_x[env_id].item()),
            "maximum_center_terrain_gain_m": float(
                maximum_center_terrain_gain[env_id].item()
            ),
            "max_progress_m": float(maximum_progress[env_id].item()),
            "max_height_gain_m": float(maximum_height_gain[env_id].item()),
            "mean_vx_mps": float(sum_vx[env_id].item() / duration),
            "max_tilt_rad": float(maximum_tilt[env_id].item()),
            "wheel_velocity_p95_radps": float(wheel_p95[env_id].item()),
            "wheel_velocity_p99_radps": float(wheel_p99[env_id].item()),
            "max_wheel_velocity_radps": float(wheel_max[env_id].item()),
        }
        row["lift_progress_probe_pass"] = int(
            not row["failed"]
            and row["max_progress_m"] >= 0.20
            and row["max_height_gain_m"] >= 0.012
            and row["max_tilt_rad"] <= 0.45
        )
        row["first_riser_pass"] = int(
            not row["failed"]
            and row["maximum_local_x_m"] >= 1.50
            and row["maximum_center_terrain_gain_m"] >= 0.025
            and row["max_tilt_rad"] <= 0.50
        )
        row["geometric_traversal_pass"] = int(
            not row["failed"]
            and row["max_progress_m"] >= args.minimum_traversal_progress_m
            and row["max_tilt_rad"] <= args.maximum_traversal_tilt_rad
        )
        row["conservative_flat_p99_pass"] = int(
            row["wheel_velocity_p99_radps"] <= args.maximum_wheel_p99_radps
        )
        row["hardware_wheel_limit_pass"] = int(
            row["max_wheel_velocity_radps"]
            <= args.maximum_wheel_velocity_radps
        )
        row["traversal_pass"] = int(
            row["geometric_traversal_pass"]
            and row["hardware_wheel_limit_pass"]
        )
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    first_riser_passes = sum(row["first_riser_pass"] for row in rows)
    geometric_passes = sum(row["geometric_traversal_pass"] for row in rows)
    traversal_passes = sum(row["traversal_pass"] for row in rows)
    conservative_p99_passes = sum(
        row["conservative_flat_p99_pass"] for row in rows
    )
    hardware_wheel_passes = sum(row["hardware_wheel_limit_pass"] for row in rows)
    failures = sum(row["failed"] for row in rows)
    print(
        "HIMLOCO_TASK_A_STAIRS "
        f"seed={args.seed} first_riser_pass={first_riser_passes}/{len(rows)} "
        f"geometric_traversal_pass={geometric_passes}/{len(rows)} "
        f"traversal_pass={traversal_passes}/{len(rows)} failures={failures} "
        f"conservative_p99_pass={conservative_p99_passes}/{len(rows)} "
        f"hardware_wheel_pass={hardware_wheel_passes}/{len(rows)} "
        f"progress_mean={sum(r['max_progress_m'] for r in rows)/len(rows):.4f} "
        f"height_mean={sum(r['max_height_gain_m'] for r in rows)/len(rows):.4f} "
        f"tilt_max={max(r['max_tilt_rad'] for r in rows):.4f} "
        f"wheel_p99_max={max(r['wheel_velocity_p99_radps'] for r in rows):.4f} "
        f"out={args.out_csv}",
        flush=True,
    )
finally:
    env.close()
    app.close()
