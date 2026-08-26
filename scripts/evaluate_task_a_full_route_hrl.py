"""Frozen-policy, fixed-seed evaluation for the learned Task-A hierarchy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRoute-Eval-v0",
)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=72000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--start_x_offset", type=float)
parser.add_argument("--yaw_threshold", type=float, default=0.10)
parser.add_argument("--trace_every", type=int, default=1000)
parser.add_argument("--out_csv", type=Path, required=True)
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


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.seed = int(args.seed)
if args.start_x_offset is not None:
    cfg.events.reset_root.params["pose_range"]["x"] = (
        float(args.start_x_offset), float(args.start_x_offset)
    )
cfg.scene.num_envs = int(args.num_envs)
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(
    env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device
)
runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base = env.unwrapped
robot = base.scene["robot"]

try:
    obs = env.get_observations()
    num_skills = int(cfg.actions.hierarchy.num_skill_options)
    initial_x = robot.data.root_pos_w[:, 0].clone()
    max_x = initial_x.clone()
    max_tilt = torch.zeros(args.num_envs, device=base.device)
    max_abs_y = robot.data.root_pos_w[:, 1].abs().clone()
    max_abs_yaw = torch.zeros(args.num_envs, device=base.device)
    active = torch.ones(args.num_envs, dtype=torch.bool, device=base.device)
    succeeded = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    timed_out = torch.zeros_like(active)
    bad_contact_done = torch.zeros_like(active)
    tilt_done = torch.zeros_like(active)
    end_step = torch.full(
        (args.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    task_counts = torch.zeros(4, dtype=torch.long, device=base.device)
    skill_counts = torch.zeros(num_skills, dtype=torch.long, device=base.device)
    level_skill_counts = torch.zeros(
        (15, num_skills), dtype=torch.long, device=base.device
    )
    level_task_counts = torch.zeros(
        (15, 4), dtype=torch.long, device=base.device
    )
    level_height_range_sums = torch.zeros(
        15, dtype=torch.float64, device=base.device
    )
    level_height_range_max = torch.zeros(
        15, dtype=torch.float64, device=base.device
    )
    level_height_range_samples = torch.zeros(
        15, dtype=torch.long, device=base.device
    )
    local_terrain_task_counts = torch.zeros(
        (2, 4), dtype=torch.long, device=base.device
    )
    local_terrain_task_candidate_counts = torch.zeros(
        (2, 4), dtype=torch.long, device=base.device
    )
    yaw_skill_counts = torch.zeros(
        (3, num_skills), dtype=torch.long, device=base.device
    )
    yaw_task_counts = torch.zeros(
        (3, 4), dtype=torch.long, device=base.device
    )
    yaw_task_candidate_counts = torch.zeros(
        (3, 4), dtype=torch.long, device=base.device
    )
    yaw_task_probability_sums = torch.zeros(
        (3, 4), dtype=torch.float64, device=base.device
    )
    yaw_task_probability_samples = torch.zeros(
        3, dtype=torch.long, device=base.device
    )
    task_switches = 0
    skill_switches = 0
    task_termination_positive = 0
    skill_termination_positive = 0
    task_termination_eligible_positive = 0
    skill_termination_eligible_positive = 0
    task_termination_eligible_samples = 0
    skill_termination_eligible_samples = 0
    task_forced_decisions = 0
    skill_forced_decisions = 0
    active_samples = 0
    wheel_velocity_samples: list[torch.Tensor] = []
    wheel_target_samples: list[torch.Tensor] = []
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
            raw_actor_obs = policy_nn.get_actor_obs(obs)
            actor_obs = policy_nn.actor_obs_normalizer(raw_actor_obs)
            task_logits, _, _, _ = policy_nn._actor_outputs(
                actor_obs, raw_actor_obs
            )
            task_probabilities = torch.softmax(
                task_logits + policy_nn.task_logit_mask, dim=-1
            )
            action = policy(obs)
            task_dwell_before = base.tandem_hrl_task_dwell.clone()
            skill_dwell_before = base.tandem_hrl_skill_dwell.clone()
            task_positive = action[:, -2] > 0.0
            skill_positive = action[:, -1] > 0.0
            task_eligible = (
                task_dwell_before >= int(cfg.actions.hierarchy.min_task_dwell)
            ) & (
                task_dwell_before < int(cfg.actions.hierarchy.max_task_dwell)
            )
            skill_eligible = (
                skill_dwell_before >= int(cfg.actions.hierarchy.min_skill_dwell)
            ) & (
                skill_dwell_before < int(cfg.actions.hierarchy.max_skill_dwell)
            )
            task_termination_positive += int((task_positive & before).sum())
            skill_termination_positive += int((skill_positive & before).sum())
            task_termination_eligible_positive += int(
                (task_positive & task_eligible & before).sum()
            )
            skill_termination_eligible_positive += int(
                (skill_positive & skill_eligible & before).sum()
            )
            task_termination_eligible_samples += int(
                (task_eligible & before).sum()
            )
            skill_termination_eligible_samples += int(
                (skill_eligible & before).sum()
            )
            task_forced_decisions += int(
                (
                    (task_dwell_before >= int(cfg.actions.hierarchy.max_task_dwell))
                    & before
                ).sum()
            )
            skill_forced_decisions += int(
                (
                    (skill_dwell_before >= int(cfg.actions.hierarchy.max_skill_dwell))
                    & before
                ).sum()
            )
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)

        x = robot.data.root_pos_w[:, 0]
        max_x[before] = torch.maximum(max_x[before], x[before])
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        max_abs_y[before] = torch.maximum(
            max_abs_y[before], robot.data.root_pos_w[before, 1].abs()
        )
        quat = robot.data.root_quat_w[before]
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        max_abs_yaw[before] = torch.maximum(max_abs_yaw[before], yaw.abs())
        yaw_bin = torch.where(
            yaw < -float(args.yaw_threshold),
            torch.zeros_like(yaw, dtype=torch.long),
            torch.where(
                yaw > float(args.yaw_threshold),
                torch.full_like(yaw, 2, dtype=torch.long),
                torch.ones_like(yaw, dtype=torch.long),
            ),
        )
        yaw_skill_counts += torch.bincount(
            yaw_bin * num_skills + base.tandem_hrl_skill_id[before].to(torch.long),
            minlength=3 * num_skills,
        ).reshape(3, num_skills)
        yaw_task_counts += torch.bincount(
            yaw_bin * 4 + base.tandem_hrl_task_id[before].to(torch.long),
            minlength=3 * 4,
        ).reshape(3, 4)
        task_candidate = action[before, :4].argmax(dim=-1)
        yaw_task_candidate_counts += torch.bincount(
            yaw_bin * 4 + task_candidate, minlength=3 * 4
        ).reshape(3, 4)
        for bin_index in range(3):
            bin_mask = yaw_bin == bin_index
            yaw_task_probability_sums[bin_index] += task_probabilities[
                before
            ][bin_mask].to(torch.float64).sum(dim=0)
            yaw_task_probability_samples[bin_index] += bin_mask.sum()
        task_counts += torch.bincount(
            base.tandem_hrl_task_id[before], minlength=4
        )
        skill_counts += torch.bincount(
            base.tandem_hrl_skill_id[before], minlength=num_skills
        )
        levels = base.scene.terrain.terrain_levels.reshape(-1)[before].to(torch.long)
        height_range = (
            raw_actor_obs[before, 68:84].amax(dim=1)
            - raw_actor_obs[before, 68:84].amin(dim=1)
        ).to(torch.float64)
        level_height_range_sums.scatter_add_(0, levels, height_range)
        level_height_range_samples.scatter_add_(
            0, levels, torch.ones_like(levels)
        )
        local_adverse = (height_range > 0.05).to(torch.long)
        selected_tasks = base.tandem_hrl_task_id[before].to(torch.long)
        local_terrain_task_counts += torch.bincount(
            local_adverse * 4 + selected_tasks, minlength=2 * 4
        ).reshape(2, 4)
        local_terrain_task_candidate_counts += torch.bincount(
            local_adverse * 4 + task_candidate, minlength=2 * 4
        ).reshape(2, 4)
        for level in range(15):
            level_values = height_range[levels == level]
            if level_values.numel() > 0:
                level_height_range_max[level] = torch.maximum(
                    level_height_range_max[level], level_values.max()
                )
        selected_skills = base.tandem_hrl_skill_id[before].to(torch.long)
        level_skill_counts += torch.bincount(
            levels * num_skills + selected_skills, minlength=15 * num_skills
        ).reshape(15, num_skills)
        level_task_counts += torch.bincount(
            levels * 4 + selected_tasks, minlength=15 * 4
        ).reshape(15, 4)
        task_switches += int(base.tandem_hrl_task_switch[before].sum().item())
        skill_switches += int(base.tandem_hrl_skill_switch[before].sum().item())
        active_samples += int(before.sum().item())
        wheel_velocity_samples.append(
            robot.data.joint_vel[before][:, wheel_ids].abs().detach().cpu()
        )
        target = getattr(base, "tandem_hrl_wheel_velocity_target", None)
        if torch.is_tensor(target):
            wheel_target_samples.append(target[before].abs().detach().cpu())

        reached = base.termination_manager.get_term("reached").bool()
        bad_contact = base.termination_manager.get_term("bad_contact").bool()
        tilt_done_now = base.termination_manager.get_term("tilt").bool()
        newly_done = before & dones.bool()
        succeeded |= newly_done & reached
        timeout_now = newly_done & base.termination_manager.time_outs.bool()
        timed_out |= timeout_now & ~reached
        failed |= newly_done & ~reached & ~timeout_now
        bad_contact_done |= newly_done & bad_contact
        tilt_done |= newly_done & tilt_done_now
        end_step[newly_done] = step + 1
        active &= ~newly_done
        if args.trace_every > 0 and (
            (step + 1) % int(args.trace_every) == 0 or bool(newly_done.any().item())
        ):
            active_ids = torch.nonzero(active, as_tuple=False).flatten()
            if active_ids.numel() > 0:
                trace_id = int(active_ids[0].item())
                terrain_gradient = raw_actor_obs[trace_id, 68:84]
                terrain_gradient_csv = ",".join(
                    f"{float(value.item()):.4f}" for value in terrain_gradient
                )
                print(
                    "TASK_A_PROGRESS "
                    f"step={step + 1} env={trace_id} "
                    f"x={float(robot.data.root_pos_w[trace_id, 0].item()):.3f} "
                    f"max_progress={float((max_x[trace_id] - initial_x[trace_id]).item()):.3f} "
                    f"y={float(robot.data.root_pos_w[trace_id, 1].item()):.3f} "
                    f"yaw={float(torch.atan2(2.0 * (robot.data.root_quat_w[trace_id, 0] * robot.data.root_quat_w[trace_id, 3] + robot.data.root_quat_w[trace_id, 1] * robot.data.root_quat_w[trace_id, 2]), 1.0 - 2.0 * (robot.data.root_quat_w[trace_id, 2].square() + robot.data.root_quat_w[trace_id, 3].square())).item()):.3f} "
                    f"raw63={float(raw_actor_obs[trace_id, 63].item()):.3f} "
                    f"terrain_gradient_sum={float(terrain_gradient.sum().item()):.4f} "
                    f"terrain_gradient_min={float(terrain_gradient.min().item()):.4f} "
                    f"terrain_gradient_max={float(terrain_gradient.max().item()):.4f} "
                    f"terrain_gradient=[{terrain_gradient_csv}] "
                    f"task={int(base.tandem_hrl_task_id[trace_id].item())} "
                    f"skill={int(base.tandem_hrl_skill_id[trace_id].item())} "
                    f"task_candidate={int(action[trace_id, :4].argmax().item())} "
                    f"skill_candidate={int(action[trace_id, 4:4 + num_skills].argmax().item())} "
                    f"task_dwell={int(base.tandem_hrl_task_dwell[trace_id].item())} "
                    f"skill_dwell={int(base.tandem_hrl_skill_dwell[trace_id].item())}",
                    flush=True,
                )
            else:
                print(f"TASK_A_PROGRESS step={step + 1} all_done=1", flush=True)
        if not bool(active.any().item()):
            break

    timed_out |= active
    progress = max_x - initial_x
    wheel_velocity = torch.cat(wheel_velocity_samples).flatten()
    wheel_target = (
        torch.cat(wheel_target_samples).flatten()
        if wheel_target_samples
        else torch.zeros(1)
    )
    completed = succeeded | failed | timed_out
    row = {
        "task": args.task,
        "seed": args.seed,
        "checkpoint": str(args.checkpoint),
        "num_envs": args.num_envs,
        "completed": int(completed.sum().item()),
        "successes": int(succeeded.sum().item()),
        "failures": int(failed.sum().item()),
        "timeouts": int(timed_out.sum().item()),
        "bad_contact_failures": int(bad_contact_done.sum().item()),
        "tilt_failures": int(tilt_done.sum().item()),
        "success_rate": float(succeeded.float().mean().item()),
        "mean_end_step": float(end_step.float().mean().item()),
        "mean_progress_m": float(progress.mean().item()),
        "min_progress_m": float(progress.min().item()),
        "max_progress_m": float(progress.max().item()),
        "max_tilt_rad": float(max_tilt.max().item()),
        "max_abs_centerline_m": float(max_abs_y.max().item()),
        "max_abs_yaw_rad": float(max_abs_yaw.max().item()),
        "task_switches": task_switches,
        "skill_switches": skill_switches,
        "task_termination_positive_count": task_termination_positive,
        "skill_termination_positive_count": skill_termination_positive,
        "task_termination_positive_rate": task_termination_positive
        / max(active_samples, 1),
        "skill_termination_positive_rate": skill_termination_positive
        / max(active_samples, 1),
        "task_termination_eligible_positive_rate": (
            task_termination_eligible_positive
            / max(task_termination_eligible_samples, 1)
        ),
        "skill_termination_eligible_positive_rate": (
            skill_termination_eligible_positive
            / max(skill_termination_eligible_samples, 1)
        ),
        "task_forced_decisions": task_forced_decisions,
        "skill_forced_decisions": skill_forced_decisions,
        "wheel_velocity_p95_radps": float(torch.quantile(wheel_velocity, 0.95).item()),
        "wheel_velocity_p99_radps": float(torch.quantile(wheel_velocity, 0.99).item()),
        "wheel_velocity_max_radps": float(wheel_velocity.max().item()),
        "wheel_target_p99_radps": float(torch.quantile(wheel_target, 0.99).item()),
        "wheel_target_max_radps": float(wheel_target.max().item()),
    }
    denominator = max(active_samples, 1)
    for index, count in enumerate(task_counts.tolist()):
        row[f"task_{index}_fraction"] = count / denominator
    for index, count in enumerate(skill_counts.tolist()):
        row[f"skill_{index}_fraction"] = count / denominator
    for level in range(15):
        level_total = max(int(level_skill_counts[level].sum().item()), 1)
        for skill in range(num_skills):
            row[f"level_{level}_skill_{skill}_fraction"] = (
                int(level_skill_counts[level, skill].item()) / level_total
            )
        for task in range(4):
            row[f"level_{level}_task_{task}_fraction"] = (
                int(level_task_counts[level, task].item()) / level_total
            )
        row[f"level_{level}_height_range_mean"] = float(
            level_height_range_sums[level].item()
            / max(int(level_height_range_samples[level].item()), 1)
        )
        row[f"level_{level}_height_range_max"] = float(
            level_height_range_max[level].item()
        )
    for yaw_bin in range(3):
        yaw_total = max(int(yaw_skill_counts[yaw_bin].sum().item()), 1)
        for skill in range(num_skills):
            row[f"yaw_bin_{yaw_bin}_skill_{skill}_fraction"] = (
                int(yaw_skill_counts[yaw_bin, skill].item()) / yaw_total
            )
        task_total = max(int(yaw_task_counts[yaw_bin].sum().item()), 1)
        for task in range(4):
            row[f"yaw_bin_{yaw_bin}_task_{task}_fraction"] = (
                int(yaw_task_counts[yaw_bin, task].item()) / task_total
            )
    for terrain_bin in range(2):
        terrain_total = max(
            int(local_terrain_task_counts[terrain_bin].sum().item()), 1
        )
        for task in range(4):
            row[f"local_terrain_bin_{terrain_bin}_task_{task}_fraction"] = (
                int(local_terrain_task_counts[terrain_bin, task].item())
                / terrain_total
            )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(
        "TASK_A_FULL_ROUTE_HRL status=0 "
        f"seed={args.seed} success_rate={row['success_rate']:.4f} "
        f"successes={row['successes']}/{args.num_envs} failures={row['failures']} "
        f"timeouts={row['timeouts']} bad_contact={row['bad_contact_failures']} "
        f"tilt={row['tilt_failures']} progress_mean={row['mean_progress_m']:.4f} "
        f"max_abs_y={row['max_abs_centerline_m']:.4f} "
        f"max_abs_yaw={row['max_abs_yaw_rad']:.4f} "
        f"wheel_p99={row['wheel_velocity_p99_radps']:.4f} "
        f"wheel_max={row['wheel_velocity_max_radps']:.4f} "
        f"task_counts={task_counts.tolist()} skill_counts={skill_counts.tolist()} "
        f"level_skill_counts={level_skill_counts.tolist()} "
        f"level_task_counts={level_task_counts.tolist()} "
        f"level_height_range_means="
        f"{(level_height_range_sums / level_height_range_samples.clamp_min(1)).tolist()} "
        f"level_height_range_max={level_height_range_max.tolist()} "
        f"local_terrain_task_counts={local_terrain_task_counts.tolist()} "
        f"local_terrain_task_candidate_counts="
        f"{local_terrain_task_candidate_counts.tolist()} "
        f"yaw_skill_counts={yaw_skill_counts.tolist()} "
        f"yaw_task_counts={yaw_task_counts.tolist()} "
        f"yaw_task_candidate_counts={yaw_task_candidate_counts.tolist()} "
        f"yaw_task_probability_means="
        f"{(yaw_task_probability_sums / yaw_task_probability_samples.clamp_min(1).unsqueeze(1)).tolist()} "
        f"out={args.out_csv}",
        flush=True,
    )
finally:
    env.close()
    app.close()
