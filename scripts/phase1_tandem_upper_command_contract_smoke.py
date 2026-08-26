"""Deterministic smoke for the upper-command/frozen-lower HRL action graph."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TANDEM-HRL-UpperNavigationSkill-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--release_steps", type=int, default=120)
parser.add_argument("--only_scenario", default="")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--configured_safety_limit", type=float, default=3.0)
parser.add_argument("--lower_snapshot_pt", type=Path, default=None)
parser.add_argument("--out_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_UPPER_COMMAND_SMOKE_MARKER app_ready", flush=True)

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


def _tilt(robot):
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.sqrt(gravity[:, 0].square() + gravity[:, 1].square()).clamp(
            0.0, 1.0
        )
    )


def _upper_action(vx: float, wz: float) -> tuple[float, float]:
    return (vx / 0.25, wz / 0.10)


def _run_scenario(env, name: str, vx: float, wz: float):
    print(
        "TANDEM_UPPER_COMMAND_SMOKE_MARKER before_env_reset "
        f"scenario={name}",
        flush=True,
    )
    env.reset()
    print(
        "TANDEM_UPPER_COMMAND_SMOKE_MARKER after_env_reset "
        f"scenario={name}",
        flush=True,
    )
    robot = env.scene["robot"]
    wheel_ids, wheel_names = robot.find_joints(
        list(env.cfg.actions.base_executor.wheel_joint_names),
        preserve_order=True,
    )
    start_pos = robot.data.root_pos_w[:, :2].detach().clone()
    release_pos = None
    total_steps = int(args.steps) + (
        int(args.release_steps) if name == "stop_release" else 0
    )
    max_actual = torch.zeros(env.num_envs, device=env.device)
    max_target = torch.zeros_like(max_actual)
    max_joint_target = torch.zeros_like(max_actual)
    max_tilt = torch.zeros_like(max_actual)
    heading = torch.zeros_like(max_actual)
    safety = torch.zeros_like(max_actual, dtype=torch.long)
    over3_streak = torch.zeros_like(safety)
    max_over3_streak = torch.zeros_like(safety)
    over_safety_streak = torch.zeros_like(safety)
    max_over_safety_streak = torch.zeros_like(safety)
    max_command_error = torch.zeros_like(max_actual)
    trace_rows = []
    speed_trace = []
    safety_tolerance = max(
        0.10, 0.02 * float(args.configured_safety_limit)
    )
    safety_threshold = float(args.configured_safety_limit) + safety_tolerance
    sustain_duration = max(0.10, 3.0 * float(env.step_dt))
    sustain_steps = int(math.ceil(sustain_duration / float(env.step_dt)))

    for step in range(total_steps):
        current_vx = vx
        current_wz = wz
        if name == "stop_release" and step >= int(args.steps):
            if release_pos is None:
                release_pos = robot.data.root_pos_w[:, :2].detach().clone()
            current_vx = 0.0
            current_wz = 0.0
        action = torch.tensor(
            _upper_action(current_vx, current_wz),
            device=env.device,
            dtype=torch.float32,
        ).view(1, 2).repeat(env.num_envs, 1)
        if step == 0:
            print(
                "TANDEM_UPPER_COMMAND_SMOKE_MARKER before_first_step "
                f"scenario={name} action={action[0].tolist()}",
                flush=True,
            )
        _, _, terminated, truncated, _ = env.step(action)
        if step == 0 and args.lower_snapshot_pt is not None:
            lower_obs = getattr(env, "tandem_lower_policy_observation", None)
            lower_normalized = getattr(
                env, "tandem_lower_policy_normalized_observation", None
            )
            lower_action = getattr(env, "tandem_lower_policy_action", None)
            if not all(
                torch.is_tensor(value)
                for value in (lower_obs, lower_normalized, lower_action)
            ):
                raise RuntimeError("lower provider snapshot tensors unavailable")
            args.lower_snapshot_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "task": args.task,
                    "scenario": name,
                    "seed": int(args.seed),
                    "policy_obs": lower_obs[0].detach().cpu(),
                    "normalized_policy_obs": lower_normalized[0].detach().cpu(),
                    "actions": lower_action[0].detach().cpu(),
                },
                args.lower_snapshot_pt,
            )
        if step == 0:
            print(
                "TANDEM_UPPER_COMMAND_SMOKE_MARKER after_first_step "
                f"scenario={name}",
                flush=True,
            )

        expected = action.new_tensor((current_vx, 0.0, current_wz)).view(1, 3)
        packet = env.tandem_hrl_command_packet
        command_error = (packet - expected).abs().amax(dim=1)
        max_command_error = torch.maximum(max_command_error, command_error)
        actual = robot.data.joint_vel[:, wheel_ids]
        target = env.tandem_base_wheel_target
        joint_target = env.tandem_base_joint_velocity_target
        actual_peak = actual.abs().amax(dim=1)
        target_peak = target.abs().amax(dim=1)
        joint_target_peak = joint_target.abs().amax(dim=1)
        tilt = _tilt(robot)
        max_actual = torch.maximum(max_actual, actual_peak)
        max_target = torch.maximum(max_target, target_peak)
        max_joint_target = torch.maximum(max_joint_target, joint_target_peak)
        max_tilt = torch.maximum(max_tilt, tilt)
        heading += robot.data.root_ang_vel_b[:, 2] * float(env.step_dt)
        done = terminated | truncated
        safety += done.to(dtype=torch.long)
        over = actual_peak > 3.0
        over_streak = torch.where(
            over, over3_streak + 1, torch.zeros_like(over3_streak)
        )
        over3_streak = over_streak
        max_over3_streak = torch.maximum(max_over3_streak, over_streak)
        over_safety = actual_peak > safety_threshold
        over_safety_streak = torch.where(
            over_safety,
            over_safety_streak + 1,
            torch.zeros_like(over_safety_streak),
        )
        max_over_safety_streak = torch.maximum(
            max_over_safety_streak, over_safety_streak
        )
        speed_trace.append(actual_peak.detach().clone())
        if step % 5 == 0:
            trace_rows.append(
                {
                    "scenario": name,
                    "step": step,
                    "command_vx": current_vx,
                    "command_wz": current_wz,
                    "command_error": float(command_error[0].item()),
                    "actual_wheel_max": float(actual_peak[0].item()),
                    "target_wheel_max": float(target_peak[0].item()),
                    "tilt": float(tilt[0].item()),
                    "base_vx": float(robot.data.root_lin_vel_b[0, 0].item()),
                    "base_wz": float(robot.data.root_ang_vel_b[0, 2].item()),
                    "done": int(done[0].item()),
                }
            )

    final_pos = robot.data.root_pos_w[:, :2].detach().clone()
    displacement = (final_pos - start_pos).norm(dim=1)
    post_release = torch.zeros_like(max_actual)
    if release_pos is not None:
        post_release = (final_pos - release_pos).norm(dim=1)
    policy_action = env.action_manager.action
    speed_series = torch.stack(speed_trace)
    speed_p99 = torch.quantile(speed_series, 0.99, dim=0)
    over_safety_fraction = (speed_series > safety_threshold).float().mean(dim=0)
    sustained_overspeed = max_over_safety_streak >= sustain_steps
    lower_ignored = getattr(env, "tandem_leg_policy_ignored", None)
    wheel_ignored = getattr(env, "tandem_wheel_policy_ignored", None)
    lower_dims = int(env.action_manager.total_action_dim - 2)
    print(
        "TANDEM_UPPER_COMMAND_SMOKE "
        f"scenario={name} command=({vx:.3f},{wz:.3f}) steps={total_steps} status=0 "
        f"action_dim={env.action_manager.total_action_dim} lower_policy_dims={lower_dims} "
        f"wheel_ids={wheel_ids} wheel_names={wheel_names} "
        f"lower_ignored_min={float(lower_ignored.min().item()):.1f} "
        f"wheel_ignored_min={float(wheel_ignored.min().item()):.1f} "
        f"max_command_error={float(max_command_error.max().item()):.9f} "
        f"max_actual_wheel={float(max_actual.max().item()):.6f} "
        f"max_target={float(max_target.max().item()):.6f} "
        f"max_joint_target={float(max_joint_target.max().item()):.6f} "
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"heading_min={float(heading.min().item()):.6f} "
        f"heading_max={float(heading.max().item()):.6f} "
        f"max_over3_streak={int(max_over3_streak.max().item())} "
        f"safety_threshold={safety_threshold:.6f} "
        f"sustain_steps={sustain_steps} "
        f"max_speed_p99={float(speed_p99.max().item()):.6f} "
        f"max_over_safety_fraction={float(over_safety_fraction.max().item()):.6f} "
        f"max_over_safety_streak={int(max_over_safety_streak.max().item())} "
        f"sustained_overspeed_envs={int(sustained_overspeed.sum().item())} "
        f"displacement_min={float(displacement.min().item()):.6f} "
        f"displacement_max={float(displacement.max().item()):.6f} "
        f"post_release_min={float(post_release.min().item()):.6f} "
        f"post_release_max={float(post_release.max().item()):.6f} "
        f"policy_action_abs={float(policy_action.abs().max().item()):.6f}",
        flush=True,
    )
    rows = []
    for env_id in range(env.num_envs):
        rows.append(
            {
                "scenario": name,
                "seed": int(args.seed),
                "env_id": env_id,
                "command_vx": vx,
                "command_wz": wz,
                "action_dim": env.action_manager.total_action_dim,
                "lower_policy_dims": lower_dims,
                "command_error": float(max_command_error[env_id].item()),
                "displacement": float(displacement[env_id].item()),
                "post_release_drift": float(post_release[env_id].item()),
                "heading_integral": float(heading[env_id].item()),
                "max_actual_wheel": float(max_actual[env_id].item()),
                "max_target": float(max_target[env_id].item()),
                "max_joint_target": float(max_joint_target[env_id].item()),
                "max_tilt": float(max_tilt[env_id].item()),
                "max_over3_streak": int(max_over3_streak[env_id].item()),
                "configured_safety_limit": float(args.configured_safety_limit),
                "safety_threshold": safety_threshold,
                "sustain_steps": sustain_steps,
                "speed_p99": float(speed_p99[env_id].item()),
                "over_safety_fraction": float(
                    over_safety_fraction[env_id].item()
                ),
                "max_over_safety_streak": int(
                    max_over_safety_streak[env_id].item()
                ),
                "sustained_overspeed": int(
                    sustained_overspeed[env_id].item()
                ),
                "safety_rows": int(safety[env_id].item()),
                "lower_policy_ignored": float(lower_ignored[env_id].item()),
                "wheel_policy_ignored": float(wheel_ignored[env_id].item()),
            }
        )
    return rows, trace_rows


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = int(args.seed)
cfg.sim.device = args.device
cfg.commands.locomotion.debug_vis = False
cfg.commands.ee_goal.debug_vis = False
env = ManagerBasedRLEnv(cfg)
print(
    "TANDEM_UPPER_COMMAND_SMOKE_MAPPING "
    f"action_dim={env.action_manager.total_action_dim} "
    f"term_names={env.action_manager.active_terms} "
    f"task={args.task}",
    flush=True,
)
scenarios = (
    ("stand", 0.0, 0.0),
    ("forward", 0.25, 0.0),
    ("turn_plus", 0.25, 0.10),
    ("turn_minus", 0.25, -0.10),
    ("stop_release", 0.25, 0.0),
)
if args.only_scenario:
    scenarios = tuple(item for item in scenarios if item[0] == args.only_scenario)
    if not scenarios:
        raise ValueError(f"unknown scenario: {args.only_scenario}")

all_rows = []
all_trace = []
try:
    for name, vx, wz in scenarios:
        print(
            "TANDEM_UPPER_COMMAND_SMOKE_MARKER "
            f"scenario_begin={name}",
            flush=True,
        )
        rows, trace = _run_scenario(env, name, vx, wz)
        all_rows.extend(rows)
        all_trace.extend(trace)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "upper_command_contract_per_env.csv"
    trace_path = args.out_dir / "upper_command_contract_trace.csv"
    if all_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    if all_trace:
        with trace_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_trace[0]))
            writer.writeheader()
            writer.writerows(all_trace)
    print(
        "TANDEM_UPPER_COMMAND_SMOKE_ARTIFACTS "
        f"per_env={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
