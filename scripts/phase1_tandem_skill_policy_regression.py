"""Student-only fixed-command regression for a TANDEM locomotion checkpoint.

The wheel channels remain owned by the frozen BASE_V2 adapter.  The loaded
PPO policy can change only the leg/support action path, so this test isolates
whether the bounded Skill policy improves the fixed lower executor without
silently restoring wheel residual authority.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--task", type=str, default="TANDEM-HRL-LocomotionSkill-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--release_steps", type=int, default=120)
parser.add_argument("--only_scenario", type=str, default="")
parser.add_argument(
    "--frozen_leg_support",
    action="store_true",
    help="Use the explicit frozen_default leg/support action-ownership gate.",
)
parser.add_argument(
    "--zero_leg_support",
    action="store_true",
    help="Zero learned leg and support channels while retaining the checkpoint and frozen wheel path.",
)
parser.add_argument("--out_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_SKILL_POLICY_REGRESSION_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


def _command_tensor(env):
    term = env.command_manager.get_term("locomotion")
    command = getattr(term, "_command", None)
    if not torch.is_tensor(command):
        command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command) or command.shape[-1] != 3:
        raise RuntimeError("locomotion command tensor is not a 3-D tensor")
    return term, command


def _set_command(env, value):
    term, command = _command_tensor(env)
    command[:] = command.new_tensor(value).view(1, 3)
    tau_up = getattr(term, "tau_up_packet", None)
    if torch.is_tensor(tau_up) and tau_up.shape[-1] >= 14:
        tau_up[:, 12] = command[:, 0]
        tau_up[:, 13] = command[:, 2]
    hierarchy_context = getattr(term, "hierarchy_context", None)
    if torch.is_tensor(hierarchy_context) and hierarchy_context.shape[-1] >= 11:
        hierarchy_context[:, 9] = command[:, 0]
        hierarchy_context[:, 10] = command[:, 2]


def _tilt(robot):
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.sqrt(gravity[:, 0].square() + gravity[:, 1].square()).clamp(
            0.0, 1.0
        )
    )


def _run_scenario(env, base_env, policy, policy_nn, wheel_ids, name, command):
    env.reset()
    obs = env.get_observations()
    _set_command(base_env, command)
    robot = base_env.scene["robot"]
    start_pos = robot.data.root_pos_w[:, :2].detach().clone()
    release_pos = None
    total_steps = int(args.steps)
    if name == "stop_release":
        total_steps += int(args.release_steps)
    max_actual = torch.zeros(base_env.num_envs, device=base_env.device)
    max_target = torch.zeros_like(max_actual)
    max_joint_target = torch.zeros_like(max_actual)
    max_tilt = torch.zeros_like(max_actual)
    heading = torch.zeros_like(max_actual)
    safety = torch.zeros_like(max_actual, dtype=torch.long)
    over3 = torch.zeros_like(safety)
    over3_streak = torch.zeros_like(safety)
    max_over3_streak = torch.zeros_like(safety)
    policy_abs = torch.zeros_like(max_actual)
    trace_rows = []

    for step in range(total_steps):
        current = command
        if name == "stop_release" and step >= int(args.steps):
            if release_pos is None:
                release_pos = robot.data.root_pos_w[:, :2].detach().clone()
            current = (0.0, 0.0, 0.0)
        _set_command(base_env, current)
        with torch.inference_mode():
            actions = policy(obs)
            if args.zero_leg_support:
                actions[:, :12] = 0.0
                actions[:, 16:20] = 0.0
            policy_abs = torch.maximum(policy_abs, actions.abs().amax(dim=1))
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        actual = robot.data.joint_vel[:, wheel_ids]
        target = base_env.tandem_base_wheel_target
        joint_target = base_env.tandem_base_joint_velocity_target
        actual_peak = actual.abs().amax(dim=1)
        target_peak = target.abs().amax(dim=1)
        joint_target_peak = joint_target.abs().amax(dim=1)
        max_actual = torch.maximum(max_actual, actual_peak)
        max_target = torch.maximum(max_target, target_peak)
        max_joint_target = torch.maximum(max_joint_target, joint_target_peak)
        max_tilt = torch.maximum(max_tilt, _tilt(robot))
        heading += robot.data.root_ang_vel_b[:, 2] * float(base_env.step_dt)
        safety += dones.to(dtype=torch.long)
        over = actual_peak > 3.0
        over3 += over.to(dtype=torch.long)
        over3_streak = torch.where(over, over3_streak + 1, torch.zeros_like(over3_streak))
        max_over3_streak = torch.maximum(max_over3_streak, over3_streak)
        if step % 5 == 0:
            env_id = 0
            trace_rows.append(
                {
                    "scenario": name,
                    "step": step,
                    "command_vx": current[0],
                    "command_wz": current[2],
                    "actual_wheel_max": float(actual_peak[env_id].item()),
                    "target_wheel_max": float(target_peak[env_id].item()),
                    "tilt": float(_tilt(robot)[env_id].item()),
                    "base_vx": float(robot.data.root_lin_vel_b[env_id, 0].item()),
                    "base_wz": float(robot.data.root_ang_vel_b[env_id, 2].item()),
                    "done": int(dones[env_id].item()),
                }
            )

    final_pos = robot.data.root_pos_w[:, :2].detach().clone()
    displacement = (final_pos - start_pos).norm(dim=1)
    post_release = torch.zeros_like(max_actual)
    if release_pos is not None:
        post_release = (final_pos - release_pos).norm(dim=1)
    print(
        "TANDEM_SKILL_POLICY_REGRESSION "
        f"scenario={name} command={command} steps={total_steps} status=0 "
        f"safety_rows={int(safety.sum().item())} "
        f"max_actual_wheel={float(max_actual.max().item()):.6f} "
        f"max_target={float(max_target.max().item()):.6f} "
        f"max_joint_target={float(max_joint_target.max().item()):.6f} "
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"heading_min={float(heading.min().item()):.6f} "
        f"heading_max={float(heading.max().item()):.6f} "
        f"max_over3_streak={int(max_over3_streak.max().item())} "
        f"displacement_min={float(displacement.min().item()):.6f} "
        f"displacement_max={float(displacement.max().item()):.6f} "
        f"post_release_min={float(post_release.min().item()):.6f} "
        f"post_release_max={float(post_release.max().item()):.6f} "
        f"policy_abs_max={float(policy_abs.max().item()):.6f}",
        flush=True,
    )
    rows = []
    for env_id in range(base_env.num_envs):
        rows.append(
            {
                "scenario": name,
                "env_id": env_id,
                "checkpoint": str(args.checkpoint),
                "command_vx": command[0],
                "command_wz": command[2],
                "displacement": float(displacement[env_id].item()),
                "post_release_drift": float(post_release[env_id].item()),
                "heading_integral": float(heading[env_id].item()),
                "max_actual_wheel": float(max_actual[env_id].item()),
                "max_target": float(max_target[env_id].item()),
                "max_joint_target": float(max_joint_target[env_id].item()),
                "max_tilt": float(max_tilt[env_id].item()),
                "over3_samples": int(over3[env_id].item()),
                "max_over3_streak": int(max_over3_streak[env_id].item()),
                "safety_rows": int(safety[env_id].item()),
            }
        )
    return rows, trace_rows


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = 42
cfg.sim.device = runner_cfg.device
if args.frozen_leg_support:
    cfg.actions.leg_pos.leg_executor_mode = "frozen_default"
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
    list(cfg.actions.leg_pos.wheel_joint_names), preserve_order=True
)
print(
    "TANDEM_SKILL_POLICY_REGRESSION_WHEEL_MAPPING "
    f"ids={wheel_ids} names={wheel_names} action_dim={env.num_actions} "
    f"checkpoint={args.checkpoint}",
    flush=True,
)
scenarios = (
    ("stand", (0.0, 0.0, 0.0)),
    ("forward", (0.25, 0.0, 0.0)),
    ("turn_plus", (0.25, 0.0, 0.10)),
    ("turn_minus", (0.25, 0.0, -0.10)),
    ("stop_release", (0.25, 0.0, 0.0)),
)
if args.only_scenario:
    scenarios = tuple(item for item in scenarios if item[0] == args.only_scenario)
    if not scenarios:
        raise ValueError(f"unknown scenario: {args.only_scenario}")
all_rows = []
all_trace = []
try:
    for name, command in scenarios:
        print(
            "TANDEM_SKILL_POLICY_REGRESSION_MARKER "
            f"scenario_begin={name}",
            flush=True,
        )
        rows, trace = _run_scenario(
            env, base_env, policy, policy_nn, wheel_ids, name, command
        )
        all_rows.extend(rows)
        all_trace.extend(trace)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "skill_policy_regression_per_env.csv"
    trace_path = args.out_dir / "skill_policy_regression_trace.csv"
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
        "TANDEM_SKILL_POLICY_REGRESSION_ARTIFACTS "
        f"per_env={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
