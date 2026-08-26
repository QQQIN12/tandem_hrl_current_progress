"""Fixed-seed full-course probe for one frozen Task-A locomotion Skill."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRoute-Eval-v0"
)
parser.add_argument("--skill_id", type=int, required=True, choices=range(1, 7))
parser.add_argument(
    "--base_executor_checkpoint",
    type=Path,
    help=(
        "Optional lower-level locomotion executor checkpoint override. "
        "Do not pass an upper HRL Task/Skill policy checkpoint here; when "
        "omitted, qualified Skill checkpoints come from "
        "TANDEM_ACCEPTED_B2W_SKILL_MANIFEST."
    ),
)
parser.add_argument("--start_x_offset", type=float, default=0.0)
parser.add_argument("--start_y_offset", type=float, default=0.0)
parser.add_argument("--start_yaw", type=float, default=0.0)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--report_interval", type=int, default=2000)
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
if args.base_executor_checkpoint is not None:
    checkpoint = str(args.base_executor_checkpoint.resolve())
    for name in ("forward", "slope", "stairs", "left", "right"):
        setattr(cfg.actions.base_executor, f"{name}_checkpoint", checkpoint)
cfg.events.reset_root.params["pose_range"]["x"] = (
    float(args.start_x_offset), float(args.start_x_offset)
)
cfg.events.reset_root.params["pose_range"]["y"] = (
    float(args.start_y_offset), float(args.start_y_offset)
)
cfg.events.reset_root.params["pose_range"]["yaw"] = (
    float(args.start_yaw), float(args.start_yaw)
)
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]

try:
    env.reset()
    start_pos = robot.data.root_pos_w[:, :2].clone()
    def yaw_now():
        q = robot.data.root_quat_w
        w, x, y, z = q.unbind(dim=1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    start_yaw = yaw_now().clone()
    max_abs_yaw_delta = torch.zeros(base.num_envs, device=base.device)
    vx_samples = []
    wz_samples = []
    max_progress = torch.zeros(base.num_envs, device=base.device)
    wheel_samples = []
    wheel_ids = []
    for names in (
        ["FL_foot_wheel_joint", "FR_foot_wheel_joint", "RL_foot_wheel_joint", "RR_foot_wheel_joint"],
        ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"],
    ):
        try:
            ids, _ = robot.find_joints(names, preserve_order=True)
        except ValueError:
            continue
        if len(ids) == 4:
            wheel_ids = ids
            break
    if len(wheel_ids) != 4:
        raise RuntimeError("Could not resolve B2-W wheel joints")

    num_skills = int(cfg.actions.hierarchy.num_skill_options)
    action_dim = 4 + num_skills + 4 + 2
    actions = torch.full(
        (base.num_envs, action_dim), -1.0, device=base.device
    )
    task_id = 0 if args.skill_id == 1 else (2 if args.skill_id in (3, 4) else 1)
    actions[:, task_id] = 1.0
    actions[:, 4 + args.skill_id] = 1.0
    done_reason = "step_limit"
    steps_run = 0
    for step in range(int(args.steps)):
        with torch.inference_mode():
            _, _, dones, _ = env.step(actions)
        steps_run = step + 1
        progress = robot.data.root_pos_w[:, 0] - start_pos[:, 0]
        max_progress = torch.maximum(max_progress, progress)
        yaw_delta = torch.atan2(
            torch.sin(yaw_now() - start_yaw), torch.cos(yaw_now() - start_yaw)
        )
        max_abs_yaw_delta = torch.maximum(max_abs_yaw_delta, yaw_delta.abs())
        vx_samples.append(robot.data.root_lin_vel_b[:, 0].detach().clone())
        wz_samples.append(robot.data.root_ang_vel_b[:, 2].detach().clone())
        wheel_samples.append(robot.data.joint_vel[:, wheel_ids].abs().detach().clone())
        if steps_run % int(args.report_interval) == 0:
            command = base.command_manager.get_command("locomotion")[0]
            policy_command_name = {
                1: "tandem_hrl_forward_policy_command",
                3: "tandem_hrl_left_turn_policy_command",
                4: "tandem_hrl_right_turn_policy_command",
            }.get(args.skill_id)
            policy_command = getattr(base, policy_command_name, None)
            policy_command_text = "na"
            if torch.is_tensor(policy_command):
                policy_command_text = ",".join(f"{v:.3f}" for v in policy_command[0].tolist())
            pos = robot.data.root_pos_w[0]
            print(
                "TASK_A_ROUTE_PROGRESS "
                f"step={steps_run} max_progress_mean={max_progress.mean().item():.3f} "
                f"dx={pos[0].item()-start_pos[0,0].item():.3f} "
                f"dy={pos[1].item()-start_pos[0,1].item():.3f} "
                f"yaw_delta={yaw_delta[0].item():.3f} "
                f"vx={robot.data.root_lin_vel_b[0,0].item():.3f} "
                f"wz={robot.data.root_ang_vel_b[0,2].item():.3f} "
                f"command={','.join(f'{v:.3f}' for v in command.tolist())} "
                f"policy_command={policy_command_text}",
                flush=True,
            )
        if bool(dones.any().item()):
            reasons = []
            for name in ("reached", "bad_contact", "tilt", "time_out"):
                if bool(base.termination_manager.get_term(name).any().item()):
                    reasons.append(name)
            done_reason = "+".join(reasons) if reasons else "unknown"
            break

    wheels = torch.stack(wheel_samples, dim=1).reshape(base.num_envs, -1)
    vx_trace = torch.stack(vx_samples, dim=1)
    wz_trace = torch.stack(wz_samples, dim=1)
    final_delta = robot.data.root_pos_w[:, :2] - start_pos
    final_yaw_delta = torch.atan2(
        torch.sin(yaw_now() - start_yaw), torch.cos(yaw_now() - start_yaw)
    )
    print(
        "TASK_A_FIXED_SKILL_ROUTE "
        f"skill={args.skill_id} seed={args.seed} steps={steps_run} "
        f"reason={done_reason} progress_mean={max_progress.mean().item():.4f} "
        f"final_dx={final_delta[:,0].mean().item():.4f} "
        f"final_dy={final_delta[:,1].mean().item():.4f} "
        f"final_yaw_delta={final_yaw_delta.mean().item():.4f} "
        f"max_abs_yaw_delta={max_abs_yaw_delta.max().item():.4f} "
        f"mean_vx={vx_trace.mean().item():.4f} mean_wz={wz_trace.mean().item():.4f} "
        f"wheel_p95={torch.quantile(wheels, 0.95).item():.4f} "
        f"wheel_p99={torch.quantile(wheels, 0.99).item():.4f} "
        f"wheel_max={wheels.max().item():.4f}",
        flush=True,
    )
finally:
    env.close()
    app.close()
