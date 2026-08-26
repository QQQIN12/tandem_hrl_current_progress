"""Fixed-command student-only evaluation for a learned 12-D PureLegSkill."""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--task_id",
    type=str,
    default="TANDEM-HRL-ATEC-PureLegSkill-v0",
)
parser.add_argument("--scenario", choices=("stand", "forward", "turn"), required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--command_wz", type=float, default=0.10)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_dir", type=Path, required=True)
parser.add_argument("--exact_rough_row2", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("ATEC_PURE_LEG_EVAL_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


def _set_command(env, value: tuple[float, float, float]) -> None:
    term = env.command_manager.get_term("locomotion")
    command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command) or command.shape[-1] != 3:
        raise RuntimeError("locomotion command tensor is unavailable")
    command[:] = command.new_tensor(value).view(1, 3)


task_id = args.task_id
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.out_dir)
if args.exact_rough_row2:
    from quadruped_arm.tasks.manager_based.TANDEM_HRL.task_a_env_cfg import (
        TASK_A_ROUGH_ROW2_TERRAIN_CFG,
    )

    cfg.scene.terrain = copy.deepcopy(TASK_A_ROUGH_ROW2_TERRAIN_CFG)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.events.reset_root.params["pose_range"] = {
        "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)
    }

raw_env = gym.make(task_id, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base_env = env.unwrapped
robot = base_env.scene["robot"]
wheel_ids, _ = robot.find_joints(
    [
        "FL_foot_wheel_joint", "FR_foot_wheel_joint",
        "RL_foot_wheel_joint", "RR_foot_wheel_joint",
    ],
    preserve_order=True,
)
command = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.25, 0.0, 0.0),
    "turn": (0.0, 0.0, float(args.command_wz)),
}[args.scenario]

try:
    obs = env.get_observations()
    _set_command(base_env, command)
    start_xy = robot.data.root_pos_w[:, :2].detach().clone()
    termination_rows = torch.zeros(base_env.num_envs, dtype=torch.long, device=base_env.device)
    max_tilt = torch.zeros(base_env.num_envs, device=base_env.device)
    max_wheel_speed = torch.zeros_like(max_tilt)
    vx_sum = torch.zeros_like(max_tilt)
    vx_abs_error_sum = torch.zeros_like(max_tilt)
    wz_sum = torch.zeros_like(max_tilt)
    wz_abs_error_sum = torch.zeros_like(max_tilt)
    final_window_vx_sum = torch.zeros_like(max_tilt)
    final_window_wz_sum = torch.zeros_like(max_tilt)
    final_window_count = 0
    trace_rows = []

    for step in range(int(args.steps)):
        _set_command(base_env, command)
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        vx = robot.data.root_lin_vel_b[:, 0]
        wz = robot.data.root_ang_vel_b[:, 2]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        wheel_speed = robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
        termination_rows += dones.to(dtype=torch.long)
        max_tilt = torch.maximum(max_tilt, tilt)
        max_wheel_speed = torch.maximum(max_wheel_speed, wheel_speed)
        vx_sum += vx
        vx_abs_error_sum += (vx - command[0]).abs()
        wz_sum += wz
        wz_abs_error_sum += (wz - command[2]).abs()
        if step >= max(0, int(args.steps) - 60):
            final_window_vx_sum += vx
            final_window_wz_sum += wz
            final_window_count += 1
        if step % 5 == 0:
            trace_rows.append(
                {
                    "step": step,
                    "env_id": 0,
                    "scenario": args.scenario,
                    "command_vx": command[0],
                    "command_wz": command[2],
                    "base_vx": float(vx[0].item()),
                    "base_wz": float(wz[0].item()),
                    "tilt": float(tilt[0].item()),
                    "wheel_speed_max": float(wheel_speed[0].item()),
                    "done": int(dones[0].item()),
                }
            )

    displacement = torch.linalg.vector_norm(
        robot.data.root_pos_w[:, :2] - start_xy, dim=1
    )
    mean_vx = vx_sum / float(args.steps)
    mean_abs_error = vx_abs_error_sum / float(args.steps)
    mean_wz = wz_sum / float(args.steps)
    mean_abs_wz_error = wz_abs_error_sum / float(args.steps)
    final_mean_vx = final_window_vx_sum / float(max(final_window_count, 1))
    final_mean_wz = final_window_wz_sum / float(max(final_window_count, 1))
    if args.scenario == "stand":
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & (mean_vx.abs() < 0.08)
            & (displacement < 0.15)
        )
    elif args.scenario == "forward":
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & (final_mean_vx > 0.12)
            & (mean_abs_error < 0.18)
        )
    else:
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & (final_mean_wz.abs() > 0.5 * abs(float(args.command_wz)))
            & (final_mean_wz * float(args.command_wz) > 0.0)
            & (mean_abs_wz_error < max(0.08, abs(float(args.command_wz))))
            & (displacement < 0.40)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"{args.scenario}_seed{args.seed}_per_env.csv"
    trace_path = args.out_dir / f"{args.scenario}_seed{args.seed}_trace.csv"
    rows = []
    for env_id in range(base_env.num_envs):
        rows.append(
            {
                "scenario": args.scenario,
                "seed": args.seed,
                "env_id": env_id,
                "checkpoint": str(args.checkpoint),
                "steps": args.steps,
                "command_vx": command[0],
                "command_wz": command[2],
                "success": int(success[env_id].item()),
                "termination_rows": int(termination_rows[env_id].item()),
                "mean_vx": float(mean_vx[env_id].item()),
                "final_mean_vx": float(final_mean_vx[env_id].item()),
                "mean_abs_vx_error": float(mean_abs_error[env_id].item()),
                "mean_wz": float(mean_wz[env_id].item()),
                "final_mean_wz": float(final_mean_wz[env_id].item()),
                "mean_abs_wz_error": float(mean_abs_wz_error[env_id].item()),
                "displacement": float(displacement[env_id].item()),
                "max_tilt": float(max_tilt[env_id].item()),
                "max_wheel_speed": float(max_wheel_speed[env_id].item()),
            }
        )
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)

    print(
        "ATEC_PURE_LEG_EVAL status=0 "
        f"scenario={args.scenario} seed={args.seed} envs={base_env.num_envs} "
        f"success={int(success.sum().item())}/{base_env.num_envs} "
        f"termination_rows={int(termination_rows.sum().item())} "
        f"mean_vx_min={float(mean_vx.min().item()):.6f} "
        f"mean_vx_max={float(mean_vx.max().item()):.6f} "
        f"final_mean_vx_min={float(final_mean_vx.min().item()):.6f} "
        f"final_mean_vx_max={float(final_mean_vx.max().item()):.6f} "
        f"mean_abs_error_max={float(mean_abs_error.max().item()):.6f} "
        f"mean_wz_min={float(mean_wz.min().item()):.6f} "
        f"mean_wz_max={float(mean_wz.max().item()):.6f} "
        f"final_mean_wz_min={float(final_mean_wz.min().item()):.6f} "
        f"final_mean_wz_max={float(final_mean_wz.max().item()):.6f} "
        f"mean_abs_wz_error_max={float(mean_abs_wz_error.max().item()):.6f} "
        f"displacement_max={float(displacement.max().item()):.6f} "
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"max_wheel_speed={float(max_wheel_speed.max().item()):.6f} "
        f"summary={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
