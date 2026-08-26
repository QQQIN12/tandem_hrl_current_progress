"""Deterministic integration smoke test for the learned-HRL frozen skill bank."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-Learned-Eval-v0")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps_per_skill", type=int, default=40)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--skills", default="0,1,2,3,4,5")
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
cfg.scene.num_envs = int(args.num_envs)
cfg.sim.device = runner_cfg.device
cfg.seed = int(args.seed)
raw_env = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]

try:
    requested_skills = tuple(int(value) for value in args.skills.split(","))
    if not requested_skills or any(value < 0 or value > 5 for value in requested_skills):
        raise ValueError("--skills must be a comma-separated subset of 0,1,2,3,4,5")
    for requested_skill in requested_skills:
        # Each skill gets the same deterministic initial-state distribution.
        # Sequential rollouts otherwise contaminate the right-turn measurement
        # with the terminal pose and yaw momentum of the preceding left turn.
        torch.manual_seed(int(args.seed))
        env.reset()
        selected = 0
        command_sum = torch.zeros(3, device=base.device)
        velocity_sum = torch.zeros(2, device=base.device)
        policy_action_norm = 0.0
        max_tilt = 0.0
        done_count = 0
        for _ in range(int(args.steps_per_skill)):
            actions = torch.full((base.num_envs, 16), -1.0, device=base.device)
            actions[:, 0] = 1.0
            actions[:, 4 + requested_skill] = 1.0
            actions[:, 14:16] = 1.0
            _, _, dones, _ = env.step(actions)
            active = base.tandem_hrl_skill_id == requested_skill
            selected += int(active.sum().item())
            command_sum += base.command_manager.get_command("locomotion")[:, :3].mean(dim=0)
            velocity_sum += torch.stack(
                (robot.data.root_lin_vel_b[:, 0].mean(), robot.data.root_ang_vel_b[:, 2].mean())
            )
            low_action = base.tandem_hrl_skill_bank_action
            policy_action_norm += float(low_action.norm(dim=1).mean().item())
            tilt = torch.asin(
                torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1).clamp(0.0, 1.0)
            )
            max_tilt = max(max_tilt, float(tilt.max().item()))
            done_count += int(dones.sum().item())
        scale = float(args.steps_per_skill)
        expected = base.num_envs * args.steps_per_skill
        if requested_skill != 0 and selected < int(0.90 * expected):
            raise RuntimeError(
                f"requested skill {requested_skill} activated for only "
                f"{selected}/{expected} environment steps"
            )
        print(
            "ATEC_SKILL_BANK_SMOKE "
            f"requested={requested_skill} selected_env_steps={selected}/"
            f"{expected} "
            f"command_mean={(command_sum / scale).tolist()} "
            f"actual_vx_wz_mean={(velocity_sum / scale).tolist()} "
            f"low_action_norm_mean={policy_action_norm / scale:.6f} "
            f"max_tilt={max_tilt:.6f} dones={done_count}",
            flush=True,
        )
finally:
    env.close()
    app.close()
