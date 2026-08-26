"""Deterministic multi-env gate for an RSL-RL locomotion checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pass_progress", type=float, default=3.0)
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
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.episode_length_s = max(
    float(args.steps) * float(cfg.decimation) * float(cfg.sim.dt) + 1.0,
    float(cfg.episode_length_s),
)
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
wheel_ids, _ = robot.find_joints(
    ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
    preserve_order=True,
)

try:
    obs = env.get_observations()
    start_x = robot.data.root_pos_w[:, 0].clone()
    max_progress = torch.zeros(base.num_envs, device=base.device)
    max_tilt = torch.zeros_like(max_progress)
    max_wheel = torch.zeros_like(max_progress)
    done_count = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
    for _ in range(int(args.steps)):
        with torch.inference_mode():
            action = policy(obs)
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)
        progress = robot.data.root_pos_w[:, 0] - start_x
        max_progress = torch.maximum(max_progress, progress)
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        max_tilt = torch.maximum(max_tilt, tilt)
        max_wheel = torch.maximum(
            max_wheel, robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
        )
        done_count += dones.long()
        start_x = torch.where(dones, robot.data.root_pos_w[:, 0], start_x)

    passed = (max_progress >= float(args.pass_progress)) & (done_count == 0)
    payload = {
        "task": args.task,
        "checkpoint": args.checkpoint.name,
        "seed": int(args.seed),
        "num_envs": int(base.num_envs),
        "steps": int(args.steps),
        "pass_progress_m": float(args.pass_progress),
        "passed": int(passed.sum().item()),
        "progress_min_m": float(max_progress.min().item()),
        "progress_median_m": float(max_progress.median().item()),
        "progress_max_m": float(max_progress.max().item()),
        "done_envs": int((done_count > 0).sum().item()),
        "tilt_max_rad": float(max_tilt.max().item()),
        "wheel_p95_radps": float(torch.quantile(max_wheel, 0.95).item()),
        "wheel_max_radps": float(max_wheel.max().item()),
    }
    print("REGISTERED_LOCOMOTION_GATE " + json.dumps(payload), flush=True)
finally:
    env.close()
    app.close()
