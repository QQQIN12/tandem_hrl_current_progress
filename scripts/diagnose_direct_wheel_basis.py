"""Measure the ZYB wheel-coordinate basis without a learned policy."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_id", default="TANDEM-HRL-ATEC-DirectWheelLegOmniSkill-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--amplitude", type=float, default=0.60)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


cfg = load_cfg_from_registry(args.task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.seed = int(args.seed)
env = gym.make(args.task_id, cfg=cfg).unwrapped
env.reset()

patterns = torch.tensor(
    [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0, -1.0],
    ],
    device=env.device,
) * float(args.amplitude)
names = (
    "zero", "all_plus", "all_minus", "left_minus_right_plus",
    "left_plus_right_minus", "front_plus_rear_minus",
    "diagonal_a", "diagonal_b",
)
ids = torch.arange(env.num_envs, device=env.device) % len(names)
action = torch.zeros(env.num_envs, 16, device=env.device)
action[:, 12:16] = patterns[ids]
sum_vx = torch.zeros(env.num_envs, device=env.device)
sum_wz = torch.zeros_like(sum_vx)
max_tilt = torch.zeros_like(sum_vx)
samples = 0

with torch.inference_mode():
    for step in range(int(args.steps)):
        term = env.command_manager.get_term("locomotion")
        term.vel_command_b.zero_()
        env.step(action)
        robot = env.scene["robot"]
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        max_tilt = torch.maximum(max_tilt, tilt)
        if step >= 60:
            sum_vx += robot.data.root_lin_vel_b[:, 0]
            sum_wz += robot.data.root_ang_vel_b[:, 2]
            samples += 1

for index, name in enumerate(names):
    selected = ids == index
    print(
        name,
        "n", int(selected.sum()),
        "mean_vx", float((sum_vx[selected] / samples).mean()),
        "mean_wz", float((sum_wz[selected] / samples).mean()),
        "max_tilt", float(max_tilt[selected].max()),
        flush=True,
    )

env.close()
app.close()
