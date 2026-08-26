"""Small integration smoke for the frozen direct lower policy in Task A."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
checkpoint_group = parser.add_mutually_exclusive_group(required=True)
checkpoint_group.add_argument("--checkpoint")
checkpoint_group.add_argument("--skill_checkpoints", nargs=6)
parser.add_argument("--signed_skill_ids", nargs="*", type=int, default=[])
parser.add_argument(
    "--task_id",
    default="TANDEM-HRL-ATEC-TaskA-Learned-Eval-v0",
)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TASK_A_BANK_SMOKE app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


task_id = args.task_id
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
print("TASK_A_BANK_SMOKE cfg_loaded", flush=True)
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = 42
cfg.actions.base_executor.leg_executor_mode = "frozen_direct_policy"
cfg.actions.base_executor.wheel_executor_mode = "frozen_direct_policy"
cfg.actions.base_executor.lower_policy_checkpoint = args.checkpoint or ""
cfg.actions.base_executor.lower_skill_policy_checkpoints = tuple(
    args.skill_checkpoints or ()
)
if args.skill_checkpoints:
    invalid_signed = set(args.signed_skill_ids) - set(range(6))
    if invalid_signed:
        raise ValueError(f"signed Skill ids must be in [0, 5], got {invalid_signed}")
    cfg.actions.base_executor.lower_skill_policy_canonical = tuple(
        skill_id not in set(args.signed_skill_ids) for skill_id in range(6)
    )
print("TASK_A_BANK_SMOKE before_make", flush=True)
env = gym.make(task_id, cfg=cfg).unwrapped
print("TASK_A_BANK_SMOKE env_made", flush=True)
obs, _ = env.reset()
print("TASK_A_BANK_SMOKE reset", flush=True)
if args.skill_checkpoints:
    env.tandem_hrl_skill_id[:] = torch.arange(
        env.num_envs, device=env.device
    ) % 6
action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
done_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
with torch.inference_mode():
    for _ in range(int(args.steps)):
        obs, _, terminated, truncated, _ = env.step(action)
        done_count += (terminated | truncated).long()
print("TASK_A_BANK_SMOKE stepped", flush=True)
robot = env.scene["robot"]
print("action_dim", env.action_manager.total_action_dim, flush=True)
print("policy_obs", tuple(obs["policy"].shape), flush=True)
print(
    "lower_obs_dim",
    sorted(set(env.tandem_lower_policy_observation_dim.tolist())),
    flush=True,
)
print("skill_ids", env.tandem_hrl_skill_id.tolist(), flush=True)
print("skill_bank_size", len(env.tandem_lower_skill_policy_checkpoints), flush=True)
print("finite_lower", bool(torch.isfinite(env.tandem_direct_lower_action).all()), flush=True)
print(
    "finite_wheel_target",
    bool(torch.isfinite(env.tandem_base_joint_velocity_target).all()),
    flush=True,
)
print("done_count", done_count.tolist(), flush=True)
print(
    "max_tilt",
    float(torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1).max()),
    flush=True,
)
env.close()
app.close()
