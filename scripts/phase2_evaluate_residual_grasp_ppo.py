"""Deterministic physical event evaluation for the learned residual grasp Skill."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=560)
parser.add_argument("--seed", type=int, default=53)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_RESIDUAL_PPO_EVAL_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
)


def _wilson95(successes: int, trials: int) -> list[float]:
    if trials <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


task_id = "TANDEM-HRL-ResidualStationaryGraspSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = 30.0
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.output)

raw_env = gym.make(task_id, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base_env = env.unwrapped
tracker = TANDEMGraspEventTracker(base_env)
robot = base_env.scene["robot"]

try:
    obs = env.get_observations()
    tracker.reset()
    start_xy = robot.data.root_pos_w[:, :2].detach().clone()
    first_secure = torch.full(
        (base_env.num_envs,), -1, device=base_env.device, dtype=torch.long
    )
    first_lift = torch.full_like(first_secure, -1)
    max_lift = torch.zeros(base_env.num_envs, device=base_env.device)
    max_tilt = torch.zeros_like(max_lift)
    termination_rows = torch.zeros_like(first_secure)
    bilateral_memory = torch.zeros(
        base_env.num_envs, dtype=torch.bool, device=base_env.device
    )
    collision_steps = torch.zeros_like(first_secure)
    collision_streak = torch.zeros_like(first_secure)
    max_collision_streak = torch.zeros_like(first_secure)
    action_abs_max = 0.0
    max_wheel_target = 0.0

    for step in range(int(args.steps)):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        tracker.update()
        bilateral_memory |= tracker.bilateral_contact
        collision_steps += tracker.finger_platform_collision.to(dtype=torch.long)
        collision_streak = torch.where(
            tracker.finger_platform_collision,
            collision_streak + 1,
            torch.zeros_like(collision_streak),
        )
        max_collision_streak = torch.maximum(
            max_collision_streak, collision_streak
        )
        action_abs_max = max(action_abs_max, float(actions.abs().max().item()))
        max_wheel_target = max(
            max_wheel_target,
            float(base_env.tandem_stationary_wheel_target.abs().max().item()),
        )
        termination_rows += dones.to(dtype=torch.long)
        new_secure = (first_secure < 0) & tracker.secure_grasp
        first_secure[new_secure] = step
        new_lift = (first_lift < 0) & tracker.lift
        first_lift[new_lift] = step
        max_lift = torch.maximum(max_lift, tracker.object_lift_m)
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        max_tilt = torch.maximum(max_tilt, tilt)

    final_lift = tracker.object_lift_m
    retained = (
        tracker.secure_memory
        & tracker.lift_memory
        & tracker.secure_grasp
        & (final_lift >= 0.02)
        & (termination_rows == 0)
    )
    secure_count = int(tracker.secure_memory.sum().item())
    lift_count = int(tracker.lift_memory.sum().item())
    retained_count = int(retained.sum().item())
    final_drift = torch.linalg.vector_norm(
        robot.data.root_pos_w[:, :2] - start_xy, dim=1
    )
    summary = {
        "status": "complete",
        "test_kind": "learned_residual_grasp_deterministic_physical_evaluation",
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "num_envs": base_env.num_envs,
        "steps": args.steps,
        "action_dim": base_env.action_manager.total_action_dim,
        "policy_action_semantics": "learned bounded residual around nominal grasp",
        "action_abs_max": action_abs_max,
        "base_policy_action_dim": 0,
        "wheel_target_abs_max": max_wheel_target,
        "first_secure_step": first_secure.cpu().tolist(),
        "first_lift_step": first_lift.cpu().tolist(),
        "bilateral_count": int(bilateral_memory.sum().item()),
        "secure_count": secure_count,
        "lift_count": lift_count,
        "retained_count": retained_count,
        "secure_rate": secure_count / base_env.num_envs,
        "lift_rate": lift_count / base_env.num_envs,
        "retained_rate": retained_count / base_env.num_envs,
        "secure_wilson95": _wilson95(secure_count, base_env.num_envs),
        "lift_wilson95": _wilson95(lift_count, base_env.num_envs),
        "retained_wilson95": _wilson95(retained_count, base_env.num_envs),
        "final_lift_m": final_lift.cpu().tolist(),
        "max_lift_m": max_lift.cpu().tolist(),
        "final_base_xy_drift_m": final_drift.cpu().tolist(),
        "max_base_xy_drift_m": float(final_drift.max().item()),
        "max_tilt_rad": max_tilt.cpu().tolist(),
        "termination_rows": int(termination_rows.sum().item()),
        "finger_platform_collision_steps": collision_steps.cpu().tolist(),
        "finger_platform_collision_max_streak": max_collision_streak.cpu().tolist(),
        "finger_platform_collision_max_fraction": float(
            collision_steps.max().item() / float(args.steps)
        ),
        "physics_parameter_sweep": False,
        "counts_as_learned_policy_evaluation": True,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "PHASE2_RESIDUAL_PPO_EVAL status=0 "
        f"secure={secure_count}/{base_env.num_envs} "
        f"lift={lift_count}/{base_env.num_envs} "
        f"retain={retained_count}/{base_env.num_envs} "
        f"terminations={int(termination_rows.sum().item())} "
        f"action_abs_max={action_abs_max:.6f}",
        flush=True,
    )
finally:
    env.close()
    app.close()
