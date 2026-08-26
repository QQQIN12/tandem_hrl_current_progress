"""Strict physical-event evaluation for the learned C1 place residual."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--task_id",
    type=str,
    default="TANDEM-HRL-ResidualStaticPlaceSkill-v0",
)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=760)
parser.add_argument("--seed", type=int, default=77)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_STATIC_PLACE_PPO_EVAL_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
    _asset_position_w,
)


task_id = args.task_id
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(30.0, float(args.steps) / 30.0 + 2.0)
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.output)

raw_env = gym.make(task_id, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(
    env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device
)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base_env = env.unwrapped
tracker = TANDEMGraspEventTracker(base_env)
obj = base_env.scene["grasp_object"]
output = args.output
output.mkdir(parents=True, exist_ok=True)

try:
    obs = env.get_observations()
    tracker.reset()
    memories = {
        name: torch.zeros(
            base_env.num_envs, device=base_env.device, dtype=torch.bool
        )
        for name in (
            "bilateral",
            "secure",
            "lift",
            "target_support",
            "release",
            "settled",
            "placement",
            "drop",
        )
    }
    collision_steps = torch.zeros(
        base_env.num_envs, device=base_env.device, dtype=torch.long
    )
    collision_streak = torch.zeros_like(collision_steps)
    max_collision_streak = torch.zeros_like(collision_steps)
    termination_rows = torch.zeros_like(collision_steps)
    action_abs_max = 0.0

    for _ in range(int(args.steps)):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        tracker.update()
        memories["bilateral"] |= tracker.bilateral_contact
        memories["secure"] |= tracker.secure_memory
        memories["lift"] |= tracker.lift_memory
        memories["target_support"] |= tracker.target_support
        memories["release"] |= tracker.release_memory
        memories["settled"] |= tracker.settled_memory
        memories["placement"] |= tracker.placement_valid
        memories["drop"] |= tracker.drop_event
        collision_steps += tracker.finger_platform_collision.long()
        collision_streak = torch.where(
            tracker.finger_platform_collision,
            collision_streak + 1,
            torch.zeros_like(collision_streak),
        )
        max_collision_streak = torch.maximum(
            max_collision_streak, collision_streak
        )
        termination_rows += dones.long()
        action_abs_max = max(action_abs_max, float(actions.abs().max().item()))

    target_xy = _asset_position_w(base_env, "target_platform")[:, :2]
    final_xy_error = torch.linalg.vector_norm(
        obj.data.root_pos_w[:, :2] - target_xy, dim=1
    )
    place_started = getattr(base_env, "tandem_place_started")
    summary = {
        "status": "complete",
        "test_kind": "learned_bounded_residual_static_place_physical_evaluation",
        "checkpoint": str(args.checkpoint),
        "task_id": task_id,
        "curriculum_reset_assistance": "GraspReset" in task_id,
        "seed": int(args.seed),
        "num_envs": int(base_env.num_envs),
        "steps": int(args.steps),
        "action_dim": 7,
        "action_abs_max": action_abs_max,
        "residual_scale": 0.08,
        "object_pose_writes_after_reset": False,
        "physics_parameter_sweep": False,
        "counts_as_learned_policy_evaluation": True,
        "place_started_count": int(place_started.sum().item()),
        "event_counts": {
            key: int(value.sum().item()) for key, value in memories.items()
        },
        "event_per_env": {
            key: value.detach().cpu().tolist() for key, value in memories.items()
        },
        "final_xy_error_m": final_xy_error.detach().cpu().tolist(),
        "final_object_z_m": obj.data.root_pos_w[:, 2].detach().cpu().tolist(),
        "finger_platform_collision_steps": collision_steps.detach()
        .cpu()
        .tolist(),
        "finger_platform_collision_max_streak": max_collision_streak.detach()
        .cpu()
        .tolist(),
        "termination_rows": int(termination_rows.sum().item()),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    counts = summary["event_counts"]
    print(
        "PHASE2_STATIC_PLACE_PPO_EVAL "
        f"secure={counts['secure']}/{base_env.num_envs} "
        f"release={counts['release']}/{base_env.num_envs} "
        f"settled={counts['settled']}/{base_env.num_envs} "
        f"placement={counts['placement']}/{base_env.num_envs} "
        f"action_abs_max={action_abs_max:.6f}",
        flush=True,
    )
finally:
    env.close()
    app.close()
