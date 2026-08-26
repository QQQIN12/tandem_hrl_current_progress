"""Collect successful full-action C1 teacher trajectories for distillation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--seed", type=int, default=92)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
)

task_id = "TANDEM-HRL-ResidualStaticPlaceGraspResetSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(18.0, float(args.steps) / 30.0 + 2.0)
cfg.seed = int(args.seed)
cfg.log_dir = str(args.output)
args.output.mkdir(parents=True, exist_ok=True)

env = gym.make(task_id, cfg=cfg).unwrapped
try:
    observation, _ = env.reset()
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    term = env.action_manager._terms["place_residual"]
    zero_residual = torch.zeros(env.num_envs, 7, device=env.device)
    observations = []
    actions = []
    reference_steps = []
    placement_memory = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.bool
    )
    release_memory = torch.zeros_like(placement_memory)
    settled_memory = torch.zeros_like(placement_memory)
    collision_steps = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    termination_rows = torch.zeros_like(collision_steps)

    for _ in range(int(args.steps)):
        observations.append(observation["policy"].detach().cpu())
        observation, _, terminated, truncated, _ = env.step(zero_residual)
        actions.append(term._teacher_actions.detach().cpu())
        reference_steps.append(term._place_step.detach().cpu().float())
        tracker.update()
        release_memory |= tracker.release_memory
        settled_memory |= tracker.settled_memory
        placement_memory |= tracker.placement_valid
        collision_steps += tracker.finger_platform_collision.long()
        termination_rows += (terminated | truncated).long()

    payload = {
        "observations": torch.stack(observations, dim=1),
        "actions": torch.stack(actions, dim=1),
        "retained_success": placement_memory.detach().cpu(),
        "reference_steps": torch.stack(reference_steps, dim=1),
        "release_success": release_memory.detach().cpu(),
        "settled_success": settled_memory.detach().cpu(),
        "metadata": {
            "task_id": task_id,
            "seed": int(args.seed),
            "num_envs": int(env.num_envs),
            "steps": int(args.steps),
            "observation_dim": int(observations[0].shape[1]),
            "action_dim": 7,
            "action_semantics": "full_normalized_arm6_gripper1_teacher_targets",
            "curriculum_reset_assistance": True,
            "object_pose_writes_during_episode": 0,
        },
    }
    torch.save(payload, args.output / "teacher_dataset.pt")
    summary = {
        "status": "complete",
        **payload["metadata"],
        "release_count": int(release_memory.sum().item()),
        "settled_count": int(settled_memory.sum().item()),
        "placement_count": int(placement_memory.sum().item()),
        "successful_trajectory_count": int(placement_memory.sum().item()),
        "finger_platform_collision_steps": collision_steps.detach().cpu().tolist(),
        "termination_rows": termination_rows.detach().cpu().tolist(),
        "counts_as_student_policy_evaluation": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "PHASE2_C1_TEACHER_DATASET "
        f"placement={summary['placement_count']}/{env.num_envs}",
        flush=True,
    )
finally:
    env.close()
    app.close()
