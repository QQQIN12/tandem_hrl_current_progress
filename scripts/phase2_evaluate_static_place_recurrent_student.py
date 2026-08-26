"""Closed-loop physical evaluation of a phase-free recurrent C1 student."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=432)
parser.add_argument("--seed", type=int, default=115)
parser.add_argument("--initial_teacher_hold_steps", type=int, default=0)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
)

VALIDATED_RETENTION_ACTION = (
    -0.22339746356010437, -0.7417470812797546,
    0.5626763701438904, -0.585476815700531,
    0.7115610837936401, 0.33222222328186035,
    0.11810171604156494,
)


class RecurrentActor(nn.Module):
    def __init__(self, observation_dim, hidden_dim, action_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(observation_dim, hidden_dim), nn.ELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, observation, hidden=None):
        encoded = self.encoder(observation)
        recurrent, hidden = self.gru(encoded, hidden)
        return self.head(recurrent), hidden


task_id = "TANDEM-HRL-StaticPlaceStudentGraspResetSkill-v0"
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
    checkpoint = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
    actor = RecurrentActor(
        int(checkpoint["observation_dim"]),
        int(checkpoint["hidden_dim"]),
        int(checkpoint["action_dim"]),
    ).to(env.device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    actor.eval()
    mean = checkpoint["observation_mean"].to(env.device)
    std = checkpoint["observation_std"].to(env.device)
    hidden = torch.zeros(
        1, env.num_envs, int(checkpoint["hidden_dim"]), device=env.device
    )
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    memories = {
        name: torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        for name in (
            "bilateral", "secure", "target_support", "release",
            "settled", "placement", "drop",
        )
    }
    collision_steps = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    termination_rows = torch.zeros_like(collision_steps)
    action_abs_max = 0.0
    for step in range(int(args.steps)):
        with torch.inference_mode():
            network_action, hidden = actor(
                ((observation["policy"] - mean) / std).unsqueeze(1), hidden
            )
            action = network_action[:, 0].clamp(-1.0, 1.0)
            if step < int(args.initial_teacher_hold_steps):
                action = action.new_tensor(VALIDATED_RETENTION_ACTION).view(
                    1, 7
                ).repeat(env.num_envs, 1)
        action_abs_max = max(action_abs_max, float(action.abs().max().item()))
        observation, _, terminated, truncated, _ = env.step(action)
        tracker.update()
        memories["bilateral"] |= tracker.bilateral_contact
        memories["secure"] |= tracker.secure_memory
        memories["target_support"] |= tracker.target_support
        memories["release"] |= tracker.release_memory
        memories["settled"] |= tracker.settled_memory
        memories["placement"] |= tracker.placement_valid
        memories["drop"] |= tracker.drop_event
        collision_steps += tracker.finger_platform_collision.long()
        termination_rows += (terminated | truncated).long()
    summary = {
        "status": "complete",
        "test_kind": "closed_loop_phase_free_recurrent_c1_student",
        "checkpoint": str(args.checkpoint),
        "task_id": task_id,
        "seed": int(args.seed),
        "num_envs": int(env.num_envs),
        "steps": int(args.steps),
        "action_abs_max": action_abs_max,
        "scripted_phase_input": False,
        "initial_teacher_hold_steps": int(args.initial_teacher_hold_steps),
        "curriculum_reset_assistance": True,
        "scripted_teacher_actions_after_initial_hold": False,
        "counts_as_learned_policy_evaluation": True,
        "event_counts": {
            key: int(value.sum().item()) for key, value in memories.items()
        },
        "event_per_env": {
            key: value.detach().cpu().tolist() for key, value in memories.items()
        },
        "finger_platform_collision_steps": collision_steps.detach().cpu().tolist(),
        "termination_rows": termination_rows.detach().cpu().tolist(),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("PHASE2_C1_GRU_EVAL", summary["event_counts"], flush=True)
finally:
    env.close()
    app.close()
