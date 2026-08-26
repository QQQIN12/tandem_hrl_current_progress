"""Merge independently validated Task and Skill/termination PPO branches."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--task_checkpoint", type=Path, required=True)
parser.add_argument("--skill_checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

task_checkpoint = torch.load(
    args.task_checkpoint, map_location="cpu", weights_only=False
)
skill_checkpoint = torch.load(
    args.skill_checkpoint, map_location="cpu", weights_only=False
)
task_state = task_checkpoint["model_state_dict"]
merged_state = skill_checkpoint["model_state_dict"]

has_separate_task_trunk = any(
    key.startswith("task_actor.") for key in task_state
)
for key, value in task_state.items():
    if has_separate_task_trunk and key.startswith(
        ("task_actor.", "task_decision_head.", "task_actor_obs_normalizer.")
    ):
        merged_state[key] = value.clone()
    elif not has_separate_task_trunk and key.startswith("actor."):
        merged_state["task_actor." + key[len("actor.") :]] = value.clone()
    elif not has_separate_task_trunk and key.startswith("task_head."):
        merged_state[
            "task_decision_head." + key[len("task_head.") :]
        ] = value.clone()
    elif not has_separate_task_trunk and key.startswith(
        "actor_obs_normalizer."
    ):
        merged_state[
            "task_actor_obs_normalizer."
            + key[len("actor_obs_normalizer.") :]
        ] = value.clone()

# Preserve an existing route-Skill branch from a staged checkpoint.  For an
# older checkpoint, initialize it from the validated shared drive/turn actor.
has_route_skill_trunk = any(
    key.startswith("route_skill_actor.") for key in merged_state
)
if not has_route_skill_trunk:
    for key, value in list(merged_state.items()):
        if key.startswith("actor."):
            merged_state[
                "route_skill_actor." + key[len("actor.") :]
            ] = value.clone()
        elif key.startswith("skill_head."):
            merged_state[
                "route_skill_decision_head." + key[len("skill_head.") :]
            ] = value.clone()
        elif key.startswith("actor_obs_normalizer."):
            merged_state[
                "route_skill_actor_obs_normalizer."
                + key[len("actor_obs_normalizer.") :]
            ] = value.clone()

# Open the previously masked terrain Task/Skills from a neutral copy of the
# validated traversal rows.  Full-route PPO remains responsible for learning
# their terrain specialization.
merged_state["task_decision_head.weight"][1].copy_(
    merged_state["task_decision_head.weight"][0]
)
merged_state["task_decision_head.bias"][1].copy_(
    merged_state["task_decision_head.bias"][0]
)
merged_state["task_head.weight"][1].copy_(
    merged_state["task_head.weight"][0]
)
merged_state["task_head.bias"][1].copy_(
    merged_state["task_head.bias"][0]
)
if not has_route_skill_trunk:
    for target in (2, 5):
        merged_state["skill_head.weight"][target].copy_(
            merged_state["skill_head.weight"][1]
        )
        merged_state["skill_head.bias"][target].copy_(
            merged_state["skill_head.bias"][1]
        )

# Give terrain Task semantics a representation independent of both terrain
# Skills and route correction.  Start from the staged terrain actor, with a
# neutral Task-0/Task-1 boundary that PPO must learn.
if not any(key.startswith("terrain_task_actor.") for key in merged_state):
    for key, value in list(merged_state.items()):
        if key.startswith("actor."):
            merged_state[
                "terrain_task_actor." + key[len("actor.") :]
            ] = value.clone()
        elif key.startswith("task_head."):
            merged_state[
                "terrain_task_decision_head." + key[len("task_head.") :]
            ] = value.clone()
        elif key.startswith("actor_obs_normalizer."):
            merged_state[
                "terrain_task_actor_obs_normalizer."
                + key[len("actor_obs_normalizer.") :]
            ] = value.clone()

skill_checkpoint["iter"] = 0
skill_checkpoint["optimizer_state_dict"] = {}
if not isinstance(skill_checkpoint.get("infos"), dict):
    skill_checkpoint["infos"] = {}
skill_checkpoint["infos"]["tandem_branch_merge"] = {
    "task_checkpoint": str(args.task_checkpoint),
    "skill_checkpoint": str(args.skill_checkpoint),
}
args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(skill_checkpoint, args.output)
print(f"MERGED_TASK_SKILL_CHECKPOINT output={args.output}")
