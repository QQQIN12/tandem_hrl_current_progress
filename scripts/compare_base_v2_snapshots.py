#!/usr/bin/env python3
import json
import sys

import torch
from torch import nn


BLOCKS = {
    "body_rp": (0, 2),
    "base_ang_vel": (2, 5),
    "joint_pos_rel": (5, 27),
    "joint_vel": (27, 49),
    "last_action": (49, 65),
    "contacts": (65, 69),
    "locomotion_command": (69, 72),
    "ee_goal_local": (72, 75),
    "ee_tool_z_local": (75, 78),
    "privileged": (78, 96),
    "history": (96, 876),
}


def actor_from_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    actor = nn.Sequential(
        nn.Linear(876, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, 16),
    )
    actor.load_state_dict(
        {
            key.removeprefix("actor."): value
            for key, value in state.items()
            if key.startswith("actor.")
        }
    )
    actor.eval()
    mean = state["actor_obs_normalizer._mean"].squeeze(0)
    std = state["actor_obs_normalizer._std"].squeeze(0)
    return actor, mean, std


def projected_asymmetry(action):
    scale = torch.tensor((0.4, 0.45, 0.45) * 4)
    residual = (action[:12] * scale).clamp(-0.22, 0.22)
    left = residual[torch.tensor((3, 4, 5, 9, 10, 11))]
    right = residual[torch.tensor((0, 1, 2, 6, 7, 8))]
    return float((0.5 * (left - right)).abs().mean().item())


native = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
upper = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
actor, mean, std = actor_from_checkpoint(sys.argv[3])
native_obs = native["policy_obs"].float()
upper_obs = upper["policy_obs"].float()


def infer(obs):
    with torch.inference_mode():
        return actor(((obs - mean) / (std + 1.0e-2)).unsqueeze(0)).squeeze(0)


def mask_upper_only(obs):
    masked = obs.clone()
    local_ranges = ((21, 27), (43, 49), (72, 78))
    for start, end in local_ranges:
        masked[start:end] = mean[start:end]
    for frame in range(10):
        base = 96 + 78 * frame
        for start, end in local_ranges:
            masked[base + start : base + end] = mean[base + start : base + end]
    return masked


native_action = infer(native_obs)
upper_action = infer(upper_obs)
native_masked_action = infer(mask_upper_only(native_obs))
upper_masked_action = infer(mask_upper_only(upper_obs))
result = {
    "native_saved_action_max_error": float(
        (native_action - native["actions"].float()).abs().max().item()
    ),
    "upper_saved_action_max_error": float(
        (upper_action - upper["actions"].float()).abs().max().item()
    ),
    "raw_observation_l2": float(torch.linalg.vector_norm(native_obs - upper_obs)),
    "raw_observation_max_abs": float((native_obs - upper_obs).abs().max()),
    "action_l2": float(torch.linalg.vector_norm(native_action - upper_action)),
    "native_projected_asymmetry": projected_asymmetry(native_action),
    "upper_projected_asymmetry": projected_asymmetry(upper_action),
    "masked_action_l2": float(
        torch.linalg.vector_norm(native_masked_action - upper_masked_action)
    ),
    "native_masked_projected_asymmetry": projected_asymmetry(
        native_masked_action
    ),
    "upper_masked_projected_asymmetry": projected_asymmetry(
        upper_masked_action
    ),
    "native_masked_action": native_masked_action.tolist(),
    "upper_masked_action": upper_masked_action.tolist(),
    "native_action": native_action.tolist(),
    "upper_action": upper_action.tolist(),
    "blocks": {},
}
for name, (start, end) in BLOCKS.items():
    delta = native_obs[start:end] - upper_obs[start:end]
    hybrid = upper_obs.clone()
    hybrid[start:end] = native_obs[start:end]
    hybrid_action = infer(hybrid)
    result["blocks"][name] = {
        "width": end - start,
        "raw_l2": float(torch.linalg.vector_norm(delta)),
        "raw_max_abs": float(delta.abs().max()) if delta.numel() else 0.0,
        "action_shift_l2": float(
            torch.linalg.vector_norm(hybrid_action - upper_action)
        ),
        "distance_to_native_action_l2": float(
            torch.linalg.vector_norm(hybrid_action - native_action)
        ),
        "hybrid_projected_asymmetry": projected_asymmetry(hybrid_action),
    }

print(json.dumps(result, indent=2))
