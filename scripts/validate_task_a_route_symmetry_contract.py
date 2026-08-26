#!/usr/bin/env python3
"""Pure tensor checks for the Task-A route246 left-right symmetry contract."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from tensordict import TensorDict

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--module", type=Path, required=True)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("task_a_symmetry_contract", args.module)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load symmetry module: {args.module}")
symmetry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(symmetry)
_mirror_actions16 = symmetry._mirror_actions16
_mirror_actor_route246 = symmetry._mirror_actor_route246
_mirror_critic243 = symmetry._mirror_critic243
compute_forward_surface_route_left_right_symmetric_states = (
    symmetry.compute_forward_surface_route_left_right_symmetric_states
)

generator = torch.Generator(device="cpu").manual_seed(20260825)
actor = torch.randn(7, 246, generator=generator)
critic = torch.randn(7, 243, generator=generator)
actions = torch.randn(7, 16, generator=generator)

actor_m = _mirror_actor_route246(actor)
critic_m = _mirror_critic243(critic)
actions_m = _mirror_actions16(actions)
actor_involution = float((_mirror_actor_route246(actor_m) - actor).abs().max())
critic_involution = float((_mirror_critic243(critic_m) - critic).abs().max())
action_involution = float((_mirror_actions16(actions_m) - actions).abs().max())

obs = TensorDict({"policy": actor, "critic": critic}, batch_size=[7])
obs_aug, actions_aug = compute_forward_surface_route_left_right_symmetric_states(
    env=None, obs=obs, actions=actions
)
original_error = max(
    float((obs_aug["policy"][:7] - actor).abs().max()),
    float((obs_aug["critic"][:7] - critic).abs().max()),
    float((actions_aug[:7] - actions).abs().max()),
)
mirrored_error = max(
    float((obs_aug["policy"][7:] - actor_m).abs().max()),
    float((obs_aug["critic"][7:] - critic_m).abs().max()),
    float((actions_aug[7:] - actions_m).abs().max()),
)

# Explicit semantic sentinels protect the route and scan ABI from a merely
# self-consistent but incorrectly indexed involution.
sentinel = torch.zeros(1, 246)
sentinel[0, 243:246] = torch.tensor([0.4, -0.3, -0.2])
sentinel[0, 56:243] = torch.arange(187, dtype=torch.float32)
sentinel_m = _mirror_actor_route246(sentinel)
expected_scan = torch.arange(187, dtype=torch.float32).view(11, 17).flip(0).reshape(187)
scan_error = float((sentinel_m[0, 56:243] - expected_scan).abs().max())
route_error = float(
    (
        sentinel_m[0, 243:246]
        - torch.tensor([-0.4, 0.3, -0.2])
    ).abs().max()
)

errors = {
    "actor_involution_max_abs": actor_involution,
    "critic_involution_max_abs": critic_involution,
    "action_involution_max_abs": action_involution,
    "augmentation_original_max_abs": original_error,
    "augmentation_mirror_max_abs": mirrored_error,
    "height_scan_semantic_max_abs": scan_error,
    "route_semantic_max_abs": route_error,
}
passed = all(value == 0.0 for value in errors.values()) and tuple(obs_aug.batch_size) == (14,)
payload = {
    "schema": "tandem.task_a.route246_symmetry_tensor_contract.v1",
    "passed": passed,
    "actor_dim": 246,
    "critic_dim": 243,
    "action_dim": 16,
    "augmentation_factor": 2,
    "errors": errors,
    "terrain_label": False,
    "scripted_control": False,
    "interpretation_limit": "Pure ABI check only; live sensor ordering and policy quality require separate tests.",
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
raise SystemExit(0 if passed else 2)
