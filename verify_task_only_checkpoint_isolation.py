"""Report whether a terrain-Task-only checkpoint changed unrelated branches."""

from __future__ import annotations

import argparse

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--before", required=True)
parser.add_argument("--after", required=True)
args = parser.parse_args()


def state(path: str) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload.get("model_state_dict", payload)


before = state(args.before)
after = state(args.after)
allowed = (
    "terrain_task_actor.",
    "terrain_task_decision_head.",
    "terrain_task_actor_obs_normalizer.",
    "critic.",
)
changed_allowed: list[tuple[str, float]] = []
changed_unexpected: list[tuple[str, float]] = []
for key in sorted(before.keys() & after.keys()):
    lhs = before[key]
    rhs = after[key]
    if not torch.is_tensor(lhs) or lhs.shape != rhs.shape:
        continue
    delta = float((lhs - rhs).abs().max().item())
    if delta == 0.0:
        continue
    target = changed_allowed if key.startswith(allowed) else changed_unexpected
    target.append((key, delta))

print(
    "TASK_ONLY_ISOLATION "
    f"allowed_changed={len(changed_allowed)} "
    f"unexpected_changed={len(changed_unexpected)}"
)
for key, delta in changed_unexpected[:30]:
    print(f"UNEXPECTED key={key} max_abs_delta={delta:.9g}")
