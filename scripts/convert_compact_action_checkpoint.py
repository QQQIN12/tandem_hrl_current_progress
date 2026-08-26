#!/usr/bin/env python3
"""Convert a 20-output locomotion actor to the effective 16-output boundary."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
state = checkpoint.get("model_state_dict")
if not isinstance(state, dict):
    raise RuntimeError("checkpoint has no model_state_dict")

keep = torch.tensor([*range(12), *range(16, 20)], dtype=torch.long)
changed: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
for key, value in list(state.items()):
    if not torch.is_tensor(value):
        continue
    actor_output = "actor" in key and value.ndim >= 1 and value.shape[0] == 20
    action_std = (
        (key.endswith("std") or key.endswith("log_std"))
        and value.ndim == 1
        and value.shape[0] == 20
    )
    if actor_output or action_std:
        converted = value.index_select(0, keep)
        state[key] = converted
        changed.append((key, tuple(value.shape), tuple(converted.shape)))

if not changed:
    raise RuntimeError("no 20-output actor/std tensors found")
if not any(old[0] == 20 and new[0] == 16 for _, old, new in changed):
    raise RuntimeError("actor output conversion did not produce 16 rows")

args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(checkpoint, args.output)
print(f"COMPACT_CHECKPOINT status=0 input={args.input} output={args.output}")
for key, old, new in changed:
    print(f"converted {key}: {old} -> {new}")
