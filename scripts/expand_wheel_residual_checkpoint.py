#!/usr/bin/env python3
"""Expand compact16 lower actor to 20D with zero-initialized wheel residuals."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--wheel-std",
    type=float,
    default=1.0,
    help="Initial exploration std for the four new wheel-residual actions.",
)
args = parser.parse_args()

if args.wheel_std <= 0.0:
    raise ValueError("--wheel-std must be positive")

checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
state = checkpoint.get("model_state_dict")
if not isinstance(state, dict):
    raise RuntimeError("checkpoint has no model_state_dict")

changed = []
for key in ("actor.4.weight", "actor.4.bias"):
    value = state.get(key)
    if not torch.is_tensor(value) or value.shape[0] != 16:
        raise RuntimeError(f"unexpected {key} shape: {getattr(value, 'shape', None)}")
    shape = (20, *value.shape[1:])
    expanded = torch.zeros(shape, dtype=value.dtype)
    expanded[:12] = value[:12]
    expanded[16:20] = value[12:16]
    state[key] = expanded
    changed.append((key, tuple(value.shape), tuple(expanded.shape)))

for key, value in list(state.items()):
    if not torch.is_tensor(value):
        continue
    if (key.endswith("std") or key.endswith("log_std")) and value.ndim == 1:
        if value.shape[0] != 16:
            continue
        new_value = args.wheel_std if key.endswith("std") else math.log(args.wheel_std)
        expanded = torch.full((20,), new_value, dtype=value.dtype)
        expanded[:12] = value[:12]
        expanded[16:20] = value[12:16]
        state[key] = expanded
        changed.append((key, tuple(value.shape), tuple(expanded.shape)))

args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(checkpoint, args.output)
print(
    f"WHEEL_RESIDUAL_CHECKPOINT status=0 input={args.input} "
    f"output={args.output} old_action_dim=16 new_action_dim=20 "
    f"wheel_std={args.wheel_std:.4f}"
)
for key, old, new in changed:
    print(f"expanded {key}: {old} -> {new}")
