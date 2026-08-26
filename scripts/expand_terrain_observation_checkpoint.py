#!/usr/bin/env python3
"""Warm-start a 89-D terrain actor from the validated 73-D locomotion actor."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--extra_dims", type=int, default=16)
args = parser.parse_args()

checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
state = checkpoint.get("model_state_dict")
if not isinstance(state, dict):
    raise RuntimeError("checkpoint has no model_state_dict")

old_dim = 73
new_dim = old_dim + int(args.extra_dims)
changed = []
for key in ("actor.0.weight", "critic.0.weight"):
    value = state.get(key)
    if not torch.is_tensor(value) or value.ndim != 2 or value.shape[1] != old_dim:
        raise RuntimeError(f"unexpected {key} shape: {getattr(value, 'shape', None)}")
    expanded = torch.zeros(value.shape[0], new_dim, dtype=value.dtype)
    expanded[:, :old_dim] = value
    state[key] = expanded
    changed.append((key, tuple(value.shape), tuple(expanded.shape)))

for prefix in ("actor_obs_normalizer", "critic_obs_normalizer"):
    mean_key = f"{prefix}._mean"
    std_key = f"{prefix}._std"
    var_key = f"{prefix}._var"
    mean = state.get(mean_key)
    std = state.get(std_key)
    var = state.get(var_key)
    if not torch.is_tensor(mean) or mean.shape[-1] != old_dim:
        raise RuntimeError(f"unexpected {mean_key} shape")
    if not torch.is_tensor(std) or std.shape[-1] != old_dim:
        raise RuntimeError(f"unexpected {std_key} shape")
    if not torch.is_tensor(var) or var.shape[-1] != old_dim:
        raise RuntimeError(f"unexpected {var_key} shape")
    state[mean_key] = torch.cat(
        (mean, torch.zeros(*mean.shape[:-1], args.extra_dims, dtype=mean.dtype)),
        dim=-1,
    )
    state[std_key] = torch.cat(
        (std, torch.ones(*std.shape[:-1], args.extra_dims, dtype=std.dtype)),
        dim=-1,
    )
    state[var_key] = torch.cat(
        (var, torch.ones(*var.shape[:-1], args.extra_dims, dtype=var.dtype)),
        dim=-1,
    )
    changed.extend(
        (
            (mean_key, tuple(mean.shape), tuple(state[mean_key].shape)),
            (std_key, tuple(std.shape), tuple(state[std_key].shape)),
            (var_key, tuple(var.shape), tuple(state[var_key].shape)),
        )
    )

args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(checkpoint, args.output)
print(
    f"TERRAIN_OBS_CHECKPOINT status=0 input={args.input} "
    f"output={args.output} old_dim={old_dim} new_dim={new_dim}"
)
for key, old, new in changed:
    print(f"expanded {key}: {old} -> {new}")
