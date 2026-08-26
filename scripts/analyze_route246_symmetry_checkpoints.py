#!/usr/bin/env python3
"""Audit route-input usage and left-right policy equivariance by checkpoint."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def actor_forward(state, obs):
    x = obs
    for index in (0, 2, 4):
        x = F.elu(x @ state["actor.%d.weight" % index].T + state["actor.%d.bias" % index])
    return x @ state["actor.6.weight"].T + state["actor.6.bias"]


parser = argparse.ArgumentParser()
parser.add_argument("--module", type=Path, required=True)
parser.add_argument("--checkpoint", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("task_a_symmetry_audit", args.module)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load symmetry module")
sym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sym)

generator = torch.Generator(device="cpu").manual_seed(20260825)
obs = torch.randn(2048, 246, generator=generator) * 0.25
# Keep periodic route-heading coordinates physically plausible.
yaw = (torch.rand(2048, generator=generator) - 0.5) * 0.4
obs[:, 243] = (torch.rand(2048, generator=generator) - 0.5) * 2.0
obs[:, 244] = torch.sin(yaw)
obs[:, 245] = torch.cos(yaw) - 1.0
obs_m = sym._mirror_actor_route246(obs)

results = []
for name, path_text in args.checkpoint:
    path = Path(path_text)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    with torch.inference_mode():
        action = actor_forward(state, obs)
        mirrored_observation_action = actor_forward(state, obs_m)
        expected_mirrored_action = sym._mirror_actions16(action)
        error = mirrored_observation_action - expected_mirrored_action
        route_weights = state["actor.0.weight"][:, 243:246].float()
        base_weights = state["actor.0.weight"][:, :243].float()
    results.append({
        "name": name,
        "checkpoint": str(path),
        "equivariance_mean_abs_action_error": float(error.abs().mean()),
        "equivariance_rms_action_error": float(torch.sqrt(torch.mean(error.square()))),
        "equivariance_p99_abs_action_error": float(torch.quantile(error.abs().flatten(), 0.99)),
        "equivariance_max_abs_action_error": float(error.abs().max()),
        "mean_abs_action": float(action.abs().mean()),
        "relative_mean_abs_equivariance_error": float(error.abs().mean() / action.abs().mean().clamp_min(1.0e-8)),
        "route_columns_frobenius": float(route_weights.norm()),
        "route_to_mean_base_column_l2_ratio": float(
            route_weights.norm(dim=0).mean() / base_weights.norm(dim=0).mean()
        ),
    })

source = results[0]
for item in results:
    item["mean_abs_equivariance_error_ratio_vs_source"] = (
        item["equivariance_mean_abs_action_error"]
        / max(source["equivariance_mean_abs_action_error"], 1.0e-12)
    )

report = {
    "schema": "tandem.task_a.route246_symmetry_checkpoint_audit.v1",
    "samples": 2048,
    "results": results,
    "interpretation_limit": (
        "Synthetic paired observations measure policy equivariance and route-column use. "
        "They do not establish closed-loop correction, safety, robustness, or Skill acceptance."
    ),
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
