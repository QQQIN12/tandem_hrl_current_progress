#!/usr/bin/env python3
"""Measure learned dependence on the three appended route-state channels."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def actor_forward(state, obs):
    x = obs
    for index in (0, 2, 4):
        x = F.elu(x @ state[f"actor.{index}.weight"].T + state[f"actor.{index}.bias"])
    return x @ state["actor.6.weight"].T + state["actor.6.bias"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generator = torch.Generator(device="cpu").manual_seed(20260824)
    base = torch.randn(512, 243, generator=generator) * 0.35
    route_cases = {
        "center": (0.0, 0.0, 0.0),
        "positive_lateral_positive_yaw": (1.0, 0.19866933, -0.01993342),
        "negative_lateral_negative_yaw": (-1.0, -0.19866933, -0.01993342),
        "positive_lateral_zero_yaw": (1.0, 0.0, 0.0),
        "negative_lateral_zero_yaw": (-1.0, 0.0, 0.0),
    }
    results = []
    for name, path_text in args.checkpoint:
        path = Path(path_text)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"]
        first = state["actor.0.weight"].float()
        if tuple(first.shape) != (512, 246):
            raise ValueError(f"{name}: expected (512, 246), got {tuple(first.shape)}")
        route_weights = first[:, -3:]
        base_weights = first[:, :-3]
        obs_center = torch.cat((base, torch.zeros(512, 3)), dim=1)
        center_action = actor_forward(state, obs_center)
        sensitivities = {}
        for case_name, values in route_cases.items():
            route = torch.tensor(values).repeat(512, 1)
            action = actor_forward(state, torch.cat((base, route), dim=1))
            delta = action - center_action
            sensitivities[case_name] = {
                "mean_abs_action_delta": float(delta.abs().mean().item()),
                "p99_abs_action_delta": float(torch.quantile(delta.abs().flatten(), 0.99).item()),
                "max_abs_action_delta": float(delta.abs().max().item()),
            }
        results.append(
            {
                "name": name,
                "checkpoint": str(path),
                "route_column_l2": [float(route_weights[:, i].norm().item()) for i in range(3)],
                "route_column_max_abs": [float(route_weights[:, i].abs().max().item()) for i in range(3)],
                "route_columns_frobenius": float(route_weights.norm().item()),
                "mean_base_column_l2": float(base_weights.norm(dim=0).mean().item()),
                "route_to_mean_base_column_l2_ratio": float(
                    route_weights.norm(dim=0).mean().item() / base_weights.norm(dim=0).mean().item()
                ),
                "synthetic_action_sensitivity": sensitivities,
            }
        )
    payload = {
        "schema": "tandem.task_a.route246_actor_column_audit.v1",
        "route_columns": [
            "normalized_local_lateral_offset",
            "sin_route_yaw_error",
            "cos_route_yaw_error_minus_one",
        ],
        "results": results,
        "interpretation_limit": "Weight norms and synthetic perturbations show whether the actor uses route inputs, not whether the resulting closed-loop behavior is correct or accepted.",
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
