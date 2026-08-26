#!/usr/bin/env python3
"""Append three zero-initialized route-state columns to a unified actor."""

import argparse
from pathlib import Path

import torch


ACTOR_KEY = "actor.0.weight"
CRITIC_KEY = "critic.0.weight"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(output)

    payload = torch.load(source, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise KeyError("checkpoint lacks model_state_dict")
    actor = state.get(ACTOR_KEY)
    critic = state.get(CRITIC_KEY)
    if not isinstance(actor, torch.Tensor) or tuple(actor.shape)[1] != 243:
        raise ValueError(f"expected 243-D actor input, got {getattr(actor, 'shape', None)}")
    if not isinstance(critic, torch.Tensor) or tuple(critic.shape)[1] != 243:
        raise ValueError(f"expected unchanged 243-D critic, got {getattr(critic, 'shape', None)}")

    expanded = actor.new_zeros((actor.shape[0], 246))
    expanded[:, :243].copy_(actor)
    state[ACTOR_KEY] = expanded
    generator = torch.Generator(device="cpu").manual_seed(20260824)
    base = torch.randn(32, 243, generator=generator, dtype=actor.dtype)
    route = torch.randn(32, 3, generator=generator, dtype=actor.dtype)
    regression_error = float(
        ((base @ actor.T) - (torch.cat((base, route), 1) @ expanded.T))
        .abs()
        .max()
        .item()
    )
    if regression_error != 0.0:
        raise RuntimeError(f"actor first-layer regression failed: {regression_error}")

    payload.pop("optimizer_state_dict", None)
    payload["tandem_checkpoint_contract"] = {
        "source_checkpoint": str(source),
        "load_mode_required": "full_model_without_optimizer",
        "actor_observation_dim": 246,
        "actor_observation_order": [
            "canonical53",
            "body_linear_velocity3",
            "height_scan17x11",
            "normalized_local_lateral_offset1",
            "sin_route_yaw_error1",
            "cos_route_yaw_error_minus_one1",
        ],
        "critic_observation_dim": 243,
        "critic_unchanged": True,
        "action_dim": 16,
        "control_hz": 50,
        "new_actor_columns_initialized_to_zero": 3,
        "first_layer_regression_max_abs_error": regression_error,
        "terrain_label_observation": False,
        "scripted_control": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"source={source}")
    print(f"output={output}")
    print(f"actor_first_layer={tuple(expanded.shape)}")
    print(f"critic_first_layer={tuple(critic.shape)}")
    print(f"first_layer_regression_max_abs_error={regression_error:.1f}")


if __name__ == "__main__":
    main()
