#!/usr/bin/env python3
"""Expand only a canonical 53-D actor to the 243-D locomotion ABI.

The source critic may use a different privileged observation contract.  It is
retained for provenance but is explicitly not compatible with the target
environment; consumers must load this checkpoint with an actor-only path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


ACTOR_KEY = "actor.0.weight"


def main() -> None:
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
    if not isinstance(state, dict) or ACTOR_KEY not in state:
        raise KeyError(f"checkpoint lacks model_state_dict[{ACTOR_KEY!r}]")
    old = state[ACTOR_KEY]
    if old.ndim != 2 or old.shape[1] != 53:
        raise ValueError(f"expected 53-D actor input, got {tuple(old.shape)}")
    expanded = old.new_zeros((old.shape[0], 243))
    expanded[:, :53].copy_(old)
    state[ACTOR_KEY] = expanded
    generator = torch.Generator(device="cpu").manual_seed(20260824)
    canonical = torch.randn(32, 53, generator=generator, dtype=old.dtype)
    extras = torch.randn(32, 190, generator=generator, dtype=old.dtype)
    error = float(
        ((canonical @ old.T) - (torch.cat((canonical, extras), 1) @ expanded.T))
        .abs()
        .max()
        .item()
    )
    if error != 0.0:
        raise RuntimeError(f"actor first-layer regression failed: {error}")
    critic = state.get("critic.0.weight")
    critic_input = int(critic.shape[1]) if isinstance(critic, torch.Tensor) else None
    payload.pop("optimizer_state_dict", None)
    payload["tandem_checkpoint_contract"] = {
        "source_checkpoint": str(source),
        "load_mode_required": "actor_only",
        "actor_observation_dim": 243,
        "actor_observation_order": [
            "canonical53",
            "body_linear_velocity3",
            "height_scan17x11",
        ],
        "source_critic_observation_dim": critic_input,
        "target_critic_compatible": False,
        "action_dim": 16,
        "control_hz": 50,
        "new_actor_columns_initialized_to_zero": 190,
        "first_layer_regression_max_abs_error": error,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"source={source}")
    print(f"output={output}")
    print(f"actor_first_layer={tuple(expanded.shape)}")
    print(f"source_critic_input={critic_input}")
    print(f"first_layer_regression_max_abs_error={error:.1f}")
    print("load_mode_required=actor_only")


if __name__ == "__main__":
    main()
