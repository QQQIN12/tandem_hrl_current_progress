#!/usr/bin/env python3
"""Expand a canonical 53-D WheelLeg actor to the 243-D Traverse ABI.

Only the actor's first linear layer changes: the canonical 53 columns are
copied verbatim and the 190 new body-velocity/height columns are initialized
to zero.  The existing 243-D asymmetric critic is preserved byte-for-byte at
the tensor level.  The output is deliberately model-only because optimizer
slots from the 53-D first layer are shape-incompatible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


ACTOR_INPUT_KEY = "actor.0.weight"
EXPECTED_ACTOR_INPUT = 53
TARGET_ACTOR_INPUT = 243
EXPECTED_CRITIC_INPUT = 243


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(
            f"refusing to overwrite existing checkpoint: {output}"
        )

    payload = torch.load(source, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise KeyError("checkpoint lacks model_state_dict")
    source_weight = state.get(ACTOR_INPUT_KEY)
    if not isinstance(source_weight, torch.Tensor):
        raise KeyError(f"checkpoint lacks {ACTOR_INPUT_KEY}")
    if source_weight.ndim != 2 or source_weight.shape[1] != EXPECTED_ACTOR_INPUT:
        raise ValueError(
            f"expected {ACTOR_INPUT_KEY} shape (*, {EXPECTED_ACTOR_INPUT}), "
            f"got {tuple(source_weight.shape)}"
        )
    critic_weight = state.get("critic.0.weight")
    if not isinstance(critic_weight, torch.Tensor):
        raise KeyError("checkpoint lacks critic.0.weight")
    if critic_weight.ndim != 2 or critic_weight.shape[1] != EXPECTED_CRITIC_INPUT:
        raise ValueError(
            "expected existing critic input 243-D, got "
            f"{tuple(critic_weight.shape)}"
        )

    expanded = source_weight.new_zeros(
        (source_weight.shape[0], TARGET_ACTOR_INPUT)
    )
    expanded[:, :EXPECTED_ACTOR_INPUT].copy_(source_weight)
    state[ACTOR_INPUT_KEY] = expanded

    # Exact functional regression for the changed layer.  Arbitrary new
    # features must have zero influence at initialization.
    generator = torch.Generator(device="cpu").manual_seed(20260824)
    canonical = torch.randn(
        32, EXPECTED_ACTOR_INPUT, generator=generator, dtype=source_weight.dtype
    )
    extras = torch.randn(
        32,
        TARGET_ACTOR_INPUT - EXPECTED_ACTOR_INPUT,
        generator=generator,
        dtype=source_weight.dtype,
    )
    old_out = canonical @ source_weight.T
    new_out = torch.cat((canonical, extras), dim=1) @ expanded.T
    max_abs_error = float((old_out - new_out).abs().max().item())
    if max_abs_error != 0.0:
        raise RuntimeError(
            f"expanded actor first-layer regression failed: {max_abs_error}"
        )

    payload.pop("optimizer_state_dict", None)
    payload["tandem_checkpoint_contract"] = {
        "source_checkpoint": str(source),
        "model_only": True,
        "actor_observation_dim": TARGET_ACTOR_INPUT,
        "actor_observation_order": [
            "canonical53",
            "body_linear_velocity3",
            "height_scan17x11",
        ],
        "critic_observation_dim": EXPECTED_CRITIC_INPUT,
        "critic_observation_order": [
            "body_linear_velocity3",
            "canonical53",
            "height_scan17x11",
        ],
        "action_dim": 16,
        "action_order": "FR_FL_RR_RL_legs12_then_FR_FL_RR_RL_wheels4",
        "control_hz": 50,
        "new_actor_columns_initialized_to_zero": 190,
        "first_layer_regression_max_abs_error": max_abs_error,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"source={source}")
    print(f"output={output}")
    print(f"actor_first_layer={tuple(expanded.shape)}")
    print(f"critic_first_layer={tuple(critic_weight.shape)}")
    print(f"first_layer_regression_max_abs_error={max_abs_error:.1f}")
    print("optimizer_state_dict=removed")


if __name__ == "__main__":
    main()
