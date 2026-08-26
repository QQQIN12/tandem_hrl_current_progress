"""Fail-closed numerical ABI test for the accepted B2-W -> HIMLoco transplant."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F


def load_transplant_module(path: Path):
    """Load the leaf module without importing the simulator task package."""

    spec = importlib.util.spec_from_file_location("tandem_him_actor_critic_leaf", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load transplant module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def actor_forward(state: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    layer_ids = sorted(
        int(key.split(".")[1])
        for key, value in weights.items()
        if key.startswith("actor.") and key.endswith(".weight") and value.ndim == 2
    )
    value = state
    for position, layer_id in enumerate(layer_ids):
        value = F.linear(
            value,
            weights[f"actor.{layer_id}.weight"],
            weights[f"actor.{layer_id}.bias"],
        )
        if position + 1 < len(layer_ids):
            value = F.elu(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1024)
    args = parser.parse_args()
    transplant = load_transplant_module(args.module)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("model_state_dict", payload)
    actor_weights = {
        # Evaluate the algebra in float64 so column-permutation roundoff does
        # not get mistaken for a contract error. Runtime float32 can differ by
        # roughly 1e-5 solely because GEMM reduction order changes.
        key: value.detach().cpu().double()
        for key, value in source.items()
        if key.startswith("actor.")
    }
    linear_ids = sorted(
        int(key.split(".")[1])
        for key, value in actor_weights.items()
        if key.endswith(".weight") and value.ndim == 2
    )
    first_id, last_id = linear_ids[0], linear_ids[-1]
    first_key = f"actor.{first_id}.weight"
    last_weight_key = f"actor.{last_id}.weight"
    last_bias_key = f"actor.{last_id}.bias"
    if actor_weights[first_key].shape[1] != 53:
        raise SystemExit(f"source actor is not accepted observation53: {actor_weights[first_key].shape}")
    if actor_weights[last_weight_key].shape[0] != 16:
        raise SystemExit(f"source actor is not accepted action16: {actor_weights[last_weight_key].shape}")

    transplanted = {key: value.clone() for key, value in actor_weights.items()}
    target_first = actor_weights[first_key].new_zeros(
        actor_weights[first_key].shape[0], 76
    )
    transplanted[first_key] = transplant.transplant_accepted_b2w_input_weight(
        actor_weights[first_key], target_first
    )
    transplanted[last_weight_key] = transplant.transplant_accepted_b2w_output(
        actor_weights[last_weight_key]
    )
    transplanted[last_bias_key] = transplant.transplant_accepted_b2w_output(
        actor_weights[last_bias_key]
    )

    generator = torch.Generator().manual_seed(20260821)
    accepted_obs = torch.randn(args.samples, 53, generator=generator, dtype=torch.float64)
    him_input = transplant.accepted_b2w_observation_to_him_actor_input(accepted_obs)
    with torch.no_grad():
        accepted_action = actor_forward(accepted_obs, actor_weights)
        him_source_action = actor_forward(him_input, transplanted)
    accepted_from_him = torch.empty_like(him_source_action)
    accepted_from_him[:, list(transplant.ACCEPTED_B2W_TO_HIM_SOURCE_ACTION)] = him_source_action
    error = (accepted_action - accepted_from_him).abs()
    print(f"samples={args.samples}")
    print(f"max_abs_error={error.max().item():.9g}")
    print(f"mean_abs_error={error.mean().item():.9g}")
    if not torch.allclose(accepted_action, accepted_from_him, atol=1.0e-10, rtol=1.0e-10):
        raise SystemExit("FAIL: accepted B2-W behavior was not preserved")
    print("PASS: accepted B2-W actor behavior preserved through HIMLoco ABI")


if __name__ == "__main__":
    main()
