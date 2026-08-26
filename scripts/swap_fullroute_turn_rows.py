"""Calibrate learned FullRoute left/right output semantics in a checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
state = checkpoint["model_state_dict"]
for suffix in ("weight", "bias"):
    key = f"route_skill_decision_head.{suffix}"
    if key not in state:
        raise KeyError(f"Missing route Skill output parameter: {key}")
    value = state[key].clone()
    if value.shape[0] < 5:
        raise ValueError(f"{key} has incompatible shape {tuple(value.shape)}")
    value[[3, 4]] = value[[4, 3]]
    state[key] = value
metadata = checkpoint.get("infos")
if not isinstance(metadata, dict):
    metadata = {}
    checkpoint["infos"] = metadata
metadata["fullroute_turn_row_calibration"] = {
    "source": str(args.input),
    "swapped_actual_skill_rows": [3, 4],
    "reason": "negative world yaw produced Skill4 candidate in end-to-end trace",
}
args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(checkpoint, args.output)
print(f"SWAPPED_FULLROUTE_TURN_ROWS output={args.output}")
