"""Build and verify a 16-D inference checkpoint from the validated 4-D actor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--template", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
args = parser.parse_args()

teacher_payload = torch.load(args.teacher, map_location="cpu", weights_only=False)
target_payload = torch.load(args.template, map_location="cpu", weights_only=False)
source = teacher_payload["model_state_dict"]
target = target_payload["model_state_dict"]
copied = []

for key, source_value in source.items():
    if key.startswith("actor_obs_normalizer.") and key in target:
        if source_value.shape != target[key].shape:
            raise RuntimeError(f"Normalizer shape mismatch for {key}")
        target[key] = source_value.clone()
        copied.append(f"{key}:exact")
        continue
    if not key.startswith("actor.") or key not in target:
        continue
    if source_value.shape == target[key].shape:
        target[key] = source_value.clone()
        copied.append(f"{key}:exact")
    elif source_value.ndim == 2 and source_value.shape[0] == 4 and target[key].shape[0] == 16:
        merged = torch.zeros_like(target[key])
        merged[12:16] = source_value
        target[key] = merged
        copied.append(f"{key}:wheel-rows-12-16")
    elif source_value.ndim == 1 and source_value.shape[0] == 4 and target[key].shape[0] == 16:
        merged = torch.zeros_like(target[key])
        merged[12:16] = source_value
        target[key] = merged
        copied.append(f"{key}:wheel-bias-12-16")

required = {
    "actor.0.weight:exact",
    "actor.4.weight:wheel-rows-12-16",
    "actor.4.bias:wheel-bias-12-16",
}
missing = required.difference(copied)
normalizer_copies = [item for item in copied if item.startswith("actor_obs_normalizer.")]
if missing or not normalizer_copies:
    raise RuntimeError(
        f"Incomplete exact transfer: missing={sorted(missing)} "
        f"normalizer_copies={normalizer_copies}"
    )

# Exploration state is explicit for safe continuation; deterministic inference ignores it.
if "std" in target:
    target["std"][:12].fill_(0.05)
    target["std"][12:16].fill_(0.20)
elif "log_std" in target:
    target["log_std"][:12].fill_(torch.log(torch.tensor(0.05)))
    target["log_std"][12:16].fill_(torch.log(torch.tensor(0.20)))

# Verify every copied tensor and the zero leg-output contract before writing.
for item in copied:
    key, mode = item.rsplit(":", 1)
    if mode == "exact" and not torch.equal(target[key], source[key]):
        raise RuntimeError(f"Exact-copy verification failed for {key}")
if not torch.count_nonzero(target["actor.4.weight"][:12]).item() == 0:
    raise RuntimeError("Leg actor rows are not zero")
if not torch.count_nonzero(target["actor.4.bias"][:12]).item() == 0:
    raise RuntimeError("Leg actor bias is not zero")
if not torch.equal(target["actor.4.weight"][12:16], source["actor.4.weight"]):
    raise RuntimeError("Wheel actor rows do not equal teacher")
if not torch.equal(target["actor.4.bias"][12:16], source["actor.4.bias"]):
    raise RuntimeError("Wheel actor bias does not equal teacher")

target_payload["model_state_dict"] = target
target_payload["iter"] = 0
args.output.parent.mkdir(parents=True, exist_ok=True)
args.manifest.parent.mkdir(parents=True, exist_ok=True)
torch.save(target_payload, args.output)
manifest = {
    "status": 0,
    "method": "exact_actor_and_actor_observation_normalizer_transfer",
    "teacher": str(args.teacher),
    "template": str(args.template),
    "output": str(args.output),
    "copied": copied,
    "leg_output_rows_nonzero": 0,
    "wheel_output_rows_equal_teacher": True,
}
args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, sort_keys=True), flush=True)
