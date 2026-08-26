"""Audit exact frozen/trainable checkpoint partitions after one update."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
source = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
candidate = torch.load(a.candidate, map_location="cpu", weights_only=False)["model_state_dict"]
if source.keys() != candidate.keys():
    raise RuntimeError("source and smoke checkpoint key sets differ")

trainable_prefixes = ("memory_a.", "memory_c.", "residual_actor.", "residual_critic.")
protected_keys = [key for key in source if not key.startswith(trainable_prefixes)]
protected_error = max(
    float((candidate[key] - source[key]).abs().max()) for key in protected_keys
)
deltas = {}
for prefix in trainable_prefixes:
    keys = [key for key in source if key.startswith(prefix)]
    deltas[prefix.rstrip(".")] = max(
        float((candidate[key] - source[key]).abs().max()) for key in keys
    )
passed = protected_error == 0.0 and all(value > 0.0 for value in deltas.values())
report = {
    "schema": "tandem.task_a.slope_regular.temporalimpact_smoke_parameter_audit.v1",
    "passed": passed,
    "source": str(a.source), "candidate": str(a.candidate),
    "protected_parameter_max_error": protected_error,
    "trainable_parameter_max_deltas": deltas,
    "protected_key_count": len(protected_keys),
    "state_key_count": len(source),
    "interpretation_limit": "One-update partition and serialization only; no behavior claim.",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
raise SystemExit(0 if passed else 1)
