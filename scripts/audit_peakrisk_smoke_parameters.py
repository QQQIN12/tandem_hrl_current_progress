"""Audit the allowed parameter delta after a peak-risk PPO smoke update."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--stability_residual", action="store_true")
a = p.parse_args()

source = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
candidate = torch.load(a.candidate, map_location="cpu", weights_only=False)["model_state_dict"]
first_delta = candidate["actor.0.weight"] - source["actor.0.weight"]
stability_max = float(first_delta[:, :6].abs().max())
protected_legacy = float(
    first_delta[:, 6:53].abs().max() if a.stability_residual else first_delta[:, :53].abs().max()
)
appended_max = float((candidate["actor.0.weight"][:, 53:] - source["actor.0.weight"][:, 53:]).abs().max())
appended_l1 = float((candidate["actor.0.weight"][:, 53:] - source["actor.0.weight"][:, 53:]).abs().sum())
other_actor = max(
    float((candidate[k] - source[k]).abs().max())
    for k in source if k.startswith("actor.") and k != "actor.0.weight"
)
noise_keys = [k for k in source if k in ("std", "log_std") or "noise" in k]
noise = max((float((candidate[k] - source[k]).abs().max()) for k in noise_keys), default=0.0)
critic = max(
    float((candidate[k] - source[k]).abs().max())
    for k in source if k.startswith("critic.")
)
passed = (
    protected_legacy == 0.0 and appended_max > 0.0
    and (stability_max > 0.0 if a.stability_residual else True)
    and other_actor == 0.0 and noise == 0.0 and critic > 0.0
)
result = {
    "schema": "tandem.task_a.slope_regular_peakrisk_smoke_parameter_audit.v1",
    "source": str(a.source), "candidate": str(a.candidate), "passed": passed,
    "stability_columns_0_to_5_max_delta": stability_max,
    "protected_legacy_max_delta": protected_legacy,
    "appended190_max_delta": appended_max,
    "appended190_l1_delta": appended_l1,
    "other_actor_max_delta": other_actor,
    "noise_max_delta": noise,
    "critic_max_delta": critic,
    "interpretation_limit": "Optimizer partition only; no behavior or Skill acceptance claim.",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
if not passed:
    raise SystemExit(1)
