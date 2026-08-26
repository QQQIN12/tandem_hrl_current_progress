"""Compare matched perturbed rows for temporal source and peak-increment candidate."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--candidate", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

pairs = ((5, 42), (6, 43), (7, 44))
identity_fields = (
    "initial_local_x_m", "initial_local_y_m", "initial_local_z_m", "initial_yaw_rad",
    "initial_vx_mps", "initial_vy_mps", "initial_vz_mps", "initial_roll_rate_radps",
    "initial_pitch_rate_radps", "initial_yaw_rate_radps",
)


def load(directory: Path, model: int):
    rows = {}
    for terrain_seed, reset_seed in pairs:
        path = directory / f"model_{model}_t{terrain_seed}_r{reset_seed}.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (terrain_seed, reset_seed, int(row["terrain_column"]), int(row["env_id"]))
                rows[key] = row
    return rows


source = load(args.source, 9)
candidate = load(args.candidate, 0)
if source.keys() != candidate.keys():
    raise RuntimeError("matched row key sets differ")

max_reset_error = max(
    abs(float(source[key][field]) - float(candidate[key][field]))
    for key in source for field in identity_fields
)
source_fail = {key for key, row in source.items() if int(row["pass"]) == 0}
candidate_fail = {key for key, row in candidate.items() if int(row["pass"]) == 0}
shared = source_fail & candidate_fail
source_only = source_fail - candidate_fail
candidate_only = candidate_fail - source_fail


def describe(keys):
    result = []
    for key in sorted(keys):
        a, b = source[key], candidate[key]
        result.append({
            "terrain_seed": key[0], "reset_seed": key[1], "terrain_column": key[2], "env_id": key[3],
            "source_max_tilt_rad": float(a["max_tilt_rad"]),
            "candidate_max_tilt_rad": float(b["max_tilt_rad"]),
            "source_peak_time_s": float(a["peak_tilt_time_s"]),
            "candidate_peak_time_s": float(b["peak_tilt_time_s"]),
            "source_peak_progress_m": float(a["peak_tilt_progress_m"]),
            "candidate_peak_progress_m": float(b["peak_tilt_progress_m"]),
            "source_max_ang_vel_xy_radps": float(a["max_root_ang_vel_xy_radps"]),
            "candidate_max_ang_vel_xy_radps": float(b["max_root_ang_vel_xy_radps"]),
            "source_wheel_p99_radps": float(a["wheel_p99_radps"]),
            "candidate_wheel_p99_radps": float(b["wheel_p99_radps"]),
        })
    return result


report = {
    "schema": "tandem.task_a.slope_regular.temporal_peak_matched_failure_comparison.v1",
    "source_checkpoint": "temporal-residual model_9.pt",
    "candidate_checkpoint": "temporal-peak model_0.pt",
    "matched_rows": len(source),
    "max_initial_reset_field_error": max_reset_error,
    "source_fail_count": len(source_fail),
    "candidate_fail_count": len(candidate_fail),
    "shared_fail_count": len(shared),
    "source_only_fail_count": len(source_only),
    "candidate_only_fail_count": len(candidate_only),
    "shared_failures": describe(shared),
    "source_only_failures": describe(source_only),
    "candidate_only_failures": describe(candidate_only),
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}))
