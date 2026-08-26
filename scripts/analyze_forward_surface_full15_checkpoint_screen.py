#!/usr/bin/env python3
"""Compare ForwardSurface checkpoint screens with their cross14 source."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


parser = argparse.ArgumentParser()
parser.add_argument("--source_csv", type=Path, required=True)
parser.add_argument("--candidate", action="append", nargs=2, metavar=("NAME", "CSV"), required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--wheel_p99_limit", type=float, default=12.0)
args = parser.parse_args()

LEVELS = list(range(15))
FORWARD_LEVELS = list(range(10)) + [14]
FAMILIES = {
    "flat": [0, 1, 14],
    "rough": [2, 3, 4, 5],
    "slope_regular": [6, 8],
    "slope_inverted": [7, 9],
    "stairs": [10, 11, 12, 13],
}
FLOAT_FIELDS = (
    "max_progress_m",
    "mean_vx_mps",
    "max_abs_lateral_m",
    "max_abs_yaw_rad",
    "max_tilt_rad",
    "wheel_p99_radps",
    "wheel_peak_radps",
)


def load(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("terrain_level", "failed", "completed_segment", "pass", "steps_survived"):
            row[key] = int(row[key])
        for key in FLOAT_FIELDS:
            row[key] = float(row[key])
    if len(rows) != 300:
        raise ValueError(f"{path}: expected 300 rows, got {len(rows)}")
    counts = Counter(row["terrain_level"] for row in rows)
    if counts != Counter({level: 20 for level in LEVELS}):
        raise ValueError(f"{path}: unexpected level counts {dict(counts)}")
    return rows


def aggregate(rows):
    levels = []
    for level in LEVELS:
        selected = [row for row in rows if row["terrain_level"] == level]
        unique_signatures = {
            tuple(row[key] for key in ("failed", "completed_segment", "pass") + FLOAT_FIELDS)
            for row in selected
        }
        record = {
            "level": level,
            "terrain_family": selected[0]["terrain_family"],
            "columns": len(selected),
            "deterministic_unique_signatures": len(unique_signatures),
            "success_columns": sum(row["pass"] for row in selected),
            "failure_columns": sum(row["failed"] for row in selected),
            "unfinished_columns": sum(
                not row["failed"] and not row["completed_segment"] for row in selected
            ),
            "behavior_row_pass": all(row["pass"] == 1 for row in selected),
        }
        for key in FLOAT_FIELDS:
            values = [row[key] for row in selected]
            record[f"{key}_median"] = median(values)
            record[f"{key}_max"] = max(values)
        record["wheel_p99_row_pass"] = record["wheel_p99_radps_max"] <= args.wheel_p99_limit
        record["behavior_and_wheel_row_pass"] = (
            record["behavior_row_pass"] and record["wheel_p99_row_pass"]
        )
        levels.append(record)

    by_level = {row["level"]: row for row in levels}
    families = {}
    for name, member_levels in FAMILIES.items():
        chosen = [by_level[level] for level in member_levels]
        families[name] = {
            "levels": member_levels,
            "behavior_rows_passed": sum(row["behavior_row_pass"] for row in chosen),
            "behavior_and_wheel_rows_passed": sum(
                row["behavior_and_wheel_row_pass"] for row in chosen
            ),
            "rows_total": len(chosen),
            "max_lateral_m": max(row["max_abs_lateral_m_max"] for row in chosen),
            "max_yaw_rad": max(row["max_abs_yaw_rad_max"] for row in chosen),
            "max_tilt_rad": max(row["max_tilt_rad_max"] for row in chosen),
            "max_wheel_p99_radps": max(row["wheel_p99_radps_max"] for row in chosen),
            "max_wheel_peak_radps": max(row["wheel_peak_radps_max"] for row in chosen),
        }
    forward = [by_level[level] for level in FORWARD_LEVELS]
    return {
        "levels": levels,
        "families": families,
        "forward_surface_gate": {
            "levels": FORWARD_LEVELS,
            "behavior_rows_passed": sum(row["behavior_row_pass"] for row in forward),
            "behavior_and_wheel_rows_passed": sum(
                row["behavior_and_wheel_row_pass"] for row in forward
            ),
            "rows_total": len(forward),
            "all_behavior_pass": all(row["behavior_row_pass"] for row in forward),
            "all_wheel_p99_pass": all(row["wheel_p99_row_pass"] for row in forward),
            "preliminary_fixed_seed_gate_pass": all(
                row["behavior_and_wheel_row_pass"] for row in forward
            ),
        },
        "behavior_rows_passed_all15": sum(row["behavior_row_pass"] for row in levels),
        "behavior_and_wheel_rows_passed_all15": sum(
            row["behavior_and_wheel_row_pass"] for row in levels
        ),
        "all_columns_are_deterministic_copies_within_row": all(
            row["deterministic_unique_signatures"] == 1 for row in levels
        ),
    }


source_rows = load(args.source_csv)
source = aggregate(source_rows)
candidates = []
for name, csv_path in args.candidate:
    aggregate_result = aggregate(load(Path(csv_path)))
    source_levels = {row["level"]: row for row in source["levels"]}
    deltas = []
    for row in aggregate_result["levels"]:
        base = source_levels[row["level"]]
        deltas.append(
            {
                "level": row["level"],
                "behavior_pass_change": int(row["behavior_row_pass"])
                - int(base["behavior_row_pass"]),
                "progress_median_delta_m": row["max_progress_m_median"]
                - base["max_progress_m_median"],
                "lateral_max_delta_m": row["max_abs_lateral_m_max"]
                - base["max_abs_lateral_m_max"],
                "yaw_max_delta_rad": row["max_abs_yaw_rad_max"]
                - base["max_abs_yaw_rad_max"],
                "tilt_max_delta_rad": row["max_tilt_rad_max"]
                - base["max_tilt_rad_max"],
                "wheel_p99_max_delta_radps": row["wheel_p99_radps_max"]
                - base["wheel_p99_radps_max"],
                "wheel_peak_max_delta_radps": row["wheel_peak_radps_max"]
                - base["wheel_peak_radps_max"],
            }
        )
    candidates.append({"name": name, **aggregate_result, "deltas_vs_source": deltas})

eligible = [
    item["name"]
    for item in candidates
    if item["forward_surface_gate"]["preliminary_fixed_seed_gate_pass"]
]
payload = {
    "schema": "tandem.task_a.forward_surface_full15_comparison_decision.v1",
    "evidence_scope": {
        "seed": 42,
        "rows": LEVELS,
        "columns_per_row": 20,
        "steps": 600,
        "command_vx_mps": 0.4,
        "domain_randomization": False,
        "wheel_p99_limit_radps": args.wheel_p99_limit,
        "forward_surface_gate_levels": FORWARD_LEVELS,
    },
    "source": {"name": "cross14", "csv": str(args.source_csv), **source},
    "candidates": candidates,
    "eligible_candidates": eligible,
    "promote_checkpoint": eligible[0] if len(eligible) == 1 else None,
    "decision": (
        "one_preliminary_candidate" if len(eligible) == 1
        else "multiple_preliminary_candidates_need_tiebreak" if len(eligible) > 1
        else "reject_all_candidates_at_fixed_seed_gate"
    ),
    "acceptance": False,
    "interpretation_limit": (
        "All 20 columns are checked for deterministic duplication. Even a preliminary gate pass "
        "would require multi-seed, command tracking, turning, braking, and continuous-route evidence "
        "before Skill Library acceptance. Stairs rows are regression diagnostics, not part of the "
        "ForwardSurface specialization gate."
    ),
}
args.out.write_text(json.dumps(payload, indent=2) + "\n")
print(args.out)
