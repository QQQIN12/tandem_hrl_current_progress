"""Aggregate the read-only front-foot pre-contact descent diagnostic."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


parser = argparse.ArgumentParser()
parser.add_argument("--eval-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()


rows = []
sources = []
for terrain_seed, reset_seed in ((5, 42), (6, 43), (7, 44)):
    path = args.eval_dir / (
        f"20260825_frontdescenttilt_temporalpeak0_terrain{terrain_seed}_reset{reset_seed}.csv"
    )
    with path.open(newline="", encoding="utf-8") as handle:
        part = list(csv.DictReader(handle))
    rows.extend(part)
    sources.append(
        {"terrain_seed": terrain_seed, "reset_seed": reset_seed, "rows": len(part)}
    )


def f(row, key):
    return float(row[key])


def describe(values):
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))],
        "max": ordered[-1],
    }


passes = [row for row in rows if int(row["pass"]) == 1]
failures = [row for row in rows if int(row["pass"]) == 0]
pass_risk = [f(row, "front_precontact_descent_peak_risk") for row in passes]
failure_risk = [f(row, "front_precontact_descent_peak_risk") for row in failures]
comparisons = [
    1.0 if bad > good else 0.5 if bad == good else 0.0
    for bad in failure_risk
    for good in pass_risk
]
pass_descent_tilt = [f(row, "front_descent_tilt_peak_risk") for row in passes]
failure_descent_tilt = [
    f(row, "front_descent_tilt_peak_risk") for row in failures
]
descent_tilt_comparisons = [
    1.0 if bad > good else 0.5 if bad == good else 0.0
    for bad in failure_descent_tilt
    for good in pass_descent_tilt
]

thresholds = {}
for threshold in (0.01, 0.05, 0.10, 0.20):
    thresholds[str(threshold)] = {
        "failure_rows_at_or_above": sum(value >= threshold for value in failure_risk),
        "pass_rows_at_or_above": sum(value >= threshold for value in pass_risk),
    }

lead_rows = [
    row
    for row in failures
    if int(row["front_precontact_descent_peak_step"]) >= 0
    and int(row["first_tilt_over_0p60_step"]) >= 0
]
lead_steps = [
    int(row["first_tilt_over_0p60_step"])
    - int(row["front_precontact_descent_peak_step"])
    for row in lead_rows
]
descent_tilt_lead_rows = [
    row
    for row in failures
    if int(row["front_descent_tilt_peak_step"]) >= 0
    and int(row["first_tilt_over_0p60_step"]) >= 0
]
descent_tilt_lead_steps = [
    int(row["first_tilt_over_0p60_step"])
    - int(row["front_descent_tilt_peak_step"])
    for row in descent_tilt_lead_rows
]

report = {
    "schema": "tandem.task_a.slope_regular.front_precontact_descent_diagnostic.v1",
    "date": "2026-08-25",
    "checkpoint": "temporal-peak model_0.pt",
    "sources": sources,
    "replay": {
        "total": len(rows),
        "pass": len(passes),
        "safe_pass": sum(int(row["safe_pass"]) for row in rows),
        "termination_failures": sum(int(row["failed"]) for row in rows),
    },
    "metric_contract": {
        "feet": ["FL_foot", "FR_foot"],
        "descent_normalization_mps": [0.20, 0.45],
        "clearance_window_m": [0.02, 0.14],
        "contact_force_gate_n": 50.0,
        "tilt_normalization_rad": [0.15, 0.45],
        "terrain_height": "nearest height-scanner ray hit in world XY",
        "terrain_label_used": False,
    },
    "pass_risk": describe(pass_risk),
    "failure_risk": describe(failure_risk),
    "pairwise_auc_failure_greater_than_pass": sum(comparisons) / len(comparisons),
    "threshold_table": thresholds,
    "failure_peak_lead_steps_vs_first_tilt_over_0p60": {
        "comparable_rows": len(lead_steps),
        "peak_precedes_tilt_rows": sum(value > 0 for value in lead_steps),
        "median_steps": median(lead_steps) if lead_steps else None,
        "min_steps": min(lead_steps) if lead_steps else None,
        "max_steps": max(lead_steps) if lead_steps else None,
    },
    "front_descent_tilt_without_airborne_gate": {
        "contract": "squared normalized FL/FR downward speed times normalized tilt; no clearance, force, or terrain-label gate",
        "pass_risk": describe(pass_descent_tilt),
        "failure_risk": describe(failure_descent_tilt),
        "pairwise_auc_failure_greater_than_pass": sum(descent_tilt_comparisons)
        / len(descent_tilt_comparisons),
        "failure_peak_lead_steps_vs_first_tilt_over_0p60": {
            "comparable_rows": len(descent_tilt_lead_steps),
            "peak_precedes_tilt_rows": sum(
                value > 0 for value in descent_tilt_lead_steps
            ),
            "median_steps": median(descent_tilt_lead_steps)
            if descent_tilt_lead_steps
            else None,
            "min_steps": min(descent_tilt_lead_steps)
            if descent_tilt_lead_steps
            else None,
            "max_steps": max(descent_tilt_lead_steps)
            if descent_tilt_lead_steps
            else None,
        },
    },
    "interpretation_limit": (
        "Read-only association and timing check on one checkpoint and three geometry/reset "
        "pairs. It is not causal proof, a reward validation, or Skill acceptance."
    ),
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
