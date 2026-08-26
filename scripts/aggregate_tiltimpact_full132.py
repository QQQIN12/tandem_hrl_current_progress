"""Aggregate full-132 tilt-impact diagnostics and replay checks."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--source_original", type=Path, required=True)
p.add_argument("--candidate_original", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
pairs = ((5, 42), (6, 43), (7, 44))
threshold = 0.10


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def load(branch, directory, original=False):
    result = {}
    for terrain_seed, reset_seed in pairs:
        if original:
            model = 9 if branch == "source" else 0
            path = directory / f"model_{model}_t{terrain_seed}_r{reset_seed}.csv"
        else:
            path = directory / f"{branch}_t{terrain_seed}_r{reset_seed}.csv"
        for row in read(path):
            key = (terrain_seed, reset_seed, int(row["terrain_column"]), int(row["env_id"]))
            result[key] = row
    return result


report_branches = {}
all_pass_risks = []
all_fail_risks = []
for branch, original_dir in (("source", a.source_original), ("candidate", a.candidate_original)):
    rows = load(branch, a.run)
    original = load(branch, original_dir, original=True)
    if rows.keys() != original.keys():
        raise RuntimeError(f"{branch} replay key mismatch")
    replay = {
        "rows": len(rows),
        "pass_mismatch_count": sum(rows[k]["pass"] != original[k]["pass"] for k in rows),
        "safe_pass_mismatch_count": sum(rows[k]["safe_pass"] != original[k]["safe_pass"] for k in rows),
        "max_tilt_abs_error_rad": max(
            abs(float(rows[k]["max_tilt_rad"]) - float(original[k]["max_tilt_rad"])) for k in rows
        ),
    }
    pass_rows = [(key, row) for key, row in rows.items() if int(row["pass"]) == 1]
    fail_rows = [(key, row) for key, row in rows.items() if int(row["pass"]) == 0]
    pass_risks = [float(row["tilt_impact_front_peak_risk"]) for _, row in pass_rows]
    fail_risks = [float(row["tilt_impact_front_peak_risk"]) for _, row in fail_rows]
    all_pass_risks.extend(pass_risks)
    all_fail_risks.extend(fail_risks)

    def distribution(values):
        return {
            "count": len(values), "min": min(values), "median": median(values),
            "p90": quantile(values, 0.90), "p95": quantile(values, 0.95), "max": max(values),
        }

    false_positive = [
        {"key": list(key), "risk": float(row["tilt_impact_front_peak_risk"]), "max_tilt_rad": float(row["max_tilt_rad"])}
        for key, row in pass_rows if float(row["tilt_impact_front_peak_risk"]) >= threshold
    ]
    false_negative = [
        {"key": list(key), "risk": float(row["tilt_impact_front_peak_risk"]), "max_tilt_rad": float(row["max_tilt_rad"])}
        for key, row in fail_rows if float(row["tilt_impact_front_peak_risk"]) < threshold
    ]
    report_branches[branch] = {
        "replay": replay,
        "pass_risk_distribution": distribution(pass_risks),
        "fail_risk_distribution": distribution(fail_risks),
        "threshold_0p10": {
            "true_positive_failures": len(fail_risks) - len(false_negative),
            "failure_count": len(fail_risks),
            "false_positive_passes": len(false_positive),
            "pass_count": len(pass_risks),
            "false_positive_rows": false_positive,
            "false_negative_rows": false_negative,
        },
    }

combined_false_positive = sum(value >= threshold for value in all_pass_risks)
combined_false_negative = sum(value < threshold for value in all_fail_risks)
report = {
    "schema": "tandem.task_a.slope_regular.tilt_impact_front_full132_diagnostic.v1",
    "metric_contract": {
        "previous_foot_downward_velocity_mps": [0.20, 0.45],
        "current_contact_force_n": [250.0, 450.0],
        "current_tilt_rad": [0.35, 0.75],
        "foot_scope": "max over FL and FR",
        "episode_reduction": "maximum over non-done policy steps",
        "decision_threshold": threshold,
    },
    "branches": report_branches,
    "combined": {
        "pass_count": len(all_pass_risks),
        "failure_count": len(all_fail_risks),
        "false_positive_passes": combined_false_positive,
        "true_positive_failures": len(all_fail_risks) - combined_false_negative,
        "false_negative_failures": combined_false_negative,
        "pass_risk_max": max(all_pass_risks),
        "failure_risk_min": min(all_fail_risks),
    },
    "interpretation_limit": "diagnostic association on the same 132-row gates; it does not prove that optimizing the metric will improve policy behavior",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
