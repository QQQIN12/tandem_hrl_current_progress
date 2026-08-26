"""Check whether front-foot descent risk crosses before the tilt gate in saved traces."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


p = argparse.ArgumentParser()
p.add_argument("--trace-dir", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

details = []
for terrain_seed, reset_seed in ((6, 43), (7, 44)):
    trace_path = a.trace_dir / f"candidate_t{terrain_seed}_r{reset_seed}_trace.csv"
    eval_path = a.trace_dir / f"candidate_t{terrain_seed}_r{reset_seed}_eval.csv"
    with eval_path.open(newline="", encoding="utf-8") as handle:
        eval_rows = {int(row["env_id"]): row for row in csv.DictReader(handle)}
    with trace_path.open(newline="", encoding="utf-8") as handle:
        trace_rows = list(csv.DictReader(handle))
    env_ids = sorted({int(row["env_id"]) for row in trace_rows})
    for env_id in env_ids:
        rows = [row for row in trace_rows if int(row["env_id"]) == env_id]
        first_risk = None
        first_tilt = None
        peak_risk = 0.0
        for row in rows:
            tilt = float(row["tilt_rad"])
            descent = max(
                0.0,
                min(
                    1.0,
                    (-min(float(row["foot_vel_0_z_w_mps"]), float(row["foot_vel_1_z_w_mps"])) - 0.20)
                    / 0.25,
                ),
            )
            tilt_context = max(0.0, min(1.0, (tilt - 0.15) / 0.30))
            risk = descent * descent * tilt_context
            step = int(row["step"])
            peak_risk = max(peak_risk, risk)
            if first_risk is None and risk >= 0.50:
                first_risk = step
            if first_tilt is None and tilt >= 0.60:
                first_tilt = step
        eval_row = eval_rows[env_id]
        details.append(
            {
                "terrain_seed": terrain_seed,
                "reset_seed": reset_seed,
                "env_id": env_id,
                "terrain_column": int(eval_row["terrain_column"]),
                "pass": int(eval_row["pass"]),
                "peak_risk": peak_risk,
                "first_risk_ge_0p50_step": first_risk,
                "first_tilt_ge_0p60_step": first_tilt,
                "lead_steps": (
                    first_tilt - first_risk
                    if first_risk is not None and first_tilt is not None
                    else None
                ),
            }
        )

failures = [row for row in details if row["pass"] == 0]
passes = [row for row in details if row["pass"] == 1]
failure_leads = [row["lead_steps"] for row in failures if row["lead_steps"] is not None]
report = {
    "schema": "tandem.task_a.slope_regular.front_descent_trace_timing.v1",
    "scope": "saved enhanced matched-row traces for temporal-peak model0, terrain seeds 6 and 7",
    "risk_contract": "square(normalized max FL/FR downward speed 0.20..0.45 mps) times normalized tilt 0.15..0.45 rad",
    "threshold": 0.50,
    "traced_rows": len(details),
    "failure_rows": len(failures),
    "pass_rows": len(passes),
    "failure_rows_crossing_threshold": sum(row["first_risk_ge_0p50_step"] is not None for row in failures),
    "pass_rows_crossing_threshold": sum(row["first_risk_ge_0p50_step"] is not None for row in passes),
    "failure_lead_steps": {
        "count": len(failure_leads),
        "positive_count": sum(value > 0 for value in failure_leads),
        "median": median(failure_leads) if failure_leads else None,
        "min": min(failure_leads) if failure_leads else None,
        "max": max(failure_leads) if failure_leads else None,
    },
    "rows": details,
    "interpretation_limit": "Targeted matched traces only; timing evidence is not a reward or policy acceptance result.",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
