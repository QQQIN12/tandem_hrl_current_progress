"""Aggregate the predeclared regular-slope peak-risk screen."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument(
    "--branch",
    choices=("peakrisk", "stabilityresidual", "temporalresidual", "temporalpeak", "temporalimpact", "temporalimpact_exposure"),
    default="peakrisk",
)
p.add_argument("--models", type=int, nargs="+", default=(0, 2, 4))
a = p.parse_args()

models = {}
for model in a.models:
    rows = []
    sources = []
    for terrain_seed, reset_seed in ((5, 42), (6, 43), (7, 44)):
        path = (
            a.run
            / f"20260825_temporalimpact_exposure_model{model}_terrain{terrain_seed}_reset{reset_seed}_perturbed.csv"
            if a.branch == "temporalimpact_exposure"
            else a.run / f"model_{model}_t{terrain_seed}_r{reset_seed}.csv"
        )
        with path.open(newline="", encoding="utf-8") as handle:
            part = list(csv.DictReader(handle))
        rows.extend(part)
        sources.append({"terrain_seed": terrain_seed, "reset_seed": reset_seed, "rows": len(part)})

    def num(row, key):
        return float(row[key])

    failures = [row for row in rows if int(row["pass"]) == 0]
    result = {
        "checkpoint": f"model_{model}.pt",
        "sources": sources,
        "total": len(rows),
        "pass": sum(int(row["pass"]) for row in rows),
        "safe_pass": sum(int(row["safe_pass"]) for row in rows),
        "termination_failures": sum(int(row["failed"]) for row in rows),
        "wheel_p99_max_radps": max(num(row, "wheel_p99_radps") for row in rows),
        "max_lateral_m": max(num(row, "max_abs_lateral_m") for row in rows),
        "max_yaw_rad": max(num(row, "max_abs_yaw_rad") for row in rows),
        "max_tilt_rad": max(num(row, "max_tilt_rad") for row in rows),
        "failure_reasons_overlapping": {
            "termination": sum(int(row["failed"]) != 0 for row in failures),
            "incomplete": sum(int(row["completed_segment"]) == 0 for row in failures),
            "progress_below_1m": sum(num(row, "max_progress_m") < 1.0 for row in failures),
            "mean_vx_below_0p08": sum(num(row, "mean_vx_mps") < 0.08 for row in failures),
            "lateral_over_1m": sum(num(row, "max_abs_lateral_m") > 1.0 for row in failures),
            "yaw_over_0p60": sum(num(row, "max_abs_yaw_rad") > 0.60 for row in failures),
            "tilt_over_0p60": sum(num(row, "max_tilt_rad") > 0.60 for row in failures),
            "wheel_p99_over_12": sum(num(row, "wheel_p99_radps") > 12.0 for row in failures),
        },
        "failed_peak_tilt_time_s_median": median(num(row, "peak_tilt_time_s") for row in failures) if failures else None,
        "failed_peak_tilt_progress_m_median": median(num(row, "peak_tilt_progress_m") for row in failures) if failures else None,
        "failed_final_tilt_rad_median": median(num(row, "final_tilt_rad") for row in failures) if failures else None,
    }
    if "tilt_impact_front_peak_risk" in rows[0]:
        result["tilt_impact_front_peak_risk_max"] = max(
            num(row, "tilt_impact_front_peak_risk") for row in rows
        )
        result["tilt_impact_front_peak_risk_failure_median"] = (
            median(num(row, "tilt_impact_front_peak_risk") for row in failures)
            if failures else None
        )
    result["accepted"] = (
        result["pass"] == 132 and result["safe_pass"] == 132
        and result["termination_failures"] == 0 and result["wheel_p99_max_radps"] <= 12.0
    )
    models[str(model)] = result

stability = a.branch == "stabilityresidual"
temporal = a.branch == "temporalresidual"
temporal_peak = a.branch == "temporalpeak"
temporal_impact = a.branch == "temporalimpact"
temporal_impact_exposure = a.branch == "temporalimpact_exposure"
temporal_impact_family = temporal_impact or temporal_impact_exposure
decision = {
    "schema": (
        "tandem.task_a.slope_regular_temporalimpact_exposure_train6_decision.v1"
        if temporal_impact_exposure else (
        "tandem.task_a.slope_regular_temporalimpact_train5_decision.v1"
        if temporal_impact else (
        "tandem.task_a.slope_regular_temporalpeak_train5_decision.v1"
        if temporal_peak else (
        "tandem.task_a.slope_regular_temporalresidual_train10_decision.v1"
        if temporal else (
            "tandem.task_a.slope_regular_stabilityresidual_train5_decision.v1"
            if stability else "tandem.task_a.slope_regular_peakrisk_train5_decision.v1"
        ))))
    ),
    "date": "2026-08-25",
    "source_baseline": ({
        "checkpoint": "temporal-peak model_0.pt",
        "pass": 121, "safe_pass": 121, "total": 132,
        "termination_failures": 0, "wheel_p99_max_radps": 10.284939765930176,
    } if temporal_impact_family else {
        "checkpoint": "temporal-residual model_9.pt",
        "pass": 121, "total": 132, "termination_failures": 0,
        "wheel_p99_max_radps": 12.6630,
    } if temporal_peak else {
        "checkpoint": "height-feedback-only residual model_10.pt",
        "pass": 116, "total": 132, "termination_failures": 0,
        "wheel_p99_max_radps": 10.2032,
    }),
    "fixed_screen": ({
        "model2": "12/12 safe, wheel p99 max 8.251974",
        "model4": "12/12 safe, wheel p99 max 8.183908",
        "model5": "12/12 safe, wheel p99 max 8.183250",
    } if temporal_impact_exposure else {
        "model0": "12/12 safe, wheel p99 max 8.0579",
        "model2": "12/12 safe, wheel p99 max 8.0671",
        "model4": "12/12 safe, wheel p99 max 8.3187",
    } if temporal_impact else {
        "model0": "12/12 safe, wheel p99 max 8.0919",
        "model2": "12/12 safe, wheel p99 max 8.2787",
        "model4": "12/12 safe, wheel p99 max 8.2876",
    } if temporal_peak else ({
        "model0": "12/12 safe, wheel p99 max 8.0949",
        "model5": "12/12 safe, wheel p99 max 8.1625",
        "model9": "12/12 safe, wheel p99 max 8.1878",
    } if temporal else ({
        "model0": "12/12 safe, wheel p99 max 8.1588",
        "model2": "12/12 safe, wheel p99 max 8.1397",
        "model4": "12/12 safe, wheel p99 max 8.2117",
    } if stability else {
        "model0": "12/12 safe, wheel p99 max 7.9515",
        "model2": "12/12 safe, wheel p99 max 8.0271",
        "model4": "12/12 safe, wheel p99 max 8.5030",
    }))),
    "perturbed_screen": models,
    "accepted_checkpoint": None,
    "decision": (
        "reject all checkpoints for Skill acceptance and do not extend or retune the exposure-corrected temporal-impact branch"
        if temporal_impact_exposure else (
        "reject all checkpoints for Skill acceptance and do not resume or extend the 24-step-by-5 temporal impact run"
        if temporal_impact else (
        "reject all checkpoints for Skill acceptance and do not extend or retune this temporal peak-increment branch"
        if temporal_peak else (
        "reject all checkpoints for Skill acceptance and do not extend this temporal-residual branch"
        if temporal else (
            "reject all checkpoints and do not extend or widen this stability-residual branch"
            if stability else "reject all checkpoints and do not extend or retune this thresholded peak-risk branch"
        ))))
    ),
    "reason": (
        "the corrected 192-step rollout exposed the target reward, but no checkpoint reached the predeclared 132/132 safe gate; therefore the checkpoints and this reward branch are rejected"
        if temporal_impact_exposure else (
        "all checkpoints regressed, but the target risk was not substantively exposed: the run covered 120 policy steps while independent training-distribution probing found risk over 0.10 first at median step 332 and p90 step 426; the logged impact term stayed zero, so this run rejects its checkpoints but does not adjudicate the mechanism"
        if temporal_impact else (
        "the best checkpoint still failed the 132/132 Skill acceptance gate; this branch is an acquisition result only"
        if temporal_peak else (
        "model9 improved behavior from 116 to 121 with zero terminations but retained 11 failures and one wheel-p99 row above 12 rad/s; model0/model5 regressed"
        if temporal else (
            "model0 gained one behavior pass but violated wheel safety; model2 gained two behavior passes but violated wheel safety; model4 regressed behavior and introduced a termination failure"
            if stability else "model0 gained only one behavior pass but violated wheel safety; model2 regressed behavior and wheel safety; model4 matched source behavior but introduced a termination failure"
        ))))
    ),
    "best_acquisition_checkpoint": (
        max(models.items(), key=lambda item: (item[1]["safe_pass"], item[1]["pass"], -item[1]["wheel_p99_max_radps"]))[1]["checkpoint"]
        if temporal_impact_exposure and not any(v["accepted"] for v in models.values()) else (
        max(models.items(), key=lambda item: (item[1]["safe_pass"], item[1]["pass"], -item[1]["wheel_p99_max_radps"]))[1]["checkpoint"]
        if temporal_peak and not any(v["accepted"] for v in models.values()) else ("model_9.pt" if temporal else None)
    )),
    "asset_or_physics_changed": False,
    "terrain_label_or_scripted_fsm": False,
    "skill_accepted": False,
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(decision, indent=2) + "\n")
print(json.dumps(decision))
