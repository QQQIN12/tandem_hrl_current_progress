#!/usr/bin/env python3
"""Apply the predeclared multi-seed RoughForward qualification gates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


parser = argparse.ArgumentParser()
parser.add_argument("--report_dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

seeds = (17, 42, 123)
levels = (2, 3, 4, 5)
items = []
all_rows_qualified = True

for seed in seeds:
    csv_path = args.report_dir / (
        f"rough_forward_model14_rows2to5_perturbed_seed{seed}_env80_steps600.csv"
    )
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    seed_item = {"seed": seed, "csv": str(csv_path), "levels": {}}
    for level in levels:
        selected = [row for row in rows if int(row["terrain_level"]) == level]
        signatures = {
            tuple(
                round(float(row[field]), 6)
                for field in (
                    "initial_local_x_m", "initial_local_y_m", "initial_local_z_m",
                    "initial_yaw_rad", "initial_vx_mps", "initial_vy_mps",
                    "initial_vz_mps", "initial_roll_rate_radps",
                    "initial_pitch_rate_radps", "initial_yaw_rate_radps",
                )
            )
            for row in selected
        }
        behavior_pass = sum(int(row["pass"]) for row in selected)
        wheel_safe = sum(float(row["wheel_p99_radps"]) <= 12.0 for row in selected)
        failures = sum(int(row["failed"]) for row in selected)
        unfinished = sum(
            not int(row["failed"]) and not int(row["completed_segment"])
            for row in selected
        )
        qualified = (
            len(selected) == 20
            and behavior_pass == 20
            and wheel_safe == 20
            and len(signatures) > 1
        )
        all_rows_qualified &= qualified
        seed_item["levels"][str(level)] = {
            "total": len(selected),
            "behavior_pass": behavior_pass,
            "wheel_p99_le_12": wheel_safe,
            "failures": failures,
            "unfinished": unfinished,
            "unique_initial_signatures": len(signatures),
            "progress_median_m": median(float(row["max_progress_m"]) for row in selected),
            "progress_min_m": min(float(row["max_progress_m"]) for row in selected),
            "lateral_max_m": max(float(row["max_abs_lateral_m"]) for row in selected),
            "yaw_max_rad": max(float(row["max_abs_yaw_rad"]) for row in selected),
            "tilt_max_rad": max(float(row["max_tilt_rad"]) for row in selected),
            "wheel_p99_max_radps": max(float(row["wheel_p99_radps"]) for row in selected),
            "qualified": qualified,
        }
    items.append(seed_item)

payload = {
    "schema": "tandem.task_a.rough_forward_perturbed_multiseed_decision.v1",
    "candidate": (
        "/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/"
        "logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface/"
        "2026-08-24_22-23-37_20260824_unified_forward_surface_rows0to9_"
        "corridor_from_cross14_15_env2048_seed42/model_14.pt"
    ),
    "scope": {
        "seeds": list(seeds), "terrain_levels": list(levels),
        "envs_per_level": 20, "steps": 600,
        "task_bounded_reset_perturbations": True, "domain_randomization": False,
    },
    "predeclared_row_gate": {
        "behavior_pass": "20/20",
        "wheel_p99_radps": "all <= 12.0",
        "unique_initial_signatures": "> 1",
    },
    "results": items,
    "all_seed_rows_qualified": all_rows_qualified,
    "decision": "advance_to_domain_randomization_screen" if all_rows_qualified else "reject_as_rough_forward_skill_candidate",
    "skill_library_status": "candidate_only" if all_rows_qualified else "rejected",
    "interpretation_limit": (
        "Passing is only a nominal multi-seed bounded-reset acquisition gate. It does not establish "
        "domain-randomized robustness, transitions, continuous command tracking, frozen lower policy, "
        "upper PPO, full route success, or Task-A completion."
    ),
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
