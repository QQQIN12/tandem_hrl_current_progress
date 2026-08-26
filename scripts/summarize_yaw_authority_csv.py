"""Summarize one yaw-authority per-environment CSV as auditable JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean


parser = argparse.ArgumentParser()
parser.add_argument("report_dirs", nargs="+", type=Path)
args = parser.parse_args()

FLOAT_FIELDS = (
    "mean_vx",
    "final_mean_vx",
    "mean_abs_vx_error",
    "mean_wz",
    "final_mean_wz",
    "mean_abs_wz_error",
    "displacement",
    "max_tilt",
    "max_wheel_speed",
)
OPTIONAL_FLOAT_FIELDS = (
    "mean_vy",
    "mean_abs_vy_error",
    "final_mean_vy",
    "displacement_world_x",
    "displacement_world_y",
    "motion_mean_wz",
    "motion_mean_abs_wz_error",
    "stop_displacement",
    "stop_displacement_world_x",
    "stop_displacement_world_y",
)
TERM_FIELDS = (
    "termination_rows",
    "termination_time_out",
    "termination_terrain_out_of_bounds",
    "termination_logic_illegal_contact",
    "termination_terrain_first_riser_success",
)


def group_summary(rows: list[dict[str, str]]) -> dict:
    result: dict[str, object] = {
        "envs": len(rows),
        "success": sum(int(row["success"]) for row in rows),
        "failure": sum(1 - int(row["success"]) for row in rows),
    }
    result["success_rate"] = result["success"] / result["envs"]
    for field in FLOAT_FIELDS:
        values = [float(row[field]) for row in rows]
        result[field] = {
            "mean": fmean(values),
            "min": min(values),
            "max": max(values),
        }
    for field in OPTIONAL_FLOAT_FIELDS:
        if all(field in row and row[field] != "" for row in rows):
            values = [float(row[field]) for row in rows]
            result[field] = {
                "mean": fmean(values),
                "min": min(values),
                "max": max(values),
            }
    for field in TERM_FIELDS:
        # Flat diagnostic tasks intentionally omit riser-only termination
        # columns; absent optional terms are semantically zero, not an error.
        result[field] = sum(int(row.get(field, 0)) for row in rows)
    checks = {
        "no_termination": lambda row: int(row["termination_rows"]) == 0,
        "tilt_lt_0p35": lambda row: float(row["max_tilt"]) < 0.35,
        "wheel_speed_le_12": lambda row: float(row["max_wheel_speed"]) <= 12.0,
        "mean_yaw_tracking_ge_0p80": lambda row: abs(float(row["mean_wz"]))
        >= 0.80 * abs(float(row["command_wz"])),
        "final_yaw_tracking_ge_0p70": lambda row: abs(float(row["final_mean_wz"]))
        >= 0.70 * abs(float(row["command_wz"])),
        "mean_yaw_sign_correct": lambda row: float(row["mean_wz"])
        * float(row["command_wz"]) > 0.0,
        "final_yaw_sign_correct": lambda row: float(row["final_mean_wz"])
        * float(row["command_wz"]) > 0.0,
        "mean_abs_yaw_error_lt_gate": lambda row: float(row["mean_abs_wz_error"])
        < max(0.08, abs(float(row["command_wz"]))),
        "displacement_lt_0p40": lambda row: float(row["displacement"]) < 0.40,
    }
    result["turn_gate_component_pass_counts"] = {
        name: sum(bool(check(row)) for row in rows)
        for name, check in checks.items()
    }
    if rows[0]["scenario"] == "turn_then_stop_bidir":
        stop_checks = {
            "no_termination": lambda row: int(row["termination_rows"]) == 0,
            "tilt_lt_0p35": lambda row: float(row["max_tilt"]) < 0.35,
            "wheel_speed_le_12": lambda row: float(row["max_wheel_speed"]) <= 12.0,
            "motion_mean_yaw_tracking_ge_0p80": lambda row: abs(
                float(row["motion_mean_wz"])
            )
            >= 0.80 * abs(float(row["command_wz"])),
            "motion_mean_yaw_sign_correct": lambda row: float(
                row["motion_mean_wz"]
            )
            * float(row["command_wz"])
            > 0.0,
            "motion_mean_abs_yaw_error_lt_0p08": lambda row: float(
                row["motion_mean_abs_wz_error"]
            )
            < 0.08,
            "stop_final_abs_vx_lt_0p08": lambda row: abs(
                float(row["final_mean_vx"])
            )
            < 0.08,
            "stop_final_abs_vy_lt_0p08": lambda row: abs(
                float(row["final_mean_vy"])
            )
            < 0.08,
            "stop_final_abs_wz_lt_0p08": lambda row: abs(
                float(row["final_mean_wz"])
            )
            < 0.08,
            "stop_displacement_lt_0p15": lambda row: float(
                row["stop_displacement"]
            )
            < 0.15,
        }
        result["turn_then_stop_gate_component_pass_counts"] = {
            name: sum(bool(check(row)) for row in rows)
            for name, check in stop_checks.items()
        }
    return result


for report_dir in args.report_dirs:
    candidates = sorted(report_dir.glob("*_per_env.csv"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected exactly one *_per_env.csv in {report_dir}, got {candidates}"
        )
    csv_path = candidates[0]
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty CSV: {csv_path}")
    positive = [row for row in rows if float(row["command_wz"]) > 0.0]
    negative = [row for row in rows if float(row["command_wz"]) < 0.0]
    zero = [row for row in rows if float(row["command_wz"]) == 0.0]
    payload = {
        "schema": "tandem.task_a.yaw_authority_summary.v1",
        "report_dir": str(report_dir),
        "source_csv": str(csv_path),
        "scenario": rows[0]["scenario"],
        "seed": int(rows[0]["seed"]),
        "reset_ranges": {
            "yaw_rad": float(rows[0].get("reset_yaw_range") or 0.0),
            "roll_pitch_rad": float(
                rows[0].get("reset_roll_pitch_range") or 0.0
            ),
            "planar_velocity_m_s": float(
                rows[0].get("reset_planar_velocity_range") or 0.0
            ),
            "vertical_velocity_m_s": float(
                rows[0].get("reset_vertical_velocity_range") or 0.0
            ),
            "roll_pitch_velocity_rad_s": float(
                rows[0].get("reset_roll_pitch_velocity_range") or 0.0
            ),
            "yaw_velocity_rad_s": float(
                rows[0].get("reset_yaw_velocity_range") or 0.0
            ),
        },
        "checkpoint": rows[0]["checkpoint"],
        "pre_checkpoint": rows[0].get("pre_checkpoint") or None,
        "pre_steps": int(rows[0].get("pre_steps") or 0),
        "switch_checkpoint": rows[0].get("switch_checkpoint") or None,
        "steps": int(rows[0]["steps"]),
        "command_wz_values": sorted({float(row["command_wz"]) for row in rows}),
        "overall": group_summary(rows),
        "by_command_sign": {
            "positive": group_summary(positive) if positive else None,
            "negative": group_summary(negative) if negative else None,
            "zero": group_summary(zero) if zero else None,
        },
        "gate_all_envs_success": all(int(row["success"]) == 1 for row in rows),
        "turn_gate_defaults": {
            "max_tilt_rad": 0.35,
            "max_wheel_speed_rad_s": 12.0,
            "mean_tracking_fraction": 0.80,
            "final_tracking_fraction": 0.70,
            "max_displacement_m": 0.40,
        },
        "interpretation_limit": (
            "This is a fixed-window yaw-authority gate, not Task A completion "
            "or production Skill Library acceptance."
        ),
    }
    output = report_dir / f"{csv_path.stem.removesuffix('_per_env')}_summary.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {output} success={payload['overall']['success']}/{len(rows)}")
