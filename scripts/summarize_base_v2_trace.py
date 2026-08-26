#!/usr/bin/env python3
import csv
import json
import math
import sys
from collections import defaultdict


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * q
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def longest_streak(flags):
    longest = 0
    current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def summarize(path):
    rows_by_env = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows_by_env[int(row["env_id"])].append(row)
    result = {"trace": path, "envs": []}
    wheel_fields = [
        "State/wheel_FL_vel",
        "State/wheel_FR_vel",
        "State/wheel_RL_vel",
        "State/wheel_RR_vel",
    ]
    for env_id, rows in sorted(rows_by_env.items()):
        dt = float(rows[0]["step_dt_s"])
        wz = [float(row["State/base_wz"]) for row in rows]
        vx = [float(row["State/base_vx"]) for row in rows]
        tilts = [float(row["State/base_tilt"]) for row in rows]
        wheel_speed = [
            max(abs(float(row[field])) for field in wheel_fields) for row in rows
        ]
        over = [value > 3.1 for value in wheel_speed]
        failure = [
            float(row.get("Termination/failure_any", 0.0) or 0.0) > 0.5
            for row in rows
        ]
        command_wz = float(rows[0]["fixed_base_command"].split(",")[-1])
        result["envs"].append(
            {
                "env_id": env_id,
                "steps": len(rows),
                "integrated_heading_rad": sum(wz) * dt,
                "mean_wz_rad_s": sum(wz) / len(wz),
                "yaw_direction_fraction": sum(
                    1 for value in wz if value * command_wz > 0.0
                )
                / len(wz),
                "integrated_forward_proxy_m": sum(vx) * dt,
                "max_tilt_rad": max(tilts),
                "max_abs_wheel_speed_rad_s": max(wheel_speed),
                "p99_abs_wheel_speed_rad_s": percentile(wheel_speed, 0.99),
                "over_3p1_fraction": sum(over) / len(over),
                "longest_over_3p1_steps": longest_streak(over),
                "sustained_overspeed": longest_streak(over) >= 3,
                "failure_any": any(failure),
            }
        )
    return result


print(json.dumps([summarize(path) for path in sys.argv[1:]], indent=2))
