from __future__ import annotations

import collections
import json
import math
import os
import sys

import numpy as np


METRICS = (
    "max_progress_m",
    "max_lateral_m",
    "max_abs_yaw_rad",
    "max_tilt_norm",
    "max_root_height_gain_m",
    "max_terrain_gain_m",
    "max_front_wheel_relative_lift_m",
    "min_front_clearance_m",
    "max_abs_wheel_speed_radps",
)


def metric_stats(records):
    result = {}
    for key in METRICS:
        values = np.asarray([float(r[key]) for r in records if r.get(key) is not None], dtype=np.float64)
        if not values.size:
            result[key] = None
            continue
        result[key] = {
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(np.max(values)),
        }
    return result


def counts(records):
    c = collections.Counter(r["outcome"] for r in records)
    return {"success": c["success"], "failure": c["failure"], "unfinished": c["unfinished"], "total": len(records)}


def subset_summary(records):
    return {
        "counts": counts(records),
        "metrics": metric_stats(records),
        "by_outcome": {
            outcome: {
                "count": sum(r["outcome"] == outcome for r in records),
                "metrics": metric_stats([r for r in records if r["outcome"] == outcome]),
            }
            for outcome in ("success", "failure", "unfinished")
        },
    }


def summarize(dense, fixed):
    records = dense["outcome_records"]
    tail = [r for r in records if int(r["terrain_level"]) >= 7]
    acquisition = [r for r in records if 6 <= int(r["terrain_level"]) <= 9]
    activated = [r for r in records if int(r["terrain_level"]) >= 6 and float(r["max_root_height_gain_m"]) >= 0.04]
    activated_unfinished = [r for r in activated if r["outcome"] == "unfinished"]
    per_level = {}
    for level in range(13):
        lr = [r for r in records if int(r["terrain_level"]) == level]
        p = dense["per_level"][str(level)]
        per_level[str(level)] = {
            "step_height_nominal_m": p.get("step_height_nominal_m"),
            "counts": counts(lr),
            "median": {
                key: (float(np.median([float(r[key]) for r in lr])) if lr else None)
                for key in ("max_progress_m", "max_lateral_m", "max_abs_yaw_rad", "max_tilt_norm", "max_root_height_gain_m", "max_terrain_gain_m", "max_front_wheel_relative_lift_m", "max_abs_wheel_speed_radps")
            },
        }
    failure_bodies = collections.Counter(r.get("body", "unknown") for r in dense.get("failure_records", []))
    return {
        "checkpoint": dense["checkpoint"],
        "dense13": subset_summary(records),
        "tail_levels_7_12": subset_summary(tail),
        "acquisition_levels_6_9": subset_summary(acquisition),
        "postlift_activated_levels_6_12": subset_summary(activated),
        "postlift_activated_unfinished_diagnostics": {
            "count": len(activated_unfinished),
            "lateral_gt_1m": sum(float(r["max_lateral_m"]) > 1.0 for r in activated_unfinished),
            "yaw_lt_0_5rad_and_lateral_gt_1m": sum(float(r["max_abs_yaw_rad"]) < 0.5 and float(r["max_lateral_m"]) > 1.0 for r in activated_unfinished),
            "progress_gt_1m": sum(float(r["max_progress_m"]) > 1.0 for r in activated_unfinished),
            "metrics": metric_stats(activated_unfinished),
        },
        "failure_bodies": dict(sorted(failure_bodies.items())),
        "fixed4": {
            "counts": {
                "success": fixed["success_total"],
                "failure": fixed["failure_total"],
                "unfinished": fixed["unfinished_total"],
                "total": fixed["total"],
            },
            "metrics": metric_stats(fixed["outcome_records"]),
        },
        "per_level": per_level,
    }


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    root, out_path = sys.argv[1:3]
    report_dir = os.path.join(root, "reports", "phase1", "atec_skill_eval")
    specs = {
        "source25": ("unified_traverse_liftcorridor_candidate25_dense13_fullcolumns_seed42.json", "unified_traverse_liftcorridor_candidate25_fixed4_fullcolumns_seed42.json"),
        "stable10": ("unified_traverse_postliftstable_candidate10_dense13_fullcolumns_seed42.json", "unified_traverse_postliftstable_candidate10_fixed4_fullcolumns_seed42.json"),
        "stable15": ("unified_traverse_postliftstable_candidate15_dense13_fullcolumns_seed42.json", "unified_traverse_postliftstable_candidate15_fixed4_fullcolumns_seed42.json"),
        "stable19": ("unified_traverse_postliftstable_candidate19_dense13_fullcolumns_seed42.json", "unified_traverse_postliftstable_candidate19_fixed4_fullcolumns_seed42.json"),
        "crosstrack0": ("unified_traverse_postliftcrosstrack_candidate0_dense13_fullcolumns_seed42.json", "unified_traverse_postliftcrosstrack_candidate0_fixed4_fullcolumns_seed42.json"),
        "crosstrack5": ("unified_traverse_postliftcrosstrack_candidate5_dense13_fullcolumns_seed42.json", "unified_traverse_postliftcrosstrack_candidate5_fixed4_fullcolumns_seed42.json"),
        "crosstrack10": ("unified_traverse_postliftcrosstrack_candidate10_dense13_fullcolumns_seed42.json", "unified_traverse_postliftcrosstrack_candidate10_fixed4_fullcolumns_seed42.json"),
        "crosstrack14": ("unified_traverse_postliftcrosstrack_candidate14_dense13_fullcolumns_seed42.json", "unified_traverse_postliftcrosstrack_candidate14_fixed4_fullcolumns_seed42.json"),
    }
    models = {}
    sources = {}
    for name, (dense_name, fixed_name) in specs.items():
        dense_path = os.path.join(report_dir, dense_name)
        fixed_path = os.path.join(report_dir, fixed_name)
        models[name] = summarize(load(dense_path), load(fixed_path))
        sources[name] = {"dense13": dense_name, "fixed4": fixed_name}
    report = {
        "scope": {"seed": 42, "dense13_envs": 260, "fixed4_envs": 80, "steps": 500, "domain_randomization": False},
        "postlift_activation_proxy": "terrain_level >= 6 and max_root_height_gain_m >= 0.04; this is a report-side proxy for reward latch exposure, not a new success gate",
        "sources": sources,
        "models": models,
    }
    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("WROTE", out_path)
    for name, model in models.items():
        dc=model["dense13"]["counts"]; fc=model["fixed4"]["counts"]; tc=model["tail_levels_7_12"]["counts"]
        ua=model["postlift_activated_unfinished_diagnostics"]
        overall=model["dense13"]["metrics"]
        print(name, "dense", dc, "fixed", fc, "tail", tc,
              "p90_lat", round(overall["max_lateral_m"]["p90"],3),
              "p90_yaw", round(overall["max_abs_yaw_rad"]["p90"],3),
              "activated_unfinished", ua["count"],
              "parallel_offcenter", ua["yaw_lt_0_5rad_and_lateral_gt_1m"])
    for name in ("stable10", "stable15", "stable19", "crosstrack0", "crosstrack5", "crosstrack10", "crosstrack14"):
        print("LEVEL_COUNTS", name, [(i, models[name]["per_level"][str(i)]["counts"]["success"], models[name]["per_level"][str(i)]["counts"]["failure"], models[name]["per_level"][str(i)]["counts"]["unfinished"]) for i in range(6,13)])


if __name__ == "__main__":
    main()
