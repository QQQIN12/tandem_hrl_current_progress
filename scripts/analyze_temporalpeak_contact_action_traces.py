"""Analyze matched temporal-source and temporal-peak contact/action traces."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median


p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--source_original", type=Path, required=True)
p.add_argument("--candidate_original", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

pairs = ((5, 42), (6, 43), (7, 44))
cases = {
    "shared_failure": (
        (5, 42, 11, 24), (5, 42, 11, 27),
        (6, 43, 2, 6), (6, 43, 3, 10), (6, 43, 9, 20),
        (6, 43, 12, 28), (6, 43, 12, 31),
        (7, 44, 4, 9), (7, 44, 19, 39),
    ),
    "source_only_failure_repaired": ((6, 43, 0, 3), (7, 44, 14, 30)),
    "candidate_only_failure_introduced": ((6, 43, 7, 19), (7, 44, 17, 33)),
}
category_by_key = {key: category for category, keys in cases.items() for key in keys}
identity_fields = (
    "initial_local_x_m", "initial_local_y_m", "initial_local_z_m", "initial_yaw_rad",
    "initial_vx_mps", "initial_vy_mps", "initial_vz_mps", "initial_roll_rate_radps",
    "initial_pitch_rate_radps", "initial_yaw_rate_radps",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def eval_rows(directory, branch, suffix="eval"):
    result = {}
    for terrain_seed, reset_seed in pairs:
        name = f"{branch}_t{terrain_seed}_r{reset_seed}_{suffix}.csv" if branch else f"model_{9 if 'temporalresidual' in str(directory) else 0}_t{terrain_seed}_r{reset_seed}.csv"
        for row in read_csv(directory / name):
            key = (terrain_seed, reset_seed, int(row["terrain_column"]), int(row["env_id"]))
            result[key] = row
    return result


traced_eval = {
    "source": eval_rows(a.run, "source"),
    "candidate": eval_rows(a.run, "candidate"),
}
original_eval = {
    "source": eval_rows(a.source_original, ""),
    "candidate": eval_rows(a.candidate_original, ""),
}

reproduction = {}
for branch in ("source", "candidate"):
    traced, original = traced_eval[branch], original_eval[branch]
    if traced.keys() != original.keys():
        raise RuntimeError(f"{branch} trace/original eval keys differ")
    reproduction[branch] = {
        "rows": len(traced),
        "traced_pass": sum(int(row["pass"]) for row in traced.values()),
        "original_pass": sum(int(row["pass"]) for row in original.values()),
        "traced_safe_pass": sum(int(row["safe_pass"]) for row in traced.values()),
        "original_safe_pass": sum(int(row["safe_pass"]) for row in original.values()),
        "pass_mismatch_count": sum(traced[k]["pass"] != original[k]["pass"] for k in traced),
        "safe_pass_mismatch_count": sum(traced[k]["safe_pass"] != original[k]["safe_pass"] for k in traced),
        "max_initial_reset_field_error": max(
            abs(float(traced[k][field]) - float(original[k][field]))
            for k in traced for field in identity_fields
        ),
        "max_tilt_replay_abs_error_rad": max(
            abs(float(traced[k]["max_tilt_rad"]) - float(original[k]["max_tilt_rad"]))
            for k in traced
        ),
    }


def load_trace(branch, terrain_seed, reset_seed):
    rows = read_csv(a.run / f"{branch}_t{terrain_seed}_r{reset_seed}_trace.csv")
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row["env_id"]), []).append(row)
    return grouped


trace_cache = {
    (branch, terrain_seed, reset_seed): load_trace(branch, terrain_seed, reset_seed)
    for branch in ("source", "candidate") for terrain_seed, reset_seed in pairs
}


def f(row, key):
    return float(row[key])


def maximum(rows, field):
    row = max(rows, key=lambda item: f(item, field))
    return f(row, field), int(row["step"])


def summarize_case(branch, key):
    terrain_seed, reset_seed, terrain_column, env_id = key
    rows = trace_cache[(branch, terrain_seed, reset_seed)][env_id]
    peak = max(rows, key=lambda row: f(row, "tilt_rad"))
    peak_step = int(peak["step"])
    pre = [row for row in rows if peak_step - 25 <= int(row["step"]) <= peak_step]
    pre10 = [row for row in rows if peak_step - 10 <= int(row["step"]) <= peak_step]
    contact_row = max(pre, key=lambda row: f(row, "nonfoot_contact_abs_max_n"))
    foot_peak_value, foot_peak_step = maximum(pre, "foot_contact_abs_max_n")
    ang_acc_peak_value, ang_acc_peak_step = maximum(pre, "root_ang_acc_b_max_radps2")
    action_delta_peak_value, action_delta_peak_step = maximum(pre, "action_delta_l2")
    torque_peak_value, torque_peak_step = maximum(pre, "leg_torque_abs_max_nm")
    foot_peak_row = next(row for row in pre if int(row["step"]) == foot_peak_step)
    foot_columns = [name for name in foot_peak_row if name.startswith("foot_force_")]
    foot_peak_index = max(foot_columns, key=lambda name: f(foot_peak_row, name)) if foot_columns else ""
    action_cols = [f"action_{index}" for index in range(16)]
    return {
        "branch": branch,
        "category": category_by_key[key],
        "terrain_seed": terrain_seed,
        "reset_seed": reset_seed,
        "terrain_column": terrain_column,
        "env_id": env_id,
        "pass": int(traced_eval[branch][key]["pass"]),
        "peak_tilt_rad": f(peak, "tilt_rad"),
        "peak_step": peak_step,
        "peak_time_s": f(peak, "time_s"),
        "peak_progress_m": f(peak, "progress_m"),
        "pre0p5_foot_contact_max_n": foot_peak_value,
        "pre0p5_foot_contact_peak_lead_s": (peak_step - foot_peak_step) * 0.02,
        "pre0p5_foot_contact_peak_index": foot_peak_index,
        "pre0p5_nonfoot_contact_max_n": maximum(pre, "nonfoot_contact_abs_max_n")[0],
        "pre0p5_nonfoot_contact_max_body": contact_row["nonfoot_contact_max_body"],
        "pre0p5_nonfoot_contact_max_lead_s": (peak_step - int(contact_row["step"])) * 0.02,
        "pre0p5_root_ang_acc_max_radps2": ang_acc_peak_value,
        "pre0p5_root_ang_acc_peak_lead_s": (peak_step - ang_acc_peak_step) * 0.02,
        "pre0p5_root_lin_acc_max_mps2": maximum(pre, "root_lin_acc_b_max_mps2")[0],
        "pre0p5_action_delta_l2_max": action_delta_peak_value,
        "pre0p5_action_delta_peak_lead_s": (peak_step - action_delta_peak_step) * 0.02,
        "pre0p5_leg_torque_max_nm": torque_peak_value,
        "pre0p5_leg_torque_peak_lead_s": (peak_step - torque_peak_step) * 0.02,
        "pre0p5_wheel_speed_abs_max_radps": max(
            abs(f(row, f"wheel_vel_{index}_radps")) for row in pre for index in range(4)
        ),
        "pre0p2_nonfoot_contact_over_1n_steps": sum(
            f(row, "nonfoot_contact_abs_max_n") > 1.0 for row in pre10
        ),
        "pre0p2_nonfoot_contact_over_10n_steps": sum(
            f(row, "nonfoot_contact_abs_max_n") > 10.0 for row in pre10
        ),
        "pre0p2_foot_contact_over_100n_steps": sum(
            f(row, "foot_contact_abs_max_n") > 100.0 for row in pre10
        ),
        "peak_action_l2": math.sqrt(sum(f(peak, col) ** 2 for col in action_cols)),
    }


per_case = []
for category, keys in cases.items():
    for key in keys:
        per_case.append(summarize_case("source", key))
        per_case.append(summarize_case("candidate", key))


def paired_action_divergence(key):
    terrain_seed, reset_seed, _, env_id = key
    source = trace_cache[("source", terrain_seed, reset_seed)][env_id]
    candidate = trace_cache[("candidate", terrain_seed, reset_seed)][env_id]
    source_by_step = {int(row["step"]): row for row in source}
    candidate_by_step = {int(row["step"]): row for row in candidate}
    common_steps = sorted(source_by_step.keys() & candidate_by_step.keys())
    values = []
    leg_values = []
    wheel_values = []
    for step in common_steps:
        delta = [f(candidate_by_step[step], f"action_{i}") - f(source_by_step[step], f"action_{i}") for i in range(16)]
        values.append(math.sqrt(sum(v * v for v in delta)))
        leg_values.append(math.sqrt(sum(v * v for v in delta[:12])))
        wheel_values.append(math.sqrt(sum(v * v for v in delta[12:])))
    return {
        "category": category_by_key[key],
        "terrain_seed": terrain_seed, "reset_seed": reset_seed,
        "terrain_column": key[2], "env_id": env_id,
        "common_steps": len(common_steps),
        "action_l2_step1": values[0],
        "action_l2_mean_first50": mean(values[:50]),
        "leg_action_l2_mean_first50": mean(leg_values[:50]),
        "wheel_action_l2_mean_first50": mean(wheel_values[:50]),
        "action_l2_max_common": max(values),
    }


paired_action = [paired_action_divergence(key) for key in category_by_key]


def aggregate(category, branch):
    selected = [row for row in per_case if row["category"] == category and row["branch"] == branch]
    numeric = (
        "peak_tilt_rad", "pre0p5_foot_contact_max_n", "pre0p5_nonfoot_contact_max_n",
        "pre0p5_root_ang_acc_max_radps2", "pre0p5_root_lin_acc_max_mps2",
        "pre0p5_action_delta_l2_max", "pre0p5_leg_torque_max_nm",
        "pre0p5_wheel_speed_abs_max_radps",
        "pre0p5_foot_contact_peak_lead_s", "pre0p5_root_ang_acc_peak_lead_s",
        "pre0p5_action_delta_peak_lead_s", "pre0p5_leg_torque_peak_lead_s",
    )
    result = {"count": len(selected), "pass": sum(row["pass"] for row in selected)}
    for field in numeric:
        result[f"{field}_median"] = median(row[field] for row in selected)
        result[f"{field}_max"] = max(row[field] for row in selected)
    result["nonfoot_contact_over_1n_case_count"] = sum(
        row["pre0p5_nonfoot_contact_max_n"] > 1.0 for row in selected
    )
    result["nonfoot_contact_over_10n_case_count"] = sum(
        row["pre0p5_nonfoot_contact_max_n"] > 10.0 for row in selected
    )
    result["nonfoot_max_body_counts"] = dict(Counter(
        row["pre0p5_nonfoot_contact_max_body"] for row in selected
        if row["pre0p5_nonfoot_contact_max_n"] > 1.0
    ))
    result["foot_peak_index_counts"] = dict(Counter(
        row["pre0p5_foot_contact_peak_index"] for row in selected
    ))
    return result


aggregate_by_category = {
    category: {branch: aggregate(category, branch) for branch in ("source", "candidate")}
    for category in cases
}

report = {
    "schema": "tandem.task_a.slope_regular.temporal_peak_contact_action_trace_analysis.v1",
    "reproduction": reproduction,
    "window_contract": "each policy's own peak-tilt step, inclusive preceding 25 control steps (0.5 s)",
    "categories": {name: len(keys) for name, keys in cases.items()},
    "aggregate_by_category": aggregate_by_category,
    "per_case": per_case,
    "paired_action_divergence": paired_action,
    "interpretation_limits": [
        "contact sensor values are net forces sampled from the configured history at 50 Hz; they do not prove causality alone",
        "paired policies share exact initial resets but their trajectories diverge after the first action",
        "only the 13 rows implicated by the matched failure comparison are traced",
    ],
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "reproduction": reproduction,
    "aggregate_by_category": aggregate_by_category,
    "paired_action_step1_median": median(row["action_l2_step1"] for row in paired_action),
}))
