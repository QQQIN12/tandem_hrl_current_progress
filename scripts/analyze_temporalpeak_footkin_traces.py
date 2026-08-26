"""Peak-align enhanced FL-foot kinematic traces for temporal slope policies."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

cases = {
    "shared_failure": (
        (6, 43, 2, 6), (6, 43, 3, 10), (6, 43, 9, 20),
        (6, 43, 12, 28), (6, 43, 12, 31),
        (7, 44, 4, 9), (7, 44, 19, 39),
    ),
    "source_only_failure_repaired": ((6, 43, 0, 3), (7, 44, 14, 30)),
    "candidate_only_failure_introduced": ((6, 43, 7, 19), (7, 44, 17, 33)),
}
category_by_key = {key: category for category, keys in cases.items() for key in keys}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row, name):
    return float(row[name])


trace_cache = {}
eval_cache = {}
metadata = {}
for branch in ("source", "candidate"):
    for terrain_seed, reset_seed in ((6, 43), (7, 44)):
        stem = f"{branch}_t{terrain_seed}_r{reset_seed}"
        grouped = {}
        for row in read_csv(a.run / f"{stem}_trace.csv"):
            grouped.setdefault(int(row["env_id"]), []).append(row)
        trace_cache[(branch, terrain_seed, reset_seed)] = grouped
        eval_cache[(branch, terrain_seed, reset_seed)] = {
            int(row["env_id"]): row for row in read_csv(a.run / f"{stem}_eval.csv")
        }
        metadata[stem] = json.loads((a.run / f"{stem}_eval.json").read_text())


per_case = []
for category, keys in cases.items():
    for key in keys:
        terrain_seed, reset_seed, terrain_column, env_id = key
        for branch in ("source", "candidate"):
            rows = trace_cache[(branch, terrain_seed, reset_seed)][env_id]
            by_step = {int(row["step"]): row for row in rows}
            tilt_peak = max(rows, key=lambda row: f(row, "tilt_rad"))
            tilt_step = int(tilt_peak["step"])
            pre = [row for row in rows if tilt_step - 25 <= int(row["step"]) <= tilt_step]
            force_peak = max(pre, key=lambda row: f(row, "foot_force_0_n"))
            force_step = int(force_peak["step"])
            force_index = rows.index(force_peak)
            before1 = rows[max(0, force_index - 1)]
            before3 = rows[max(0, force_index - 3):force_index]
            force_ramps = []
            for left, right in zip(pre, pre[1:]):
                force_ramps.append((f(right, "foot_force_0_n") - f(left, "foot_force_0_n"), right))
            ramp_value, ramp_row = max(force_ramps, key=lambda pair: pair[0])
            fl_force_z = f(force_peak, "foot_force_0_z_n")
            fl_force_xy = math.hypot(
                f(force_peak, "foot_force_0_x_n"), f(force_peak, "foot_force_0_y_n")
            )
            eval_row = eval_cache[(branch, terrain_seed, reset_seed)][env_id]
            impact_risks = []
            tilt_impact_all = []
            tilt_impact_front = []
            tilt_ang_impact_front = []
            for previous, current in zip(rows, rows[1:]):
                if int(current["done"]) != 0:
                    continue
                foot_risks = []
                for foot_index in range(4):
                    downward = max(
                        0.0,
                        min(
                            1.0,
                            (-f(previous, f"foot_vel_{foot_index}_z_w_mps") - 0.20)
                            / (0.45 - 0.20),
                        ),
                    )
                    force_excess = max(
                        0.0,
                        min(
                            1.0,
                            (f(current, f"foot_force_{foot_index}_n") - 250.0)
                            / (450.0 - 250.0),
                        ),
                    )
                    foot_risks.append(downward * downward * force_excess)
                impact_risks.append((max(foot_risks), int(current["step"]), foot_risks.index(max(foot_risks))))
                tilt_scale = max(
                    0.0, min(1.0, (f(current, "tilt_rad") - 0.35) / (0.75 - 0.35))
                )
                root_wxy = math.hypot(
                    f(current, "root_wx_b_radps"), f(current, "root_wy_b_radps")
                )
                ang_scale = max(0.0, min(1.0, (root_wxy - 0.40) / (1.20 - 0.40)))
                all_value = max(foot_risks) * tilt_scale
                front_value = max(foot_risks[:2]) * tilt_scale
                tilt_impact_all.append((all_value, int(current["step"])))
                tilt_impact_front.append((front_value, int(current["step"])))
                tilt_ang_impact_front.append((front_value * ang_scale, int(current["step"])))
            impact_peak_risk, impact_peak_step, impact_peak_foot = max(impact_risks)
            impact_peak_row = by_step[impact_peak_step]
            impact_peak_previous = by_step[impact_peak_step - 1]
            tilt_impact_all_peak, tilt_impact_all_step = max(tilt_impact_all)
            tilt_impact_front_peak, tilt_impact_front_step = max(tilt_impact_front)
            tilt_ang_impact_front_peak, tilt_ang_impact_front_step = max(tilt_ang_impact_front)
            per_case.append({
                "category": category, "branch": branch,
                "terrain_seed": terrain_seed, "reset_seed": reset_seed,
                "terrain_column": terrain_column, "env_id": env_id,
                "pass": int(eval_row["pass"]),
                "peak_tilt_rad": f(tilt_peak, "tilt_rad"),
                "peak_tilt_step": tilt_step,
                "fl_force_peak_n": f(force_peak, "foot_force_0_n"),
                "fl_force_peak_lead_s": (tilt_step - force_step) * 0.02,
                "fl_force_peak_z_n": fl_force_z,
                "fl_force_peak_xy_n": fl_force_xy,
                "fl_force_peak_xy_over_abs_z": fl_force_xy / max(abs(fl_force_z), 1.0e-6),
                "fl_force_max_positive_ramp_n_per_step": ramp_value,
                "fl_force_ramp_lead_s": (tilt_step - int(ramp_row["step"])) * 0.02,
                "fl_foot_vz_one_step_before_force_peak_mps": f(before1, "foot_vel_0_z_w_mps"),
                "fl_foot_min_vz_three_steps_before_force_peak_mps": min(
                    f(row, "foot_vel_0_z_w_mps") for row in before3
                ) if before3 else f(force_peak, "foot_vel_0_z_w_mps"),
                "fl_foot_vz_at_force_peak_mps": f(force_peak, "foot_vel_0_z_w_mps"),
                "fl_foot_z_at_force_peak_m": f(force_peak, "foot_pos_0_z_w_m"),
                "fl_action_hip_at_force_peak": f(force_peak, "action_3"),
                "fl_action_thigh_at_force_peak": f(force_peak, "action_4"),
                "fl_action_calf_at_force_peak": f(force_peak, "action_5"),
                "fl_hip_vel_at_force_peak_radps": f(force_peak, "leg_vel_3_radps"),
                "fl_thigh_vel_at_force_peak_radps": f(force_peak, "leg_vel_4_radps"),
                "fl_calf_vel_at_force_peak_radps": f(force_peak, "leg_vel_5_radps"),
                "fl_leg_torque_abs_max_at_force_peak_nm": max(
                    abs(f(force_peak, f"leg_torque_{index}_nm")) for index in (3, 4, 5)
                ),
                "root_ang_acc_at_force_peak_radps2": f(force_peak, "root_ang_acc_b_max_radps2"),
                "root_lin_acc_at_force_peak_mps2": f(force_peak, "root_lin_acc_b_max_mps2"),
                "action_delta_at_force_peak_l2": f(force_peak, "action_delta_l2"),
                "proposed_impact_peak_risk": impact_peak_risk,
                "proposed_impact_peak_step": impact_peak_step,
                "proposed_impact_peak_foot_index": impact_peak_foot,
                "proposed_impact_peak_lead_to_tilt_s": (tilt_step - impact_peak_step) * 0.02,
                "proposed_impact_peak_tilt_rad": f(impact_peak_row, "tilt_rad"),
                "proposed_impact_peak_progress_m": f(impact_peak_row, "progress_m"),
                "proposed_impact_peak_force_n": f(impact_peak_row, f"foot_force_{impact_peak_foot}_n"),
                "proposed_impact_peak_previous_vz_mps": f(
                    impact_peak_previous, f"foot_vel_{impact_peak_foot}_z_w_mps"
                ),
                "proposed_impact_peak_root_wx_radps": f(impact_peak_row, "root_wx_b_radps"),
                "proposed_impact_peak_root_wy_radps": f(impact_peak_row, "root_wy_b_radps"),
                "tilt_impact_all_peak_risk": tilt_impact_all_peak,
                "tilt_impact_all_peak_step": tilt_impact_all_step,
                "tilt_impact_front_peak_risk": tilt_impact_front_peak,
                "tilt_impact_front_peak_step": tilt_impact_front_step,
                "tilt_ang_impact_front_peak_risk": tilt_ang_impact_front_peak,
                "tilt_ang_impact_front_peak_step": tilt_ang_impact_front_step,
            })


numeric_fields = (
    "peak_tilt_rad", "fl_force_peak_n", "fl_force_peak_lead_s",
    "fl_force_peak_xy_over_abs_z", "fl_force_max_positive_ramp_n_per_step",
    "fl_foot_vz_one_step_before_force_peak_mps",
    "fl_foot_min_vz_three_steps_before_force_peak_mps",
    "fl_foot_vz_at_force_peak_mps", "fl_leg_torque_abs_max_at_force_peak_nm",
    "root_ang_acc_at_force_peak_radps2", "root_lin_acc_at_force_peak_mps2",
    "action_delta_at_force_peak_l2",
    "proposed_impact_peak_risk", "proposed_impact_peak_lead_to_tilt_s",
    "tilt_impact_all_peak_risk", "tilt_impact_front_peak_risk",
    "tilt_ang_impact_front_peak_risk",
)
aggregate = {}
for category in cases:
    aggregate[category] = {}
    for branch in ("source", "candidate"):
        selected = [row for row in per_case if row["category"] == category and row["branch"] == branch]
        values = {"count": len(selected), "pass": sum(row["pass"] for row in selected)}
        for field in numeric_fields:
            values[f"{field}_median"] = median(row[field] for row in selected)
            values[f"{field}_min"] = min(row[field] for row in selected)
            values[f"{field}_max"] = max(row[field] for row in selected)
        aggregate[category][branch] = values

report = {
    "schema": "tandem.task_a.slope_regular.temporal_peak_fl_foot_kinematics.v1",
    "contact_mapping": {
        "foot_force_0": "FL_foot", "foot_force_1": "FR_foot",
        "foot_force_2": "RL_foot", "foot_force_3": "RR_foot",
    },
    "trace_metadata": {
        stem: {
            "terrain_seed": value["family_assignment"]["terrain_generator_seed"],
            "foot_names": value["trace_foot_body_names"],
            "leg_joint_names": value["trace_leg_joint_names"],
        } for stem, value in metadata.items()
    },
    "window_contract": "own tilt peak inclusive preceding 25 policy steps (0.5 s); force vector selected at maximum force-history norm",
    "proposed_impact_contract": {
        "foot_scope": "all four feet with a max reduction, preserving left-right symmetry",
        "downward_velocity_normalization_mps": [0.20, 0.45],
        "contact_force_normalization_n": [250.0, 450.0],
        "risk": "max_foot(square(clipped_downward_velocity_excess) * clipped_force_excess)",
        "prospective_training_form": "per-episode positive increments of the running maximum risk",
    },
    "candidate_context_contracts": {
        "tilt_scale_rad": [0.35, 0.75],
        "angular_speed_scale_radps": [0.40, 1.20],
        "tilt_impact_all": "impact risk times tilt scale, max over all feet and episode",
        "tilt_impact_front": "impact risk times tilt scale, max over FL and FR and episode",
        "tilt_ang_impact_front": "front tilt-impact risk times root angular-speed scale",
        "done_rows_excluded": True,
    },
    "aggregate": aggregate,
    "per_case": per_case,
    "interpretation_limits": [
        "foot force is the configured contact-sensor net force, not a direct terrain-normal decomposition",
        "the 0.02 s policy-step trace cannot order events within one control interval",
        "this enhanced trace covers the t6/t7 implicated rows, not all 132 evaluation rows",
    ],
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"aggregate": aggregate}))
