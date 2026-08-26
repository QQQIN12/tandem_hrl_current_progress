"""Combine yaw-authority JSONs into one evidence-based screening decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("summaries", nargs="+", type=Path)
args = parser.parse_args()

reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.summaries]
component_names = reports[0]["overall"]["turn_gate_component_pass_counts"].keys()
total_envs = sum(report["overall"]["envs"] for report in reports)
total_success = sum(report["overall"]["success"] for report in reports)
component_counts = {
    name: sum(
        report["overall"]["turn_gate_component_pass_counts"][name]
        for report in reports
    )
    for name in component_names
}
payload = {
    "schema": "tandem.task_a.yaw_authority_multiseed_decision.v1",
    "candidate": "left299 actor expanded 53-to-243 actor-only with canonical action reflection",
    "screen": {
        "seeds": [report["seed"] for report in reports],
        "envs_per_seed": [report["overall"]["envs"] for report in reports],
        "steps": [report["steps"] for report in reports],
        "command_wz_values": reports[0]["command_wz_values"],
        "initial_perturbations": {
            "yaw_rad": [-0.15, 0.15],
            "roll_pitch_rad": [-0.05, 0.05],
            "six_axis_velocity": [-0.10, 0.10],
        },
    },
    "aggregate": {
        "envs": total_envs,
        "success": total_success,
        "failure": total_envs - total_success,
        "success_rate": total_success / total_envs,
        "turn_gate_component_pass_counts": component_counts,
    },
    "per_seed": [
        {
            "seed": report["seed"],
            "success": report["overall"]["success"],
            "envs": report["overall"]["envs"],
            "component_pass_counts": report["overall"][
                "turn_gate_component_pass_counts"
            ],
            "displacement": report["overall"]["displacement"],
            "max_wheel_speed": report["overall"]["max_wheel_speed"],
            "max_tilt": report["overall"]["max_tilt"],
            "mean_wz": report["overall"]["mean_wz"],
        }
        for report in reports
    ],
    "decision": {
        "accepted_as_task_a_turn_skill": False,
        "accepted_as_bootstrap_candidate": True,
        "reason": (
            "Canonical reflection restores correct bilateral yaw authority, but the "
            "perturbed 6 s multiseed gate is 0/96. Do not relax the gate: reduce "
            "pure-yaw translation drift and wheel-speed excursions through learning."
        ),
        "next_training_source": (
            "unified_turn_left299_actor243_actoronly_init.pt actor only; initialize a "
            "fresh target-compatible critic and train under the canonical 243-to-16 contract"
        ),
    },
    "source_summaries": [str(path) for path in args.summaries],
    "scope_limit": "This does not establish rough-terrain, sequence, or Task A success.",
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(
    f"WROTE {args.output} success={total_success}/{total_envs} "
    f"components={component_counts}"
)
