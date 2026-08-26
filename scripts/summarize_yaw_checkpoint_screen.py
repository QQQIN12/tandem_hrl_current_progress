"""Create a formal selection record for one frozen Turn checkpoint screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--training-run", required=True)
parser.add_argument("candidates", nargs="+", type=Path)
args = parser.parse_args()


def compact(report: dict) -> dict:
    overall = report["overall"]
    return {
        "checkpoint": report["checkpoint"],
        "success": overall["success"],
        "envs": overall["envs"],
        "displacement_m": overall["displacement"],
        "max_wheel_speed_rad_s": overall["max_wheel_speed"],
        "max_tilt_rad": overall["max_tilt"],
        "mean_abs_wz_error_rad_s": overall["mean_abs_wz_error"],
        "component_pass_counts": overall["turn_gate_component_pass_counts"],
    }


baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
candidates = [json.loads(path.read_text(encoding="utf-8")) for path in args.candidates]
ranked = sorted(
    candidates,
    key=lambda report: (
        -report["overall"]["success"],
        report["overall"]["displacement"]["max"],
        report["overall"]["displacement"]["mean"],
        -report["overall"]["turn_gate_component_pass_counts"][
            "wheel_speed_le_12"
        ],
    ),
)
selected = ranked[0]
payload = {
    "schema": "tandem.task_a.turn_checkpoint_selection.v1",
    "training_run": args.training_run,
    "screen": {
        "seed": selected["seed"],
        "envs": selected["overall"]["envs"],
        "steps": selected["steps"],
        "command_wz_values": selected["command_wz_values"],
        "initial_perturbations": {
            "yaw_rad": [-0.15, 0.15],
            "roll_pitch_rad": [-0.05, 0.05],
            "six_axis_velocity": [-0.10, 0.10],
        },
    },
    "baseline_actor_only": compact(baseline),
    "candidates": [compact(report) for report in candidates],
    "selection": {
        "checkpoint": selected["checkpoint"],
        "accepted_as_task_a_turn_skill": False,
        "accepted_as_next_acquisition_source": True,
        "reason": (
            "Best frozen gate result is only 1/32. It improves mean and worst-case "
            "displacement and wheel-speed pass count versus the actor-only baseline, "
            "while preserving bilateral yaw and zero terminations; further work must "
            "target measured drift components rather than merely extend iterations."
        ),
    },
    "rejected_actions": [
        "Do not accept any checkpoint in this screen as a Skill Library entry.",
        "Do not continue the identical reward stage blindly beyond iteration 19.",
        "Do not relax the 0.40 m displacement or 12 rad/s wheel-speed gates.",
    ],
    "source_summaries": {
        "baseline": str(args.baseline),
        "candidates": [str(path) for path in args.candidates],
    },
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(
    f"WROTE {args.output} selected={selected['checkpoint']} "
    f"success={selected['overall']['success']}/{selected['overall']['envs']}"
)
