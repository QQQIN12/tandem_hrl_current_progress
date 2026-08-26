"""Unified learned-HRL contracts for ATEC and transport missions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LearnedMissionSpec:
    mission_id: str
    task_slots: tuple[str, ...]
    skill_slots: tuple[str, ...]
    success_gate: float
    task_termination: str = "learned_semi_markov"
    skill_termination: str = "learned_semi_markov"
    scripted_final_transitions: bool = False

    def validate(self) -> None:
        if len(self.task_slots) != 4 or len(self.skill_slots) != 6:
            raise ValueError(f"{self.mission_id}: expected 4 Task and 6 Skill slots")
        if self.task_termination != "learned_semi_markov":
            raise ValueError(f"{self.mission_id}: Task termination must be learned")
        if self.skill_termination != "learned_semi_markov":
            raise ValueError(f"{self.mission_id}: Skill termination must be learned")
        if self.scripted_final_transitions:
            raise ValueError(f"{self.mission_id}: scripted final transitions are forbidden")
        if not 0.0 < self.success_gate <= 1.0:
            raise ValueError(f"{self.mission_id}: invalid success gate")


MISSION_SPECS = {
    "single_transport": LearnedMissionSpec(
        "single_transport",
        ("acquire", "lift", "transport", "place_verify"),
        ("navigate", "align", "grasp", "carry", "place", "recovery"),
        0.80,
    ),
    "multi_transport": LearnedMissionSpec(
        "multi_transport",
        ("select_object", "acquire", "transport", "place_verify"),
        ("navigate", "align", "grasp", "carry", "place", "recovery"),
        0.70,
    ),
    "atec_task_a": LearnedMissionSpec(
        "atec_task_a",
        ("traverse", "adverse_traverse", "route_align", "recover_finish"),
        (
            "hold",
            "rough_forward",
            "slope_traversal",
            "align_left",
            "align_right",
            "stairs_traversal",
        ),
        0.75,
    ),
    "atec_task_d": LearnedMissionSpec(
        "atec_task_d",
        ("approach_box", "align_contact", "push_cross", "recover_finish"),
        ("hold", "cruise", "cautious_motion", "align_left", "align_right", "recovery"),
        0.70,
    ),
}

for _spec in MISSION_SPECS.values():
    _spec.validate()


__all__ = ["LearnedMissionSpec", "MISSION_SPECS"]
