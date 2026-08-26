"""Explicit safety boundary for staged TACTIC-HRL experiments.

The hierarchy can be designed and smoke-tested before the mobility provider is
approved, but PPO stages that can adapt the physical executor must not start
silently. The contract is dependency-free so it can also be checked by static
tooling.
"""

from __future__ import annotations

from dataclasses import dataclass


VALID_TRAINING_STAGES = frozenset(
    {
        "joint",
        "stability",
        "upper",
        "decomposition",
        "motion_selector",
        "interaction_selector",
        "motion_skill",
        "payload_motion",
        "recovery",
        "survival",
    }
)
VALID_MOBILITY_MODES = frozenset({"wheeled", "wheel_locked"})


@dataclass(frozen=True)
class TACTICStageContract:
    """Training-stage and mobility-mode gate.

    ``base_authority_verified`` is an evidence decision, not a tunable model
    parameter. ``allow_unverified_base`` exists only for explicit diagnostics
    and must not be used for a result-bearing training run.
    """

    training_stage: str = "joint"
    mobility_mode: str = "wheeled"
    base_authority_verified: bool = False
    allow_unverified_base: bool = False

    def validate(self) -> None:
        if self.training_stage not in VALID_TRAINING_STAGES:
            raise ValueError(
                f"Unsupported TACTIC-HRL training stage: "
                f"{self.training_stage!r}"
            )
        if self.mobility_mode not in VALID_MOBILITY_MODES:
            raise ValueError(
                f"Unsupported TACTIC-HRL mobility mode: "
                f"{self.mobility_mode!r}"
            )
        if not self.base_authority_verified and not self.allow_unverified_base:
            raise RuntimeError(
                "TACTIC-HRL training is gated: approve a safe base authority "
                "provider before starting PPO; use allow_unverified_base=True "
                "only for an explicitly labelled diagnostic."
            )

    def validate_stage(self, training_stage: str) -> None:
        """Validate a stage switch without changing the evidence decision."""

        TACTICStageContract(
            training_stage=training_stage,
            mobility_mode=self.mobility_mode,
            base_authority_verified=self.base_authority_verified,
            allow_unverified_base=self.allow_unverified_base,
        ).validate()
