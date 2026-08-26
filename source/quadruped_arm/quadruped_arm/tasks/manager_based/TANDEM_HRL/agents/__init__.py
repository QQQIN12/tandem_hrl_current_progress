"""Training configuration for TANDEM-HRL diagnostic gates."""

from .tandem_hybrid_actor_critic import TANDEMHybridActorCritic

from .rsl_rl_ppo_cfg import (
    TANDEMLocomotionSkillPPORunnerCfg,
    TANDEMNavigationSkillPPORunnerCfg,
    TANDEMTaskAPPORunnerCfg,
    TANDEMStationaryGraspPPORunnerCfg,
    TANDEMResidualStationaryGraspPPORunnerCfg,
    TANDEMResidualStaticPlacePPORunnerCfg,
    TANDEMPureLegSkillPPORunnerCfg,
    TANDEMWheelLegSkillPPORunnerCfg,
    TANDEMDirectWheelLegOmniPPORunnerCfg,
    TANDEMWheelTeacherSkillPPORunnerCfg,
    TANDEMTaskARoughLocomotionPPORunnerCfg,
)

__all__ = [
    "TANDEMHybridActorCritic",
    "TANDEMLocomotionSkillPPORunnerCfg",
    "TANDEMNavigationSkillPPORunnerCfg",
    "TANDEMTaskAPPORunnerCfg",
    "TANDEMStationaryGraspPPORunnerCfg",
    "TANDEMResidualStationaryGraspPPORunnerCfg",
    "TANDEMResidualStaticPlacePPORunnerCfg",
    "TANDEMPureLegSkillPPORunnerCfg",
    "TANDEMWheelLegSkillPPORunnerCfg",
    "TANDEMDirectWheelLegOmniPPORunnerCfg",
    "TANDEMWheelTeacherSkillPPORunnerCfg",
    "TANDEMTaskARoughLocomotionPPORunnerCfg",
]
