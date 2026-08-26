"""TANDEM-HRL privileged skill gates.

The complete eight-phase mainline remains intentionally unregistered until
its natural-start object interaction contract is complete.  The two registered
tasks below are bounded locomotion/navigation Skill gates: they exercise the
upper PPO interface while the validated BASE_V2 wheel executor remains frozen.
"""

import gymnasium as gym
import rsl_rl.runners.on_policy_runner as rsl_on_policy_runner

from . import agents
from .agents import TANDEMHybridActorCritic
from .agents.anchored_ppo import TANDEMAnchoredPPO
from .contract import MAINLINE_CONTRACT
from .mission_contract import MISSION_SPECS
from .physics_contract import validate_physics_contract


# RSL-RL resolves the configured policy class by name in the runner module.
rsl_on_policy_runner.TANDEMHybridActorCritic = TANDEMHybridActorCritic
rsl_on_policy_runner.TANDEMAnchoredPPO = TANDEMAnchoredPPO


ENV = f"{__name__}"
LOCOMOTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMLocomotionSkillPPORunnerCfg"
)
OPERATIONAL_LOCOMOTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMOperationalLocomotionPPORunnerCfg"
)
YAW_SYMMETRIC_LOCOMOTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMYawSymmetricLocomotionPPORunnerCfg"
)
UNIFIED_LOCOMOTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMUnifiedLocomotionPPORunnerCfg"
)
TASK_A_ROUGH_LOCOMOTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskARoughLocomotionPPORunnerCfg"
)
NAVIGATION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMNavigationSkillPPORunnerCfg"
)
TASK_A_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:TANDEMTaskAPPORunnerCfg"
)
TASK_A_FORWARD_SLOPE_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAForwardSlopePPORunnerCfg"
)
TASK_A_FULL_TRAVERSAL_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAFullTraversalPPORunnerCfg"
)
TASK_A_FULL_ROUTE_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAFullRoutePPORunnerCfg"
)
TASK_A_MODULAR_FULL_ROUTE_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAModularFullRoutePPORunnerCfg"
)
TASK_A_MODULAR_DRIVE_TURN_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAModularDriveTurnPPORunnerCfg"
)
TASK_A_YAW_CORRECTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAYawCorrectionPPORunnerCfg"
)
TASK_A_TASK_CLASSIFIER_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskATaskClassifierPPORunnerCfg"
)
TASK_A_TERRAIN_TASK_CLASSIFIER_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskATerrainTaskClassifierPPORunnerCfg"
)
TASK_A_YAW_DIRECTION_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMTaskAYawDirectionPPORunnerCfg"
)
PRIVILEGED_CRITIC_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMUpperPrivilegedCriticPPORunnerCfg"
)
STATIONARY_GRASP_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMStationaryGraspPPORunnerCfg"
)
RESIDUAL_STATIONARY_GRASP_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMResidualStationaryGraspPPORunnerCfg"
)
RESIDUAL_STATIC_PLACE_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMResidualStaticPlacePPORunnerCfg"
)
PURE_LEG_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMPureLegSkillPPORunnerCfg"
)
PURE_LEG_ROUGH_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMPureLegRoughPPORunnerCfg"
)
WHEEL_LEG_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMWheelLegSkillPPORunnerCfg"
)
DIRECT_WHEEL_LEG_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMDirectWheelLegOmniPPORunnerCfg"
)
DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMDirectWheelLegRoughFineTunePPORunnerCfg"
)
BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMBoundedDirectWheelLegRoughPPORunnerCfg"
)
DIRECT_WHEEL_LEG_ROUGH_CURRICULUM_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMDirectWheelLegRoughCurriculumPPORunnerCfg"
)
DIRECT_WHEEL_LEG_ROUGH_SCRATCH_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMDirectWheelLegRoughScratchPPORunnerCfg"
)
WHEEL_TEACHER_RUNNER = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:"
    "TANDEMWheelTeacherSkillPPORunnerCfg"
)

gym.register(
    id="TANDEM-HRL-ATEC-WheelTeacherSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMWheelTeacherSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": WHEEL_TEACHER_RUNNER,
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseProgressiveRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseProgressiveRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseStreakProgressiveRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseStreakProgressiveRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseStreakRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseStreakRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseSafeRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseSafeRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseAnchoredTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseAnchoredTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseFixedAnchoredPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseLiftShapedTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseLiftShapedTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseLiftCorridorTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseLiftCorridorTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDensePostLiftStabilityTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDensePostLiftStabilityTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDensePostLiftCrossTrackTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDensePostLiftCrossTrackTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTurnCanonicalAcquisitionSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTurnCanonicalDriftL1Skill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTurnCanonicalDriftL1PPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTerrainTurnRecoverySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTerrainTurnRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTerrainTurnRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTurnRecurrentCompatibilitySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTurnRecurrentCompatibilityPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTurnPeakSafeSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTurnPeakSafeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTurnPeakSafePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTurnHoldSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTurnHoldSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTurnHoldPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedHoldSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedHoldSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedHoldPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedHoldTransitionRecoverySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedHoldTransitionRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedHoldTransitionRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedHoldLateralRecoverySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedHoldLateralRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedHoldLateralRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedHoldForwardBrakingSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedHoldForwardBrakingSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedHoldForwardBrakingPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDenseRouteCommandTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDenseRouteCommandTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseProgressiveRouteCommandRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseProgressiveRouteCommandRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseDensePostLiftRouteCommandTailRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseDensePostLiftRouteCommandTailRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialHardRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserGainMixedPartitionedSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserGainMixedSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPartitionedPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-WheelTeacherOmniSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMWheelTeacherOmniSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": WHEEL_TEACHER_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-PureLegSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMPureLegSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-WheelLegWarmupSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMWheelLegWarmupSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": WHEEL_LEG_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-WheelLegSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMWheelLegSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegOmniSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegOmniSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegYawBootstrapSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegYawBootstrapSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegCanonicalOmniSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegYawIntermediateSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegYawIntermediateSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegTurnLeftSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegTurnLeftSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegTurnRightSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegTurnRightSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegFixedTurnLeftSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegFixedTurnLeftSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegFixedTurnScratchSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegFixedTurnLeftSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegFixedSlowTurnLeftSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegFixedSlowTurnLeftSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegFixedSlowTurnRightScratchSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegFixedSlowTurnRightSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-DirectWheelLegFixedSlowTurnRightShortSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.atec_locomotion_skill_env_cfg:"
            "TANDEMDirectWheelLegFixedSlowTurnRightCanonicalShortSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectRoughStraightSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectRoughStraightSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_CURRICULUM_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegRoughStraightSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegRoughStraightSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegRoughWheelAssistSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegRoughWheelAssistSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegStairsWheelAssistSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegStairsWheelAssistSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegStairsRegularWheelAssistSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegStairsRegularWheelAssistSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegStairsInvertedWheelAssistSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegStairsInvertedWheelAssistSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegFlatBootstrapSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegFlatBootstrapSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-PureLegFlatYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAPureLegFlatYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": PURE_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectEasyRoughOnlySkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectEasyRoughOnlySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectDiverseRoughScratchSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectEasyRoughOnlySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_SCRATCH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectDiverseFlatRoughSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectDiverseFlatRoughSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-BoundedDiverseFlatRoughSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskABoundedDiverseFlatRoughSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectDiverseFlatRoughYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectDiverseFlatRoughYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_CURRICULUM_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectExactRoughYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectExactRoughYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_CURRICULUM_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectExactRoughTurnRightSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectExactRoughTurnRightSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_CURRICULUM_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectFeedbackEasyRoughOnlySkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectFeedbackEasyRoughOnlySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectFeedbackRoughHighCommandSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectFeedbackRoughHighCommandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectFeedbackFlatSpeedExpandSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectFeedbackFlatSpeedExpandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectRoughHighCommandSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectRoughHighCommandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectLongHorizonRoughSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectLongHorizonRoughSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-BoundedRoughRow2Skill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskABoundedRoughRow2SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-BaseV2RoughEntryLower-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskABaseV2RoughEntryLowerEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMTaskABaseV2RoughEntryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectTerrainAwareLongHorizonRoughSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectTerrainAwareLongHorizonRoughSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectSlopeDownSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectSlopeDownSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectSlopeRegularSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectSlopeRegularSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectStairsInvertedSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectStairsInvertedSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_ROUGH_FINETUNE_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-TerrainAwareStairsBidirectionalSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskATerrainAwareStairsBidirectionalSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanStairsEasyCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullScanStairsEasyCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullScanStairsEasyCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoStairsSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WHIMLocoStairsSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{ENV}.agents.rsl_rl_ppo_cfg:TANDEMHIMLocoHistoryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoStairsTransferSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WHIMLocoStairsTransferSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{ENV}.agents.rsl_rl_ppo_cfg:TANDEMHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-OfficialB2W-HIMLocoSourceBaseline-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMOfficialB2WHIMLocoSourceBaselineEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{ENV}.agents.rsl_rl_ppo_cfg:TANDEMHIMLocoHistoryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-OfficialB2W-HIMLocoSourceTransferBaseline-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WHIMLocoSourceTransferBaselineEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoForwardTerrainSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoInvertedStairsSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WHIMLocoInvertedStairsSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-RoughOmniSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WRoughOmniSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-FlatRightTurnSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WFlatRightTurnSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsUpAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsUpAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsDownAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsDownAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsInvertedTaskAAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsInvertedTaskAAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsRegularTaskAAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsRegularTaskAAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-SlopeInvertedAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WSlopeInvertedAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-SlopeRegularAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WSlopeRegularAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-RoughTaskAAcceptance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WRoughTaskAAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughOmniPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-SlopeBidirectionalSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243Skill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlope243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlope243PPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243Skill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243PPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243HeightResidualPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243PeakRiskSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243StabilityResidualSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243StabilityResidualPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalResidualSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalResidualPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243TemporalResidualEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlope243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalResidualPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalPeakSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243TemporalPeakEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlope243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalImpactSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243TemporalImpactEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlope243SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalImpactExposureSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactExposurePPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243AttitudeRecoverySkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243AttitudeRecoveryEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243RecoveryOutcomeSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomePPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243RecoveryOutcomeEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomePPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-RoughTaskASkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WRoughTaskASkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WRoughTaskAPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseTaskASkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseTaskASkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraversePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfacePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteSymmetrySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteSymmetryPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteRecoverySkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoverySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteCanonicalCommandProbeSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteCanonicalCommandProbeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceCanonicalMixedCommandSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafePPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteMirrorLossSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedForwardSurfaceRouteMirrorLossPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseInvertedFirstRiserSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseInvertedFirstRiserSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseFirstRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseInvertedSecondRiserCurriculumSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseInvertedSecondRiserCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseFirstRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialInvertedRiserCurriculumSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserAcquisitionSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserAcquisitionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserUniformAcquisitionSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserUniformAcquisitionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserUniformRobustnessSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserUniformRobustnessSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserGainStage1Skill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserGainStage1SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserGainStage1AnchoredSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserGainStage1SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserAnchoredPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedTraverseOfficialRiserGainMixedSkill-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserGainMixedSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsBidirectionalTaskASkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsBidirectionalTaskASkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WStairsBidirectionalPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsDownTaskASkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsDownTaskASkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WStairsDownPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-SlopeBidirectionalCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-SlopeBidirectionalHighCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalHighCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-LogicB2W-StairsUpFullTraversalSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMLogicB2WStairsUpFullTraversalSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMLogicB2WStairsUpFullTraversalPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoRegularInvertedStairsProbe-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoRegularInvertedStairsProbeEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsUpSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsUpSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoStairsUpBridge-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsUpBridgeEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoStairsUpBridge45-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsUpBridge45EnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoStairsUpAcceptance-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsUpAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsDownSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsDownSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoStairsDownTaskAAcceptance-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WPerceptiveHIMLocoStairsDownTaskAAcceptanceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMPerceptiveHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownAdaptSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownAdaptEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownAdaptEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntrySkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntrySkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge2Skill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge2SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge2MeanSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge2MeanSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge2DiverseSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge2DiverseSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge2SustainSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge2SustainSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge3PPOCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge3PPOCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabExactRouteBridge3PPOCurriculumSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabExactRouteBridge3PPOCurriculumSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge2WideSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabRoughEntryBridge2WideSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownRobustEval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownRobustEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownHardTailSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownHardTailSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownDenseProgressSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownDenseProgressSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabFlatYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabFlatYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabFlatLeftYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabFlatLeftYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabFlatRightYawSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabFlatRightYawSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownApproach2p8Skill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownApproach2p8SkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownApproach2p8Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WMJLabStairsDownApproach2p8EvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMMJLabB2WStairsAdaptPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoInvertedStairsAssistedSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.task_a_env_cfg:"
            "TANDEMOfficialB2WHIMLocoInvertedStairsAssistedSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "TANDEMHIMLocoTransferPPORunnerCfg"
        ),
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanInvertedFirstStepSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanInvertedFirstStepSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanInvertedSecondStepSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanInvertedSecondStepSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanInvertedMidStepSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanInvertedMidStepSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanInvertedMultiStepSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanInvertedMultiStepSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullScanInvertedCorridorSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAFullScanInvertedCorridorSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-TerrainAwareStairsInvertedFullTraverseSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskATerrainAwareStairsInvertedFullTraverseSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-TerrainAwareStairsInvertedAscentSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskATerrainAwareStairsInvertedAscentSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": BOUNDED_DIRECT_WHEEL_LEG_ROUGH_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DirectFlatSpeedExpandSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskADirectFlatSpeedExpandSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": DIRECT_WHEEL_LEG_RUNNER,
    },
)

gym.register(
    id="TANDEM-HRL-LocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.locomotion_skill_env_cfg:TANDEMLocomotionSkillEnvCfg",
        "rsl_rl_cfg_entry_point": LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-OperationalLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.locomotion_skill_env_cfg:TANDEMOperationalLocomotionSkillEnvCfg",
        "rsl_rl_cfg_entry_point": OPERATIONAL_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-YawSymmetricLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.locomotion_skill_env_cfg:TANDEMYawSymmetricLocomotionSkillEnvCfg",
        "rsl_rl_cfg_entry_point": YAW_SYMMETRIC_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-YawSymmetricExpandedLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.locomotion_skill_env_cfg:"
            "TANDEMYawSymmetricExpandedLocomotionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": YAW_SYMMETRIC_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-UnifiedLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.locomotion_skill_env_cfg:TANDEMUnifiedLocomotionSkillEnvCfg",
        "rsl_rl_cfg_entry_point": UNIFIED_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-TaskA-RoughStraightLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.locomotion_skill_env_cfg:"
            "TANDEMTaskARoughStraightLocomotionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_ROUGH_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-TaskA-RoughOmniLocomotionSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.locomotion_skill_env_cfg:"
            "TANDEMTaskARoughOmniLocomotionSkillEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_ROUGH_LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-NavigationSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.navigation_skill_env_cfg:TANDEMNavigationSkillEnvCfg",
        "rsl_rl_cfg_entry_point": NAVIGATION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-FrozenBaseLocomotion-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.locomotion_skill_env_cfg:TANDEMFrozenBaseLocomotionSkillEnvCfg",
        "rsl_rl_cfg_entry_point": LOCOMOTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-FrozenBaseNavigation-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.navigation_skill_env_cfg:TANDEMFrozenBaseNavigationSkillEnvCfg",
        "rsl_rl_cfg_entry_point": NAVIGATION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-UpperNavigationSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.navigation_skill_env_cfg:TANDEMUpperNavigationSkillEnvCfg",
        "rsl_rl_cfg_entry_point": NAVIGATION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-UpperTeacherNavigationSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.navigation_skill_env_cfg:TANDEMUpperTeacherNavigationSkillEnvCfg",
        "rsl_rl_cfg_entry_point": NAVIGATION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-UpperPrivilegedCriticNavigationSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.navigation_skill_env_cfg:TANDEMUpperPrivilegedCriticNavigationSkillEnvCfg",
        "rsl_rl_cfg_entry_point": PRIVILEGED_CRITIC_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-Learned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskALearnedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-ForwardSlope-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAForwardSlopeHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FORWARD_SLOPE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullTraversal-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAFullTraversalHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_TRAVERSAL_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullTraversal-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAFullTraversalEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_TRAVERSAL_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullRoute-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_a_env_cfg:TANDEMTaskAFullRouteHRLEnvCfg",
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullRouteGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAFullRouteGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-ModularFullRouteGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAFullRouteGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_MODULAR_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-FullRoute-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_a_env_cfg:TANDEMTaskAFullRouteEvalEnvCfg",
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-ModularFullRoute-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_a_env_cfg:TANDEMTaskAFullRouteEvalEnvCfg",
        "rsl_rl_cfg_entry_point": TASK_A_MODULAR_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-YawCorrection-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_a_env_cfg:TANDEMTaskAYawCorrectionHRLEnvCfg",
        "rsl_rl_cfg_entry_point": TASK_A_YAW_CORRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-DriveTurnGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskADriveTurnGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_CORRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-ModularDriveTurnGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskADriveTurnGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_MODULAR_DRIVE_TURN_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-YawDirection-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_a_env_cfg:TANDEMTaskAYawDirectionHRLEnvCfg",
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-YawDirectionGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskAYawDirectionGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-YawDirectionWideGrounded-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAYawDirectionWideGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-YawDirectionWideDeployDwell-HRL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAYawDirectionWideDeployDwellHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-Learned-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:TANDEMTaskALearnedHRLEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-Learned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WLearnedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-Learned-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WLearnedHRLEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullTraversalHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_TRAVERSAL_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullTraversalEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_TRAVERSAL_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRouteGrounded-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullRouteGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRouteReducedAlignment-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullRouteReducedAlignmentHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-TerrainTaskClassifier-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WTerrainTaskClassifierHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_TERRAIN_TASK_CLASSIFIER_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRoute-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WFullRouteEvalEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_FULL_ROUTE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-YawDirectionWide-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WYawDirectionWideHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-YawDirectionDeployDwell-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WYawDirectionDeployDwellHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_DIRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-DriveTurnGrounded-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WDriveTurnGroundedHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_YAW_CORRECTION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-TaskClassifier-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WTaskClassifierHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_TASK_CLASSIFIER_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskA-OfficialB2W-TaskClassifierNegative-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.task_a_env_cfg:"
            "TANDEMTaskAOfficialB2WTaskClassifierNegativeHRLEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": TASK_A_TASK_CLASSIFIER_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ATEC-TaskD-Learned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{ENV}.task_d_env_cfg:TANDEMTaskDLearnedHRLEnvCfg",
        "rsl_rl_cfg_entry_point": NAVIGATION_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-StationaryGraspSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.stationary_grasp_env_cfg:"
            "TANDEMStationaryGraspEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": STATIONARY_GRASP_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ResidualStationaryGraspSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.stationary_grasp_env_cfg:"
            "TANDEMResidualStationaryGraspEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": RESIDUAL_STATIONARY_GRASP_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ResidualStaticPlaceSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.stationary_grasp_env_cfg:"
            "TANDEMResidualStaticPlaceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": RESIDUAL_STATIC_PLACE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-ResidualStaticPlaceGraspResetSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.stationary_grasp_env_cfg:"
            "TANDEMResidualStaticPlaceGraspResetEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": RESIDUAL_STATIC_PLACE_RUNNER,
    },
)
gym.register(
    id="TANDEM-HRL-StaticPlaceStudentGraspResetSkill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{ENV}.stationary_grasp_env_cfg:"
            "TANDEMStaticPlaceStudentGraspResetEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": RESIDUAL_STATIC_PLACE_RUNNER,
    },
)

__all__ = ["MAINLINE_CONTRACT", "MISSION_SPECS", "validate_physics_contract"]
