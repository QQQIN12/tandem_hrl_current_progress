"""Separate Phase 2 grasp-skill action contract.

The existing upper-navigation task remains a 2-D base-command task.  This
variant adds only the physical arm/gripper channels needed for Phase 2 event
tests, so old navigation checkpoints cannot be silently reused as grasp
policies with a changed action layout.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from quadruped_arm.tasks.manager_based.maniploco.mdp.actions import (
    ArmIkFromEeGoalActionCfg,
)

from .mdp.gripper_actions import TANDEMGripperActionCfg
from .navigation_skill_env_cfg import (
    TANDEMNavigationSkillEnvCfg,
    UpperNavigationSkillActionsCfg,
)


@configclass
class TANDEMGraspSkillActionsCfg(UpperNavigationSkillActionsCfg):
    """Frozen lower base plus internal arm IK and one gripper action."""

    arm_ik = ArmIkFromEeGoalActionCfg(
        asset_name="robot",
        command_name="ee_goal",
        ee_body_name="link6",
        arm_joint_names=[
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ],
        damping=0.5,
        max_joint_delta=0.02,
    )
    gripper = TANDEMGripperActionCfg(
        asset_name="robot",
        joint_names=["joint7", "joint8"],
        open_aperture=0.034,
        max_closure_delta=1.0,
    )


@configclass
class TANDEMGraspSkillEnvCfg(TANDEMNavigationSkillEnvCfg):
    """Phase 2 physical grasp-skill environment, not a trained checkpoint."""

    actions: TANDEMGraspSkillActionsCfg = TANDEMGraspSkillActionsCfg()

    def __post_init__(self):
        super().__post_init__()

