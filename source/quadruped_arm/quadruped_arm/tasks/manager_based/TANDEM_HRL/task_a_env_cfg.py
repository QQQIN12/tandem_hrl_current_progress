"""Official-route ATEC Task A with learned Task/Skill HRL control."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.terrains import (
    FlatPatchSamplingCfg,
    SubTerrainBaseCfg,
    TerrainGenerator,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp

from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import (
    EventCfg,
    HARD_BODY_CONTACT_SENSORS,
    ManipLocoSceneCfg,
    RewardsCfg as ManiPLocoRewardsCfg,
    TerminationsCfg as ManiPLocoTerminationsCfg,
)
from quadruped_arm.tasks.manager_based.maniploco.mdp.terminations import (
    bad_contacts,
    base_height_low,
    base_tilt,
)
from quadruped_arm.tasks.manager_based.maniploco.physical_safe_lower_env_cfg import (
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg,
)

from . import mdp
from .atec_locomotion_skill_env_cfg import (
    ATECCanonicalWheelLegActionsCfg,
    ATECCanonicalWheelLegOfficialActionsCfg,
    ATECPureLegObservationsCfg,
    ATECLocomotionRewardsCfg,
    ATECDirectWheelLegOmniRewardsCfg,
    ATECWheelLegActionsCfg,
    TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg,
    TANDEMPureLegSkillEnvCfg,
)
from .controllers.frozen_base_adapter import (
    apply_atec_direct_actuator_envelope,
    apply_validated_lower_actuator_envelope,
)
from .navigation_skill_env_cfg import (
    LEG_ACTION_SCALES,
    LEG_JOINTS,
    WHEEL_JOINTS,
)
from .mdp.atec_skill import ARM_JOINTS
from .physical_scene_env_cfg import TANDEMPhysicalSceneEnvCfg
from .official_b2w_asset import (
    OFFICIAL_B2W_LEG_JOINTS,
    ATEC_B2W_PIPER_CANONICAL_CFG,
    ATEC_B2W_PIPER_MJLAB_242D_POLICY_PROFILE_CFG,
    OFFICIAL_B2W_WHEEL_JOINTS,
    OFFICIAL_PIPER_ARM_JOINTS,
)


UNIFIED_LOCOMOTION_CHECKPOINT = (
    "logs/rsl_rl/tandem_unified_locomotion_skill/"
    "2026-08-19_23-19-49_unified_compact16_physical_basis_250_env64/"
    "model_200.pt"
)


@configclass
class SequentialTerrainGeneratorCfg(TerrainGeneratorCfg):
    terrain_sequence: tuple[str, ...] = ()
    # The official route has one column, so the upstream global cell counter
    # and a row index are equivalent.  Multi-column transfer curricula need
    # every column to preserve the same x-directed segment order.
    sequence_by_row: bool = False


class SequentialTerrainGenerator(TerrainGenerator):
    """Use the public Task-A segment order instead of random terrain types."""

    def __init__(self, cfg, device: str = "cpu") -> None:
        self._sequence_index = 0
        super().__init__(cfg, device)

    def _get_terrain_mesh(
        self, difficulty: float, cfg: SubTerrainBaseCfg
    ):
        sequence = self.cfg.terrain_sequence
        if sequence:
            if self.cfg.sequence_by_row:
                if self.cfg.curriculum:
                    # Isaac Lab curriculum generation iterates columns first.
                    row_index = self._sequence_index % self.cfg.num_rows
                else:
                    # Random generation iterates flattened row-major cells.
                    row_index = self._sequence_index // self.cfg.num_cols
                key = sequence[row_index % len(sequence)]
            else:
                key = sequence[self._sequence_index % len(sequence)]
            if key not in self.cfg.sub_terrains:
                raise KeyError(f"unknown Task-A terrain segment: {key}")
            cfg = self.cfg.sub_terrains[key]
        self._sequence_index += 1
        return super()._get_terrain_mesh(difficulty, cfg)


TASK_A_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=SequentialTerrainGeneratorCfg(
        class_type=SequentialTerrainGenerator,
        seed=0,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=15,
        num_cols=1,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        terrain_sequence=(
            "flat",
            "flat",
            "random_rough",
            "random_rough",
            "random_rough",
            "random_rough",
            "slope_up",
            "slope_down",
            "slope_up",
            "slope_down",
            "stairs_up",
            "stairs_down",
            "stairs_up",
            "stairs_down",
            "flat",
        ),
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.1,
                noise_range=(0.02, 0.10),
                noise_step=0.02,
                border_width=0.25,
            ),
            "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.2,
                slope_range=(0.39, 0.40),
                platform_width=2.5,
                border_width=0.25,
            ),
            "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.2,
                slope_range=(0.39, 0.40),
                platform_width=2.5,
                border_width=0.25,
            ),
            "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.2,
                step_height_range=(0.05, 0.20),
                step_width=0.3,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.2,
                step_height_range=(0.05, 0.20),
                step_width=0.3,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
        },
    ),
    max_init_terrain_level=14,
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.0,
        dynamic_friction=1.0,
        # Keep the official Task-A contact material exactly.  The previous
        # zero value changed the first-seam contact response and was not
        # required by the robot-asset adapter.
        restitution=1.0,
    ),
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.28, 0.28, 0.30), roughness=0.8
    ),
    debug_vis=False,
)


@height_field_to_mesh
def _himloco_rough_slope_height_field(difficulty: float, cfg) -> np.ndarray:
    """Source HIMLoco pyramid slope with its difficulty-scaled uniform noise."""

    slope = hf_terrains.pyramid_sloped_terrain.__wrapped__(difficulty, cfg)
    noise_cfg = copy.deepcopy(cfg)
    amplitude = 0.01 + 0.07 * difficulty
    noise_cfg.noise_range = (-amplitude, amplitude)
    noise_cfg.noise_step = 0.005
    noise_cfg.downsampled_scale = 0.2
    noise = hf_terrains.random_uniform_terrain.__wrapped__(difficulty, noise_cfg)
    combined = slope.astype(np.int32) + noise.astype(np.int32)
    return np.clip(combined, -32768, 32767).astype(np.int16)


@configclass
class HIMLocoRoughSlopeTerrainCfg(terrain_gen.HfPyramidSlopedTerrainCfg):
    """Composite height-field parameters used by upstream HIMLoco."""

    function = _himloco_rough_slope_height_field
    noise_range: tuple[float, float] = (-0.08, 0.08)
    noise_step: float = 0.005
    downsampled_scale: float = 0.2


HIMLOCO_SOURCE_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=0,
        curriculum=True,
        size=(8.0, 8.0),
        border_width=25.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "smooth_slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.05,
                slope_range=(0.0, 0.4),
                platform_width=3.0,
                border_width=0.0,
            ),
            "smooth_slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.05,
                slope_range=(0.0, 0.4),
                platform_width=3.0,
                border_width=0.0,
            ),
            "rough_slope": HIMLocoRoughSlopeTerrainCfg(
                proportion=0.10,
                slope_range=(0.0, 0.4),
                platform_width=3.0,
                border_width=0.0,
            ),
            "stairs_inverted": terrain_gen.HfInvertedPyramidStairsTerrainCfg(
                proportion=0.35,
                step_height_range=(0.05, 0.23),
                step_width=0.30,
                platform_width=3.0,
                border_width=0.0,
            ),
            "stairs_regular": terrain_gen.HfPyramidStairsTerrainCfg(
                proportion=0.20,
                step_height_range=(0.05, 0.23),
                step_width=0.30,
                platform_width=3.0,
                border_width=0.0,
            ),
            "discrete": terrain_gen.HfDiscreteObstaclesTerrainCfg(
                proportion=0.25,
                obstacle_width_range=(1.0, 2.0),
                obstacle_height_range=(0.05, 0.25),
                num_obstacles=20,
                platform_width=3.0,
                border_width=0.0,
            ),
        },
    ),
    max_init_terrain_level=5,
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=0.8,
        dynamic_friction=0.8,
        restitution=0.0,
    ),
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.28, 0.28, 0.30), roughness=0.8
    ),
    debug_vis=False,
)

# Exact Logic-TARS / ATEC B2-W rough-omni terrain contract.  The visual
# material is the only compatibility substitution: the original MDL belongs
# to the separate ATEC asset package and does not affect dynamics.
LOGIC_B2W_ROUGH_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=copy.deepcopy(ROUGH_TERRAINS_CFG),
    max_init_terrain_level=5,
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=1.0,
    ),
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.28, 0.28, 0.30), roughness=0.8
    ),
    debug_vis=False,
)
LOGIC_B2W_ROUGH_TERRAIN_CFG.terrain_generator.curriculum = True

# Skill-specialized terrain curricula keep the exact upstream terrain object
# and difficulty ranges while isolating the capability that HRL will select.
HIMLOCO_INVERTED_STAIRS_TERRAIN_CFG = copy.deepcopy(HIMLOCO_SOURCE_TERRAIN_CFG)
_him_inverted = copy.deepcopy(
    HIMLOCO_SOURCE_TERRAIN_CFG.terrain_generator.sub_terrains["stairs_inverted"]
)
_him_inverted.proportion = 1.0
HIMLOCO_INVERTED_STAIRS_TERRAIN_CFG.terrain_generator.sub_terrains = {
    "stairs_inverted": _him_inverted
}
HIMLOCO_INVERTED_STAIRS_TERRAIN_CFG.max_init_terrain_level = 0

# Stage-one curriculum keeps HIMLoco's height-field stair implementation but
# adopts PIE's low-step entry and samples a flat approach near the first riser.
# This candidate cannot be accepted until it is promoted back to 5--23 cm.
HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG = copy.deepcopy(
    HIMLOCO_INVERTED_STAIRS_TERRAIN_CFG
)
_him_first_riser = (
    HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG
    .terrain_generator.sub_terrains["stairs_inverted"]
)
_him_first_riser.step_height_range = (0.03, 0.08)
_him_first_riser.flat_patch_sampling = {}
HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG.max_init_terrain_level = 0

# B2-W+Piper does not yet transfer cleanly from the 3 cm entry terrain to the
# upstream 5 cm entry terrain.  This bridge retains the upstream distance-based
# level curriculum while changing only the first level to 4 cm.
HIMLOCO_INVERTED_STAIRS_BRIDGE_TERRAIN_CFG = copy.deepcopy(
    HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG
)
_him_bridge_stairs = (
    HIMLOCO_INVERTED_STAIRS_BRIDGE_TERRAIN_CFG
    .terrain_generator.sub_terrains["stairs_inverted"]
)
_him_bridge_stairs.step_height_range = (0.04, 0.12)
HIMLOCO_INVERTED_STAIRS_BRIDGE_TERRAIN_CFG.max_init_terrain_level = 0

HIMLOCO_INVERTED_STAIRS_BRIDGE45_TERRAIN_CFG = copy.deepcopy(
    HIMLOCO_INVERTED_STAIRS_BRIDGE_TERRAIN_CFG
)
_him_bridge45_stairs = (
    HIMLOCO_INVERTED_STAIRS_BRIDGE45_TERRAIN_CFG
    .terrain_generator.sub_terrains["stairs_inverted"]
)
_him_bridge45_stairs.step_height_range = (0.045, 0.16)
HIMLOCO_INVERTED_STAIRS_BRIDGE45_TERRAIN_CFG.max_init_terrain_level = 0

# Acceptance keeps the exact StairsUp observation, action, reset, and reward
# contract while restoring the upstream ATEC/HIMLoco 5--23 cm stair range.
# Keeping this separate from the 3--8 cm curriculum prevents an easy training
# distribution from being mistaken for a deployable Skill acceptance result.
HIMLOCO_INVERTED_STAIRS_ACCEPTANCE_TERRAIN_CFG = copy.deepcopy(
    HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG
)
_him_acceptance_stairs = (
    HIMLOCO_INVERTED_STAIRS_ACCEPTANCE_TERRAIN_CFG
    .terrain_generator.sub_terrains["stairs_inverted"]
)
_him_acceptance_stairs.step_height_range = (0.05, 0.23)
HIMLOCO_INVERTED_STAIRS_ACCEPTANCE_TERRAIN_CFG.max_init_terrain_level = 0

HIMLOCO_REGULAR_STAIRS_TERRAIN_CFG = copy.deepcopy(HIMLOCO_SOURCE_TERRAIN_CFG)
_him_regular_only = copy.deepcopy(
    HIMLOCO_SOURCE_TERRAIN_CFG.terrain_generator.sub_terrains["stairs_regular"]
)
_him_regular_only.proportion = 1.0
HIMLOCO_REGULAR_STAIRS_TERRAIN_CFG.terrain_generator.sub_terrains = {
    "stairs_regular": _him_regular_only
}
HIMLOCO_REGULAR_STAIRS_TERRAIN_CFG.max_init_terrain_level = 0

# PIE's useful transferable idea is to expose both stair families equally
# instead of letting a broad terrain mixture hide one failure mode.  Keep
# HIMLoco's exact stair generators and difficulty ranges; regular/inverted are
# shape names, while ascent/descent is measured from spawn pose at evaluation.
HIMLOCO_REGULAR_INVERTED_STAIRS_TERRAIN_CFG = copy.deepcopy(
    HIMLOCO_SOURCE_TERRAIN_CFG
)
_him_regular = copy.deepcopy(
    HIMLOCO_SOURCE_TERRAIN_CFG.terrain_generator.sub_terrains["stairs_regular"]
)
_him_inverted_bidir = copy.deepcopy(
    HIMLOCO_SOURCE_TERRAIN_CFG.terrain_generator.sub_terrains["stairs_inverted"]
)
_him_regular.proportion = 0.5
_him_inverted_bidir.proportion = 0.5
HIMLOCO_REGULAR_INVERTED_STAIRS_TERRAIN_CFG.terrain_generator.sub_terrains = {
    "stairs_regular": _him_regular,
    "stairs_inverted": _him_inverted_bidir,
}
HIMLOCO_REGULAR_INVERTED_STAIRS_TERRAIN_CFG.max_init_terrain_level = 0


# Exact public Task-A random-rough generator contract in a single-row training
# scene.  Using the same seed, resolution, material, and sub-terrain object
# avoids substituting an easier generic roughness distribution.
TASK_A_ROUGH_ROW2_TERRAIN_CFG = copy.deepcopy(TASK_A_TERRAIN_CFG)
TASK_A_ROUGH_ROW2_TERRAIN_CFG.terrain_generator.num_rows = 1
TASK_A_ROUGH_ROW2_TERRAIN_CFG.terrain_generator.num_cols = 1
TASK_A_ROUGH_ROW2_TERRAIN_CFG.terrain_generator.terrain_sequence = (
    "random_rough",
)
TASK_A_ROUGH_ROW2_TERRAIN_CFG.max_init_terrain_level = 0

# All four consecutive public Task-A random-rough rows.  Mesh-plane creation
# does not consume the height-field RNG, so seed zero and four repeated
# ``random_rough`` entries reproduce the route's rows 2--5 without the flat
# approach cell.
TASK_A_ROUGH_ROWS_TERRAIN_CFG = copy.deepcopy(TASK_A_TERRAIN_CFG)
TASK_A_ROUGH_ROWS_TERRAIN_CFG.terrain_generator.num_rows = 4
TASK_A_ROUGH_ROWS_TERRAIN_CFG.terrain_generator.num_cols = 1
TASK_A_ROUGH_ROWS_TERRAIN_CFG.terrain_generator.terrain_sequence = (
    "random_rough",
    "random_rough",
    "random_rough",
    "random_rough",
)
TASK_A_ROUGH_ROWS_TERRAIN_CFG.max_init_terrain_level = 3

# Two-cell entry curriculum: the first cell supplies the same run-up used by
# the mission and the second is the first Task-A random-rough realization.
# Plane generation does not consume the global height-field RNG, so the rough
# height sample remains aligned with row 2 of the full course at seed 0.
TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG = copy.deepcopy(TASK_A_TERRAIN_CFG)
TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG.terrain_generator.num_rows = 2
TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG.terrain_generator.num_cols = 1
TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG.terrain_generator.terrain_sequence = (
    "flat",
    "random_rough",
)
TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG.max_init_terrain_level = 0

# Transfer curriculum stage for the public B2-W rough actor on the heavier
# official B2-W+Piper asset.  It preserves the exact flat-to-rough geometry,
# resolution, control ABI, and seed while reducing only relief amplitude.  The
# final qualification environment remains the untouched official 2--10 cm
# Task-A distribution above.
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_TERRAIN_CFG = copy.deepcopy(
    TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG
)
_task_a_bridge2_rough = (
    TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_TERRAIN_CFG
    .terrain_generator.sub_terrains["random_rough"]
)
_task_a_bridge2_rough.noise_range = (0.0, 0.021)
_task_a_bridge2_rough.noise_step = 0.005

# Generalization stage: preserve an x-directed flat->rough bridge in every
# column while drawing twenty independent Task-A-format 0--2 cm height fields.
# This addresses the fixed-seed single-column overfit exposed by multi-seed
# deterministic evaluation; it does not alter the final official terrain.
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG = copy.deepcopy(
    TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_TERRAIN_CFG
)
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG.terrain_generator.num_cols = 20
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG.terrain_generator.seed = 5
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG.terrain_generator.sequence_by_row = True

# Stage-2 curriculum keeps the validated flat->rough layout and independent
# columns, changing only the relief ceiling from 2 cm to 3 cm.
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE3_DIVERSE_TERRAIN_CFG = copy.deepcopy(
    TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG
)
_task_a_bridge3_rough = (
    TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE3_DIVERSE_TERRAIN_CFG
    .terrain_generator.sub_terrains["random_rough"]
)
_task_a_bridge3_rough.noise_range = (0.0, 0.031)
_task_a_bridge3_rough.noise_step = 0.005

# Exact-route stage: preserve the complete official Task-A generator and its
# random-number call order, changing only random-rough relief for curriculum.
TASK_A_EXACT_ROUTE_BRIDGE3_TERRAIN_CFG = copy.deepcopy(TASK_A_TERRAIN_CFG)
_task_a_exact_route_bridge3_rough = (
    TASK_A_EXACT_ROUTE_BRIDGE3_TERRAIN_CFG
    .terrain_generator.sub_terrains["random_rough"]
)
_task_a_exact_route_bridge3_rough.noise_range = (0.0, 0.031)
_task_a_exact_route_bridge3_rough.noise_step = 0.005
TASK_A_EXACT_ROUTE_BRIDGE3_TERRAIN_CFG.max_init_terrain_level = 0

TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_WIDE_TERRAIN_CFG = copy.deepcopy(
    TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG
)
TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_WIDE_TERRAIN_CFG.terrain_generator.num_cols = 100


TASK_A_EASY_ROUGH_ONLY_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=1,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=1,
        # Generate enough independent tiles to prevent thousands of parallel
        # environments from memorizing only one bridge and one hard surface.
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            # Random-uniform terrain ignores ``difficulty`` in Isaac Lab.
            # Keep one lower-relief bridge and one sample that exactly matches
            # Task A's random-rough height alphabet and 2 cm quantization.
            "rough_05": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.5,
                # Upper bounds are exclusive at this step size.  0.051 and
                # 0.081 therefore produce actual 5 and 8 cm relief.
                noise_range=(0.00, 0.051),
                noise_step=0.01,
                border_width=0.25,
            ),
            "rough_08": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.5,
                noise_range=(0.02, 0.10),
                noise_step=0.02,
                border_width=0.25,
            ),
        },
    ),
    max_init_terrain_level=2,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)


TASK_A_DIVERSE_FLAT_ROUGH_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=2,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=1,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
            "rough_05": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.25,
                noise_range=(0.00, 0.051),
                noise_step=0.01,
                border_width=0.25,
            ),
            "rough_task_a": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.25,
                noise_range=(0.02, 0.10),
                noise_step=0.02,
                border_width=0.25,
            ),
        },
    ),
    max_init_terrain_level=0,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)


TASK_A_SLOPE_DOWN_ONLY_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=3,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=1,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=1.0,
                slope_range=(0.39, 0.40),
                platform_width=2.5,
                border_width=0.25,
            ),
        },
    ),
    max_init_terrain_level=0,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)


TASK_A_SLOPE_REGULAR_ONLY_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=4,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=1,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "slope_regular": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=1.0,
                slope_range=(0.39, 0.40),
                platform_width=2.5,
                border_width=0.25,
            ),
        },
    ),
    max_init_terrain_level=0,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)

TASK_A_SLOPE_BIDIRECTIONAL_TERRAIN_CFG = copy.deepcopy(
    TASK_A_SLOPE_DOWN_ONLY_TERRAIN_CFG
)
_task_a_slope_down = copy.deepcopy(
    TASK_A_SLOPE_DOWN_ONLY_TERRAIN_CFG.terrain_generator.sub_terrains[
        "slope_down"
    ]
)
_task_a_slope_regular = copy.deepcopy(
    TASK_A_SLOPE_REGULAR_ONLY_TERRAIN_CFG.terrain_generator.sub_terrains[
        "slope_regular"
    ]
)
_task_a_slope_down.proportion = 0.5
_task_a_slope_regular.proportion = 0.5
TASK_A_SLOPE_BIDIRECTIONAL_TERRAIN_CFG.terrain_generator.sub_terrains = {
    "slope_down": _task_a_slope_down,
    "slope_regular": _task_a_slope_regular,
}
TASK_A_SLOPE_BIDIRECTIONAL_TERRAIN_CFG.terrain_generator.seed = 5

TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG = copy.deepcopy(
    TASK_A_SLOPE_BIDIRECTIONAL_TERRAIN_CFG
)
TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.terrain_generator.num_rows = 10
TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.terrain_generator.num_cols = 2
TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.terrain_generator.curriculum = True
for _slope_cfg in (
    TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG
    .terrain_generator.sub_terrains.values()
):
    _slope_cfg.slope_range = (0.02, 0.40)
TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.max_init_terrain_level = 0

TASK_A_SLOPE_BIDIRECTIONAL_HIGH_CURRICULUM_TERRAIN_CFG = copy.deepcopy(
    TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG
)
TASK_A_SLOPE_BIDIRECTIONAL_HIGH_CURRICULUM_TERRAIN_CFG.max_init_terrain_level = 6
TASK_A_SLOPE_BIDIRECTIONAL_HIGH_CURRICULUM_TERRAIN_CFG.terrain_generator.seed = 6


TASK_A_STAIRS_INVERTED_ONLY_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=5,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=1,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_inverted": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=1.0,
                step_height_range=(0.05, 0.20),
                step_width=0.3,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
        },
    ),
    max_init_terrain_level=0,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)


# A single Skill must cover both stair orientations used by the official
# Task-A route.  Multiple rows expose the full 5--20 cm height range instead
# of silently training only the easiest one-row difficulty.
TASK_A_STAIRS_BIDIRECTIONAL_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
        seed=6,
        size=(20.0, 20.0),
        border_width=0.0,
        num_rows=4,
        num_cols=10,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "stairs_regular": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.5,
                step_height_range=(0.05, 0.20),
                step_width=0.3,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "stairs_inverted": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.5,
                step_height_range=(0.05, 0.20),
                step_width=0.3,
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
        },
    ),
    max_init_terrain_level=3,
    collision_group=-1,
    physics_material=TASK_A_TERRAIN_CFG.physics_material,
    visual_material=TASK_A_TERRAIN_CFG.visual_material,
    debug_vis=False,
)

TASK_A_STAIRS_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_BIDIRECTIONAL_TERRAIN_CFG
)
TASK_A_STAIRS_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.terrain_generator.curriculum = True
TASK_A_STAIRS_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG.max_init_terrain_level = 1


def _stairs_direction_terrain_cfg(*, inverted: bool, seed: int) -> TerrainImporterCfg:
    stair_cfg = (
        terrain_gen.MeshInvertedPyramidStairsTerrainCfg
        if inverted
        else terrain_gen.MeshPyramidStairsTerrainCfg
    )(
        proportion=1.0,
        step_height_range=(0.05, 0.20),
        step_width=0.3,
        platform_width=3.0,
        border_width=1.0,
        holes=False,
    )
    stair_cfg.flat_patch_sampling = {
        "init_pos": FlatPatchSamplingCfg(
            num_patches=16,
            patch_radius=0.10,
            x_range=(-2.20, -1.80),
            y_range=(-0.25, 0.25),
            max_height_diff=0.01,
        )
    }
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=seed,
            size=(20.0, 20.0),
            border_width=0.0,
            num_rows=4,
            num_cols=20,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={"stairs": stair_cfg},
        ),
        max_init_terrain_level=3,
        collision_group=-1,
        physics_material=TASK_A_TERRAIN_CFG.physics_material,
        visual_material=TASK_A_TERRAIN_CFG.visual_material,
        debug_vis=False,
    )


TASK_A_STAIRS_REGULAR_CURRICULUM_TERRAIN_CFG = _stairs_direction_terrain_cfg(
    inverted=False, seed=7
)
TASK_A_STAIRS_INVERTED_CURRICULUM_TERRAIN_CFG = _stairs_direction_terrain_cfg(
    inverted=True, seed=8
)
TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_INVERTED_CURRICULUM_TERRAIN_CFG
)
TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].flat_patch_sampling["init_pos"].x_range = (1.00, 1.30)
# Keep the official Task-A 5--20 cm stair distribution.  Earlier 2 cm trials
# changed the contact regime and destabilized both frozen baselines, so that
# curriculum is intentionally retired.
TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].step_height_range = (0.05, 0.20)

# Perceptive stair curriculum adapted from successful Isaac Lab stair
# baselines: first learn a repeatable gait on 2 cm steps and promote toward
# 10 cm before exposing the official 20 cm tail.
TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_BIDIRECTIONAL_TERRAIN_CFG
)
for stair_name in ("stairs_regular", "stairs_inverted"):
    TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG.terrain_generator.sub_terrains[
        stair_name
    ].step_height_range = (0.02, 0.10)
TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs_regular"
].flat_patch_sampling = {
    "init_pos": FlatPatchSamplingCfg(
        num_patches=16,
        patch_radius=0.10,
        x_range=(-2.20, -1.80),
        y_range=(-0.25, 0.25),
        max_height_diff=0.01,
    )
}
TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs_inverted"
].flat_patch_sampling = {
    "init_pos": FlatPatchSamplingCfg(
        num_patches=16,
        patch_radius=0.10,
        x_range=(1.00, 1.30),
        y_range=(-0.25, 0.25),
        max_height_diff=0.01,
    )
}
TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG.max_init_terrain_level = 0

# Dedicated missing Skill: climb outward from an inverted-pyramid center.
# Stage zero is intentionally one centimetre; once deterministic first-step
# success is established it is promoted to 2 cm and then the official range.
TASK_A_STAIRS_INVERTED_FULLSCAN_FIRSTSTEP_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG
)
TASK_A_STAIRS_INVERTED_FULLSCAN_FIRSTSTEP_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].step_height_range = (0.01, 0.04)
TASK_A_STAIRS_INVERTED_FULLSCAN_FIRSTSTEP_TERRAIN_CFG.max_init_terrain_level = 0
TASK_A_STAIRS_INVERTED_FULLSCAN_SECONDSTEP_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG
)
TASK_A_STAIRS_INVERTED_FULLSCAN_SECONDSTEP_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].step_height_range = (0.02, 0.08)
TASK_A_STAIRS_INVERTED_FULLSCAN_SECONDSTEP_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].flat_patch_sampling["init_pos"].x_range = (1.25, 1.35)
TASK_A_STAIRS_INVERTED_FULLSCAN_SECONDSTEP_TERRAIN_CFG.max_init_terrain_level = 0
TASK_A_STAIRS_INVERTED_FULLSCAN_MIDSTEP_TERRAIN_CFG = copy.deepcopy(
    TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG
)
TASK_A_STAIRS_INVERTED_FULLSCAN_MIDSTEP_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].step_height_range = (0.015, 0.06)
TASK_A_STAIRS_INVERTED_FULLSCAN_MIDSTEP_TERRAIN_CFG.terrain_generator.sub_terrains[
    "stairs"
].flat_patch_sampling["init_pos"].x_range = (1.25, 1.35)
TASK_A_STAIRS_INVERTED_FULLSCAN_MIDSTEP_TERRAIN_CFG.max_init_terrain_level = 0




@configclass
class TANDEMTaskASceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_TERRAIN_CFG


@configclass
class TANDEMTaskARoughRow2SceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_ROUGH_ROW2_TERRAIN_CFG


@configclass
class TANDEMTaskARoughRowsSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_ROUGH_ROWS_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntrySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_BASE_V2_ROUGH_ENTRY_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntryBridge2SceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntryBridge2DiverseSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_DIVERSE_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntryBridge3DiverseSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE3_DIVERSE_TERRAIN_CFG


@configclass
class TANDEMTaskAExactRouteBridge3SceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_EXACT_ROUTE_BRIDGE3_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntryBridge2WideSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_BASE_V2_ROUGH_ENTRY_BRIDGE2_WIDE_TERRAIN_CFG


@configclass
class TANDEMTaskABaseV2RoughEntryRewardsCfg(ManiPLocoRewardsCfg):
    """Outcome-aligned reward for learning to enter rather than stop at rough."""

    world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=40.0,
        params={"speed_limit": 0.40},
    )
    rough_entry_crossed = RewTerm(
        func=mdp.task_a_rough_entry_crossed,
        weight=5.0,
        params={"boundary_x": 0.25},
    )


@configclass
class TANDEMTaskABaseV2RoughEntryLowerEnvCfg(
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg
):
    """Continue the validated 876-D B2-W PPO across the first rough edge."""

    scene: TANDEMTaskABaseV2RoughEntrySceneCfg = (
        TANDEMTaskABaseV2RoughEntrySceneCfg(num_envs=1024, env_spacing=40.0)
    )
    rewards: TANDEMTaskABaseV2RoughEntryRewardsCfg = (
        TANDEMTaskABaseV2RoughEntryRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.env_spacing = 40.0
        self.scene.terrain.max_init_terrain_level = 0
        for sensor_cfg in vars(self.scene).values():
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.events.reset_root.params["pose_range"] = {
            # Row-0 terrain origin is x=-10 m in the centered two-row mesh.
            # An offset near +9 m therefore starts about one metre before the
            # flat/rough boundary at world x=0.
            "x": (8.80, 9.20),
            "y": (-0.15, 0.15),
            "yaw": (-0.05, 0.05),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_joints.params["position_range"] = (-0.01, 0.01)
        self.commands.locomotion.heading_command = False
        self.commands.locomotion.rel_standing_envs = 0.0
        self.commands.locomotion.rel_heading_envs = 0.0
        self.commands.locomotion.ranges.lin_vel_x = (0.25, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.episode_length_s = 30.0


@configclass
class TANDEMTaskAEasyRoughOnlySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_EASY_ROUGH_ONLY_TERRAIN_CFG


@configclass
class TANDEMTaskADiverseFlatRoughSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_DIVERSE_FLAT_ROUGH_TERRAIN_CFG


@configclass
class TANDEMTaskASlopeDownOnlySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_SLOPE_DOWN_ONLY_TERRAIN_CFG


@configclass
class TANDEMTaskASlopeRegularOnlySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_SLOPE_REGULAR_ONLY_TERRAIN_CFG


@configclass
class TANDEMTaskASlopeBidirectionalSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_SLOPE_BIDIRECTIONAL_TERRAIN_CFG


@configclass
class TANDEMTaskASlopeBidirectionalCurriculumSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_SLOPE_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG


@configclass
class TANDEMTaskASlopeBidirectionalHighCurriculumSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_SLOPE_BIDIRECTIONAL_HIGH_CURRICULUM_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsInvertedOnlySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_ONLY_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsBidirectionalSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_BIDIRECTIONAL_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsBidirectionalCurriculumSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_BIDIRECTIONAL_CURRICULUM_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsRegularCurriculumSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_REGULAR_CURRICULUM_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsInvertedCurriculumSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_CURRICULUM_TERRAIN_CFG

@configclass
class TANDEMTaskAStairsInvertedAscentSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsFullScanEasySceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_FULLSCAN_EASY_TERRAIN_CFG


@configclass
class TANDEMHIMLocoSourceSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_SOURCE_TERRAIN_CFG


@configclass
class TANDEMLogicB2WRoughSceneCfg(ManipLocoSceneCfg):
    """Logic-TARS public rough terrain on the current B2-W+Piper scene."""

    terrain = LOGIC_B2W_ROUGH_TERRAIN_CFG


@configclass
class TANDEMHIMLocoInvertedStairsSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_INVERTED_STAIRS_TERRAIN_CFG


@configclass
class TANDEMHIMLocoInvertedStairsFirstRiserSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_INVERTED_STAIRS_FIRST_RISER_TERRAIN_CFG


@configclass
class TANDEMHIMLocoInvertedStairsBridgeSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_INVERTED_STAIRS_BRIDGE_TERRAIN_CFG


@configclass
class TANDEMHIMLocoInvertedStairsBridge45SceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_INVERTED_STAIRS_BRIDGE45_TERRAIN_CFG


@configclass
class TANDEMHIMLocoInvertedStairsAcceptanceSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_INVERTED_STAIRS_ACCEPTANCE_TERRAIN_CFG


@configclass
class TANDEMHIMLocoRegularStairsSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_REGULAR_STAIRS_TERRAIN_CFG


@configclass
class TANDEMHIMLocoRegularInvertedStairsSceneCfg(ManipLocoSceneCfg):
    terrain = HIMLOCO_REGULAR_INVERTED_STAIRS_TERRAIN_CFG


@configclass
class TANDEMHIMLocoSourceCurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.himloco_terrain_levels)


@configclass
class TANDEMTaskAStairsInvertedFullScanFirstStepSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_FULLSCAN_FIRSTSTEP_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_FULLSCAN_SECONDSTEP_TERRAIN_CFG


@configclass
class TANDEMTaskAStairsInvertedFullScanMidStepSceneCfg(ManipLocoSceneCfg):
    terrain = TASK_A_STAIRS_INVERTED_FULLSCAN_MIDSTEP_TERRAIN_CFG



@configclass
class TANDEMTaskAPureLegRoughRewardsCfg(ATECLocomotionRewardsCfg):
    """Straight-gait objective whose return cannot rise while standing."""

    planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2,
        weight=-20.0,
        params={"error_limit": 2.0},
    )
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-200.0)


@configclass
class TANDEMTaskADirectRoughObservationsCfg:
    """Public-style 53-D actor with a terrain-privileged rough critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_canonical_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_rough_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskADirectFeedbackObservationsCfg:
    """56-D closed-loop actor with the unchanged 88-D privileged critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_feedback_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_rough_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskADirectTerrainAwareObservationsCfg:
    """88-D deployable actor and critic with compressed height scan."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_terrain_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_rough_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskADirectFullTerrainObservationsCfg:
    """243-D actor/critic retaining the complete 17x11 height scan."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskAHIMLocoHistoryObservationsCfg:
    """342-D six-frame actor history with a 262-D privileged critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_himloco_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 6
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_himloco_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg:
    """Six 244-D frames: exact HIM proprio plus the current stair scan."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_perceptive_himloco_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 6
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_himloco_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskADirectFullTerrainRouteObservationsCfg:
    """246-D full scan plus observable cross-track and heading errors."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_route_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_route_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskAPureLegFlatBootstrapSkillEnvCfg(TANDEMPureLegSkillEnvCfg):
    """Learn an actual 12-D stepping gait before adding rough terrain."""

    rewards: TANDEMTaskAPureLegRoughRewardsCfg = (
        TANDEMTaskAPureLegRoughRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        self.commands.locomotion.resampling_time_range = (4.0, 7.0)
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 0.90
        self.commands.locomotion.minimum_linear_speed = 0.30
        self.commands.locomotion.minimum_yaw_speed = 0.0
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.30, 0.80)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.yaw_tracking.weight = 0.0
        self.rewards.command_alignment.weight = 4.0
        self.rewards.support.weight = 0.0
        self.rewards.stability.weight = -8.0
        self.episode_length_s = 20.0


@configclass
class TANDEMTaskAPureLegFlatYawRewardsCfg(TANDEMTaskAPureLegRoughRewardsCfg):
    """Pure-leg yaw objective with explicit drift and sign supervision."""

    yaw_error = RewTerm(
        func=mdp.locomotion_yaw_error_l2,
        weight=-40.0,
        params={"error_limit": 1.5},
    )
    relative_yaw_error = RewTerm(
        func=mdp.locomotion_relative_yaw_error_l2,
        weight=-10.0,
        params={"active_threshold": 0.10, "relative_error_limit": 2.0},
    )


@configclass
class TANDEMTaskAPureLegFlatYawSkillEnvCfg(
    TANDEMTaskAPureLegFlatBootstrapSkillEnvCfg
):
    """Paired-sign PPO yaw option initialized from the public ATEC gait."""

    rewards: TANDEMTaskAPureLegFlatYawRewardsCfg = (
        TANDEMTaskAPureLegFlatYawRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.resampling_time_range = (4.0, 7.0)
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 1.0
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_linear_speed = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.25
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.60, 0.60)
        self.rewards.velocity_tracking.weight = 10.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.command_alignment.weight = 0.0
        self.rewards.planar_velocity_error.weight = -30.0
        self.rewards.stability.weight = -12.0
        self.episode_length_s = 12.0


@configclass
class TANDEMTaskAPureLegRoughStraightSkillEnvCfg(TANDEMPureLegSkillEnvCfg):
    """45-D/12-D high-command gait bootstrap before B2W transfer.

    Logic-TARS trains rough straight locomotion on the legged B2 at
    0.8--1.5 m/s before expanding the actor to four wheel actions.  Locking
    the B2W wheels and training the twelve leg joints preserves that staged
    learning signal on the current asset.
    """

    scene: TANDEMTaskASceneCfg = TANDEMTaskASceneCfg(
        num_envs=512, env_spacing=20.0
    )
    rewards: TANDEMTaskAPureLegRoughRewardsCfg = (
        TANDEMTaskAPureLegRoughRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        self.scene.env_spacing = 20.0
        self.scene.terrain.max_init_terrain_level = 2
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.54)
        # Generated inverted slopes/stairs have vertically shifted cell
        # origins.  A world-z threshold resets every descending cell even for
        # an upright robot; tilt and hard-body contacts are the valid failures.
        self.terminations.low_height = None
        for sensor_cfg in vars(self.scene).values():
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.commands.locomotion.resampling_time_range = (6.0, 10.0)
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 1.0
        self.commands.locomotion.minimum_linear_speed = 0.8
        self.commands.locomotion.minimum_yaw_speed = 0.0
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.8, 1.5)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.yaw_tracking.weight = 0.0
        self.rewards.command_alignment.weight = 4.0
        self.rewards.support.weight = 0.0
        self.rewards.stability.weight = -8.0
        self.episode_length_s = 20.0


@configclass
class TANDEMTaskAPureLegRoughWheelAssistRewardsCfg(
    TANDEMTaskAPureLegRoughRewardsCfg
):
    """Route-grounded objective that rejects body-forward reversal."""

    world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=20.0,
        params={"speed_limit": 0.80},
    )
    world_heading = RewTerm(
        func=mdp.task_a_heading_reward,
        weight=4.0,
        params={"sigma": 0.35},
    )
    yaw_correction = RewTerm(
        func=mdp.task_a_yaw_correction_reward,
        weight=2.0,
        params={"scale": 0.15},
    )


@configclass
class TANDEMTaskAPureLegRouteObservationsCfg:
    """Public 45-D leg state plus periodic world-route heading error."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_pure_leg_route_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_pure_leg_route_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMTaskAPureLegRoughWheelAssistSkillEnvCfg(
    TANDEMTaskAPureLegRoughStraightSkillEnvCfg
):
    """Learned rough-terrain leg gait with bounded B2-W rolling assistance.

    A zero-velocity wheel target acts as a brake on the B2-W contact geometry
    and invalidates transfer from footed B2 policies.  The fixed 3 rad/s
    target is an engineering auxiliary controller; PPO still owns all twelve
    leg actions and must learn terrain adaptation.
    """

    rewards: TANDEMTaskAPureLegRoughWheelAssistRewardsCfg = (
        TANDEMTaskAPureLegRoughWheelAssistRewardsCfg()
    )
    observations: TANDEMTaskAPureLegRouteObservationsCfg = (
        TANDEMTaskAPureLegRouteObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_hold.velocity_target = 3.0
        self.rewards.yaw_tracking.weight = 8.0
        self.events.reset_root.params["pose_range"] = {
            "x": (-6.0, 6.0),
            "y": (-0.50, 0.50),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.20, 0.20),
        }
        self.episode_length_s = 40.0


@configclass
class TANDEMTaskAPureLegStairsWheelAssistSkillEnvCfg(
    TANDEMTaskAPureLegRoughWheelAssistSkillEnvCfg
):
    """Learn a bounded-wheel stepping Skill for both Task-A stair families."""

    scene: TANDEMTaskAStairsBidirectionalSceneCfg = (
        TANDEMTaskAStairsBidirectionalSceneCfg(num_envs=512, env_spacing=20.0)
    )
    # Preserve the accepted frozen Skill interface.  The route-augmented
    # observation is 47-D and cannot be loaded by the 45-D Skill bank actor.
    observations: ATECPureLegObservationsCfg = ATECPureLegObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_hold.velocity_target = 1.5
        self.scene.terrain.max_init_terrain_level = 3
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 1.0
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.events.reset_root.params["pose_range"] = {
            # Terrain origins are height-calibrated at the center platform.
            # Regular and inverted pyramids then expose descent and ascent,
            # respectively, along +x without spawning on a riser.
            "x": (-0.35, 0.35),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        # Surface-relative pitch is necessary on stairs; actual falls remain
        # rejected by contact/tilt termination and its large penalty.
        self.rewards.stability.weight = -3.0
        self.rewards.failed_termination.weight = -500.0
        self.episode_length_s = 30.0


@configclass
class TANDEMTaskAPureLegStairsRegularWheelAssistSkillEnvCfg(
    TANDEMTaskAPureLegStairsWheelAssistSkillEnvCfg
):
    scene: TANDEMTaskAStairsRegularCurriculumSceneCfg = (
        TANDEMTaskAStairsRegularCurriculumSceneCfg(num_envs=512, env_spacing=20.0)
    )


@configclass
class TANDEMTaskAPureLegStairsInvertedWheelAssistSkillEnvCfg(
    TANDEMTaskAPureLegStairsWheelAssistSkillEnvCfg
):
    scene: TANDEMTaskAStairsInvertedCurriculumSceneCfg = (
        TANDEMTaskAStairsInvertedCurriculumSceneCfg(num_envs=512, env_spacing=20.0)
    )


@configclass
class TANDEMTaskADirectRoughStraightSkillEnvCfg(
    TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg
):
    """53-D/16-D direct PPO hardening on early Task-A terrain levels.

    This is the public flat-to-rough-straight curriculum adapted without
    changing the accepted lower policy interface.  It deliberately excludes
    slopes and stairs at this stage; later curricula expand the terrain level
    only after the straight Skill passes a frozen checkpoint gate.
    """

    scene: TANDEMTaskASceneCfg = TANDEMTaskASceneCfg(
        num_envs=64, env_spacing=20.0
    )
    observations: TANDEMTaskADirectRoughObservationsCfg = (
        TANDEMTaskADirectRoughObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.env_spacing = 20.0
        # Stage 1: two flat rows plus the easiest random-rough row.  Expanding
        # directly through level 5 increased tilt terminations from 7.8% to
        # 23.8% in 25 iterations, so later levels require a separate gate.
        self.scene.terrain.max_init_terrain_level = 2
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.54)
        # Descending generated cells are vertically offset in world space, so
        # an absolute root-z threshold produces an immediate false fall.
        self.terminations.low_height = None
        # Full slope/stair batches exceed Isaac Lab's 64 MiB collision stack
        # and 163840-patch defaults.  Dropped contacts invalidate PPO data;
        # these capacities cover the measured 2048-env peaks with margin.
        self.sim.physx.gpu_collision_stack_size = 2**29
        self.sim.physx.gpu_max_rigid_patch_count = 2**19
        for sensor_cfg in vars(self.scene).values():
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 0.90
        self.commands.locomotion.minimum_linear_speed = 0.12
        self.commands.locomotion.minimum_yaw_speed = 0.0
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.12, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.episode_length_s = 12.0


@configclass
class TANDEMTaskADirectRoughHighCommandRewardsCfg(
    ATECDirectWheelLegOmniRewardsCfg
):
    """High-command B2W objective with no survival-at-rest loophole."""

    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-200.0)


@configclass
class TANDEMTaskADirectRoughHighCommandSkillEnvCfg(
    TANDEMTaskADirectRoughStraightSkillEnvCfg
):
    """Learn wheel-leg rough traversal before low-speed fine-tuning."""

    rewards: TANDEMTaskADirectRoughHighCommandRewardsCfg = (
        TANDEMTaskADirectRoughHighCommandRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.straight_fraction = 1.0
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.yaw_tracking.weight = 0.0
        self.rewards.command_alignment.weight = 4.0
        self.rewards.support.weight = 0.0
        self.rewards.planar_velocity_error.weight = -20.0
        self.rewards.planar_velocity_error.params = {"error_limit": 2.0}
        self.rewards.yaw_error.weight = -5.0
        self.rewards.relative_yaw_error.weight = 0.0
        self.rewards.stability.weight = -8.0


@configclass
class TANDEMTaskADirectLongHorizonRoughSkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Low-noise long-horizon hardening on Task-A flat and rough rows."""

    def __post_init__(self):
        super().__post_init__()
        # Rows 0--5 are the two flat and four random-rough route cells. A
        # 60-second episode exposes accumulated yaw/tilt drift across most of
        # a 20 m tile; the previous 12-second curriculum only covered 3--5 m.
        self.scene.terrain.max_init_terrain_level = 5
        self.episode_length_s = 60.0
        self.rewards.failed_termination.weight = -500.0
        self.rewards.stability.weight = -12.0
        self.rewards.yaw_error.weight = -8.0


@configclass
class TANDEMTaskABoundedRoughRow2RewardsCfg(
    TANDEMTaskADirectRoughHighCommandRewardsCfg
):
    """Dense objective for the exact rough cell without a standstill optimum."""

    forward_motion = RewTerm(func=mdp.task_a_forward_motion, weight=8.0)
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-500.0)


@configclass
class TANDEMTaskABoundedRoughRow2SkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Bounded PPO curriculum starting immediately before row-2 relief."""

    scene: TANDEMTaskARoughRow2SceneCfg = TANDEMTaskARoughRow2SceneCfg(
        num_envs=1024, env_spacing=20.0
    )
    rewards: TANDEMTaskABoundedRoughRow2RewardsCfg = (
        TANDEMTaskABoundedRoughRow2RewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.terrain.max_init_terrain_level = 0
        self.events.reset_root.params["pose_range"] = {
            "x": (1.40, 1.90),
            "y": (-0.15, 0.15),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.episode_length_s = 20.0
        self.rewards.action_rate.weight = -0.02
        self.rewards.stability.weight = -10.0
        self.rewards.yaw_error.weight = -8.0


@configclass
class TANDEMTaskADirectTerrainAwareLongHorizonRoughSkillEnvCfg(
    TANDEMTaskADirectLongHorizonRoughSkillEnvCfg
):
    """Long-horizon rough PPO with deployable velocity and height feedback."""

    observations: TANDEMTaskADirectTerrainAwareObservationsCfg = (
        TANDEMTaskADirectTerrainAwareObservationsCfg()
    )


@configclass
class TANDEMTaskASlopeTraversalRewardsCfg(
    TANDEMTaskADirectRoughHighCommandRewardsCfg
):
    """Slope-relative objective without a world-upright reward conflict."""

    forward_motion = RewTerm(func=mdp.task_a_forward_motion, weight=8.0)
    planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2,
        weight=-30.0,
        params={"error_limit": 2.0},
    )
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-250.0)
    wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.05,
        params={"wheel_joint_names": tuple(WHEEL_JOINTS), "speed_limit": 12.0},
    )


@configclass
class TANDEMTaskATerrainAwareStairsRewardsCfg(
    TANDEMTaskASlopeTraversalRewardsCfg
):
    """Dense progress and safety objective for the unified stair Skill."""

    world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=20.0,
        params={"speed_limit": 0.80},
    )
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-500.0)


@configclass
class TANDEMTaskAFullScanStairsRewardsCfg(
    TANDEMTaskATerrainAwareStairsRewardsCfg
):
    """Perceptive stair objective with an explicit wheel-foot swing signal."""

    feet_air_time = RewTerm(
        func=loco_mdp.feet_air_time,
        weight=0.25,
        params={
            "command_name": "locomotion",
            "threshold": 0.25,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
            ),
        },
    )


    front_wheel_body_lift = RewTerm(
        func=mdp.TaskAFrontWheelBodyLift,
        weight=2.0,
        params={"target_lift": 0.06, "completion_height_gain": 0.015},
    )
    first_step_outcome = RewTerm(
        func=mdp.TaskAFirstStepOutcome,
        weight=300.0,
        params={
            "minimum_forward_displacement": 0.20,
            "minimum_height_gain": 0.012,
            "maximum_tilt": 0.45,
        },
    )
    local_lateral_offset = RewTerm(
        func=mdp.task_a_local_lateral_offset_cost,
        weight=0.0,
        params={"half_width": 0.50},
    )


@configclass
class TANDEMTaskAFirstStepTerminationsCfg(ManiPLocoTerminationsCfg):
    first_step_success = DoneTerm(
        func=mdp.TaskAFirstStepReached,
        time_out=True,
        params={
            "minimum_forward_displacement": 0.20,
            "minimum_height_gain": 0.012,
            "maximum_tilt": 0.45,
        },
    )


@configclass
class TANDEMTaskATerrainAwareStairsSafeRewardsCfg(
    TANDEMTaskATerrainAwareStairsRewardsCfg
):
    """Traversal reward with a measured B2-W wheel-speed envelope."""

    stair_center_reached = RewTerm(
        func=mdp.task_a_stair_local_x_reached,
        weight=4.0,
        params={"boundary_x": 0.0},
    )
    stair_exit_reached = RewTerm(
        func=mdp.task_a_stair_local_x_reached,
        weight=8.0,
        params={"boundary_x": 1.5},
    )
    forward_stall = RewTerm(
        func=mdp.task_a_forward_stall_cost,
        weight=-1.0,
        params={"minimum_speed": 0.08},
    )

    wheel_teacher = RewTerm(
        func=mdp.learned_wheel_teacher_match,
        weight=0.0,
        params={
            "wheel_action_start": 12,
            "wheel_action_scale": 3.0,
            "max_wheel_speed": 3.0,
            "sigma": 1.0,
        },
    )

    wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.05,
        params={"wheel_joint_names": tuple(WHEEL_JOINTS), "speed_limit": 12.0},
    )

    stair_vertical_motion = RewTerm(
        func=mdp.task_a_stair_vertical_motion,
        weight=0.0,
        params={"boundary_x": 1.30, "exit_x": 2.10, "speed_limit": 0.35},
    )
    front_foot_lift = RewTerm(
        func=mdp.TaskAFrontFootLift,
        weight=0.0,
        params={
            "target_lift": 0.08,
            "boundary_x": 1.25,
            "exit_x": 2.05,
        },
    )
    first_riser_reached = RewTerm(
        func=mdp.TaskAFirstRiserReached,
        weight=0.0,
        params={
            "boundary_x": 1.75,
            "minimum_height_gain": 0.035,
            "maximum_tilt": 0.45,
        },
    )


@configclass
class TANDEMTaskADirectSlopeDownSkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Targeted PPO curriculum for the currently failing downhill option."""

    scene: TANDEMTaskASlopeDownOnlySceneCfg = TANDEMTaskASlopeDownOnlySceneCfg(
        num_envs=512, env_spacing=20.0
    )
    rewards: TANDEMTaskASlopeTraversalRewardsCfg = (
        TANDEMTaskASlopeTraversalRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        # Projected gravity measures world upright, not alignment with a
        # 0.4-gradient surface.  Termination still rejects actual falls.
        self.rewards.stability.weight = -2.0


@configclass
class TANDEMTaskADirectSlopeRegularSkillEnvCfg(
    TANDEMTaskADirectSlopeDownSkillEnvCfg
):
    """Targeted PPO curriculum for the opposite Task-A slope geometry."""

    scene: TANDEMTaskASlopeRegularOnlySceneCfg = (
        TANDEMTaskASlopeRegularOnlySceneCfg(num_envs=512, env_spacing=20.0)
    )


@configclass
class TANDEMTaskADirectStairsInvertedSkillEnvCfg(
    TANDEMTaskADirectSlopeDownSkillEnvCfg
):
    """Targeted PPO curriculum for Task-A inverted stair traversal."""

    scene: TANDEMTaskAStairsInvertedOnlySceneCfg = (
        TANDEMTaskAStairsInvertedOnlySceneCfg(num_envs=512, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        # This stage is the public rough/slope -> stairs continuation, now
        # with the corrected 16-D wheel penalty and a measured speed ceiling.
        self.rewards.failed_termination.weight = -1000.0
        self.rewards.stability.weight = -8.0
        self.rewards.wheel_action.weight = -0.02
        self.rewards.wheel_speed_excess.weight = -0.05
        self.episode_length_s = 30.0


@configclass
class TANDEMTaskATerrainAwareStairsBidirectionalSkillEnvCfg(
    TANDEMTaskADirectTerrainAwareLongHorizonRoughSkillEnvCfg
):
    """One 88-D PPO Skill for regular and inverted Task-A stairs."""

    scene: TANDEMTaskAStairsBidirectionalSceneCfg = (
        TANDEMTaskAStairsBidirectionalSceneCfg(num_envs=512, env_spacing=20.0)
    )
    rewards: TANDEMTaskATerrainAwareStairsRewardsCfg = (
        TANDEMTaskATerrainAwareStairsRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 3
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 1.0
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.35, 0.35),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.rewards.stability.weight = -5.0
        self.rewards.action_rate.weight = -0.02
        self.rewards.wheel_action.weight = -0.01
        self.episode_length_s = 30.0


@configclass
class TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg(
    TANDEMTaskATerrainAwareStairsBidirectionalSkillEnvCfg
):
    """Full-scan PPO gait curriculum on 2--10 cm bidirectional stairs."""

    observations: TANDEMTaskADirectFullTerrainObservationsCfg = (
        TANDEMTaskADirectFullTerrainObservationsCfg()
    )
    scene: TANDEMTaskAStairsFullScanEasySceneCfg = (
        TANDEMTaskAStairsFullScanEasySceneCfg(num_envs=512, env_spacing=20.0)
    )
    rewards: TANDEMTaskAFullScanStairsRewardsCfg = (
        TANDEMTaskAFullScanStairsRewardsCfg()
    )
    terminations: TANDEMTaskAFirstStepTerminationsCfg = (
        TANDEMTaskAFirstStepTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.rewards.failed_termination.weight = -1500.0
        self.rewards.world_x_progress.weight = 8.0
        self.rewards.stability.weight = -15.0
        self.rewards.action_rate.weight = -0.03
        # Point-foot air-time is effectively absent for rolling wheel contacts.
        # Retain the term only structurally; B2-W-specific lift and first-step
        # outcome supply the learning signal.
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.front_wheel_body_lift.weight = 0.5
        self.rewards.wheel_speed_excess.weight = -0.5
        # Bound commanded wheel velocity in physical units.  The learned
        # actor otherwise exploited unbounded Gaussian outputs and reached
        # 34.7 rad/s in deterministic first-step evaluation.
        self.actions.wheel_vel.clip = {".*": (-8.0, 8.0)}
        # Both terrain families must present an ascent.  A shared center spawn
        # made regular stairs a descent and provided no transferable climbing
        # gait for the inverted-pyramid exit.
        self.events.reset_root.func = loco_mdp.reset_root_state_uniform
        self.events.reset_root.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }


def _apply_official_b2w_direct_skill_contract(cfg) -> None:
    """Adapt a lower PPO curriculum to the official B2-W ABI.

    This intentionally leaves the observation, reward, terrain curriculum,
    PPO action semantics, and 50 Hz control loop unchanged.  Only the robot
    asset boundary and names that differ from the legacy wheel-leg model are
    replaced.
    """

    cfg.scene.robot = ATEC_B2W_PIPER_CANONICAL_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.78)
    for sensor_cfg in vars(cfg.scene).values():
        prim_path = getattr(sensor_cfg, "prim_path", None)
        if isinstance(prim_path, str):
            sensor_cfg.prim_path = prim_path.replace(
                "/Robot/base", "/Robot/base_link"
            ).replace("_foot_wheel", "_foot")
    cfg.actions.leg_pos.joint_names = list(OFFICIAL_B2W_LEG_JOINTS)
    cfg.actions.wheel_vel.joint_names = list(OFFICIAL_B2W_WHEEL_JOINTS)
    cfg.actions.arm_hold.joint_names = list(OFFICIAL_PIPER_ARM_JOINTS)
    cfg.rewards.wheel_speed_excess.params["wheel_joint_names"] = tuple(
        OFFICIAL_B2W_WHEEL_JOINTS
    )
    cfg.sim.dt = 0.005
    cfg.decimation = 4


@configclass
class TANDEMTaskAOfficialB2WFullScanStairsEasyCurriculumSkillEnvCfg(
    TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg
):
    """Legacy full-scan fallback adapted to the official B2-W boundary."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_direct_skill_contract(self)


@configclass
class TANDEMLogicB2WObservationsCfg:
    """Logic-TARS B2-W actor 53D ABI and asymmetric rough-terrain critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=loco_mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-100.0, 100.0),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=loco_mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
        )
        velocity_commands = ObsTerm(
            func=loco_mdp.generated_commands,
            params={"command_name": "locomotion"},
            clip=(-100.0, 100.0),
        )
        joint_pos = ObsTerm(
            func=loco_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(OFFICIAL_B2W_LEG_JOINTS),
                    preserve_order=True,
                )
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
        )
        joint_vel = ObsTerm(
            func=loco_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                    + list(OFFICIAL_B2W_WHEEL_JOINTS),
                    preserve_order=True,
                )
            },
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        actions = ObsTerm(func=loco_mdp.last_action, clip=(-100.0, 100.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=loco_mdp.base_lin_vel, clip=(-100.0, 100.0)
        )
        base_ang_vel = ObsTerm(
            func=loco_mdp.base_ang_vel, clip=(-100.0, 100.0)
        )
        projected_gravity = ObsTerm(
            func=loco_mdp.projected_gravity, clip=(-100.0, 100.0)
        )
        velocity_commands = ObsTerm(
            func=loco_mdp.generated_commands,
            params={"command_name": "locomotion"},
            clip=(-100.0, 100.0),
        )
        joint_pos = ObsTerm(
            func=loco_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(OFFICIAL_B2W_LEG_JOINTS),
                    preserve_order=True,
                )
            },
            clip=(-100.0, 100.0),
        )
        joint_vel = ObsTerm(
            func=loco_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                    + list(OFFICIAL_B2W_WHEEL_JOINTS),
                    preserve_order=True,
                )
            },
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        actions = ObsTerm(func=loco_mdp.last_action, clip=(-100.0, 100.0))
        height_scan = ObsTerm(
            func=loco_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMLogicB2WPerceptiveTraverseObservationsCfg:
    """Deployable 243-D actor with the unchanged Logic-TARS critic ABI.

    The actor order is canonical53 + body linear velocity3 + height scan187.
    The critic intentionally keeps ``TANDEMLogicB2WObservationsCfg.CriticCfg``:
    the existing rough checkpoint already has a 243-D critic, but its fields
    are ordered as body linear velocity3 + canonical53 + height scan187.
    Keeping the groups separate preserves both warm-start semantics exactly.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: TANDEMLogicB2WObservationsCfg.CriticCfg = (
        TANDEMLogicB2WObservationsCfg.CriticCfg()
    )


@configclass
class TANDEMLogicB2WPerceptiveTraverseRouteObservationsCfg:
    """246-D deployable actor route state with the unchanged 243-D critic.

    The appended local lateral and periodic heading errors make the existing
    corridor objective observable.  The critic ABI remains unchanged so a
    243-D Traverse checkpoint needs only a zero-column actor expansion.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_full_terrain_route_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: TANDEMLogicB2WObservationsCfg.CriticCfg = (
        TANDEMLogicB2WObservationsCfg.CriticCfg()
    )


@configclass
class TANDEMLogicB2WPerceptiveTraverseCanonicalCommandRouteObservationsCfg:
    """Route246 actor with complete negative-command frame reflection."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(
            func=(
                mdp.atec_wheel_leg_full_terrain_command_canonical_route_policy_state
            )
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: TANDEMLogicB2WObservationsCfg.CriticCfg = (
        TANDEMLogicB2WObservationsCfg.CriticCfg()
    )


@configclass
class TANDEMLogicB2WRewardsCfg(ATECDirectWheelLegOmniRewardsCfg):
    """Active reward terms copied from Logic-TARS B2-W rough omni."""

    logic_lin_vel_z = RewTerm(func=loco_mdp.lin_vel_z_l2, weight=-2.0)
    logic_ang_vel_xy = RewTerm(func=loco_mdp.ang_vel_xy_l2, weight=-0.05)
    logic_joint_torques = RewTerm(
        func=loco_mdp.joint_torques_l2,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    logic_joint_acc = RewTerm(
        func=loco_mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    logic_joint_pos_limits = RewTerm(
        func=loco_mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    logic_joint_power = RewTerm(
        func=mdp.logic_b2w_joint_power,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    logic_stand_still = RewTerm(
        func=mdp.logic_b2w_stand_still,
        weight=-2.0,
        params={
            "command_name": "locomotion",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )
    logic_joint_pos_penalty = RewTerm(
        func=mdp.logic_b2w_joint_pos_penalty,
        weight=-1.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )
    logic_joint_mirror = RewTerm(
        func=mdp.logic_b2w_joint_mirror,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [
                ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
            ],
        },
    )
    logic_action_rate = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.01)
    logic_undesired_contacts = RewTerm(
        func=loco_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["^(?!.*_foot).*"]
            ),
            "threshold": 1.0,
        },
    )
    logic_contact_forces = RewTerm(
        func=loco_mdp.contact_forces,
        weight=-1.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=[".*_foot"]
            ),
            "threshold": 100.0,
        },
    )
    logic_track_lin_vel = RewTerm(
        func=mdp.logic_b2w_track_lin_vel_xy_exp,
        weight=3.0,
        params={
            "command_name": "locomotion",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    logic_track_ang_vel = RewTerm(
        func=mdp.logic_b2w_track_ang_vel_z_exp,
        weight=1.5,
        params={
            "command_name": "locomotion",
            "std": math.sqrt(0.25),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    logic_wheel_vel = RewTerm(
        func=mdp.logic_b2w_wheel_vel_penalty,
        weight=-0.01,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=list(OFFICIAL_B2W_WHEEL_JOINTS)
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FR_foot", "FL_foot", "RR_foot", "RL_foot"],
            ),
            "command_name": "locomotion",
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )
    logic_feet_contact_without_cmd = RewTerm(
        func=mdp.logic_b2w_feet_contact_without_cmd,
        weight=0.1,
        params={
            "command_name": "locomotion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=[".*_foot"]
            ),
        },
    )
    logic_feet_height_body = RewTerm(
        func=mdp.logic_b2w_feet_height_body,
        weight=-5.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "target_height": -0.4,
            "tanh_mult": 2.0,
        },
    )
    logic_upward = RewTerm(
        func=mdp.logic_b2w_upward,
        weight=3.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TANDEMLogicB2WEventsCfg(EventCfg):
    logic_randomize_material = EventTerm(
        func=loco_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    logic_randomize_base_mass = EventTerm(
        func=loco_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    logic_randomize_other_mass = EventTerm(
        func=loco_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["^(?!.*base_link).*"]
            ),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    logic_randomize_com = EventTerm(
        func=loco_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "com_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
            },
        },
    )
    logic_external_wrench = EventTerm(
        func=loco_mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "force_range": (-30.0, 30.0),
            "torque_range": (-10.0, 10.0),
        },
    )
    logic_reset_joints = EventTerm(
        func=loco_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    logic_randomize_gains = EventTerm(
        func=loco_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
            ),
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    logic_reset_base = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.2),
                "roll": (-3.14, 3.14),
                "pitch": (-3.14, 3.14),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    logic_push = EventTerm(
        func=loco_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class TANDEMLogicB2WTerminationsCfg(ManiPLocoTerminationsCfg):
    terrain_out_of_bounds = DoneTerm(
        func=loco_mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


@configclass
class TANDEMLogicB2WCurriculumCfg:
    terrain_levels = CurrTerm(
        func=mdp.logic_b2w_terrain_levels_vel,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class TANDEMLogicB2WSafeRiserCurriculumCfg:
    last_riser_success = CurrTerm(func=mdp.logic_b2w_last_riser_success)
    last_riser_illegal_contact = CurrTerm(
        func=mdp.logic_b2w_last_riser_illegal_contact
    )
    terrain_levels = CurrTerm(func=mdp.logic_b2w_safe_riser_terrain_levels)


@configclass
class TANDEMLogicB2WRoughOmniSkillEnvCfg(
    TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg
):
    """Strict Logic-TARS B2-W rough-omni transplant before Task-A tuning."""

    actions: ATECWheelLegActionsCfg = ATECWheelLegActionsCfg()
    observations: TANDEMLogicB2WObservationsCfg = TANDEMLogicB2WObservationsCfg()
    rewards: TANDEMLogicB2WRewardsCfg = TANDEMLogicB2WRewardsCfg()
    events: TANDEMLogicB2WEventsCfg = TANDEMLogicB2WEventsCfg()
    terminations: TANDEMLogicB2WTerminationsCfg = TANDEMLogicB2WTerminationsCfg()
    curriculum: TANDEMLogicB2WCurriculumCfg = TANDEMLogicB2WCurriculumCfg()
    scene: TANDEMLogicB2WRoughSceneCfg = TANDEMLogicB2WRoughSceneCfg(
        num_envs=4096, env_spacing=2.5
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ATEC_B2W_PIPER_CANONICAL_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        # Current official USD has a different root-frame origin from the
        # Logic-TARS asset.  This previously measured spawn-height adapter is
        # the only robot-pose substitution.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.78)
        for sensor_cfg in vars(self.scene).values():
            prim_path = getattr(sensor_cfg, "prim_path", None)
            if isinstance(prim_path, str):
                sensor_cfg.prim_path = prim_path.replace(
                    "/Robot/base", "/Robot/base_link"
                ).replace("_foot_wheel", "_foot")
            # Logic-TARS' public contact sensor does not filter against a
            # ground prim.  ManipLoco's inherited filters target the removed
            # ``/World/ground/GroundPlane`` and otherwise emit unresolved
            # patterns on generated terrain.  Clear only that compatibility
            # residue; body contact collection and public rewards stay intact.
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.actions.leg_pos.joint_names = list(OFFICIAL_B2W_LEG_JOINTS)
        self.actions.wheel_vel.joint_names = list(OFFICIAL_B2W_WHEEL_JOINTS)
        self.actions.wheel_vel.scale = 5.0
        self.actions.wheel_vel.clip = None
        self.actions.arm_hold.joint_names = list(OFFICIAL_PIPER_ARM_JOINTS)

        # Remove the older TANDEM dense objective inherited only to satisfy
        # its initialization path.  The active terms above are the public
        # Logic-TARS list and weights.
        for reward_name in (
            "velocity_tracking", "yaw_tracking", "command_alignment",
            "support", "stability", "action_rate", "alive",
            "failed_termination", "planar_velocity_error", "yaw_error",
            "relative_yaw_error", "leg_action", "wheel_action",
            "standing_action",
        ):
            setattr(self.rewards, reward_name, None)

        # Disable legacy reset bookkeeping and failure gates; Logic-TARS uses
        # the event and termination list declared above.
        self.events.reset_root = None
        self.events.reset_joints = None
        self.events.init_priv = None
        self.events.reset_rewards = None
        self.terminations.bad_contact = None
        self.terminations.tilt = None
        self.terminations.low_height = None

        self.commands.locomotion = mdp.LogicModeBasedVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=False,
            mode_probs=(0.25, 0.25, 0.25, 0.20, 0.05),
            ranges=mdp.LogicModeBasedVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.2, 1.2),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-2.0, 2.0),
                heading=(0.0, 0.0),
            ),
        )
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        self.episode_length_s = 20.0
        self.tandem_logic_b2w_contract = {
            "source": "Logic-TARS/ATEC2026:b2w_omni_env_cfg.py",
            "actor_observation_dim": 53,
            "action_dim": 16,
            "control_hz": 50,
            "terrain": "IsaacLab_ROUGH_TERRAINS_CFG_5_to_23cm_stairs",
            "learned": True,
            "scripted_fsm": False,
            "accepted": False,
        }


@configclass
class TANDEMLogicB2WRightTurnRewardsCfg(TANDEMLogicB2WRewardsCfg):
    """Public Logic-TARS objective specialized only for robust right turns."""

    right_turn_wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.5,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 10.0,
        },
    )


@configclass
class TANDEMLogicB2WFlatRightTurnSkillEnvCfg(
    TANDEMLogicB2WRoughOmniSkillEnvCfg
):
    """Right-turn PPO adaptation on the exact public 53D/16D actor ABI."""

    rewards: TANDEMLogicB2WRightTurnRewardsCfg = (
        TANDEMLogicB2WRightTurnRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        # JointVelocityAction clips the actor coordinate before applying the
        # public scale=5.0.  Therefore +/-1.7 corresponds to +/-8.5 rad/s
        # wheel targets; using +/-8.5 here would be an unsafe ABI mismatch.
        self.actions.wheel_vel.clip = {".*": (-1.7, 1.7)}
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 4.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=1.0,
            straight_fraction=0.0,
            minimum_linear_speed=0.0,
            minimum_yaw_speed=0.15,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.15, -0.15),
                heading=None,
            ),
        )
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.02),
            "roll": (-0.02, 0.02),
            "pitch": (-0.02, 0.02),
            "yaw": (-0.03, 0.03),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.05, 0.05)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.rewards.logic_track_lin_vel.weight = 3.0
        self.rewards.logic_track_lin_vel.params["std"] = 0.15
        self.rewards.logic_track_ang_vel.weight = 6.0
        self.rewards.logic_track_ang_vel.params["std"] = 0.10
        self.episode_length_s = 4.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "RightTurn",
                "training_stage": "flat_right_turn_from_public_taska1399",
                "source_warm_start": "Logic-TARS TaskA traversal model_1399",
                "task_command_wz": -0.15,
                "wheel_actor_clip": 1.7,
                "wheel_action_scale": 5.0,
                "wheel_target_clip_rad_s": 8.5,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsUpAcceptanceEnvCfg(
    TANDEMLogicB2WRoughOmniSkillEnvCfg
):
    """Deterministic 5--23 cm ascent gate for the transplanted rough actor."""

    scene: TANDEMHIMLocoInvertedStairsAcceptanceSceneCfg = (
        TANDEMHIMLocoInvertedStairsAcceptanceSceneCfg(
            num_envs=4096, env_spacing=8.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(20.0, 20.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=1.0,
            minimum_linear_speed=0.40,
            minimum_yaw_speed=0.0,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.40, 0.40),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_randomize_gains",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (0.0, 0.0)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsUp",
                "evaluation_step_height_range_m": (0.05, 0.23),
                "deterministic_acceptance": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsDownAcceptanceEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Deterministic regular-stairs gate for the opposite Task-A profile.

    Task A alternates regular and inverted stair cells. This gate keeps the
    exact 53-D/16-D Logic-TARS policy, command, reset, control rate, and
    5--23 cm difficulty contract while changing only the public stair family.
    It prevents an ascent-only checkpoint from being mislabeled as the generic
    six-slot ``stairs`` Skill.
    """

    scene: TANDEMHIMLocoRegularStairsSceneCfg = (
        TANDEMHIMLocoRegularStairsSceneCfg(num_envs=4096, env_spacing=8.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsDown",
                "terrain_family": "stairs_regular",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsInvertedTaskAAcceptanceEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Task-A 5--20 cm inverted-stair ascent across all four levels."""

    scene: TANDEMTaskAStairsInvertedAscentSceneCfg = (
        TANDEMTaskAStairsInvertedAscentSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 3
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsTraversal",
                "terrain_family": "task_a_stairs_inverted",
                "evaluation_step_height_range_m": (0.05, 0.20),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsRegularTaskAAcceptanceEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Task-A 5--20 cm regular-stair descent across all four levels."""

    scene: TANDEMTaskAStairsRegularCurriculumSceneCfg = (
        TANDEMTaskAStairsRegularCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 3
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsTraversal",
                "terrain_family": "task_a_stairs_regular",
                "evaluation_step_height_range_m": (0.05, 0.20),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WSlopeInvertedAcceptanceEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Deterministic gate on the exact public inverted 0.39--0.40 slope."""

    scene: TANDEMTaskASlopeDownOnlySceneCfg = TANDEMTaskASlopeDownOnlySceneCfg(
        num_envs=4096, env_spacing=20.0
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeTraversal",
                "terrain_family": "slope_inverted",
                "evaluation_slope_range": (0.39, 0.40),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WSlopeRegularAcceptanceEnvCfg(
    TANDEMLogicB2WSlopeInvertedAcceptanceEnvCfg
):
    """Deterministic gate on the exact public regular 0.39--0.40 slope."""

    scene: TANDEMTaskASlopeRegularOnlySceneCfg = (
        TANDEMTaskASlopeRegularOnlySceneCfg(num_envs=4096, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "terrain_family": "slope_regular",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WRoughTaskAAcceptanceEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Deterministic gate on all four public Task-A random-rough rows."""

    scene: TANDEMTaskARoughRowsSceneCfg = TANDEMTaskARoughRowsSceneCfg(
        num_envs=4096, env_spacing=20.0
    )

    def __post_init__(self):
        super().__post_init__()
        # The deterministic parent intentionally pins acceptance tasks to
        # level zero.  This gate must distribute resets across all four exact
        # Task-A rough rows instead of silently testing only the first one.
        self.scene.terrain.max_init_terrain_level = 3
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "RoughForward",
                "terrain_family": "task_a_random_rough",
                "terrain_source": "official_task_a_rows_2_to_5",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsUpFullTraversalRewardsCfg(
    TANDEMLogicB2WRewardsCfg
):
    """Public stair-stage objective plus measured full-route outcomes.

    The source stage rewards forward velocity and command tracking.  Current
    64-env evidence shows that objective reaches the first riser but stalls
    before local x=2.0, so the only additions are monotonic world progress and
    one-shot terrain-height checkpoints for the missing middle and exit.
    """

    stairs_forward_velocity = RewTerm(
        func=mdp.logic_b2w_forward_velocity_reward,
        weight=12.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    stairs_velocity_error_l1 = RewTerm(
        func=mdp.logic_b2w_lin_vel_x_command_error_l1,
        weight=-25.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    stairs_failed_termination = RewTerm(
        func=loco_mdp.is_terminated, weight=-50.0
    )
    stairs_world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=8.0,
        params={"speed_limit": 0.70},
    )
    stairs_vertical_progress = RewTerm(
        func=mdp.task_a_stair_vertical_motion,
        weight=15.0,
        params={"boundary_x": 1.30, "exit_x": 3.80, "speed_limit": 0.35},
    )
    stairs_corridor = RewTerm(
        func=mdp.task_a_local_lateral_offset_cost,
        weight=-2.0,
        params={"half_width": 0.60},
    )
    stairs_first_riser = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=100.0,
        params={
            "boundary_x": 1.50,
            "minimum_terrain_gain": 0.025,
            "maximum_tilt": 0.50,
        },
    )
    stairs_mid_risers = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=250.0,
        params={
            "boundary_x": 2.10,
            "minimum_terrain_gain": 0.20,
            "maximum_tilt": 0.55,
        },
    )
    stairs_upper_risers = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=500.0,
        params={
            "boundary_x": 2.80,
            "minimum_terrain_gain": 0.35,
            "maximum_tilt": 0.60,
        },
    )
    stairs_exit = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=800.0,
        params={
            "boundary_x": 3.60,
            "minimum_terrain_gain": 0.50,
            "maximum_tilt": 0.65,
        },
    )


@configclass
class TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg(
    TANDEMLogicB2WTerminationsCfg
):
    logic_illegal_contact = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link", ".*_hip", ".*_thigh"],
            ),
            "threshold": 10.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseFirstRiserTerminationsCfg(
    TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg
):
    """End the easy curriculum only after terrain is under the chassis."""

    terrain_first_riser_success = DoneTerm(
        func=mdp.TaskATerrainRiserReachedBool,
        time_out=True,
        params={
            "boundary_x": 1.50,
            "minimum_terrain_gain": 0.008,
            "maximum_tilt": 0.50,
            "maximum_lateral_offset": 0.50,
        },
    )


@configclass
class TANDEMLogicB2WStairsUpFullTraversalSkillEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Learned 53D/16D StairsUp continuation on the source 5--23 cm gate."""

    rewards: TANDEMLogicB2WStairsUpFullTraversalRewardsCfg = (
        TANDEMLogicB2WStairsUpFullTraversalRewardsCfg()
    )
    terminations: TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg = (
        TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        command = self.commands.locomotion
        command.resampling_time_range = (30.0, 30.0)
        command.minimum_linear_speed = 0.25
        command.ranges.lin_vel_x = (0.25, 0.50)
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.03),
            "roll": (-0.04, 0.04),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.08, 0.08),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.03, 0.03),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        }
        # Exact public specialized-stage reweighting before the four explicit
        # traversal checkpoints above are added.
        self.rewards.logic_wheel_vel.weight = -0.01
        self.rewards.logic_upward.weight = 0.5
        self.rewards.logic_track_lin_vel.weight = 1.0
        self.rewards.logic_track_ang_vel.weight = 0.5
        self.rewards.logic_joint_pos_penalty.weight = -0.2
        self.rewards.logic_feet_height_body.weight = -2.0
        self.rewards.logic_feet_height_body.params["target_height"] = -0.30
        self.episode_length_s = 30.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsUp",
                "training_stage": "public_stairs_plus_full_traversal_outcomes",
                "source_warm_start": "Logic-TARS TaskA stairs model_1698",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WSlopeBidirectionalRewardsCfg(TANDEMLogicB2WRewardsCfg):
    """Exact Logic-TARS shaping plus Task-A bidirectional slope progress."""

    slope_forward_velocity = RewTerm(
        func=mdp.logic_b2w_forward_velocity_reward,
        weight=12.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    slope_velocity_error_l1 = RewTerm(
        func=mdp.logic_b2w_lin_vel_x_command_error_l1,
        weight=-25.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    slope_world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=12.0,
        params={"speed_limit": 0.70},
    )
    slope_corridor = RewTerm(
        func=mdp.task_a_local_lateral_offset_cost,
        weight=-2.0,
        params={"half_width": 0.60},
    )
    slope_failed_termination = RewTerm(
        func=loco_mdp.is_terminated, weight=-100.0
    )


@configclass
class TANDEMLogicB2WSlopeRegularPeakRiskRewardsCfg(
    TANDEMLogicB2WSlopeBidirectionalRewardsCfg
):
    """Thresholded costs for measured transient tilt and route-yaw peaks."""

    slope_tilt_excess = RewTerm(
        func=mdp.task_a_tilt_excess_l2,
        weight=-20.0,
        params={"threshold_rad": 0.50, "maximum_rad": 1.00},
    )
    slope_route_yaw_excess = RewTerm(
        func=mdp.task_a_route_yaw_excess_l2,
        weight=-5.0,
        params={
            "threshold_rad": 0.35,
            "maximum_rad": 1.00,
            "cross_track_gain": 0.08,
            "max_target_yaw": 0.30,
        },
    )


@configclass
class TANDEMLogicB2WSlopeRegularTemporalPeakRewardsCfg(
    TANDEMLogicB2WSlopeRegularPeakRiskRewardsCfg
):
    """Episode-maximum tilt risk for recurrent credit assignment."""

    slope_tilt_excess = None
    slope_tilt_peak_increment = RewTerm(
        func=mdp.TaskATiltPeakIncrementCost,
        weight=-500.0,
        params={"threshold_rad": 0.50, "maximum_rad": 1.00},
    )


@configclass
class TANDEMLogicB2WSlopeRegularTemporalImpactRewardsCfg(
    TANDEMLogicB2WSlopeRegularTemporalPeakRewardsCfg
):
    """Bounded episode-peak cost for measured destabilizing front impacts."""

    slope_tilt_peak_increment = None
    slope_front_tilt_impact_peak_increment = RewTerm(
        func=mdp.TaskAFrontTiltImpactPeakIncrementCost,
        weight=-100.0,
        params={
            "asset_name": "robot",
            "sensor_name": "contact_forces",
            "body_names": ("FL_foot", "FR_foot"),
            "downward_threshold_mps": 0.20,
            "downward_maximum_mps": 0.45,
            "force_threshold_n": 250.0,
            "force_maximum_n": 450.0,
            "tilt_threshold_rad": 0.35,
            "tilt_maximum_rad": 0.75,
        },
    )


@configclass
class TANDEMLogicB2WSlopeAttitudeRecoveryOutcomeRewardsCfg(
    TANDEMLogicB2WSlopeBidirectionalRewardsCfg
):
    """Dense geometric progress toward a recoverable option handoff state."""

    slope_attitude_recovery_progress = RewTerm(
        func=mdp.TaskAAttitudeRecoveryProgress,
        weight=5.0,
        params={
            "tilt_scale_rad": 0.35,
            "angular_speed_scale_radps": 0.80,
            "lateral_scale_m": 0.50,
            "yaw_scale_rad": 0.35,
            "angular_weight": 0.25,
            "lateral_weight": 0.15,
            "yaw_weight": 0.15,
            "maximum_rate": 3.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseRewardsCfg(
    TANDEMLogicB2WSlopeBidirectionalRewardsCfg
):
    """Terrain-label-free forward objective shared by every Task-A surface.

    The inherited terms reward measured forward velocity, command tracking,
    world-x progress, corridor retention, posture, contact safety and smooth
    actuation.  No terrain ID, row ID, scripted phase or terrain-specific
    checkpoint is exposed to the policy or reward.
    """

    pass


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseRewardsCfg
):
    """Route-observable forward objective without scripted steering."""

    route_heading = RewTerm(
        func=mdp.task_a_heading_reward,
        weight=4.0,
        params={"sigma": 0.35},
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoveryRewardsCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRouteRewardsCfg
):
    """Signed closed-loop recovery without a steering adapter or terrain ID."""

    route_heading = RewTerm(
        func=mdp.task_a_heading_reward,
        weight=2.0,
        params={
            "sigma": 0.25,
            "cross_track_gain": 0.35,
            "max_target_yaw": 0.30,
        },
    )
    route_recovery_progress = RewTerm(
        func=mdp.TaskARouteRecoveryProgress,
        weight=2.0,
        params={
            "lateral_scale": 0.50,
            "heading_scale": 0.25,
            "cross_track_gain": 0.35,
            "max_target_yaw": 0.30,
            "maximum_rate": 3.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseRewardsCfg
):
    """Moving-yaw tracking and measured wheel safety for one learned actor."""

    mixed_command_yaw_error = RewTerm(
        func=mdp.locomotion_yaw_error_l2,
        weight=-10.0,
        params={"error_limit": 0.50},
    )
    mixed_command_wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.10,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 10.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeRewardsCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandRewardsCfg
):
    """Command-space wheel barrier added to the measured-speed safety term."""

    wheel_command_excess = RewTerm(
        func=mdp.wheel_command_excess_normalized_l2,
        weight=-2.0,
        params={"raw_action_limit": 2.0},
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafeRewardsCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandRewardsCfg
):
    """Dense wheel-coordinate cost for output-row-only PPO adaptation."""

    wheel_coordinate_dense = RewTerm(
        func=mdp.wheel_coordinate_l2,
        weight=-0.01,
    )


@configclass
class TANDEMLogicB2WUnifiedTurnAcquisitionRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseRewardsCfg
):
    """Learn bilateral yaw while directly suppressing pure-turn translation."""

    turn_planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2,
        weight=-40.0,
    )
    turn_yaw_tracking = RewTerm(
        func=mdp.locomotion_yaw_tracking,
        weight=10.0,
    )
    turn_yaw_error = RewTerm(
        func=mdp.locomotion_yaw_error_l2,
        weight=-5.0,
    )
    turn_wheel_action = RewTerm(
        func=mdp.wheel_coordinate_l2,
        weight=-0.003,
    )


@configclass
class TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg(
    TANDEMLogicB2WUnifiedTurnAcquisitionRewardsCfg
):
    """Preserve yaw authority while applying a direct small-drift gradient."""

    turn_planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2,
        weight=-20.0,
    )
    turn_linear_drift_l1 = RewTerm(
        func=mdp.yaw_only_linear_drift_l1,
        weight=-15.0,
        params={"active_threshold": 0.04, "error_limit": 0.80},
    )
    turn_wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.02,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 12.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTurnPeakSafeRewardsCfg(
    TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg
):
    """Give reset-contact wheel-speed peaks a material safety gradient."""

    turn_wheel_speed_excess = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.5,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 10.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTurnHoldRewardsCfg(
    TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg
):
    """Learn zero-command braking without scripted sign retention."""

    turn_hold_base_velocity_l1 = RewTerm(
        func=mdp.stationary_base_velocity_l1,
        weight=-15.0,
        params={"command_threshold": 0.04, "velocity_limit": 0.80},
    )
    turn_hold_action = RewTerm(
        func=mdp.locomotion_standing_action_l2,
        weight=-0.02,
    )


@configclass
class TANDEMLogicB2WUnifiedHoldRewardsCfg(
    TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg
):
    """Recovery-and-hold objective for a separate learned HRL Skill."""

    hold_base_velocity_l1 = RewTerm(
        func=mdp.stationary_base_velocity_l1,
        weight=-25.0,
        params={"command_threshold": 0.04, "velocity_limit": 0.80},
    )
    hold_action = RewTerm(
        func=mdp.locomotion_standing_action_l2,
        weight=-0.02,
    )


@configclass
class TANDEMLogicB2WUnifiedHoldLateralRecoveryRewardsCfg(
    TANDEMLogicB2WUnifiedHoldRewardsCfg
):
    """Suppress the measured zero-command lateral recovery oscillation."""

    hold_lateral_velocity_l1 = RewTerm(
        func=mdp.stationary_lateral_velocity_l1,
        weight=-20.0,
        params={"command_threshold": 0.04, "velocity_limit": 0.80},
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseFirstRiserRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseRewardsCfg
):
    """Measured first-riser learning signal for the same Traverse actor."""

    stair_vertical_motion = RewTerm(
        func=mdp.task_a_stair_vertical_motion,
        weight=15.0,
        params={"boundary_x": 1.25, "exit_x": 2.20, "speed_limit": 0.35},
    )
    front_wheel_body_lift = RewTerm(
        func=mdp.TaskAFrontWheelBodyLift,
        weight=1.0,
        params={"target_lift": 0.06, "completion_height_gain": 0.015},
    )
    terrain_first_riser = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=300.0,
        params={
            "boundary_x": 1.50,
            "minimum_terrain_gain": 0.008,
            "maximum_tilt": 0.50,
        },
    )
    forward_stall = RewTerm(
        func=mdp.task_a_forward_stall_cost,
        weight=-2.0,
        params={"minimum_speed": 0.08},
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseFirstRiserRewardsCfg
):
    """Physical chassis-lift objective for official-height risers."""

    front_wheel_body_lift = None
    chassis_lift_ahead = None


@configclass
class TANDEMLogicB2WUnifiedTraverseLiftShapedRiserRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserRewardsCfg
):
    """Geometry-gated lift shaping for the measured 14--15 cm failure edge."""

    visible_tall_riser_front_lift = RewTerm(
        func=mdp.TaskAFrontWheelLiftForVisibleRiser,
        weight=3.0,
        params={
            "target_lift": 0.45,
            "minimum_ahead_rise": 0.13,
            "completion_height_gain": 0.04,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTraversePostLiftStabilityRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseLiftShapedRiserRewardsCfg
):
    """Geometry-gated route stabilization after mounting a visible riser."""

    post_lift_route_stability = RewTerm(
        func=mdp.TaskAPostLiftRouteStabilityCost,
        weight=-4.0,
        params={
            "minimum_ahead_rise": 0.13,
            "activation_height_gain": 0.04,
            "lateral_scale": 0.50,
            "yaw_scale": 0.35,
            "cross_track_gain": 0.0,
            "maximum_target_yaw": 0.35,
            "maximum_cost": 8.0,
        },
    )


@configclass
class TANDEMLogicB2WUnifiedTraversePostLiftCrossTrackRewardsCfg(
    TANDEMLogicB2WUnifiedTraverseLiftShapedRiserRewardsCfg
):
    """Post-lift centerline recovery with a bounded cross-track heading."""

    post_lift_route_stability = RewTerm(
        func=mdp.TaskAPostLiftRouteStabilityCost,
        weight=-4.0,
        params={
            "minimum_ahead_rise": 0.13,
            "activation_height_gain": 0.04,
            "lateral_scale": 0.50,
            "yaw_scale": 0.35,
            "cross_track_gain": 0.30,
            "maximum_target_yaw": 0.35,
            "maximum_cost": 8.0,
        },
    )


@configclass
class TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg(
    TANDEMLogicB2WStairsUpAcceptanceEnvCfg
):
    """Learn one PPO Skill across both exact public Task-A slope families."""

    scene: TANDEMTaskASlopeBidirectionalSceneCfg = (
        TANDEMTaskASlopeBidirectionalSceneCfg(num_envs=4096, env_spacing=20.0)
    )
    rewards: TANDEMLogicB2WSlopeBidirectionalRewardsCfg = (
        TANDEMLogicB2WSlopeBidirectionalRewardsCfg()
    )
    terminations: TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg = (
        TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        command = self.commands.locomotion
        command.resampling_time_range = (30.0, 30.0)
        command.minimum_linear_speed = 0.25
        command.ranges.lin_vel_x = (0.25, 0.50)
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.03),
            "roll": (-0.04, 0.04),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.08, 0.08),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.05, 0.05)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.rewards.logic_wheel_vel.weight = -0.01
        # The public general B2-W locomotion recipe uses 3.0 here.  The 0.5
        # stairs-stage override preserved traversal but left rare 0.8--1.0 rad
        # pitch excursions on the regular 0.39--0.40 slope.  Restore the
        # public stability weight for this slope-only fine-tuning stage.
        self.rewards.logic_upward.weight = 3.0
        self.rewards.logic_track_lin_vel.weight = 1.0
        self.rewards.logic_track_ang_vel.weight = 0.5
        self.rewards.logic_joint_pos_penalty.weight = -0.2
        self.rewards.logic_feet_height_body.weight = -2.0
        self.rewards.logic_feet_height_body.params["target_height"] = -0.30
        self.episode_length_s = 30.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeTraversal",
                "training_stage": "exact_task_a_bidirectional_slope",
                "evaluation_slope_range": (0.39, 0.40),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlope243SkillEnvCfg(
    TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg
):
    """Slope-only Skill under the common 243/243/16 official contract."""

    observations: TANDEMLogicB2WPerceptiveTraverseObservationsCfg = (
        TANDEMLogicB2WPerceptiveTraverseObservationsCfg()
    )
    actions: ATECCanonicalWheelLegOfficialActionsCfg = (
        ATECCanonicalWheelLegOfficialActionsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeTraversalUnified243",
                "training_stage": "slope_only_common_243_contract_migration",
                "actor_observation_dim": 243,
                "critic_observation_dim": 243,
                "action_dim": 16,
                "control_hz": 50,
                "source_actor_dim": 53,
                "source_migration": "copy_first53_zero_height_feedback190",
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243SkillEnvCfg(
    TANDEMLogicB2WUnifiedSlope243SkillEnvCfg
):
    """Regular-slope recovery Skill under the common 243/243/16 contract."""

    scene: TANDEMTaskASlopeRegularOnlySceneCfg = (
        TANDEMTaskASlopeRegularOnlySceneCfg(num_envs=4096, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeRegularTraversalUnified243",
                "training_stage": "regular_slope_perturbation_tilt_yaw_recovery",
                "training_slope_range": (0.39, 0.40),
                "source_actor_dim": 53,
                "source_migration": "copy_first53_zero_height_feedback190",
                "terrain_family_count": 1,
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskSkillEnvCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243SkillEnvCfg
):
    """Height-feedback recovery for transient mid-slope and crest peaks."""

    rewards: TANDEMLogicB2WSlopeRegularPeakRiskRewardsCfg = (
        TANDEMLogicB2WSlopeRegularPeakRiskRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "regular_slope_thresholded_peak_risk_recovery",
                "tilt_excess_threshold_rad": 0.50,
                "route_yaw_excess_threshold_rad": 0.35,
                "source_checkpoint_stage": "height_residual_model10",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakSkillEnvCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskSkillEnvCfg
):
    """Regular-slope recurrent recovery trained against episode tilt peaks."""

    rewards: TANDEMLogicB2WSlopeRegularTemporalPeakRewardsCfg = (
        TANDEMLogicB2WSlopeRegularTemporalPeakRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "regular_slope_temporal_peak_increment_recovery",
                "tilt_peak_threshold_rad": 0.50,
                "tilt_peak_increment_weight": -500.0,
                "source_checkpoint_stage": "temporal_residual_model9",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactSkillEnvCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakSkillEnvCfg
):
    """Short recurrent PPO branch for left-right symmetric front impacts."""

    rewards: TANDEMLogicB2WSlopeRegularTemporalImpactRewardsCfg = (
        TANDEMLogicB2WSlopeRegularTemporalImpactRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "regular_slope_temporal_tilt_impact_recovery",
                "tilt_peak_increment_weight": 0.0,
                "front_tilt_impact_peak_increment_weight": -100.0,
                "front_impact_body_names": ("FL_foot", "FR_foot"),
                "front_impact_downward_velocity_mps": (0.20, 0.45),
                "front_impact_force_n": (250.0, 450.0),
                "front_impact_tilt_rad": (0.35, 0.75),
                "source_checkpoint_stage": "temporal_peak_model0",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoverySkillEnvCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243SkillEnvCfg
):
    """Separate PPO Skill for symmetric attitude-state recovery on slopes."""

    def __post_init__(self):
        super().__post_init__()
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.25, 0.25),
            "z": (0.0, 0.03),
            "roll": (-0.12, 0.12),
            "pitch": (-0.12, 0.12),
            "yaw": (-0.12, 0.12),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            "x": (-0.08, 0.08),
            "y": (-0.08, 0.08),
            "z": (-0.08, 0.08),
            "roll": (-0.40, 0.40),
            "pitch": (-0.40, 0.40),
            "yaw": (-0.20, 0.20),
        }
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeAttitudeRecoveryUnified243",
                "training_stage": "regular_slope_symmetric_attitude_reset_recovery",
                "source_checkpoint_stage": "temporal_peak_model0",
                "pose_roll_pitch_range_rad": (-0.12, 0.12),
                "angular_velocity_roll_pitch_range_rad_s": (-0.40, 0.40),
                "reward_change_from_base_regular_slope": False,
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomeSkillEnvCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoverySkillEnvCfg
):
    """Independent recovery option with no scripted handoff or termination."""

    rewards: TANDEMLogicB2WSlopeAttitudeRecoveryOutcomeRewardsCfg = (
        TANDEMLogicB2WSlopeAttitudeRecoveryOutcomeRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "SlopeRecoveryOutcomeUnified243",
                "training_stage": "regular_slope_recovery_potential_progress",
                "attitude_recovery_progress_weight": 5.0,
                "fixed_recovery_duration": False,
                "learned_upper_termination_required": True,
                "reward_change_from_base_regular_slope": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WSlopeBidirectionalCurriculumSkillEnvCfg(
    TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg
):
    """Public-style terrain-level curriculum from 0.02 to 0.40 slope."""

    scene: TANDEMTaskASlopeBidirectionalCurriculumSceneCfg = (
        TANDEMTaskASlopeBidirectionalCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels = (
            TANDEMLogicB2WCurriculumCfg().terrain_levels
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "task_a_bidirectional_slope_curriculum",
                "training_slope_range": (0.02, 0.40),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WSlopeBidirectionalHighCurriculumSkillEnvCfg(
    TANDEMLogicB2WSlopeBidirectionalCurriculumSkillEnvCfg
):
    """Stage two starts across levels 0--6 and promotes to level 9."""

    scene: TANDEMTaskASlopeBidirectionalHighCurriculumSceneCfg = (
        TANDEMTaskASlopeBidirectionalHighCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        # StairsUpAcceptance intentionally forces level zero. Restore the
        # stage-two slope curriculum only after the complete parent chain.
        self.scene.terrain.max_init_terrain_level = 6
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "task_a_bidirectional_slope_high_curriculum",
                "initial_terrain_levels": (0, 6),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WRoughTaskASkillEnvCfg(
    TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg
):
    """Fine-tune the public 53D/16D actor on all four Task-A rough rows."""

    scene: TANDEMTaskARoughRowsSceneCfg = TANDEMTaskARoughRowsSceneCfg(
        num_envs=4096, env_spacing=20.0
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 3
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "RoughForward",
                "training_stage": "exact_task_a_rough_rows_2_to_5",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseTaskASkillEnvCfg(
    TANDEMLogicB2WRoughOmniSkillEnvCfg
):
    """One perceptive PPO Traverse Skill for all Task-A forward surfaces.

    This is not a wrapper over Forward/Rough/Slope/Stairs actors.  One actor
    observes measured proprioception and the full local height scan, then
    directly produces the complete 16-D leg-wheel action.  Training resets
    span the 15 official Task-A route rows, but neither a terrain label nor a
    scripted terrain-dependent switch enters the observation or action path.
    """

    scene: TANDEMTaskASceneCfg = TANDEMTaskASceneCfg(
        num_envs=4096, env_spacing=20.0
    )
    observations: TANDEMLogicB2WPerceptiveTraverseObservationsCfg = (
        TANDEMLogicB2WPerceptiveTraverseObservationsCfg()
    )
    rewards: TANDEMLogicB2WUnifiedTraverseRewardsCfg = (
        TANDEMLogicB2WUnifiedTraverseRewardsCfg()
    )
    terminations: TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg = (
        TANDEMLogicB2WStairsUpFullTraversalTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # Sample all route rows from the beginning.  A sequential terrain
        # curriculum would confound difficulty with terrain family; uniform
        # resets let the same learned actor see every surface without labels.
        self.scene.terrain.max_init_terrain_level = 14
        self.curriculum.terrain_levels = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(30.0, 30.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=1.0,
            minimum_linear_speed=0.25,
            minimum_yaw_speed=0.0,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.25, 0.50),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (0.80, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.03),
            "roll": (-0.04, 0.04),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.08, 0.08),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.05, 0.05)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.rewards.logic_wheel_vel.weight = -0.01
        self.rewards.logic_upward.weight = 3.0
        self.rewards.logic_track_lin_vel.weight = 1.0
        self.rewards.logic_track_ang_vel.weight = 0.5
        self.rewards.logic_joint_pos_penalty.weight = -0.2
        self.rewards.logic_feet_height_body.weight = -2.0
        self.rewards.logic_feet_height_body.params["target_height"] = -0.30
        self.episode_length_s = 30.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "Traverse",
                "training_stage": "task_a_all_surfaces_perceptive",
                "actor_observation_dim": 243,
                "actor_observation_order": (
                    "canonical53",
                    "body_linear_velocity3",
                    "height_scan17x11",
                ),
                "critic_observation_dim": 243,
                "action_dim": 16,
                "action_ownership": "legs12+wheels4",
                "arm_action_owned": False,
                "terrain_rows": tuple(range(15)),
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseTaskASkillEnvCfg
):
    """Straight locomotion acquisition on official flat, rough, and slope rows.

    This is a learned Skill, not a terrain selector.  Every environment uses
    the same 243-D observation, 16-D action, reward terms, and policy.  Rows
    0--9 are sampled only as a bounded curriculum for the capability that the
    final upper PPO may select; no terrain ID enters policy inference.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 9
        self.curriculum.terrain_levels = None
        # Establish the nominal capability before any robustness homotopy.
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_randomize_gains",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        # Reuse the already measured corridor and yaw objectives; no new lift,
        # terrain-label, success, or physics term is introduced.
        self.rewards.slope_corridor.weight = -10.0
        self.rewards.slope_corridor.params["half_width"] = 0.50
        self.rewards.logic_track_ang_vel.weight = 1.5
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurface",
                "training_stage": "official_task_a_rows0to9_nominal_corridor",
                "terrain_rows": tuple(range(10)),
                "terrain_label_observation": False,
                "terrain_label_reward": False,
                "scripted_fsm": False,
                "corridor_half_width_m": 0.50,
                "corridor_reward_weight": -10.0,
                "yaw_tracking_weight": 1.5,
                "domain_randomization": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceSkillEnvCfg
):
    """Route-observable ForwardSurface PPO acquisition under one policy."""

    observations: TANDEMLogicB2WPerceptiveTraverseRouteObservationsCfg = (
        TANDEMLogicB2WPerceptiveTraverseRouteObservationsCfg()
    )
    rewards: TANDEMLogicB2WUnifiedForwardSurfaceRouteRewardsCfg = (
        TANDEMLogicB2WUnifiedForwardSurfaceRouteRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceRoute",
                "training_stage": "official_task_a_rows0to9_route246_nominal",
                "actor_observation_dim": 246,
                "actor_observation_order": (
                    "canonical53",
                    "body_linear_velocity3",
                    "height_scan17x11",
                    "normalized_local_lateral_offset1",
                    "sin_route_yaw_error1",
                    "cos_route_yaw_error_minus_one1",
                ),
                "critic_observation_dim": 243,
                "route_heading_reward_weight": 4.0,
                "route_heading_reward_sigma": 0.35,
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoverySkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg
):
    """Bounded bilateral acquisition for learned route-error recovery."""

    rewards: TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoveryRewardsCfg = (
        TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoveryRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (0.80, 1.20),
            "y": (-0.60, 0.60),
            "z": (0.0, 0.03),
            "roll": (-0.04, 0.04),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.25, 0.25),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.10, 0.10),
            "z": (-0.05, 0.05),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.10, 0.10),
        }
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceRouteRecovery",
                "training_stage": (
                    "official_task_a_rows0to9_route246_bilateral_recovery"
                ),
                "route_reset_lateral_m": (-0.60, 0.60),
                "route_reset_yaw_rad": (-0.25, 0.25),
                "route_recovery_potential_weight": 2.0,
                "route_recovery_cross_track_gain": 0.35,
                "route_recovery_max_target_yaw_rad": 0.30,
                "terrain_label_observation": False,
                "terrain_label_reward": False,
                "scripted_fsm": False,
                "scripted_steering": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteCanonicalCommandProbeSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRouteSkillEnvCfg
):
    """ABI probe for a learned moving-yaw curriculum; not an accepted Skill."""

    actions: ATECCanonicalWheelLegOfficialActionsCfg = (
        ATECCanonicalWheelLegOfficialActionsCfg()
    )
    observations: (
        TANDEMLogicB2WPerceptiveTraverseCanonicalCommandRouteObservationsCfg
    ) = TANDEMLogicB2WPerceptiveTraverseCanonicalCommandRouteObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceRouteCanonicalCommandProbe",
                "training_stage": "none_read_only_abi_probe",
                "actor_observation_dim": 246,
                "critic_observation_dim": 243,
                "action_dim": 16,
                "negative_yaw_observation_reflection": (
                    "canonical53+body_vy+height_scan+route_lateral+route_yaw"
                ),
                "negative_yaw_action_reflection": "legs12+wheels4",
                "wheel_action_scale": 5.0,
                "zero_command_regression_required": True,
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRouteCanonicalCommandProbeSkillEnvCfg
):
    """Paired small-yaw moving-command PPO with straight replay."""

    rewards: TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandRewardsCfg = (
        TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(2.0, 4.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=0.50,
            minimum_linear_speed=0.35,
            minimum_yaw_speed=0.05,
            paired_yaw_signs=True,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.35, 0.45),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.12, 0.12),
                heading=None,
            ),
        )
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (0.80, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.03),
            "roll": (-0.04, 0.04),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.08, 0.08),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.05, 0.05)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.rewards.slope_corridor.weight = -2.0
        self.rewards.slope_corridor.params["half_width"] = 0.60
        self.rewards.logic_track_ang_vel.weight = 2.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceCanonicalMixedCommand",
                "training_stage": "rows0to9_paired_small_yaw_with_straight_replay",
                "command_resampling_s": (2.0, 4.0),
                "straight_fraction": 0.50,
                "moving_arc_fraction": 0.50,
                "command_vx_mps": (0.35, 0.45),
                "command_wz_radps": (-0.12, 0.12),
                "minimum_abs_arc_wz_radps": 0.05,
                "paired_yaw_signs": True,
                "wheel_speed_soft_limit_radps": 10.0,
                "wheel_speed_gate_radps": 12.0,
                "route_adapter": False,
                "terrain_label_observation": False,
                "terrain_label_reward": False,
                "scripted_fsm": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandSkillEnvCfg
):
    """Balanced arc PPO with an auditable straight replay partition."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.partitioned_straight_arc = True
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceCanonicalAnchoredCommand",
                "training_stage": "arc_ppo_with_frozen_source_anchor_on_straight_partition",
                "command_partition_modulus": 4,
                "straight_partition_remainders": (0, 1),
                "arc_partition_remainders": (2, 3),
                "ppo_partition_remainders": (0, 1, 2, 3),
                "anchor_partition_remainders": (0, 1),
                "frozen_source_policy_anchor": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandSkillEnvCfg
):
    """Leg-retentive PPO with a learned command-space wheel safety barrier."""

    rewards: TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeRewardsCfg = (
        TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceCanonicalLegAnchoredWheelSafe",
                "training_stage": "leg_only_source_anchor_with_learned_wheel_command_barrier",
                "anchor_action_indices": tuple(range(12)),
                "unanchored_learned_wheel_action_indices": (12, 13, 14, 15),
                "wheel_raw_action_soft_limit": 2.0,
                "wheel_processed_command_soft_limit_radps": 10.0,
                "wheel_command_barrier_weight": -2.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkillEnvCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandSkillEnvCfg
):
    """Exact frozen leg actor with learned wheel output rows and dense cost."""

    rewards: TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafeRewardsCfg = (
        TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafeRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "ForwardSurfaceWheelOutputOnlyDenseSafe",
                "training_stage": "frozen_actor_trunk_and_leg_rows_wheel_output_only_ppo",
                "actor_trainable_action_indices": (12, 13, 14, 15),
                "actor_frozen_action_indices": tuple(range(12)),
                "wheel_coordinate_dense_weight": -0.01,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseTaskASkillEnvCfg
):
    """Flat 243-D PPO acquisition stage for drift-bounded bilateral turns."""

    actions: ATECCanonicalWheelLegActionsCfg = ATECCanonicalWheelLegActionsCfg()
    rewards: TANDEMLogicB2WUnifiedTurnAcquisitionRewardsCfg = (
        TANDEMLogicB2WUnifiedTurnAcquisitionRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.env_spacing = 4.0
        if hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None
        if hasattr(self.curriculum, "last_riser_success"):
            self.curriculum.last_riser_success = None
        if hasattr(self.curriculum, "last_riser_illegal_contact"):
            self.curriculum.last_riser_illegal_contact = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 6.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=1.0,
            straight_fraction=0.0,
            minimum_linear_speed=0.0,
            minimum_yaw_speed=0.25,
            paired_yaw_signs=True,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.50, 0.50),
                heading=None,
            ),
        )
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.15, 0.15),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.10, 0.10)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events.logic_external_wrench = None
        self.events.logic_push = None
        self.rewards.logic_wheel_vel.weight = -0.03
        self.rewards.logic_track_lin_vel.weight = 2.0
        self.rewards.logic_track_ang_vel.weight = 2.0
        self.rewards.slope_forward_velocity = None
        self.rewards.slope_velocity_error_l1 = None
        self.rewards.slope_world_x_progress = None
        self.rewards.slope_corridor = None
        self.episode_length_s = 6.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "Turn",
                "training_stage": "flat_canonical_bilateral_acquisition",
                "actor_observation_dim": 243,
                "critic_observation_dim": 243,
                "action_dim": 16,
                "action_reflection": "canonical_negative_yaw",
                "command_yaw_range_rad_s": (-0.50, 0.50),
                "minimum_abs_yaw_rad_s": 0.25,
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionSkillEnvCfg
):
    """Second Turn acquisition stage targeting measured arc drift and peaks."""

    rewards: TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg = (
        TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "flat_canonical_bilateral_drift_l1",
                "source_gate": "model19_seed42_1of32",
                "target_failure": (
                    "pure_yaw_body_linear_velocity_arc_displacement"
                ),
                "wheel_speed_gate_rad_s": 12.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTurnPeakSafeSkillEnvCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg
):
    """Target the measured reset-transient wheel-speed tail without physics edits."""

    rewards: TANDEMLogicB2WUnifiedTurnPeakSafeRewardsCfg = (
        TANDEMLogicB2WUnifiedTurnPeakSafeRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "flat_canonical_bilateral_peak_safe",
                "source_gate": "turn_drift_l1_final14_multiseed_84of96_with_hold",
                "target_failure": "reset_transient_measured_wheel_speed_above_12_rad_s",
                "wheel_speed_soft_envelope_rad_s": 10.0,
                "wheel_speed_gate_rad_s": 12.0,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTurnHoldSkillEnvCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg
):
    """Mixed-command PPO stage for learned bilateral turn-to-hold transitions."""

    rewards: TANDEMLogicB2WUnifiedTurnHoldRewardsCfg = (
        TANDEMLogicB2WUnifiedTurnHoldRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(1.5, 2.5),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.35,
            yaw_only_fraction=0.65,
            straight_fraction=0.0,
            minimum_linear_speed=0.0,
            minimum_yaw_speed=0.25,
            paired_yaw_signs=True,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.50, 0.50),
                heading=None,
            ),
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "mixed_bilateral_turn_hold",
                "stationary_fraction": 0.35,
                "command_resampling_seconds": (1.5, 2.5),
                "target_failure": "turn_to_zero_command_residual_yaw",
                "scripted_sign_retention": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedHoldSkillEnvCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg
):
    """Learned 243-D Hold option from randomized residual base velocity."""

    rewards: TANDEMLogicB2WUnifiedHoldRewardsCfg = (
        TANDEMLogicB2WUnifiedHoldRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 6.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=1.0,
            yaw_only_fraction=0.0,
            straight_fraction=0.0,
            minimum_linear_speed=0.0,
            minimum_yaw_speed=0.0,
            paired_yaw_signs=False,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.15, 0.15),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            "x": (-0.15, 0.15),
            "y": (-0.15, 0.15),
            "z": (-0.05, 0.05),
            "roll": (-0.25, 0.25),
            "pitch": (-0.25, 0.25),
            "yaw": (-0.25, 0.25),
        }
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "Hold",
                "training_stage": "zero_command_velocity_recovery",
                "initial_planar_velocity_range_m_s": (-0.15, 0.15),
                "initial_angular_velocity_range_rad_s": (-0.25, 0.25),
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedHoldTransitionRecoverySkillEnvCfg(
    TANDEMLogicB2WUnifiedHoldSkillEnvCfg
):
    """Cover the measured yaw-rate state entering Hold after a learned Turn."""

    def __post_init__(self):
        super().__post_init__()
        self.events.logic_reset_base.params["velocity_range"] = {
            "x": (-0.20, 0.20),
            "y": (-0.20, 0.20),
            "z": (-0.05, 0.05),
            "roll": (-0.30, 0.30),
            "pitch": (-0.30, 0.30),
            "yaw": (-0.50, 0.50),
        }
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "zero_command_turn_transition_recovery",
                "source_gate": "hold19_turn_hold_multiseed_91of96",
                "initial_planar_velocity_range_m_s": (-0.20, 0.20),
                "initial_roll_pitch_velocity_range_rad_s": (-0.30, 0.30),
                "initial_yaw_velocity_range_rad_s": (-0.50, 0.50),
                "target_failure": "post_turn_stop_displacement_and_residual_yaw",
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedHoldLateralRecoverySkillEnvCfg(
    TANDEMLogicB2WUnifiedHoldTransitionRecoverySkillEnvCfg
):
    """Target the broad-reset Hold gate's measured lateral oscillation tail."""

    rewards: TANDEMLogicB2WUnifiedHoldLateralRecoveryRewardsCfg = (
        TANDEMLogicB2WUnifiedHoldLateralRecoveryRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "zero_command_lateral_recovery",
                "source_gate": "hold_transition_recovery14_broadreset_75of96",
                "target_failure": "mean_absolute_lateral_velocity_80of96",
                "lateral_velocity_l1_weight": -20.0,
                "physics_unchanged": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedHoldForwardBrakingSkillEnvCfg(
    TANDEMLogicB2WUnifiedHoldLateralRecoverySkillEnvCfg
):
    """Learn zero-command braking from the measured Forward transition speed."""

    def __post_init__(self):
        super().__post_init__()
        self.events.logic_reset_base.params["velocity_range"]["x"] = (0.45, 0.70)
        self.events.logic_reset_base.params["velocity_range"]["y"] = (-0.10, 0.10)
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "HoldForwardBraking",
                "training_stage": "zero_command_forward_transition_braking",
                "source_gate": "cross14_to_hold_lateral14_seed42_27of32",
                "measured_forward_entry_mean_vx_range_m_s": (0.5243, 0.6675),
                "initial_forward_velocity_range_m_s": (0.45, 0.70),
                "initial_lateral_velocity_range_m_s": (-0.10, 0.10),
                "target_failure": "stop_latency_above_1s_or_final_speed_above_0p05",
                "physics_unchanged": True,
                "success_gate_unchanged": True,
                "scripted_fsm": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseInvertedFirstRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseTaskASkillEnvCfg
):
    """Easy 1--4 cm inverted-riser stage for the same unified actor.

    This is a training curriculum, not a deployable terrain-specific option.
    Its output checkpoint must return to the all-surface consolidation task
    before it can replace any entry in the frozen Skill Bank.
    """

    scene: TANDEMTaskAStairsInvertedFullScanFirstStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanFirstStepSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )
    rewards: TANDEMLogicB2WUnifiedTraverseFirstRiserRewardsCfg = (
        TANDEMLogicB2WUnifiedTraverseFirstRiserRewardsCfg()
    )
    terminations: TANDEMLogicB2WUnifiedTraverseFirstRiserTerminationsCfg = (
        TANDEMLogicB2WUnifiedTraverseFirstRiserTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.events.logic_reset_base.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.02),
            "roll": (-0.03, 0.03),
            "pitch": (-0.03, 0.03),
            "yaw": (-0.06, 0.06),
        }
        # In the all-surface run this term dominated return while inverted
        # stair progress remained near 0.3 m.  Keep posture credit, but prevent
        # standing upright from outweighing the measured riser outcome.
        self.rewards.logic_upward.weight = 1.0
        self.episode_length_s = 12.0
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "inverted_first_riser_1_to_4cm",
                "training_only_curriculum": True,
                "success_measure": "terrain_height_under_chassis",
                "source_checkpoint_required": "unified_traverse_model125",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseInvertedSecondRiserCurriculumSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseInvertedFirstRiserSkillEnvCfg
):
    """Promote the same Traverse actor through 2, 4, 6 and 8 cm risers.

    Terrain level is a training curriculum state only.  It is not part of the
    actor observation and does not select a controller or checkpoint.
    """

    scene: TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum = TANDEMLogicB2WSafeRiserCurriculumCfg()
        self.events.logic_reset_base.params["pose_range"]["x"] = (1.25, 1.35)
        self.rewards.terrain_first_riser.params.update(
            {"boundary_x": 1.55, "minimum_terrain_gain": 0.016}
        )
        if self.rewards.front_wheel_body_lift is not None:
            self.rewards.front_wheel_body_lift.params.update(
                {"target_lift": 0.08, "completion_height_gain": 0.025}
            )
        self.terminations.terrain_first_riser_success.params.update(
            {"boundary_x": 1.55, "minimum_terrain_gain": 0.016}
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "inverted_riser_curriculum_2_to_8cm",
                "training_step_height_range_m": (0.02, 0.08),
                "initial_terrain_levels": (0, 0),
                "maximum_terrain_level": 3,
                "terrain_level_observation": False,
                "source_checkpoint_required": "first_riser_curriculum_checkpoint",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseInvertedSecondRiserCurriculumSkillEnvCfg
):
    """Promote the unified actor through the official 5--20 cm risers."""

    scene: TANDEMTaskAStairsInvertedAscentSceneCfg = (
        TANDEMTaskAStairsInvertedAscentSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )
    rewards: TANDEMLogicB2WUnifiedTraverseOfficialRiserRewardsCfg = (
        TANDEMLogicB2WUnifiedTraverseOfficialRiserRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.events.logic_reset_base.params["pose_range"]["x"] = (1.10, 1.20)
        self.rewards.terrain_first_riser.params.update(
            {
                "boundary_x": 1.50,
                "minimum_terrain_gain": 0.040,
                "minimum_root_height_gain": 0.020,
                "minimum_root_to_terrain_gain_ratio": 0.50,
            }
        )
        # A successful but collision-prone crossing must not dominate PPO.
        # The prior 300:-100 outcome ratio produced more success and more
        # illegal contact simultaneously; make failure larger than success
        # and strengthen the dense non-foot-contact warning.
        self.rewards.slope_failed_termination.weight = -500.0
        self.rewards.logic_undesired_contacts.weight = -5.0
        self.terminations.terrain_first_riser_success.params.update(
            {
                "boundary_x": 1.50,
                "minimum_terrain_gain": 0.040,
                "minimum_root_height_gain": 0.020,
                "minimum_root_to_terrain_gain_ratio": 0.50,
            }
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_inverted_riser_curriculum_5_to_20cm",
                "training_step_height_range_m": (0.05, 0.20),
                "initial_terrain_levels": (0, 0),
                "maximum_terrain_level": 3,
                "terrain_level_observation": False,
                "source_checkpoint_required": "validated_2_to_8cm_checkpoint",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserAcquisitionSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg
):
    """Acquire physical stair lift on nominal official dynamics before DR."""

    def __post_init__(self):
        super().__post_init__()
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_randomize_gains",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        self.events.logic_reset_base.params["pose_range"].update(
            {
                "x": (1.10, 1.20),
                "y": (-0.10, 0.10),
                "z": (0.0, 0.01),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.03, 0.03),
            }
        )
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.02, 0.02)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_riser_physical_acquisition_nominal_dynamics",
                "domain_randomization": False,
                "must_restore_domain_randomization_before_acceptance": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserUniformAcquisitionSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserAcquisitionSkillEnvCfg
):
    """Nominal-dynamics acquisition with every official riser height in-batch."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_riser_physical_acquisition_uniform_levels",
                "terrain_sampling": "fixed_uniform_official_levels_0_to_3",
                "reference_basis": "public_b2w_stair_specialist_fixed_height_mixture",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserUniformRobustnessSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg
):
    """Full-DR robustness stage with all official riser heights in each batch."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_riser_full_dr_uniform_levels",
                "terrain_sampling": "fixed_uniform_official_levels_0_to_3",
                "domain_randomization": True,
                "source_checkpoint_required": "nominal_dynamics_acquisition_candidate",
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserGainStage1SkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg
):
    """First DR homotopy stage: 20 percent of the official gain deviation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        # Official ATEC uses (0.5, 2.0).  Move 20% from nominal=1 toward
        # each official endpoint instead of exposing an acquisition policy to
        # the full distribution in one PPO update.
        self.events.logic_randomize_gains.params.update(
            {
                "stiffness_distribution_params": (0.9, 1.2),
                "damping_distribution_params": (0.9, 1.2),
            }
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_riser_gain_dr_homotopy_stage1",
                "terrain_sampling": "fixed_uniform_official_levels_0_to_3",
                "active_dr_events": ("logic_randomize_gains",),
                "gain_scale_range": (0.9, 1.2),
                "official_target_gain_scale_range": (0.5, 2.0),
                "official_deviation_fraction": 0.20,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserGainMixedSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialInvertedRiserCurriculumSkillEnvCfg
):
    """On-policy rehearsal: half nominal and half Stage-1 gain DR envs."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        self.events.logic_randomize_gains.func = mdp.TANDEMPartitionedActuatorGains
        self.events.logic_randomize_gains.params.update(
            {
                "stiffness_distribution_params": (0.9, 1.2),
                "damping_distribution_params": (0.9, 1.2),
                "partition_modulus": 2,
                "randomized_remainders": (1,),
            }
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_riser_gain_dr_mixed_nominal_rehearsal",
                "terrain_sampling": "fixed_uniform_official_levels_0_to_3",
                "nominal_env_partition": "env_id_mod_2_equals_0",
                "randomized_env_partition": "env_id_mod_2_equals_1",
                "nominal_fraction": 0.5,
                "gain_scale_range": (0.9, 1.2),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialHardRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserAcquisitionSkillEnvCfg
):
    """Nominal 14--20 cm tail curriculum derived from physical-gate failures."""

    def __post_init__(self):
        super().__post_init__()
        terrain_generator = self.scene.terrain.terrain_generator
        terrain_generator.curriculum = False
        terrain_generator.sub_terrains["stairs"].step_height_range = (0.14, 0.20)
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_nominal_hard_riser_tail_14_to_20cm",
                "terrain_sampling": "fixed_uniform_levels_0_to_3",
                "training_step_height_range_m": (0.14, 0.20),
                "evidence_basis": "model10 failures cluster at 0.158_to_0.171m",
                "domain_randomization": False,
                "terrain_level_observation": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseProgressiveRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserAcquisitionSkillEnvCfg
):
    """Correct row-ordered 8/12/16/20 cm physical-success curriculum."""

    def __post_init__(self):
        super().__post_init__()
        terrain_generator = self.scene.terrain.terrain_generator
        terrain_generator.curriculum = True
        terrain_generator.sub_terrains["stairs"].step_height_range = (0.08, 0.20)
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum = TANDEMLogicB2WSafeRiserCurriculumCfg()
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_progressive_riser_8_12_16_20cm",
                "terrain_sampling": "row_ordered_curriculum",
                "training_step_height_range_m": (0.08, 0.20),
                "initial_terrain_levels": (0, 0),
                "maximum_terrain_level": 3,
                "promotion": "one_clean_physical_success",
                "demotion": "every_non_success",
                "domain_randomization": False,
                "terrain_level_observation": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseStreakProgressiveRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseProgressiveRiserSkillEnvCfg
):
    """Row-ordered riser curriculum requiring repeated clean successes."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels = CurrTerm(
            func=mdp.logic_b2w_streak_safe_riser_terrain_levels,
            params={"required_clean_successes": 3},
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": (
                    "official_streak_progressive_riser_8_12_16_20cm"
                ),
                "promotion": "three_consecutive_clean_physical_successes",
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseStreakRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseStreakProgressiveRiserSkillEnvCfg
):
    """Dense 13-row 8--20 cm curriculum with one-centimetre bands."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 13
        self.scene.terrain.max_init_terrain_level = 2
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_dense_streak_riser_8_to_20cm",
                "terrain_sampling": "13_row_ordered_curriculum",
                "nominal_height_increment_m": 0.01,
                "initial_terrain_levels": (0, 2),
                "maximum_terrain_level": 12,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseSafeRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseProgressiveRiserSkillEnvCfg
):
    """Dense 13-row curriculum with symmetric one-step promotion/demotion."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 13
        self.scene.terrain.max_init_terrain_level = 4
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_dense_safe_riser_8_to_20cm",
                "terrain_sampling": "13_row_ordered_curriculum",
                "nominal_height_increment_m": 0.01,
                "initial_terrain_levels": (0, 4),
                "maximum_terrain_level": 12,
                "promotion": "one_clean_physical_success",
                "demotion": "every_non_success",
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTerrainTurnRecoverySkillEnvCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalDriftL1SkillEnvCfg
):
    """Learn bilateral yaw recovery on valid flat patches of riser terrain.

    This is a PPO acquisition task for the measured failure of the flat Turn
    actor under stair contact.  Terrain rows are sampled by the environment
    but are never exposed to the actor and never select a controller.
    """

    actions: ATECCanonicalWheelLegActionsCfg = ATECCanonicalWheelLegActionsCfg()
    scene: TANDEMTaskAStairsInvertedAscentSceneCfg = (
        TANDEMTaskAStairsInvertedAscentSceneCfg(num_envs=4096, env_spacing=20.0)
    )
    rewards: TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg = (
        TANDEMLogicB2WUnifiedTurnDriftL1RewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # The flat Turn parent intentionally replaces terrain with a plane.
        # Restore an isolated copy of the official riser scene after all Turn
        # reward/action setup has completed, so no shared global config mutates.
        self.scene.terrain = copy.deepcopy(
            TASK_A_STAIRS_INVERTED_ASCENT_TERRAIN_CFG
        )
        self.scene.env_spacing = 20.0
        terrain_generator = self.scene.terrain.terrain_generator
        terrain_generator.curriculum = False
        terrain_generator.num_rows = 13
        terrain_generator.sub_terrains["stairs"].step_height_range = (0.08, 0.20)
        self.scene.terrain.max_init_terrain_level = 6
        self.curriculum.terrain_levels = None
        if hasattr(self.curriculum, "last_riser_success"):
            self.curriculum.last_riser_success = None
        if hasattr(self.curriculum, "last_riser_illegal_contact"):
            self.curriculum.last_riser_illegal_contact = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 6.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=1.0,
            straight_fraction=0.0,
            minimum_linear_speed=0.0,
            minimum_yaw_speed=0.25,
            paired_yaw_signs=True,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.50, 0.50),
                heading=None,
            ),
        )
        self.events.logic_reset_base.func = loco_mdp.reset_root_state_from_terrain
        self.events.logic_reset_base.params["pose_range"] = {
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.15, 0.15),
        }
        self.events.logic_reset_base.params["velocity_range"] = {
            axis: (-0.10, 0.10)
            for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        for event_name in (
            "logic_randomize_material",
            "logic_randomize_base_mass",
            "logic_randomize_other_mass",
            "logic_randomize_com",
            "logic_external_wrench",
            "logic_randomize_gains",
            "logic_push",
        ):
            setattr(self.events, event_name, None)
        for reward_name in (
            "slope_forward_velocity",
            "slope_velocity_error_l1",
            "slope_world_x_progress",
            "slope_corridor",
        ):
            if hasattr(self.rewards, reward_name):
                setattr(self.rewards, reward_name, None)
        if hasattr(self.terminations, "terrain_first_riser_success"):
            self.terminations.terrain_first_riser_success = None
        self.rewards.logic_wheel_vel.weight = -0.03
        self.rewards.logic_track_lin_vel.weight = 2.0
        self.rewards.logic_track_ang_vel.weight = 2.0
        self.episode_length_s = 6.0
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "TerrainTurnRecovery",
                "training_stage": "riser_flat_patch_bilateral_turn_acquisition",
                "source_gate": "cross14_plus_flat_turn14_oracle_40of260",
                "target_failure": "stair_contact_turn_illegal_contact",
                "actor_observation_dim": 243,
                "critic_observation_dim": 243,
                "action_dim": 16,
                "action_reflection": "canonical_negative_yaw",
                "terrain_reset": "isaaclab_valid_flat_patch_sampling",
                "terrain_levels_sampled": (0, 6),
                "terrain_label_observation": False,
                "scripted_fsm": False,
                "physics_unchanged": True,
                "domain_randomization": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseAnchoredTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDenseSafeRiserSkillEnvCfg
):
    """Dense curriculum initialized through the candidate's verified 14 cm row."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 6
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_dense_anchored_tail_8_to_20cm",
                "initial_terrain_levels": (0, 6),
                "source_gate_basis": "dense_rows_0_to_6_have_measured_success",
                "retention": "frozen_source_policy_kl",
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseLiftShapedTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDenseSafeRiserSkillEnvCfg
):
    """Dense tail curriculum with geometry-gated front-wheel lift shaping."""

    rewards: TANDEMLogicB2WUnifiedTraverseLiftShapedRiserRewardsCfg = (
        TANDEMLogicB2WUnifiedTraverseLiftShapedRiserRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 6
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_dense_lift_shaped_tail_8_to_20cm",
                "initial_terrain_levels": (0, 6),
                "shaping_signal": "scanner_gated_front_wheel_relative_lift",
                "terrain_label_reward": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseLiftCorridorTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDenseLiftShapedTailRiserSkillEnvCfg
):
    """Lift-shaped tail stage with the physical success corridor reinforced."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.slope_corridor.weight = -10.0
        self.rewards.slope_corridor.params["half_width"] = 0.50
        self.rewards.logic_track_ang_vel.weight = 1.5
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": "official_dense_lift_corridor_tail_8_to_20cm",
                "corridor_half_width_m": 0.50,
                "corridor_reward_weight": -10.0,
                "yaw_tracking_weight": 1.5,
                "success_gate_unchanged": True,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDensePostLiftStabilityTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDenseLiftShapedTailRiserSkillEnvCfg
):
    """Dense tail stage targeting post-mount centerline and yaw recovery."""

    rewards: TANDEMLogicB2WUnifiedTraversePostLiftStabilityRewardsCfg = (
        TANDEMLogicB2WUnifiedTraversePostLiftStabilityRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 6
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": (
                    "official_dense_post_lift_stability_tail_8_to_20cm"
                ),
                "initial_terrain_levels": (0, 6),
                "stability_signal": (
                    "scanner_gated_post_lift_local_centerline_and_yaw"
                ),
                "terrain_label_reward": False,
                "success_gate_unchanged": True,
                "physics_unchanged": True,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDensePostLiftCrossTrackTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDenseLiftShapedTailRiserSkillEnvCfg
):
    """Dense tail stage steering post-mount drift back toward centerline."""

    rewards: TANDEMLogicB2WUnifiedTraversePostLiftCrossTrackRewardsCfg = (
        TANDEMLogicB2WUnifiedTraversePostLiftCrossTrackRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 6
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": (
                    "official_dense_post_lift_cross_track_tail_8_to_20cm"
                ),
                "initial_terrain_levels": (0, 6),
                "stability_signal": (
                    "scanner_gated_post_lift_bounded_cross_track_heading"
                ),
                "cross_track_gain_rad_per_m": 0.30,
                "maximum_target_yaw_rad": 0.35,
                "terrain_label_reward": False,
                "success_gate_unchanged": True,
                "physics_unchanged": True,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDenseRouteCommandTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDensePostLiftCrossTrackTailRiserSkillEnvCfg
):
    """Dense riser probe with continuous route-error velocity commands."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.RouteTrackingSkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(30.0, 30.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=1.0,
            minimum_linear_speed=0.25,
            minimum_yaw_speed=0.0,
            paired_yaw_signs=False,
            route_lateral_gain=0.35,
            route_heading_gain=0.80,
            maximum_yaw_rate=0.60,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.25, 0.50),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": (
                    "official_dense_continuous_route_command_probe_8_to_20cm"
                ),
                "command_adapter": "continuous_route_error_to_yaw_rate",
                "route_lateral_gain_radps_per_m": 0.35,
                "route_heading_gain_per_s": 0.80,
                "maximum_yaw_rate_radps": 0.60,
                "terrain_label_command": False,
                "scripted_phase_switch": False,
                "policy_observation_dim_unchanged": 243,
                "policy_action_dim_unchanged": 16,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseProgressiveRouteCommandRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseProgressiveRiserSkillEnvCfg
):
    """Four-row physical gate with the identical continuous route adapter."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.RouteTrackingSkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(30.0, 30.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=1.0,
            minimum_linear_speed=0.25,
            minimum_yaw_speed=0.0,
            paired_yaw_signs=False,
            route_lateral_gain=0.35,
            route_heading_gain=0.80,
            maximum_yaw_rate=0.60,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.25, 0.50),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.tandem_logic_b2w_contract.update(
            {
                "evaluation_gate": "fixed_8_12_16_20cm_route_command",
                "command_adapter": "continuous_route_error_to_yaw_rate",
                "route_lateral_gain_radps_per_m": 0.35,
                "route_heading_gain_per_s": 0.80,
                "maximum_yaw_rate_radps": 0.60,
                "terrain_label_command": False,
                "scripted_phase_switch": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WUnifiedTraverseDensePostLiftRouteCommandTailRiserSkillEnvCfg(
    TANDEMLogicB2WUnifiedTraverseDensePostLiftCrossTrackTailRiserSkillEnvCfg
):
    """Frozen-policy probe for conservative post-lift route commands."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion = mdp.PostLiftRouteTrackingSkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(30.0, 30.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.0,
            yaw_only_fraction=0.0,
            straight_fraction=1.0,
            minimum_linear_speed=0.25,
            minimum_yaw_speed=0.0,
            paired_yaw_signs=False,
            minimum_ahead_rise=0.13,
            activation_height_gain=0.04,
            route_lateral_gain=0.15,
            route_heading_gain=0.40,
            maximum_yaw_rate=0.18,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.25, 0.50),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.tandem_logic_b2w_contract.update(
            {
                "training_stage": (
                    "official_dense_post_lift_route_command_probe_8_to_20cm"
                ),
                "command_adapter": (
                    "geometry_gated_post_lift_route_error_to_yaw_rate"
                ),
                "route_lateral_gain_radps_per_m": 0.15,
                "route_heading_gain_per_s": 0.40,
                "maximum_yaw_rate_radps": 0.18,
                "terrain_label_command": False,
                "policy_observation_dim_unchanged": 243,
                "policy_action_dim_unchanged": 16,
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsBidirectionalTaskASkillEnvCfg(
    TANDEMLogicB2WSlopeBidirectionalSkillEnvCfg
):
    """One PPO Skill over both public Task-A stair profiles and all levels."""

    scene: TANDEMTaskAStairsBidirectionalCurriculumSceneCfg = (
        TANDEMTaskAStairsBidirectionalCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 1
        self.curriculum.terrain_levels = (
            TANDEMLogicB2WCurriculumCfg().terrain_levels
        )
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsTraversal",
                "training_stage": "task_a_stairs_bidirectional_curriculum",
                "training_step_height_range_m": (0.05, 0.20),
                "initial_terrain_levels": (0, 1),
                "accepted": False,
            }
        )


@configclass
class TANDEMLogicB2WStairsDownTaskASkillEnvCfg(
    TANDEMLogicB2WStairsBidirectionalTaskASkillEnvCfg
):
    """Target only the missing Task-A regular-stair descent distribution.

    This keeps the complete Logic-TARS 53-D observation, 16-D action, reward,
    PPO, command, actuator and control-frequency contract.  The sole training
    specialization is the public Task-A regular-stair terrain family; the
    resulting actor remains a learned PPO Skill, not a scripted descent.
    """

    scene: TANDEMTaskAStairsRegularCurriculumSceneCfg = (
        TANDEMTaskAStairsRegularCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 1
        self.curriculum.terrain_levels = (
            TANDEMLogicB2WCurriculumCfg().terrain_levels
        )
        self.tandem_logic_b2w_contract.update(
            {
                "skill": "StairsDown",
                "training_stage": "task_a_regular_stairs_descent_from_full_task_a",
                "terrain_family": "task_a_stairs_regular",
                "source_warm_start": "canonicalized Logic-TARS full Task-A PPO",
                "training_step_height_range_m": (0.05, 0.20),
                "initial_terrain_levels": (0, 1),
                "accepted": False,
            }
        )


@configclass
class TANDEMTaskAHIMLocoSourceRewardsCfg(TANDEMTaskAFullScanStairsRewardsCfg):
    """Active HIMLoco-for-Go2W reward contract, adapted only by B2-W names."""

    tracking_lin_vel = RewTerm(
        func=mdp.himloco_tracking_lin_vel_exp,
        weight=1.5,
        params={"command_name": "locomotion", "tracking_sigma": 0.25},
    )
    tracking_ang_vel = RewTerm(
        func=mdp.himloco_tracking_ang_vel_exp,
        weight=0.75,
        params={"command_name": "locomotion", "tracking_sigma": 0.25},
    )
    lin_vel_z = RewTerm(func=loco_mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy = RewTerm(func=loco_mdp.ang_vel_xy_l2, weight=-0.05)
    orientation = RewTerm(func=loco_mdp.flat_orientation_l2, weight=-0.5)
    base_height = RewTerm(
        func=loco_mdp.base_height_l2,
        weight=-10.0,
        params={
            "target_height": 0.4,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    hip_default = RewTerm(
        func=mdp.himloco_hip_default_l2,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "FR_hip_joint", "FL_hip_joint",
                    "RR_hip_joint", "RL_hip_joint",
                ],
            )
        },
    )
    stand_still = RewTerm(
        func=mdp.himloco_leg_deviation_by_command_l1,
        weight=-0.5,
        params={
            "command_name": "locomotion",
            "moving": False,
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
            ),
        },
    )
    collision = RewTerm(
        func=mdp.himloco_collision_count,
        weight=-1.0,
        params={
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link", ".*_thigh", ".*_calf"],
            ),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.himloco_feet_stumble,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FR_foot", "FL_foot", "RR_foot", "RL_foot"],
            )
        },
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    torques = RewTerm(
        func=loco_mdp.joint_torques_l2,
        weight=-5.0e-4,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
            )
        },
    )
    dof_vel = RewTerm(
        func=loco_mdp.joint_vel_l2,
        weight=-1.0e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
            )
        },
    )
    dof_acc = RewTerm(
        func=loco_mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
            )
        },
    )
    run_still = RewTerm(
        func=mdp.himloco_leg_deviation_by_command_l1,
        weight=-0.05,
        params={
            "command_name": "locomotion",
            "moving": True,
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
            ),
        },
    )


@configclass
class TANDEMTaskAHIMLocoStairsUpRewardsCfg(TANDEMTaskAHIMLocoSourceRewardsCfg):
    """Source rewards plus PIE-style physical ascent outcomes.

    These terms expose progress, front-foot clearance, and first-riser success
    to PPO.  They do not prescribe an action sequence or switch a controller.
    """

    stairs_up_world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=8.0,
        params={"speed_limit": 0.60},
    )
    stairs_up_vertical_motion = RewTerm(
        func=mdp.task_a_stair_vertical_motion,
        weight=15.0,
        params={"boundary_x": 1.20, "exit_x": 2.80, "speed_limit": 0.35},
    )
    stairs_up_front_foot_lift = RewTerm(
        func=mdp.TaskAFrontFootLift,
        weight=0.25,
        params={"target_lift": 0.08, "boundary_x": 1.15, "exit_x": 2.80},
    )
    stairs_up_feet_height_body = RewTerm(
        func=mdp.task_a_feet_height_body,
        weight=-5.0,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
            ),
            "target_height": -0.4,
            "tanh_mult": 2.0,
            "boundary_x": 1.10,
            "exit_x": 3.60,
        },
    )
    stairs_up_first_riser = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=100.0,
        params={
            "boundary_x": 1.50,
            "minimum_terrain_gain": 0.025,
            "maximum_tilt": 0.50,
        },
    )
    stairs_up_mid_risers = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=200.0,
        params={
            "boundary_x": 2.40,
            "minimum_terrain_gain": 0.09,
            "maximum_tilt": 0.55,
        },
    )
    stairs_up_near_exit = RewTerm(
        func=mdp.TaskATerrainRiserReached,
        weight=400.0,
        params={
            "boundary_x": 3.50,
            "minimum_terrain_gain": 0.18,
            "maximum_tilt": 0.60,
        },
    )
    stairs_up_wheel_speed_guard = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.20,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 12.0,
        },
    )


@configclass
class TANDEMTaskAHIMLocoStairsDownRewardsCfg(TANDEMTaskAHIMLocoSourceRewardsCfg):
    """Source rewards plus controlled forward/downward progress for descent."""

    stairs_down_world_x_progress = RewTerm(
        func=mdp.task_a_world_x_progress,
        weight=6.0,
        params={"speed_limit": 0.40},
    )
    stairs_down_vertical_motion = RewTerm(
        func=mdp.task_a_stair_vertical_motion,
        weight=-8.0,
        params={"boundary_x": 0.70, "exit_x": 2.50, "speed_limit": 0.25},
    )
    stairs_down_wheel_speed_guard = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.10,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 10.0,
        },
    )
    stairs_down_option_completion = RewTerm(
        func=mdp.task_a_stair_local_x_reached,
        weight=8.0,
        params={"boundary_x": 3.0},
    )


@configclass
class TANDEMTaskAHIMLocoSourceTerminationsCfg:
    """HIMLoco termination contract: timeout or base-link contact only."""

    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    bad_contact = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["base_link"]
            ),
        },
    )
    # Retain these names because an older parent adapter clears low_height.
    tilt = None
    low_height = None
    first_step_success = None


@configclass
class TANDEMTaskAHIMLocoStairsDownOptionTerminationsCfg(
    TANDEMTaskAHIMLocoSourceTerminationsCfg
):
    """End the learned option when its local downhill segment is complete."""

    reached = DoneTerm(
        func=mdp.task_a_stair_local_x_reached_bool,
        time_out=True,
        params={"boundary_x": 3.0},
    )


@configclass
class TANDEMTaskAOfficialB2WHIMLocoStairsSkillEnvCfg(
    TANDEMTaskAOfficialB2WFullScanStairsEasyCurriculumSkillEnvCfg
):
    """HIMLoco observation contract on the official Task-A stair curriculum."""

    observations: TANDEMTaskAHIMLocoHistoryObservationsCfg = (
        TANDEMTaskAHIMLocoHistoryObservationsCfg()
    )
    rewards: TANDEMTaskAHIMLocoSourceRewardsCfg = (
        TANDEMTaskAHIMLocoSourceRewardsCfg()
    )
    terminations: TANDEMTaskAHIMLocoSourceTerminationsCfg = (
        TANDEMTaskAHIMLocoSourceTerminationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # Parent classes provide the Task-A scene/action adapters.  Remove all
        # their legacy shaping after those adapters finish so this task trains
        # on the source HIMLoco reward list only.
        for reward_name in (
            "velocity_tracking",
            "yaw_tracking",
            "command_alignment",
            "support",
            "stability",
            "alive",
            "failed_termination",
            "planar_velocity_error",
            "yaw_error",
            "relative_yaw_error",
            "leg_action",
            "wheel_action",
            "standing_action",
            "forward_motion",
            "wheel_speed_excess",
            "world_x_progress",
            "feet_air_time",
            "front_wheel_body_lift",
            "first_step_outcome",
            "local_lateral_offset",
        ):
            setattr(self.rewards, reward_name, None)
        # ManipLoco's legacy post-init rewrites several common reward names.
        # Reassert the upstream contract after every parent adapter has run;
        # otherwise same-named stale terms silently change the objective.
        source_weights = {
            "tracking_lin_vel": 1.5,
            "tracking_ang_vel": 0.75,
            "lin_vel_z": -1.0,
            "ang_vel_xy": -0.05,
            "orientation": -0.5,
            "base_height": -10.0,
            "hip_default": -0.5,
            "stand_still": -0.5,
            "collision": -1.0,
            "feet_stumble": -0.1,
            "action_rate": -0.01,
            "torques": -5.0e-4,
            "dof_vel": -1.0e-7,
            "dof_acc": -1.0e-7,
            "run_still": -0.05,
        }
        fresh_source_rewards = TANDEMTaskAHIMLocoSourceRewardsCfg()
        for reward_name, weight in source_weights.items():
            reward = copy.deepcopy(getattr(fresh_source_rewards, reward_name))
            if reward is None:
                raise RuntimeError(
                    f"HIMLoco source reward {reward_name!r} was removed by a parent adapter"
                )
            reward.weight = weight
            setattr(self.rewards, reward_name, reward)
        # The source clips the summed reward at zero.  The RSL wrapper applies
        # this after RewardManager aggregation so individual term semantics stay exact.
        self.tandem_only_positive_rewards = True
        self.tandem_himloco_source_noise = True
        # Exact upstream policy-coordinate action scale. The B2-W warm-start
        # adapter below intentionally overrides this with its accepted flat
        # checkpoint ABI; keeping the two contracts separate avoids a silent
        # half/double wheel-speed graft.
        self.actions.leg_pos.scale = {".*": 0.25}
        self.actions.wheel_vel.scale = 2.5


@configclass
class TANDEMTaskAOfficialB2WHIMLocoStairsTransferSkillEnvCfg(
    TANDEMTaskAOfficialB2WHIMLocoStairsSkillEnvCfg
):
    """Explicit B2-W+Piper load-normalized warm-start environment."""

    def __post_init__(self):
        super().__post_init__()
        # Exact source coefficient measured -0.444 torque cost against only
        # +0.030 combined tracking credit. Go2W does not carry Piper, so keep
        # the penalty non-zero but normalize it at the observed load scale.
        self.rewards.torques.weight = -1.0e-5
        # Preserve the accepted Logic-TARS B2-W flat policy's physical action
        # contract at transfer time. Its wheel policy coordinates are clipped
        # to +/-1.5 and scaled by 5.0, hence a +/-7.5 rad/s target ceiling.
        self.actions.leg_pos.scale = {
            ".*_hip_joint": 0.125,
            "^(?!.*_hip_joint).*": 0.25,
        }
        self.actions.wheel_vel.scale = 5.0
        self.actions.wheel_vel.clip = {".*": (-1.5, 1.5)}
        self.tandem_himloco_torque_adapter = {
            "source_weight": -5.0e-4,
            "b2w_piper_weight": -1.0e-5,
            "evidence_log": "/tmp/official_b2w_himloco_reward_reassert_smoke_v2.log",
        }


@configclass
class TANDEMOfficialB2WHIMLocoSourceBaselineEnvCfg(
    TANDEMTaskAOfficialB2WHIMLocoStairsSkillEnvCfg
):
    """Full upstream terrain/command contract before Task-A specialization."""

    scene: TANDEMHIMLocoSourceSceneCfg = TANDEMHIMLocoSourceSceneCfg(
        num_envs=4096, env_spacing=8.0
    )
    curriculum: TANDEMHIMLocoSourceCurriculumCfg = (
        TANDEMHIMLocoSourceCurriculumCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 5
        self.scene.terrain.terrain_generator.curriculum = True
        self.episode_length_s = 20.0
        command = self.commands.locomotion
        command.resampling_time_range = (10.0, 10.0)
        command.heading_command = True
        command.rel_heading_envs = 1.0
        command.rel_standing_envs = 0.0
        command.stationary_fraction = 0.0
        command.yaw_only_fraction = 0.0
        command.straight_fraction = 0.0
        command.minimum_linear_speed = 0.0
        command.minimum_yaw_speed = 0.0
        command.ranges.lin_vel_x = (-1.0, 1.0)
        command.ranges.lin_vel_y = (-0.6, 0.6)
        command.ranges.ang_vel_z = (-1.0, 1.0)
        command.ranges.heading = (-3.14, 3.14)
        # Action scale already comes from the exact HIMLoco parent contract.
        self.events.reset_root.func = loco_mdp.reset_root_state_uniform
        self.events.reset_root.params["pose_range"] = {
            "x": (-1.0, 1.0),
            "y": (-1.0, 1.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.5, 0.5),
            "roll": (-0.5, 0.5),
            "pitch": (-0.5, 0.5),
            "yaw": (-0.5, 0.5),
        }
        self.events.reset_joints.func = loco_mdp.reset_joints_by_scale
        self.events.reset_joints.params = {
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
            ),
        }


@configclass
class TANDEMOfficialB2WHIMLocoSourceTransferBaselineEnvCfg(
    TANDEMOfficialB2WHIMLocoSourceBaselineEnvCfg
):
    """Source multi-terrain curriculum with only measured B2-W adapters.

    This is deliberately separate from the exact-source audit task and the
    fixed first-riser Task-A specialization.  It restores the upstream mixed
    terrain curriculum while preserving the already validated B2-W flat
    checkpoint's actuator coordinates at the warm-start boundary.
    """

    def __post_init__(self):
        super().__post_init__()
        # Start the transferred flat policy at the easiest source terrain and
        # let the upstream distance-based curriculum promote it.
        self.scene.terrain.max_init_terrain_level = 0
        self.rewards.torques.weight = -1.0e-5
        self.actions.leg_pos.scale = {
            ".*_hip_joint": 0.125,
            "^(?!.*_hip_joint).*": 0.25,
        }
        self.actions.wheel_vel.scale = 5.0
        self.actions.wheel_vel.clip = {".*": (-1.5, 1.5)}
        self.tandem_himloco_platform_adapter = {
            "robot": "B2-W+Piper",
            "terrain_curriculum": "upstream_himloco",
            "initial_terrain_level": 0,
            "torque_weight": -1.0e-5,
            "flat_action_contract": "accepted_logic_tars_b2w",
        }


@configclass
class TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg(
    TANDEMOfficialB2WHIMLocoSourceTransferBaselineEnvCfg
):
    """Learned forward terrain Skill on the upstream HIMLoco curriculum."""

    def __post_init__(self):
        super().__post_init__()
        command = self.commands.locomotion
        command.heading_command = False
        command.rel_heading_envs = 0.0
        command.stationary_fraction = 0.0
        command.yaw_only_fraction = 0.0
        command.straight_fraction = 1.0
        command.minimum_linear_speed = 0.40
        command.minimum_yaw_speed = 0.0
        command.ranges.lin_vel_x = (0.40, 0.80)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.ranges.heading = None
        # A forward-only accepted actor cannot recover from the source's full
        # +/-0.5 m/s and rad/s reset velocity distribution before learning its
        # terrain representation. Keep resets upright and narrow only for this
        # transfer stage; later robustness is a separate promotion gate.
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.10, 0.10),
            "y": (-0.10, 0.10),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (-0.10, 0.10),
            "y": (-0.05, 0.05),
            "z": (-0.05, 0.05),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        }
        self.tandem_himloco_skill_contract = {
            "skill": "ForwardTerrain",
            "learned": True,
            "selector_owner": "upper_ppo_hrl",
            "scripted_fsm": False,
        }


@configclass
class TANDEMOfficialB2WHIMLocoInvertedStairsSkillEnvCfg(
    TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg
):
    """Learned inverted-stair Skill using the upstream HIMLoco generator."""

    scene: TANDEMHIMLocoInvertedStairsSceneCfg = (
        TANDEMHIMLocoInvertedStairsSceneCfg(num_envs=4096, env_spacing=8.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.tandem_himloco_skill_contract["skill"] = "InvertedStairs"


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoRegularInvertedStairsProbeEnvCfg(
    TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg
):
    """B2-W perceptive probe over both source stair-shape generators.

    Regular/inverted name the generated height-field shape, not the travel
    direction.  Ascent/descent is determined from the spawn pose and measured
    height ahead during evaluation; this probe is not an accepted Skill.
    """

    observations: TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg = (
        TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg()
    )
    scene: TANDEMHIMLocoRegularInvertedStairsSceneCfg = (
        TANDEMHIMLocoRegularInvertedStairsSceneCfg(num_envs=4096, env_spacing=8.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.tandem_himloco_skill_contract.update(
            {
                "skill": "UnacceptedRegularInvertedStairsProbe",
                "perception": "actor_visible_17x11_height_scan",
                "source_idea": "Go2_PIE_balanced_stair_shape_perceptive_probe",
                "training_assist": None,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsUpSkillEnvCfg(
    TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg
):
    """Unaccepted PPO StairsUp candidate on the verified ascent generator."""

    observations: TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg = (
        TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg()
    )
    rewards: TANDEMTaskAHIMLocoStairsUpRewardsCfg = (
        TANDEMTaskAHIMLocoStairsUpRewardsCfg()
    )
    scene: TANDEMHIMLocoInvertedStairsFirstRiserSceneCfg = (
        TANDEMHIMLocoInvertedStairsFirstRiserSceneCfg(
            num_envs=4096, env_spacing=8.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        command = self.commands.locomotion
        command.minimum_linear_speed = 0.30
        command.ranges.lin_vel_x = (0.30, 0.55)
        self.actions.wheel_vel.clip = {".*": (-1.20, 1.20)}
        self.events.reset_root.func = loco_mdp.reset_root_state_uniform
        self.events.reset_root.params["pose_range"] = {
            "x": (1.00, 1.20),
            "y": (-0.20, 0.20),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.episode_length_s = 20.0
        self.tandem_himloco_skill_contract.update(
            {
                "skill": "StairsUp",
                "terrain_shape": "stairs_inverted_multi_riser_curriculum",
                "travel_direction": "verified_ascent_from_spawn",
                "training_step_height_range_m": (0.03, 0.08),
                "acceptance_step_height_range_m": (0.05, 0.23),
                "perception": "actor_visible_17x11_height_scan",
                "source_ideas": ("HIMLoco", "DreamWaQ_highplatform", "Go2_PIE"),
                "training_assist": None,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsUpBridgeEnvCfg(
    TANDEMOfficialB2WPerceptiveHIMLocoStairsUpSkillEnvCfg
):
    """B2-W bridge curriculum between the 3 cm and upstream 5 cm entries."""

    scene: TANDEMHIMLocoInvertedStairsBridgeSceneCfg = (
        TANDEMHIMLocoInvertedStairsBridgeSceneCfg(
            num_envs=4096, env_spacing=8.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_himloco_skill_contract.update(
            {
                "terrain_shape": "stairs_inverted_b2w_bridge_curriculum",
                "training_step_height_range_m": (0.04, 0.12),
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsUpBridge45EnvCfg(
    TANDEMOfficialB2WPerceptiveHIMLocoStairsUpSkillEnvCfg
):
    """Second B2-W bridge stage with a 4.5 cm entry stair."""

    scene: TANDEMHIMLocoInvertedStairsBridge45SceneCfg = (
        TANDEMHIMLocoInvertedStairsBridge45SceneCfg(
            num_envs=4096, env_spacing=8.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_himloco_skill_contract.update(
            {
                "terrain_shape": "stairs_inverted_b2w_bridge45_curriculum",
                "training_step_height_range_m": (0.045, 0.16),
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsUpAcceptanceEnvCfg(
    TANDEMOfficialB2WPerceptiveHIMLocoStairsUpSkillEnvCfg
):
    """Independent StairsUp acceptance on the upstream 5--23 cm range."""

    scene: TANDEMHIMLocoInvertedStairsAcceptanceSceneCfg = (
        TANDEMHIMLocoInvertedStairsAcceptanceSceneCfg(
            num_envs=4096, env_spacing=8.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_himloco_skill_contract.update(
            {
                "terrain_shape": "stairs_inverted_source_acceptance",
                "evaluation_step_height_range_m": (0.05, 0.23),
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsDownSkillEnvCfg(
    TANDEMOfficialB2WHIMLocoForwardTerrainSkillEnvCfg
):
    """Unaccepted PPO StairsDown candidate on the verified descent generator."""

    observations: TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg = (
        TANDEMTaskAPerceptiveHIMLocoHistoryObservationsCfg()
    )
    rewards: TANDEMTaskAHIMLocoStairsDownRewardsCfg = (
        TANDEMTaskAHIMLocoStairsDownRewardsCfg()
    )
    terminations: TANDEMTaskAHIMLocoStairsDownOptionTerminationsCfg = (
        TANDEMTaskAHIMLocoStairsDownOptionTerminationsCfg()
    )
    scene: TANDEMHIMLocoRegularStairsSceneCfg = (
        TANDEMHIMLocoRegularStairsSceneCfg(num_envs=4096, env_spacing=8.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        # Keep the mature HIMLoco velocity-tracking objective intact.  The
        # earlier extra world-x and vertical-progress shaping rewarded a fast
        # gravitational run-down (about 1.2 m/s for a 0.2--0.4 m/s command),
        # so it is not part of this source-faithful transfer stage.
        self.rewards.stairs_down_world_x_progress = None
        self.rewards.stairs_down_vertical_motion = None
        command = self.commands.locomotion
        command.minimum_linear_speed = 0.20
        command.ranges.lin_vel_x = (0.20, 0.40)
        self.tandem_himloco_skill_contract.update(
            {
                "skill": "StairsDown",
                "terrain_shape": "stairs_regular",
                "travel_direction": "verified_descent_from_spawn",
                "perception": "actor_visible_17x11_height_scan",
                "source_ideas": ("HIMLoco", "Go2_PIE"),
                "reward_contract": "source_himloco_plus_wheel_speed_guard",
                "training_assist": None,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WPerceptiveHIMLocoStairsDownTaskAAcceptanceEnvCfg(
    TANDEMOfficialB2WPerceptiveHIMLocoStairsDownSkillEnvCfg
):
    """Zero-shot StairsDown gate on the exact public Task-A mesh family.

    The learned actor, six-frame 244-D observation, action mapping, command,
    reward, and PPO contract stay unchanged.  Only the training terrain is
    replaced by Task A's 20 m regular-pyramid mesh over all four official
    5--20 cm levels.  Keeping this as a separate unaccepted environment stops
    the 8 m HIMLoco option boundary from being reported as Task-A evidence.
    """

    scene: TANDEMTaskAStairsRegularCurriculumSceneCfg = (
        TANDEMTaskAStairsRegularCurriculumSceneCfg(
            num_envs=4096, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 3
        # The Task-A mesh has a 3 m center platform and extends to +/-10 m.
        # x=3 m is still on the descent.  x=9 m reaches the one-metre border
        # after the last riser and is therefore the first defensible option
        # completion probe for this geometry.
        self.terminations.reached.params["boundary_x"] = 9.0
        self.rewards.stairs_down_option_completion.params["boundary_x"] = 9.0
        # Reuse the paired StairsUp policy-coordinate envelope instead of
        # inventing a new motor limit.  With the official scale of 5 this
        # bounds the learned wheel target to +/-6 rad/s; measured overspeed is
        # still reported independently and may exceed the commanded target.
        self.actions.wheel_vel.clip = {".*": (-1.20, 1.20)}
        self.tandem_himloco_skill_contract.update(
            {
                "skill": "StairsDown",
                "terrain_shape": "task_a_mesh_pyramid_stairs_regular",
                "evaluation_step_height_range_m": (0.05, 0.20),
                "option_completion_local_x_m": 9.0,
                "wheel_policy_coordinate_clip": (-1.20, 1.20),
                "transfer_mode": "zero_shot_terrain_only",
                "accepted": False,
            }
        )


@configclass
class TANDEMMJLabB2WStairsObservationsCfg:
    """Source-exact 242-D mjlab stair actor with a symmetric clean critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(
            func=mdp.atec_mjlab_b2w_stairs_policy_state,
            params={"apply_source_noise": True},
            clip=(-100.0, 100.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(
            func=mdp.atec_mjlab_b2w_stairs_policy_state,
            params={"apply_source_noise": False},
            clip=(-100.0, 100.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TANDEMMJLabB2WStairsRewardsCfg(TANDEMTaskAHIMLocoStairsDownRewardsCfg):
    """Public mjlab reward contract plus explicit Task-A safety/completion."""

    track_linear_velocity = RewTerm(
        func=mdp.mjlab_b2w_track_linear_velocity,
        weight=1.0,
        params={"command_name": "locomotion", "std": 0.5},
    )
    track_angular_velocity = RewTerm(
        func=mdp.mjlab_b2w_track_angular_velocity,
        weight=1.0,
        params={"command_name": "locomotion", "std": 2.0**-0.5},
    )
    body_orientation_l2 = RewTerm(
        func=mdp.mjlab_b2w_body_orientation_l2, weight=-1.0
    )
    pose = RewTerm(
        func=mdp.mjlab_b2w_variable_posture,
        weight=1.0,
        params={
            "command_name": "locomotion",
            "walking_threshold": 0.1,
            "running_threshold": 1.5,
        },
    )
    body_ang_vel = RewTerm(
        func=mdp.mjlab_b2w_body_ang_vel_xy_l2, weight=-0.05
    )
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-200.0)
    joint_acc_l2 = RewTerm(
        func=loco_mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS)
                + list(OFFICIAL_B2W_WHEEL_JOINTS),
                preserve_order=True,
            )
        },
    )
    joint_pos_limits = RewTerm(
        func=loco_mdp.joint_pos_limits,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(OFFICIAL_B2W_LEG_JOINTS),
                preserve_order=True,
            )
        },
    )
    action_rate_l2 = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.05)
    # Necessary Task-A additions, kept separate from the source terms.
    wheel_speed_guard = RewTerm(
        func=mdp.wheel_speed_excess_l2,
        weight=-0.10,
        params={
            "wheel_joint_names": tuple(OFFICIAL_B2W_WHEEL_JOINTS),
            "speed_limit": 12.0,
        },
    )
    option_completion = RewTerm(
        func=mdp.task_a_stair_local_x_reached,
        weight=8.0,
        params={"boundary_x": 9.0},
    )


@configclass
class TANDEMMJLabB2WStairsTerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    reached = DoneTerm(
        func=mdp.task_a_stair_local_x_reached_bool,
        time_out=True,
        params={"boundary_x": 9.0},
    )
    bad_contact = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={
            "threshold": 20.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["^(?!.*_foot$).*"]
            ),
        },
    )
    tilt = DoneTerm(
        func=base_tilt,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "limit": math.radians(70.0),
        },
    )
    low_height = None
    first_step_success = None


@configclass
class TANDEMMJLabB2WStairsCurriculumCfg:
    terrain_levels = CurrTerm(
        func=mdp.logic_b2w_terrain_levels_vel,
        params={
            "command_name": "locomotion",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg(
    TANDEMOfficialB2WPerceptiveHIMLocoStairsDownTaskAAcceptanceEnvCfg
):
    """Task-A mesh adaptation while preserving the public mjlab PPO ABI."""

    observations: TANDEMMJLabB2WStairsObservationsCfg = (
        TANDEMMJLabB2WStairsObservationsCfg()
    )
    rewards: TANDEMMJLabB2WStairsRewardsCfg = TANDEMMJLabB2WStairsRewardsCfg()
    terminations: TANDEMMJLabB2WStairsTerminationsCfg = (
        TANDEMMJLabB2WStairsTerminationsCfg()
    )
    curriculum: TANDEMMJLabB2WStairsCurriculumCfg = (
        TANDEMMJLabB2WStairsCurriculumCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ATEC_B2W_PIPER_MJLAB_242D_POLICY_PROFILE_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        # Ancestor initializers require these compatibility names while they
        # adapt the asset.  They are not active in the source mjlab contract.
        for legacy_reward in (
            "action_rate",
            "tracking_lin_vel",
            "tracking_ang_vel",
            "lin_vel_z",
            "ang_vel_xy",
            "orientation",
            "base_height",
            "hip_default",
            "stand_still",
            "collision",
            "feet_stumble",
            "torques",
            "dof_vel",
            "dof_acc",
            "run_still",
            "stairs_down_world_x_progress",
            "stairs_down_vertical_motion",
            "stairs_down_wheel_speed_guard",
            "stairs_down_option_completion",
        ):
            setattr(self.rewards, legacy_reward, None)
        # The parent acceptance environment clears this inherited field while
        # replacing its reward set.  Restore the public mjlab terminal penalty
        # after the compatibility cleanup so failed episodes are not trained as
        # neutral endings.
        self.rewards.failed_termination = RewTerm(
            func=loco_mdp.is_terminated,
            weight=-200.0,
        )
        self.tandem_only_positive_rewards = False
        self.tandem_mjlab_b2w_action_order = True
        self.tandem_mjlab_source_noise = True
        # The official ATEC USD requires a z=0.78 m spawn for the same
        # wheel-ground pose represented by z=0.58 m in the source MJCF.  The
        # source height observation is measured from that MJCF base frame, so
        # remove the 0.20 m model-frame offset without changing the official
        # asset geometry or dynamics.
        self.tandem_mjlab_height_scan_frame_offset_m = 0.20
        # Keep Skill learning separate from the downstream Task-A gate.  The
        # public stair specialist is a velocity policy trained on a broad
        # command distribution, not a sparse nine-metre goal task.  The old
        # fixed 0.4 m/s + terminal-only completion graft made standing still a
        # locally attractive PPO solution.  Restore the mature source command
        # and episode contract here; the deterministic 9 m gate lives only in
        # the Eval subclass below.
        self.tandem_disable_random_episode_age = False
        # The public B2-W stair specialist replaces the rough-terrain
        # curriculum with a fixed mixture of 15, 20, and 40 cm stair types.
        # Mirror that training structure on Task A's four fixed height rows so
        # failures at L2/L3 remain in the batch instead of being demoted away.
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        # Task/Skill decomposition: this policy is the forward stair Skill,
        # not the turning or reverse Skill.  Use the forward subset of the
        # public B2-W command envelope so failures in the still-unadapted yaw
        # behavior cannot demote every stair curriculum environment.
        self.commands.locomotion.ranges.lin_vel_x = (0.4, 0.6)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.episode_length_s = 20.0
        self.rewards.option_completion = None
        self.terminations.reached = None
        # Preserve the public source's wheel coordinate scale so the actor and
        # PPO gradients keep their learned semantics.  Isaac Lab applies clip
        # *after* scale, so these values are the final velocity targets.  The
        # earlier +/-0.6 and +/-1.0 settings accidentally limited the wheel
        # targets to those tiny values instead of the intended scaled bounds.
        self.actions.leg_pos.scale = {".*": 0.25}
        self.actions.wheel_vel.scale = 20.0
        self.actions.wheel_vel.clip = {".*": (-6.0, 6.0)}
        self.tandem_mjlab_skill_contract = {
            "source": "sabernagato/unitree_rl_mjlab",
            "checkpoint": "b2w_stairs_20kg_model_10017.pt",
            "observation_dim": 242,
            "action_dim": 16,
            "control_hz": 50,
            "height_scan_frame_offset_m": 0.20,
            "height_scan_frame_adapter": "official_usd_root_to_source_mjcf_base",
            "source_leg_action_scale": 0.25,
            "adapted_wheel_action_scale": 20.0,
            "wheel_target_clip_semantics": "post_scale_joint_velocity",
            "wheel_target_envelope_radps": (-6.0, 6.0),
            "training_command_lin_vel_x_mps": (0.4, 0.6),
            "training_command_lin_vel_y_mps": (0.0, 0.0),
            "training_command_ang_vel_z_radps": (0.0, 0.0),
            "skill_scope": "forward_stair_traversal_only",
            "training_episode_length_s": 20.0,
            "terrain_sampling": "fixed_uniform_task_a_levels_0_to_3",
            "source_reward_terms_reproduced": (
                "track_linear_velocity",
                "track_angular_velocity",
                "body_orientation_l2",
                "variable_posture",
                "body_ang_vel",
                "is_terminated",
                "joint_acc_l2",
                "joint_pos_limits",
                "action_rate_l2",
            ),
            "source_reward_term_omitted": (
                "angular_momentum_no_equivalent_sensor",
                "wheel_stand_still_inactive_for_nonzero_command",
            ),
            "task_adaptation_terms": ("wheel_speed_guard",),
            "accepted": False,
        }


@configclass
class TANDEMOfficialB2WMJLabRoughEntrySkillEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """Source-preserving PPO adaptation at Task A's first rough boundary.

    The public 242-D rough actor already contains full-scan terrain locomotion.
    This stage changes only the simulator/asset boundary and samples the exact
    flat-to-random-rough transition that both the public actor and the current
    53-D Skill Bank fail to cross in the continuous route.
    """

    scene: TANDEMTaskABaseV2RoughEntrySceneCfg = (
        TANDEMTaskABaseV2RoughEntrySceneCfg(num_envs=1024, env_spacing=40.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.env_spacing = 40.0
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator.curriculum = False
        self.curriculum.terrain_levels = None
        # Row-0 origin is x=-10 m; spawn about one metre before the x=0
        # flat/rough boundary so PPO spends samples on the observed failure.
        self.events.reset_root.params["pose_range"] = {
            "x": (8.80, 9.20),
            "y": (-0.15, 0.15),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.05, 0.05),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_joints.params["position_range"] = (0.98, 1.02)
        self.events.reset_joints.params["velocity_range"] = (-0.05, 0.05)
        self.commands.locomotion.heading_command = False
        self.commands.locomotion.rel_standing_envs = 0.0
        self.commands.locomotion.rel_heading_envs = 0.0
        self.commands.locomotion.ranges.lin_vel_x = (0.35, 0.50)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.episode_length_s = 20.0
        # The source velocity rewards remain active.  These two bounded Task-A
        # terms close the observed stationary-at-the-edge loophole without a
        # scripted action or privileged terrain selector.
        self.rewards.stairs_down_world_x_progress = RewTerm(
            func=mdp.task_a_world_x_progress,
            weight=4.0,
            params={"speed_limit": 0.40},
        )
        self.rewards.rough_entry_crossed = RewTerm(
            func=mdp.task_a_rough_entry_crossed,
            weight=8.0,
            params={"boundary_x": 0.25},
        )
        self.tandem_mjlab_skill_contract.update(
            {
                "checkpoint": "b2w_rough_model_4999.pt",
                "specialization": "task_a_flat_to_random_rough_entry",
                "terrain_source": "official_task_a_flat_plus_row2",
                "training_command_lin_vel_x_mps": (0.35, 0.50),
                "task_adaptation_terms": (
                    "wheel_speed_guard",
                    "bounded_world_x_progress",
                    "rough_entry_crossed",
                ),
                "intended_library_role": "unified_traverse",
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge2SkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntrySkillEnvCfg
):
    """Stage-1 0--2 cm transfer bridge before official Task-A relief."""

    scene: TANDEMTaskABaseV2RoughEntryBridge2SceneCfg = (
        TANDEMTaskABaseV2RoughEntryBridge2SceneCfg(
            num_envs=1024, env_spacing=40.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        # The parent 0.25 m threshold is an entry detector, not a traversal
        # outcome: once crossed it pays every step and therefore rewards
        # stopping just inside rough terrain.  Require sustained progress into
        # the tile for this curriculum stage.
        self.rewards.rough_entry_crossed.params["boundary_x"] = 2.0
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_flat_to_rough_bridge_0_to_2cm",
                "terrain_source": "official_task_a_entry_relief_bridge",
                "relief_range_m": (0.0, 0.02),
                "curriculum_stage": 1,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge2MeanSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge2SkillEnvCfg
):
    """Stage-1b noise-annealed PPO that moves success credit into the mean."""

    def __post_init__(self):
        super().__post_init__()
        # High-noise stage 1 discovered successful contact sequences, but the
        # per-step completion indicator dominated credit while the actor mean
        # remained stalled.  Retain a small outcome signal and let bounded
        # dense progress dominate the low-noise mean-policy update.
        self.rewards.rough_entry_crossed.weight = 1.0
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_bridge_2cm_mean_policy_anneal",
                "curriculum_stage": "1b",
                "completion_reward_weight": 1.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge2DiverseSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge2MeanSkillEnvCfg
):
    """Stage-1c multi-column PPO for deterministic terrain generalization."""

    scene: TANDEMTaskABaseV2RoughEntryBridge2DiverseSceneCfg = (
        TANDEMTaskABaseV2RoughEntryBridge2DiverseSceneCfg(
            num_envs=1024, env_spacing=40.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_bridge_2cm_multisample_generalization",
                "curriculum_stage": "1c",
                "terrain_columns": 20,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge2SustainSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge2DiverseSkillEnvCfg
):
    """Stage-1d progress-only PPO; crossing a threshold cannot pay forever."""

    def __post_init__(self):
        super().__post_init__()
        # task_a_rough_entry_crossed is a state indicator, not a one-shot
        # event.  A positive per-step weight creates an optimum at x=2.0 m:
        # cross once, stop, and collect until timeout.  Continuous world-x
        # progress already supplies the correct sustained objective.
        self.rewards.rough_entry_crossed.weight = 0.0
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_bridge_2cm_sustained_progress",
                "curriculum_stage": "1d",
                "completion_reward_weight": 0.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge3PPOCurriculumSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge2SustainSkillEnvCfg
):
    """Stage-2 PPO curriculum on independent flat-to-rough 0--3 cm tiles."""

    scene: TANDEMTaskABaseV2RoughEntryBridge3DiverseSceneCfg = (
        TANDEMTaskABaseV2RoughEntryBridge3DiverseSceneCfg(
            num_envs=1024, env_spacing=40.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.terminations.forward_stall_failure = DoneTerm(
            func=mdp.task_a_forward_stalled_bool,
            time_out=False,
            params={
                "minimum_speed": 0.05,
                "reset_speed": 0.08,
                "ema_alpha": 0.05,
                "warmup_steps": 100,
                "grace_steps": 50,
            },
        )
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_bridge_3cm_ppo_curriculum",
                "relief_range_m": (0.0, 0.03),
                "curriculum_stage": 2,
                "terrain_columns": 20,
                "completion_reward_weight": 0.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabExactRouteBridge3PPOCurriculumSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge3PPOCurriculumSkillEnvCfg
):
    """PPO on the exact Task-A route call order at the rough-entry failure."""

    scene: TANDEMTaskAExactRouteBridge3SceneCfg = TANDEMTaskAExactRouteBridge3SceneCfg(
        num_envs=256, env_spacing=40.0
    )

    def __post_init__(self):
        super().__post_init__()
        relief_ceiling = float(
            os.environ.get("TANDEM_EXACT_ROUTE_ROUGH_RELIEF_MAX_M", "0.031")
        )
        if not 0.020 <= relief_ceiling <= 0.031:
            raise ValueError(
                "TANDEM_EXACT_ROUTE_ROUGH_RELIEF_MAX_M must be in "
                f"[0.020, 0.031], got {relief_ceiling}"
            )
        exact_rough = self.scene.terrain.terrain_generator.sub_terrains[
            "random_rough"
        ]
        exact_rough.noise_range = (0.0, relief_ceiling)
        # Official Task-A height fields use a 5 mm vertical grid.  A smaller
        # step is quantized to zero by Isaac Lab's generator.
        exact_rough.noise_step = 0.005
        self.commands.locomotion.ranges.lin_vel_x = (0.4, 0.4)
        self.events.reset_root.params["pose_range"] = {
            "x": (29.0, 29.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_root.params["velocity_range"] = {
            key: (0.0, 0.0)
            for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events.reset_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_joints.params["velocity_range"] = (0.0, 0.0)
        self.terminations.reached = None
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_exact_route_bridge_3cm_ppo",
                "training_start_x_offset_m": 29.0,
                "fixed_command_vx_mps": 0.4,
                "rough_relief_ceiling_m": relief_ceiling,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabRoughEntryBridge2WideSkillEnvCfg(
    TANDEMOfficialB2WMJLabRoughEntryBridge2SustainSkillEnvCfg
):
    """Stage-1e wide height-field distribution with sustained progress."""

    scene: TANDEMTaskABaseV2RoughEntryBridge2WideSceneCfg = (
        TANDEMTaskABaseV2RoughEntryBridge2WideSceneCfg(
            num_envs=1024, env_spacing=40.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_bridge_2cm_wide_generalization",
                "curriculum_stage": "1e",
                "terrain_columns": 100,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabStairsDownHardTailSkillEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """Independent PPO specialist for Task A's steep stair tail.

    This keeps the public mjlab policy ABI and the adapted reward/control
    contract unchanged.  Only the generated Task A difficulty support is
    narrowed so this checkpoint can complement, rather than overwrite, the
    public and mixed-distribution Skills in the learned upper hierarchy.
    """

    def __post_init__(self):
        super().__post_init__()
        generator = self.scene.terrain.terrain_generator
        generator.curriculum = False
        generator.difficulty_range = (0.65, 1.0)
        generator.seed = 9
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = None
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_steep_stair_tail",
                "terrain_difficulty_range": (0.65, 1.0),
                "terrain_step_height_support_m": (0.1475, 0.20),
                "intended_library_role": "steep_stairs_traversal",
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabStairsDownDenseProgressSkillEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """Full-distribution PPO candidate with bounded dense route progress."""

    def __post_init__(self):
        super().__post_init__()
        # The source tracking reward alone admitted a conservative stalled
        # optimum after transfer to B2-W+Piper.  Add bounded dense progress,
        # not the previously rejected sparse nine-metre completion reward.
        self.rewards.stairs_down_world_x_progress = RewTerm(
            func=mdp.task_a_world_x_progress,
            weight=2.0,
            params={"speed_limit": 0.40},
        )
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "task_a_dense_progress_full_distribution",
                "dense_progress_weight": 2.0,
                "dense_progress_speed_clip_mps": 0.40,
                "sparse_option_completion_reward": False,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabFlatYawSkillEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """Symmetric flat-ground yaw PPO Skill on the public B2-W ABI."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        command = self.commands.locomotion
        command.heading_command = False
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        command.ranges.lin_vel_x = (0.0, 0.0)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (-0.5, 0.5)
        self.episode_length_s = 10.0
        # Preserve the public reward kernels while making yaw acquisition and
        # zero-drift behavior decisive after transfer to the Piper payload.
        self.rewards.track_angular_velocity.weight = 4.0
        self.rewards.track_angular_velocity.params["std"] = 0.15
        self.rewards.track_linear_velocity.weight = 2.0
        self.rewards.track_linear_velocity.params["std"] = 0.15
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "symmetric_flat_yaw",
                "training_command_lin_vel_x_mps": (0.0, 0.0),
                "training_command_lin_vel_y_mps": (0.0, 0.0),
                "training_command_ang_vel_z_radps": (-0.5, 0.5),
                "track_angular_velocity_weight": 4.0,
                "track_angular_velocity_std": 0.15,
                "track_linear_velocity_weight": 2.0,
                "track_linear_velocity_std": 0.15,
                "intended_library_roles": ("align_left", "align_right"),
                "single_signed_actor": True,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabFlatLeftYawSkillEnvCfg(
    TANDEMOfficialB2WMJLabFlatYawSkillEnvCfg
):
    """Positive-yaw PPO Skill trained independently to avoid sign collapse."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.ranges.ang_vel_z = (0.3, 0.5)
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "flat_left_yaw",
                "training_command_ang_vel_z_radps": (0.3, 0.5),
                "intended_library_roles": ("align_left",),
            }
        )


@configclass
class TANDEMOfficialB2WMJLabFlatRightYawSkillEnvCfg(
    TANDEMOfficialB2WMJLabFlatYawSkillEnvCfg
):
    """Negative-yaw PPO Skill trained independently to avoid sign collapse."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.ranges.ang_vel_z = (-0.5, -0.3)
        self.tandem_mjlab_skill_contract.update(
            {
                "specialization": "flat_right_yaw",
                "training_command_ang_vel_z_radps": (-0.5, -0.3),
                "intended_library_roles": ("align_right",),
            }
        )


@configclass
class TANDEMOfficialB2WMJLabStairsDownAdaptEvalEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """All-level deterministic gate for the adapted mjlab stair Skill."""

    def __post_init__(self):
        super().__post_init__()
        self.tandem_mjlab_source_noise = False
        self.tandem_disable_random_episode_age = True
        self.scene.terrain.max_init_terrain_level = 3
        # Acceptance is deliberately task-specific while Skill training above
        # remains source-style velocity learning.
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.episode_length_s = 35.0
        self.terminations.reached = DoneTerm(
            func=mdp.task_a_stair_local_x_reached_bool,
            time_out=True,
            params={"boundary_x": 9.0},
        )
        # Fixed-route Task-A gate: isolate terrain capability from reset
        # recovery.  Small pose/velocity perturbations are a later robustness
        # promotion gate and must not be mixed into the first end-to-end pass.
        self.events.reset_root.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_joints.params["velocity_range"] = (0.0, 0.0)


@configclass
class TANDEMOfficialB2WMJLabStairsDownRobustEvalEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptEvalEnvCfg
):
    """Second-stage 9 m gate with small observable initial perturbations."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.02, 0.02),
            "y": (-0.05, 0.05),
            "roll": (-0.02, 0.02),
            "pitch": (-0.02, 0.02),
            "yaw": (-0.03, 0.03),
        }
        self.events.reset_root.params["velocity_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.02, 0.02),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.05, 0.05),
        }
        self.events.reset_joints.params["position_range"] = (0.98, 1.02)
        self.events.reset_joints.params["velocity_range"] = (-0.05, 0.05)


@configclass
class TANDEMOfficialB2WMJLabStairsDownApproach2p8SkillEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownAdaptSkillEnvCfg
):
    """First transfer stage: stable Task-A approach to the first riser."""

    def __post_init__(self):
        super().__post_init__()
        boundary_x = 2.8
        self.scene.terrain.max_init_terrain_level = 0
        self.terminations.reached.params["boundary_x"] = boundary_x
        self.rewards.option_completion.params["boundary_x"] = boundary_x
        self.episode_length_s = 12.0
        self.tandem_mjlab_skill_contract.update(
            {
                "adaptation_stage": "approach_first_riser",
                "option_completion_local_x_m": boundary_x,
                "task_episode_length_s": 20.0,
                "accepted": False,
            }
        )


@configclass
class TANDEMOfficialB2WMJLabStairsDownApproach2p8EvalEnvCfg(
    TANDEMOfficialB2WMJLabStairsDownApproach2p8SkillEnvCfg
):
    """Deterministic L0 gate for the 2.8 m approach stage."""

    def __post_init__(self):
        super().__post_init__()
        self.tandem_mjlab_source_noise = False


@configclass
class TANDEMOfficialB2WHIMLocoInvertedStairsAssistedSkillEnvCfg(
    TANDEMOfficialB2WHIMLocoInvertedStairsSkillEnvCfg
):
    """Training-only force curriculum adapted from DreamWaQ highplatform."""

    def __post_init__(self):
        super().__post_init__()
        self.tandem_highplatform_assist_enabled = True
        self.tandem_highplatform_assist_body = "base_link"
        self.tandem_highplatform_assist_command_threshold = 0.30
        self.tandem_highplatform_assist_speed_threshold = 0.15
        self.tandem_highplatform_assist_edge_height = 0.02
        self.tandem_highplatform_assist_stall_steps = 20
        self.tandem_highplatform_assist_cooldown_steps = 100
        self.tandem_highplatform_assist_max_count = 4
        self.tandem_highplatform_assist_forward_offset = 0.10
        # One 20 ms control interval at 0.8 body weight changes vertical speed
        # by only about 0.157 m/s. No direct root-velocity injection is used.
        self.tandem_highplatform_assist_weight_ratio = 0.80
        self.tandem_himloco_skill_contract["training_assist"] = (
            "dreamwaq_highplatform_weight_normalized_force"
        )


@configclass
class TANDEMTaskAFullScanInvertedFirstStepSkillEnvCfg(
    TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg
):
    """Stage-zero PPO Skill for the missing inverted-stair ascent only."""

    scene: TANDEMTaskAStairsInvertedFullScanFirstStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanFirstStepSceneCfg(
            num_envs=512, env_spacing=20.0
        )
    )


@configclass
class TANDEMTaskAFullScanInvertedSecondStepSkillEnvCfg(
    TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg
):
    """Second PPO curriculum stage on two-centimetre inverted stairs."""

    scene: TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg(
            num_envs=512, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.rewards.first_step_outcome.params[
            "minimum_forward_displacement"
        ] = 0.15
        self.rewards.first_step_outcome.params["minimum_height_gain"] = 0.016
        self.terminations.first_step_success.params[
            "minimum_forward_displacement"
        ] = 0.15
        self.terminations.first_step_success.params["minimum_height_gain"] = 0.016


@configclass
class TANDEMTaskAFullScanInvertedMultiStepSkillEnvCfg(
    TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg
):
    """PPO curriculum for sustained 2 m / 20 cm inverted-stair ascent."""

    scene: TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanSecondStepSceneCfg(
            num_envs=512, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        # A route Skill must climb along the corridor, not merely gain x/z
        # after drifting into a neighbouring tile.  This remains PPO shaping;
        # no scripted steering action is injected.
        self.rewards.local_lateral_offset.weight = -20.0
        self.rewards.first_step_outcome.weight = 600.0
        self.rewards.first_step_outcome.params[
            "minimum_forward_displacement"
        ] = 2.0
        self.rewards.first_step_outcome.params["minimum_height_gain"] = 0.20
        self.rewards.first_step_outcome.params["maximum_lateral_offset"] = 0.50
        self.terminations.first_step_success.params[
            "minimum_forward_displacement"
        ] = 2.0
        self.terminations.first_step_success.params["minimum_height_gain"] = 0.20
        self.terminations.first_step_success.params["maximum_lateral_offset"] = 0.50


@configclass
class TANDEMTaskAFullScanInvertedCorridorSkillEnvCfg(
    TANDEMTaskAFullScanInvertedMultiStepSkillEnvCfg
):
    """PPO ascent with an observable route frame for closed-loop alignment."""

    observations: TANDEMTaskADirectFullTerrainRouteObservationsCfg = (
        TANDEMTaskADirectFullTerrainRouteObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # With cross-track error now observable, use a moderate dense scale;
        # the previous -20 weight dominated all climbing credit and destabilized
        # value learning before the new feedback channels could be exploited.
        self.rewards.local_lateral_offset.weight = -5.0


@configclass
class TANDEMTaskAFullScanInvertedMidStepSkillEnvCfg(
    TANDEMTaskAFullScanStairsEasyCurriculumSkillEnvCfg
):
    """Intermediate PPO curriculum stage on 1.5-centimetre stairs."""

    scene: TANDEMTaskAStairsInvertedFullScanMidStepSceneCfg = (
        TANDEMTaskAStairsInvertedFullScanMidStepSceneCfg(
            num_envs=512, env_spacing=20.0
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.rewards.first_step_outcome.params[
            "minimum_forward_displacement"
        ] = 0.15
        self.terminations.first_step_success.params[
            "minimum_forward_displacement"
        ] = 0.15


@configclass
class TANDEMTaskATerrainAwareStairsInvertedFullTraverseSkillEnvCfg(
    TANDEMTaskATerrainAwareStairsBidirectionalSkillEnvCfg
):
    """88-D PPO Skill for a progressive level-0 inverted-stair crossing."""

    rewards: TANDEMTaskATerrainAwareStairsSafeRewardsCfg = (
        TANDEMTaskATerrainAwareStairsSafeRewardsCfg()
    )

    scene: TANDEMTaskAStairsInvertedCurriculumSceneCfg = (
        TANDEMTaskAStairsInvertedCurriculumSceneCfg(num_envs=512, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        # Preserve the public B2-W actor's learned action contract.  Reducing
        # this scale to 3.0 made a transferred 5.0-scale policy stall before
        # the first riser; actual wheel speed remains guarded by the measured
        # wheel_speed_excess reward below.
        self.actions.wheel_vel.scale = 5.0
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.rewards.velocity_tracking.weight = 6.0
        self.rewards.forward_motion.weight = 4.0
        self.rewards.world_x_progress.weight = 10.0
        self.rewards.planar_velocity_error.weight = -15.0
        self.rewards.stability.weight = -20.0
        self.rewards.failed_termination.weight = -2500.0
        self.rewards.wheel_action.weight = -0.02
        # Sample the actual mesh surface near the route entry. Inverted stair
        # meshes shift their origin vertically, so an analytic Z offset is not
        # a valid spawn contract.
        self.events.reset_root.func = loco_mdp.reset_root_state_from_terrain
        self.events.reset_root.params["pose_range"] = {
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.episode_length_s = 35.0


@configclass
class TANDEMTaskATerrainAwareStairsInvertedAscentSkillEnvCfg(
    TANDEMTaskATerrainAwareStairsInvertedFullTraverseSkillEnvCfg
):
    """Learn the center-platform to uphill half as a separate PPO Skill."""

    scene: TANDEMTaskAStairsInvertedAscentSceneCfg = (
        TANDEMTaskAStairsInvertedAscentSceneCfg(num_envs=512, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stair_center_reached.weight = 0.0
        self.rewards.stair_exit_reached.weight = 0.0
        self.rewards.forward_stall.weight = 0.0
        # Short first-riser exploration curriculum; measured wheel limits remain active.
        # Keep the approach command inside the mature public rough/stair
        # policy's validated range; 0.20 m/s induced a safe standstill local
        # optimum before the first riser.
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.rewards.world_x_progress.weight = 20.0
        self.rewards.stability.weight = -20.0
        self.rewards.failed_termination.weight = -2500.0
        self.rewards.wheel_teacher.weight = 0.0
        # Public ATEC locomotion rewards encourage foot clearance.  For the
        # generated stair curriculum we use reset-relative front-foot lift,
        # signed vertical progress, and a one-shot physical riser outcome.
        self.rewards.stair_vertical_motion.weight = 25.0
        self.rewards.front_foot_lift.weight = 0.2
        self.rewards.first_riser_reached.weight = 500.0
        self.rewards.first_riser_reached.params["minimum_height_gain"] = 0.035
        self.episode_length_s = 25.0


@configclass
class TANDEMTaskADirectFlatSpeedExpandSkillEnvCfg(
    TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg
):
    """Expand the stable B2W flat-speed envelope before adding terrain."""

    rewards: TANDEMTaskADirectRoughHighCommandRewardsCfg = (
        TANDEMTaskADirectRoughHighCommandRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 1.0
        self.commands.locomotion.minimum_linear_speed = 0.40
        self.commands.locomotion.minimum_yaw_speed = 0.0
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.yaw_tracking.weight = 0.0
        self.rewards.command_alignment.weight = 4.0
        self.rewards.support.weight = 0.0
        self.rewards.planar_velocity_error.weight = -20.0
        self.rewards.planar_velocity_error.params = {"error_limit": 1.0}
        self.rewards.yaw_error.weight = -5.0
        self.rewards.relative_yaw_error.weight = 0.0
        self.rewards.stability.weight = -8.0


@configclass
class TANDEMTaskADirectEasyRoughOnlySkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Fixed-speed bridge with every environment on mild random roughness."""

    scene: TANDEMTaskAEasyRoughOnlySceneCfg = TANDEMTaskAEasyRoughOnlySceneCfg(
        num_envs=64, env_spacing=20.0
    )

    def __post_init__(self):
        super().__post_init__()
        # Explicit 5/8 cm relief mixture.  Easier cells anchor forward
        # motion while the hard cells provide the robustness gradient.
        self.scene.terrain.max_init_terrain_level = 0


@configclass
class TANDEMTaskADirectDiverseFlatRoughSkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Multi-tile flat/rough regression after rough scratch learning."""

    scene: TANDEMTaskADiverseFlatRoughSceneCfg = (
        TANDEMTaskADiverseFlatRoughSceneCfg(num_envs=64, env_spacing=20.0)
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0


@configclass
class TANDEMTaskABoundedDiverseFlatRoughSkillEnvCfg(
    TANDEMTaskADirectDiverseFlatRoughSkillEnvCfg
):
    """Bounded-action bridge retaining flat motion before exact-row training."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.episode_length_s = 20.0
        self.rewards.failed_termination.weight = -500.0
        self.rewards.action_rate.weight = -0.02
        self.rewards.stability.weight = -10.0


@configclass
class TANDEMTaskADirectDiverseFlatRoughYawSkillEnvCfg(
    TANDEMTaskADirectDiverseFlatRoughSkillEnvCfg
):
    """Symmetric learned yaw curriculum without dropping rough replay."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.resampling_time_range = (4.0, 7.0)
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.45
        self.commands.locomotion.straight_fraction = 0.35
        self.commands.locomotion.minimum_linear_speed = 0.20
        self.commands.locomotion.minimum_yaw_speed = 0.20
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (0.20, 0.40)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.60, 0.60)
        self.rewards.velocity_tracking.weight = 10.0
        self.rewards.yaw_tracking.weight = 12.0
        self.rewards.command_alignment.weight = 3.0
        self.rewards.yaw_error.weight = -15.0
        self.rewards.yaw_error.params = {"error_limit": 1.5}
        self.rewards.relative_yaw_error.weight = 0.0


@configclass
class TANDEMTaskADirectExactRoughYawSkillEnvCfg(
    TANDEMTaskADirectDiverseFlatRoughYawSkillEnvCfg
):
    """Pure-yaw wheel-leg PPO on the exact Task-A random-rough cell."""

    scene: TANDEMTaskARoughRow2SceneCfg = TANDEMTaskARoughRow2SceneCfg(
        num_envs=512, env_spacing=20.0
    )
    rewards: TANDEMTaskADirectRoughHighCommandRewardsCfg = (
        TANDEMTaskADirectRoughHighCommandRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        self.scene.terrain.max_init_terrain_level = 0
        self.commands.locomotion.resampling_time_range = (5.0, 8.0)
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 1.0
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_linear_speed = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.30
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.60, 0.60)
        self.rewards.velocity_tracking.weight = 10.0
        self.rewards.yaw_tracking.weight = 24.0
        self.rewards.command_alignment.weight = 0.0
        self.rewards.planar_velocity_error.weight = -30.0
        self.rewards.yaw_error.weight = -50.0
        self.rewards.yaw_error.params = {"error_limit": 1.5}
        self.rewards.relative_yaw_error.weight = 0.0
        self.rewards.stability.weight = -12.0
        self.rewards.failed_termination.weight = -500.0
        self.episode_length_s = 12.0


@configclass
class TANDEMTaskADirectExactRoughTurnRightSkillEnvCfg(
    TANDEMTaskADirectExactRoughYawSkillEnvCfg
):
    """One-second learned right-turn option on the exact Task-A rough cell."""

    def __post_init__(self):
        super().__post_init__()
        # Train the option at the same command and horizon used by the frozen
        # HRL skill gate.  The paired policy already passes left turns, while
        # its right-turn impulse decays during longer episodes.
        self.commands.locomotion.resampling_time_range = (2.0, 2.0)
        self.commands.locomotion.minimum_yaw_speed = 0.40
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.ang_vel_z = (-0.40, -0.40)
        self.episode_length_s = 1.0


@configclass
class TANDEMTaskADirectFeedbackEasyRoughOnlySkillEnvCfg(
    TANDEMTaskADirectEasyRoughOnlySkillEnvCfg
):
    """Controlled 53-D versus 56-D velocity-feedback ablation."""

    observations: TANDEMTaskADirectFeedbackObservationsCfg = (
        TANDEMTaskADirectFeedbackObservationsCfg()
    )


@configclass
class TANDEMTaskADirectFeedbackRoughHighCommandSkillEnvCfg(
    TANDEMTaskADirectRoughHighCommandSkillEnvCfg
):
    """Official Task-A terrain with the 56-D feedback actor contract."""

    observations: TANDEMTaskADirectFeedbackObservationsCfg = (
        TANDEMTaskADirectFeedbackObservationsCfg()
    )


@configclass
class TANDEMTaskADirectFeedbackFlatSpeedExpandSkillEnvCfg(
    TANDEMTaskADirectFlatSpeedExpandSkillEnvCfg
):
    """Flat regression gate for the 56-D feedback actor contract."""

    observations: TANDEMTaskADirectFeedbackObservationsCfg = (
        TANDEMTaskADirectFeedbackObservationsCfg()
    )


@configclass
class TANDEMTaskAActionsCfg:
    hierarchy = mdp.TANDEMLearnedHierarchyCommandActionCfg(
        asset_name="robot",
        command_name="locomotion",
        max_vx=0.25,
        max_wz=0.40,
        min_turn_wz=0.12,
        fixed_drive_vx=0.40,
        fixed_turn_wz=0.40,
        min_task_dwell=8,
        min_skill_dwell=12,
        # Do not ramp through command values unseen by the frozen skills.
        max_vx_delta=0.40,
        max_wz_delta=0.40,
        # Per-mission Task options from mission_contract.py:
        # traverse, adverse_traverse, route_align, recover_finish.
        # Their distinct command domains are implemented by the hierarchy
        # action term; PPO learns both selection and semi-Markov termination.
        valid_task_ids=(0, 1, 2, 3),
        # Hold, rough-forward, slope, left, right, and inverted-stairs all
        # have independently frozen PPO checkpoints.
        valid_skill_ids=(0, 1, 2, 3, 4, 5),
        task_command_mode="task_a_subgoals",
    )
    base_executor = mdp.TANDEMFrozenATECSkillBankActionCfg(
        asset_name="robot",
        command_name="locomotion",
        leg_joint_names=list(LEG_JOINTS),
        wheel_joint_names=list(WHEEL_JOINTS),
        arm_joint_names=list(ARM_JOINTS),
        forward_checkpoint=(
            "logs/rsl_rl/tandem_atec_pure_leg_rough_straight/"
            "2026-08-20_19-47-48_pureleg_rough_wheelassist_public_ril_100_"
            "env512_lr1e4_std010/model_25.pt"
        ),
        slope_checkpoint=(
            "logs/rsl_rl/tandem_atec_direct_wheel_leg_rough_finetune/"
            "2026-08-20_08-49-14_task_a_slope_progress_reward_from99_75_"
            "env2048_lr1e4_std005/model_74.pt"
        ),
        stairs_checkpoint=(
            "logs/rsl_rl/tandem_atec_direct_wheel_leg_rough_finetune/"
            "2026-08-20_10-14-34_task_a_stairs_inverted_conservative_from_"
            "general74_100_env2048_lr5e5_std002/model_50.pt"
        ),
        left_checkpoint=(
            "logs/rsl_rl/tandem_atec_direct_wheel_leg_rough_curriculum/"
            "2026-08-20_21-02-06_wheelleg_exactrough_yaw_from_pureleg99_100_"
            "env512_lr1e4_std015/model_99.pt"
        ),
        right_checkpoint=(
            "logs/rsl_rl/tandem_atec_direct_wheel_leg_rough_curriculum/"
            "2026-08-20_21-28-44_rightturn_exactrough_seed17_final25_"
            "env512_lr3e5_std006/model_24.pt"
        ),
        forward_wheel_target_radps=3.0,
        stairs_wheel_target_radps=1.5,
    )


@configclass
class TANDEMTaskAObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.task_a_learned_hierarchy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TANDEMTaskARewardsCfg:
    route_progress = RewTerm(func=mdp.TaskASegmentedProgress, weight=1.0)
    forward_motion = RewTerm(func=mdp.task_a_forward_motion, weight=0.12)
    heading = RewTerm(func=mdp.task_a_heading_reward, weight=0.08)
    centerline = RewTerm(func=mdp.task_a_centerline_cost, weight=-0.20)
    stall = RewTerm(func=mdp.task_a_stall_cost, weight=-0.15)
    stability = RewTerm(func=mdp.base_stability, weight=-4.0)
    option_chatter = RewTerm(func=mdp.hierarchy_switch_cost, weight=-0.04)
    task_skill_consistency = RewTerm(
        func=mdp.task_a_task_skill_consistency, weight=0.05
    )
    terrain_skill_alignment = RewTerm(
        func=mdp.task_a_terrain_skill_alignment, weight=0.5
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.004)
    failed_termination = RewTerm(func=loco_mdp.is_terminated, weight=-200.0)
    goal = RewTerm(func=mdp.task_a_goal_reward, weight=30.0)


@configclass
class TANDEMTaskATerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    reached = DoneTerm(func=mdp.task_a_reached)
    bad_contact = DoneTerm(
        func=bad_contacts,
        params={"sensor_names": HARD_BODY_CONTACT_SENSORS, "thresh": 10.0},
    )
    tilt = DoneTerm(
        func=base_tilt,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 0.65},
    )
    # World-z is not a valid fall proxy on vertically offset generated cells.
    # Tilt and hard-body contact remain physical failure conditions.
    low_height = None


@configclass
class TANDEMTaskALearnedHRLEnvCfg(TANDEMPhysicalSceneEnvCfg):
    """Segment-distributed PPO curriculum on the full public Task-A course."""

    scene: TANDEMTaskASceneCfg = TANDEMTaskASceneCfg(
        num_envs=64, env_spacing=20.0
    )
    events: EventCfg = EventCfg()
    actions: TANDEMTaskAActionsCfg = TANDEMTaskAActionsCfg()
    observations: TANDEMTaskAObservationsCfg = TANDEMTaskAObservationsCfg()
    rewards: TANDEMTaskARewardsCfg = TANDEMTaskARewardsCfg()
    terminations: TANDEMTaskATerminationsCfg = TANDEMTaskATerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        apply_atec_direct_actuator_envelope(self.scene.robot)
        self.scene.num_envs = 64
        self.scene.env_spacing = 20.0
        # Asset-specific: ZYB's validated standing root is 0.54 m; the 0.78 m
        # public B2W spawn must not be copied across embodiments.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.54)
        # The inherited filters name the flat GroundPlane collision prim,
        # which does not exist for generated meshes. Net contact force remains
        # available and is what the MDP terms consume.
        for name, sensor_cfg in vars(self.scene).items():
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.35, 0.35),
            "y": (-0.40, 0.40),
            "yaw": (-0.15, 0.15),
        }
        self.events.reset_joints.params["position_range"] = (-0.01, 0.01)
        self.episode_length_s = 180.0
        self.commands.locomotion.debug_vis = False
        self.commands.ee_goal.debug_vis = False


@configclass
class TANDEMTaskALearnedHRLEvalEnvCfg(TANDEMTaskALearnedHRLEnvCfg):
    """Frozen-seed full-route evaluation starting in the first flat cell."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.max_init_terrain_level = 0
        self.events.reset_root.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)
        self.episode_length_s = 2400.0


@configclass
class TANDEMTaskAForwardSlopeRewardsCfg(TANDEMTaskARewardsCfg):
    terrain_skill_alignment = RewTerm(
        func=mdp.task_a_terrain_skill_alignment, weight=0.5
    )


@configclass
class TANDEMTaskAForwardSlopeHRLEnvCfg(TANDEMTaskALearnedHRLEnvCfg):
    """Stage-1 learned selector over validated forward and slope Skills."""

    rewards: TANDEMTaskAForwardSlopeRewardsCfg = (
        TANDEMTaskAForwardSlopeRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (0, 1)
        self.actions.hierarchy.valid_skill_ids = (1, 2)


@configclass
class TANDEMTaskAFullTraversalHRLEnvCfg(TANDEMTaskALearnedHRLEnvCfg):
    """Full 15-row Task-A selector over the frozen traversal skill bank."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 14
        self.actions.hierarchy.valid_task_ids = (0, 1)
        # Task-A capability qualification quarantines the dedicated Slope
        # checkpoint: uphill terrain is owned by Skill 5 and downhill terrain
        # by Skill 6 (appended by the official B2-W contract).
        self.actions.hierarchy.valid_skill_ids = (1, 5)


@configclass
class TANDEMTaskAFullTraversalEvalEnvCfg(TANDEMTaskALearnedHRLEvalEnvCfg):
    """Fixed-start full-route evaluation with traversal-only learned options."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (0, 1)
        self.actions.hierarchy.valid_skill_ids = (1, 5)


@configclass
class TANDEMTaskAFullRouteRewardsCfg(TANDEMTaskARewardsCfg):
    """Long-route reward that makes learned heading correction consequential."""

    heading = RewTerm(func=mdp.task_a_heading_reward, weight=0.40)
    yaw_correction = RewTerm(func=mdp.task_a_yaw_correction_reward, weight=0.20)
    centerline = RewTerm(func=mdp.task_a_centerline_cost, weight=-1.00)
    task_skill_consistency = RewTerm(
        func=mdp.task_a_task_skill_consistency, weight=0.10
    )


@configclass
class TANDEMTaskAFullRouteGroundedRewardsCfg(
    TANDEMTaskAFullRouteRewardsCfg
):
    """Joint terrain and heading option grounding for full Task A."""

    # A single priority-aware target avoids simultaneously rewarding mutually
    # exclusive terrain and heading Skills on adverse terrain.
    terrain_skill_alignment = None
    drive_turn_alignment = None
    joint_option_alignment = RewTerm(
        func=mdp.task_a_joint_option_alignment,
        weight=2.0,
        params={"turn_threshold": 0.10, "adverse_importance": 3.0},
    )
    joint_task_alignment = RewTerm(
        func=mdp.task_a_joint_task_alignment,
        weight=5.0,
        params={
            "turn_threshold": 0.10,
            "adverse_importance": 3.0,
            "turn_importance": 5.0,
        },
    )
    joint_skill_alignment = RewTerm(
        func=mdp.task_a_joint_skill_alignment,
        weight=5.0,
        params={
            "turn_threshold": 0.10,
            "adverse_importance": 3.0,
            "turn_importance": 5.0,
        },
    )
    task_skill_consistency = RewTerm(
        func=mdp.task_a_task_skill_consistency, weight=0.20
    )


@configclass
class TANDEMTaskAFullRouteHRLEnvCfg(TANDEMTaskAFullTraversalHRLEnvCfg):
    """Learn traversal and left/right route alignment on all Task-A rows."""

    rewards: TANDEMTaskAFullRouteRewardsCfg = TANDEMTaskAFullRouteRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (0, 1, 2)
        # Use only empirically qualified B2-W experts: unified locomotion
        # (Forward/Left/Right) plus the calibrated directional terrain pair.
        # Dedicated Slope (2) remains quarantined after failing qualification.
        self.actions.hierarchy.valid_skill_ids = (1, 3, 4, 5, 6)
        self.actions.hierarchy.couple_task_skill_decisions = True
        self.actions.hierarchy.fixed_turn_vx = 0.0


@configclass
class TANDEMTaskAFullRouteGroundedHRLEnvCfg(
    TANDEMTaskAFullRouteHRLEnvCfg
):
    """Joint learned terrain traversal and heading correction curriculum."""

    rewards: TANDEMTaskAFullRouteGroundedRewardsCfg = (
        TANDEMTaskAFullRouteGroundedRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # Long deployments accumulate substantially larger yaw error than the
        # original +/-0.15 rad reset curriculum exposed to the learned gate.
        self.events.reset_root.params["pose_range"]["yaw"] = (-0.60, 0.60)


@configclass
class TANDEMTaskAFullRouteEvalEnvCfg(TANDEMTaskALearnedHRLEvalEnvCfg):
    """Fixed-start evaluation for the learned full-route option set."""

    rewards: TANDEMTaskAFullRouteRewardsCfg = TANDEMTaskAFullRouteRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (0, 1, 2)
        self.actions.hierarchy.valid_skill_ids = (1, 3, 4, 5, 6)
        self.actions.hierarchy.couple_task_skill_decisions = True
        self.actions.hierarchy.fixed_turn_vx = 0.0
        # Engineering assist is confined to the frozen full-route evaluator:
        # it adds a bounded path-tracking residual inside traversal Skills but
        # never overwrites learned hierarchy choices or termination.
        self.actions.base_executor.heading_assist_enabled = True
        self.actions.base_executor.rough_stall_assist_enabled = True


@configclass
class TANDEMTaskAYawCorrectionRewardsCfg(TANDEMTaskAFullRouteRewardsCfg):
    """Dense symmetric objective for learned drive/left/right selection."""

    route_progress = None
    goal = None
    stall = None
    terrain_skill_alignment = None
    heading = RewTerm(func=mdp.task_a_heading_reward, weight=2.0)
    yaw_correction = RewTerm(func=mdp.task_a_yaw_correction_reward, weight=1.0)
    centerline = RewTerm(func=mdp.task_a_centerline_cost, weight=-0.50)
    forward_motion = RewTerm(func=mdp.task_a_forward_motion, weight=0.10)
    task_skill_consistency = RewTerm(
        func=mdp.task_a_task_skill_consistency, weight=0.20
    )


@configclass
class TANDEMTaskADriveTurnGroundedRewardsCfg(
    TANDEMTaskAYawCorrectionRewardsCfg
):
    drive_turn_alignment = RewTerm(
        func=mdp.task_a_drive_turn_alignment,
        weight=1.0,
        params={
            "turn_threshold": 0.15,
            "drive_threshold": 0.15,
            "drive_importance": 5.0 / 3.0,
        },
    )
    drive_turn_task_alignment = RewTerm(
        func=mdp.task_a_drive_turn_task_alignment,
        weight=10.0,
        params={
            "turn_threshold": 0.15,
            "drive_threshold": 0.15,
            "drive_importance": 5.0 / 3.0,
        },
    )
    drive_turn_skill_alignment = RewTerm(
        func=mdp.task_a_drive_turn_skill_alignment,
        weight=3.0,
        params={
            "turn_threshold": 0.15,
            "drive_threshold": 0.15,
            "drive_importance": 5.0 / 3.0,
        },
    )


@configclass
class TANDEMTaskAYawCorrectionHRLEnvCfg(TANDEMTaskALearnedHRLEnvCfg):
    """Balanced flat/rough curriculum for learned symmetric yaw correction."""

    scene: TANDEMTaskADiverseFlatRoughSceneCfg = (
        TANDEMTaskADiverseFlatRoughSceneCfg(num_envs=256, env_spacing=20.0)
    )
    rewards: TANDEMTaskAYawCorrectionRewardsCfg = (
        TANDEMTaskAYawCorrectionRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.actions.hierarchy.valid_task_ids = (0, 2)
        self.actions.hierarchy.valid_skill_ids = (1, 3, 4)
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.35, 0.35),
            "y": (-1.0, 1.0),
            "yaw": (-0.60, 0.60),
        }
        self.episode_length_s = 60.0


@configclass
class TANDEMTaskADriveTurnGroundedHRLEnvCfg(
    TANDEMTaskAYawCorrectionHRLEnvCfg
):
    """Learned Task0/Task2 and Skill1/3/4 selection with termination."""

    rewards: TANDEMTaskADriveTurnGroundedRewardsCfg = (
        TANDEMTaskADriveTurnGroundedRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        # Balance drive and turn targets while retaining both yaw signs.  The
        # previous +/-0.60 reset with a 0.10 drive band exposed drive in only
        # one sixth of initial states and collapsed deterministic inference.
        self.events.reset_root.params["pose_range"]["yaw"] = (-0.40, 0.40)
        # One-second turn actors need a short learned termination opportunity;
        # twelve locked steps overshot zero before PPO could change options.
        self.actions.hierarchy.min_skill_dwell = 4
        self.rewards.heading.weight = 1.0
        self.rewards.yaw_correction.weight = 1.0
        self.rewards.forward_motion.weight = 0.20


@configclass
class TANDEMTaskATaskClassifierRewardsCfg(TANDEMTaskAYawCorrectionRewardsCfg):
    """Isolate Task 0/2 credit while holding the physical Skill fixed."""

    heading = None
    yaw_correction = None
    centerline = None
    forward_motion = None
    stability = None
    task_skill_consistency = None
    task_alignment = RewTerm(
        func=mdp.task_a_drive_turn_task_alignment,
        weight=10.0,
        params={
            "turn_threshold": 0.05,
            "drive_threshold": 0.05,
            # Under the symmetric +/-0.60 reset, turn states occupy 11/12 of
            # the support and the straight deadband 1/12.  An 11x deadband
            # weight makes either constant Task choice have zero expected
            # alignment, so only the state-dependent classifier is rewarded.
            "drive_importance": 11.0,
        },
    )


@configclass
class TANDEMTaskATaskClassifierHRLEnvCfg(
    TANDEMTaskAYawCorrectionHRLEnvCfg
):
    """PPO curriculum for learned drive-versus-route-correction Tasks."""

    rewards: TANDEMTaskATaskClassifierRewardsCfg = (
        TANDEMTaskATaskClassifierRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (0, 2)
        self.actions.hierarchy.valid_skill_ids = (1,)
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.10, 0.10),
            "y": (0.0, 0.0),
            "yaw": (-0.60, 0.60),
        }
        # This curriculum isolates Task classification.  Make every sample an
        # executed categorical decision so PPO receives dense, correctly
        # matched credit; deployment dwell and learned termination are restored
        # and trained in the following drive/turn bridge.
        self.actions.hierarchy.min_task_dwell = 0
        self.actions.hierarchy.max_task_dwell = 1
        self.episode_length_s = 4.0


@configclass
class TANDEMTaskATaskClassifierNegativeHRLEnvCfg(
    TANDEMTaskATaskClassifierHRLEnvCfg
):
    """Target only the missing negative-yaw Task-2 decision basin.

    Do not mix the straight-driving deadband into this recovery stage.  With
    the former ``(-0.40, 0.10)`` reset range and 2x drive importance, an
    always-Task-0 policy still had positive expected alignment reward and PPO
    converged to precisely that incorrect local optimum.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_root.params["pose_range"]["yaw"] = (-0.60, -0.15)


@configclass
class TANDEMTaskAYawDirectionHRLEnvCfg(TANDEMTaskAYawCorrectionHRLEnvCfg):
    """Stage 1: learn left/right selection and Skill termination in place."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.valid_task_ids = (2,)
        self.actions.hierarchy.valid_skill_ids = (3, 4)
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.10, 0.10),
            "y": (0.0, 0.0),
            "yaw": (-0.15, 0.15),
        }
        self.episode_length_s = 3.0
        self.rewards.centerline.weight = 0.0
        self.rewards.forward_motion.weight = 0.0
        self.rewards.heading.weight = 0.5
        self.rewards.yaw_correction.weight = 0.5
        self.rewards.failed_termination.weight = -500.0


@configclass
class TANDEMTaskAYawDirectionGroundedRewardsCfg(
    TANDEMTaskAYawCorrectionRewardsCfg
):
    turn_direction = RewTerm(
        func=mdp.task_a_turn_direction_alignment, weight=5.0
    )


@configclass
class TANDEMTaskAYawDirectionGroundedHRLEnvCfg(
    TANDEMTaskAYawDirectionHRLEnvCfg
):
    """Short symmetric PPO curriculum with explicit option grounding reward."""

    rewards: TANDEMTaskAYawDirectionGroundedRewardsCfg = (
        TANDEMTaskAYawDirectionGroundedRewardsCfg()
    )


@configclass
class TANDEMTaskAYawDirectionWideGroundedHRLEnvCfg(
    TANDEMTaskAYawDirectionGroundedHRLEnvCfg
):
    """Wide-angle PPO curriculum for unambiguous learned turn selection.

    The narrow +/-0.15-rad stage is dominated by zero crossings under the
    normal semi-Markov dwell. This stage exposes a longer signed-error signal
    and temporarily shortens the option lock; the subsequent full-route stage
    restores the deployment dwell and learns long-horizon termination.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.10, 0.10),
            "y": (0.0, 0.0),
            "yaw": (-0.60, 0.60),
        }
        self.episode_length_s = 6.0
        self.actions.hierarchy.min_skill_dwell = 4
        self.actions.hierarchy.max_skill_dwell = 25
        self.rewards.heading.weight = 1.0
        self.rewards.yaw_correction.weight = 1.0
        self.rewards.turn_direction.weight = 10.0


@configclass
class TANDEMTaskAYawDirectionWideDeployDwellHRLEnvCfg(
    TANDEMTaskAYawDirectionWideGroundedHRLEnvCfg
):
    """Bridge wide-angle classification back to deployment option timing."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.hierarchy.min_skill_dwell = 12
        self.actions.hierarchy.max_skill_dwell = 50


OFFICIAL_B2W_POLICY_CONTRACT = (
    "logic_tars_b2w_piper_signed_53d16d_frfl_rrrl_damping1_split_stairs_v6"
)
OFFICIAL_B2W_SKILL_ROLES = (
    "hold",
    "rough_forward",
    "slope_traversal",
    "align_left",
    "align_right",
    "stairs_up",
    "stairs_down",
)


def _accepted_official_b2w_skill_checkpoints() -> tuple[dict[str, str], dict]:
    """Load only a qualification-gated B2-W Skill Bank manifest.

    Checkpoint presence is not capability evidence.  Requiring a manifest and
    its gate report prevents a short or rejected historical run from silently
    becoming the default Task-A locomotion bank.
    """

    configured = os.environ.get("TANDEM_ACCEPTED_B2W_SKILL_MANIFEST")
    if not configured:
        raise FileNotFoundError(
            "Official B2-W Task-A Skills are not qualified. Set "
            "TANDEM_ACCEPTED_B2W_SKILL_MANIFEST to a passed qualification "
            "manifest; historical model files are intentionally not used as "
            "fallbacks."
        )
    manifest_path = Path(configured).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Accepted B2-W Skill manifest does not exist: {manifest_path}"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2:
        raise RuntimeError("Accepted B2-W Skill manifest must use schema_version=2")
    if payload.get("policy_contract") != OFFICIAL_B2W_POLICY_CONTRACT:
        raise RuntimeError(
            "Accepted B2-W Skill manifest policy_contract does not match "
            f"{OFFICIAL_B2W_POLICY_CONTRACT!r}"
        )
    if payload.get("qualification_status") != "passed":
        raise RuntimeError("B2-W Skill manifest qualification_status is not passed")
    gate_report = Path(str(payload.get("gate_report", ""))).expanduser()
    if not gate_report.is_absolute():
        gate_report = manifest_path.parent / gate_report
    gate_report = gate_report.resolve()
    if not gate_report.is_file():
        raise FileNotFoundError(
            f"B2-W Skill qualification gate report does not exist: {gate_report}"
        )
    roles = payload.get("roles")
    if not isinstance(roles, dict):
        raise RuntimeError("Accepted B2-W Skill manifest roles must be an object")
    checkpoints: dict[str, str] = {}
    for role in OFFICIAL_B2W_SKILL_ROLES:
        checkpoint = Path(str(roles.get(role, ""))).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = manifest_path.parent / checkpoint
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Accepted B2-W {role!r} checkpoint does not exist: {checkpoint}"
            )
        checkpoints[role] = str(checkpoint)
    adapters = payload.get("command_adapters")
    if not isinstance(adapters, dict):
        raise RuntimeError(
            "Accepted B2-W Skill manifest command_adapters must be an object"
        )
    for adapter_name in ("forward", "left_turn", "right_turn"):
        adapter = adapters.get(adapter_name)
        if not isinstance(adapter, dict) or adapter.get("enabled") is not True:
            raise RuntimeError(
                f"Accepted B2-W {adapter_name} command adapter must be explicitly enabled"
            )
    for adapter_name in ("left_turn", "right_turn"):
        adapter = adapters[adapter_name]
        required_fields = (
            "vx",
            "vy",
            "wz",
            "min_abs_wz",
            "yaw_kp",
            "wz_abs_max",
            "raw_wheel_action_clip",
            "max_wheel_target_radps",
        )
        missing = [field for field in required_fields if field not in adapter]
        if missing:
            raise RuntimeError(
                f"Accepted B2-W {adapter_name} adapter is missing fields: {missing}"
            )
    return checkpoints, adapters


def _apply_official_b2w_task_a_contract(cfg) -> None:
    """Replace only the robot/Skill boundary; preserve learned HRL logic."""

    cfg.scene.robot = ATEC_B2W_PIPER_CANONICAL_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.78)
    for sensor_cfg in vars(cfg.scene).values():
        prim_path = getattr(sensor_cfg, "prim_path", None)
        if isinstance(prim_path, str):
            sensor_cfg.prim_path = prim_path.replace(
                "/Robot/base", "/Robot/base_link"
            ).replace("_foot_wheel", "_foot")
    executor = cfg.actions.base_executor
    executor.leg_joint_names = list(OFFICIAL_B2W_LEG_JOINTS)
    executor.wheel_joint_names = list(OFFICIAL_B2W_WHEEL_JOINTS)
    executor.arm_joint_names = list(OFFICIAL_PIPER_ARM_JOINTS)
    executor.policy_contract = OFFICIAL_B2W_POLICY_CONTRACT
    executor.expected_observation_dim = 53
    executor.expected_action_dim = 16
    checkpoints, adapters = _accepted_official_b2w_skill_checkpoints()
    executor.stop_checkpoint = checkpoints["hold"]
    executor.forward_checkpoint = checkpoints["rough_forward"]
    executor.slope_checkpoint = checkpoints["slope_traversal"]
    executor.left_checkpoint = checkpoints["align_left"]
    executor.right_checkpoint = checkpoints["align_right"]
    executor.stairs_checkpoint = checkpoints["stairs_up"]
    executor.stairs_down_checkpoint = checkpoints["stairs_down"]
    executor.forward_command_adapter_enabled = True
    executor.forward_adapter_vx = float(adapters["forward"]["vx"])
    executor.forward_adapter_vy = float(adapters["forward"]["vy"])
    executor.forward_adapter_wz = float(adapters["forward"]["wz"])
    executor.forward_adapter_min_vx = float(adapters["forward"]["min_vx"])
    executor.left_turn_command_adapter_enabled = True
    executor.left_turn_adapter_vx = float(adapters["left_turn"]["vx"])
    executor.left_turn_adapter_vy = float(adapters["left_turn"]["vy"])
    executor.left_turn_adapter_min_abs_wz = float(
        adapters["left_turn"]["min_abs_wz"]
    )
    executor.left_turn_adapter_wz = float(adapters["left_turn"]["wz"])
    executor.left_turn_adapter_yaw_kp = float(adapters["left_turn"]["yaw_kp"])
    executor.left_turn_adapter_wz_abs_max = float(
        adapters["left_turn"]["wz_abs_max"]
    )
    executor.right_turn_command_adapter_enabled = True
    executor.right_turn_adapter_vx = float(adapters["right_turn"]["vx"])
    executor.right_turn_adapter_vy = float(adapters["right_turn"]["vy"])
    executor.right_turn_adapter_min_abs_wz = float(
        adapters["right_turn"]["min_abs_wz"]
    )
    executor.right_turn_adapter_wz = float(adapters["right_turn"]["wz"])
    executor.right_turn_adapter_yaw_kp = float(adapters["right_turn"]["yaw_kp"])
    executor.right_turn_adapter_wz_abs_max = float(
        adapters["right_turn"]["wz_abs_max"]
    )
    left_turn_clip = float(adapters["left_turn"]["raw_wheel_action_clip"])
    right_turn_clip = float(adapters["right_turn"]["raw_wheel_action_clip"])
    if abs(left_turn_clip - right_turn_clip) > 1.0e-6:
        raise RuntimeError("Left/right turn raw wheel clips must match")
    executor.turn_actor_wheel_action_clip = left_turn_clip
    executor.max_wheel_target_radps = max(
        float(adapters["left_turn"]["max_wheel_target_radps"]),
        float(adapters["right_turn"]["max_wheel_target_radps"]),
    )
    executor.mirror_negative_yaw = False
    executor.forward_action_transform = "per_channel_clip"
    executor.actor_leg_action_clip = 5.0
    executor.actor_wheel_action_clip = 1.5
    executor.heading_assist_enabled = False
    executor.rough_stall_assist_enabled = False
    hierarchy = cfg.actions.hierarchy
    hierarchy.num_skill_options = 7
    if 5 in hierarchy.valid_skill_ids and 6 not in hierarchy.valid_skill_ids:
        hierarchy.valid_skill_ids = tuple(hierarchy.valid_skill_ids) + (6,)
    cfg.sim.dt = 0.005
    cfg.decimation = 4


@configclass
class TANDEMTaskAOfficialB2WLearnedHRLEnvCfg(TANDEMTaskALearnedHRLEnvCfg):
    """Learned Task-A hierarchy on the official ATEC B2-W+Piper asset."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)
        # Deployment semi-Markov contract.  Gate warm-starting is performed by
        # the separate supervised tool; PPO now learns when these options end.
        self.actions.hierarchy.min_task_dwell = 4
        self.actions.hierarchy.max_task_dwell = 12
        self.actions.hierarchy.min_skill_dwell = 4
        self.actions.hierarchy.max_skill_dwell = 12
        self.rewards.terrain_skill_alignment.weight = 5.0
        self.rewards.task_skill_consistency.weight = 0.20


@configclass
class TANDEMTaskAOfficialB2WLearnedHRLEvalEnvCfg(
    TANDEMTaskALearnedHRLEvalEnvCfg
):
    """Fixed-start qualification of the official-asset learned hierarchy."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WFullTraversalHRLEnvCfg(
    TANDEMTaskAFullTraversalHRLEnvCfg
):
    """Learned official-B2W gate over the frozen traversal Skill Bank."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)
        # Stage 1 is deliberately a pure learned gate curriculum.  Mixing raw
        # route progress into this stage made the 1.4 m/s upward expert more
        # profitable than the correct flat/downward experts and collapsed the
        # categorical policy.  Mission progress is restored by the FullRoute
        # stage after the deployable ray-based gate has been learned.
        self.rewards.route_progress.weight = 0.0
        self.rewards.forward_motion.weight = 0.0
        self.rewards.heading.weight = 0.0
        self.rewards.centerline.weight = 0.0
        self.rewards.stall.weight = 0.0
        self.rewards.stability.weight = 0.0
        self.rewards.option_chatter.weight = -0.01
        self.rewards.action_rate.weight = 0.0
        self.rewards.failed_termination.weight = -5.0
        self.rewards.goal.weight = 0.0
        self.rewards.terrain_skill_alignment.weight = 5.0
        self.rewards.task_skill_consistency.weight = 0.20


@configclass
class TANDEMTaskAOfficialB2WFullTraversalEvalEnvCfg(
    TANDEMTaskAFullTraversalEvalEnvCfg
):
    """Fixed-start evaluation of the official-B2W traversal hierarchy."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WFullRouteGroundedHRLEnvCfg(
    TANDEMTaskAFullRouteGroundedHRLEnvCfg
):
    """Learn traversal and symmetric route correction on official B2-W."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)
        # Termination must observe both entering and leaving route alignment.
        # The former +/-0.03 reset band never exposed recovery from a turn,
        # so PPO learned to enter Task 2 but not to exit before overshoot.
        self.events.reset_root.params["pose_range"]["yaw"] = (-0.35, 0.35)
        self.actions.hierarchy.min_task_dwell = 4
        # A 12-step ceiling truncated valid traversal, while a 200-step
        # diagnostic trapped early wrong choices.  Keep 48 as the bounded
        # baseline while PPO learns state-conditioned termination.
        self.actions.hierarchy.max_task_dwell = 48
        self.actions.hierarchy.min_skill_dwell = 4
        self.actions.hierarchy.max_skill_dwell = 48
        # Keep the full-route PPO target identical to the validated learned
        # Task-family decision boundary.  A 0.10-rad training target would
        # punish the correctly learned Task-2 choices in [0.05, 0.10).
        for reward_name in (
            "joint_option_alignment",
            "joint_task_alignment",
            "joint_skill_alignment",
        ):
            reward = getattr(self.rewards, reward_name)
            reward.params["turn_threshold"] = 0.05
        # The 15-row curriculum contains 13 ordinary rows but only one row
        # for each dedicated stair Skill.  Balance aggregate class credit,
        # rather than using the old heuristic weight of three.
        self.rewards.joint_option_alignment.params[
            "adverse_importance"
        ] = 6.5
        self.rewards.joint_task_alignment.params[
            "adverse_importance"
        ] = 1.0
        self.rewards.joint_skill_alignment.params[
            "adverse_importance"
        ] = 13.0


@configclass
class TANDEMTaskAOfficialB2WFullRouteReducedAlignmentHRLEnvCfg(
    TANDEMTaskAOfficialB2WFullRouteGroundedHRLEnvCfg
):
    """Single-variable A/B with reduced short-horizon alignment credit."""

    def __post_init__(self):
        super().__post_init__()
        # Preserve the aligned target semantics and every physical/control
        # setting.  Only reduce the joint alignment reward bundle so route
        # progress and safety terms can influence PPO updates materially.
        self.rewards.joint_option_alignment.weight = 0.5
        self.rewards.joint_task_alignment.weight = 1.0
        self.rewards.joint_skill_alignment.weight = 1.0


@configclass
class TANDEMTaskAOfficialB2WTerrainTaskClassifierHRLEnvCfg(
    TANDEMTaskAOfficialB2WFullRouteGroundedHRLEnvCfg
):
    """Isolate learned Task-0/Task-1 credit from fixed Skill outcomes."""

    def __post_init__(self):
        super().__post_init__()
        for reward_name in (
            "route_progress",
            "forward_motion",
            "heading",
            "centerline",
            "stall",
            "stability",
            "option_chatter",
            "task_skill_consistency",
            "action_rate",
            "failed_termination",
            "goal",
            "yaw_correction",
            "joint_option_alignment",
            "joint_skill_alignment",
        ):
            setattr(self.rewards, reward_name, None)
        self.rewards.joint_task_alignment.weight = 10.0
        self.rewards.joint_task_alignment.params[
            "adverse_importance"
        ] = 4.0
        # Spawn near the generated structure so short classifier episodes
        # contain observable up/down slope and stair examples instead of
        # spending most samples on the cell's flat approach platform.
        self.events.reset_root.params["pose_range"]["x"] = (0.0, 3.5)
        self.actions.hierarchy.min_task_dwell = 0
        self.actions.hierarchy.max_task_dwell = 1
        self.actions.hierarchy.valid_task_ids = (0, 1)
        self.actions.hierarchy.valid_skill_ids = (1,)
        # Match the moving deployment distribution.  A stationary classifier
        # can learn joint-state shortcuts that reverse once Task A drives.
        self.actions.hierarchy.fixed_drive_vx = 0.30
        self.actions.hierarchy.fixed_turn_wz = 0.0
        self.episode_length_s = 6.0


@configclass
class TANDEMTaskAOfficialB2WFullRouteEvalEnvCfg(
    TANDEMTaskAFullRouteEvalEnvCfg
):
    """Fixed-start official-B2W full-route evaluation without scripted assist."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)
        # Match the bounded semi-Markov training contract.  PPO termination
        # remains active after four steps; 48 is the diagnostic baseline that
        # avoids both premature 12-step release and 200-step wrong-option lock.
        self.actions.hierarchy.min_task_dwell = 4
        self.actions.hierarchy.max_task_dwell = 48
        self.actions.hierarchy.min_skill_dwell = 4
        self.actions.hierarchy.max_skill_dwell = 48


@configclass
class TANDEMTaskAOfficialB2WYawDirectionWideHRLEnvCfg(
    TANDEMTaskAYawDirectionWideGroundedHRLEnvCfg
):
    """Symmetric learned left/right option curriculum on official B2-W."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WYawDirectionDeployDwellHRLEnvCfg(
    TANDEMTaskAYawDirectionWideDeployDwellHRLEnvCfg
):
    """Restore deployment dwell after learning symmetric turn selection."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WDriveTurnGroundedHRLEnvCfg(
    TANDEMTaskADriveTurnGroundedHRLEnvCfg
):
    """Learn synchronized drive/left/right Task and Skill heads on B2-W."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WTaskClassifierHRLEnvCfg(
    TANDEMTaskATaskClassifierHRLEnvCfg
):
    """Learn the Task 0/2 head independently on official B2-W."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)


@configclass
class TANDEMTaskAOfficialB2WTaskClassifierNegativeHRLEnvCfg(
    TANDEMTaskATaskClassifierNegativeHRLEnvCfg
):
    """Negative-yaw Task-head recovery curriculum on official B2-W."""

    def __post_init__(self):
        super().__post_init__()
        _apply_official_b2w_task_a_contract(self)
