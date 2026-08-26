"""PPO settings for the learned locomotion Skill gate."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)
from quadruped_arm.tasks.manager_based.maniploco.agents.rsl_rl_ppo_cfg import (
    ManiPLocoPPORunnerCfg,
)
from ..mdp.task_a_symmetry import (
    compute_forward_surface_route_left_right_symmetric_states,
)


@configclass
class TANDEMAnchoredPPOCfg(RslRlPpoAlgorithmCfg):
    """PPO algorithm contract with a frozen source-policy KL anchor."""

    class_name: str = "TANDEMAnchoredPPO"
    anchor_kl_coef: float = 2.5
    ppo_env_partition_modulus: int = 1
    ppo_env_remainders: tuple[int, ...] = (0,)
    anchor_env_remainders: tuple[int, ...] = (0,)
    anchor_action_indices: tuple[int, ...] = ()
    actor_trainable_action_indices: tuple[int, ...] = ()
    actor_trainable_input_columns: tuple[int, ...] = ()


@configclass
class TANDEMTemporalResidualActorCriticCfg(RslRlPpoActorCriticRecurrentCfg):
    """Frozen source actor plus bounded GRU residual checkpoint contract."""

    class_name: str = "TANDEMTemporalResidualActorCritic"
    residual_scale: float = 0.25


@configclass
class TANDEMTaskABaseV2RoughEntryPPORunnerCfg(ManiPLocoPPORunnerCfg):
    """Original BASE_V2 PPO contract with frequent rough-entry gates."""

    max_iterations = 300
    save_interval = 5
    experiment_name = "tandem_atec_basev2_rough_entry"


@configclass
class TANDEMHybridActorCriticCfg(RslRlPpoActorCriticCfg):
    """Mixed categorical/Gaussian/Bernoulli hierarchy policy."""

    class_name: str = "TANDEMHybridActorCritic"
    valid_task_ids: tuple[int, ...] = (0, 1, 2, 3)
    valid_skill_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    active_continuous_dims: tuple[int, ...] = (0, 1, 2, 3)
    task_prior_logits: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    skill_prior_logits: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    modular_task_a_experts: bool = False
    route_align_task_sign_invariant: bool = False
    route_align_skill_sign_equivariant: bool = False
    separate_task_decision_trunk: bool = False
    factorized_task_family: bool = False
    separate_route_skill_trunk: bool = False
    factorized_skill_family: bool = False
    separate_terrain_task_trunk: bool = False
    separate_terrain_skill_trunk: bool = False
    task_min_dwell_fraction: float = 0.08
    skill_min_dwell_fraction: float = 0.08
    task_max_dwell_fraction: float = 1.0
    skill_max_dwell_fraction: float = 1.0
    coupled_task_skill_decisions: bool = False


@configclass
class TANDEMNavigationSkillPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 128
    save_interval = 16
    experiment_name = "tandem_navigation_skill_gate"
    run_name = ""
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    # Preserve the original ZYB-v0 wrapper range for wheel velocity actions.
    # The action term applies the narrower leg/support limits itself.
    clip_actions = 100.0

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAPPORunnerCfg(TANDEMNavigationSkillPPORunnerCfg):
    """Long-horizon PPO for learned Task-A Task/Skill decisions."""

    experiment_name = "tandem_atec_task_a_learned_hrl"
    max_iterations = 2000
    save_interval = 50
    clip_actions = 1.0

    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 1, 2, 3),
        valid_skill_ids=(0, 1, 2, 3, 4, 5),
        # Current frozen Skill options use their calibrated fixed commands;
        # these four packet parameters have no effect and must not contribute
        # fictitious PPO likelihood or entropy.
        active_continuous_dims=(),
        # Safe learned curriculum prior: begin with the validated traversal
        # option while retaining non-zero probability for specialization.
        task_prior_logits=(2.0, 0.0, 0.0, -1.0),
        skill_prior_logits=(0.0, 2.0, 0.0, -2.0, -2.0, 0.0),
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAForwardSlopePPORunnerCfg(TANDEMTaskAPPORunnerCfg):
    """Stage-1 HRL: learn general-versus-slope Task/Skill termination."""

    experiment_name = "tandem_atec_task_a_forward_slope_hrl"
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 1),
        valid_skill_ids=(1, 2),
        active_continuous_dims=(),
        task_prior_logits=(2.0, 0.0, -4.0, -4.0),
        skill_prior_logits=(-4.0, 2.0, 0.0, -4.0, -4.0, -4.0),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAFullTraversalPPORunnerCfg(TANDEMTaskAForwardSlopePPORunnerCfg):
    """Full Task-A PPO gate over forward/upward/downward terrain experts."""

    experiment_name = "tandem_atec_task_a_full_traversal_hrl"
    max_iterations = 500
    save_interval = 5
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 1),
        valid_skill_ids=(1, 5),
        active_continuous_dims=(),
        task_prior_logits=(2.0, 0.0, -4.0, -4.0),
        skill_prior_logits=(-4.0, 2.0, -4.0, -4.0, -4.0, 0.0),
        separate_terrain_task_trunk=True,
        separate_terrain_skill_trunk=True,
        # Deployment dwell fractions match the hierarchy observation: Task
        # dwell / 100 and Skill dwell / 50.
        task_min_dwell_fraction=0.04,
        task_max_dwell_fraction=0.12,
        skill_min_dwell_fraction=0.08,
        skill_max_dwell_fraction=0.24,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # The inherited zero entropy collapsed the selector to the aggressive
        # upward expert.  Keep modest categorical exploration during this
        # short gate curriculum.
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAFullRoutePPORunnerCfg(TANDEMTaskAFullTraversalPPORunnerCfg):
    """Learn long-route heading correction plus terrain traversal options."""

    experiment_name = "tandem_atec_task_a_full_route_hrl"
    max_iterations = 300
    save_interval = 25
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 1, 2),
        valid_skill_ids=(1, 3, 4, 5, 6),
        active_continuous_dims=(),
        task_prior_logits=(2.0, 0.0, 0.0, -4.0),
        skill_prior_logits=(-4.0, 2.0, -4.0, 0.0, 0.0, 0.0, 0.0),
        route_align_task_sign_invariant=True,
        route_align_skill_sign_equivariant=True,
        separate_task_decision_trunk=True,
        factorized_task_family=True,
        separate_route_skill_trunk=True,
        factorized_skill_family=True,
        coupled_task_skill_decisions=True,
        separate_terrain_task_trunk=True,
        separate_terrain_skill_trunk=True,
        # FullRoute uses Task/Skill dwell 4--48.  Hierarchy memory normalizes
        # Task dwell by 100 and Skill dwell by 50, respectively.  These
        # fractions match the environment's executable termination window.
        task_min_dwell_fraction=0.04,
        task_max_dwell_fraction=0.48,
        skill_min_dwell_fraction=0.08,
        skill_max_dwell_fraction=0.96,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAModularFullRoutePPORunnerCfg(
    TANDEMTaskAFullRoutePPORunnerCfg
):
    """Two-expert PPO upper policy for terrain and heading decomposition."""

    experiment_name = "tandem_atec_task_a_modular_full_route_hrl"
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 1, 2),
        valid_skill_ids=(1, 2, 3, 4, 5),
        active_continuous_dims=(),
        task_prior_logits=(2.0, 0.0, 0.0, -4.0),
        skill_prior_logits=(-4.0, 2.0, 0.0, 0.0, 0.0, 0.0),
        modular_task_a_experts=True,
    )


@configclass
class TANDEMTaskAModularDriveTurnPPORunnerCfg(
    TANDEMTaskAModularFullRoutePPORunnerCfg
):
    """Stage the learned expert gate on wide-yaw drive/turn decisions."""

    experiment_name = "tandem_atec_task_a_modular_drive_turn_hrl"
    max_iterations = 100
    save_interval = 10
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 2),
        valid_skill_ids=(1, 3, 4),
        active_continuous_dims=(),
        task_prior_logits=(1.0, -4.0, 1.0, -4.0),
        skill_prior_logits=(-4.0, 1.0, -4.0, 1.0, 1.0, -4.0),
        route_align_task_sign_invariant=True,
        modular_task_a_experts=True,
        skill_min_dwell_fraction=0.24,
    )


@configclass
class TANDEMTaskAYawCorrectionPPORunnerCfg(TANDEMTaskAFullRoutePPORunnerCfg):
    """Balanced learned selector for drive, left-turn, and right-turn options."""

    experiment_name = "tandem_atec_task_a_yaw_correction_hrl"
    max_iterations = 250
    save_interval = 25
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 2),
        valid_skill_ids=(1, 3, 4),
        active_continuous_dims=(),
        task_prior_logits=(1.0, -4.0, 1.0, -4.0),
        skill_prior_logits=(-4.0, 1.0, -4.0, 1.0, 1.0, -4.0),
        route_align_task_sign_invariant=True,
        route_align_skill_sign_equivariant=True,
        separate_task_decision_trunk=True,
        factorized_task_family=True,
        separate_route_skill_trunk=True,
        factorized_skill_family=True,
        separate_terrain_task_trunk=True,
        # Drive/turn curriculum uses min_skill_dwell=4 and the deployable
        # hierarchy observation normalizes skill dwell by 50.
        skill_min_dwell_fraction=0.08,
    )


@configclass
class TANDEMTaskATaskClassifierPPORunnerCfg(
    TANDEMTaskAYawCorrectionPPORunnerCfg
):
    """Dense Task-only curriculum with a one-step maximum dwell contract."""

    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(0, 2),
        valid_skill_ids=(1,),
        active_continuous_dims=(),
        task_prior_logits=(1.0, -4.0, 1.0, -4.0),
        skill_prior_logits=(-4.0, 1.0, -4.0, -4.0, -4.0, -4.0),
        route_align_task_sign_invariant=True,
        separate_task_decision_trunk=True,
        task_min_dwell_fraction=0.0,
        # Task-A hierarchy memory normalizes Task dwell by 100; the
        # classifier environment forces a decision at one step.
        task_max_dwell_fraction=0.01,
        skill_min_dwell_fraction=0.08,
    )


@configclass
class TANDEMTaskATerrainTaskClassifierPPORunnerCfg(
    TANDEMTaskAFullRoutePPORunnerCfg
):
    """Every-step PPO contract for the independent terrain Task branch."""

    experiment_name = "tandem_atec_task_a_terrain_task_classifier_hrl"
    max_iterations = 150
    # The binary selector moves along a sharp flat/adverse ROC curve; retain
    # short intervals so validation can choose a balanced learned checkpoint.
    save_interval = 5
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        # This runner is an isolated local-terrain binary classifier.  Route
        # alignment (Task 2) and specialist Skill choice are trained in their
        # own stages; leaving them enabled here leaks probability and credit
        # into branches that the classifier reward cannot identify.
        valid_task_ids=(0, 1),
        valid_skill_ids=(1,),
        active_continuous_dims=(),
        task_prior_logits=(2.0, 0.0, 0.0, -4.0),
        skill_prior_logits=(-4.0, 2.0, 0.0, 0.0, 0.0, 0.0),
        route_align_task_sign_invariant=True,
        route_align_skill_sign_equivariant=True,
        separate_task_decision_trunk=True,
        factorized_task_family=True,
        separate_route_skill_trunk=True,
        factorized_skill_family=True,
        separate_terrain_task_trunk=True,
        task_min_dwell_fraction=0.0,
        task_max_dwell_fraction=0.01,
        skill_min_dwell_fraction=0.24,
        skill_max_dwell_fraction=0.24,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # Binary Task exploration must remain alive long enough to learn the
        # minority adverse class instead of collapsing to ordinary traverse.
        entropy_coef=0.02,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMTaskAYawDirectionPPORunnerCfg(TANDEMTaskAYawCorrectionPPORunnerCfg):
    """Stage-1 categorical PPO for symmetric left/right direction choice."""

    experiment_name = "tandem_atec_task_a_yaw_direction_hrl"
    max_iterations = 150
    save_interval = 25
    policy = TANDEMHybridActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        valid_task_ids=(2,),
        valid_skill_ids=(3, 4),
        active_continuous_dims=(),
        task_prior_logits=(-4.0, -4.0, 1.0, -4.0),
        skill_prior_logits=(-4.0, -4.0, -4.0, 1.0, 1.0, -4.0),
    )


@configclass
class TANDEMUpperPrivilegedCriticPPORunnerCfg(
    TANDEMNavigationSkillPPORunnerCfg
):
    """Asymmetric actor-critic: only the critic sees the teacher target."""

    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    experiment_name = "tandem_navigation_skill_gate"


@configclass
class TANDEMLocomotionSkillPPORunnerCfg(TANDEMNavigationSkillPPORunnerCfg):
    experiment_name = "tandem_locomotion_skill_gate"
    save_interval = 64


@configclass
class TANDEMOperationalLocomotionPPORunnerCfg(
    TANDEMLocomotionSkillPPORunnerCfg
):
    """Low-noise scratch curriculum for learned leg unloading."""

    experiment_name = "tandem_operational_locomotion_skill"
    max_iterations = 300
    save_interval = 25
    clip_actions = 100.0

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.12,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMYawSymmetricLocomotionPPORunnerCfg(
    TANDEMOperationalLocomotionPPORunnerCfg
):
    """Scratch PPO for paired canonical yaw and phase-dependent unloading."""

    experiment_name = "tandem_yaw_symmetric_locomotion_skill"
    max_iterations = 400
    save_interval = 20
    clip_actions = 1.0

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.20,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMUnifiedLocomotionPPORunnerCfg(
    TANDEMYawSymmetricLocomotionPPORunnerCfg
):
    """PPO fine-tuning stage for the unified locomotion command manifold."""

    experiment_name = "tandem_unified_locomotion_skill"
    max_iterations = 500
    save_interval = 25
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.12,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMTaskARoughLocomotionPPORunnerCfg(
    TANDEMUnifiedLocomotionPPORunnerCfg
):
    """89-D terrain-aware lower PPO for Task-A rough stages."""

    experiment_name = "tandem_task_a_rough_locomotion_skill"
    max_iterations = 1200
    save_interval = 50
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.10,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMPureLegSkillPPORunnerCfg(TANDEMNavigationSkillPPORunnerCfg):
    """Asymmetric PPO for the 12-D transferable locomotion teacher."""

    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    max_iterations = 2000
    save_interval = 100
    experiment_name = "tandem_atec_pure_leg_skill"

    # Keep the 45-D/12-D rough actor isomorphic with the 53-D/16-D B2W actor
    # so semantic observation columns and output rows can be transferred.
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        # Public ATEC 45-D actors are trained and exported without online
        # observation normalization. Updating a new normalizer immediately
        # changes their input coordinates and destroys the transferred gait.
        actor_obs_normalization=False,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class TANDEMPureLegRoughPPORunnerCfg(TANDEMPureLegSkillPPORunnerCfg):
    """Public-style high-command rough-straight gait bootstrap."""

    max_iterations = 2000
    save_interval = 50
    experiment_name = "tandem_atec_pure_leg_rough_straight"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMWheelLegSkillPPORunnerCfg(TANDEMPureLegSkillPPORunnerCfg):
    """Asymmetric PPO for the transferred 16-D wheel-leg Skill."""

    max_iterations = 2000
    experiment_name = "tandem_atec_wheel_leg_skill"


@configclass
class TANDEMDirectWheelLegOmniPPORunnerCfg(TANDEMPureLegSkillPPORunnerCfg):
    """Teacher-free direct 12-leg plus 4-wheel omnidirectional PPO."""

    max_iterations = 1500
    save_interval = 50
    experiment_name = "tandem_atec_direct_wheel_leg_omni"
    # Public B2W PPO leaves the Gaussian action unprojected.  Inheriting the
    # PureLeg +/-1 wrapper clip collapsed all larger wheel targets to 5 rad/s
    # and destroyed differential/terrain authority.
    clip_actions = None

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class TANDEMDirectWheelLegRoughFineTunePPORunnerCfg(
    TANDEMDirectWheelLegOmniPPORunnerCfg
):
    """Low-noise stage transition that preserves the accepted flat actor.

    Public ATEC locomotion recipes reduce exploration and the PPO step size
    for short robust fine-tuning.  Reusing the scratch omni runner here left
    action std above 1.0 and catastrophically forgot flat velocity tracking.
    """

    max_iterations = 600
    save_interval = 50
    experiment_name = "tandem_atec_direct_wheel_leg_rough_finetune"

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.15,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.012,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMBoundedDirectWheelLegRoughPPORunnerCfg(
    TANDEMDirectWheelLegRoughFineTunePPORunnerCfg
):
    """Task-A rough PPO with a differentiably bounded action mean."""

    max_iterations = 1200
    save_interval = 50
    experiment_name = "tandem_atec_bounded_direct_wheel_leg_rough"
    clip_actions = 1.6

    policy = RslRlPpoActorCriticCfg(
        class_name="TANDEMBoundedMeanActorCritic",
        init_noise_std=0.10,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class TANDEMLogicB2WRoughOmniPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Exact Logic-TARS B2-W rough-omni PPO schedule."""

    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "tandem_logic_tars_b2w_rough_omni"
    clip_actions = 5.0
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WStairsUpFullTraversalPPORunnerCfg(
    TANDEMLogicB2WRoughOmniPPORunnerCfg
):
    """Exact public Task-A stair fine-tune schedule."""

    max_iterations = 800
    save_interval = 50
    experiment_name = "tandem_logic_tars_b2w_stairsup_full_traversal"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.15,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg(
    TANDEMLogicB2WStairsUpFullTraversalPPORunnerCfg
):
    """Same public specialized PPO schedule under a slope-specific log ABI."""

    experiment_name = "tandem_logic_tars_b2w_slope_bidirectional"


@configclass
class TANDEMLogicB2WUnifiedSlope243PPORunnerCfg(
    TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg
):
    """Slope-only PPO using the common 243-D actor checkpoint ABI."""

    max_iterations = 10
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_slope243"


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243PPORunnerCfg(
    TANDEMLogicB2WUnifiedSlope243PPORunnerCfg
):
    """Short regular-slope recovery with checkpoint-rich evaluation points."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243"


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243HeightResidualPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243PPORunnerCfg
):
    """PPO learns only the appended height-feedback input columns."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_heightresidual"
    algorithm = TANDEMAnchoredPPOCfg(
        anchor_kl_coef=0.05,
        actor_trainable_input_columns=tuple(range(53, 243)),
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243HeightResidualPPORunnerCfg
):
    """Short, predeclared screen for thresholded transient-risk shaping."""

    max_iterations = 5
    save_interval = 2
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_peakrisk"


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243StabilityResidualPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskPPORunnerCfg
):
    """Peak-risk residual using measured angular velocity, gravity, and terrain."""

    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_stabilityresidual"
    algorithm = TANDEMAnchoredPPOCfg(
        anchor_kl_coef=0.05,
        actor_trainable_input_columns=tuple(range(0, 6)) + tuple(range(53, 243)),
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalResidualPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243PeakRiskPPORunnerCfg
):
    """Source-exact feed-forward policy with learned bounded temporal recovery."""

    max_iterations = 10
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_temporalresidual"
    policy = TANDEMTemporalResidualActorCriticCfg(
        init_noise_std=0.15,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=64,
        rnn_num_layers=1,
        residual_scale=0.25,
    )
    algorithm = TANDEMAnchoredPPOCfg(
        anchor_kl_coef=0.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243TemporalResidualPPORunnerCfg
):
    """Short screen for episode peak-increment recurrent recovery."""

    max_iterations = 5
    save_interval = 2
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_temporalpeak"
    algorithm = TANDEMAnchoredPPOCfg(
        anchor_kl_coef=0.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243TemporalPeakPPORunnerCfg
):
    """One-shot screen for the predeclared front tilt-impact objective."""

    max_iterations = 5
    save_interval = 2
    experiment_name = "tandem_logic_tars_b2w_unified_slope_regular243_temporalimpact"


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactExposurePPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243TemporalImpactPPORunnerCfg
):
    """Horizon-corrected rollout covering the measured 6.6--8.5 s risk."""

    num_steps_per_env = 192
    max_iterations = 6
    save_interval = 2
    experiment_name = (
        "tandem_logic_tars_b2w_unified_slope_regular243_temporalimpact_exposure"
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoveryPPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243TemporalResidualPPORunnerCfg
):
    """Bounded recurrent residual trained on immediate symmetric recovery states."""

    num_steps_per_env = 64
    max_iterations = 8
    save_interval = 2
    experiment_name = (
        "tandem_logic_tars_b2w_unified_slope_regular243_attitude_recovery"
    )


@configclass
class TANDEMLogicB2WUnifiedSlopeRegular243RecoveryOutcomePPORunnerCfg(
    TANDEMLogicB2WUnifiedSlopeRegular243AttitudeRecoveryPPORunnerCfg
):
    """One registered PPO screen for an independent recovery outcome option."""

    experiment_name = (
        "tandem_logic_tars_b2w_unified_slope_regular243_recovery_outcome"
    )


@configclass
class TANDEMLogicB2WRoughTaskAPPORunnerCfg(
    TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg
):
    """Conservative public PPO fine-tune under a rough-specific log ABI."""

    experiment_name = "tandem_logic_tars_b2w_rough_taska"


@configclass
class TANDEMLogicB2WUnifiedTraversePPORunnerCfg(
    TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg
):
    """Conservative PPO continuation for the 243-D unified Traverse actor."""

    max_iterations = 800
    save_interval = 25
    experiment_name = "tandem_logic_tars_b2w_unified_traverse_taska"


@configclass
class TANDEMLogicB2WUnifiedTraverseFirstRiserPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraversePPORunnerCfg
):
    """Short checkpoint-rich stage for measured inverted-riser acquisition."""

    max_iterations = 100
    save_interval = 10
    experiment_name = "tandem_logic_tars_b2w_unified_traverse_first_riser"


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseFirstRiserPPORunnerCfg
):
    """Logic-TARS-style conservative continuation on official risers."""

    max_iterations = 100
    save_interval = 10
    experiment_name = "tandem_logic_tars_b2w_unified_traverse_official_riser"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.10,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfacePPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """Short fixed-rate continuation for rows 0--9 ForwardSurface."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_forward_surface"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfacePPORunnerCfg
):
    """Checkpoint-rich fixed-rate continuation for route-observable 246-D PPO."""

    experiment_name = "tandem_logic_tars_b2w_unified_forward_surface_route246"


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteRecoveryPPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg
):
    """Plain PPO for the materially different bilateral recovery objective."""

    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_route246_recovery"
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandPPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg
):
    """Short plain-PPO acquisition for paired moving-yaw commands."""

    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_canonical_mixed_command"
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandPPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalMixedCommandPPORunnerCfg
):
    """PPO on all commands with frozen-source KL on straight replay envs."""

    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command"
    )
    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
        ppo_env_partition_modulus=4,
        ppo_env_remainders=(0, 1, 2, 3),
        anchor_env_remainders=(0, 1),
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceCanonicalLegAnchoredWheelSafePPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandPPORunnerCfg
):
    """Protect source leg actions while PPO learns lower wheel commands."""

    max_iterations = 5
    save_interval = 2
    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_canonical_leganchored_wheelsafe"
    )
    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
        ppo_env_partition_modulus=4,
        ppo_env_remainders=(0, 1, 2, 3),
        anchor_env_remainders=(0, 1),
        anchor_action_indices=tuple(range(12)),
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceWheelOutputOnlyDenseSafePPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceCanonicalAnchoredCommandPPORunnerCfg
):
    """Freeze the actor trunk and leg rows; learn only four wheel rows."""

    max_iterations = 5
    save_interval = 2
    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_wheeloutputonly_densesafe"
    )
    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
        ppo_env_partition_modulus=4,
        ppo_env_remainders=(0, 1, 2, 3),
        anchor_env_remainders=(0, 1),
        anchor_action_indices=tuple(range(12)),
        actor_trainable_action_indices=(12, 13, 14, 15),
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteSymmetryPPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRoutePPORunnerCfg
):
    """Bounded route246 PPO with official RSL-RL left-right augmentation."""

    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry"
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            data_augmentation_func=(
                compute_forward_surface_route_left_right_symmetric_states
            ),
        ),
    )


@configclass
class TANDEMLogicB2WUnifiedForwardSurfaceRouteMirrorLossPPORunnerCfg(
    TANDEMLogicB2WUnifiedForwardSurfaceRouteSymmetryPPORunnerCfg
):
    """Short route246 continuation with a deliberately small mirror loss."""

    max_iterations = 10
    save_interval = 5
    experiment_name = (
        "tandem_logic_tars_b2w_unified_forward_surface_route246_mirrorloss"
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.01,
            data_augmentation_func=(
                compute_forward_surface_route_left_right_symmetric_states
            ),
        ),
    )


@configclass
class TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """Checkpoint-rich low-rate PPO for the 243-D canonical Turn bootstrap."""

    max_iterations = 20
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_turn_canonical"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WUnifiedTurnCanonicalDriftL1PPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short frozen-rate continuation for the evidence-targeted L1 stage."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_turn_canonical_drift_l1"


@configclass
class TANDEMLogicB2WUnifiedTerrainTurnRecoveryPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short fixed-rate PPO continuation for terrain-contact Turn recovery."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_turn_terrain_recovery"


@configclass
class TANDEMLogicB2WUnifiedTurnRecurrentCompatibilityPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Registration-only LSTM PPO spike preserving the 243-D/16-D ABI.

    This runner intentionally starts from scratch: the recurrent memory sits
    before the actor/critic MLPs, so the existing feed-forward checkpoints are
    not shape-compatible.  A one-iteration smoke may validate only the runner
    ABI and checkpoint serialization, never locomotion quality.
    """

    max_iterations = 1
    save_interval = 1
    experiment_name = "tandem_logic_tars_b2w_unified_turn_recurrent_compatibility"
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=0.10,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )


@configclass
class TANDEMLogicB2WUnifiedTurnPeakSafePPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short fresh-critic branch for the measured reset-transient safety tail."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_turn_peak_safe"


@configclass
class TANDEMLogicB2WUnifiedTurnHoldPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short low-rate PPO stage for command-conditioned braking and hold."""

    max_iterations = 20
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_turn_hold"


@configclass
class TANDEMLogicB2WUnifiedHoldPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Checkpoint-rich low-rate PPO for the separate learned Hold option."""

    max_iterations = 20
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_hold"


@configclass
class TANDEMLogicB2WUnifiedHoldTransitionRecoveryPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short fresh-critic Hold branch matched to incoming Turn velocities."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_hold_transition_recovery"


@configclass
class TANDEMLogicB2WUnifiedHoldLateralRecoveryPPORunnerCfg(
    TANDEMLogicB2WUnifiedTurnCanonicalAcquisitionPPORunnerCfg
):
    """Short fresh-critic branch for broad-reset lateral Hold recovery."""

    max_iterations = 15
    save_interval = 5
    experiment_name = "tandem_logic_tars_b2w_unified_hold_lateral_recovery"


@configclass
class TANDEMLogicB2WUnifiedHoldForwardBrakingPPORunnerCfg(
    TANDEMLogicB2WUnifiedHoldLateralRecoveryPPORunnerCfg
):
    """One short fixed-rate continuation for measured Forward entry speeds."""

    experiment_name = "tandem_logic_tars_b2w_unified_hold_forward_braking"


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserAnchoredPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """Conservative stair adaptation anchored to the validated nominal actor."""

    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseFixedAnchoredPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """Fixed low-rate PPO with a frozen source actor KL anchor."""

    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialRiserPartitionedPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """PPO on odd Stage-1 envs; frozen-source KL on even nominal envs."""

    algorithm = TANDEMAnchoredPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        anchor_kl_coef=2.5,
        ppo_env_partition_modulus=2,
        ppo_env_remainders=(1,),
        anchor_env_remainders=(0,),
    )


@configclass
class TANDEMLogicB2WUnifiedTraverseOfficialHardRiserPPORunnerCfg(
    TANDEMLogicB2WUnifiedTraverseOfficialRiserPPORunnerCfg
):
    """Low-drift PPO schedule for the evidence-defined 14--20 cm tail."""

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMLogicB2WStairsBidirectionalPPORunnerCfg(
    TANDEMLogicB2WSlopeBidirectionalPPORunnerCfg
):
    """Conservative public PPO schedule for one bidirectional stair Skill."""

    experiment_name = "tandem_logic_tars_b2w_stairs_bidirectional"


@configclass
class TANDEMLogicB2WStairsDownPPORunnerCfg(
    TANDEMLogicB2WStairsBidirectionalPPORunnerCfg
):
    """Same public PPO schedule under a descent-specific evidence root."""

    experiment_name = "tandem_logic_tars_b2w_stairs_down"


@configclass
class TANDEMHIMLocoHistoryPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """HIMLoco Go2W PPO schedule with an Isaac Lab history-MLP adapter."""

    num_steps_per_env = 48
    max_iterations = 20000
    save_interval = 1000
    experiment_name = "tandem_atec_official_b2w_himloco_stairs"
    clip_actions = 100.0
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="TANDEMHIMActorCritic",
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="TANDEMHIMPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMHIMLocoTransferPPORunnerCfg(TANDEMHIMLocoHistoryPPORunnerCfg):
    """B2-W warm-start adapter; source schedule remains the following stage."""

    experiment_name = "tandem_atec_official_b2w_himloco_transfer"
    save_interval = 25
    policy = RslRlPpoActorCriticCfg(
        class_name="TANDEMHIMActorCritic",
        init_noise_std=0.20,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="TANDEMHIMPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMPerceptiveHIMLocoTransferPPORunnerCfg(
    TANDEMHIMLocoTransferPPORunnerCfg
):
    """B2-W perceptive stair transfer preserving HIM PPO/estimator updates."""

    experiment_name = "tandem_atec_official_b2w_perceptive_himloco_stairs"
    policy = RslRlPpoActorCriticCfg(
        class_name="TANDEMPerceptiveHIMActorCritic",
        init_noise_std=0.20,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class TANDEMMJLabB2WStairsAdaptPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Low-noise PPO adaptation of the public 242-D B2-W stair actor."""

    num_steps_per_env = 48
    max_iterations = 2000
    save_interval = 25
    experiment_name = "tandem_atec_official_b2w_mjlab_stairs_adapt"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.08,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMDirectWheelLegRoughCurriculumPPORunnerCfg(
    TANDEMDirectWheelLegOmniPPORunnerCfg
):
    """Exploratory PPO stage for a single, explicitly gated rough level.

    This sits between the public scratch recipe (std 1.0, lr 1e-3) and the
    low-noise preservation stage above.  It is used only while every rollout
    is on the current curriculum level; later mixed-level hardening returns
    to the conservative fine-tune runner.
    """

    max_iterations = 1200
    save_interval = 25
    experiment_name = "tandem_atec_direct_wheel_leg_rough_curriculum"

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMDirectWheelLegRoughScratchPPORunnerCfg(
    TANDEMDirectWheelLegOmniPPORunnerCfg
):
    """Public Logic-TARS-style scratch PPO for diverse rough terrain."""

    max_iterations = 20000
    save_interval = 100
    experiment_name = "tandem_atec_direct_wheel_leg_rough_scratch"

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TANDEMWheelTeacherSkillPPORunnerCfg(TANDEMPureLegSkillPPORunnerCfg):
    """PPO for the 4-D learned wheel teacher stage."""

    max_iterations = 400
    save_interval = 50
    experiment_name = "tandem_atec_wheel_teacher_skill"


@configclass
class TANDEMStationaryGraspPPORunnerCfg(TANDEMNavigationSkillPPORunnerCfg):
    """Initial PPO contract for the seven-action stationary grasp gate."""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 600
    save_interval = 25
    experiment_name = "tandem_stationary_grasp"
    clip_actions = 1.0

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.35,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMResidualStationaryGraspPPORunnerCfg(
    TANDEMStationaryGraspPPORunnerCfg
):
    """Small-residual PPO initialized around a passing nominal controller."""

    max_iterations = 300
    save_interval = 25
    experiment_name = "tandem_stationary_grasp_residual"

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.15,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )


@configclass
class TANDEMResidualStaticPlacePPORunnerCfg(
    TANDEMResidualStationaryGraspPPORunnerCfg
):
    """One bounded residual cycle around the atomic-release C1 teacher."""

    max_iterations = 50
    save_interval = 10
    experiment_name = "tandem_static_place_residual"
