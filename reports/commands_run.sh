#!/usr/bin/env bash
# Credentials are intentionally omitted. Run through the supplied local plink
# wrapper and the server password file; do not place credentials in this file.
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT"

# Source validation for the frozen adapter/action/smoke path.
"$ISAAC_PY" -m py_compile \
  source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/controllers/frozen_base_adapter.py \
  source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/mdp/actions.py \
  scripts/phase1_tandem_frozen_base_contract_smoke.py

# Seeded action-contract smoke; the local plink caller supplies the host key.
timeout 300s "$ISAAC_PY" scripts/phase1_tandem_frozen_base_contract_smoke.py \
  --num_envs 4 --num_steps 60 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Production frozen-base command regression; upper action is zero and the
# command bank is fixed. Credentials are intentionally omitted.
timeout 300s "$ISAAC_PY" scripts/phase1_tandem_frozen_base_command_regression.py \
  --num_envs 4 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Proper Kit/AppLauncher navigation config check. A plain interpreter import
# is invalid because pxr is provided by Kit.
timeout 180s "$ISAAC_PY" scripts/phase1_tandem_navigation_config_smoke.py \
  --num_envs 2 --num_steps 20 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Bounded TANDEM locomotion Skill PPO gate. The lower wheel executor is frozen
# by the task action contract; do not extend the iteration budget here.
timeout 600s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task TANDEM-HRL-LocomotionSkill-v0 --num_envs 32 --max_iterations 8 \
  --save_interval 8 --seed 42 --run_name frozen_base_leg_gate_8 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Student-only policy gate and explicit frozen-support fallback are evaluated
# with separate Kit processes; raw credentials are intentionally omitted.
timeout 360s "$ISAAC_PY" scripts/phase1_tandem_skill_policy_regression.py \
  --task TANDEM-HRL-FrozenBaseLocomotion-v0 --checkpoint <model_7.pt> \
  --num_envs 4 --steps 180 --only_scenario <scenario> \
  --out_dir reports/phase1/tandem_hrl_regression/policy_gate/<scenario> \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Upper HRL action graph: normalized command action (2 dims) plus a
# zero-dimensional frozen lower executor.
timeout 300s "$ISAAC_PY" scripts/phase1_tandem_upper_command_contract_smoke.py \
  --num_envs 4 --steps 180 --release_steps 120 \
  --out_dir reports/phase1/tandem_hrl_regression/upper_command_contract \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Registration and lower-contract regression after adding the upper task.
timeout 180s "$ISAAC_PY" scripts/phase1_tandem_task_registration_smoke.py \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 240s "$ISAAC_PY" scripts/phase1_tandem_frozen_base_contract_smoke.py \
  --num_envs 4 --num_steps 60 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Bounded upper command PPO gate and independent student-only replay.
timeout 600s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task TANDEM-HRL-UpperNavigationSkill-v0 --num_envs 32 \
  --max_iterations 8 --save_interval 8 --seed 42 \
  --run_name upper_command_gate_8 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 360s "$ISAAC_PY" scripts/phase1_tandem_upper_policy_regression.py \
  --checkpoint logs/rsl_rl/tandem_navigation_skill_gate/<timestamp>_upper_command_gate_8/model_7.pt \
  --num_envs 4 --steps 180 \
  --out_dir reports/phase1/tandem_hrl_regression/policy_gate/upper_command_gate_8 \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Upper teacher-target registration, bounded PPO, and independent student replay.
timeout 180s "$ISAAC_PY" scripts/phase1_tandem_task_registration_smoke.py \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 600s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task TANDEM-HRL-UpperTeacherNavigationSkill-v0 --num_envs 32 \
  --max_iterations 8 --save_interval 8 --seed 42 \
  --run_name upper_teacher_gate_8 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 360s "$ISAAC_PY" scripts/phase1_tandem_upper_policy_regression.py \
  --task TANDEM-HRL-UpperTeacherNavigationSkill-v0 \
  --checkpoint logs/rsl_rl/tandem_navigation_skill_gate/<timestamp>_upper_teacher_gate_8/model_7.pt \
  --num_envs 4 --steps 180 \
  --out_dir reports/phase1/tandem_hrl_regression/policy_gate/upper_teacher_gate_8 \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Direct analytic teacher through the same deployable two-dimensional action path.
timeout 360s "$ISAAC_PY" scripts/phase1_tandem_upper_teacher_rollout.py \
  --task TANDEM-HRL-UpperTeacherNavigationSkill-v0 --num_envs 4 --steps 180 \
  --out_dir reports/phase1/tandem_hrl_regression/upper_teacher_rollout \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit

# Asymmetric actor-critic: actor sees policy state; critic sees policy state
# plus the 2D teacher target.  The teacher never writes an action.
timeout 180s "$ISAAC_PY" scripts/phase1_tandem_task_registration_smoke.py \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 240s "$ISAAC_PY" scripts/phase1_tandem_upper_command_contract_smoke.py \
  --task TANDEM-HRL-UpperPrivilegedCriticNavigationSkill-v0 --num_envs 2 \
  --steps 20 --release_steps 10 --only_scenario forward \
  --out_dir reports/phase1/tandem_hrl_regression/upper_privileged_critic_contract \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 600s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task TANDEM-HRL-UpperPrivilegedCriticNavigationSkill-v0 --num_envs 32 \
  --max_iterations 8 --save_interval 8 --seed 42 \
  --run_name upper_privileged_critic_gate_8 --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
timeout 360s "$ISAAC_PY" scripts/phase1_tandem_upper_policy_regression.py \
  --task TANDEM-HRL-UpperPrivilegedCriticNavigationSkill-v0 \
  --checkpoint logs/rsl_rl/tandem_navigation_skill_gate/<timestamp>_upper_privileged_critic_gate_8/model_7.pt \
  --num_envs 4 --steps 180 \
  --out_dir reports/phase1/tandem_hrl_regression/policy_gate/upper_privileged_critic_gate_8 \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit
