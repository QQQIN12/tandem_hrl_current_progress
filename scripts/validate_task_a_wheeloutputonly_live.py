"""Live proof that actor optimization is restricted to the four wheel rows."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--task',default='TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0')
parser.add_argument('--out',type=Path,required=True)
AppLauncher.add_app_launcher_args(parser); args=parser.parse_args(); app=AppLauncher(args).app
import gymnasium as gym, torch  # noqa:E402
from rsl_rl.runners import OnPolicyRunner  # noqa:E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa:E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa:E402
import isaaclab_tasks,quadruped_arm.tasks  # noqa:E402,F401
cfg=load_cfg_from_registry(args.task,'env_cfg_entry_point'); rcfg=load_cfg_from_registry(args.task,'rsl_rl_cfg_entry_point')
cfg.scene.num_envs=64; cfg.seed=42
for n in ('logic_randomize_material','logic_randomize_base_mass','logic_randomize_other_mass','logic_randomize_com','logic_external_wrench','logic_randomize_gains','logic_push'): setattr(cfg.events,n,None)
raw=gym.make(args.task,cfg=cfg); env=RslRlVecEnvWrapper(raw,clip_actions=rcfg.clip_actions); runner=OnPolicyRunner(env,rcfg.to_dict(),log_dir=None,device=rcfg.device)
try:
 obs,_=env.reset(); alg=runner.alg; alg.set_anchor_from_current_policy(); policy=alg.policy
 linears=[m for m in policy.actor.modules() if isinstance(m,torch.nn.Linear)]; output=linears[-1]
 policy.zero_grad(set_to_none=True); x=policy.get_actor_obs(obs); y=policy.actor(x); y.sum().backward()
 wg=output.weight.grad; bg=output.bias.grad
 frozen_trunk=all(not p.requires_grad for m in linears[:-1] for p in m.parameters())
 leg_grad_max=float(wg[:12].abs().max()); wheel_grad_min=float(wg[12:].abs().sum(dim=1).min())
 leg_bias_grad_max=float(bg[:12].abs().max()); wheel_bias_grad_min=float(bg[12:].abs().min())
 reward=env.unwrapped.reward_manager.get_term_cfg('wheel_coordinate_dense')
 passed=(tuple(obs['policy'].shape)==(64,246) and tuple(obs['critic'].shape)==(64,243)
  and tuple(rcfg.algorithm.actor_trainable_action_indices)==(12,13,14,15) and frozen_trunk
  and leg_grad_max==0 and leg_bias_grad_max==0 and wheel_grad_min>0 and wheel_bias_grad_min>0
  and reward.func.__name__=='wheel_coordinate_l2' and float(reward.weight)==-0.01)
 p={'schema':'tandem.task_a.wheeloutputonly_live_contract.v1','task':args.task,'passed':passed,
  'policy_shape':list(obs['policy'].shape),'critic_shape':list(obs['critic'].shape),'action_dim':16,
  'actor_trainable_action_indices':list(rcfg.algorithm.actor_trainable_action_indices),
  'actor_trunk_frozen':frozen_trunk,'synthetic_gradient':{'leg_weight_max_abs':leg_grad_max,'wheel_weight_min_row_l1':wheel_grad_min,'leg_bias_max_abs':leg_bias_grad_max,'wheel_bias_min_abs':wheel_bias_grad_min},
  'dense_wheel_cost':{'function':reward.func.__name__,'weight':float(reward.weight)},
  'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'route_adapter':False,
  'interpretation_limit':'Optimizer structure contract only; no training or behavior claim.'}
 args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(p,indent=2)+'\n'); print('TASK_A_WHEELOUTPUTONLY_LIVE '+json.dumps(p),flush=True)
 if not passed: raise RuntimeError('wheel-output-only live contract failed')
finally: env.close(); app.close()
