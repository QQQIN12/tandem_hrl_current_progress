"""Live optimizer and initialization proof for regular-slope height residual PPO."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--task',default='TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0'); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True); AppLauncher.add_app_launcher_args(p); a=p.parse_args(); app=AppLauncher(a).app
import gymnasium as gym,torch  # noqa:E402
from rsl_rl.runners import OnPolicyRunner  # noqa:E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa:E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa:E402
import isaaclab_tasks,quadruped_arm.tasks  # noqa:E402,F401
cfg=load_cfg_from_registry(a.task,'env_cfg_entry_point'); rcfg=load_cfg_from_registry(a.task,'rsl_rl_cfg_entry_point'); cfg.scene.num_envs=64; cfg.seed=42
for n in ('logic_randomize_material','logic_randomize_base_mass','logic_randomize_other_mass','logic_randomize_com','logic_external_wrench','logic_randomize_gains','logic_push'): setattr(cfg.events,n,None)
raw=gym.make(a.task,cfg=cfg); env=RslRlVecEnvWrapper(raw,clip_actions=rcfg.clip_actions); runner=OnPolicyRunner(env,rcfg.to_dict(),log_dir=None,device=rcfg.device)
try:
 obs,_=env.reset(); alg=runner.alg; policy=alg.policy; source=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict']; target=policy.state_dict()
 for k,v in source.items():
  if k not in target: continue
  if k=='actor.0.weight' and v.shape==(512,53) and target[k].shape==(512,243): target[k].zero_(); target[k][:,:53]=v
  elif v.shape==target[k].shape: target[k].copy_(v)
 first53_error=float((target['actor.0.weight'][:,:53].cpu()-source['actor.0.weight']).abs().max()); appended_max=float(target['actor.0.weight'][:,53:].abs().max()); other_actor_error=max(float((target[k].cpu()-source[k]).abs().max()) for k in source if k.startswith('actor.') and k!='actor.0.weight')
 policy.load_state_dict(target); alg.set_anchor_from_current_policy(); linears=[m for m in policy.actor.modules() if isinstance(m,torch.nn.Linear)]; first=linears[0]
 policy.zero_grad(set_to_none=True); x=policy.get_actor_obs(obs); policy.actor(x).sum().backward(); grad=first.weight.grad
 legacy_grad_max=float(grad[:,:53].abs().max()); appended_grad_l1=float(grad[:,53:].abs().sum())
 other_actor_frozen=all(not p.requires_grad for m in linears[1:] for p in m.parameters()) and first.bias is not None and not first.bias.requires_grad
 noise=getattr(policy,'std',None); noise=noise if noise is not None else getattr(policy,'log_std',None); noise_frozen=noise is None or not noise.requires_grad
 critic_trainable=all(p.requires_grad for p in policy.critic.parameters())
 expected=tuple(range(53,243)); subterrain_names=tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
 passed=(tuple(obs['policy'].shape)==(64,243) and tuple(obs['critic'].shape)==(64,243) and tuple(rcfg.algorithm.actor_trainable_input_columns)==expected and first53_error==0 and appended_max==0 and other_actor_error==0 and legacy_grad_max==0 and appended_grad_l1>0 and other_actor_frozen and noise_frozen and critic_trainable and subterrain_names==('slope_regular',) and float(rcfg.algorithm.anchor_kl_coef)==0.05)
 d={'schema':'tandem.task_a.slope_regular_heightresidual_live_contract.v1','task':a.task,'source_checkpoint':str(a.source),'passed':passed,'policy_shape':list(obs['policy'].shape),'critic_shape':list(obs['critic'].shape),'action_dim':16,'initialization':{'first53_max_error':first53_error,'appended190_max_abs':appended_max,'other_actor_max_error':other_actor_error},'optimizer':{'trainable_input_columns':[53,242],'trainable_input_column_count':190,'legacy_column_gradient_max_abs':legacy_grad_max,'appended_column_gradient_l1':appended_grad_l1,'other_actor_frozen':other_actor_frozen,'noise_frozen':noise_frozen,'critic_trainable':critic_trainable,'anchor_kl_coef':float(rcfg.algorithm.anchor_kl_coef)},'terrain_subterrains':list(subterrain_names),'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'accepted':False,'interpretation_limit':'Initialization and optimizer partition only; no training or behavior claim.'}
 a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(d,indent=2)+'\n'); print('TASK_A_SLOPE_REGULAR_HEIGHTRESIDUAL_LIVE '+json.dumps(d),flush=True)
 if not passed: raise RuntimeError('slope regular height-residual live contract failed')
finally: env.close(); app.close()
