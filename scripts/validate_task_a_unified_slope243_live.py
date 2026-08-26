"""Live common-contract and exact 53-to-243 migration proof for SlopeTraversal."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--task',default='TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243Skill-v0'); p.add_argument('--source',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--checkpoint_out',type=Path); AppLauncher.add_app_launcher_args(p); a=p.parse_args(); app=AppLauncher(a).app
import gymnasium as gym,torch,torch.nn.functional as F  # noqa:E402
from rsl_rl.runners import OnPolicyRunner  # noqa:E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa:E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa:E402
import isaaclab_tasks,quadruped_arm.tasks  # noqa:E402,F401
cfg=load_cfg_from_registry(a.task,'env_cfg_entry_point'); rcfg=load_cfg_from_registry(a.task,'rsl_rl_cfg_entry_point'); cfg.scene.num_envs=64; cfg.seed=42
for n in ('logic_randomize_material','logic_randomize_base_mass','logic_randomize_other_mass','logic_randomize_com','logic_external_wrench','logic_randomize_gains','logic_push'): setattr(cfg.events,n,None)
raw=gym.make(a.task,cfg=cfg); env=RslRlVecEnvWrapper(raw,clip_actions=rcfg.clip_actions); runner=OnPolicyRunner(env,rcfg.to_dict(),log_dir=None,device=rcfg.device)
try:
 obs,_=env.reset(); policy=runner.alg.policy; source=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict']; target=policy.state_dict()
 copied=[]
 for k,v in source.items():
  if k not in target: continue
  if k=='actor.0.weight' and v.shape==(512,53) and target[k].shape==(512,243):
   target[k].zero_(); target[k][:,:53]=v; copied.append('actor.0.weight:53-to-243-zero190')
  elif v.shape==target[k].shape: target[k].copy_(v); copied.append(k)
 first53_parameter_error=float((target['actor.0.weight'][:,:53].cpu()-source['actor.0.weight']).abs().max())
 appended_parameter_max=float(target['actor.0.weight'][:,53:].abs().max())
 other_actor_parameter_error=max(float((target[k].cpu()-source[k]).abs().max()) for k in source if k.startswith('actor.') and k!='actor.0.weight')
 policy.load_state_dict(target)
 g=torch.Generator().manual_seed(20260825); x53=torch.randn(1024,53,generator=g)*0.25; x243=torch.cat((x53,torch.zeros(1024,190)),dim=1)
 def old_actor(x):
  for i in (0,2,4): x=F.elu(x@source[f'actor.{i}.weight'].T+source[f'actor.{i}.bias'])
  return x@source['actor.6.weight'].T+source['actor.6.bias']
 with torch.inference_mode(): old=old_actor(x53); new=policy.actor(x243.to(next(policy.parameters()).device)).cpu(); action=policy.act_inference(obs)
 err=float((old-new).abs().max()); leg=env.unwrapped.action_manager.get_term('leg_pos'); wheel=env.unwrapped.action_manager.get_term('wheel_vel')
 passed=(tuple(obs['policy'].shape)==(64,243) and tuple(obs['critic'].shape)==(64,243) and tuple(action.shape)==(64,16) and err<=1e-5
  and first53_parameter_error==0 and appended_parameter_max==0 and other_actor_parameter_error==0
  and type(leg).__name__=='TANDEMCanonicalYawLegPositionAction' and type(wheel).__name__=='TANDEMCanonicalYawWheelVelocityAction'
  and list(source['actor.0.weight'].shape)==[512,53] and list(source['critic.0.weight'].shape)==[512,243])
 if passed and a.checkpoint_out is not None:
  a.checkpoint_out.parent.mkdir(parents=True,exist_ok=True)
  runner.save(str(a.checkpoint_out),infos={'migration':'copy_first53_zero_height_feedback190','source_checkpoint':str(a.source),'learned_updates':0})
 d={'schema':'tandem.task_a.unified_slope243_live_contract.v1','task':a.task,'source_checkpoint':str(a.source),'migrated_checkpoint':str(a.checkpoint_out) if a.checkpoint_out else None,'learned_updates':0,'passed':passed,
  'source_shapes':{'actor_input':list(source['actor.0.weight'].shape),'critic_input':list(source['critic.0.weight'].shape),'action_output':list(source['actor.6.weight'].shape)},
  'target_shapes':{'policy':list(obs['policy'].shape),'critic':list(obs['critic'].shape),'action':list(action.shape)},'migration':{'copied_first53':True,'zero_appended_columns':190,'first53_parameter_max_error':first53_parameter_error,'appended_parameter_max_abs':appended_parameter_max,'other_actor_parameter_max_error':other_actor_parameter_error,'synthetic_samples':1024,'cross_device_max_abs_action_error':err,'cross_device_tolerance':1e-5},
  'action_terms':[type(leg).__name__,type(wheel).__name__],'control_hz':50,'official_wheel_scale':5.0,'terrain_label_observation':False,'scripted_fsm':False,'accepted':False,'interpretation_limit':'Contract and initialization equivalence only; legacy behavior is not yet revalidated under the new environment.'}
 a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(d,indent=2)+'\n'); print('TASK_A_UNIFIED_SLOPE243_LIVE '+json.dumps(d),flush=True)
 if not passed: raise RuntimeError('unified slope243 live contract failed')
finally: env.close(); app.close()
