"""Live continuation contract for temporal peak-increment recovery."""
from __future__ import annotations
import argparse,json,traceback
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--task',default='TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalPeakSkill-v0');p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
import gymnasium as gym,torch  # noqa:E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa:E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa:E402
from rsl_rl.runners import OnPolicyRunner  # noqa:E402
import rsl_rl.runners.on_policy_runner as runner_module  # noqa:E402
import isaaclab_tasks,quadruped_arm.tasks  # noqa:E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.anchored_ppo import TANDEMAnchoredPPO  # noqa:E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.temporal_residual_actor_critic import TANDEMTemporalResidualActorCritic  # noqa:E402
runner_module.TANDEMAnchoredPPO=TANDEMAnchoredPPO;runner_module.TANDEMTemporalResidualActorCritic=TANDEMTemporalResidualActorCritic
cfg=load_cfg_from_registry(a.task,'env_cfg_entry_point');rcfg=load_cfg_from_registry(a.task,'rsl_rl_cfg_entry_point');cfg.scene.num_envs=64;cfg.seed=42
for n in ('logic_randomize_material','logic_randomize_base_mass','logic_randomize_other_mass','logic_randomize_com','logic_external_wrench','logic_randomize_gains','logic_push'):setattr(cfg.events,n,None)
raw=gym.make(a.task,cfg=cfg);env=RslRlVecEnvWrapper(raw,clip_actions=rcfg.clip_actions);runner=OnPolicyRunner(env,rcfg.to_dict(),log_dir=None,device=rcfg.device)
try:
 obs,_=env.reset();policy=runner.alg.policy;source=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict'];policy.load_state_dict(source);loaded=policy.state_dict()
 source_error=max(float((loaded[k].cpu()-v).abs().max()) for k,v in source.items())
 base_frozen=all(not p.requires_grad for p in policy.base_actor.parameters()) and all(not p.requires_grad for p in policy.base_critic.parameters()) and not policy.std.requires_grad
 temporal_trainable=all(p.requires_grad for p in policy.memory_a.parameters()) and all(p.requires_grad for p in policy.memory_c.parameters()) and all(p.requires_grad for p in policy.residual_actor.parameters()) and all(p.requires_grad for p in policy.residual_critic.parameters())
 peak=cfg.rewards.slope_tilt_peak_increment;yaw=cfg.rewards.slope_route_yaw_excess
 passed=(source_error==0 and policy.is_recurrent and tuple(obs['policy'].shape)==(64,243) and base_frozen and temporal_trainable and cfg.rewards.slope_tilt_excess is None and float(peak.weight)==-500.0 and peak.params=={'threshold_rad':0.5,'maximum_rad':1.0} and float(yaw.weight)==-5.0 and float(policy.residual_scale)==0.25 and float(rcfg.algorithm.anchor_kl_coef)==0.0)
 d={'schema':'tandem.task_a.slope_regular_temporalpeak_live_contract.v1','passed':passed,'task':a.task,'source_checkpoint':str(a.source),'source_state_max_error':source_error,'policy_shape':list(obs['policy'].shape),'critic_shape':list(obs['critic'].shape),'is_recurrent':bool(policy.is_recurrent),'base_and_noise_frozen':base_frozen,'temporal_actor_and_critic_trainable':temporal_trainable,'step_dense_tilt_term_removed':cfg.rewards.slope_tilt_excess is None,'peak_increment':{'weight':float(peak.weight),'params':peak.params},'yaw_excess':{'weight':float(yaw.weight),'params':yaw.params},'residual_scale':float(policy.residual_scale),'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'accepted':False,'interpretation_limit':'Continuation and reward contract only; no behavior claim.'}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(d,indent=2)+'\n');print('TASK_A_SLOPE_TEMPORALPEAK_LIVE '+json.dumps(d),flush=True)
 if not passed:raise RuntimeError('temporal peak live contract failed')
except BaseException as exc:
 d={'schema':'tandem.task_a.slope_regular_temporalpeak_live_contract.v1','passed':False,'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()};a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)
finally:env.close();app.close()
