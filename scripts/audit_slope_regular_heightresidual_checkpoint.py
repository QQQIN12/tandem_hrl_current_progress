"""Audit that height-residual PPO changed only appended actor input columns and critic."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--candidate',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
s=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict']; c=torch.load(a.candidate,map_location='cpu',weights_only=False)['model_state_dict']
first=(c['actor.0.weight']-s['actor.0.weight']).abs(); legacy=float(first[:,:53].max()); appended=float(first[:,53:].max()); appended_l1=float(first[:,53:].sum())
other_actor=max(float((c[k]-s[k]).abs().max()) for k in s if k.startswith('actor.') and k!='actor.0.weight')
noise_keys=[k for k in s if k in ('std','log_std')]; noise=max([float((c[k]-s[k]).abs().max()) for k in noise_keys] or [0.0])
critic=max(float((c[k]-s[k]).abs().max()) for k in s if k.startswith('critic.'))
passed=legacy==0 and appended>0 and appended_l1>0 and other_actor==0 and noise==0 and critic>0
d={'schema':'tandem.task_a.slope_regular_heightresidual_checkpoint_audit.v1','source':str(a.source),'candidate':str(a.candidate),'passed':passed,'actor_first_layer':{'legacy53_max_abs_delta':legacy,'appended190_max_abs_delta':appended,'appended190_l1_delta':appended_l1},'other_actor_max_abs_delta':other_actor,'action_noise_max_abs_delta':noise,'critic_max_abs_delta':critic,'interpretation_limit':'Parameter partition after one PPO update only; no behavior claim.'}
a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(d,indent=2)+'\n'); print(json.dumps(d))
if not passed: raise RuntimeError('height-residual checkpoint partition audit failed')
