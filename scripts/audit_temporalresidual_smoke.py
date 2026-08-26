"""Checkpoint-only smoke audit for the recurrent residual partition."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--candidate',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
s=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict']; c=torch.load(a.candidate,map_location='cpu',weights_only=False)['model_state_dict']
actor_error=max(float((c['base_actor.'+k[len('actor.'):]]-v).abs().max()) for k,v in s.items() if k.startswith('actor.'))
critic_error=max(float((c['base_critic.'+k[len('critic.'):]]-v).abs().max()) for k,v in s.items() if k.startswith('critic.'))
std_error=float((c['std']-s['std']).abs().max())
residual_actor_max=max(float(c['residual_actor.weight'].abs().max()),float(c['residual_actor.bias'].abs().max()))
residual_critic_max=max(float(c['residual_critic.weight'].abs().max()),float(c['residual_critic.bias'].abs().max()))
memory_keys=[k for k in c if k.startswith('memory_a.') or k.startswith('memory_c.')]
passed=actor_error==0 and critic_error==0 and std_error==0 and residual_actor_max>0 and residual_critic_max>0 and bool(memory_keys)
d={'schema':'tandem.task_a.slope_regular_temporalresidual_smoke_parameter_audit.v1','passed':passed,'source':str(a.source),'candidate':str(a.candidate),'base_actor_max_error':actor_error,'base_critic_max_error':critic_error,'noise_max_error':std_error,'residual_actor_parameter_max_abs':residual_actor_max,'residual_critic_parameter_max_abs':residual_critic_max,'memory_key_count':len(memory_keys),'interpretation_limit':'One-update partition and serialization only; no behavior claim.'}
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d));raise SystemExit(0 if passed else 1)
