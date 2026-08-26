"""Verify that training changed only wheel actor rows plus critic tensors."""
import argparse,json
from pathlib import Path
import torch
p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--candidate',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
s=torch.load(a.source,map_location='cpu',weights_only=False)['model_state_dict']; c=torch.load(a.candidate,map_location='cpu',weights_only=False)['model_state_dict']
actor_keys=sorted(k for k in s if k.startswith('actor.'))
head_w=next(k for k in actor_keys if k.endswith('.weight') and s[k].ndim==2 and s[k].shape[0]==16)
head_b=head_w[:-6]+'bias'
noise_key='std' if 'std' in s else 'log_std'
trunk=[k for k in actor_keys if k not in (head_w,head_b)]
def m(keys): return max((float((c[k]-s[k]).abs().max()) for k in keys),default=0.0)
trunk_max=m(trunk); leg_w=float((c[head_w][:12]-s[head_w][:12]).abs().max()); wheel_w=float((c[head_w][12:]-s[head_w][12:]).abs().max())
leg_b=float((c[head_b][:12]-s[head_b][:12]).abs().max()); wheel_b=float((c[head_b][12:]-s[head_b][12:]).abs().max())
leg_n=float((c[noise_key][:12]-s[noise_key][:12]).abs().max()); wheel_n=float((c[noise_key][12:]-s[noise_key][12:]).abs().max())
critic_keys=[k for k in s if k.startswith('critic.')]; critic_max=m(critic_keys)
passed=(trunk_max==0 and leg_w==0 and leg_b==0 and leg_n==0 and max(wheel_w,wheel_b,wheel_n)>0 and critic_max>0)
d={'schema':'tandem.task_a.wheeloutputonly_checkpoint_audit.v1','source':str(a.source),'candidate':str(a.candidate),'passed':passed,
 'head_weight_key':head_w,'head_bias_key':head_b,'noise_key':noise_key,
 'max_abs_delta':{'actor_trunk':trunk_max,'leg_head_weight':leg_w,'wheel_head_weight':wheel_w,'leg_head_bias':leg_b,'wheel_head_bias':wheel_b,'leg_noise':leg_n,'wheel_noise':wheel_n,'critic':critic_max},
 'allowed_actor_changes':['wheel output rows 12-15','wheel noise rows 12-15'],'interpretation_limit':'Parameter-scope proof only; no behavior or Skill claim.'}
a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(d,indent=2)+'\n'); print(json.dumps(d,indent=2)); raise SystemExit(0 if passed else 98)
