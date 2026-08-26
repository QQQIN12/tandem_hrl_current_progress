"""Convert a TorchScript actor into a shape-explicit partial PPO initializer."""

from __future__ import annotations

import argparse

import torch


parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

policy = torch.jit.load(args.policy, map_location="cpu").eval()
state = policy.state_dict()
required = {
    "actor.0.weight": (512, 45),
    "actor.0.bias": (512,),
    "actor.2.weight": (256, 512),
    "actor.2.bias": (256,),
    "actor.4.weight": (128, 256),
    "actor.4.bias": (128,),
    "actor.6.weight": (12, 128),
    "actor.6.bias": (12,),
}
missing = [key for key in required if key not in state]
wrong = {
    key: (tuple(state[key].shape), shape)
    for key, shape in required.items()
    if key in state and tuple(state[key].shape) != shape
}
if missing or wrong:
    raise RuntimeError(f"incompatible actor: missing={missing}, wrong={wrong}")

actor_state = {key: state[key].detach().cpu().clone() for key in required}
torch.save(
    {
        "model_state_dict": actor_state,
        "source": args.policy,
        "contract": "45D observation to 12D pure-leg actor",
    },
    args.output,
)
print(f"JIT_ACTOR_INIT_SAVED output={args.output} tensors={len(actor_state)}")
