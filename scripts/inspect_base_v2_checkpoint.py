#!/usr/bin/env python3
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
state = checkpoint["model_state_dict"]
for key, value in state.items():
    print(f"{key}\t{tuple(value.shape)}\t{value.dtype}")
