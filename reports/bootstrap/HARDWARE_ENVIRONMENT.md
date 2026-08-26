# Phase B hardware and runtime audit

- Audit timestamp: 2026-08-18T22:29:25+08:00
- Host: gpufree-container
- OS: Ubuntu 24.04.3 LTS (Noble Numbat)
- Kernel: Linux 5.15.0-168-generic x86_64 GNU/Linux
- GPU: NVIDIA L40, 46068 MiB
- NVIDIA driver: 580.126.09
- Data mount: /root/gpufree-data (ext4, about 98 GiB, writable)
- Isaac Lab root: /workspace/isaaclab
- Isaac Python: /workspace/isaaclab/_isaac_sim/python.sh
- System Python: Python 3.12.3
- ROS 2 CLI in the training shell: not available; ROS is kept out of this shell per runbook

No Isaac Sim, Isaac Lab, PyTorch, CUDA, RSL-RL, or ROS package was upgraded.
