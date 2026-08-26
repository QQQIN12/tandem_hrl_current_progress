"""Measure whether deployable Task-A height features identify terrain Skills."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-v0"
)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--stride", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_json", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


def balanced_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    result = {"accuracy": float((prediction == target).float().mean().item())}
    recalls = []
    for cls in range(3):
        mask = target == cls
        recall = float((prediction[mask] == cls).float().mean().item()) if mask.any() else 0.0
        result[f"class_{cls}_recall"] = recall
        recalls.append(recall)
    result["balanced_accuracy"] = sum(recalls) / 3.0
    return result


def fit_and_score(
    features: torch.Tensor,
    target: torch.Tensor,
    levels: torch.Tensor,
) -> dict:
    # Hold out whole terrain rows, not random frames from the same rows.
    train_levels = torch.tensor((0, 2, 3, 6, 7, 10, 11, 14), device=levels.device)
    train_mask = (levels[:, None] == train_levels[None, :]).any(dim=1)
    test_mask = ~train_mask
    mean = features[train_mask].mean(dim=0, keepdim=True)
    std = features[train_mask].std(dim=0, keepdim=True).clamp_min(1.0e-4)
    x = (features - mean) / std
    model = nn.Sequential(
        nn.Linear(features.shape[1], 64),
        nn.ELU(),
        nn.Linear(64, 64),
        nn.ELU(),
        nn.Linear(64, 3),
    ).to(features.device)
    counts = torch.bincount(target[train_mask], minlength=3).float().clamp_min(1.0)
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / counts)
    optimizer = torch.optim.Adam(model.parameters(), lr=3.0e-3)
    for _ in range(250):
        logits = model(x[train_mask])
        loss = criterion(logits, target[train_mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        train_pred = model(x[train_mask]).argmax(dim=1)
        test_pred = model(x[test_mask]).argmax(dim=1)
    return {
        "train_samples": int(train_mask.sum().item()),
        "test_samples": int(test_mask.sum().item()),
        "train": balanced_metrics(train_pred, target[train_mask]),
        "heldout_levels": balanced_metrics(test_pred, target[test_mask]),
    }


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.seed = int(args.seed)
cfg.scene.num_envs = int(args.num_envs)
raw_env = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base = env.unwrapped

pooled_rows = []
gradient_rows = []
target_rows = []
level_rows = []
range_rows = []
obs = env.get_observations()
for step in range(int(args.steps)):
    with torch.inference_mode():
        action = policy(obs)
        if step % int(args.stride) == 0:
            raw_actor_obs = policy_nn.get_actor_obs(obs)
            pooled = raw_actor_obs[:, 68:84]
            hits = base.scene["height_scanner"].data.ray_hits_w[..., 2]
            relative = (
                base.scene["robot"].data.root_pos_w[:, 2, None, None]
                - hits.reshape(base.num_envs, 17, 11)
            )
            relative = torch.nan_to_num(
                relative, nan=0.0, posinf=2.0, neginf=-2.0
            ).clamp(-1.0, 2.0)
            profile = torch.nanmedian(relative, dim=2).values
            gradient = (profile[:, 1:] - profile[:, :-1]).clamp(-1.0, 1.0)
            height_range = profile.amax(dim=1) - profile.amin(dim=1)
            levels = base.scene.terrain.terrain_levels.reshape(-1).long()
            adverse = height_range > 0.05
            target = torch.zeros_like(levels)
            target[(levels >= 6) & (levels <= 9) & adverse] = 1
            target[(levels >= 10) & (levels <= 13) & adverse] = 2
            pooled_rows.append(pooled.clone())
            gradient_rows.append(gradient.clone())
            target_rows.append(target.clone())
            level_rows.append(levels.clone())
            range_rows.append(height_range.clone())
        obs, _, dones, _ = env.step(action)
        policy_nn.reset(dones)

pooled = torch.cat(pooled_rows)
gradient = torch.cat(gradient_rows)
target = torch.cat(target_rows)
levels = torch.cat(level_rows)
height_range = torch.cat(range_rows)
report = {
    "samples": int(target.numel()),
    "target_counts": torch.bincount(target, minlength=3).cpu().tolist(),
    "pooled_16d": fit_and_score(pooled, target, levels),
    "longitudinal_gradient_16d": fit_and_score(gradient, target, levels),
    "per_level": {},
}
for level in range(15):
    mask = levels == level
    if mask.any():
        values = height_range[mask]
        report["per_level"][str(level)] = {
            "samples": int(mask.sum().item()),
            "adverse_fraction": float((values > 0.05).float().mean().item()),
            "height_range_mean": float(values.mean().item()),
            "height_range_p50": float(values.quantile(0.50).item()),
            "height_range_p90": float(values.quantile(0.90).item()),
        }
args.out_json.parent.mkdir(parents=True, exist_ok=True)
args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
env.close()
app.close()
