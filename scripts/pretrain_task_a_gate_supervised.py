"""Supervised warm-start for the deployable Task-A Task/Skill gate.

Terrain level is used only to build training labels.  Both classifier trunks
receive the same deployable local-height features used by the PPO actor.
The output is a normal RSL-RL checkpoint that can be resumed by PPO.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-v0"
)
parser.add_argument("--source_checkpoint", type=Path, required=True)
parser.add_argument("--output_checkpoint", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--collect_steps", type=int, default=400)
parser.add_argument("--collect_stride", type=int, default=2)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=2048)
parser.add_argument("--learning_rate", type=float, default=1.0e-3)
parser.add_argument("--direction_min_change", type=float, default=0.035)
parser.add_argument("--direction_min_coherence", type=float, default=0.55)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


TASK_COLUMNS = (0, 1)
SKILL_COLUMNS = (1, 5, 6)


def targets_from_features(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build local capability labels from the deployable height profile.

    Fixed terrain rows are not valid direction labels because every pyramid
    row contains both directions.  The source-order sign-to-Skill mapping is
    calibrated from forced-Skill qualification, not checkpoint names.
    """

    gradient = features[:, 68:84]
    signed_change = gradient.sum(dim=1)
    variation = gradient.abs().sum(dim=1)
    coherence = signed_change.abs() / variation.clamp_min(1.0e-6)
    structured = (
        signed_change.abs() >= float(args.direction_min_change)
    ) & (coherence >= float(args.direction_min_coherence))
    rising = structured & (signed_change < 0.0)
    falling = structured & (signed_change > 0.0)
    task = structured.long()
    skill = torch.zeros_like(task)
    # Positive signed change is handled by Skill 5; negative by Skill 6.
    skill[falling] = 1
    skill[rising] = 2
    return task, skill


def balanced_weights(target: torch.Tensor, classes: int) -> torch.Tensor:
    counts = torch.bincount(target, minlength=classes).float().clamp_min(1.0)
    weights = counts.sum() / (float(classes) * counts)
    return weights / weights.mean()


torch.manual_seed(int(args.seed))
cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.seed = int(args.seed)
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.terrain.max_init_terrain_level = 14
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.source_checkpoint.resolve()), load_optimizer=False)
policy = runner.alg.policy
base = env.unwrapped

required = (
    "terrain_task_actor",
    "terrain_task_decision_head",
    "terrain_task_actor_obs_normalizer",
    "terrain_skill_actor",
    "terrain_skill_decision_head",
    "terrain_skill_actor_obs_normalizer",
)
missing = [name for name in required if not hasattr(policy, name)]
if missing:
    raise RuntimeError(f"Checkpoint policy lacks terrain gate modules: {missing}")
if int(policy.SKILL_DIM) != 7:
    raise RuntimeError(f"Supervised gate expects the 7-Skill layout, got {policy.SKILL_DIM}")

features: list[torch.Tensor] = []
task_targets: list[torch.Tensor] = []
skill_targets: list[torch.Tensor] = []
level_targets: list[torch.Tensor] = []

try:
    terrain = base.scene.terrain
    assigned = torch.arange(base.num_envs, device=base.device, dtype=torch.long) % 15
    assigned = assigned.to(terrain.terrain_levels.dtype)
    terrain.terrain_levels[:] = assigned
    terrain.env_origins[:] = terrain.terrain_origins[
        assigned.long(), terrain.terrain_types
    ]
    obs, _ = env.reset()

    for step in range(int(args.collect_steps)):
        levels = terrain.terrain_levels.reshape(-1).long()
        with torch.no_grad():
            actor_raw = policy.get_actor_obs(obs)
            terrain_raw = policy._terrain_task_raw(actor_raw)
            task_target, skill_target = targets_from_features(terrain_raw)
            policy.terrain_task_actor_obs_normalizer.update(terrain_raw)
            policy.terrain_skill_actor_obs_normalizer.update(terrain_raw)
            if step % int(args.collect_stride) == 0:
                features.append(terrain_raw.cpu())
                task_targets.append(task_target.cpu())
                skill_targets.append(skill_target.cpu())
                level_targets.append(levels.cpu())

            action = torch.zeros(
                base.num_envs, int(policy.ACTION_DIM), device=base.device
            )
            rows = torch.arange(base.num_envs, device=base.device)
            action[rows, task_target] = 1.0
            actual_skill = torch.tensor(
                SKILL_COLUMNS, device=base.device, dtype=torch.long
            )[skill_target]
            action[rows, int(policy.TASK_DIM) + actual_skill] = 1.0
            action[:, -2:] = 1.0
            obs, _, _, _ = env.step(action)

    x = torch.cat(features, dim=0)
    y_task = torch.cat(task_targets, dim=0)
    y_skill = torch.cat(skill_targets, dim=0)
    y_level = torch.cat(level_targets, dim=0)
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + 1009)
    order = torch.randperm(x.shape[0], generator=generator)
    split = max(1, int(0.8 * x.shape[0]))
    train_ids, val_ids = order[:split], order[split:]

    modules = (
        policy.terrain_task_actor,
        policy.terrain_task_decision_head,
        policy.terrain_skill_actor,
        policy.terrain_skill_decision_head,
    )
    parameters = []
    seen = set()
    for module in modules:
        module.train()
        for parameter in module.parameters():
            if id(parameter) not in seen:
                parameters.append(parameter)
                seen.add(id(parameter))
    optimizer = torch.optim.AdamW(
        parameters, lr=float(args.learning_rate), weight_decay=1.0e-5
    )
    task_weight = balanced_weights(y_task[train_ids], 2).to(base.device)
    skill_weight = balanced_weights(y_skill[train_ids], 3).to(base.device)

    for epoch in range(int(args.epochs)):
        shuffled = train_ids[torch.randperm(train_ids.numel(), generator=generator)]
        running_loss = 0.0
        batches = 0
        for start in range(0, shuffled.numel(), int(args.batch_size)):
            ids = shuffled[start : start + int(args.batch_size)]
            batch = x[ids].to(base.device)
            task_batch = y_task[ids].to(base.device)
            skill_batch = y_skill[ids].to(base.device)
            task_obs = policy.terrain_task_actor_obs_normalizer(batch)
            skill_obs = policy.terrain_skill_actor_obs_normalizer(batch)
            task_logits = policy.terrain_task_decision_head(
                policy.terrain_task_actor(task_obs)
            )[:, TASK_COLUMNS]
            skill_logits = policy.terrain_skill_decision_head(
                policy.terrain_skill_actor(skill_obs)
            )[:, SKILL_COLUMNS]
            loss = F.cross_entropy(task_logits, task_batch, weight=task_weight)
            loss = loss + F.cross_entropy(
                skill_logits, skill_batch, weight=skill_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            running_loss += float(loss.detach())
            batches += 1
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == int(args.epochs):
            print(
                f"epoch={epoch + 1}/{args.epochs} "
                f"loss={running_loss / max(batches, 1):.6f}"
            )

    for module in modules:
        module.eval()
    with torch.no_grad():
        val_x = x[val_ids].to(base.device)
        task_logits = policy.terrain_task_decision_head(
            policy.terrain_task_actor(
                policy.terrain_task_actor_obs_normalizer(val_x)
            )
        )[:, TASK_COLUMNS]
        skill_logits = policy.terrain_skill_decision_head(
            policy.terrain_skill_actor(
                policy.terrain_skill_actor_obs_normalizer(val_x)
            )
        )[:, SKILL_COLUMNS]
        task_pred = task_logits.argmax(dim=1).cpu()
        skill_pred = skill_logits.argmax(dim=1).cpu()
    val_task = y_task[val_ids]
    val_skill = y_skill[val_ids]
    val_levels = y_level[val_ids]
    metrics: dict[str, object] = {
        "task": args.task,
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "output_checkpoint": str(args.output_checkpoint.resolve()),
        "samples": int(x.shape[0]),
        "train_samples": int(train_ids.numel()),
        "validation_samples": int(val_ids.numel()),
        "task_accuracy": float((task_pred == val_task).float().mean()),
        "skill_accuracy": float((skill_pred == val_skill).float().mean()),
        "per_level": {},
        "deployable_input": "local_height_features_68_84_only",
        "terrain_level_available_at_inference": False,
        "label_source": "signed_local_height_change",
        "direction_min_change": float(args.direction_min_change),
        "direction_min_coherence": float(args.direction_min_coherence),
    }
    for level in range(15):
        mask = val_levels == level
        if bool(mask.any()):
            metrics["per_level"][str(level)] = {
                "samples": int(mask.sum()),
                "task_accuracy": float(
                    (task_pred[mask] == val_task[mask]).float().mean()
                ),
                "skill_accuracy": float(
                    (skill_pred[mask] == val_skill[mask]).float().mean()
                ),
            }

    args.output_checkpoint.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report.resolve().write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    # Save last: some external logger implementations do not return from
    # save_model even though the checkpoint has already been written.
    runner.save(
        str(args.output_checkpoint.resolve()),
        infos={"supervised_task_a_gate": metrics},
    )
finally:
    env.close()
    app.close()
