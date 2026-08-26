"""Warm-start the deployable FullRoute hierarchy from qualified Skill semantics.

Labels are training-only supervision from local height scans and route yaw.  The
saved checkpoint performs Task/Skill decomposition from observations alone and
is intended to be resumed by PPO for learned semi-Markov termination.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRouteGrounded-v0")
parser.add_argument("--source_checkpoint", type=Path, required=True)
parser.add_argument("--output_checkpoint", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--collect_steps", type=int, default=400)
parser.add_argument("--collect_stride", type=int, default=2)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=2048)
parser.add_argument("--learning_rate", type=float, default=1.0e-3)
parser.add_argument("--turn_threshold", type=float, default=0.05)
parser.add_argument(
    "--cross_track_gain",
    type=float,
    default=0.08,
    help="Training-label path correction gain in rad/m; inference remains learned.",
)
parser.add_argument("--direction_min_change", type=float, default=0.035)
parser.add_argument("--direction_min_coherence", type=float, default=0.55)
parser.add_argument("--train_terrain_only", action="store_true")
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


def terrain_targets(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = raw[:, 68:84]
    signed_change = gradient.sum(dim=1)
    variation = gradient.abs().sum(dim=1)
    coherence = signed_change.abs() / variation.clamp_min(1.0e-6)
    structured = (signed_change.abs() >= args.direction_min_change) & (
        coherence >= args.direction_min_coherence
    )
    task = structured.long()  # local Task columns (0, 1)
    skill = torch.zeros_like(task)  # local Skill columns (1, 5, 6)
    # Local gradient order is reversed along +x: negative is rising.  Paired
    # fixed-start route tests prove Skill 5 crosses the rising obstacle while
    # Skill 6 is stationary; Skill 6 is retained for falling geometry.
    skill[structured & (signed_change < 0.0)] = 1
    skill[structured & (signed_change > 0.0)] = 2
    return task, skill


def route_targets(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # raw[:, 62] is centerline displacement y/4 and raw[:, 63] is sin(yaw).
    # The target heading is -gain*y, so its small-angle tracking error is
    # sin(yaw) + gain*y.  This exposes cross-track recovery to the learned
    # gate instead of labeling turns from yaw alone.
    route_error = raw[:, 63] + 4.0 * float(args.cross_track_gain) * raw[:, 62]
    active = route_error.abs() > args.turn_threshold
    family = active.long()  # local Task columns (0, 2)
    direction = (route_error > 0.0).long()  # local Skill columns (3, 4)
    return family, direction, active


def task_route_raw(raw: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(raw)
    route_error = raw[:, 63] + 4.0 * float(args.cross_track_gain) * raw[:, 62]
    result[:, 63] = route_error.abs()
    result[:, 64] = raw[:, 64]
    return result


def route_skill_raw(raw: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(raw)
    result[:, 63] = raw[:, 63] + 4.0 * float(args.cross_track_gain) * raw[:, 62]
    result[:, 64] = raw[:, 64]
    return result


def mirrored_route_raw(raw: torch.Tensor) -> torch.Tensor:
    result = route_skill_raw(raw)
    result[:, 63] *= -1.0
    return result


def balanced_weights(target: torch.Tensor, classes: int) -> torch.Tensor:
    counts = torch.bincount(target, minlength=classes).float().clamp_min(1.0)
    weights = counts.sum() / (classes * counts)
    return weights / weights.mean()


torch.manual_seed(args.seed)
cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.seed = args.seed
cfg.scene.num_envs = args.num_envs
cfg.scene.terrain.max_init_terrain_level = 14
cfg.events.reset_root.params["pose_range"]["yaw"] = (-0.60, 0.60)
cfg.events.reset_root.params["pose_range"]["x"] = (0.0, 3.5)
cfg.actions.hierarchy.min_task_dwell = 0
cfg.actions.hierarchy.max_task_dwell = 1
cfg.actions.hierarchy.min_skill_dwell = 0
cfg.actions.hierarchy.max_skill_dwell = 1
cfg.episode_length_s = 2.5
raw_env = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
policy = runner.alg.policy
loaded = torch.load(
    str(args.source_checkpoint.resolve()), map_location=env.unwrapped.device,
    weights_only=False,
)
source_state = loaded["model_state_dict"]
current_state = policy.state_dict()
compatible = {
    name: value
    for name, value in source_state.items()
    if name in current_state and current_state[name].shape == value.shape
}
policy.load_state_dict(compatible, strict=False)
print(
    f"compatible_checkpoint_load loaded={len(compatible)}/{len(source_state)} "
    f"missing={len(current_state) - len(compatible)} unexpected=0",
    flush=True,
)
base = env.unwrapped

required = (
    "task_actor", "task_decision_head", "route_skill_actor",
    "route_skill_decision_head", "route_skill_actor_obs_normalizer",
    "terrain_task_actor", "terrain_task_decision_head",
    "terrain_task_actor_obs_normalizer", "terrain_skill_actor",
    "terrain_skill_decision_head", "terrain_skill_actor_obs_normalizer",
)
missing = [name for name in required if not hasattr(policy, name)]
if missing:
    raise RuntimeError(f"FullRoute policy lacks factorized gate modules: {missing}")
if policy.SKILL_DIM != 7:
    raise RuntimeError(f"FullRoute warm-start requires 7 Skills, got {policy.SKILL_DIM}")

route_state_prefixes = (
    "task_actor.", "task_decision_head.",
    "route_skill_actor.", "route_skill_decision_head.",
    "route_skill_actor_obs_normalizer.",
)
frozen_route_before = {
    name: value.detach().clone()
    for name, value in policy.state_dict().items()
    if name.startswith(route_state_prefixes)
}

raw_samples: list[torch.Tensor] = []
terrain_task_samples: list[torch.Tensor] = []
terrain_skill_samples: list[torch.Tensor] = []
route_task_samples: list[torch.Tensor] = []
route_skill_samples: list[torch.Tensor] = []
route_active_samples: list[torch.Tensor] = []
task_termination_samples: list[torch.Tensor] = []
skill_termination_samples: list[torch.Tensor] = []

try:
    terrain = base.scene.terrain
    assigned = torch.arange(base.num_envs, device=base.device) % 15
    assigned = assigned.to(terrain.terrain_levels.dtype)
    terrain.terrain_levels[:] = assigned
    terrain.env_origins[:] = terrain.terrain_origins[assigned.long(), terrain.terrain_types]
    obs, _ = env.reset()
    for step in range(args.collect_steps):
        with torch.no_grad():
            actor_raw = policy.get_actor_obs(obs)
            tt, ts = terrain_targets(actor_raw)
            rt, rs, ra = route_targets(actor_raw)
            terrain_raw = policy._terrain_task_raw(actor_raw)
            policy.terrain_task_actor_obs_normalizer.update(terrain_raw)
            policy.terrain_skill_actor_obs_normalizer.update(terrain_raw)
            if not args.train_terrain_only:
                policy.route_skill_actor_obs_normalizer.update(
                    route_skill_raw(actor_raw)
                )
            if step % args.collect_stride == 0:
                raw_samples.append(actor_raw.cpu())
                terrain_task_samples.append(tt.cpu())
                terrain_skill_samples.append(ts.cpu())
                route_task_samples.append(rt.cpu())
                route_skill_samples.append(rs.cpu())
                route_active_samples.append(ra.cpu())

            task_actual = torch.where(ra, torch.full_like(rt, 2), tt)
            terrain_skills = torch.tensor((1, 5, 6), device=base.device)[ts]
            route_skills = torch.where(rs == 0, torch.full_like(rs, 3), torch.full_like(rs, 4))
            skill_actual = torch.where(ra, route_skills, terrain_skills)
            current_task = base.tandem_hrl_task_id.clone()
            current_skill = base.tandem_hrl_skill_id.clone()
            task_termination = task_actual != current_task
            skill_termination = skill_actual != current_skill
            if step % args.collect_stride == 0:
                task_termination_samples.append(task_termination.float().cpu())
                skill_termination_samples.append(skill_termination.float().cpu())
            action = torch.zeros(base.num_envs, policy.ACTION_DIM, device=base.device)
            rows = torch.arange(base.num_envs, device=base.device)
            action[rows, task_actual] = 1.0
            action[rows, policy.TASK_DIM + skill_actual] = 1.0
            action[:, -2:] = 1.0
            obs, _, _, _ = env.step(action)

    x = torch.cat(raw_samples)
    ytt = torch.cat(terrain_task_samples)
    yts = torch.cat(terrain_skill_samples)
    yrt = torch.cat(route_task_samples)
    yrs = torch.cat(route_skill_samples)
    yra = torch.cat(route_active_samples)
    y_task_termination = torch.cat(task_termination_samples)
    y_skill_termination = torch.cat(skill_termination_samples)
    generator = torch.Generator().manual_seed(args.seed + 1009)
    order = torch.randperm(x.shape[0], generator=generator)
    split = int(0.8 * x.shape[0])
    train_ids, val_ids = order[:split], order[split:]

    terrain_modules = (
        policy.terrain_task_actor, policy.terrain_task_decision_head,
        policy.terrain_skill_actor, policy.terrain_skill_decision_head,
    )
    route_modules = (
        policy.task_actor, policy.task_decision_head,
        policy.route_skill_actor, policy.route_skill_decision_head,
    )
    modules = terrain_modules if args.train_terrain_only else terrain_modules + route_modules
    modules = modules + (policy.termination_head,)
    params = list({id(p): p for m in modules for p in m.parameters()}.values())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=1.0e-5)
    weights = {
        "tt": balanced_weights(ytt[train_ids], 2).to(base.device),
        "ts": balanced_weights(yts[train_ids], 3).to(base.device),
        "rt": balanced_weights(yrt[train_ids], 2).to(base.device),
        "rs": balanced_weights(yrs[train_ids][yra[train_ids]], 2).to(base.device),
    }
    termination_targets = torch.stack(
        (y_task_termination[train_ids], y_skill_termination[train_ids]), dim=1
    )
    termination_positive = termination_targets.sum(dim=0).clamp_min(1.0)
    termination_negative = (1.0 - termination_targets).sum(dim=0).clamp_min(1.0)
    termination_pos_weight = (termination_negative / termination_positive).to(base.device)

    def logits(batch: torch.Tensor):
        terrain_raw = policy._terrain_task_raw(batch)
        tt_logits = policy.terrain_task_decision_head(policy.terrain_task_actor(
            policy.terrain_task_actor_obs_normalizer(terrain_raw)))[:, (0, 1)]
        ts_logits = policy.terrain_skill_decision_head(policy.terrain_skill_actor(
            policy.terrain_skill_actor_obs_normalizer(terrain_raw)))[:, (1, 5, 6)]
        rt_logits = policy.task_decision_head(policy.task_actor(task_route_raw(batch)))[:, (0, 2)]
        route_norm = policy.route_skill_actor_obs_normalizer(
            route_skill_raw(batch)
        )
        mirrored_norm = policy.route_skill_actor_obs_normalizer(mirrored_route_raw(batch))
        direct = policy.route_skill_decision_head(policy.route_skill_actor(route_norm))[:, (3, 4)]
        mirrored = policy.route_skill_decision_head(policy.route_skill_actor(mirrored_norm))[:, (4, 3)]
        normalized = policy.actor_obs_normalizer(batch)
        termination_logits = policy.termination_head(policy.actor(normalized))
        return tt_logits, ts_logits, rt_logits, 0.5 * (direct + mirrored), termination_logits

    for epoch in range(args.epochs):
        shuffled = train_ids[torch.randperm(train_ids.numel(), generator=generator)]
        loss_sum = 0.0
        batches = 0
        for start in range(0, shuffled.numel(), args.batch_size):
            ids = shuffled[start:start + args.batch_size]
            batch = x[ids].to(base.device)
            out_tt, out_ts, out_rt, out_rs, out_termination = logits(batch)
            loss = F.cross_entropy(out_tt, ytt[ids].to(base.device), weight=weights["tt"])
            loss += F.cross_entropy(out_ts, yts[ids].to(base.device), weight=weights["ts"])
            if not args.train_terrain_only:
                loss += F.cross_entropy(out_rt, yrt[ids].to(base.device), weight=weights["rt"])
                active = yra[ids]
                if active.any():
                    loss += F.cross_entropy(out_rs[active.to(base.device)], yrs[ids][active].to(base.device), weight=weights["rs"])
            termination_batch = torch.stack(
                (y_task_termination[ids], y_skill_termination[ids]), dim=1
            ).to(base.device)
            loss += F.binary_cross_entropy_with_logits(
                out_termination,
                termination_batch,
                pos_weight=termination_pos_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"epoch={epoch + 1}/{args.epochs} loss={loss_sum / max(batches, 1):.6f}", flush=True)

    with torch.no_grad():
        ids = val_ids
        out_tt, out_ts, out_rt, out_rs, out_termination = logits(x[ids].to(base.device))
        active = yra[ids]
        termination_validation = torch.stack(
            (y_task_termination[ids], y_skill_termination[ids]), dim=1
        )
        termination_prediction = (out_termination.sigmoid().cpu() >= 0.5).float()
        route_deltas = [
            (policy.state_dict()[name].detach() - before).abs().float().max()
            for name, before in frozen_route_before.items()
        ]
        metrics = {
            "task": args.task,
            "source_checkpoint": str(args.source_checkpoint.resolve()),
            "output_checkpoint": str(args.output_checkpoint.resolve()),
            "samples": int(x.shape[0]),
            "terrain_task_accuracy": float((out_tt.argmax(1).cpu() == ytt[ids]).float().mean()),
            "terrain_skill_accuracy": float((out_ts.argmax(1).cpu() == yts[ids]).float().mean()),
            "route_task_accuracy": float((out_rt.argmax(1).cpu() == yrt[ids]).float().mean()),
            "route_skill_accuracy_active": float((out_rs[active.to(base.device)].argmax(1).cpu() == yrs[ids][active]).float().mean()),
            "route_active_validation_samples": int(active.sum()),
            "task_termination_accuracy": float(
                (termination_prediction[:, 0] == termination_validation[:, 0]).float().mean()
            ),
            "skill_termination_accuracy": float(
                (termination_prediction[:, 1] == termination_validation[:, 1]).float().mean()
            ),
            "task_termination_positive_fraction": float(y_task_termination.float().mean()),
            "skill_termination_positive_fraction": float(y_skill_termination.float().mean()),
            "deployable_inputs": "height_scan_68_84_route_y_62_yaw_63_64_skill",
            "teacher_used_at_inference": False,
            "train_terrain_only": bool(args.train_terrain_only),
            "route_state_max_abs_delta": float(torch.stack(route_deltas).max().item()),
        }
    args.report.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output_checkpoint.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report.resolve().write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    runner.save(str(args.output_checkpoint.resolve()), infos={"supervised_fullroute_gate": metrics})
finally:
    env.close()
    app.close()
