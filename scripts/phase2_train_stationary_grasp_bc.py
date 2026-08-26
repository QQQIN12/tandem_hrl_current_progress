"""Train a privileged stationary-grasp student from successful teacher runs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn


parser = argparse.ArgumentParser()
parser.add_argument("--datasets", type=Path, nargs="+", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument("--epochs", type=int, default=120)
parser.add_argument("--batch_size", type=int, default=2048)
parser.add_argument("--learning_rate", type=float, default=3.0e-4)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--append_reference_phase", action="store_true")
parser.add_argument("--phase_denominator", type=float, default=260.0)
args = parser.parse_args()


def _load(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    observations = payload["observations"].float()
    actions = payload["actions"].float()
    success = payload["retained_success"].bool()
    reference_steps = payload["reference_steps"].float()
    if observations.ndim != 3 or actions.ndim != 3:
        raise ValueError(f"Expected trajectory tensors in {path}")
    if observations.shape[:2] != actions.shape[:2]:
        raise ValueError(f"Observation/action trajectory mismatch in {path}")
    if actions.shape[-1] != 7 or success.shape != observations.shape[:1]:
        raise ValueError(f"Seven-action/success contract mismatch in {path}")
    if reference_steps.shape != observations.shape[:2]:
        raise ValueError(f"Reference-phase contract mismatch in {path}")
    return observations, actions, success, reference_steps


def main() -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    observations = []
    actions = []
    phases = []
    source_ids = []
    total_trajectories = 0
    successful_trajectories = 0
    for source_index, path in enumerate(args.datasets):
        source_observations, source_actions, success, reference_steps = _load(
            path
        )
        total_trajectories += int(success.numel())
        successful_trajectories += int(success.sum().item())
        observations.append(source_observations[success])
        actions.append(source_actions[success])
        phases.append(reference_steps[success])
        source_ids.extend(
            [source_index] * int(success.sum().item())
        )
    trajectory_observations = torch.cat(observations, dim=0)
    trajectory_actions = torch.cat(actions, dim=0)
    trajectory_phases = torch.cat(phases, dim=0)
    if args.append_reference_phase:
        if args.phase_denominator <= 0.0:
            raise ValueError("phase_denominator must be positive")
        trajectory_observations = torch.cat(
            (
                trajectory_observations,
                (
                    trajectory_phases / args.phase_denominator
                ).clamp(0.0, 1.0).unsqueeze(-1),
            ),
            dim=-1,
        )
    trajectory_count = trajectory_observations.shape[0]
    if trajectory_count < 2:
        raise RuntimeError("Behavior cloning requires at least two successes")

    generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(trajectory_count, generator=generator)
    validation_count = max(1, int(round(0.20 * trajectory_count)))
    validation_ids = permutation[:validation_count]
    training_ids = permutation[validation_count:]
    if training_ids.numel() == 0:
        raise RuntimeError("Trajectory-level training split is empty")
    train_x = trajectory_observations[training_ids].reshape(
        -1, trajectory_observations.shape[-1]
    )
    train_y = trajectory_actions[training_ids].reshape(-1, 7)
    validation_x = trajectory_observations[validation_ids].reshape(
        -1, trajectory_observations.shape[-1]
    )
    validation_y = trajectory_actions[validation_ids].reshape(-1, 7)

    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1.0e-4)
    train_x = (train_x - mean) / std
    validation_x = (validation_x - mean) / std
    device = torch.device(args.device)
    actor = nn.Sequential(
        nn.Linear(train_x.shape[1], 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 7),
    ).to(device)
    optimizer = torch.optim.Adam(
        actor.parameters(), lr=args.learning_rate
    )
    loss_function = nn.MSELoss()
    best_validation = float("inf")
    best_state = None
    rows: list[dict[str, float | int]] = []

    for epoch in range(args.epochs):
        actor.train()
        order = torch.randperm(train_x.shape[0], generator=generator)
        total_loss = 0.0
        total_samples = 0
        for start in range(0, train_x.shape[0], args.batch_size):
            batch_ids = order[start : start + args.batch_size]
            batch_x = train_x[batch_ids].to(device)
            batch_y = train_y[batch_ids].to(device)
            prediction = actor(batch_x)
            loss = loss_function(prediction, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * batch_ids.numel()
            total_samples += batch_ids.numel()
        actor.eval()
        with torch.inference_mode():
            validation_prediction = actor(validation_x.to(device)).cpu()
            validation_mse = float(
                loss_function(validation_prediction, validation_y).item()
            )
            validation_mae = float(
                (validation_prediction - validation_y).abs().mean().item()
            )
        train_mse = total_loss / max(total_samples, 1)
        rows.append(
            {
                "epoch": epoch + 1,
                "train_mse": train_mse,
                "validation_mse": validation_mse,
                "validation_mae": validation_mae,
            }
        )
        if validation_mse < best_validation:
            best_validation = validation_mse
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in actor.state_dict().items()
            }
        if (epoch + 1) % 10 == 0:
            print(
                "TANDEM_GRASP_BC_MARKER "
                f"epoch={epoch + 1} train_mse={train_mse:.8f} "
                f"validation_mse={validation_mse:.8f}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("No behavior-cloning checkpoint was produced")
    actor.load_state_dict(best_state)
    actor.eval()
    with torch.inference_mode():
        final_prediction = actor(validation_x.to(device)).cpu()
    per_action_mae = (
        final_prediction - validation_y
    ).abs().mean(dim=0)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "actor": best_state,
        "observation_mean": mean,
        "observation_std": std,
        "observation_dim": train_x.shape[1],
        "action_dim": 7,
        "hidden_dims": [256, 128],
        "seed": args.seed,
        "datasets": [str(path) for path in args.datasets],
        "training_trajectory_ids": training_ids,
        "validation_trajectory_ids": validation_ids,
        "append_reference_phase": bool(args.append_reference_phase),
        "phase_denominator": args.phase_denominator,
    }
    torch.save(checkpoint, args.output / "student_actor.pt")
    with (args.output / "loss.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "complete",
        "method": "trajectory_split_behavior_cloning",
        "seed": args.seed,
        "dataset_paths": [str(path) for path in args.datasets],
        "total_trajectories": total_trajectories,
        "successful_teacher_trajectories": successful_trajectories,
        "training_trajectories": int(training_ids.numel()),
        "validation_trajectories": int(validation_ids.numel()),
        "training_samples": int(train_x.shape[0]),
        "validation_samples": int(validation_x.shape[0]),
        "observation_dim": int(train_x.shape[1]),
        "action_dim": 7,
        "append_reference_phase": bool(args.append_reference_phase),
        "phase_denominator": args.phase_denominator,
        "best_validation_mse": best_validation,
        "best_validation_mae": float(
            (final_prediction - validation_y).abs().mean().item()
        ),
        "per_action_validation_mae": per_action_mae.tolist(),
        "counts_as_closed_loop_policy_evaluation": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "TANDEM_GRASP_BC_MARKER complete "
        f"best_validation_mse={best_validation:.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
