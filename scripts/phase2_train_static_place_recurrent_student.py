"""Train a phase-free recurrent full-action C1 Skill student."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=114)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--batch_trajectories", type=int, default=4)
parser.add_argument("--learning_rate", type=float, default=3.0e-4)
parser.add_argument("--hidden_dim", type=int, default=128)
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()


class RecurrentActor(nn.Module):
    def __init__(self, observation_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim), nn.ELU()
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, observation, hidden=None):
        encoded = self.encoder(observation)
        recurrent, hidden = self.gru(encoded, hidden)
        return self.head(recurrent), hidden


def main() -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.dataset, map_location="cpu", weights_only=False)
    success = payload["retained_success"].bool()
    observations = payload["observations"][success].float()
    actions = payload["actions"][success].float()
    if observations.ndim != 3 or actions.shape[:2] != observations.shape[:2]:
        raise RuntimeError("Recurrent C1 dataset trajectory contract mismatch")
    trajectory_count, sequence_length, observation_dim = observations.shape
    if trajectory_count < 5 or actions.shape[-1] != 7:
        raise RuntimeError("Recurrent C1 dataset is too small or has wrong actions")

    generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(trajectory_count, generator=generator)
    validation_count = max(3, int(round(0.20 * trajectory_count)))
    validation_ids = permutation[:validation_count]
    training_ids = permutation[validation_count:]
    train_x = observations[training_ids]
    train_y = actions[training_ids]
    validation_x = observations[validation_ids]
    validation_y = actions[validation_ids]
    mean = train_x.reshape(-1, observation_dim).mean(0, keepdim=True)
    std = train_x.reshape(-1, observation_dim).std(0, keepdim=True).clamp_min(1.0e-4)
    train_x = (train_x - mean) / std
    validation_x = (validation_x - mean) / std

    device = torch.device(args.device)
    actor = RecurrentActor(observation_dim, args.hidden_dim, 7).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    best_validation = float("inf")
    best_state = None
    rows = []

    for epoch in range(args.epochs):
        actor.train()
        order = torch.randperm(training_ids.numel(), generator=generator)
        total_loss = 0.0
        total_trajectories = 0
        for start in range(0, order.numel(), args.batch_trajectories):
            batch = order[start : start + args.batch_trajectories]
            x = train_x[batch].to(device)
            y = train_y[batch].to(device)
            prediction, _ = actor(x)
            loss = loss_fn(prediction, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * batch.numel()
            total_trajectories += batch.numel()
        actor.eval()
        with torch.inference_mode():
            prediction, _ = actor(validation_x.to(device))
            prediction = prediction.cpu()
            validation_mse = float(loss_fn(prediction, validation_y).item())
            validation_mae = float((prediction - validation_y).abs().mean().item())
        train_mse = total_loss / max(total_trajectories, 1)
        rows.append({
            "epoch": epoch + 1,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "validation_mae": validation_mae,
        })
        if validation_mse < best_validation:
            best_validation = validation_mse
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in actor.state_dict().items()
            }
        if (epoch + 1) % 20 == 0:
            print(
                "PHASE2_C1_GRU_TRAIN "
                f"epoch={epoch + 1} train={train_mse:.8f} "
                f"validation={validation_mse:.8f}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("No recurrent student checkpoint was produced")
    actor.load_state_dict(best_state)
    actor.eval()
    with torch.inference_mode():
        final_prediction, _ = actor(validation_x.to(device))
        final_prediction = final_prediction.cpu()
    error = (final_prediction - validation_y).abs()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "actor": best_state,
        "observation_mean": mean,
        "observation_std": std,
        "observation_dim": observation_dim,
        "action_dim": 7,
        "hidden_dim": int(args.hidden_dim),
        "architecture": "linear_elu_gru_linear",
        "scripted_phase_input": False,
        "dataset": str(args.dataset),
        "seed": int(args.seed),
    }, args.output / "recurrent_student_actor.pt")
    with (args.output / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "complete",
        "method": "trajectory_level_recurrent_behavior_cloning",
        "dataset": str(args.dataset),
        "seed": int(args.seed),
        "total_successful_trajectories": int(trajectory_count),
        "training_trajectories": int(training_ids.numel()),
        "validation_trajectories": int(validation_ids.numel()),
        "sequence_length": int(sequence_length),
        "observation_dim": int(observation_dim),
        "action_dim": 7,
        "hidden_dim": int(args.hidden_dim),
        "scripted_phase_input": False,
        "best_validation_mse": best_validation,
        "best_validation_mae": float(error.mean().item()),
        "first_32_step_validation_mae": float(error[:, :32].mean().item()),
        "per_action_validation_mae": error.mean((0, 1)).tolist(),
        "counts_as_closed_loop_policy_evaluation": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("PHASE2_C1_GRU_TRAIN complete", summary, flush=True)


if __name__ == "__main__":
    main()
