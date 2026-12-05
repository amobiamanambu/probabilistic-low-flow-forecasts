#!/usr/bin/env python3
"""Train the preregistered standard-LSTM and MC-LSTM residual reweighters."""

from __future__ import annotations

import copy
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from analysis.neural_challenge_common import (
    ArrayDataset, ResidualTrajectoryReweighter, SEEDS, component_losses,
    kl_from_base, load_dataset, objective_per_case, set_seed, sha256,
)


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "neural_challenge"
FIT_DIR = OUTPUT / "development_fit"
VALIDATION_DIR = OUTPUT / "development_validation"
CHECKPOINTS = OUTPUT / "checkpoints"
PREPROCESSING = OUTPUT / "preprocessing.npz"
KINDS = ("standard_lstm", "mc_lstm")
BATCH_SIZE = 64
MAX_EPOCHS = 80
PATIENCE = 12
MIN_DELTA = 1e-5


def move(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value for name, value in batch.items()}


def evaluate(
    model: ResidualTrajectoryReweighter,
    loader: DataLoader,
    scales: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    numerator = 0.0
    denominator = 0.0
    maximum_mass_error = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = move(batch)
            loss, _, mass_error = objective_per_case(model, batch, scales)
            case_weight = batch["case_weight"].float()
            numerator += float(torch.sum(case_weight * loss))
            denominator += float(torch.sum(case_weight))
            maximum_mass_error = max(maximum_mass_error, float(mass_error))
    return numerator / denominator, maximum_mass_error


def exact_epoch_zero_audit(
    model: ResidualTrajectoryReweighter, loader: DataLoader,
) -> tuple[float, float]:
    batch = next(iter(loader))
    with torch.no_grad():
        weights, mass_error = model(
            batch["x"].float(), batch["static"].float(),
            batch["candidate_features"].float(), batch["base_weights"].float(),
        )
    return (
        float(torch.max(torch.abs(weights - batch["base_weights"].float()))),
        float(mass_error),
    )


def train_one(
    kind: str,
    seed: int,
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    scales: torch.Tensor,
) -> tuple[dict, pd.DataFrame]:
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ArrayDataset(train_data), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, generator=generator,
    )
    validation_loader = DataLoader(
        ArrayDataset(validation_data), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0,
    )
    model = ResidualTrajectoryReweighter(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
    mean_case_weight = float(len(np.unique(train_data["basin"])) / len(train_data["basin"]))
    zero_weight_error, zero_mass_error = exact_epoch_zero_audit(model, validation_loader)
    if zero_weight_error > 1e-7:
        raise RuntimeError(f"Epoch-zero frozen-joint mismatch: {zero_weight_error}")
    if kind == "mc_lstm" and zero_mass_error > 1e-5:
        raise RuntimeError(f"Epoch-zero MC-LSTM mass error: {zero_mass_error}")
    validation_loss, validation_mass_error = evaluate(model, validation_loader, scales)
    best_loss = validation_loss
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = [{
        "model": kind,
        "seed": seed,
        "epoch": 0,
        "training_objective": np.nan,
        "validation_objective": validation_loss,
        "validation_mass_error": validation_mass_error,
        "epoch_zero_weight_error": zero_weight_error,
    }]
    stale = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        count = 0
        maximum_mass_error = 0.0
        for batch in train_loader:
            batch = move(batch)
            optimizer.zero_grad(set_to_none=True)
            per_case, _, mass_error = objective_per_case(model, batch, scales)
            case_weight = batch["case_weight"].float()
            loss = torch.mean(case_weight * per_case) / mean_case_weight
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(per_case)
            count += len(per_case)
            maximum_mass_error = max(maximum_mass_error, float(mass_error.detach()))
        training_loss = total / count
        validation_loss, validation_mass_error = evaluate(model, validation_loader, scales)
        history.append({
            "model": kind,
            "seed": seed,
            "epoch": epoch,
            "training_objective": training_loss,
            "validation_objective": validation_loss,
            "training_mass_error": maximum_mass_error,
            "validation_mass_error": validation_mass_error,
            "epoch_zero_weight_error": zero_weight_error,
        })
        improved = validation_loss < best_loss - MIN_DELTA
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        print(
            f"{kind} seed={seed} epoch={epoch:02d} "
            f"train={training_loss:.6f} validation={validation_loss:.6f} "
            f"best={best_loss:.6f}@{best_epoch} stale={stale}/{PATIENCE}",
            flush=True,
        )
        if stale >= PATIENCE:
            break
    return {
        "model_state": best_state,
        "kind": kind,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_objective": best_loss,
        "epoch_zero_weight_error": zero_weight_error,
        "maximum_mass_error": max(
            float(row.get("training_mass_error", 0.0) or 0.0) for row in history
        ),
        "preprocessing_sha256": sha256(PREPROCESSING),
    }, pd.DataFrame(history)
