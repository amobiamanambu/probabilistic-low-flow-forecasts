#!/usr/bin/env python3
"""Shared data, scoring, and model code for the frozen neural challenge."""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from analysis.analysis_lib import HORIZON, MEMBERS, distance_weights, event_time, weighted_crps


HORIZONS = (30, 60, 90, 120)
TARGETS = ("occurrence", "onset", "duration", "deficit", "minimum")
SEEDS = (20261004, 29, 47)
LOOKBACK = 90
STATIC_COLUMNS = ("BFI_AVE", "aridity", "snow_fraction", "log_area", "record_years")
CANDIDATE_FEATURE_NAMES = (
    "analog_distance", "onset_time",
    "event_30", "duration_30", "deficit_30", "minimum_30",
    "event_60", "duration_60", "deficit_60", "minimum_60",
    "event_90", "duration_90", "deficit_90", "minimum_90",
    "event_120", "duration_120", "deficit_120", "minimum_120",
    "change_1", "change_2", "change_3", "change_5", "change_7",
)
DATA_FIELDS = (
    "x", "static", "basin", "base_weights", "candidate_features",
    "member_onset", "truth_onset", "member_values", "truth_values",
    "orders", "case_weight", "gage", "group", "date",
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def challenge_candidate_features(
    paths: np.ndarray,
    distance: np.ndarray,
    q0: np.ndarray,
    threshold: np.ndarray,
) -> np.ndarray:
    features: list[np.ndarray] = []
    scale = np.median(distance, axis=1, keepdims=True)
    features.append(np.log1p(distance / np.maximum(scale, 1e-6))[..., None])
    onset = event_time(paths, threshold)
    features.append((onset / HORIZON)[..., None].astype(np.float32))
    for window in HORIZONS:
        subset = paths[:, :, :window]
        below = subset <= threshold[:, None, None]
        event = below.any(axis=2).astype(np.float32)
        duration = below.mean(axis=2).astype(np.float32)
        deficit = np.sum(np.maximum(threshold[:, None, None] - subset, 0), axis=2)
        deficit = np.log1p(deficit / np.maximum(threshold[:, None] * window, 1e-6))
        minimum = np.min(subset, axis=2)
        minimum = np.log((minimum + 1e-5) / (threshold[:, None] + 1e-5))
        features.extend([
            event[..., None], duration[..., None], deficit.astype(np.float32)[..., None],
            np.clip(minimum, -10, 10).astype(np.float32)[..., None],
        ])
    for lead in (1, 2, 3, 5, 7):
        change = np.log((paths[:, :, lead - 1] + 1e-5) / (q0[:, None] + 1e-5))
        features.append(np.clip(change, -10, 10).astype(np.float32)[..., None])
    output = np.concatenate(features, axis=2).astype(np.float32)
    if output.shape[2] != len(CANDIDATE_FEATURE_NAMES):
        raise RuntimeError(f"Candidate-feature mismatch: {output.shape}")
    return output


def challenge_targets(
    paths: np.ndarray, truth: np.ndarray, threshold: np.ndarray,
) -> dict[str, np.ndarray]:
    member_onset = event_time(paths, threshold).astype(np.int16)
    truth_onset = event_time(truth[:, None, :], threshold)[:, 0].astype(np.int16)
    member_values = np.empty(
        (len(paths), len(HORIZONS), 3, MEMBERS), dtype=np.float32
    )
    truth_values = np.empty((len(paths), len(HORIZONS), 3), dtype=np.float32)
    for h_index, window in enumerate(HORIZONS):
        candidate = paths[:, :, :window]
        observed = truth[:, :window]
        member_below = candidate <= threshold[:, None, None]
        truth_below = observed <= threshold[:, None]
        member_values[:, h_index, 0] = member_below.sum(axis=2)
        truth_values[:, h_index, 0] = truth_below.sum(axis=1)
        member_values[:, h_index, 1] = np.sum(
            np.maximum(threshold[:, None, None] - candidate, 0), axis=2
        )
        truth_values[:, h_index, 1] = np.sum(
            np.maximum(threshold[:, None] - observed, 0), axis=1
        )
        member_values[:, h_index, 2] = candidate.min(axis=2)
        truth_values[:, h_index, 2] = observed.min(axis=1)
    orders = np.argsort(member_values, axis=3).astype(np.uint8)
    return {
        "member_onset": member_onset,
        "truth_onset": truth_onset,
        "member_values": member_values,
        "truth_values": truth_values,
        "orders": orders,
    }


def numpy_components(data: dict[str, np.ndarray], weights: np.ndarray) -> np.ndarray:
    rows = []
    onset = data["member_onset"]
    truth_onset = data["truth_onset"]
    values = data["member_values"]
    truths = data["truth_values"]
    for h_index, window in enumerate(HORIZONS):
        event_probability = np.sum(weights * (onset < window), axis=1)
        observed_event = truth_onset < window
        brier = (event_probability - observed_event) ** 2
        days = np.arange(window)
        cdf = np.sum(
            weights[:, :, None] * (onset[:, :, None] <= days[None, None, :]), axis=1
        )
        observed_cdf = truth_onset[:, None] <= days[None, :]
        onset_rps = np.mean((cdf - observed_cdf) ** 2, axis=1)
        local = [brier, onset_rps]
        for metric_index in range(3):
            local.append(weighted_crps(
                values[:, h_index, metric_index],
                truths[:, h_index, metric_index], weights,
            ))
        rows.extend(local)
    return np.column_stack(rows).astype(np.float32)


def equal_basin_mean(values: np.ndarray, basin: np.ndarray) -> np.ndarray:
    return np.mean([
        values[basin == value].mean(axis=0) for value in np.unique(basin)
    ], axis=0)


def save_dataset(directory: str | Path, data: dict[str, np.ndarray]) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in DATA_FIELDS:
        np.save(directory / f"{name}.npy", data[name], allow_pickle=False)


def load_dataset(directory: str | Path, mmap: bool = True) -> dict[str, np.ndarray]:
    directory = Path(directory)
    mode = "r" if mmap else None
    return {
        name: np.load(directory / f"{name}.npy", mmap_mode=mode, allow_pickle=False)
        for name in DATA_FIELDS
    }


def make_base_weights(distance: np.ndarray) -> np.ndarray:
    return distance_weights(distance, 40, 0.25)


def weighted_crps_torch_sorted(
    values: torch.Tensor,
    truth: torch.Tensor,
    weights: torch.Tensor,
    order: torch.Tensor,
) -> torch.Tensor:
    first = torch.sum(weights * torch.abs(values - truth[:, None]), dim=1)
    x = torch.gather(values, 1, order)
    w = torch.gather(weights, 1, order)
    cumulative_w = torch.cumsum(w, dim=1) - w
    cumulative_wx = torch.cumsum(w * x, dim=1) - w * x
    half_pairwise = torch.sum(w * (x * cumulative_w - cumulative_wx), dim=1)
    return first - half_pairwise


def component_losses(
    weights: torch.Tensor,
    member_onset: torch.Tensor,
    truth_onset: torch.Tensor,
    member_values: torch.Tensor,
    truth_values: torch.Tensor,
    orders: torch.Tensor,
) -> torch.Tensor:
    output = []
    for h_index, window in enumerate(HORIZONS):
        probability = torch.sum(weights * (member_onset < window), dim=1)
        event = (truth_onset < window).to(weights.dtype)
        output.append((probability - event) ** 2)
        days = torch.arange(window, device=weights.device)
        forecast_cdf = torch.sum(
            weights[:, :, None]
            * (member_onset[:, :, None] <= days[None, None, :]), dim=1,
        )
        truth_cdf = (truth_onset[:, None] <= days[None, :]).to(weights.dtype)
        output.append(torch.mean((forecast_cdf - truth_cdf) ** 2, dim=1))
        for metric_index in range(3):
            output.append(weighted_crps_torch_sorted(
                member_values[:, h_index, metric_index],
                truth_values[:, h_index, metric_index],
                weights,
                orders[:, h_index, metric_index].long(),
            ))
    return torch.stack(output, dim=1)


class ArrayDataset(torch.utils.data.Dataset):
    TENSOR_FIELDS = (
        "x", "static", "base_weights", "candidate_features", "member_onset",
        "truth_onset", "member_values", "truth_values", "orders", "case_weight",
    )

    def __init__(self, data: dict[str, np.ndarray]):
        self.data = data

    def __len__(self) -> int:
        return len(self.data["x"])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            name: torch.as_tensor(np.array(self.data[name][index], copy=True))
            for name in self.TENSOR_FIELDS
        }


class StandardEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(8, 48, batch_first=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (hidden, _) = self.lstm(x)
        return hidden[-1], x.new_zeros(())


class MassConservingEncoder(nn.Module):
    """Mass-conserving antecedent encoder following the MC-LSTM recurrence."""

    def __init__(self, cells: int = 48, aux_dim: int = 7):
        super().__init__()
        self.cells = cells
        self.redistribution_logits = nn.Parameter(torch.eye(cells))
        self.input_gate = nn.Linear(aux_dim + cells, cells)
        self.output_gate = nn.Linear(aux_dim + cells, cells)
        nn.init.orthogonal_(self.input_gate.weight)
        nn.init.zeros_(self.input_gate.bias)
        nn.init.orthogonal_(self.output_gate.weight)
        nn.init.constant_(self.output_gate.bias, -3.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mass = torch.expm1(torch.clamp(x[:, :, 1], min=0)) / 100.0
        auxiliary = torch.cat([x[:, :, :1], x[:, :, 2:]], dim=2)
        # Keep the physical ledger in float64 so the explicitly audited
        # conservation identity is not obscured by 90 accumulated float32
        # roundoff steps. Gates and learned parameters remain float32.
        mass_ledger = mass.double()
        c = torch.zeros((len(x), self.cells), dtype=torch.float64, device=x.device)
        released = torch.zeros(len(x), dtype=torch.float64, device=x.device)
        redistribution = torch.softmax(self.redistribution_logits.double(), dim=1)
        for step in range(x.shape[1]):
            total = torch.sum(c, dim=1, keepdim=True)
            normalized = c / torch.where(total > 0, total, torch.ones_like(total))
            gates = torch.cat([auxiliary[:, step], normalized.float()], dim=1)
            input_distribution = torch.softmax(self.input_gate(gates).double(), dim=1)
            output_fraction = torch.sigmoid(self.output_gate(gates)).double()
            available = (
                c @ redistribution
                + mass_ledger[:, step, None] * input_distribution
            )
            h = output_fraction * available
            c = available - h
            released = released + h.sum(dim=1)
        error = mass_ledger.sum(dim=1) - released - c.sum(dim=1)
        return torch.log1p(c).float(), torch.max(torch.abs(error))


class ResidualTrajectoryReweighter(nn.Module):
    def __init__(self, kind: str, n_static: int = 5, n_candidate_features: int = 23):
        super().__init__()
        if kind not in {"standard_lstm", "mc_lstm"}:
            raise ValueError(kind)
        self.kind = kind
        self.encoder = StandardEncoder() if kind == "standard_lstm" else MassConservingEncoder()
        self.static_net = nn.Sequential(
            nn.Linear(n_static, 16), nn.SiLU(), nn.Linear(16, 12), nn.SiLU()
        )
        self.query = nn.Sequential(nn.Linear(60, 64), nn.SiLU(), nn.Linear(64, 32))
        self.candidate = nn.Sequential(
            nn.Linear(n_candidate_features, 48), nn.SiLU(), nn.Linear(48, 32)
        )
        self.residual_score = nn.Sequential(
            nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)
        nn.init.zeros_(self.residual_score[-1].weight)
        nn.init.zeros_(self.residual_score[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        static: torch.Tensor,
        candidate_features: torch.Tensor,
        base_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, audit = self.encoder(x)
        state = torch.cat([encoded, self.static_net(static)], dim=1)
        query = self.query(state)[:, None, :]
        candidate = self.candidate(candidate_features)
        residual = torch.sum(query * candidate, dim=2) / math.sqrt(query.shape[2])
        residual = residual + self.residual_score(candidate).squeeze(-1)
        negative_infinity = torch.full_like(base_weights, float("-inf"))
        base_logits = torch.where(
            base_weights > 0, torch.log(torch.clamp(base_weights, min=1e-30)),
            negative_infinity,
        )
        return torch.softmax(base_logits + residual, dim=1), audit


def kl_from_base(weights: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    active = base > 0
    log_ratio = torch.where(
        active,
        torch.log(torch.clamp(weights, min=1e-30))
        - torch.log(torch.clamp(base, min=1e-30)),
        torch.zeros_like(weights),
    )
    return torch.sum(torch.where(active, weights * log_ratio, torch.zeros_like(weights)), dim=1)


def objective_per_case(
    model: ResidualTrajectoryReweighter,
    batch: dict[str, torch.Tensor],
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weights, mass_error = model(
        batch["x"].float(), batch["static"].float(),
        batch["candidate_features"].float(), batch["base_weights"].float(),
    )
    components = component_losses(
        weights,
        batch["member_onset"], batch["truth_onset"],
        batch["member_values"].float(), batch["truth_values"].float(),
        batch["orders"],
    )
    normalized = torch.mean(components / scales[None, :], dim=1)
    loss = normalized + 0.01 * kl_from_base(weights, batch["base_weights"].float())
    return loss, weights, mass_error
