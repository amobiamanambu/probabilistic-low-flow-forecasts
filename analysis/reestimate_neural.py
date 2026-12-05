"""Re-estimate the six archived neural models with time-restricted preprocessing."""

from __future__ import annotations


import numpy as np
import pandas as pd
import torch

from analysis.lib.daily import load_daily
from analysis.paths import DAILY, DEVELOPMENT, NEURAL_RESULTS, required
from analysis.neural_challenge_common import LOOKBACK, SEEDS, STATIC_COLUMNS, load_dataset, sha256
from analysis.neural_inputs import input_matrix as original_inputs
from analysis import run_neural_challenge_confirmation as assess
from analysis import summarize_neural_challenge as summarize
from analysis.train_neural_challenge import train_one


HERE = NEURAL_RESULTS
ARCHIVED = HERE / "challenge_data"
TRAIN_END = pd.Timestamp("2009-12-31")
EVALUATION_HISTORY_END = pd.Timestamp("2015-12-31")
PARTITIONS = ("development_fit", "development_validation")
KINDS = ("standard_lstm", "mc_lstm")
FEATURES = HERE / "historical_preprocessing.npz"
CHECKPOINTS = HERE / "checkpoints"
EVALUATION = HERE / "evaluation"
SPAN_FOR_CURRENT_BASIN = np.nan


def historic_span(frame: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    dates = frame.loc[frame["q_mm_day"].notna() & frame["date"].le(cutoff), "date"]
    return float((dates.iloc[-1] - dates.iloc[0]).days / 365.25) if len(dates) else np.nan


def corrected_inputs(frame: pd.DataFrame, scale: float, cutoff: pd.Timestamp) -> np.ndarray:
    fixed = frame.copy()
    before = fixed["date"].le(cutoff)
    median = fixed.loc[before, "tmean_c"].median()
    fixed["tmean_c"] = fixed["tmean_c"].fillna(median if np.isfinite(median) else 0.0)
    first_valid = fixed["q_mm_day"].first_valid_index()
    values = original_inputs(fixed, scale)
    if first_valid is not None:
        # Leading gaps have no antecedent measurement. Preserve the observed-value indicator.
        values[:first_valid, 0] = 0
    return values


def extract_development():
    old = {partition: load_dataset(ARCHIVED / partition) for partition in PARTITIONS}
    panel = pd.read_csv(required(DEVELOPMENT), dtype={"GAGE_ID": str}).set_index("GAGE_ID")
    span = pd.Series(np.nan, index=panel.index, name="record_years")
    corrected = {part: old[part]["x"].copy() for part in PARTITIONS}
    for gage in panel.index:
        file = DAILY / f"{gage}.csv.gz"
        if not file.exists():
            continue
        frame = load_daily(file)
        span.loc[gage] = historic_span(frame, TRAIN_END)
        dates = pd.Index(frame["date"])
        positive = frame.loc[frame["q_mm_day"].gt(0) & frame["date"].le(TRAIN_END), "q_mm_day"]
        for part, data in old.items():
            affected = np.flatnonzero(data["gage"] == gage)
            if affected.size:
                values = corrected_inputs(frame, positive.median(), TRAIN_END)
                indices = dates.get_indexer(data["date"][affected])
                assert (indices >= LOOKBACK - 1).all()
                corrected[part][affected] = np.stack([
                    values[index - LOOKBACK + 1:index + 1] for index in indices
                ])
    attrs = panel[list(STATIC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    attrs["record_years"] = span
    median = attrs.median().fillna(0.0)
    filled = attrs.fillna(median)
    mean = filled.mean()
    sd = filled.std(ddof=0).where(lambda values: values > 0, 1.0)
    scaled = ((filled - mean) / sd).astype(np.float32)
    with np.load(ARCHIVED / "preprocessing.npz") as archived:
        original_preprocessing = dict(archived)
    for partition, data in old.items():
        x = corrected[partition]
        assert np.array_equal(x[..., [0, 1, 2, 4, 5, 6, 7]], data["x"][..., [0, 1, 2, 4, 5, 6, 7]])
        static = scaled.loc[data["gage"], :].to_numpy()
        assert np.allclose(static[:, :4], data["static"][:, :4], rtol=1e-7, atol=1e-7)
        np.save(HERE / f"{partition}_x.npy", x, allow_pickle=False)
        np.save(HERE / f"{partition}_static.npy", static, allow_pickle=False)
        print(
            partition, "changed temperature forecast windows",
            np.any(x[..., 3] != data["x"][..., 3], axis=1).sum(),
            "changed record-length values", (static[:, 4] != data["static"][:, 4]).sum(),
            flush=True,
        )
    np.savez(FEATURES, **{
        **original_preprocessing,
        "static_median": median.to_numpy(np.float32),
        "static_mean": mean.to_numpy(np.float32),
        "static_scale": sd.to_numpy(np.float32),
    })
    span.to_csv(HERE / "development_discharge_record_span.csv")


def get_development(partition: str) -> dict:
    data = load_dataset(ARCHIVED / partition)
    for field in ("x", "static"):
        data[field] = np.load(HERE / f"{partition}_{field}.npy", mmap_mode="r")
    return data


def train(kind: str, seed: int, threads: int):
    torch.set_num_threads(threads)
    with np.load(FEATURES) as preprocessing:
        scales = torch.from_numpy(preprocessing["component_scales"])
    CHECKPOINTS.mkdir(exist_ok=True)
    path = CHECKPOINTS / f"{kind}_seed{seed}.pt"
    if path.exists():
        raise FileExistsError(path)
    state, history = train_one(
        kind, seed, get_development("development_fit"),
        get_development("development_validation"), scales
    )
    state["preprocessing_sha256"] = sha256(FEATURES)
    history.to_csv(CHECKPOINTS / f"{kind}_seed{seed}_history.csv", index=False)
    torch.save(state, path)


def evaluation_inputs(frame: pd.DataFrame, scale: float) -> np.ndarray:
    global SPAN_FOR_CURRENT_BASIN
    SPAN_FOR_CURRENT_BASIN = historic_span(frame, EVALUATION_HISTORY_END)
    return corrected_inputs(frame, scale, EVALUATION_HISTORY_END)


ORIGINAL_STATIC_TRANSFORM = assess.transform_static


def evaluation_static(row: dict) -> np.ndarray:
    return ORIGINAL_STATIC_TRANSFORM({**row, "record_years": SPAN_FOR_CURRENT_BASIN})


def initialize_evaluation():
    assess.PREPROCESSING = FEATURES
    assess.CHECKPOINTS = CHECKPOINTS
    assess.input_matrix = evaluation_inputs
    assess.transform_static = evaluation_static
    assess.initialize_worker()


def score(job: dict):
    return assess.score_one(job, str(EVALUATION / "by_basin"))
