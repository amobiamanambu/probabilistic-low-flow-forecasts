#!/usr/bin/env python3
"""Tables behind Figure 9 for the weighted-matching forecast: reliability of
the occurrence probability over all forecasts, and one worked forecast example.

    python run_forecast_example.py --workers 4      (repeat until it says finished)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import run_weighted_matching as W
from analysis.analysis_lib import (
    HYDROGRAPH_FEATURES, PATH_COLUMNS, analog_candidates, benchmark_config,
    distance_weights, extension_cases, load_daily,
)

PARTS = W.RESULTS / "occurrence_probability/by_basin"
EXAMPLE_GAGE = "12025000"
EXAMPLE_NAME = "Newaukum River near Chehalis, Washington"
TOP_PATHS = 15


def forecast(gage: str):
    """Selected analog ensemble for every evaluation forecast of one gage."""
    config = benchmark_config()
    frame = load_daily(W.DAILY / f"{gage}.csv.gz")
    positive = frame.loc[frame["date"].le(W.FIT_END) & frame["q_mm_day"].gt(0), "q_mm_day"]
    scale = float(positive.median())
    cases = extension_cases(frame, scale, config)
    archive = cases[cases["future_date"].le(W.ARCHIVE_END)].reset_index(drop=True)
    test = cases[cases["date"].ge(W.EVALUATION_START) & cases["future_date"].le(pd.Timestamp(config["evaluation_end"]))]
    threshold = float((frame.loc[frame["date"].le(W.ARCHIVE_END), "q_mm_day"] / scale).dropna().quantile(0.10))
    test = test[test["q"].gt(threshold)].reset_index(drop=True)
    selected = json.loads(W.required(W.SELECTION).read_text(encoding="utf-8"))["selected"]
    paths, distance = analog_candidates(
        archive, test, HYDROGRAPH_FEATURES, True,
        W.weights_for(selected["season_weight"], selected["discharge_weight"]),
    )
    k = selected["k"]
    weights = distance_weights(distance.copy(), k, selected["temperature"])[:, :k].astype(np.float64)
    weights /= weights.sum(axis=1, keepdims=True)
    return test, paths[:, :k], weights, threshold, scale


def one(gage: str) -> str:
    destination = PARTS / f"{gage}.npz"
    if destination.exists():
        return "kept"
    test, paths, weights, threshold, _ = forecast(gage)
    below = paths <= threshold
    truth = test[PATH_COLUMNS].to_numpy(np.float32) <= threshold
    probability = np.stack([np.sum(weights * below[:, :, :h].any(axis=2), axis=1) for h in W.HORIZONS], axis=1)
    observed = np.stack([truth[:, :h].any(axis=1) for h in W.HORIZONS], axis=1)
    temporary = destination.with_name(destination.name + ".tmp.npz")
    np.savez_compressed(temporary, probability=probability.astype(np.float32), observed=observed,
                        date=test["date"].to_numpy().astype("datetime64[D]").astype(str))
    temporary.replace(destination)
    return "done"


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cumulative, q * cumulative[-1]), len(values) - 1)])


def finish(gages: list[str]) -> None:
    W.TABLES.mkdir(parents=True, exist_ok=True)
    probability, observed = [], []
    for gage in gages:
        with np.load(PARTS / f"{gage}.npz") as part:
            probability.append(part["probability"]); observed.append(part["observed"])
    basin_probability = np.array([p.mean(axis=0) for p in probability])   # one row per basin
    basin_frequency = np.array([o.mean(axis=0) for o in observed])
    probability, observed = np.concatenate(probability), np.concatenate(observed)
    reliability, metrics = [], []
    for j, lead in enumerate(W.HORIZONS):
        p, o = probability[:, j].astype(float), observed[:, j]
        bins = np.minimum((p * 10).astype(int), 9)
        for b in range(10):
            inside = bins == b
            reliability.append({"lead_days": lead, "bin": b, "n_basins": len(gages), "n_cases": int(inside.sum()),
                                "forecast_probability": float(p[inside].mean()), "observed_frequency": float(o[inside].mean())})
        metrics.append({"lead_days": lead, "n_basins": len(gages), "n_cases": len(p), "n_events": int(o.sum()),
                        "prevalence": float(basin_frequency[:, j].mean()),          # mean over basins, as before
                        "mean_probability": float(basin_probability[:, j].mean())})
    pd.DataFrame(reliability).to_csv(W.TABLES / "figure_09_population_occurrence_reliability.csv", index=False)
    pd.DataFrame(metrics).to_csv(W.TABLES / "figure_09_population_occurrence_metrics.csv", index=False)

    # Worked example: the same gage as before; the issue date whose forecast
    # 120-day occurrence probability is closest to 0.5 (the outcome is not used).
    gage = EXAMPLE_GAGE
    test, paths, weights, threshold, scale = forecast(gage)
    below = paths <= threshold
    p120 = np.sum(weights * below.any(axis=2), axis=1)
    i = int(np.abs(p120 - 0.5).argmin())
    member, w = paths[i].astype(float) * scale, weights[i]
    truth = test[PATH_COLUMNS].to_numpy(float)[i] * scale
    q0, u = float(test["q"].iloc[i]) * scale, threshold * scale
    onset = np.where(below[i].any(axis=1), below[i].argmax(axis=1), 10**6)
    daily = [{"day": 0, "observed": q0, "q10": q0, "q50": q0, "q90": q0, "daily_probability": 0.0,
              "cumulative_probability": 0.0, "observed_event_by_day": 0.0, "observed_below": False, "threshold": u}]
    for day in range(1, 121):
        column = member[:, day - 1]
        daily.append({"day": day, "observed": truth[day - 1],
                      "q10": weighted_quantile(column, w, 0.1), "q50": weighted_quantile(column, w, 0.5),
                      "q90": weighted_quantile(column, w, 0.9),
                      "daily_probability": float(np.sum(w * (column <= u))),
                      "cumulative_probability": float(np.sum(w * (onset <= day - 1))),
                      "observed_event_by_day": float((truth[:day] <= u).any()),
                      "observed_below": bool(truth[day - 1] <= u), "threshold": u})
    pd.DataFrame(daily).to_csv(W.TABLES / "figure_09_case_daily.csv", index=False)
    rows = []
    for rank, index in enumerate(np.argsort(-w, kind="stable")[:TOP_PATHS], start=1):
        for day in range(1, 121):
            rows.append({"path_rank": rank, "candidate_index": int(index), "day": day,
                         "streamflow_mm_day": member[index, day - 1], "weight": w[index], "relative_weight": w[index] / w.max()})
    pd.DataFrame(rows).to_csv(W.TABLES / "figure_09_case_top_weighted_paths.csv", index=False)
    # window minimum as a multiple of the Q10 threshold, as in the figure
    pd.DataFrame([{"horizon": h, "target": "minimum", "q10": weighted_quantile(member[:, :h].min(axis=1) / u, w, 0.1),
                   "median": weighted_quantile(member[:, :h].min(axis=1) / u, w, 0.5),
                   "q90": weighted_quantile(member[:, :h].min(axis=1) / u, w, 0.9), "observed": float(truth[:h].min() / u)}
                  for h in W.HORIZONS]).to_csv(W.TABLES / "figure_09_case_window_minimum.csv", index=False)
    pd.DataFrame([{"case": "main_probability_050", "gage_id": gage, "station": EXAMPLE_NAME,
                   "issue_date": str(pd.Timestamp(test["date"].iloc[i]).date()), "selection_target_probability": 0.5,
                   "predicted_120_day_event_probability": float(p120[i]),
                   "observed_120_day_event": bool((truth <= u).any()), "selection_used_observed_outcome": False}]).to_csv(
        W.TABLES / "figure_09_case_metadata.csv", index=False)
    print(pd.DataFrame(metrics).round(4).to_string(index=False))
    print("example:", gage, str(pd.Timestamp(test["date"].iloc[i]).date()), "probability", round(float(p120[i]), 3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--budget", type=float, default=1e9)
    args = parser.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    gages = [row["GAGE_ID"] for row in W.evaluation_rows()]
    todo = [g for g in gages if not (PARTS / f"{g}.npz").exists()]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        waiting, live = iter(todo), set()
        for _ in range(args.workers * 2):
            gage = next(waiting, None)
            if gage is not None:
                live.add(pool.submit(one, gage))
        while live:
            finished = next(as_completed(live))
            live.remove(finished)
            finished.result()
            gage = next(waiting, None) if time.time() - start < args.budget else None
            if gage is not None:
                live.add(pool.submit(one, gage))
    left = sum(not (PARTS / f"{g}.npz").exists() for g in gages)
    print(f"gages finished {len(gages) - left}/{len(gages)} ({time.time() - start:.0f} s)", flush=True)
    if left:
        print("Run the same command again to continue.")
        return
    finish(gages)


if __name__ == "__main__":
    main()
