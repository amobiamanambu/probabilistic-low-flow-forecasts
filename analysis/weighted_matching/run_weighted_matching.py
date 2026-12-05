#!/usr/bin/env python3
"""Analog ensemble forecast with weighted state matching.

The submitted forecast finds historical analogs with 11 antecedent-state
variables that all count the same in the distance. Here the two season
variables and the current discharge can count more. Everything else is the
submitted method: 101 nearest hydrographs, rescaling by issue-date discharge,
k retained members and distance weighting with parameter tau.

Steps
  select     development basins, 2014-2015: search season weight, discharge
             weight, k and tau with the submitted rule (largest worst-case
             gain over the submitted equal-weight analog ensemble)
  evaluate   evaluation basins, 2016-2025: score the forecasts at 30, 60, 90
             and 120 days, with the threshold and ensemble-size sensitivity
  summarize  score reductions with bootstrap intervals and the figure tables

Every step can be stopped and started again; finished pieces are kept.

    python run_weighted_matching.py select --workers 4
    python run_weighted_matching.py evaluate --workers 4
    python run_weighted_matching.py summarize
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from analysis.analysis_lib import (  # noqa: E402
    HYDROGRAPH_FEATURES, MEMBERS, METRICS, PATH_COLUMNS, SEASON_FEATURES,
    TARGET_TO_METRIC, WINDOWS, ScoreArrays, analog_candidates, benchmark_config,
    concatenate, distance_weights, extension_cases, load_daily, score_weights,
    score_weights_windows,
)
from analysis.paths import (  # noqa: E402
    DAILY, DEVELOPMENT as PANEL, FIGURE_TABLES as TABLES, MANIFEST, STATION_METADATA,
    WEIGHTED_RESULTS as RESULTS, required,
)

DEVELOPMENT = RESULTS / "development"
BY_BASIN = RESULTS / "by_basin"
SELECTION = RESULTS / "SELECTED_WEIGHTED_MATCHING.json"

SEASON_WEIGHTS = (1.0, 1.5, 2.0, 2.5, 3.0)
DISCHARGE_WEIGHTS = (1.0, 1.5, 2.0, 2.5, 3.0)
K_VALUES = (5, 10, 15, 20, 30, 40, 60, 80, 101)
TAUS = (0.25, 0.5, 1.0, 2.0, 4.0)
SUBMITTED_K, SUBMITTED_TAU = 40, 0.25
HORIZONS = (30, 60, 90, 120)
TARGETS = tuple(TARGET_TO_METRIC)
FIT_END = pd.Timestamp("2009-12-31")
ARCHIVE_END = pd.Timestamp("2015-12-31")
EVALUATION_START = pd.Timestamp("2016-01-01")
REPLICATES = 3000
SEED = 20261205
ALL, REFERENCE = "all_tier1_tier2", "reference_tier1_tier2"
THRESHOLDS = {
    "q05_full": "Q5, record through 2015",
    "q20_full": "Q20, record through 2015",
    "q10_1980_2009": "Q10, 1980-2009",
    "q10_1996_2015": "Q10, 1996-2015",
}


def weights_for(season: float, discharge: float) -> dict[str, float]:
    if season == 1 and discharge == 1:
        return {}          # submitted matching: every state variable counts the same
    return {"doy_sin": season, "doy_cos": season, "log_q": discharge}


def parse_bool(value) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in {"true", "1", "yes"}


# ----------------------------------------------------------------------------
# select: development basins, 2014-2015
# ----------------------------------------------------------------------------
PREPARED: list = []


def initialize_development_worker(prepared: list) -> None:
    """Give every worker the prepared development cases, including with spawn."""
    global PREPARED
    PREPARED = prepared


def prepare_development() -> list:
    """Same basins, dates and threshold as analysis_lib.build_validation_arrays."""
    config = benchmark_config()
    panel = pd.read_csv(required(PANEL), dtype={"GAGE_ID": str})
    out = []
    for _, row in panel.reset_index(drop=True).iterrows():
        gage = str(row["GAGE_ID"]).zfill(8)
        source = DAILY / f"{gage}.csv.gz"
        if not source.exists():
            continue
        frame = load_daily(source)
        positive = frame.loc[frame["date"].le(FIT_END) & frame["q_mm_day"].gt(0), "q_mm_day"]
        if positive.empty:
            continue
        scale = float(positive.median())
        cases = extension_cases(frame, scale, config)
        archive = cases[cases["future_date"].le(FIT_END)].copy()
        validation = cases[cases["date"].ge(pd.Timestamp("2014-01-01"))
                           & cases["future_date"].le(ARCHIVE_END)].copy()
        threshold = float((frame.loc[frame["date"].le(FIT_END), "q_mm_day"] / scale).dropna().quantile(0.10))
        validation = validation[validation["q"].gt(threshold)].reset_index(drop=True)
        if len(archive) < MEMBERS or len(validation) < 10 or not np.isfinite(threshold):
            continue
        group = str(row.get("spatial_group", row.get("AGGECOREGION", "Unknown")))
        out.append((gage, group, archive, validation, threshold))
    return out


def development_arrays(feature_weights) -> ScoreArrays:
    parts = []
    for gage, group, archive, validation, threshold in PREPARED:
        candidates, distance = analog_candidates(archive, validation, HYDROGRAPH_FEATURES, True, feature_weights)
        n = len(validation)
        parts.append(ScoreArrays(
            q0=validation["q"].to_numpy(np.float32), threshold=np.full(n, threshold, np.float32),
            truth=validation[PATH_COLUMNS].to_numpy(np.float32), candidates=candidates, distance=distance,
            gage=np.full(n, gage, dtype=object), group=np.full(n, group, dtype=object)))
    return concatenate(parts)


def mean_scores(scores: pd.DataFrame) -> pd.Series:
    return scores.groupby("lead_days")[list(METRICS)].mean().stack()


def submitted_equal_weight_means() -> None:
    """Mean development scores of the submitted equal-weight analog ensemble."""
    destination = DEVELOPMENT / "submitted_equal_weight_means.csv"
    if destination.exists():
        return
    arrays = development_arrays(None)
    equal = np.full((len(arrays.truth), MEMBERS), 1.0 / MEMBERS, dtype=np.float32)
    mean_scores(score_weights("equal", equal, arrays)).rename("score").to_csv(destination)


def search_pair(pair: tuple[float, float]) -> str:
    season, discharge = pair
    destination = DEVELOPMENT / f"season{season:g}_discharge{discharge:g}.csv"
    if destination.exists():
        return "kept"
    arrays = development_arrays(weights_for(season, discharge))
    baseline = pd.read_csv(DEVELOPMENT / "submitted_equal_weight_means.csv", index_col=[0, 1])["score"]
    rows = []
    for k, tau in itertools.product(K_VALUES, TAUS):
        weights = distance_weights(arrays.distance.copy(), k, tau)
        means = mean_scores(score_weights("candidate", weights, arrays))
        effective = float(np.mean(1.0 / np.sum(weights ** 2, axis=1)))
        for (lead, metric), value in means.items():
            rows.append({"season_weight": season, "discharge_weight": discharge, "k": k, "temperature": tau,
                         "lead_days": int(lead), "metric": metric, "candidate_mean": value,
                         "baseline_mean": baseline[(lead, metric)],
                         "gain": 1.0 - value / max(baseline[(lead, metric)], 1e-12),
                         "mean_effective_members": effective})
    temporary = destination.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(destination)
    return "done"


def choose(summary: pd.DataFrame, metrics=METRICS) -> dict:
    """The submitted rule: largest worst-case gain, then mean gain, then effective size."""
    keys = ["season_weight", "discharge_weight", "k", "temperature"]
    ranked = summary[summary["metric"].isin(metrics)].groupby(keys, as_index=False).agg(
        robust_gain=("gain", "min"), mean_gain=("gain", "mean"),
        mean_effective_members=("mean_effective_members", "first"))
    ranked = ranked.sort_values(
        ["robust_gain", "mean_gain", "mean_effective_members", "k", "temperature", "season_weight", "discharge_weight"],
        ascending=[False, False, False, False, True, True, True])
    best = ranked.iloc[0]
    return {"season_weight": float(best["season_weight"]), "discharge_weight": float(best["discharge_weight"]),
            "k": int(best["k"]), "temperature": float(best["temperature"]),
            "minimum_validation_gain": float(best["robust_gain"]),
            "mean_validation_gain": float(best["mean_gain"]),
            "mean_effective_members": float(best["mean_effective_members"])}


def run_select(workers: int, budget: float) -> None:
    DEVELOPMENT.mkdir(parents=True, exist_ok=True)
    pairs = list(itertools.product(SEASON_WEIGHTS, DISCHARGE_WEIGHTS))
    todo = [p for p in pairs if not (DEVELOPMENT / f"season{p[0]:g}_discharge{p[1]:g}.csv").exists()]
    start = time.time()
    if todo:
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = prepare_development()
        print(f"development basins={len(prepared)} forecasts={sum(len(p[3]) for p in prepared)}", flush=True)
        # All nearest-neighbor searches run in the worker processes.
        with ProcessPoolExecutor(
            max_workers=workers, initializer=initialize_development_worker, initargs=(prepared,),
        ) as pool:
            pool.submit(submitted_equal_weight_means).result()
            waiting, live = iter(todo), set()
            for _ in range(workers):
                pair = next(waiting, None)
                if pair is not None:
                    live.add(pool.submit(search_pair, pair))
            while live:
                finished = next(as_completed(live))
                live.remove(finished)
                finished.result()
                pair = next(waiting, None) if time.time() - start < budget else None
                if pair is not None:
                    live.add(pool.submit(search_pair, pair))
    left = [p for p in pairs if not (DEVELOPMENT / f"season{p[0]:g}_discharge{p[1]:g}.csv").exists()]
    print(f"weight pairs finished {len(pairs) - len(left)}/{len(pairs)} ({time.time() - start:.0f} s)", flush=True)
    if left:
        print("Run the same command again to continue.")
        return
    summary = pd.concat([pd.read_csv(f) for f in sorted(DEVELOPMENT.glob("season*_discharge*.csv"))], ignore_index=True)
    summary.to_csv(RESULTS / "development_search.csv", index=False)
    unweighted = summary[summary["season_weight"].eq(1) & summary["discharge_weight"].eq(1)]
    selected = choose(summary)
    at_selected = summary[summary["season_weight"].eq(selected["season_weight"])
                          & summary["discharge_weight"].eq(selected["discharge_weight"])]
    receipt = {
        "selection_period": "2014-01-01/2015-12-31",
        "development_basins": 187, "rule": "largest worst-case gain over the submitted equal-weight analog ensemble (60, 90, 120 days; five characteristics)",
        "season_weights_searched": list(SEASON_WEIGHTS), "discharge_weights_searched": list(DISCHARGE_WEIGHTS),
        "k_values": list(K_VALUES), "temperatures": list(TAUS), "grid_size": int(summary.groupby(["season_weight", "discharge_weight", "k", "temperature"]).ngroups),
        "selected": selected,
        "submitted_search_without_weights": choose(unweighted),
        "selected_for_one_characteristic_at_selected_weights": {
            target: choose(at_selected, (metric,)) for target, metric in TARGET_TO_METRIC.items()},
    }
    SELECTION.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("selected", "submitted_search_without_weights")}, indent=2))
    table = summary.groupby(["season_weight", "discharge_weight", "k", "temperature"])["gain"].min().reset_index()
    best = table.loc[table.groupby(["season_weight", "discharge_weight"])["gain"].idxmax()]
    print("worst-case gain (%) of the best k and tau; rows season weight, columns discharge weight")
    print((100 * best.pivot(index="season_weight", columns="discharge_weight", values="gain")).round(2).to_string())


# ----------------------------------------------------------------------------
# evaluate: evaluation basins, 2016-2025
# ----------------------------------------------------------------------------
def score_arrays(test, threshold, paths, distance, gage, group, keep=None) -> ScoreArrays:
    keep = slice(None) if keep is None else keep
    n = len(test.iloc[keep]) if not isinstance(keep, slice) else len(test)
    return ScoreArrays(
        q0=test["q"].to_numpy(np.float32)[keep], threshold=np.full(n, threshold, np.float32),
        truth=test[PATH_COLUMNS].to_numpy(np.float32)[keep], candidates=paths[keep], distance=distance[keep],
        gage=np.full(n, gage, dtype=object), group=np.full(n, group, dtype=object))


def evaluate_basin(task: tuple[dict, dict]) -> str:
    row, selected = task
    gage = str(row["GAGE_ID"]).zfill(8)
    destination = BY_BASIN / f"{gage}.csv.gz"
    if destination.exists():
        return "kept"
    try:
        config = benchmark_config()
        frame = load_daily(DAILY / f"{gage}.csv.gz")
        positive = frame.loc[frame["date"].le(FIT_END) & frame["q_mm_day"].gt(0), "q_mm_day"]
        scale = float(positive.median())
        cases = extension_cases(frame, scale, config)
        archive = cases[cases["future_date"].le(ARCHIVE_END)].reset_index(drop=True)
        test = cases[cases["date"].ge(EVALUATION_START)
                     & cases["future_date"].le(pd.Timestamp(config["evaluation_end"]))]
        history = frame.loc[frame["date"].le(ARCHIVE_END), ["date", "q_mm_day"]].copy()
        history["q"] = history["q_mm_day"] / scale
        threshold = float(history["q"].dropna().quantile(0.10))
        test = test[test["q"].gt(threshold)].reset_index(drop=True)
        if (len(archive), len(test)) != (int(row["archive_cases"]), int(row["test_cases"])):
            raise RuntimeError("sample does not reproduce the submitted counts")
        group = str(row["spatial_group"])
        feature_weights = weights_for(selected["season_weight"], selected["discharge_weight"])
        k, tau = selected["k"], selected["temperature"]
        new_paths, new_distance = analog_candidates(archive, test, HYDROGRAPH_FEATURES, True, feature_weights)
        old_paths, old_distance = analog_candidates(archive, test, HYDROGRAPH_FEATURES, True, {})
        seasonal_paths, _ = analog_candidates(archive, test, SEASON_FEATURES, False)
        n = len(test)
        equal = np.full((n, MEMBERS), 1.0 / MEMBERS, dtype=np.float32)
        new_weights = distance_weights(new_distance.copy(), k, tau)
        forecasts = {
            "seasonal_climatology": (seasonal_paths, equal),
            "uniform_state_analog": (new_paths, equal),
            "joint": (new_paths, new_weights),
            "equal_k": (new_paths, distance_weights(np.ones_like(new_distance), k, 1.0)),
            "distance_101": (new_paths, distance_weights(new_distance.copy(), MEMBERS, tau)),
            "submitted_uniform": (old_paths, equal),
            "submitted_joint": (old_paths, distance_weights(old_distance.copy(), SUBMITTED_K, SUBMITTED_TAU)),
        }
        for size in (15, 20, 30, 40, 60):
            if size != k:
                forecasts[f"k{size}"] = (new_paths, distance_weights(new_distance.copy(), size, tau))
        frames = []
        for name, (paths, weights) in forecasts.items():
            scored = score_weights_windows(name, weights, score_arrays(test, threshold, paths, weights, gage, group), HORIZONS)
            scored["scenario"] = "original"
            frames.append(scored)
        # Other low-flow thresholds, on the issue dates when discharge is above
        # both the original and the other threshold (same design as the
        # submitted threshold sensitivity analysis).
        in_1980_2009 = history["date"].between("1980-01-01", "2009-12-31")
        in_1996_2015 = history["date"].between("1996-01-01", "2015-12-31")
        other = {"q05_full": history["q"].dropna().quantile(0.05), "q20_full": history["q"].dropna().quantile(0.20)}
        for name, mask in (("q10_1980_2009", in_1980_2009), ("q10_1996_2015", in_1996_2015)):
            values = history.loc[mask, "q"].dropna()
            other[name] = values.quantile(0.10) if len(values) >= 3650 else np.nan
        q0 = test["q"].to_numpy(float)
        for name, value in other.items():
            if not np.isfinite(value):
                continue
            keep = np.flatnonzero(q0 > max(threshold, float(value)))
            if len(keep) < 50:
                continue
            for model in ("seasonal_climatology", "uniform_state_analog", "joint"):
                paths, weights = forecasts[model]
                scored = score_weights_windows(model, weights[keep], score_arrays(test, float(value), paths, weights, gage, group, keep), HORIZONS)
                scored["scenario"] = name
                frames.append(scored)
        output = pd.concat(frames, ignore_index=True)
        for key in ("quality_tier", "is_reference"):
            output[key] = row[key]
        temporary = destination.with_name(destination.name + ".tmp")
        output.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(destination)
        return "done"
    except Exception as error:  # keep every failure visible
        return f"failed {gage}: {type(error).__name__}: {error}"


def evaluation_rows() -> list[dict]:
    manifest = pd.read_csv(required(MANIFEST), dtype={"GAGE_ID": str})
    manifest = manifest[manifest["status"].isin(["eligible", "resumed"])].copy()
    manifest["GAGE_ID"] = manifest["GAGE_ID"].str.zfill(8)
    manifest["is_reference"] = manifest["is_reference"].map(parse_bool)
    return manifest.sort_values("GAGE_ID").to_dict(orient="records")


def run_evaluate(workers: int, budget: float) -> None:
    BY_BASIN.mkdir(parents=True, exist_ok=True)
    selected = json.loads(SELECTION.read_text(encoding="utf-8"))["selected"]
    rows = evaluation_rows()
    todo = [r for r in rows if not (BY_BASIN / f"{r['GAGE_ID']}.csv.gz").exists()]
    start, failures = time.time(), []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        waiting, live = iter(todo), set()
        for _ in range(workers * 2):
            row = next(waiting, None)
            if row is not None:
                live.add(pool.submit(evaluate_basin, (row, selected)))
        while live:
            finished = next(as_completed(live))
            live.remove(finished)
            result = finished.result()
            if result.startswith("failed"):
                failures.append(result)
            row = next(waiting, None) if time.time() - start < budget else None
            if row is not None:
                live.add(pool.submit(evaluate_basin, (row, selected)))
    left = sum(not (BY_BASIN / f"{r['GAGE_ID']}.csv.gz").exists() for r in rows)
    print(f"evaluation basins finished {len(rows) - left}/{len(rows)} ({time.time() - start:.0f} s) failures={failures[:3]}", flush=True)
    if left:
        print("Run the same command again to continue.")


# ----------------------------------------------------------------------------
# summarize
# ----------------------------------------------------------------------------
def resample_counts(strata: np.ndarray, rng) -> np.ndarray:
    """How often each basin is drawn in each bootstrap sample; basins are
    resampled within strata (same design as the submitted analysis)."""
    counts = np.zeros((REPLICATES, len(strata)), dtype=np.float32)
    for name in np.unique(strata):
        index = np.flatnonzero(strata == name)
        counts[:, index] = rng.multinomial(len(index), np.full(len(index), 1.0 / len(index)), size=REPLICATES)
    return counts


def compare(scores: pd.DataFrame, pairs, scenario: str, rng) -> pd.DataFrame:
    """Score reduction (%) from the ratio of mean basin scores, with paired
    bootstrap intervals. All comparisons at one horizon share the same samples."""
    part = scores[scores["scenario"].eq(scenario)]
    rows = []
    for cohort, subset in ((ALL, part), (REFERENCE, part[part["is_reference"]])):
        for lead in HORIZONS:
            local = subset[subset["lead_days"].eq(lead)]
            meta = local.drop_duplicates("GAGE_ID").set_index("GAGE_ID")
            strata = meta["spatial_group"].astype(str) + "|" + meta["quality_tier"].astype(str)
            if cohort == ALL:
                strata = strata + "|" + meta["is_reference"].astype(str)
            counts = resample_counts(strata.to_numpy(), rng)
            for target, metric in TARGET_TO_METRIC.items():
                wide = local.pivot(index="GAGE_ID", columns="model", values=metric).loc[meta.index]
                totals = pd.DataFrame(counts @ wide.to_numpy(np.float64), columns=wide.columns)
                for candidate, baseline in pairs:
                    draws = 100.0 * (1.0 - totals[candidate] / totals[baseline])
                    lower, upper = np.quantile(draws, [0.025, 0.975])
                    rows.append({
                        "scenario": scenario, "cohort": cohort, "n_basins": len(wide), "n_forecasts": int(meta["n"].sum()),
                        "candidate": candidate, "baseline": baseline, "target": target, "lead_days": lead,
                        "candidate_mean_score": float(wide[candidate].mean()), "baseline_mean_score": float(wide[baseline].mean()),
                        "gain_percent": 100.0 * (1.0 - wide[candidate].mean() / wide[baseline].mean()),
                        "lower95_percent": lower, "upper95_percent": upper,
                        "fraction_basins_improved": float((wide[candidate] < wide[baseline]).mean())})
    return pd.DataFrame(rows)


def basin_gains(scores: pd.DataFrame, candidate: str, baseline: str) -> pd.DataFrame:
    """Score reduction (%) at each basin, horizon and characteristic."""
    part = scores[scores["scenario"].eq("original") & scores["model"].isin([candidate, baseline])]
    rows = []
    for target, metric in TARGET_TO_METRIC.items():
        wide = part.pivot(index=["GAGE_ID", "is_reference", "lead_days"], columns="model", values=metric).reset_index()
        wide["target"] = target
        wide["gain_percent"] = np.where(wide[baseline].gt(0), 100 * (1 - wide[candidate] / wide[baseline]), np.nan)
        wide["improved"] = wide[candidate].lt(wide[baseline])
        rows.append(wide[["GAGE_ID", "is_reference", "lead_days", "target", "gain_percent", "improved"]])
    return pd.concat(rows, ignore_index=True)


def station_and_estimand_tables(scores, main, candidate="joint", baseline="uniform_state_analog"):
    """Tables behind Figure 5 (station results) and Figure 7 (other ways to average)."""
    gains = basin_gains(scores, candidate, baseline)
    station = gains.groupby(["GAGE_ID", "lead_days"], as_index=False).agg(
        characteristics_improved=("improved", "sum"), median_gain_percent=("gain_percent", "median"))
    rows = []
    for cohort, part in ((ALL, gains), (REFERENCE, gains[gains["is_reference"]])):
        mean_ratio = part.groupby(["lead_days", "target"])["gain_percent"].mean().rename("mean_basin_ratio_gain_percent")
        block = main[main["cohort"].eq(cohort) & main["candidate"].eq(candidate) & main["baseline"].eq(baseline)]
        rows.append(block[["cohort", "lead_days", "target", "gain_percent", "fraction_basins_improved"]].join(
            mean_ratio, on=["lead_days", "target"]))
    estimand = pd.concat(rows, ignore_index=True)[
        ["cohort", "lead_days", "target", "gain_percent", "mean_basin_ratio_gain_percent", "fraction_basins_improved"]]
    return station, estimand


def characteristic_weight_selection(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensemble size chosen when the five characteristics get unequal weights.
    For every weight combination in 5-point steps, the criterion is the weighted
    mean over characteristics of the smallest gain across 60, 90 and 120 days."""
    worst = summary.groupby(["k", "temperature", "metric"])["gain"].min().unstack("metric")[list(METRICS)]
    steps = 20
    combos = np.array([c for c in itertools.product(range(steps + 1), repeat=5) if sum(c) == steps]) / steps
    value = combos @ worst.to_numpy().T
    pick = value.argmax(axis=1)
    chosen = worst.index.to_frame(index=False).iloc[pick].reset_index(drop=True)
    table = pd.concat([chosen, pd.DataFrame(combos, columns=[f"weight_{t}" for t in TARGETS])], axis=1)
    rows = []
    for target in TARGETS:
        weight = (100 * table[f"weight_{target}"]).round().astype(int)
        counts = pd.crosstab(weight, table["k"])
        for w, line in counts.iterrows():
            for k, n in line.items():
                rows.append({"characteristic": target, "weight_percent": int(w), "k": int(k),
                             "n_combinations": int(n), "n_combinations_at_weight": int(line.sum())})
    return table, pd.DataFrame(rows)


def run_summarize() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(SELECTION.read_text(encoding="utf-8"))
    selected = receipt["selected"]
    files = sorted(BY_BASIN.glob("*.csv.gz"))
    combined = RESULTS / "basin_scores.csv.gz"
    if not combined.exists() or combined.stat().st_mtime < max(f.stat().st_mtime for f in files):
        scores = pd.concat([pd.read_csv(f, dtype={"GAGE_ID": str}) for f in files], ignore_index=True)
        scores.to_csv(combined, index=False, compression="gzip")
    scores = pd.read_csv(combined, dtype={"GAGE_ID": str})
    scores["GAGE_ID"] = scores["GAGE_ID"].str.zfill(8)
    scores["is_reference"] = scores["is_reference"].map(parse_bool)
    rng = np.random.default_rng(SEED)
    sizes = sorted(int(m[1:]) for m in scores["model"].unique() if m[0] == "k" and m[1:].isdigit())
    pairs = [("joint", "seasonal_climatology"), ("joint", "uniform_state_analog"),
             ("joint", "submitted_joint"), ("joint", "submitted_uniform"),
             ("submitted_joint", "seasonal_climatology"), ("submitted_joint", "submitted_uniform"),
             ("uniform_state_analog", "seasonal_climatology"), ("equal_k", "uniform_state_analog"),
             ("distance_101", "uniform_state_analog"), ("joint", "equal_k"),
             ("equal_k", "seasonal_climatology"), ("distance_101", "seasonal_climatology"),
             ("joint", "distance_101")]
    pairs += [(f"k{size}", "joint") for size in sizes]
    main = compare(scores, pairs, "original", rng)
    main.to_csv(RESULTS / "score_comparisons.csv", index=False)
    threshold = pd.concat([compare(scores, pairs[:2], name, rng) for name in THRESHOLDS], ignore_index=True)
    threshold.to_csv(RESULTS / "threshold_score_comparisons.csv", index=False)

    # ---- figure tables, in the layout the figure scripts already read
    label = {"uniform_state_analog": "Conditioned uniform", "seasonal_climatology": "Seasonal climatology"}
    atlas = main[main["candidate"].eq("joint") & main["baseline"].isin(label)].copy()
    atlas["baseline_label"] = atlas["baseline"].map(label)
    atlas[["cohort", "n_basins", "baseline", "baseline_label", "target", "lead_days", "gain_percent",
           "lower95_percent", "upper95_percent", "fraction_basins_improved"]].to_csv(
        TABLES / "figure_04_primary_evidence_atlas.csv", index=False)

    both = pd.concat([main[main["candidate"].eq("joint") & main["baseline"].isin(label)], threshold], ignore_index=True)
    both["threshold"] = both["scenario"].map({"original": "Q10, record through 2015 (original)", **THRESHOLDS})
    both[["scenario", "threshold", "cohort", "baseline", "target", "lead_days", "n_basins", "n_forecasts",
          "gain_percent", "lower95_percent", "upper95_percent", "fraction_basins_improved"]].sort_values(
        ["scenario", "cohort", "baseline", "target", "lead_days"]).to_csv(
        TABLES / "figure_11_threshold_sensitivity_scores.csv", index=False)

    station, estimand = station_and_estimand_tables(scores, main)
    if STATION_METADATA.is_file():
        places = pd.read_csv(STATION_METADATA, dtype={"GAGE_ID": str})
        places["GAGE_ID"] = places["GAGE_ID"].str.zfill(8)
        stations = scores[scores["scenario"].eq("original")].drop_duplicates(["GAGE_ID", "lead_days"])
        stations = stations[["GAGE_ID", "lead_days", "spatial_group", "quality_tier", "is_reference"]]
        sample = evaluation_rows()
        stations = stations.merge(pd.DataFrame(sample)[["GAGE_ID", "archive_cases", "test_cases"]],
                                  on="GAGE_ID", validate="many_to_one")
        station = stations.merge(station, on=["GAGE_ID", "lead_days"], validate="one_to_one")
        station = station.merge(places, on="GAGE_ID", validate="many_to_one")
        station.to_csv(TABLES / "figure_05_conus_station_results.csv", index=False)
    else:
        print(f"Map coordinates were unavailable at {STATION_METADATA}; writing station scores.")
        station.to_csv(TABLES / "figure_05_station_scores.csv", index=False)
    estimand.to_csv(TABLES / "figure_07_estimand_sensitivity.csv", index=False)

    def gain_of(candidate, baseline):
        block = main[main["candidate"].eq(candidate) & main["baseline"].eq(baseline)]
        return block.set_index(["cohort", "n_basins", "lead_days", "target"])["gain_percent"]
    decomposition = pd.concat({
        "gain_percent_joint_vs_seasonal": gain_of("joint", "seasonal_climatology"),
        "gain_percent_joint_vs_uniform": gain_of("joint", "uniform_state_analog"),
        "gain_percent_uniform_vs_seasonal": gain_of("uniform_state_analog", "seasonal_climatology")}, axis=1).reset_index()
    decomposition.insert(4, "metric", decomposition["target"].map(TARGET_TO_METRIC))
    decomposition.to_csv(TABLES / "figure_06_baseline_decomposition.csv", index=False)
    names = {"joint": "submitted_maximin", "equal_k": f"equal_k{selected['k']}",
             "distance_101": f"k101_tau{selected['temperature']:g}", "uniform_state_analog": "uniform_state_analog",
             "seasonal_climatology": "seasonal_climatology"}   # names the Figure 6 script expects
    wanted = [("uniform_state_analog", "seasonal_climatology"), ("equal_k", "seasonal_climatology"),
              ("distance_101", "seasonal_climatology"), ("joint", "seasonal_climatology"),
              ("equal_k", "uniform_state_analog"), ("distance_101", "uniform_state_analog"),
              ("joint", "uniform_state_analog"), ("joint", "equal_k"), ("joint", "distance_101")]
    steps = pd.concat([main[main["candidate"].eq(c) & main["baseline"].eq(b)] for c, b in wanted], ignore_index=True)
    steps = steps.assign(model=steps["candidate"].map(names), baseline=steps["baseline"].map(names)).rename(
        columns={"target": "characteristic", "fraction_basins_improved": "fraction_basins_with_lower_score"})
    steps[["cohort", "n_basins", "lead_days", "characteristic", "model", "baseline", "gain_percent", "lower95_percent",
           "upper95_percent", "fraction_basins_with_lower_score"]].to_csv(
        TABLES / "figure_06_member_selection_and_weighting.csv", index=False)

    summary = pd.read_csv(RESULTS / "development_search.csv")
    at = summary[summary["season_weight"].eq(selected["season_weight"]) & summary["discharge_weight"].eq(selected["discharge_weight"])]
    table, share = characteristic_weight_selection(at)
    table.to_csv(RESULTS / "characteristic_weight_scenarios.csv", index=False)
    share.to_csv(TABLES / "figure_12_ensemble_size_by_characteristic_weight.csv", index=False)
    frequency = table.groupby(["k", "temperature"]).size().rename("all_grid_scenarios").reset_index()
    positive = table[(table[[f"weight_{t}" for t in TARGETS]] > 0).all(axis=1)].groupby(["k", "temperature"]).size()
    frequency["positive_weight_scenarios"] = [int(positive.get((k, t), 0)) for k, t in zip(frequency["k"], frequency["temperature"])]
    frequency.rename(columns={"temperature": "weighting_parameter"}).to_csv(
        TABLES / "figure_12_parameter_selection_frequencies.csv", index=False)
    size_rows = main[main["baseline"].eq("joint")].copy()
    size_rows["k"] = size_rows["candidate"].str[1:].astype(int)
    size_rows = size_rows.rename(columns={"target": "characteristic", "fraction_basins_improved": "fraction_basins_with_lower_score"})
    size_rows["weighting_parameter"] = selected["temperature"]
    size_rows["model"] = size_rows["candidate"]
    size_rows["baseline"] = "submitted_maximin"   # name the Figure 12 script expects for the selected ensemble
    size_rows[["cohort", "n_basins", "lead_days", "characteristic", "k", "weighting_parameter", "model", "baseline",
               "gain_percent", "lower95_percent", "upper95_percent", "fraction_basins_with_lower_score"]].to_csv(
        TABLES / "figure_12_evaluation_paired_comparisons.csv", index=False)

    cells = at[["lead_days", "metric", "candidate_mean", "baseline_mean", "gain", "k", "temperature", "mean_effective_members"]]
    cells.to_csv(TABLES / "figure_03_validation_configuration_cells.csv", index=False)
    surface = at.groupby(["k", "temperature"]).agg(worst_gain=("gain", "min"), mean_gain=("gain", "mean"),
                                                    mean_effective_members=("mean_effective_members", "first")).reset_index()
    surface.to_csv(TABLES / "figure_03_validation_surfaces.csv", index=False)
    chosen = {**receipt["selected_for_one_characteristic_at_selected_weights"], "joint": selected}
    pd.DataFrame([{"target": t, "k": v["k"], "temperature": v["temperature"],
                   "minimum_validation_gain": v["minimum_validation_gain"], "mean_validation_gain": v["mean_validation_gain"],
                   "mean_effective_members": v["mean_effective_members"]} for t, v in chosen.items()]).to_csv(
        TABLES / "figure_03_selected_configurations.csv", index=False)

    pd.set_option("display.width", 220)
    show = main[main["cohort"].eq(ALL)]
    for candidate, baseline in pairs[:4]:
        block = show[show["candidate"].eq(candidate) & show["baseline"].eq(baseline)]
        text = block.assign(v=block.apply(lambda r: f"{r.gain_percent:.1f} ({r.lower95_percent:.1f}, {r.upper95_percent:.1f})", axis=1))
        print(f"\n{candidate} against {baseline}, all basins: score reduction % (95% interval)")
        print(text.pivot(index="target", columns="lead_days", values="v").loc[list(TARGETS)].to_string())
    for name, block in (("main", main[main["candidate"].eq("joint") & main["baseline"].isin(label)]), ("threshold", threshold)):
        print(f"{name}: intervals above zero {int((block['lower95_percent'] > 0).sum())} of {len(block)}; lowest {block['gain_percent'].min():.2f}%")
    print(threshold.groupby(["scenario", "cohort"])[["n_basins", "n_forecasts"]].first().to_string())
    print("ensemble sizes chosen across characteristic weights:", table.groupby(["k", "temperature"]).size().to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("select", "evaluate", "summarize"))
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--budget", type=float, default=1e9, help="seconds after which no new piece is started")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.step == "select":
        run_select(args.workers, args.budget)
    elif args.step == "evaluate":
        run_evaluate(args.workers, args.budget)
    else:
        run_summarize()


if __name__ == "__main__":
    main()
