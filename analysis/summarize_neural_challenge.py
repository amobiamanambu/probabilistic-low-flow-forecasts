#!/usr/bin/env python3
"""Bootstrap and summarize the frozen LSTM/MC-LSTM confirmation challenge."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.analysis_lib import TARGET_TO_METRIC
from analysis.neural_challenge_common import HORIZONS, SEEDS


from analysis.paths import NEURAL_RESULTS


OUTPUT = NEURAL_RESULTS / "evaluation"
SCORES = OUTPUT / "basin_scores.csv.gz"
COHORTS = ("all_tier1_tier2", "reference_tier1_tier2")
KINDS = ("standard_lstm", "mc_lstm")
MODELS = tuple(
    name for kind in KINDS
    for name in (f"{kind}_ensemble", *(f"{kind}_seed{seed}" for seed in SEEDS))
)
REPLICATES = 3000
SEED = 20261011


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def bootstrap_means(values: np.ndarray, strata: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    observed = values.mean(axis=0)
    total = np.zeros((REPLICATES, values.shape[1]), dtype=np.float64)
    for name in np.unique(strata):
        index = np.flatnonzero(strata == name)
        counts = rng.multinomial(
            len(index), np.full(len(index), 1.0 / len(index)), size=REPLICATES
        )
        total += counts @ values[index]
    return observed, total / len(values)


def comparison(
    cohort: str, lead: int, target: str, metric: str,
    candidate: str, baseline: str, values: np.ndarray,
    observed: np.ndarray, boot: np.ndarray, position: dict, n_basins: int,
) -> dict:
    candidate_index = position[(candidate, metric)]
    baseline_index = position[(baseline, metric)]
    estimate = 1 - observed[candidate_index] / max(observed[baseline_index], 1e-12)
    distribution = 1 - boot[:, candidate_index] / np.maximum(
        boot[:, baseline_index], 1e-12
    )
    basin_gain = 1 - values[:, candidate_index] / np.maximum(
        values[:, baseline_index], 1e-12
    )
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return {
        "cohort": cohort, "n_basins": n_basins, "lead_days": lead,
        "target": target, "metric": metric,
        "candidate_model": candidate, "baseline": baseline,
        "gain_percent": 100 * estimate,
        "lower95_percent": 100 * float(lower),
        "upper95_percent": 100 * float(upper),
        "mean_basin_ratio_gain_percent": 100 * float(basin_gain.mean()),
        "fraction_basins_improved": float(np.mean(basin_gain > 0)),
        "significant_improvement": bool(lower > 0),
        "significant_degradation": bool(upper < 0),
    }


def model_decision(frame: pd.DataFrame, model: str) -> dict:
    gate = frame[
        frame["candidate_model"].eq(model)
        & frame["baseline"].eq("joint")
        & frame["lead_days"].eq(120)
    ]
    expected = len(COHORTS) * len(TARGET_TO_METRIC)
    full = len(gate) == expected and bool(gate["significant_improvement"].all())
    any_improvement = bool(gate["significant_improvement"].any())
    any_degradation = bool(gate["significant_degradation"].any())
    if full:
        label = "COMPLETE_ADDED_VALUE"
    elif any_improvement and any_degradation:
        label = "PARTIAL_VALUE_WITH_TRADEOFFS"
    elif any_improvement:
        label = "PARTIAL_ADDED_VALUE"
    elif any_degradation:
        label = "MATERIAL_DEGRADATION"
    else:
        label = "NO_DEMONSTRATED_ADDED_VALUE"
    return {
        "decision": label,
        "complete_added_value_gate": full,
        "any_significant_120_day_improvement": any_improvement,
        "any_significant_120_day_degradation": any_degradation,
    }


def main() -> None:
    scores = pd.read_csv(SCORES, dtype={"GAGE_ID": str})
    scores["GAGE_ID"] = scores["GAGE_ID"].astype(str).str.zfill(8)
    scores["is_reference"] = scores["is_reference"].map(parse_bool)
    metadata = scores[
        ["GAGE_ID", "spatial_group", "quality_tier", "is_reference", "test_cases"]
    ].drop_duplicates("GAGE_ID")
    requested = [
        (model, metric)
        for model in ("joint", *MODELS)
        for metric in TARGET_TO_METRIC.values()
    ]
    rows = []
    for cohort_index, cohort in enumerate(COHORTS):
        local_meta = metadata.copy()
        if cohort == "reference_tier1_tier2":
            local_meta = local_meta[local_meta["is_reference"]]
        gages = local_meta["GAGE_ID"].sort_values().tolist()
        ordered_meta = local_meta.set_index("GAGE_ID").loc[gages].reset_index()
        if cohort == "all_tier1_tier2":
            strata = (
                ordered_meta["spatial_group"].astype(str) + "|"
                + ordered_meta["quality_tier"].astype(str) + "|"
                + ordered_meta["is_reference"].astype(str)
            ).to_numpy()
        else:
            strata = (
                ordered_meta["spatial_group"].astype(str) + "|"
                + ordered_meta["quality_tier"].astype(str)
            ).to_numpy()
        for lead in HORIZONS:
            local = scores[
                scores["lead_days"].eq(lead) & scores["GAGE_ID"].isin(gages)
            ]
            columns = []
            for model, metric in requested:
                series = (
                    local[local["model"].eq(model)]
                    .set_index("GAGE_ID")[metric].reindex(gages)
                )
                if series.isna().any():
                    raise RuntimeError(f"Missing {model}/{metric}/{lead}/{cohort}")
                columns.append(series.to_numpy(float))
            values = np.column_stack(columns)
            observed, boot = bootstrap_means(
                values, strata, SEED + cohort_index * 1000 + lead
            )
            position = {key: index for index, key in enumerate(requested)}
            for target, metric in TARGET_TO_METRIC.items():
                for model in MODELS:
                    rows.append(comparison(
                        cohort, lead, target, metric, model, "joint", values,
                        observed, boot, position, len(gages),
                    ))
                rows.append(comparison(
                    cohort, lead, target, metric,
                    "standard_lstm_ensemble", "mc_lstm_ensemble", values,
                    observed, boot, position, len(gages),
                ))
            print(f"bootstrapped {cohort} lead={lead} n={len(gages)}", flush=True)
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(OUTPUT / "neural_comparisons.csv", index=False)
    decision = {
        "standard_lstm": model_decision(comparisons, "standard_lstm_ensemble"),
        "mc_lstm": model_decision(comparisons, "mc_lstm_ensemble"),
        "bootstrap_replicates": REPLICATES,
        "bootstrap_seed": SEED,
        "n_all_basins": int(len(metadata)),
        "n_reference_basins": int(metadata["is_reference"].sum()),
        "n_test_cases": int(metadata["test_cases"].sum()),
    }
    (OUTPUT / "ANALYSIS_DECISION.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    gate = comparisons[
        comparisons["candidate_model"].isin(
            ["standard_lstm_ensemble", "mc_lstm_ensemble"]
        )
        & comparisons["baseline"].eq("joint")
        & comparisons["lead_days"].eq(120)
    ].sort_values(["candidate_model", "cohort", "target"])
    lines = [
        "# Frozen LSTM and MC-LSTM Challenge", "",
        f"**Standard LSTM: {decision['standard_lstm']['decision'].replace('_', ' ').title()}**",
        "",
        f"**MC-LSTM: {decision['mc_lstm']['decision'].replace('_', ' ').title()}**",
        "",
        "## Ensemble versus frozen joint rule at 120 days", "",
        "| Model | Cohort | Target | Gain, % | 95% interval, % | Improved basins |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in gate.itertuples(index=False):
        lines.append(
            f"| {row.candidate_model} | {row.cohort} | {row.target} | "
            f"{row.gain_percent:.2f} | [{row.lower95_percent:.2f}, "
            f"{row.upper95_percent:.2f}] | {100 * row.fraction_basins_improved:.1f}% |"
        )
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    print(gate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
