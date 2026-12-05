#!/usr/bin/env python3
"""Retrain and re-evaluate the six neural models on the weighted-matching analogs.

The neural models (standard LSTM and MC-LSTM, three seeds each) learn weights
on top of the 101 analog hydrographs. With weighted matching the analogs
change, so the models are trained again and compared with the new selected
analog ensemble.

This entry point prepares data, trains the six existing models, and evaluates
them under the local output directory.

    python retrain_neural_models.py prepare             development data with the new analogs
    python retrain_neural_models.py train               six models (finished models are skipped)
    python retrain_neural_models.py evaluate            3,907 evaluation basins, comparisons, Figure 10
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import pandas as pd

from analysis.paths import DAILY, FIGURE_TABLES, MANIFEST, NEURAL_RESULTS, POPULATION, WEIGHTED_RESULTS, required

OUTPUT = NEURAL_RESULTS
DATA = OUTPUT / "challenge_data"
EVALUATION = OUTPUT / "evaluation"
SELECTION = WEIGHTED_RESULTS / "SELECTED_WEIGHTED_MATCHING.json"


def selected_parameters():
    return json.loads(required(SELECTION).read_text(encoding="utf-8"))["selected"]


def redirected():
    """Load the selected analog parameters before the neural workers start."""
    selected = selected_parameters()
    os.environ["LOWFLOW_STATE_WEIGHTS"] = (
        f"doy_sin={selected['season_weight']:g},doy_cos={selected['season_weight']:g},"
        f"log_q={selected['discharge_weight']:g}"
    )
    from analysis import prepare_neural_challenge, reestimate_neural

    return prepare_neural_challenge, reestimate_neural


def run_prepare() -> None:
    parameters = selected_parameters()
    assert (parameters["k"], parameters["temperature"]) == (40, 0.25), "the neural code assumes 40 members and 0.25"
    prepare, estimate = redirected()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (DATA / "PREPARATION_RECEIPT.json").exists():
        if (DATA / "development_fit").exists() or (DATA / "development_validation").exists():
            raise SystemExit(f"An earlier prepare step stopped half way. Move {DATA} away and run prepare again.")
        prepare.main()
    if not estimate.FEATURES.exists():
        estimate.extract_development()
    print("prepare finished:", DATA)


def run_train(threads: int) -> None:
    _, estimate = redirected()
    for kind, seed in product(estimate.KINDS, estimate.SEEDS):
        if (estimate.CHECKPOINTS / f"{kind}_seed{seed}.pt").exists():
            print("already trained:", kind, seed, flush=True)
            continue
        print("training:", kind, seed, flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "train-one", kind, str(seed),
                        "--threads", str(threads)], check=True)
    print("train finished:", estimate.CHECKPOINTS)


def train_one(kind: str, seed: int, threads: int) -> None:
    _, estimate = redirected()
    estimate.train(kind, seed, threads)


def start_worker() -> None:
    _, estimate = redirected()
    estimate.initialize_evaluation()


def score(job: dict) -> dict:
    import reestimate_neural as estimate
    return estimate.assess.score_one(job, str(EVALUATION / "by_basin"))


def run_evaluate(workers: int, limit: int | None) -> None:
    import numpy as np
    import pandas as pd
    import torch
    _, estimate = redirected()
    from analysis import summarize_neural_challenge as summarize
    for kind, seed in product(estimate.KINDS, estimate.SEEDS):
        if not (estimate.CHECKPOINTS / f"{kind}_seed{seed}.pt").is_file():
            raise SystemExit(f"Model {kind} seed {seed} is not trained yet. Run the train step first.")
    (EVALUATION / "by_basin").mkdir(parents=True, exist_ok=True)
    submitted = pd.read_csv(required(MANIFEST), dtype={"GAGE_ID": str})
    eligible = submitted.loc[submitted["status"].isin(["eligible", "resumed"]), "GAGE_ID"]
    population = pd.read_csv(required(POPULATION), dtype={"GAGE_ID": str})
    population = population.loc[population["GAGE_ID"].isin(eligible)].sort_values("GAGE_ID").copy()
    population["file"] = population["GAGE_ID"].map(lambda gage: str(DAILY / f"{gage}.csv.gz"))
    if limit:
        population = population.head(limit)
    status = []
    with ProcessPoolExecutor(max_workers=workers, initializer=start_worker) as pool:
        futures = [pool.submit(score, row) for row in population.to_dict("records")]
        for count, future in enumerate(as_completed(futures), 1):
            result = future.result()
            status.append(result)
            if count % 100 == 0 or result["status"] == "failed":
                print("evaluation basin", count, "of", len(population), result.get("status"), result.get("error", ""), flush=True)
    manifest = pd.DataFrame(status).sort_values("GAGE_ID")
    manifest.to_csv(EVALUATION / "confirmation_manifest.csv", index=False)
    if not manifest["status"].isin(["eligible", "resumed"]).all():
        raise SystemExit("Some basins failed; see neural/evaluation/confirmation_manifest.csv")
    scores = pd.concat([pd.read_csv(path, dtype={"GAGE_ID": str})
                        for path in sorted((EVALUATION / "by_basin").glob("*.csv.gz"))], ignore_index=True)
    scores["GAGE_ID"] = scores["GAGE_ID"].str.zfill(8)

    # The fixed analog forecast inside the neural code must be the selected
    # weighted-matching forecast scored by run_weighted_matching.py.
    columns = ["event_brier", "onset_rps", "duration_crps", "deficit_crps", "minimum_crps"]
    keys = ["GAGE_ID", "lead_days"]
    reference = pd.read_csv(required(WEIGHTED_RESULTS / "basin_scores.csv.gz"), dtype={"GAGE_ID": str})
    reference["GAGE_ID"] = reference["GAGE_ID"].str.zfill(8)
    reference = reference[reference["scenario"].eq("original") & reference["model"].eq("joint")].set_index(keys)[columns]
    here = scores[scores["model"].eq("joint")].set_index(keys)[columns]
    both = here.join(reference, rsuffix="_reference", how="left")
    if not here.index.is_unique or both.filter(like="_reference").isna().any().any():
        raise ValueError("Neural evaluation basins do not match the analog reference scores.")
    difference = max(float(((both[c] - both[c + "_reference"]).abs() / both[c + "_reference"].abs().clip(lower=1e-9)).max())
                     for c in columns)
    print(f"selected analog ensemble inside the neural code vs weighted-matching results: largest relative difference {difference:.2e}")
    if not difference < 1e-3:
        raise SystemExit("The analog forecast inside the neural code is not the weighted-matching forecast. Stop and report this.")
    if limit:
        print("Limited test run finished; the full comparison needs all basins.")
        return
    assert len(manifest) == len(eligible) and manifest["test_cases"].sum() == submitted.loc[submitted["GAGE_ID"].isin(eligible), "test_cases"].sum()
    scores.to_csv(EVALUATION / "basin_scores.csv.gz", index=False)
    summarize.OUTPUT = EVALUATION
    summarize.SCORES = EVALUATION / "basin_scores.csv.gz"
    summarize.main()
    (EVALUATION / "run_summary.json").write_text(json.dumps({
        "state_weights": os.environ["LOWFLOW_STATE_WEIGHTS"], "basins": int(len(manifest)),
        "forecasts": int(manifest["test_cases"].sum()),
        "maximum_mass_balance_residual": float(manifest["maximum_mass_error"].max()),
        "largest_relative_difference_from_weighted_matching_scores": difference,
        "torch": torch.__version__}, indent=2) + "\n", encoding="utf-8")

    data = pd.read_csv(EVALUATION / "neural_comparisons.csv")
    data = data.loc[data["candidate_model"].isin(("standard_lstm_ensemble", "mc_lstm_ensemble"))
                    & data["baseline"].eq("joint")].copy()
    assert len(data) == 80
    FIGURE_TABLES.mkdir(parents=True, exist_ok=True)
    result = FIGURE_TABLES / "figure_10_neural_comparisons.csv"
    data.to_csv(result, index=False)
    print("Evaluation complete. Figure 10 table:", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    train = commands.add_parser("train")
    train.add_argument("--threads", type=int, default=6)
    single = commands.add_parser("train-one")
    single.add_argument("kind")
    single.add_argument("seed", type=int)
    single.add_argument("--threads", type=int, default=6)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--workers", type=int, default=8)
    evaluate.add_argument("--limit", type=int, default=None, help="score only the first N basins (quick test)")
    args = parser.parse_args()
    if args.command == "prepare":
        run_prepare()
    elif args.command == "train":
        run_train(args.threads)
    elif args.command == "train-one":
        train_one(args.kind, args.seed, args.threads)
    else:
        run_evaluate(args.workers, args.limit)


if __name__ == "__main__":
    main()
