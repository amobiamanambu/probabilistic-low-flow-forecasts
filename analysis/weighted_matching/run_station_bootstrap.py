#!/usr/bin/env python3
"""Station-by-station water-year block bootstrap for the weighted-matching forecast.

Uses 2,000 paired water-year block-bootstrap samples per gage and
comparison, followed by Benjamini-Hochberg adjustment. Results are written to
weighted_matching/station_bootstrap/ under the local output directory.

    python run_station_bootstrap.py --workers 4          (repeat until it says finished)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import pandas as pd

from analysis import station_bootstrap_common as B
from analysis.paths import DAILY, FIGURE_TABLES, MANIFEST, WEIGHTED_RESULTS, required

OUTPUT = WEIGHTED_RESULTS / "station_bootstrap"
PARTS = OUTPUT / "by_basin"
SELECTION = WEIGHTED_RESULTS / "SELECTED_WEIGHTED_MATCHING.json"

REGIONS = {
    "NorthEast": "Northeast",
    "SECstPlain": "Southeast Coastal Plain",
    "EastHghlnds": "Eastern Highlands",
    "SEPlains": "Southeast Plains",
    "CntlPlains": "Central Plains",
    "MxWdShld": "Mixed Wood Shield",
    "WestMnts": "Western Mountains",
    "WestPlains": "West Plains",
    "WestXeric": "Western Xeric",
}
NAMED_GAGES = (
    ("12025000", "Newaukum R. nr. Chehalis, WA"),
    ("04059500", "Ford R. nr. Hyde, MI"),
    ("01144000", "White R. At West Hartford, VT"),
    ("09447800", "Bonita Cr. nr. Morenci, AZ"),
    ("06903400", "Chariton R. nr. Chariton, IA"),
    ("07055875", "Richland Cr. nr. Witts Spring, AR"),
    ("07301410", "Sweetwater Ck Nr Kelton, TX"),
    ("02472000", "Leaf R. Nr Collins, MS"),
    ("02297155", "Horse Cr. nr. Myakka Head, FL"),
)


def rows() -> list[dict]:
    population = pd.read_csv(required(MANIFEST), dtype={"GAGE_ID": str})
    population = population.loc[population["status"].isin(["eligible", "resumed"])].copy()
    population["GAGE_ID"] = population["GAGE_ID"].str.zfill(8)
    population["is_reference"] = population["is_reference"].map(B.parse_bool)
    population["file"] = population["GAGE_ID"].map(lambda gage: str(DAILY / f"{gage}.csv.gz"))
    return population.sort_values("GAGE_ID").to_dict(orient="records")


def one(row: dict) -> dict:
    return B.process_basin(row, str(PARTS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--budget", type=float, default=1e9, help="seconds after which no new gage is started")
    args = parser.parse_args()
    selected = json.loads(required(SELECTION).read_text(encoding="utf-8"))["selected"]
    if (selected["k"], selected["temperature"]) != (40, 0.25):
        raise ValueError("The published station evaluation used 40 members and a weight parameter of 0.25.")
    os.environ["LOWFLOW_STATE_WEIGHTS"] = (
        f"doy_sin={selected['season_weight']:g},doy_cos={selected['season_weight']:g},"
        f"log_q={selected['discharge_weight']:g}"
    )
    PARTS.mkdir(parents=True, exist_ok=True)
    population = rows()
    todo = [r for r in population if not (PARTS / f"{r['GAGE_ID']}.npz").exists()]
    start, failed = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        waiting, live = iter(todo), set()
        for _ in range(args.workers * 2):
            row = next(waiting, None)
            if row is not None:
                live.add(pool.submit(one, row))
        while live:
            finished = next(as_completed(live))
            live.remove(finished)
            result = finished.result()
            if result["status"] not in {"eligible", "resumed"}:
                failed.append(result)
            row = next(waiting, None) if time.time() - start < args.budget else None
            if row is not None:
                live.add(pool.submit(one, row))
    left = sum(not (PARTS / f"{r['GAGE_ID']}.npz").exists() for r in population)
    print(f"gages finished {len(population) - left}/{len(population)} ({time.time() - start:.0f} s) problems={failed[:2]}", flush=True)
    if left:
        print("Run the same command again to continue.")
        return
    B.PARTS = PARTS
    frame = B.load_parts()
    assert frame["GAGE_ID"].nunique() == len(population) == 3907
    frame = B.apply_multiplicity(frame)
    frame.to_csv(OUTPUT / "individual_gage_block_bootstrap.csv.gz", index=False, compression="gzip")
    B.aggregate(frame).to_csv(OUTPUT / "cohort_horizon_target_summary.csv", index=False)
    figure_08_tables(frame)
    print("finished; tables are in", OUTPUT)


def figure_08_tables(frame: pd.DataFrame) -> None:
    """Tables behind Figure 8, in the layout its script already reads. The nine
    named gages are the ones already shown in the figure."""
    tables = FIGURE_TABLES
    tables.mkdir(parents=True, exist_ok=True)
    rows = frame.copy()
    rows["GAGE_ID"] = rows["GAGE_ID"].astype(str).str.zfill(8)
    rows["is_reference"] = rows["is_reference"].map(B.parse_bool)
    rows["gain_percent"] = 100 * rows["gain_fraction"]
    rows["region"] = rows["spatial_group"].map(REGIONS).fillna(rows["spatial_group"])
    places = pd.DataFrame(NAMED_GAGES, columns=["GAGE_ID", "station"])
    places.insert(0, "place_number", range(1, len(places) + 1))
    named = rows.merge(places, on="GAGE_ID", how="inner", validate="many_to_one")
    assert len(named) == 360
    metadata = named[["GAGE_ID", "station", "region"]].drop_duplicates()
    B.summarize_named_gages(frame, metadata).to_csv(OUTPUT / "figure8_station_bootstrap_summary.csv", index=False)
    named[["place_number", "GAGE_ID", "station", "region", "baseline", "lead_days", "target", "n_cases",
           "n_water_years", "gain_percent", "bootstrap_gain_lower95", "bootstrap_gain_upper95", "fdr_q_value",
           "directional_improvement", "fdr_supported_improvement", "fdr_supported_degradation"]].sort_values(
        ["place_number", "baseline", "lead_days", "target"]).to_csv(
        tables / "figure_08_named_gage_repeated_skill.csv", index=False)
    spread = rows[rows["lead_days"].isin([30, 120]) & rows["baseline"].isin(["uniform_state_analog", "seasonal_climatology"])]
    spread[["GAGE_ID", "spatial_group", "region", "is_reference", "baseline", "lead_days", "target", "gain_percent",
            "directional_improvement", "fdr_supported_improvement", "fdr_supported_degradation"]].sort_values(
        ["baseline", "lead_days", "target", "GAGE_ID"]).to_csv(
        tables / "figure_08_station_gain_distributions.csv", index=False)


if __name__ == "__main__":
    main()
