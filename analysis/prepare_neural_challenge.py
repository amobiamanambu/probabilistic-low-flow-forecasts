#!/usr/bin/env python3
"""Prepare the frozen 2010--2015 development data for the neural challenge."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.analysis_lib import (
    HYDROGRAPH_FEATURES, MEMBERS, PATH_COLUMNS, analog_candidates,
    benchmark_config, extension_cases, load_daily,
)
from analysis.neural_challenge_common import (
    LOOKBACK, STATIC_COLUMNS, challenge_candidate_features, challenge_targets,
    equal_basin_mean, make_base_weights, numpy_components, save_dataset, sha256,
)
from analysis.neural_inputs import input_matrix


from analysis.paths import DAILY, DEVELOPMENT, NEURAL_RESULTS, required


OUTPUT = NEURAL_RESULTS / "challenge_data"
FIT_DIR = OUTPUT / "development_fit"
VALIDATION_DIR = OUTPUT / "development_validation"


def concatenate(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([part[name] for part in parts], axis=0) for name in parts[0]}


def main() -> None:
    if FIT_DIR.exists() or VALIDATION_DIR.exists():
        raise FileExistsError("Prepared challenge data already exist; preserve or remove explicitly")
    config = benchmark_config()
    panel = pd.read_csv(required(DEVELOPMENT), dtype={"GAGE_ID": str})
    panel["GAGE_ID"] = panel["GAGE_ID"].astype(str).str.zfill(8)
    raw_static = panel[list(STATIC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    static_median = raw_static.median().fillna(0.0).to_numpy(float)
    filled_static = raw_static.fillna(dict(zip(STATIC_COLUMNS, static_median))).to_numpy(float)
    static_mean = filled_static.mean(axis=0)
    static_scale = filled_static.std(axis=0, ddof=0)
    static_scale = np.where(static_scale > 0, static_scale, 1.0)

    fit_end = pd.Timestamp("2009-12-31")
    neural_fit_start = pd.Timestamp("2010-01-01")
    neural_fit_end = pd.Timestamp("2013-12-31")
    validation_start = pd.Timestamp("2014-01-01")
    calibration_end = pd.Timestamp("2015-12-31")
    fit_parts: list[dict[str, np.ndarray]] = []
    validation_parts: list[dict[str, np.ndarray]] = []
    manifest = []

    for _, row in panel.iterrows():
        gage = str(row["GAGE_ID"]).zfill(8)
        source = DAILY / f"{gage}.csv.gz"
        if not source.exists():
            continue
        frame = load_daily(source)
        positive = frame.loc[
            frame["date"].le(fit_end) & frame["q_mm_day"].gt(0), "q_mm_day"
        ]
        if positive.empty:
            continue
        flow_scale = float(positive.median())
        cases = extension_cases(frame, flow_scale, config)
        archive = cases[cases["future_date"].le(fit_end)].copy()
        fit = cases[
            cases["date"].ge(neural_fit_start) & cases["future_date"].le(neural_fit_end)
        ].copy()
        validation = cases[
            cases["date"].ge(validation_start)
            & cases["future_date"].le(calibration_end)
        ].copy()
        if len(archive) < MEMBERS or len(fit) < 30 or len(validation) < 10:
            continue
        threshold = float(
            (frame.loc[frame["date"].le(fit_end), "q_mm_day"] / flow_scale)
            .dropna().quantile(0.10)
        )
        # Preserve the inherited neural-development eligibility exactly. Six
        # intermittent basins have a valid empirical Q10 of zero.
        if not np.isfinite(threshold) or threshold < 0:
            continue
        daily_inputs = input_matrix(frame, flow_scale)
        by_date = pd.Series(np.arange(len(frame)), index=frame["date"]).to_dict()
        static_raw = np.array([
            pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0]
            for name in STATIC_COLUMNS
        ], dtype=float)
        static_raw = np.where(np.isfinite(static_raw), static_raw, static_median)
        static = ((static_raw - static_mean) / static_scale).astype(np.float32)

        def assemble(part: pd.DataFrame, basin_id: int) -> dict[str, np.ndarray] | None:
            part = part[part["q"].gt(threshold)].copy().reset_index(drop=True)
            raw_index = np.array([by_date[value] for value in part["date"]], dtype=int)
            keep = raw_index >= LOOKBACK - 1
            part = part.loc[keep].reset_index(drop=True)
            raw_index = raw_index[keep]
            if len(part) == 0:
                return None
            paths, distance = analog_candidates(archive, part, HYDROGRAPH_FEATURES, True)
            truth = part[PATH_COLUMNS].to_numpy(np.float32)
            q0 = part["q"].to_numpy(np.float32)
            thresholds = np.full(len(part), threshold, dtype=np.float32)
            target = challenge_targets(paths, truth, thresholds)
            return {
                "x": np.stack([
                    daily_inputs[index - LOOKBACK + 1:index + 1] for index in raw_index
                ]).astype(np.float32),
                "static": np.repeat(static[None, :], len(part), axis=0),
                "basin": np.full(len(part), basin_id, dtype=np.int16),
                "base_weights": make_base_weights(distance),
                "candidate_features": challenge_candidate_features(
                    paths, distance, q0, thresholds
                ),
                **target,
                "case_weight": np.full(len(part), 1.0 / len(part), dtype=np.float32),
                "gage": np.full(len(part), gage, dtype="U8"),
                "group": np.full(len(part), str(row["spatial_group"]), dtype="U24"),
                "date": part["date"].to_numpy("datetime64[D]"),
            }

        basin_id = len(fit_parts)
        fit_part = assemble(fit, basin_id)
        validation_part = assemble(validation, basin_id)
        if (
            fit_part is None or validation_part is None
            or len(fit_part["x"]) < 30 or len(validation_part["x"]) < 10
        ):
            continue
        fit_parts.append(fit_part)
        validation_parts.append(validation_part)
        manifest.append({
            "basin_index": basin_id,
            "GAGE_ID": gage,
            "spatial_group": str(row["spatial_group"]),
            "fit_cases": len(fit_part["x"]),
            "validation_cases": len(validation_part["x"]),
        })
        print(f"prepared development basin {len(fit_parts)}/{len(panel)}", flush=True)

    if not fit_parts:
        raise RuntimeError("No eligible development data")
    fit_data = concatenate(fit_parts)
    validation_data = concatenate(validation_parts)
    feature_mean = fit_data["candidate_features"].mean(axis=(0, 1))
    feature_scale = fit_data["candidate_features"].std(axis=(0, 1))
    feature_scale = np.where(feature_scale > 1e-6, feature_scale, 1.0)
    for data in (fit_data, validation_data):
        data["candidate_features"] = (
            (data["candidate_features"] - feature_mean[None, None, :])
            / feature_scale[None, None, :]
        ).astype(np.float32)

    fit_components = numpy_components(fit_data, fit_data["base_weights"])
    component_scales = np.maximum(
        equal_basin_mean(fit_components, fit_data["basin"]), 1e-6
    ).astype(np.float32)
    save_dataset(FIT_DIR, fit_data)
    save_dataset(VALIDATION_DIR, validation_data)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT / "preprocessing.npz",
        static_median=static_median.astype(np.float32),
        static_mean=static_mean.astype(np.float32),
        static_scale=static_scale.astype(np.float32),
        candidate_mean=feature_mean.astype(np.float32),
        candidate_scale=feature_scale.astype(np.float32),
        component_scales=component_scales,
    )
    pd.DataFrame(manifest).to_csv(OUTPUT / "development_manifest.csv", index=False)
    hashes = {}
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.name != "PREPARATION_RECEIPT.json":
            hashes[str(path.relative_to(OUTPUT))] = sha256(path)
    receipt = {
        "n_panel_basins": int(len(panel)),
        "n_eligible_basins": int(len(manifest)),
        "n_fit_cases": int(len(fit_data["x"])),
        "n_validation_cases": int(len(validation_data["x"])),
        "candidate_features": int(fit_data["candidate_features"].shape[2]),
        "component_scales": component_scales.tolist(),
        "file_sha256": hashes,
    }
    (OUTPUT / "PREPARATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in receipt.items() if key != "file_sha256"}, indent=2))


if __name__ == "__main__":
    main()
