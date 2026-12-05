"""Daily series and antecedent variables used to identify forecast cases."""
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def load_daily(path: str | Path) -> pd.DataFrame:
    columns = [
        "GAGE_ID", "date", "q_mm_day", "pr_mm", "pet_mm", "tmean_c",
        "snowmelt_risk",
    ]
    frame = pd.read_csv(path, usecols=columns, parse_dates=["date"], low_memory=False)
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for name in ["q_mm_day", "pr_mm", "pet_mm", "tmean_c"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if frame["snowmelt_risk"].dtype != bool:
        frame["snowmelt_risk"] = (
            frame["snowmelt_risk"].astype(str).str.lower().map({"true": True, "false": False})
        ).astype("boolean")
    return frame


def dry_spell_age(mask: pd.Series) -> np.ndarray:
    values = mask.fillna(False).to_numpy(bool)
    result = np.zeros(len(values), dtype=float)
    count = 0
    for index, value in enumerate(values):
        count = count + 1 if value else 0
        result[index] = count
    return result


def initialization_features(frame: pd.DataFrame, scale: float, config: dict) -> tuple[pd.DataFrame, list[str]]:
    q = frame["q_mm_day"] / scale
    log_q = np.log(np.maximum(q, 1e-10))
    pr = frame["pr_mm"]
    pet = frame["pet_mm"]
    temperature = frame["tmean_c"]
    current_dry = pr.le(config["precipitation_threshold_mm_day"]) & frame["snowmelt_risk"].eq(False)
    dates = frame["date"]
    result = pd.DataFrame({
        "date": dates,
        "log_q": log_q,
        "dlog_q_1": log_q - log_q.shift(1),
        "dlog_q_3": (log_q - log_q.shift(3)) / 3.0,
        "dlog_q_7": (log_q - log_q.shift(7)) / 7.0,
        "dlog_q_14": (log_q - log_q.shift(14)) / 14.0,
        "log_q_minus_mean_7": log_q - log_q.rolling(7, min_periods=4).mean(),
        "log_q_volatility_7": log_q.diff().rolling(7, min_periods=4).std(),
        "log_q_volatility_14": log_q.diff().rolling(14, min_periods=7).std(),
        "dry_spell_age": dry_spell_age(current_dry),
        "pr_sum_7": pr.rolling(7, min_periods=4).sum(),
        "pr_sum_30": pr.rolling(30, min_periods=15).sum(),
        "pr_sum_90": pr.rolling(90, min_periods=45).sum(),
        "pet_sum_7": pet.rolling(7, min_periods=4).sum(),
        "pet_sum_30": pet.rolling(30, min_periods=15).sum(),
        "pet_sum_90": pet.rolling(90, min_periods=45).sum(),
        "tmean_7": temperature.rolling(7, min_periods=4).mean(),
        "tmean_30": temperature.rolling(30, min_periods=15).mean(),
        "antecedent_aridity_30": pet.rolling(30, min_periods=15).sum() / (
            pr.rolling(30, min_periods=15).sum() + 1.0
        ),
        "doy_sin": np.sin(2 * np.pi * dates.dt.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * dates.dt.dayofyear / 365.25),
    })
    columns = [column for column in result if column != "date"]
    return result, columns


def water_year(dates: Iterable) -> np.ndarray:
    dates = pd.to_datetime(pd.Series(dates))
    return (dates.dt.year + dates.dt.month.ge(10).astype(int)).to_numpy(int)
