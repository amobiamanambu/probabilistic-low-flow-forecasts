"""Preserve complete 120-day discharge sequences after eligible issue dates."""
import numpy as np
import pandas as pd

from .daily import dry_spell_age, initialization_features


HORIZON = 120
MEMBERS = 101
ISSUE_WEEKDAY = 2  # Wednesday
HYDROGRAPH_FEATURES = [
    "log_q", "dlog_q_1", "dlog_q_3", "dlog_q_7", "dlog_q_14",
    "log_q_minus_mean_7", "log_q_volatility_7", "log_q_volatility_14",
    "dry_spell_age", "doy_sin", "doy_cos",
]
SEASON_FEATURES = ["doy_sin", "doy_cos"]


def _future_matrix(values: pd.Series, horizon: int = HORIZON) -> np.ndarray:
    return np.column_stack([
        values.shift(-lead).to_numpy(float) for lead in range(1, horizon + 1)
    ])


def extension_cases(frame: pd.DataFrame, scale: float,
                    config: dict) -> pd.DataFrame:
    """Build weekly dry-start cases with a complete 120-day discharge path."""
    dates = frame["date"]
    q = frame["q_mm_day"] / scale
    q_path = _future_matrix(q)
    consecutive = (dates.shift(-HORIZON) - dates).dt.days.eq(HORIZON).to_numpy(bool)
    valid_path = np.isfinite(q_path).all(axis=1) & (q_path >= 0).all(axis=1)
    current_dry = (
        frame["pr_mm"].le(config["precipitation_threshold_mm_day"])
        & frame["snowmelt_risk"].eq(False)
    )
    age = dry_spell_age(current_dry)
    selected = (
        consecutive
        & valid_path
        & q.gt(0).to_numpy(bool)
        & current_dry.fillna(False).to_numpy(bool)
        & (age >= int(config["antecedent_days"]))
        & dates.dt.dayofweek.eq(ISSUE_WEEKDAY).to_numpy(bool)
    )
    features, _ = initialization_features(frame, scale, config)
    rows = np.flatnonzero(selected)
    additions: dict[str, np.ndarray] = {
        "future_date": dates.shift(-HORIZON).iloc[rows].to_numpy(),
        "q": q.iloc[rows].to_numpy(float),
    }
    additions.update({
        f"q_h{day}": q_path[rows, day - 1]
        for day in range(1, HORIZON + 1)
    })
    return pd.concat(
        [features.iloc[rows].reset_index(drop=True), pd.DataFrame(additions)],
        axis=1,
    )
