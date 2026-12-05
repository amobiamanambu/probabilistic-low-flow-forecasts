"""Convert daily observations to the neural benchmark’s eight input channels."""
import numpy as np
import pandas as pd


def input_matrix(frame: pd.DataFrame, scale: float) -> np.ndarray:
    q_raw = pd.to_numeric(frame["q_mm_day"], errors="coerce") / scale
    q_seen = q_raw.notna().to_numpy(np.float32)
    q_fill = q_raw.ffill().bfill().fillna(0.0).to_numpy(float)
    precipitation = (
        pd.to_numeric(frame["pr_mm"], errors="coerce").fillna(0.0).clip(lower=0).to_numpy(float)
    )
    pet = (
        pd.to_numeric(frame["pet_mm"], errors="coerce").fillna(0.0).clip(lower=0).to_numpy(float)
    )
    temperature = pd.to_numeric(frame["tmean_c"], errors="coerce")
    temperature = temperature.fillna(
        float(temperature.median()) if temperature.notna().any() else 0.0
    ).to_numpy(float)
    snow = frame["snowmelt_risk"].astype("boolean").fillna(True).to_numpy(np.float32)
    day = frame["date"].dt.dayofyear.to_numpy(float)
    return np.column_stack([
        np.arcsinh(np.maximum(q_fill, 0.0)),
        np.log1p(precipitation),
        np.log1p(pet),
        temperature / 20.0,
        snow,
        np.sin(2 * np.pi * day / 365.25),
        np.cos(2 * np.pi * day / 365.25),
        q_seen,
    ]).astype(np.float32)
