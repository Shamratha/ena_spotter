"""Feature construction.

Deliberately excluded:
* quote_signal - its relation to the target flips sign between months (+0.8, -0.8, 0 correlation
  with rate-per-mile). In the Nov-Dec scoring window it is uncorrelated with distance and equipment,
  i.e. it is in its pure-noise regime, so anything learned from it would not transfer.
* month / day-of-year - never observed for Nov-Dec, so a tree model cannot use them out of sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EPOCH

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
WEIGHT_CAP = 47_500.0


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["distance"] = df["distance"]
    f["log_distance"] = np.log(df["distance"])
    f["weight"] = df["weight"]
    f["weight_capped"] = (df["weight"] >= WEIGHT_CAP).astype(int)
    f["weight_missing"] = df["weight_missing"]
    f["market_index"] = df["market_index"]
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        f[c] = df[c]
    hav = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    f["circuity"] = df["distance"] / hav.clip(lower=25)
    f["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT).codes
    # Calendar terms that exist in every period, so they extrapolate.
    f["t_years"] = (df["date"] - EPOCH).dt.days / 365.0
    is_qe_month = df["date"].dt.month % 3 == 0
    f["quarter_end_ramp"] = np.where(is_qe_month, df["date"].dt.day / df["date"].dt.days_in_month, 0.0)
    f["dow"] = df["date"].dt.dayofweek
    return f


def linear_design(f: pd.DataFrame, use_trend: bool = True, use_ramp: bool = True) -> pd.DataFrame:
    """Design matrix for the structural (stage A) regression on log(rate)."""
    X = pd.DataFrame(index=f.index)
    for k in range(1, 5):
        X[f"logd^{k}"] = f["log_distance"] ** k
    w = f["weight"] / 1e4
    X["w"], X["w^2"] = w, w**2
    X["w_capped"] = f["weight_capped"]
    for i, name in enumerate(EQUIPMENT[1:], start=1):
        X[f"eq_{name}"] = (f["equipment"] == i).astype(float)
    X["mi"] = f["market_index"]
    X["mi*logd"] = f["market_index"] * (f["log_distance"] - 6.8)
    # Smooth geography (quadratic in lat/lon at both ends) - works for cities never seen in training.
    for side in ("pickup", "delivery"):
        lat = (f[f"{side}_lat"] - 36.0) / 5.0
        lon = (f[f"{side}_lon"] + 91.0) / 13.0
        X[f"{side}_lat"], X[f"{side}_lon"] = lat, lon
        X[f"{side}_lat^2"], X[f"{side}_lon^2"], X[f"{side}_lat*lon"] = lat**2, lon**2, lat * lon
    for d in range(1, 7):
        X[f"dow_{d}"] = (f["dow"] == d).astype(float)
    if use_trend:
        X["t"] = f["t_years"]
    if use_ramp:
        X["qe"] = f["quarter_end_ramp"]
        for i, name in enumerate(EQUIPMENT[1:], start=1):
            X[f"qe*eq_{name}"] = f["quarter_end_ramp"] * (f["equipment"] == i)
    return X


# Stage B (gradient boosting on stage-A residuals). No trend term: trees cannot extrapolate it.
GBM_FEATURES = [
    "distance", "weight", "weight_capped", "weight_missing", "market_index",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "circuity",
    "equipment", "quarter_end_ramp", "dow",
]
