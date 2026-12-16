from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "posted_rate"
EPOCH = pd.Timestamp("2025-01-01")


def load(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in frames:
        if "pickup_lat" not in f:
            continue
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    parts = [f[["date", "market_index"]] for f in frames if "market_index" in f]
    return pd.concat(parts).groupby("date")["market_index"].mean()


def clean(df: pd.DataFrame, daily_mi: pd.Series, cities: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    out = df.copy()

    for side in ("pickup", "delivery"):
        for c in ("lat", "lon"):
            col = f"{side}_{c}"
            looked_up = out[side].map(cities[c])
            out[col] = out[col].fillna(looked_up) if col in out else looked_up

    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs().fillna(weight_fill)

    day_mean = out["date"].map(daily_mi)
    out["market_index"] = out["market_index"].fillna(day_mean) if "market_index" in out else day_mean
    if out["market_index"].isna().any():
        raise ValueError("no market_index available for some dates")
    return out


def label_outlier_mask(df: pd.DataFrame) -> pd.Series:
    rpm = df[TARGET] / df["distance"]
    return (rpm < 1.0) | (rpm > 5.0)
