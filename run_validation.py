"""Model selection on data/train_test.csv.

Split design (mirrors how the final scoring set differs from the development data):
  1. Forward in time - validation loads are Nov-Dec, development loads are Jan-Oct, so every fold
     trains on the past and tests on the next two calendar months.
  2. Unseen cities  - 8 of the 72 validation cities (12% of loads) never appear in development
     data, so each fold also removes 8 random cities from its training part and reports the
     held-out-city loads separately.

Usage: python run_validation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from freight.data import TARGET, city_table, clean, daily_market_index, label_outlier_mask, load
from freight.features import EQUIPMENT
from freight.model import HybridRateModel

FOLDS = [  # (last training month, test months)
    (4, (5, 6)),
    (6, (7, 8)),
    (8, (9, 10)),
]
N_HOLDOUT_CITIES = 8


def metrics(y, p) -> dict:
    err = p - y
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "MAPE%": float(100 * np.abs(err / y).mean()),
        "bias%": float(100 * (p.sum() / y.sum() - 1)),
    }


class NaiveGBM:
    """What a default tabular approach would do: raw columns into boosted trees on the raw target."""

    def __init__(self, use_quote: bool):
        self.use_quote = use_quote

    def _x(self, df):
        x = pd.DataFrame({
            "distance": df["distance"], "weight": df["weight"], "market_index": df["market_index"],
            "pickup_lat": df["pickup_lat"], "pickup_lon": df["pickup_lon"],
            "delivery_lat": df["delivery_lat"], "delivery_lon": df["delivery_lon"],
            "equipment": pd.Categorical(df["equipment"], categories=EQUIPMENT).codes,
            "month": df["date"].dt.month, "day": df["date"].dt.day, "dow": df["date"].dt.dayofweek,
        })
        if self.use_quote:
            x["quote_signal"] = df["quote_signal"]
        return x

    def fit(self, df):
        df = df[~label_outlier_mask(df)]
        self.m = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63, verbose=-1,
                                   n_jobs=2, random_state=0).fit(self._x(df), np.log(df[TARGET]))
        return self

    def predict(self, df):
        return np.exp(self.m.predict(self._x(df)))


class RpmBaseline:
    """Median rate-per-mile by equipment x distance band."""

    BINS = [0, 150, 300, 600, 1200, 2000, 1e9]

    def fit(self, df):
        df = df[~label_outlier_mask(df)]
        key = [df["equipment"], pd.cut(df["distance"], self.BINS)]
        self.t = (df[TARGET] / df["distance"]).groupby(key, observed=False).median()
        return self

    def predict(self, df):
        idx = pd.MultiIndex.from_arrays([df["equipment"], pd.cut(df["distance"], self.BINS)])
        return self.t.reindex(idx).to_numpy() * df["distance"].to_numpy()


CANDIDATES = {
    "0 rate-per-mile lookup": lambda: RpmBaseline(),
    "1 naive GBM (+quote_signal)": lambda: NaiveGBM(use_quote=True),
    "2 naive GBM (no quote_signal)": lambda: NaiveGBM(use_quote=False),
    "3 structural linear only": lambda: HybridRateModel(use_gbm=False),
    "4 hybrid, no trend": lambda: HybridRateModel(use_trend=False),
    "5 hybrid, no quarter-end ramp": lambda: HybridRateModel(use_ramp=False),
    "6 hybrid (final)": lambda: HybridRateModel(),
}


def main() -> None:
    raw = load("data/train_test.csv")
    cities = city_table(raw)
    df = clean(raw, daily_market_index(raw), cities, weight_fill=raw["weight"].abs().median())
    df["quote_signal"] = raw["quote_signal"]
    month = df["date"].dt.month
    clean_label = ~label_outlier_mask(df)
    rng = np.random.default_rng(42)
    rows = []

    # --- A. what a shuffled K-fold would have reported for the naive model -------------------
    for name in ("1 naive GBM (+quote_signal)", "2 naive GBM (no quote_signal)"):
        pred = pd.Series(np.nan, index=df.index)
        for tr_idx, te_idx in KFold(5, shuffle=True, random_state=0).split(df):
            pred.iloc[te_idx] = CANDIDATES[name]().fit(df.iloc[tr_idx]).predict(df.iloc[te_idx])
        rows.append({"model": name, "split": "shuffled 5-fold", "subset": "all",
                     "n": int(clean_label.sum()), **metrics(df.loc[clean_label, TARGET], pred[clean_label])})

    # --- B. forward-in-time folds with held-out cities -----------------------------------------
    for last_train, test_months in FOLDS:
        held = set(rng.choice(sorted(cities.index), N_HOLDOUT_CITIES, replace=False))
        touches_held = df["pickup"].isin(held) | df["delivery"].isin(held)
        train = df[(month <= last_train) & ~touches_held]
        test = df[month.isin(test_months)]
        split = f"train<=M{last_train:02d} test M{test_months[0]:02d}-{test_months[1]:02d}"
        for name, make in CANDIDATES.items():
            pred = pd.Series(make().fit(train).predict(test), index=test.index)
            ok = clean_label[test.index]
            subsets = {"all": ok, "seen cities": ok & ~touches_held[test.index],
                       "held-out cities": ok & touches_held[test.index],
                       "incl. corrupted labels": pd.Series(True, index=test.index)}
            for sub, mask in subsets.items():
                rows.append({"model": name, "split": split, "subset": sub, "n": int(mask.sum()),
                             **metrics(test.loc[mask, TARGET], pred[mask])})

    res = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    res.to_csv("outputs/validation_results.csv", index=False)

    pd.set_option("display.width", 200)
    fwd = res[res["split"].str.startswith("train")]
    summary = fwd.groupby(["model", "subset"])[["MAE", "RMSE", "MAPE%", "bias%"]].mean().round(3).unstack("subset")
    print("\nShuffled K-fold (optimistic):\n", res[res["split"] == "shuffled 5-fold"].round(3).to_string(index=False))
    print("\nForward-in-time, mean of 3 folds:\n", summary["MAPE%"].to_string())
    print("\nMAE ($), clean labels:\n", summary["MAE"].to_string())
    print("\nPer fold, subset=all:\n",
          fwd[fwd["subset"] == "all"].pivot(index="model", columns="split", values="MAPE%").round(3).to_string())
    print("\nBias % per fold, subset=all:\n",
          fwd[fwd["subset"] == "all"].pivot(index="model", columns="split", values="bias%").round(3).to_string())
    json.dump(summary["MAPE%"].round(3).to_dict(), open("outputs/validation_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
