"""Fit the final model on all development data and write both prediction files.

Usage: python train_predict.py
Writes:
  validation_predictions.csv          load_id,predicted_rate for the 12,000 validation loads
  data/december_chart_inputs.csv      same file with predicted_rate filled in
"""
from __future__ import annotations

import pandas as pd

from freight.data import city_table, clean, daily_market_index, load
from freight.model import HybridRateModel

TRAIN, VALID = "data/train_test.csv", "data/validation.csv"
TEMPLATE, DECEMBER = "data/validation_predictions_template.csv", "data/december_chart_inputs.csv"


def main() -> None:
    train_raw, valid_raw = load(TRAIN), load(VALID)
    cities = city_table(train_raw, valid_raw)
    # market_index is an input feature present in both files, so its daily mean is known for every date.
    daily_mi = daily_market_index(train_raw, valid_raw)
    weight_fill = train_raw["weight"].abs().median()

    train = clean(train_raw, daily_mi, cities, weight_fill)
    model = HybridRateModel().fit(train)
    print(f"Trained on {model.n_train_:,} loads ({len(train) - model.n_train_:,} dropped as corrupted labels).")

    # 1) validation loads, written in template order
    valid = clean(valid_raw, daily_mi, cities, weight_fill)
    preds = pd.Series(model.predict(valid).round(2), index=valid["load_id"])
    template = pd.read_csv(TEMPLATE)
    template["predicted_rate"] = template["load_id"].map(preds)
    assert template["predicted_rate"].notna().all() and len(template) == 12_000
    template.to_csv("validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv  (median ${template.predicted_rate.median():,.0f})")

    # 2) fixed December lane: only date changes. Coordinates come from the city table and the
    #    market index from that day's mean in validation.csv.
    december = pd.read_csv(DECEMBER)
    dec = clean(december.drop(columns="predicted_rate").assign(date=pd.to_datetime(december["date"])),
                daily_mi, cities, weight_fill)
    december["predicted_rate"] = model.predict(dec).round(2)
    december.to_csv(DECEMBER, index=False)
    print(f"Wrote {DECEMBER}  (${december.predicted_rate.min():,.0f} - ${december.predicted_rate.max():,.0f})")


if __name__ == "__main__":
    main()
