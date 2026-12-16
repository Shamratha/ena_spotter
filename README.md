# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. Trained on `data/train_test.csv` (Jan-Oct 2025),
scored on `data/validation.csv` (Nov-Dec 2025).

## Run

```bash
python -m pip install -r requirements.txt

python run_validation.py        # model selection: forward-in-time folds with held-out cities (~1 min)
python train_predict.py         # fit on all development data, write both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report_figures.py   # optional: figures used in the report
```

Python 3.10+. Results are deterministic (fixed seeds).

Outputs

| File | What |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for the 12,000 validation loads |
| `data/december_chart_inputs.csv` | the fixed December lane with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | chart produced by the provided `score.py` |
| `outputs/validation_results.csv` | every model x fold x subset metric from `run_validation.py` |

## What the data showed

1. **The scoring set is a different time period.** Development loads are Jan-Oct, validation loads are Nov-Dec.
2. **`quote_signal` is a trap.** In Jan-Mar, Jun and Sep it equals rate-per-mile to within ~1%; in Apr, May, Jul and
   Oct the relationship is inverted; in Aug it is noise. A label-free check (its correlation with distance and
   equipment) shows Nov-Dec is in the noise regime, so the feature is dropped.
3. **Rates ramp ~3% through the last month of each quarter** (Mar, Jun, Sep) and reset on the 1st. The ramp is larger
   for Flatbed than Dry Van. December is a quarter-end month.
4. **A slow upward trend** of roughly 7% per year, on top of the `market_index` effect (+0.1 index = about +1.5% rate).
5. **8 of 72 validation cities are never seen in training** (12% of loads). City effects are smooth in latitude and
   longitude, so geography is modelled through coordinates rather than city identity.
6. **Data quality**
   - ~1.35% of labels are corrupted (rate off by 2.5-6x either way, unrelated to features): removed from training.
   - ~0.6% of weights have a flipped sign: absolute value. ~0.6% missing: median, plus a flag.
   - Weights are capped at 47,500 lb (2.5% of rows) and those loads price lower: flag.
   - ~0.8% of `market_index` missing: filled with that day's mean (it is a day-level signal).

## Model

`log(rate) = A + B` (`freight/model.py`)

- **A - ridge regression** with terms that extrapolate in time: linear trend, quarter-end ramp (x equipment),
  market index, plus a log-distance polynomial, weight, equipment and quadratic lat/lon at both ends.
- **B - LightGBM on A's residuals**, using only features whose Nov-Dec values fall inside the training range
  (no trend, no month). It adds non-linear weight steps, lane interactions and regional detail.

Trees alone cannot extrapolate a trend or a calendar month they have never seen; a linear model alone misses the
interactions. The split gives each part the job it is suited to.

## Validation

Three expanding-window folds, each tested on the next two months, with 8 random cities removed from the training
part of each fold. Mean MAPE on clean labels:

| Model | All | Held-out cities |
|---|---|---|
| Rate-per-mile lookup | 4.73% | 4.69% |
| Naive GBM incl. `quote_signal` | 3.01% | 3.16% |
| Naive GBM without `quote_signal` | 2.89% | 3.13% |
| Structural linear only | 1.86% | 1.86% |
| Hybrid without trend | 2.88% | 2.94% |
| Hybrid without quarter-end ramp | 3.25% | 3.30% |
| **Hybrid (final)** | **1.58%** | **1.63%** |

A shuffled 5-fold on the naive GBM reports 1.39%, less than half its real forward error of 3.01% - which is why
the split is by time.

## December chart inputs

`data/december_chart_inputs.csv` has no coordinates or `market_index`. Coordinates come from the city lookup;
`market_index` is that date's mean in `validation.csv` (an input feature, not a label).

## Layout

```
freight/data.py        loading, cleaning, label-outlier screen
freight/features.py    feature construction, linear design matrix
freight/model.py       HybridRateModel
run_validation.py      fold design and model comparison
train_predict.py       final fit and prediction files
make_report_figures.py report figures
score.py               provided scorer (unchanged)
```
