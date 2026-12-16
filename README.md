# Freight rate prediction

My solution to the Spotter freight rate assessment. The model is trained on `data/train_test.csv`
(Jan to Oct 2025) and predicts the 12,000 loads in `data/validation.csv` (Nov and Dec 2025).

## How to run

```bash
pip install -r requirements.txt
python train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train_predict.py` trains the model on all of `train_test.csv` and writes `validation_predictions.csv`. It also
fills in `predicted_rate` in `data/december_chart_inputs.csv`. `score.py` is the provided scorer and saves the
December chart to `scorer_results/candidate_december.png`.

Two other scripts are optional:

- `python run_validation.py` reruns the model comparison I used to pick the final model. It takes about a minute
  and saves the numbers to `outputs/validation_results.csv`.
- `python make_report_figures.py` regenerates the figures used in the report.

Tested with Python 3.10+. The seeds are fixed, so the results come out the same every run.

The report is in `report/Freight_Rate_Report.docx`.

## Approach

The validation loads come from later months than the training data, and 8 of the cities in them never appear in
training. So I validated by training on earlier months and testing on the next two, and held out 8 random cities
from training in each fold. A normal shuffled split made a basic model look twice as accurate as it really was.

Things I found in the data:

- `quote_signal` matches rate per mile in some months, is reversed in others, and is just noise in August. In Nov
  and Dec it has no relationship with distance or equipment, so I left it out.
- Rates climb by about 3% through March, June and September and drop back at the start of the next month.
  December is also the last month of a quarter, so the model carries this forward.
- There is a slow upward trend over the year, and rates go up with `market_index`.
- About 1.4% of the training rates are clearly wrong (off by 2.5 to 6 times), so I removed them from training.
  Negative weights were made positive, missing weights were filled with the median, and missing `market_index`
  values were filled with that day's average.

The model predicts log(rate) in two parts. A linear regression handles the trend, the quarter-end increase,
`market_index`, distance, weight, equipment and location (latitude and longitude, which also works for the new
cities). Then LightGBM is trained on what the linear model gets wrong. Tree models on their own can't continue a
trend into months they haven't seen, which is why the linear part comes first.

Average error (MAPE) across the three time-based folds:

| Model | All loads | Unseen cities |
|---|---|---|
| Rate per mile by equipment and distance | 4.73% | 4.69% |
| LightGBM on the raw columns | 3.01% | 3.16% |
| Linear part only | 1.86% | 1.85% |
| Final model | 1.58% | 1.62% |

`data/december_chart_inputs.csv` doesn't include coordinates or `market_index`. I looked up the coordinates from
the city names and used each day's average `market_index` from `validation.csv`.

## Files

```
freight/data.py        loading and cleaning
freight/features.py    features
freight/model.py       the model
train_predict.py       trains the final model and writes the predictions
run_validation.py      model comparison
make_report_figures.py report figures
score.py               provided scorer
```
