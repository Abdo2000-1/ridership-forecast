# Ridership forecast

How many bikes will riders rent in the next hour? This benchmark forecasts system-wide demand for Capital Bikeshare. It uses **DuckDB SQL**, **Python** and a **scikit-learn** gradient-boosted tree model.

**27.16 rentals of mean absolute error**, down from 66.76 for the same hour last week, over 2,648 held-out hours. The hardest hour was 17:00, when the model missed by 71.4 rentals on average.

[Download the interactive report](https://github.com/Abdo2000-1/ridership-forecast/raw/refs/heads/main/dashboard.html) · [Inspect the SQL](features.sql) · [Check the scores](metrics.json)

![Evaluation dashboard showing model and baseline errors and the hourly ridership profile](preview.png)

Open the downloaded HTML file locally. Switch between the two baselines and filter by evaluation window or weekday. The report contains all held-out predictions and makes no network requests.

## What would have been known at prediction time?

At the start of hour *t*, the latest available count is for hour *t−1*. Calendar fields for *t* are known in advance. Weather comes from the previous hour. The model never receives the current hour's weather, casual count or registered count. The last two add up to the target.

The source CSV has 17,379 observations across 17,544 local clock hours. A shift by 168 rows would compare the wrong hours around gaps. [features.sql](features.sql) joins exact timestamps for 1, 24 and 168 hours ago. A bounded window calculates the previous day's mean and the number of hours actually observed.

## Results

Each window covers 28 days. The model is refit on all earlier observations at the start of each window. Within the window, observed history advances hourly. These are **one-hour-ahead forecasts**. A single forecast made 28 days in advance would require a different experiment.

| Window in 2012 | Model MAE | Same hour last week | Previous hour |
|---|---:|---:|---:|
| Sep 11 – Oct 8 | 29.98 | 56.76 | 102.14 |
| Oct 9 – Nov 5 | 31.26 | 66.52 | 96.39 |
| Nov 6 – Dec 3 | 27.37 | 80.88 | 72.54 |
| Dec 4 – Dec 31 | 20.23 | 62.88 | 57.53 |
| **All observed hours** | **27.16** | **66.76** | **81.99** |

The pooled MAE reduction is **59.3%** against the weekly baseline. For 39 evaluation hours that baseline lacked a matching observation. Both baselines fall back to the training median for the relevant hour, then the global training median. The model handles missing lag values directly. Missing target hours are excluded.

**Where the model fails.** On October 2 at 08:00 the model predicted 487 rentals and riders made 134. The model's overall signed bias was −4.49 rentals per hour. A dispatcher should examine peak-hour errors before using this model for staffing. The source has no station inventory or unmet demand information, so this experiment cannot determine where to move bikes.

## Reproduce the benchmark

Use Python 3.12 in a new virtual environment. The first run downloads the original UCI archive, checks the SHA-256 digest of hour.csv, and caches it under work/. For an offline run, put the original ZIP at work/bike.zip.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python forecast.py
```

- [forecast.py](forecast.py) validates keys and rider counts, builds features, runs four time splits and exports CSV, Parquet and JSON.
- [test_forecast.py](test_forecast.py) checks gaps, duplicates, time boundaries, baseline fallback and leakage. One test changes present and future observations and verifies that earlier features remain identical.
- [dashboard.py](dashboard.py) populates [explore.html](explore.html) and writes work/dashboard.html. The checked-in dashboard and metrics are reference outputs. The training script never reads them.

## Data and attribution

Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The report adapts the hourly series with derived features, predictions and aggregated error statistics. Results describe the 2011–2012 dataset and assume prompt hourly reporting.

This is an AI-assisted portfolio project. The implementation, evaluation rules and failure cases are available for review.
