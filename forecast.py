"""Train on expanding histories and evaluate one-hour-ahead bike demand."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DIGEST = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
FEATURES = [
    "hr",
    "dow",
    "month",
    "workingday",
    "holiday",
    "recent_mean",
    "recent_coverage",
    "lag_1",
    "prev_temp",
    "prev_humidity",
    "prev_weather",
    "lag_24",
    "lag_168",
]
METHODS = ["model", "weekly", "previous"]


def load(path):
    if not path.exists():
        with urlopen(URL, timeout=45) as res:
            blob = res.read(5_000_000)
    else:
        blob = path.read_bytes()
    with ZipFile(io.BytesIO(blob)) as z:
        data = z.read("hour.csv")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError(
            "hour.csv differs from the reference snapshot. Review it before using this benchmark."
        )
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(blob)
    return pd.read_csv(io.BytesIO(data))


def engineer(raw):
    if (
        raw[["dteday", "hr", "cnt"]].isna().any().any()
        or raw.duplicated(["dteday", "hr"]).any()
        or not raw.hr.between(0, 23).all()
        or (raw.cnt < 0).any()
        or not (raw.casual + raw.registered == raw.cnt).all()
    ):
        raise ValueError("Check keys, hours and rider totals")
    with duckdb.connect() as con:
        con.register("source", raw)
        return con.execute((HERE / "features.sql").read_text(encoding="utf-8")).df()


def splits(df, folds=4, days=28):
    """Half-open windows. Fit once per fold and refresh observed features hourly."""
    if (
        days < 1
        or folds < 1
        or not df.ts.is_monotonic_increasing
        or not df.ts.is_unique
    ):
        raise ValueError("Invalid split parameters or clock")
    width = pd.Timedelta(days=days)
    end = df.ts.max().normalize() + pd.Timedelta(days=1)
    for i in range(folds):
        start = end - width * (folds - i)
        train = df[df.ts < start]
        test = df[(df.ts >= start) & (df.ts < start + width)]
        if train.empty or test.empty:
            raise ValueError("Not enough history")
        yield train, test


def baseline(train, test, lag):
    typical = train.groupby("hr").rides.median()
    return (
        test[lag]
        .astype("float64")
        .fillna(test.hr.map(typical))
        .fillna(train.rides.median())
    )


def score(frame):
    results = {}
    for method in METHODS:
        error = frame[method] - frame.actual
        results[method] = {
            "mae": round(float(error.abs().mean()), 3),
            "rmse": round(float(np.sqrt((error**2).mean())), 3),
            "bias": round(float(error.mean()), 3),
        }
    return results


def evaluate(df):
    forecasts = []
    for i, (train, test) in enumerate(splits(df), 1):
        # Hyperparameters fixed before evaluation. Never use a random validation split.
        estimator = HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.08,
            max_iter=180,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            early_stopping=False,
            l2_regularization=1.0,
            random_state=41,
        )
        with threadpool_limits(limits=2):
            estimator.fit(train[FEATURES], train.rides)
            predictions = estimator.predict(test[FEATURES])
        part = pd.DataFrame(
            {
                "ts": test.ts,
                "fold": i,
                "actual": test.rides,
                "model": predictions,
                "weekly": baseline(train, test, "lag_168"),
                "previous": baseline(train, test, "lag_1"),
            }
        )
        forecasts.append(part)
    return pd.concat(forecasts, ignore_index=True)


def summarize(df, out):
    clock = pd.date_range(df.ts.min(), df.ts.max(), freq="h")
    scores = score(out)
    return {
        "source_rows": len(df),
        "missing_clock_hours": len(clock) - len(df),
        "evaluated_hours": len(out),
        "start": str(out.ts.min()),
        "end": str(out.ts.max()),
        "scores": scores,
        "by_fold": {str(k): score(part) for k, part in out.groupby("fold")},
        "mae_reduction_pct": round(
            100 * (1 - scores["model"]["mae"] / scores["weekly"]["mae"]), 1
        ),
        "missing_weekly_lag": int(df.loc[df.ts.isin(out.ts), "lag_168"].isna().sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("work"))
    args = ap.parse_args()
    df = engineer(load(args.work / "bike.zip"))
    out = evaluate(df)
    report = summarize(df, out)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    (args.work / "metrics.json").write_text(text + "\n", encoding="utf-8")
    out.to_csv(args.work / "predictions.csv", index=False, float_format="%.5f")
    with duckdb.connect() as con:
        con.register("predictions", out)
        con.table("predictions").to_parquet(str(args.work / "predictions.parquet"))
    from dashboard import render

    render(out, args.work / "dashboard.html")


if __name__ == "__main__":
    main()
