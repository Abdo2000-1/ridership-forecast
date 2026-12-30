import unittest

import numpy as np
import pandas as pd
from forecast import FEATURES, baseline, engineer, score, splits


def sample():
    times = pd.date_range("2012-01-01", periods=24 * 12, freq="h")
    seq = np.arange(len(times))
    return pd.DataFrame(
        {
            "dteday": times.date,
            "hr": times.hour,
            "cnt": seq,
            "registered": seq,
            "casual": 0,
            "workingday": (times.dayofweek < 5).astype(int),
            "holiday": 0,
            "temp": 0.3,
            "hum": 0.4,
            "weathersit": 1,
        }
    )


class TimeTests(unittest.TestCase):
    def test_no_contemporary_or_future_inputs(self):
        original = sample()
        changed = original.copy()
        changed.loc[200:, ["cnt", "registered", "temp", "hum", "weathersit"]] += 1000
        a, b = engineer(original), engineer(changed)
        pd.testing.assert_frame_equal(a.loc[:200, FEATURES], b.loc[:200, FEATURES])
        self.assertNotEqual(a.loc[201, "lag_1"], b.loc[201, "lag_1"])

    def test_gaps_never_shift_a_lag(self):
        df = engineer(sample().drop(index=[199, 190]))
        t = df[df.rides == 200].iloc[0]
        self.assertTrue(pd.isna(t.lag_1))
        self.assertEqual(t.lag_24, 176)
        self.assertEqual(t.lag_168, 32)
        self.assertEqual(t.recent_coverage, 22)

    def test_order_independence(self):
        pd.testing.assert_frame_equal(
            engineer(sample()), engineer(sample().sample(frac=1, random_state=7))
        )

    def test_duplicate_keys_fail(self):
        with self.assertRaises(ValueError):
            engineer(pd.concat([sample(), sample().head(1)]))

    def test_corrupt_total_fails(self):
        bad = sample()
        bad.loc[15, "cnt"] += 1
        with self.assertRaises(ValueError):
            engineer(bad)

    def test_disjoint_holdout(self):
        df = engineer(sample())
        seen = set()
        for train, test in splits(df, folds=3, days=2):
            self.assertLess(train.ts.max(), test.ts.min())
            self.assertTrue(seen.isdisjoint(test.ts))
            seen.update(test.ts)
        self.assertEqual(len(seen), 6 * 24)

    def test_baseline_uses_training_median_only(self):
        train = pd.DataFrame({"hr": [4, 4], "rides": [5, 8]})
        test = pd.DataFrame(
            {"hr": [4, 3], "lag_168": [np.nan, np.nan], "rides": [600, 900]}
        )
        self.assertEqual(baseline(train, test, "lag_168").tolist(), [6.5, 6.5])

    def test_metrics_use_signed_bias(self):
        frame = pd.DataFrame(
            {
                "actual": [10, 20],
                "model": [7, 21],
                "weekly": [8, 30],
                "previous": [8, 20],
            }
        )
        self.assertEqual(
            score(frame)["model"], {"mae": 2.0, "rmse": 2.236, "bias": -1.0}
        )


if __name__ == "__main__":
    unittest.main()
