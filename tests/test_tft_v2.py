import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from src import train_tft_v2 as t


def fixture():
    dates = pd.date_range("2016-05-01", t.TEST_ORIGIN + t.H * t.DAY)
    pairs = pd.DataFrame({"unique_id": [0, 1], "store_nbr": [1, 2], "family": ["A", "B"]})
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["X", "Y"], "state": ["P", "Q"],
                           "type": ["A", "C"], "cluster": [1, 3]})
    start = t.VAL_ORIGIN + t.DAY
    holidays = pd.DataFrame([
        (start, "Holiday", "National", "Ecuador", True),
        (start + t.DAY, "Transfer", "National", "Ecuador", False),
        (start + t.DAY, "Additional", "Regional", "P", False),
        (start + t.DAY, "Bridge", "Local", "Y", False),
        (start + 2 * t.DAY, "Work Day", "Regional", "Q", False),
    ], columns=["date", "type", "locale", "locale_name", "transferred"])
    sequence = np.arange(1, len(dates) + 1, dtype=float)
    sales = np.column_stack([sequence, np.zeros(len(dates))])
    present = np.ones_like(sales, dtype=bool)
    missing = dates.get_loc(t.VAL_ORIGIN) - 20
    sales[missing] = np.nan
    present[missing] = False
    tx = pd.DataFrame({"date": dates, "transactions": sequence * 2, "store_nbr": 1})
    oil = pd.DataFrame({"date": dates, "dcoilwtico": sequence})
    return t.Competition(dates, pairs, sales, np.ones_like(sales), present, tx, stores, holidays,
                         oil, pd.DataFrame(), pd.DataFrame())


def config():
    return t.Config(hidden_size=8, max_steps=1, windows_batch_size=4, batch_size=2,
                    train_days=80, accelerator="cpu", val_check_steps=1)


class TemporalContract(unittest.TestCase):
    def test_calendar_lags_and_policies(self):
        raw = fixture()
        fold = t.make_fold(raw, t.VAL_ORIGIN, config())
        future = fold.future.set_index(t.NF_KEYS)
        d = t.VAL_ORIGIN + t.DAY
        self.assertEqual(future.loc[(0, d), "holiday_national"], 0)
        self.assertEqual(future.loc[(0, d + t.DAY), "holiday_national"], 1)
        self.assertEqual(future.loc[(0, d + t.DAY), "holiday_regional"], 1)
        self.assertEqual(future.loc[(1, d + t.DAY), "holiday_regional"], 0)
        self.assertEqual(future.loc[(1, d + t.DAY), "holiday_local"], 1)
        self.assertEqual(future.loc[(1, d + 2*t.DAY), "compensating_workday"], 1)
        missing = t.VAL_ORIGIN - 20*t.DAY
        self.assertEqual(fold.history.query("unique_id == 0").set_index("ds").loc[missing, "available_mask"], 0)
        self.assertEqual(future.loc[(0, d), "missing_lag_21"], 1)
        for k in range(t.H):
            i = raw.dates.get_loc(d + k*t.DAY)
            row = future.loc[(0, d + k*t.DAY)]
            for lag in t.LAGS:
                v = raw.sales[i - lag, 0]
                self.assertAlmostEqual(row[f"sales_lag_{lag}"], np.log1p(np.nan_to_num(v)), places=5)
            self.assertAlmostEqual(row["tx_lag16"], np.log1p(2*(i-15)), places=5)
            self.assertAlmostEqual(row["oil_lag16"], (i-15)/100, places=5)
            self.assertAlmostEqual(row["annual_mean"], np.log1p(raw.sales[i-367:i-360, 0].mean()), places=5)
        # Unknown observations are distinct from observed zeroes in the inactivity policy.
        self.assertFalse(fold.limits.set_index("unique_id").loc[1, "inactive"])
        raw.sales[raw.dates.get_loc(missing), 1] = 0
        fold = t.make_fold(raw, t.VAL_ORIGIN, config())
        pred = fold.future[t.NF_KEYS].assign(sales=9999.0)
        capped = t.apply_policy(pred, fold.limits, "historical_max")
        self.assertEqual(capped.sales.max(), raw.sales[raw.dates.get_loc(t.VAL_ORIGIN), 0])
        inactive = t.apply_policy(pred, fold.limits, "inactive_90")
        self.assertEqual(inactive.loc[inactive.unique_id.eq(1), "sales"].max(), 0)
        self.assertEqual(inactive.sales.max(), 9999)

    def test_rmsle_over_rows_and_keys(self):
        pred = pd.DataFrame({"unique_id": [0, 0, 1], "ds": pd.to_datetime(["2017-08-01", "2017-08-02",
                                                                            "2017-08-01"]), "sales": [3, 1, 0]})
        truth = pred[t.NF_KEYS].assign(actual=[0, 1, 0]).iloc[::-1]
        self.assertAlmostEqual(t.rmsle(pred, truth, 3), np.log(4) / np.sqrt(3), places=14)
        with self.assertRaises(ValueError):
            t.rmsle(pred, truth.iloc[:-1], 3)
        with self.assertRaises(ValueError):
            t.rmsle(pd.concat([pred, pred.iloc[:1]]), truth, 3)

    def test_poisoned_holdout_same_tft_tensors_and_forecasts(self):
        import torch
        t.check_runtime()
        raw = fixture()
        changed = replace(raw, sales=raw.sales.copy(), transactions=raw.transactions.copy())
        changed.sales[raw.dates > t.VAL_ORIGIN] = 1e10
        changed.transactions.loc[changed.transactions.date > t.VAL_ORIGIN, "transactions"] = 1e10
        cfg = config()
        clean, poisoned = [t.make_fold(data, t.VAL_ORIGIN, cfg) for data in (raw, changed)]
        for name in ("history", "future", "static", "limits"):
            pd.testing.assert_frame_equal(getattr(clean, name), getattr(poisoned, name), check_exact=True)

        def train_and_capture(fold):
            nf = t.fit_model(fold, cfg, 1)
            batches = []

            def capture(module, args):
                batches.append({k: v.detach().cpu().clone() for k, v in args[0].items()
                                if isinstance(v, torch.Tensor)})

            handle = nf.models[0].register_forward_pre_hook(capture)
            pred = t.predict_raw(nf, fold)
            handle.remove()
            return batches, pred

        a, pred_a = train_and_capture(clean)
        b, pred_b = train_and_capture(poisoned)
        self.assertTrue(a and "futr_exog" in a[0] and "insample_y" in a[0])
        self.assertEqual(len(a), len(b))
        for left, right in zip(a, b):
            self.assertEqual(left.keys(), right.keys())
            for k in left:
                torch.testing.assert_close(left[k], right[k], rtol=0, atol=0, equal_nan=True)
        pd.testing.assert_frame_equal(pred_a, pred_b, check_exact=True)
        self.assertEqual(len(pred_a), 2*t.H)


if __name__ == "__main__":
    unittest.main()
