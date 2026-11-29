"""Store Sales Deep V3. Paste this entire file into one Kaggle Python cell and run it.
Attach the seven competition CSVs. A GPU is recommended; first-time package installation
requires an accessible wheel index. The default budget is standard. Optional budgets are
quick and smoke (DEEP_V3_BUDGET environment variable). Local outputs are isolated under
outputs/deep_v3*. On Kaggle, final files are written directly to /kaggle/working.
Completed stages resume from deep_v3_cache. For a new VM, attach a previously saved
notebook output containing that directory. A discarded VM cannot recover unsaved files.
"""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


# The literal is executable Python, embedded so a plain pasted cell can launch a clean
# interpreter even with notebook history disabled or stale packages in the kernel.
WORKER_SOURCE = r'''
from dataclasses import asdict, dataclass
import hashlib
import shutil
import tempfile
import traceback
import gc
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn
from scipy.optimize import minimize

import numpy as np
import pandas as pd

ROOT = Path(os.environ["DEEP_V3_ROOT"])
H = 16
ROWS = 28512
KEYS = ["date", "store_nbr", "family"]
PAIR = KEYS[1:]
NF_KEYS = ["unique_id", "ds"]
DAY = pd.Timedelta(days=1)
STOP_ORIGIN, AUG_ORIGIN, RECENT_ORIGIN, VAL_ORIGIN, TEST_ORIGIN = map(
    pd.Timestamp, ["2016-07-30", "2016-08-15", "2017-07-14", "2017-07-30", "2017-08-15"]
)
LAGS = (16, 21, 28, 35, 42, 56, 84, 112, 168, 364, 371)
INACTIVITY = (14, 21, 28, 56, 90)
MODELS = ("TFT", "NHITS", "TiDE", "ResidualMLP")
FILES = ("train", "test", "sample_submission", "stores", "holidays_events", "oil", "transactions")
COMP = "store-sales-time-series-forecasting"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact_join(left, right, keys):
    """One-to-one join, including rejection of extra keys on either side."""
    out = left.merge(right, on=keys, how="outer", validate="one_to_one", indicator=True)
    require(out["_merge"].eq("both").all(), f"Different key sets for {keys}")
    return out.drop(columns="_merge")


def data_path(requested):
    candidates = [requested] if requested else [
        Path("/kaggle/input/competitions") / COMP, Path("/kaggle/input") / COMP,
        ROOT / "data/raw", Path("D:/StoreSalesDL/data/raw")
    ]
    for path in candidates:
        if all((path / f"{name}.csv").is_file() for name in FILES):
            return path
    raise FileNotFoundError(f"Expected seven competition CSVs in {candidates}")


@dataclass
class Config:
    budget: str
    train_days: int
    step_limits: dict
    windows: int
    val_interval: int
    seed: int = 42
    input_size: int = 56

    @classmethod
    def for_budget(cls, name):
        settings = {
            "standard": (1095, (1600, 1000, 1200, 1800), 96, 75),
            "quick": (560, (300, 250, 300, 450), 64, 50),
            "smoke": (136, (2, 2, 2, 2), 8, 1),
        }
        require(name in settings, "DEEP_V3_BUDGET must be standard, quick or smoke")
        days, steps, windows, interval = settings[name]
        return cls(name, days, dict(zip(MODELS, steps)), windows, interval)


@dataclass
class Competition:
    dates: pd.DatetimeIndex
    pairs: pd.DataFrame
    sales: np.ndarray
    promo: np.ndarray
    present: np.ndarray
    transactions: pd.DataFrame
    stores: pd.DataFrame
    holidays: pd.DataFrame
    oil: pd.DataFrame
    test_keys: pd.DataFrame
    sample: pd.DataFrame

    def truth(self, origin):
        """Read a label block only for early-stop loss or retrospective scoring."""
        days = pd.date_range(origin + DAY, periods=H)
        positions = self.dates.get_indexer(days)
        require((positions >= 0).all(), "Truth outside calendar")
        y = self.sales[positions]
        require(np.isfinite(y).all() and (y >= 0).all(), "Incomplete scoring labels")
        return pd.DataFrame({
            "unique_id": np.tile(self.pairs.unique_id, H),
            "ds": days.repeat(len(self.pairs)), "actual": y.ravel(),
        })


def load_competition(path):
    train_path = path / "train.csv"
    # Learn series membership before even the earliest holdout, regardless of CSV order.
    members = set()
    first = None
    for block in pd.read_csv(train_path, usecols=KEYS, chunksize=120_000):
        old = block.loc[block.date <= str(STOP_ORIGIN.date())]
        if len(old):
            members.update(old[PAIR].drop_duplicates().itertuples(index=False, name=None))
            start = pd.Timestamp(old.date.min())
            first = start if first is None else min(first, start)
    require(len(members) * H == ROWS, "Unexpected historical series universe")
    pairs = pd.DataFrame(sorted(members), columns=PAIR)
    pairs["unique_id"] = np.arange(len(pairs), dtype=np.int32)
    ids = pd.MultiIndex.from_frame(pairs[PAIR])
    dates = pd.date_range(first, TEST_ORIGIN + H * DAY)
    shape = (len(dates), len(ids))
    sales, promo = np.full(shape, np.nan), np.full(shape, np.nan, dtype="float32")
    present = np.zeros(shape, dtype=bool)

    def insert(block, training):
        d = dates.get_indexer(block.date)
        s = ids.get_indexer(pd.MultiIndex.from_frame(block[PAIR]))
        require((d >= 0).all() and (s >= 0).all(), "Unknown date or series")
        require(not block.duplicated(KEYS).any() and not present[d, s].any(), "Duplicate source keys")
        present[d, s] = True
        promo[d, s] = block.onpromotion
        if training:
            require(block.date.max() <= TEST_ORIGIN, "train.csv overlaps test")
            sales[d, s] = block.sales

    for block in pd.read_csv(train_path, usecols=KEYS + ["sales", "onpromotion"],
                             parse_dates=["date"], chunksize=120_000):
        insert(block, True)
    test = pd.read_csv(path / "test.csv", parse_dates=["date"])
    require(len(test) == ROWS and test.date.min() == TEST_ORIGIN + DAY
            and test.date.max() == TEST_ORIGIN + H * DAY, "Unexpected competition test panel")
    insert(test, False)

    def read(name):
        return pd.read_csv(path / f"{name}.csv", parse_dates=["date"])

    return Competition(dates, pairs, sales, promo, present, read("transactions"),
                       pd.read_csv(path / "stores.csv"), read("holidays_events"), read("oil"),
                       test[["id", *KEYS]], pd.read_csv(path / "sample_submission.csv", usecols=["id"]))


def static_features(pairs, stores):
    meta = pairs.merge(stores, on="store_nbr", validate="many_to_one", how="left")
    out = meta[["unique_id"]].copy()
    # Binary categorical codes keep static TFT input small and preserve distinct identities.
    for col in ("store_nbr", "family", "city", "state", "type", "cluster"):
        require(meta[col].notna().all(), f"Missing store metadata: {col}")
        code, categories = pd.factorize(meta[col], sort=True)
        for bit in range(max(1, (len(categories) - 1).bit_length())):
            out[f"{col}_bit_{bit}"] = ((code >> bit) & 1).astype("float32")
    return out


def store_calendar(dates, store, holidays):
    scope = (holidays.locale.eq("National")
             | (holidays.locale.eq("Regional") & holidays.locale_name.eq(store.state))
             | (holidays.locale.eq("Local") & holidays.locale_name.eq(store.city)))
    active = holidays.loc[scope & holidays.transferred.eq(False)]
    off = active.loc[active.type.isin(["Holiday", "Transfer", "Additional", "Bridge"])]
    features = {f"holiday_{level.lower()}": dates.isin(off.loc[off.locale.eq(level), "date"])
                for level in ("National", "Regional", "Local")}
    for name, kind in [("compensating_workday", "Work Day"), ("event", "Event")]:
        features[name] = dates.isin(active.loc[active.type.eq(kind), "date"])
    features["payday"] = (dates.day == 15) | dates.is_month_end
    features["days_to_payday"] = np.minimum((15 - dates.day) % 31,
                                            dates.days_in_month - dates.day) / 16
    features["month_end"] = dates.is_month_end
    # Calendar distance uses only scheduled holidays applicable to this store.
    days = dates.to_numpy(dtype="datetime64[D]")
    celebrations = np.unique(off.date.to_numpy(dtype="datetime64[D]"))
    bounded = np.r_[days.min() - np.timedelta64(3650, "D"), celebrations,
                    days.max() + np.timedelta64(3650, "D")]
    bounded.sort()
    prev = bounded[np.searchsorted(bounded, days, side="right") - 1]
    nxt = bounded[np.searchsorted(bounded, days)]
    features["days_since_holiday"] = np.minimum((days-prev).astype(int), 31) / 31
    features["days_to_holiday"] = np.minimum((nxt-days).astype(int), 31) / 31
    features["day_of_month"] = dates.day / 31
    for name, phase in [("week", dates.day_of_week / 7), ("year", (dates.day_of_year - 1) / 365.25)]:
        features[name + "_sin"] = np.sin(2 * np.pi * phase)
        features[name + "_cos"] = np.cos(2 * np.pi * phase)
        features[name + "_sin2"] = np.sin(4 * np.pi * phase)
        features[name + "_cos2"] = np.cos(4 * np.pi * phase)
    return features


@dataclass
class Fold:
    history: pd.DataFrame
    future: pd.DataFrame
    static: pd.DataFrame


def aggregate_history(raw, history, dates):
    meta = raw.pairs.merge(raw.stores[["store_nbr", "cluster"]], on="store_nbr",
                           validate="many_to_one").set_index("unique_id").sort_index()
    # Each daily total is grouped BEFORE shifting. A wholly absent group stays missing.
    panel = pd.DataFrame(history.T, index=meta.index, columns=raw.dates[:len(history)])
    result = {}
    for name, group in [("family", [meta.family]), ("store", [meta.store_nbr]),
                        ("cluster_family", [meta.cluster, meta.family])]:
        sums = panel.groupby(group).sum(min_count=1).T
        aligned = sums.reindex(raw.dates[:len(history) + H]).shift(H)
        result[name] = aligned.rolling(28, min_periods=1).mean().reindex(dates)
        if name == "store":
            # Once the first positive store day has been observed it remains open.
            result["opened"] = aligned.gt(0).cummax().reindex(dates)
    return result


def make_fold(raw, origin, cfg):
    """Construct encoder and decoder inputs. No post-origin outcome enters this function's features."""
    stop = raw.dates.get_loc(origin) + 1
    first_fit = max(0, stop - cfg.train_days) if cfg.train_days else 0
    start = max(0, first_fit - 371)
    dates = raw.dates[start:stop + H]
    fit_days = raw.dates[first_fit:stop + H]
    require(len(fit_days) >= cfg.input_size + 2 * H, "Training history too short")
    require(raw.present[stop:stop + H].all(), "Incomplete forecast keys")
    # Slice restricted observations BEFORE any fill, shift, aggregate or tensor construction.
    history = raw.sales[:stop]
    tx = raw.transactions.loc[raw.transactions.date <= origin]
    oil = raw.oil.loc[raw.oil.date <= origin].set_index("date").dcoilwtico
    oil = oil.reindex(raw.dates[:stop + H]).ffill().shift(H).reindex(dates)
    stores = raw.stores.set_index("store_nbr")
    aggregates = aggregate_history(raw, history, dates)
    history_parts, future_parts = [], []
    for store_nbr, group in raw.pairs.groupby("store_nbr", sort=True):
        ids = group.unique_id.to_numpy()
        old_dates = raw.dates[start:stop]
        y = pd.DataFrame(history[start:, ids], index=old_dates).reindex(dates)
        promo = pd.DataFrame(raw.promo[start:stop + H, ids], index=dates)
        tx_store = tx.loc[tx.store_nbr.eq(store_nbr)].set_index("date").transactions
        tx_lag = tx_store.reindex(dates).shift(H)
        # Each buffer column follows the same explicit (uid, day) grid.
        columns = {"unique_id": np.repeat(ids, len(fit_days)), "ds": np.tile(fit_days, len(ids))}

        def add(name, x):
            values = np.asarray(x, dtype="float32")[first_fit - start:]
            if values.ndim == 1:
                values = np.broadcast_to(values[:, None], (len(values), len(ids)))
            require(not np.isinf(values).any(), f"Infinite feature: {name}")
            columns[name] = np.nan_to_num(values.T.flatten(), nan=0.0)

        for name, values in store_calendar(dates, stores.loc[store_nbr], raw.holidays).items():
            add(name, values)
        add("promo_missing", promo.isna())
        add("promo", np.log1p(promo))
        add("promo_peak_7", np.log1p(promo.rolling(7, min_periods=1).max()))
        # The school family comes from the product catalog. Month interactions give the
        # network calendar proxies for the two demand seasons without external timetables.
        school = group.family.eq("SCHOOL AND OFFICE SUPPLIES").to_numpy()
        for name, months in [("school_spring", [3, 4, 5]), ("school_autumn", [7, 8, 9])]:
            add(name, dates.month.isin(months)[:, None] & school)
        for w in (7, 28):
            add(f"promo_mean_{w}", np.log1p(promo.rolling(w, min_periods=1).mean()))
        add("oil_lag16", oil / 100)
        add("oil_mean_7", oil.rolling(7, min_periods=1).mean() / 100)
        add("oil_missing", oil.isna())
        add("tx_lag16", np.log1p(tx_lag))
        add("tx_missing", tx_lag.isna())
        add("tx_mean_28", np.log1p(tx_lag.rolling(28, min_periods=1).mean()))

        base = y.shift(H)
        for lag in LAGS:
            past = y.shift(lag)
            add(f"sales_lag_{lag}", np.log1p(past))
            add(f"missing_lag_{lag}", past.isna())
        for w in (7, 28, 56):
            rolling = base.rolling(w, min_periods=1)
            add(f"sales_mean_{w}", np.log1p(rolling.mean()))
            add(f"sales_median_{w}", np.log1p(rolling.median()))
            add(f"sales_std_{w}", np.log1p(rolling.std(ddof=0)))
        annual = y.shift(361).rolling(7, min_periods=1)
        add("annual_mean", np.log1p(annual.mean()))
        add("annual_incomplete", annual.count().fillna(0) < 7)
        zeros = base.eq(0).where(base.notna())
        add("zero_ratio_28", zeros.rolling(28, min_periods=1).mean())
        add("inactive_90", base.rolling(90, min_periods=90).max().eq(0))
        recent = base.rolling(7, min_periods=1).mean()
        monthly = base.rolling(28, min_periods=1).mean()
        long = base.rolling(84, min_periods=1).mean()
        add("short_long_log_ratio", np.log1p(recent) - np.log1p(long))
        add("weekly_trend", np.log1p(recent) - np.log1p(recent.shift(7)))
        # t-21 through t-56 on the same weekday, ignoring absent observations.
        weekday = [y.shift(lag) for lag in range(21, 57, 7)]
        weekday_count = sum(v.notna().astype(int) for v in weekday)
        weekday_avg = sum(v.fillna(0) for v in weekday) / weekday_count.replace(0, np.nan)
        add("weekday_mean", np.log1p(weekday_avg))
        add("weekday_missing", weekday_count.eq(0))
        scale = pd.DataFrame(history[:, ids], index=raw.dates[:stop]).expanding().mean()
        add("historical_scale", np.log1p(scale.reindex(raw.dates[:stop+H]).shift(H).reindex(dates)))
        add("store_open", aggregates["opened"][store_nbr])
        cluster = stores.loc[store_nbr, "cluster"]
        for name, keys in [("family", list(group.family)), ("store", [store_nbr]*len(ids)),
                           ("cluster_family", [(cluster, f) for f in group.family])]:
            totals = aggregates[name].loc[:, keys].to_numpy()
            add(name + "_total_28", np.log1p(totals))
            add(name + "_share", (monthly.to_numpy() / (1 + totals)).clip(0, 1))
        frame = pd.DataFrame(columns)
        past_rows = frame.ds <= origin
        past_frame = frame.loc[past_rows].copy()
        target = y.loc[fit_days[0]:origin].to_numpy().T.flatten()
        require((target[np.isfinite(target)] >= 0).all() and not np.isinf(target).any(), "Invalid sales")
        past_frame["available_mask"] = np.isfinite(target).astype("float32")
        past_frame["y"] = np.log1p(np.nan_to_num(target)).astype("float32")
        history_parts.append(past_frame)
        future_parts.append(frame.loc[~past_rows])
    return Fold(pd.concat(history_parts, ignore_index=True), pd.concat(future_parts, ignore_index=True),
                static_features(raw.pairs, raw.stores))


def expected_keys(raw, origin):
    days = pd.date_range(origin + DAY, periods=H)
    return pd.DataFrame({"unique_id": np.repeat(raw.pairs.unique_id.to_numpy(), H),
                         "ds": np.tile(days, len(raw.pairs))})


def validate_pred(raw, origin, pred):
    frame = exact_join(expected_keys(raw, origin), pred[NF_KEYS + ["sales"]], NF_KEYS)
    require(len(frame) == ROWS and np.isfinite(frame.sales).all() and (frame.sales >= 0).all(),
            "Invalid forecast values or coverage")
    return frame.sort_values(NF_KEYS, ignore_index=True)


def from_log(keys, values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(np.isfinite(values).all(), "Model returned nonfinite log sales")
    sales = np.expm1(np.maximum(values, 0))
    require(np.isfinite(sales).all(), "Inverse target transform overflow")
    return keys.assign(sales=sales)


def global_score(pred, truth):
    aligned = exact_join(pred, truth, NF_KEYS)
    require(len(aligned) == ROWS, "Invalid official or historical scoring panel")
    return float(np.sqrt(np.mean((np.log1p(aligned.sales) - np.log1p(aligned.actual))**2)))


def external_frame(raw, origin, pred):
    pred = validate_pred(raw, origin, pred)
    business = pred.merge(raw.pairs, on="unique_id", validate="many_to_one").rename(columns={"ds": "date"})
    business = business[KEYS + ["sales"]].sort_values(KEYS)
    require(not business.duplicated(KEYS).any(), "Duplicate business prediction keys")
    if origin == TEST_ORIGIN:
        by_id = exact_join(raw.test_keys, business, KEYS)[["id", "sales"]]
        return exact_join(raw.sample, by_id, ["id"]).sort_values("id")
    return business


# Keep TFT's per-variable selection network small enough for a single notebook GPU.
# TiDE and the residual model use the broader feature table.
COMPACT = [
    "week_sin", "week_cos", "year_sin", "year_cos", "payday", "month_end", "day_of_month",
    "holiday_national", "holiday_regional", "holiday_local", "compensating_workday",
    "event", "days_to_holiday", "promo", "promo_mean_7", "oil_lag16", "tx_lag16",
    "sales_lag_16", "sales_lag_21", "sales_lag_28", "sales_lag_364", "sales_lag_371",
    "sales_mean_7", "sales_mean_28", "sales_std_28", "weekday_mean", "annual_mean",
    "annual_incomplete", "zero_ratio_28", "short_long_log_ratio", "family_total_28",
    "store_total_28", "cluster_family_total_28", "school_autumn", "store_open",
]


def fit_neuralforecast(name, fold, cfg, steps, labels, windows):
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast import models
    from pytorch_lightning.callbacks import Callback

    cls = getattr(models, name)
    tiny = cfg.budget == "smoke"
    past_only = ["weekly_trend", "historical_scale", "tx_mean_28"] if name == "TiDE" else []
    future = (list(fold.future.drop(columns=NF_KEYS + past_only)) if name == "TiDE" else COMPACT)
    static = list(fold.static.drop(columns="unique_id"))
    width = 16 if tiny else 256
    architecture = {
        "TFT": dict(hidden_size=8 if tiny else 96, n_head=4, dropout=0.1),
        "NHITS": dict(n_blocks=[1, 1, 1], n_pool_kernel_size=[8, 4, 1],
                      n_freq_downsample=[8, 4, 1], mlp_units=[[width, width]]*2),
        "TiDE": dict(hidden_size=width, temporal_width=4 if tiny else 12, dropout=0.15,
                     num_encoder_layers=2, num_decoder_layers=2, temporal_decoder_dim=width//2),
    }[name]
    common = dict(h=H, input_size=56 if name == "TFT" else 112, futr_exog_list=future,
                  hist_exog_list=past_only, stat_exog_list=static, loss=MSE(), valid_loss=MSE(),
                  scaler_type="identity", random_seed=cfg.seed, learning_rate=0.001,
                  optimizer=torch.optim.AdamW, optimizer_kwargs={"weight_decay": 0.0001},
                  lr_scheduler=torch.optim.lr_scheduler.StepLR,
                  lr_scheduler_kwargs={"step_size": max(1, cfg.step_limits[name]//2), "gamma": 0.5},
                  max_steps=steps, batch_size=32, windows_batch_size=windows,
                  valid_batch_size=32, inference_windows_batch_size=min(windows, 64),
                  early_stop_patience_steps=4 if labels is not None else -1,
                  val_check_steps=min(steps, cfg.val_interval), alias=name)
    for function, arguments in [(cls, common.keys() | architecture.keys()),
                                (NeuralForecast.fit, ["df", "static_df", "val_size"]),
                                (NeuralForecast.predict, ["futr_df"])]:
        require(set(arguments) <= set(inspect.signature(function).parameters),
                f"Unsupported installed {name} API in {function.__name__}")
    class Progress(Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if trainer.global_step % 100 == 0:
                print(f"{name}: step {trainer.global_step}/{steps}", flush=True)

        def on_validation_end(self, trainer, module):
            loss = trainer.callback_metrics.get("ptl/val_loss")
            if loss is not None and labels is not None:
                print(f"{name}: historical log-MSE {float(loss):.6f} at step {trainer.global_step}", flush=True)

    model = cls(**architecture, **common, callbacks=[Progress()],
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=1, deterministic="warn", num_sanity_val_steps=0, logger=False,
                enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False,
                dataloader_kwargs={"num_workers": 0})
    cols = NF_KEYS + ["y", "available_mask"] + future + past_only
    train = fold.history[cols]
    if labels is not None:
        tail = exact_join(fold.future[NF_KEYS + future + past_only], labels, NF_KEYS)
        tail["y"] = np.log1p(tail.pop("actual")).astype("float32")
        tail["available_mask"] = np.float32(1)
        train = pd.concat([train, tail[cols]], ignore_index=True)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=train, static_df=fold.static, val_size=H if labels is not None else 0)
    if labels is not None:
        curve = [(int(s), float(v)) for s, v in nf.models[0].valid_trajectories
                 if s > 0 and np.isfinite(v)]
        require(curve, f"{name} did not produce a finite historical validation loss")
        return {"steps": min(curve, key=lambda item: item[1])[0], "validation_log_mse": curve}
    output = nf.predict(futr_df=fold.future[NF_KEYS + future])
    return from_log(output[NF_KEYS], output[name])


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                    nn.GELU(), nn.Dropout(0.12), nn.Linear(2*width, width))

    def forward(self, x):
        return x + self.layers(x)


class ResidualMLP(nn.Module):
    def __init__(self, n_store, n_family, n_features, width, input_size, baseline_col):
        super().__init__()
        self.store = nn.Embedding(n_store, 12)
        self.family = nn.Embedding(n_family, 16)
        self.horizon = nn.Embedding(H, 8)
        self.encoder = nn.Linear(2*input_size + 28, width)
        self.decoder = nn.Sequential(nn.Linear(width + n_features + 8, width),
                                     ResidualBlock(width), ResidualBlock(width), nn.LayerNorm(width),
                                     nn.Linear(width, 1))
        self.baseline_col = baseline_col

    def forward(self, history, observed, features, store, family):
        static = torch.cat((self.store(store), self.family(family)), dim=-1)
        context = self.encoder(torch.cat((history, observed, static), dim=-1))
        horizons = self.horizon.weight.expand(len(store), -1, -1)
        x = torch.cat((context[:, None, :].expand(-1, H, -1), features, horizons), dim=-1)
        return features[:, :, self.baseline_col] + self.decoder(x).squeeze(-1)


def fit_residual(raw, fold, cfg, steps, labels, batch_size):
    # The complete panel is explicitly indexed before creating any numeric tensor.
    ids = raw.pairs.sort_values("unique_id")
    days = pd.date_range(fold.history.ds.min(), fold.future.ds.max())
    cols = list(fold.future.drop(columns=NF_KEYS))
    full = pd.concat([fold.history, fold.future], ignore_index=True).set_index(NF_KEYS)
    index = pd.MultiIndex.from_product([ids.unique_id, days], names=NF_KEYS)
    require(full.index.is_unique and len(full) == len(index) and index.isin(full.index).all(),
            "Incomplete residual model tensor grid")
    full = full.reindex(index)
    def cube(names):
        return full[names].fillna(0).to_numpy(dtype=np.float32).reshape(len(ids), len(days), len(names))
    features = cube(cols)
    target = cube(["y"])[:, :, 0]
    mask = cube(["available_mask"])[:, :, 0]
    del full
    store = pd.factorize(ids.store_nbr, sort=True)[0]
    family = pd.factorize(ids.family, sort=True)[0]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualMLP(len(set(store)), len(set(family)), len(cols), 24 if cfg.budget=="smoke" else 128,
                        cfg.input_size, cols.index("weekday_mean")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0003)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(1, cfg.step_limits["ResidualMLP"]//2), gamma=0.5)
    stop = len(days) - H

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def forward(series, start):
        past = start[:, None] + np.arange(-cfg.input_size, 0)
        future = start[:, None] + np.arange(H)
        batch = series[:, None]
        return model(tensor(target[batch, past]), tensor(mask[batch, past]), tensor(features[batch, future]),
                     tensor(store[series]).long(), tensor(family[series]).long()), future

    @torch.no_grad()
    def predict():
        model.eval()
        parts = []
        for idx in np.array_split(np.arange(len(ids)), int(np.ceil(len(ids)/batch_size))):
            result, _ = forward(idx, np.full(len(idx), stop))
            parts.append(result.cpu().numpy())
        keys = pd.DataFrame({"unique_id": np.repeat(ids.unique_id.to_numpy(), H),
                             "ds": np.tile(days[stop:], len(ids))})
        return keys, np.concatenate(parts).ravel()

    curve, best, best_loss, stale = [], 0, np.inf, 0
    for step in range(1, steps + 1):
        model.train()
        series = rng.integers(len(ids), size=batch_size)
        start = rng.integers(cfg.input_size, stop-H+1, size=batch_size)
        yhat, horizon = forward(series, start)
        observed = tensor(mask[series[:, None], horizon])
        loss = ((yhat - tensor(target[series[:, None], horizon])).square() * observed).sum() / observed.sum().clamp_min(1)
        require(torch.isfinite(loss).item(), "Nonfinite residual training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            print(f"ResidualMLP: step {step}/{steps}", flush=True)
        if labels is not None and (step % cfg.val_interval == 0 or step == steps):
            keys, values = predict()
            valid = exact_join(keys.assign(log_pred=values), labels, NF_KEYS)
            mse = float(np.mean((valid.log_pred - np.log1p(valid.actual))**2))
            require(np.isfinite(mse), "Nonfinite residual validation loss")
            print(f"ResidualMLP: historical log-MSE {mse:.6f} at step {step}", flush=True)
            curve.append((step, mse))
            if mse < best_loss:
                best, best_loss, stale = step, mse, 0
            else:
                stale += 1
                if stale >= 4:
                    break
    if labels is not None:
        return {"steps": best, "validation_log_mse": curve}
    return from_log(*predict())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8",
                                     newline="", suffix=".tmp") as file:
        tmp = Path(file.name)
    try:
        if isinstance(value, pd.DataFrame):
            value.to_csv(tmp, index=False)
        else:
            tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def policy_context(raw, origin):
    stop = raw.dates.get_loc(origin) + 1
    history = raw.sales[:stop]
    zero_run = np.cumprod(history[-90:][::-1] == 0, axis=0).sum(axis=0)
    maximum = np.nanmax(history, axis=0)
    protected = []
    for i in range(H):
        # Protect current promotions and series that sold in this week last year.
        last_year = history[max(0, stop+i-367):max(0, stop+i-360)]
        protected.append((last_year > 0).any(axis=0) | (raw.promo[stop+i] > 0))
    out = expected_keys(raw, origin).assign(zero_days=np.repeat(zero_run, H),
                                             maximum=np.repeat(maximum, H),
                                             protected=np.array(protected).T.ravel())
    require(np.isfinite(out.maximum).all(), "No history for series maximum")
    return out


def policy_log(log_pred, panel, days, cap):
    result = log_pred.copy()
    if days:
        result[(panel.zero_days.to_numpy() >= days) & ~panel.protected.to_numpy()] = 0
    if cap:
        result = np.minimum(result, np.log1p(cap * panel.maximum.to_numpy()))
    return result


def panel_for(raw, origin, predictions, members, score=False):
    panel = policy_context(raw, origin)
    for name in members:
        pred = predictions[name].rename(columns={"sales": name})
        panel = exact_join(panel, pred, NF_KEYS)
    if score:
        panel = exact_join(panel, raw.truth(origin), NF_KEYS)
    return panel


def simplex_weights(x, y):
    # Solve the pooled historical log-MSE on the simplex, using its analytic gradient.
    n = x.shape[1]
    equal = np.full(n, 1/n)
    if n == 1:
        return equal
    residuals = x - y[:, None]
    gram = residuals.T @ residuals / len(y)
    result = minimize(lambda w: w @ gram @ w, equal, jac=lambda w: 2*gram@w,
                      bounds=[(0., 1.)]*n, method="SLSQP",
                      constraints=[{"type": "eq", "fun": lambda w: w.sum()-1,
                                    "jac": lambda w: np.ones(n)}],
                      options={"ftol": 1e-12, "maxiter": 300})
    require(result.success and np.isfinite(result.x).all(), f"Simplex fitting failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def freeze(raw, forecasts, members):
    panels = [panel_for(raw, origin, forecasts[origin], members, score=True)
              for origin in (AUG_ORIGIN, RECENT_ORIGIN)]
    pooled = pd.concat(panels, ignore_index=True)
    x, y = np.log1p(pooled[members].to_numpy()), np.log1p(pooled.actual.to_numpy())
    weights = {"equal": np.full(len(members), 1/len(members)), "optimized": simplex_weights(x, y)}
    # Singletons are also admissible if an ensemble makes the historical result worse.
    weights.update({name: row for name, row in zip(members, np.eye(len(members)))})
    grid = []
    for kind, w in weights.items():
        blend = x @ w
        for days in (0, *INACTIVITY):
            for cap in (0, 1.5, 2., 3.):
                err = (policy_log(blend, pooled, days, cap) - y)**2
                grid.append(dict(kind=kind, zero_days=days, cap=cap,
                                 august_rmsle=float(np.sqrt(err[:ROWS].mean())),
                                 recent_rmsle=float(np.sqrt(err[ROWS:].mean())),
                                 pooled_rmsle=float(np.sqrt(err.mean()))))
    winner = min(grid, key=lambda item: item["pooled_rmsle"])
    plan = {"members": members, "weights": {k: v.tolist() for k, v in weights.items()},
            "selected": winner,
            "best_by_kind": {k: min((r for r in grid if r["kind"]==k), key=lambda r:r["pooled_rmsle"])
                             for k in weights}}
    return plan, grid


def blend_panel(panel, plan, policy):
    w = plan["weights"][policy["kind"]]
    values = np.log1p(panel[plan["members"]].to_numpy()) @ w
    return from_log(panel[NF_KEYS], policy_log(values, panel, policy["zero_days"], policy["cap"]))


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_stage(name, raw, fold, cfg, steps, labels):
    windows = cfg.windows if name == "TFT" else 2 * cfg.windows
    if name == "ResidualMLP":
        windows = 32 if cfg.budget == "smoke" else 256
    while True:
        try:
            if name == "ResidualMLP":
                return fit_residual(raw, fold, cfg, steps, labels, windows), windows
            return fit_neuralforecast(name, fold, cfg, steps, labels, windows), windows
        except torch.cuda.OutOfMemoryError:
            if windows <= 8:
                raise
        # Leave the exception scope before releasing CUDA tensors held by its traceback.
        clear_memory()
        windows = max(8, windows//2)
        print(f"{name}: retrying with batch of {windows} after GPU OOM", flush=True)


class Stages:
    def __init__(self, raw, cfg, out, data, runtime):
        self.raw, self.cfg, self.out = raw, cfg, out
        self.identity = {"code": os.environ["DEEP_V3_CODE"], "config": asdict(cfg),
                         "runtime": runtime, "data_sha256": {f: digest(data/f"{f}.csv") for f in FILES}}
        token = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:24]
        self.cache = out / "deep_v3_cache" / token
        self.cache.mkdir(parents=True, exist_ok=True)
        self.public = out / "deep_v3_models" / token
        self.failures, self.details = {}, {}
        if out == Path("/kaggle/working"):
            # An attached saved notebook output can restore stages after a fresh VM.
            for source in Path("/kaggle/input").rglob(token):
                if source.is_dir() and source.parent.name == "deep_v3_cache":
                    for p in source.iterdir():
                        if p.is_file() and p.suffix in {".csv", ".json"} and not (self.cache/p.name).exists():
                            shutil.copyfile(p, self.cache/p.name)
        atomic(self.cache/"identity.json", self.identity)

    def execute(self, origin, candidates, durations=None):
        tuning = durations is None
        labels = self.raw.truth(origin) if tuning else None
        fold, completed = None, {}
        for name in candidates:
            tag = f"{origin.date()}_{name}"
            steps = self.cfg.step_limits[name] if tuning else durations[name]["steps"]
            meta_path, pred_path = self.cache/f"{tag}.json", self.cache/f"{tag}.csv"
            result = None
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf8"))
                    require(meta["requested_steps"] == steps and meta["stage"] == tag, "Stage mismatch")
                    if tuning:
                        curve = meta["validation_log_mse"]
                        require(curve and all(1 <= s <= steps and np.isfinite(v) for s,v in curve)
                                and meta["steps"] == min(curve, key=lambda p:p[1])[0], "Invalid duration")
                        result = meta
                    else:
                        require(digest(pred_path) == meta["sha256"], "Prediction checksum mismatch")
                        frame = pd.read_csv(pred_path, parse_dates=["ds"], float_precision="round_trip")
                        result = validate_pred(self.raw, origin, frame)
                    print(f"Resumed {tag}", flush=True)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    result = None
                    print(f"Rebuilding unusable stage {tag}: {exc}", flush=True)
            if result is None:
                if fold is None:
                    print(f"Building daily features through {origin.date()}", flush=True)
                    fold = make_fold(self.raw, origin, self.cfg)
                print(f"Training {tag}, up to {steps} optimizer steps", flush=True)
                try:
                    result, windows = train_stage(name, self.raw, fold, self.cfg, steps, labels)
                    if not tuning:
                        result = validate_pred(self.raw, origin, result)
                except Exception as exc:
                    self.failures[tag] = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    atomic(self.cache/"failures.json", self.failures)
                    continue
                finally:
                    clear_memory()
                meta = {"stage": tag, "requested_steps": steps, "actual_batch_windows": windows}
                if tuning:
                    meta.update(result)
                    result = meta
                else:
                    atomic(pred_path, result)
                    meta["sha256"] = digest(pred_path)
                atomic(meta_path, meta)
            self.details[tag] = meta
            completed[name] = result
            if tuning:
                print(f"{name}: selected {result['steps']} steps from historical validation", flush=True)
            elif origin in (VAL_ORIGIN, TEST_ORIGIN):
                label = "val" if origin == VAL_ORIGIN else "test"
                atomic(self.public/f"pred_{label}_{name}.csv", external_frame(self.raw, origin, result))
            else:
                print(f"{tag} historical RMSLE {global_score(result, self.raw.truth(origin)):.6f}", flush=True)
        del fold
        clear_memory()
        return completed


def run():
    cfg = Config.for_budget(os.environ.get("DEEP_V3_BUDGET", "standard"))
    data = data_path(None)
    kaggle = Path("/kaggle/working")
    out = kaggle if kaggle.is_dir() else data.resolve().parents[1] / "outputs" / (
        "deep_v3" if cfg.budget == "standard" else "deep_v3_" + cfg.budget)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    runtime = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
               "pandas": pd.__version__, "scipy": version("scipy")}
    candidates = list(MODELS)
    try:
        from neuralforecast import NeuralForecast
        runtime["neuralforecast"] = version("neuralforecast")
        runtime["lightning"] = version("pytorch-lightning")
        require(runtime["neuralforecast"] == "3.4.0", "NeuralForecast 3.4.0 required")
    except Exception as exc:
        runtime["neuralforecast_error"] = f"{type(exc).__name__}: {exc}"
        print("NeuralForecast candidates unavailable:", exc, flush=True)
        candidates = ["ResidualMLP"]
    print(f"V3 {cfg.budget} | {runtime} | {data} -> {out}", flush=True)
    raw = load_competition(data)
    stages = Stages(raw, cfg, out, data, runtime)
    durations = stages.execute(STOP_ORIGIN, candidates)
    forecasts = {AUG_ORIGIN: stages.execute(AUG_ORIGIN, list(durations), durations)}
    august = forecasts[AUG_ORIGIN]
    require(august, "All candidates failed before completing the seasonal historical fold")
    scores = {n: global_score(p, raw.truth(AUG_ORIGIN)) for n, p in august.items()}
    ranked = sorted(scores, key=scores.get)
    kept = [n for n in ranked if n in ranked[:2] or cfg.budget=="smoke"
            or scores[n] <= scores[ranked[0]] * 1.20 + 0.02]
    pruned = [n for n in ranked if n not in kept]
    print(f"August RMSLE {scores}; pruning {pruned}", flush=True)
    forecasts[RECENT_ORIGIN] = stages.execute(RECENT_ORIGIN, kept, durations)
    members = list(forecasts[RECENT_ORIGIN])
    require(members, "No candidate completed both historical folds")
    plan, grid = freeze(raw, forecasts, members)
    atomic(stages.cache/"frozen_selection.json", plan)
    # Only training/inference failures may alter membership. Freeze again on the same two
    # historical folds in that case, before accessing any official validation labels for scoring.
    forecasts[VAL_ORIGIN] = stages.execute(VAL_ORIGIN, members, durations)
    forecasts[TEST_ORIGIN] = stages.execute(TEST_ORIGIN, list(forecasts[VAL_ORIGIN]), durations)
    available = list(forecasts[TEST_ORIGIN])
    require(available, "No model produced both official validation and test forecasts")
    if available != members:
        plan, grid = freeze(raw, forecasts, available)
        atomic(stages.cache/"frozen_selection.json", plan)
    members = plan["members"]
    val_panel = panel_for(raw, VAL_ORIGIN, forecasts[VAL_ORIGIN], members)
    test_panel = panel_for(raw, TEST_ORIGIN, forecasts[TEST_ORIGIN], members)
    val = blend_panel(val_panel, plan, plan["selected"])
    test = blend_panel(test_panel, plan, plan["selected"])
    truth = raw.truth(VAL_ORIGIN)
    score = global_score(val, truth)
    rows = [{"stage": "historical_selection", **r} for r in grid]
    for origin in (AUG_ORIGIN, RECENT_ORIGIN, VAL_ORIGIN):
        labels = raw.truth(origin)
        for n, p in forecasts[origin].items():
            rows.append({"stage": "raw_model", "origin": str(origin.date()), "kind": n,
                         "rmsle": global_score(p, labels), "rows": ROWS})
    for kind, policy in plan["best_by_kind"].items():
        rows.append({"stage": "official_frozen_policy", **policy,
                     "rmsle": global_score(blend_panel(val_panel, plan, policy), truth), "rows": ROWS})
    metrics = {"budget": cfg.budget, "runtime": runtime, "config": asdict(cfg),
               "training_duration_origin": str(STOP_ORIGIN.date()),
               "historical_origins": [str(d.date()) for d in (AUG_ORIGIN, RECENT_ORIGIN)],
               "official_origin": str(VAL_ORIGIN.date()), "test_origin": str(TEST_ORIGIN.date()),
               "pruned_after_august": pruned, "failures": stages.failures, "stages": stages.details,
               "frozen_ensemble": plan, "individual_output_directory": str(stages.public),
               "official_individual_raw_rmsle": {n:global_score(p, truth) for n,p in forecasts[VAL_ORIGIN].items()},
               "validation_global_rmsle": score, "validation_rows": len(val), "test_rows": len(test)}
    val_out, test_out = external_frame(raw, VAL_ORIGIN, val), external_frame(raw, TEST_ORIGIN, test)
    # Kaggle requires generic filenames. Preserve earlier unrelated results before publishing V3.
    if out == kaggle:
        for filename in ("experiment_report.csv", "metrics.json", "submission.csv"):
            previous = out / filename
            if previous.is_file():
                backup = out / "previous_outputs" / digest(previous) / filename
                if not backup.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(previous, backup)
    for filename, value in [("pred_val_nghia_deep_v3.csv", val_out), ("pred_test_nghia_deep_v3.csv", test_out),
                            ("experiment_report.csv", pd.DataFrame(rows)), ("metrics.json", metrics),
                            ("submission.csv", test_out)]:
        atomic(out/filename, value)
    print(f"Official individual RMSLE {metrics['official_individual_raw_rmsle']}", flush=True)
    print(f"Frozen {plan['selected']} | weights {dict(zip(members, plan['weights'][plan['selected']['kind']]))}",
          flush=True)
    print(f"Official global RMSLE {score:.8f} | {len(test_out)} submission rows | {out}", flush=True)




if __name__ == "__main__":
    run()
'''


def launch():
    if sys.version_info < (3, 11):
        raise RuntimeError("Deep V3 requires Python 3.11 or newer")
    env = os.environ.copy()
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    source_path = globals().get("__file__")
    root = Path.cwd()
    if source_path and not (root/"data/raw").is_dir():
        root = Path(source_path).resolve().parent.parent
    env["DEEP_V3_ROOT"] = str(root)
    env["DEEP_V3_CODE"] = hashlib.sha256(WORKER_SOURCE.encode()).hexdigest()
    core = "import torch, pandas, numpy, scipy; from scipy.optimize import minimize"
    nf = ("from importlib.metadata import version; import neuralforecast; "
          "from neuralforecast.models import TFT, NHITS, TiDE; "
          "assert version('neuralforecast') == '3.4.0'")
    def probe(statement):
        return subprocess.run([sys.executable, "-c", statement], env=env, capture_output=True, text=True)

    def install(packages):
        return subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                               "--retries", "1", *packages], env=env).returncode

    # Probe in children, install only on mismatch, and always start training in a fresh
    # interpreter. This also streams progress to notebook frontends that capture Python IO.
    print("Checking Deep V3 dependencies...", flush=True)
    if probe(core + "; " + nf).returncode:
        status = install(["neuralforecast==3.4.0"])
        if status:
            print(f"NeuralForecast installation exited with {status}; checking remaining candidates.", flush=True)
        if probe(core).returncode:
            if install(["torch", "numpy", "pandas>=2.3.3", "scipy"]) or probe(core).returncode:
                raise RuntimeError("Cannot initialize required PyTorch and numeric dependencies")
    with tempfile.TemporaryDirectory(prefix="storesales_v3_") as tmp:
        script = Path(tmp)/"forecast_worker.py"
        script.write_text(WORKER_SOURCE, encoding="utf8")
        with subprocess.Popen([sys.executable, "-u", str(script)], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
            except BaseException:
                process.terminate()
                raise
            if process.wait():
                raise RuntimeError(f"Deep V3 worker exited with {process.returncode}. See the stage log above.")


if __name__ == "__main__":
    launch()
