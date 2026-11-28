"""Direct 16-day Store Sales TFT. See TFT_V2.md for data and split contracts."""

import argparse
from dataclasses import asdict, dataclass
import gc
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 16
ROWS = 28512
KEYS = ["date", "store_nbr", "family"]
PAIR = KEYS[1:]
NF_KEYS = ["unique_id", "ds"]
DAY = pd.Timedelta(days=1)
STOP_ORIGIN, CAL_ORIGIN, VAL_ORIGIN, TEST_ORIGIN = map(
    pd.Timestamp, ["2017-06-27", "2017-07-13", "2017-07-30", "2017-08-15"]
)
LAGS = (16, 21, 28, 35, 42, 56, 364)
POLICIES = ("none", "inactive_90", "historical_max")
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
        Path("/kaggle/input/competitions") / COMP, Path("/kaggle/input") / COMP, ROOT / "data/raw"
    ]
    for path in candidates:
        if all((path / f"{name}.csv").is_file() for name in FILES):
            return path
    raise FileNotFoundError(f"Expected seven competition CSVs in {candidates}")


@dataclass
class Config:
    input_size: int = 56
    hidden_size: int = 96
    n_head: int = 4
    learning_rate: float = 0.001
    max_steps: int = 2000
    batch_size: int = 64
    windows_batch_size: int = 512
    seed: int = 42
    val_check_steps: int = 50
    patience: int = 6
    train_days: int | None = None
    accelerator: str = "auto"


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
    features["day_of_month"] = dates.day / 31
    for name, phase in [("week", dates.day_of_week / 7), ("year", (dates.day_of_year - 1) / 365.25)]:
        features[name + "_sin"] = np.sin(2 * np.pi * phase)
        features[name + "_cos"] = np.cos(2 * np.pi * phase)
    return features


@dataclass
class Fold:
    history: pd.DataFrame
    future: pd.DataFrame
    static: pd.DataFrame
    limits: pd.DataFrame


def make_fold(raw, origin, cfg):
    """Construct encoder and decoder inputs. No post-origin outcome enters this function's features."""
    stop = raw.dates.get_loc(origin) + 1
    first_fit = max(0, stop - cfg.train_days) if cfg.train_days else 0
    start = max(0, first_fit - 367)  # annual window reaches t-367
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
    history_parts, future_parts, limits = [], [], []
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
            add(f"sales_std_{w}", np.log1p(rolling.std(ddof=0)))
        annual = y.shift(361).rolling(7, min_periods=1)
        add("annual_mean", np.log1p(annual.mean()))
        add("annual_incomplete", annual.count().fillna(0) < 7)
        zeros = base.eq(0).where(base.notna())
        add("zero_ratio_28", zeros.rolling(28, min_periods=1).mean())
        add("inactive_90", base.rolling(90, min_periods=90).max().eq(0))
        frame = pd.DataFrame(columns)
        past_rows = frame.ds <= origin
        past_frame = frame.loc[past_rows].copy()
        target = y.loc[fit_days[0]:origin].to_numpy().T.flatten()
        require((target[np.isfinite(target)] >= 0).all() and not np.isinf(target).any(), "Invalid sales")
        past_frame["available_mask"] = np.isfinite(target).astype("float32")
        past_frame["y"] = np.log1p(np.nan_to_num(target)).astype("float32")
        history_parts.append(past_frame)
        future_parts.append(frame.loc[~past_rows])
        recent = history[-90:, ids]
        limits.append(pd.DataFrame({"unique_id": ids, "maximum": np.nanmax(history[:, ids], axis=0),
                                    "inactive": (len(recent) == 90) & (recent == 0).all(axis=0)}))
    return Fold(pd.concat(history_parts, ignore_index=True), pd.concat(future_parts, ignore_index=True),
                static_features(raw.pairs, raw.stores), pd.concat(limits, ignore_index=True))


def check_runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.models import TFT

    require(version("neuralforecast") == "3.4.0", "Install requirements-tft-v2.txt")
    for method, names in [(TFT, ["n_head", "futr_exog_list", "windows_batch_size", "scaler_type"]),
                          (NeuralForecast.fit, ["df", "static_df", "val_size"]),
                          (NeuralForecast.predict, ["futr_df"])]:
        require(set(names) <= set(inspect.signature(method).parameters), f"Incompatible API: {method}")
    return {"python": sys.version.split()[0], "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            **{p: version(p) for p in ("neuralforecast", "torch", "pytorch-lightning", "numpy", "pandas")}}


def fit_model(fold, cfg, steps, validation_labels=None):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import TFT

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tuning = validation_labels is not None
    model = TFT(
        h=H, input_size=cfg.input_size, hidden_size=cfg.hidden_size, n_head=cfg.n_head,
        futr_exog_list=list(fold.future.drop(columns=NF_KEYS)),
        stat_exog_list=list(fold.static.drop(columns="unique_id")),
        loss=MSE(), valid_loss=MSE(), scaler_type="identity", random_seed=cfg.seed,
        learning_rate=cfg.learning_rate, max_steps=steps, batch_size=cfg.batch_size,
        windows_batch_size=cfg.windows_batch_size, inference_windows_batch_size=64,
        valid_batch_size=64, val_check_steps=min(cfg.val_check_steps, steps),
        early_stop_patience_steps=cfg.patience if tuning else -1,
        num_sanity_val_steps=0, accelerator=cfg.accelerator, devices=1, deterministic=True,
        enable_progress_bar=False, enable_model_summary=False, logger=False,
        enable_checkpointing=False, dataloader_kwargs={"num_workers": 0}, alias="TFT",
    )
    train = fold.history
    if tuning:
        # Only the validation loss sees these labels. All decoder covariates were
        # already computed at STOP_ORIGIN and val_size removes these dates from training.
        tail = exact_join(fold.future, validation_labels, NF_KEYS)
        tail["y"] = np.log1p(tail.pop("actual")).astype("float32")
        tail["available_mask"] = np.float32(1)
        train = pd.concat([train, tail], ignore_index=True)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=train, static_df=fold.static, val_size=H if tuning else 0)
    return nf


def predict_raw(nf, fold):
    output = nf.predict(futr_df=fold.future)
    pred = exact_join(fold.future[NF_KEYS], output[NF_KEYS + ["TFT"]], NF_KEYS)
    values = pred.pop("TFT").to_numpy(dtype="float64")
    require(np.isfinite(values).all(), "Nonfinite TFT output")
    pred["sales"] = np.expm1(np.maximum(0, values))
    require(np.isfinite(pred.sales).all(), "Nonfinite inverse transform")
    return pred


def apply_policy(pred, limits, policy):
    out = pred.merge(limits, on="unique_id", how="left", validate="many_to_one")
    require(out[["maximum", "inactive"]].notna().all().all(), "Missing series history")
    if policy == "inactive_90":
        out.loc[out.inactive, "sales"] = 0
    elif policy == "historical_max":
        out["sales"] = np.minimum(out.sales, out.maximum)
    else:
        require(policy == "none", f"Unknown post-processing: {policy}")
    return out[NF_KEYS + ["sales"]]


def rmsle(pred, truth, expected_rows=ROWS):
    aligned = exact_join(pred, truth, NF_KEYS)
    values = aligned[["sales", "actual"]].to_numpy(dtype=np.float64)
    require(len(values) == expected_rows and np.isfinite(values).all() and (values >= 0).all(),
            "Invalid RMSLE inputs")
    errors = np.log1p(values[:, 0]) - np.log1p(values[:, 1])
    return float(np.sqrt(np.mean(np.square(errors))))


def select_steps(raw, cfg):
    fold = make_fold(raw, STOP_ORIGIN, cfg)
    nf = fit_model(fold, cfg, cfg.max_steps, raw.truth(STOP_ORIGIN))
    trajectory = [(int(step), float(loss)) for step, loss in nf.models[0].valid_trajectories]
    candidates = [(step, loss) for step, loss in trajectory if step > 0 and np.isfinite(loss)]
    require(candidates, "No finite internal validation checkpoint")
    best_step, _ = min(candidates, key=lambda pair: pair[1])
    return best_step, trajectory


def forecast(raw, origin, cfg, steps):
    gc.collect()
    fold = make_fold(raw, origin, cfg)
    nf = fit_model(fold, cfg, steps)
    return predict_raw(nf, fold), fold.limits


def export_frame(pred, raw, origin):
    out = pred.merge(raw.pairs, on="unique_id", validate="many_to_one", how="left")
    out = out.rename(columns={"ds": "date"})[KEYS + ["sales"]]
    require(len(out) == ROWS and not out.duplicated(KEYS).any() and out.notna().all().all()
            and np.isfinite(out.sales).all() and (out.sales >= 0).all(), "Invalid forecast panel")
    require(out.date.min() == origin + DAY and out.date.max() == origin + H * DAY
            and out.date.nunique() == H, "Incorrect forecast horizon")
    return out.sort_values(KEYS)


def run(raw, cfg, directory, runtime, smoke):
    names = ["pred_val_nghia_tft_v2.csv", "pred_test_nghia_tft_v2.csv", "submission.csv", "metrics.json"]
    directory.mkdir(parents=True, exist_ok=True)
    require(not any((directory / n).exists() for n in names), "Choose a fresh V2 output directory")
    print("Selecting training duration on June 28 - July 13", flush=True)
    steps, trajectory = select_steps(raw, cfg)
    cal, cal_limits = forecast(raw, CAL_ORIGIN, cfg, steps)
    labels = raw.truth(CAL_ORIGIN)
    scores = {p: rmsle(apply_policy(cal, cal_limits, p), labels) for p in POLICIES}
    selected = min(POLICIES, key=scores.get)
    print(f"Historical policy scores {scores}; selected {selected}, {steps} steps", flush=True)

    val, limits = forecast(raw, VAL_ORIGIN, cfg, steps)
    val = apply_policy(val, limits, selected)
    score = rmsle(val, raw.truth(VAL_ORIGIN))
    val_out = export_frame(val, raw, VAL_ORIGIN)
    print(f"Official-window global RMSLE {score:.8f} ({len(val_out)} rows)", flush=True)
    test, limits = forecast(raw, TEST_ORIGIN, cfg, steps)
    test = export_frame(apply_policy(test, limits, selected), raw, TEST_ORIGIN)
    by_id = exact_join(raw.test_keys, test, KEYS)[["id", "sales"]]
    test_out = exact_join(raw.sample, by_id, ["id"]).sort_values("id")
    metrics = {
        "run_type": "smoke" if smoke else "training", "model": "NeuralForecast TFT",
        "horizon": H, "loss": "MSE(log1p(sales))", "scaler_type": "identity",
        "config": asdict(cfg), "runtime": runtime, "selected_steps": steps,
        "forecast_origins": dict(zip(["early_stopping", "policy_selection", "validation", "test"],
                                     [str(d.date()) for d in (STOP_ORIGIN, CAL_ORIGIN, VAL_ORIGIN, TEST_ORIGIN)])),
        "internal_validation_mse": [{"step": s, "mse": v if np.isfinite(v) else None} for s, v in trajectory],
        "historical_policy_rmsle": scores, "selected_policy": selected,
        "validation_global_rmsle": score, "validation_rows": len(val_out), "test_rows": len(test_out),
    }
    for name, frame in zip(names, (val_out, test_out, test_out)):
        frame.to_csv(directory / name, index=False, mode="x")
    with (directory / names[-1]).open("x", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(f"Saved {directory.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Reduced CPU model, full competition output keys")
    parser.add_argument("--windows-batch-size", type=int, help="Override 512 windows for smaller GPUs")
    parser.add_argument("--accelerator", choices=["auto", "cpu", "gpu"])
    args = parser.parse_args()
    runtime = check_runtime()
    print(runtime, flush=True)
    if args.check_env:
        return
    cfg = Config()
    if args.smoke:
        cfg = Config(hidden_size=8, max_steps=1, windows_batch_size=8, val_check_steps=1,
                     train_days=80, accelerator="cpu")
    if args.windows_batch_size is not None:
        require(args.windows_batch_size > 0, "windows-batch-size must be positive")
        cfg.windows_batch_size = args.windows_batch_size
    if args.accelerator:
        cfg.accelerator = args.accelerator
    base = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else ROOT / "outputs"
    directory = args.output_dir or base / ("tft_v2_smoke" if args.smoke else "tft_v2")
    run(load_competition(data_path(args.data_dir)), cfg, directory, runtime, args.smoke)


if __name__ == "__main__":
    main()
