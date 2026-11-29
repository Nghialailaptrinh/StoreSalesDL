
# ============================================================
# STORE SALES DEEP LEARNING V4
# TFT Anchor + TFT Seasonal + Conservative Ensemble
# One-cell Kaggle execution
# ============================================================

import os
import sys
import json
import base64
import hashlib
import subprocess
import urllib.request
from pathlib import Path

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)

ENGINE = WORK / "v4_engine"
ENGINE.mkdir(exist_ok=True)

# ============================================================
# 1. AUTOMATIC DEPENDENCY INSTALLATION
# ============================================================

print("=" * 60)
print("STORE SALES DEEP LEARNING V4")
print("=" * 60)

probe = """
from importlib.metadata import version
import torch
import neuralforecast
from neuralforecast.models import TFT
assert version("neuralforecast") == "3.4.0"
"""

result = subprocess.run(
    [sys.executable, "-c", probe],
    capture_output=True
)

if result.returncode != 0:
    print("Installing NeuralForecast...")
    
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "neuralforecast==3.4.0"
        ],
        check=True
    )

subprocess.run(
    [sys.executable, "-c", probe],
    check=True
)

# ============================================================
# 2. LOAD EXACT PROVEN TFT V2 SOURCE
# ============================================================

BLOB_SHA = "8784de3afb7264fc2467eeee9cd0232bee50e09e"

URL = (
    "https://api.github.com/repos/"
    "Nghialailaptrinh/StoreSalesDL/git/blobs/"
    + BLOB_SHA
)

base_path = ENGINE / "tft_v2.py"


def git_blob_hash(content):
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content).hexdigest()


if (
    not base_path.exists()
    or git_blob_hash(base_path.read_bytes()) != BLOB_SHA
):
    print("Downloading verified TFT V2 source...")

    request = urllib.request.Request(
        URL,
        headers={
            "User-Agent": "StoreSalesDL-V4",
            "Accept": "application/vnd.github+json"
        }
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)

    source = base64.b64decode(payload["content"])

    assert git_blob_hash(source) == BLOB_SHA

    base_path.write_bytes(source)

print("TFT V2 source verified.")

# ============================================================
# 3. V4 TRAINING WORKER
# ============================================================

WORKER = r'''
import os
import gc
import json
import traceback
from pathlib import Path

os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG",
    ":4096:8"
)

import numpy as np
import pandas as pd
import torch

import tft_v2 as v2

# ============================================================
# CONFIGURATION
# ============================================================

H = 16
ROWS = 28512

OUTPUT = Path("/kaggle/working")
OUTPUT.mkdir(parents=True, exist_ok=True)

ANCHOR_WINDOWS = 512
SEASONAL_WINDOWS = 512

MAX_STEPS = 2000

# Require a measurable historical improvement
MIN_BLEND_GAIN = 0.002

BLEND_WEIGHTS = [0.0, 0.15, 0.30, 0.50]

STOP_ORIGIN = pd.Timestamp("2017-06-27")
CAL_ORIGIN = pd.Timestamp("2017-07-13")
VAL_ORIGIN = pd.Timestamp("2017-07-30")
TEST_ORIGIN = pd.Timestamp("2017-08-15")

NF_KEYS = ["unique_id", "ds"]

assert torch.cuda.is_available(), (
    "Please enable GPU in Kaggle Settings"
)

print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# MEMORY MANAGEMENT
# ============================================================

def clear_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# ADVANCED SEASONAL FEATURES
# ============================================================

def add_seasonal_features(raw, fold, origin):

    stop = raw.dates.get_loc(origin) + 1

    n_dates = stop + H
    n_series = len(raw.pairs)

    # Future sales are explicitly unknown.
    sales = np.full(
        (n_dates, n_series),
        np.nan,
        dtype=np.float32
    )

    sales[:stop] = raw.sales[:stop]

    wide = pd.DataFrame(sales)

    frames = [fold.history, fold.future]

    coordinates = []

    for frame in frames:

        dates = raw.dates.get_indexer(frame["ds"])

        uid = frame["unique_id"].to_numpy(
            dtype=np.int64
        )

        assert (dates >= 0).all()
        assert (dates < n_dates).all()

        coordinates.append((dates, uid))

    def add(name, matrix, group_codes=None):

        values = np.asarray(
            matrix,
            dtype=np.float32
        )

        assert not np.isinf(values).any()

        for frame, (dates, uid) in zip(
            frames,
            coordinates
        ):

            columns = (
                uid
                if group_codes is None
                else group_codes[uid]
            )

            selected = values[dates, columns]

            frame[name] = np.nan_to_num(
                selected,
                nan=0.0
            ).astype(np.float32)

    # --------------------------------------------------------
    # A. YEARLY SEASONALITY
    # --------------------------------------------------------

    for lag in [357, 371, 378]:

        add(
            f"seasonal_lag_{lag}",
            np.log1p(wide.shift(lag))
        )

    # Historical window around the corresponding
    # period of the previous year.

    annual_window = (
        wide.shift(354)
        .rolling(21, min_periods=7)
    )

    add(
        "seasonal_annual_mean21",
        np.log1p(annual_window.mean())
    )

    add(
        "seasonal_annual_peak21",
        np.log1p(annual_window.max())
    )

    del annual_window

    # --------------------------------------------------------
    # B. YEAR-OVER-YEAR GROWTH
    # --------------------------------------------------------

    current_level = (
        wide.shift(16)
        .rolling(28, min_periods=7)
        .mean()
    )

    last_year_level = (
        wide.shift(380)
        .rolling(28, min_periods=7)
        .mean()
    )

    growth = (
        np.log1p(current_level)
        - np.log1p(last_year_level)
    )

    add(
        "seasonal_yearly_growth",
        growth
    )

    del current_level
    del last_year_level
    del growth

    # --------------------------------------------------------
    # C. CROSS-SERIES AGGREGATION
    # --------------------------------------------------------

    def aggregate_by_group(group_labels):

        codes, labels = pd.factorize(
            group_labels,
            sort=True
        )

        aggregate = np.full(
            (n_dates, len(labels)),
            np.nan,
            dtype=np.float32
        )

        for group_id in range(len(labels)):

            group_sales = sales[
                :,
                codes == group_id
            ]

            valid_count = np.isfinite(
                group_sales
            ).sum(axis=1)

            total = np.nansum(
                group_sales,
                axis=1
            )

            total[valid_count == 0] = np.nan

            aggregate[:, group_id] = total

        return pd.DataFrame(aggregate), codes

    store_metadata = raw.stores.set_index(
        "store_nbr"
    )

    cluster = raw.pairs["store_nbr"].map(
        store_metadata["cluster"]
    )

    grouping = {
        "family": raw.pairs["family"],
        "store": raw.pairs["store_nbr"],
        "cluster_family": (
            cluster.astype(str)
            + "_"
            + raw.pairs["family"].astype(str)
        )
    }

    for group_name, group_labels in grouping.items():

        aggregate, codes = aggregate_by_group(
            group_labels
        )

        add(
            f"cross_{group_name}_lag21",
            np.log1p(aggregate.shift(21)),
            codes
        )

        add(
            f"cross_{group_name}_mean28",
            np.log1p(
                aggregate.shift(16)
                .rolling(28, min_periods=7)
                .mean()
            ),
            codes
        )

        add(
            f"cross_{group_name}_lag364",
            np.log1p(aggregate.shift(364)),
            codes
        )

        current = (
            aggregate.shift(16)
            .rolling(28, min_periods=7)
            .mean()
        )

        previous = (
            aggregate.shift(380)
            .rolling(28, min_periods=7)
            .mean()
        )

        add(
            f"cross_{group_name}_growth",
            np.log1p(current)
            - np.log1p(previous),
            codes
        )

        del aggregate, current, previous

    del sales, wide

    clear_memory()

    return fold


# ============================================================
# BUILD MODEL INPUT
# ============================================================

def make_fold(raw, origin, cfg, seasonal=False):

    fold = v2.make_fold(
        raw,
        origin,
        cfg
    )

    if seasonal:
        fold = add_seasonal_features(
            raw,
            fold,
            origin
        )

    print(
        "Cutoff:", origin.date(),
        "| Seasonal:", seasonal,
        "| Features:",
        len(fold.future.columns) - 2,
        flush=True
    )

    return fold


# ============================================================
# SELECT TRAINING STEPS
# ============================================================

def select_steps(raw, cfg, seasonal):

    fold = make_fold(
        raw,
        STOP_ORIGIN,
        cfg,
        seasonal
    )

    nf = v2.fit_model(
        fold,
        cfg,
        cfg.max_steps,
        raw.truth(STOP_ORIGIN)
    )

    trajectory = [
        (int(step), float(loss))
        for step, loss
        in nf.models[0].valid_trajectories
        if step > 0 and np.isfinite(loss)
    ]

    if not trajectory:
        raise RuntimeError(
            "No valid early-stopping trajectory"
        )

    best_step, best_loss = min(
        trajectory,
        key=lambda item: item[1]
    )

    print(
        "Selected steps:", best_step,
        "| Historical MSE:", best_loss,
        flush=True
    )

    del nf, fold
    clear_memory()

    return best_step


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def forecast(raw, cfg, origin, steps, seasonal):

    clear_memory()

    fold = make_fold(
        raw,
        origin,
        cfg,
        seasonal
    )

    nf = v2.fit_model(
        fold,
        cfg,
        steps
    )

    prediction = v2.predict_raw(
        nf,
        fold
    )

    limits = fold.limits.copy()

    del nf, fold
    clear_memory()

    return prediction, limits


# ============================================================
# POST-PROCESSING
# ============================================================

def choose_policy(raw, pred, limits):

    policies = [
        "none",
        "inactive_90",
        "historical_max"
    ]

    truth = raw.truth(CAL_ORIGIN)

    scores = {}

    for policy in policies:

        corrected = v2.apply_policy(
            pred,
            limits,
            policy
        )

        scores[policy] = v2.rmsle(
            corrected,
            truth
        )

    selected = min(
        policies,
        key=scores.get
    )

    print(
        "Historical policies:", scores,
        flush=True
    )

    print(
        "Selected policy:", selected,
        flush=True
    )

    return selected, scores


# ============================================================
# EXPORT PREDICTIONS
# ============================================================

def export_predictions(raw, name, val, test):

    val_out = v2.export_frame(
        val,
        raw,
        VAL_ORIGIN
    )

    test_out = v2.export_frame(
        test,
        raw,
        TEST_ORIGIN
    )

    test_out = v2.exact_join(
        raw.test_keys,
        test_out,
        ["date", "store_nbr", "family"]
    )[["id", "sales"]]

    test_out = v2.exact_join(
        raw.sample,
        test_out,
        ["id"]
    ).sort_values("id")

    assert len(val_out) == ROWS
    assert len(test_out) == ROWS

    assert not val_out.duplicated(
        ["date", "store_nbr", "family"]
    ).any()

    assert test_out["id"].is_unique

    for df in [val_out, test_out]:

        assert np.isfinite(df["sales"]).all()
        assert (df["sales"] >= 0).all()

    val_out.to_csv(
        OUTPUT / f"pred_val_nghia_{name}.csv",
        index=False
    )

    test_out.to_csv(
        OUTPUT / f"pred_test_nghia_{name}.csv",
        index=False
    )

    return test_out


# ============================================================
# MODEL PIPELINE
# ============================================================

def run_model(raw, name, seasonal, windows):

    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("=" * 60)

    cfg = v2.Config(
        input_size=56,
        hidden_size=96,
        n_head=4,
        learning_rate=0.001,
        max_steps=MAX_STEPS,
        batch_size=64,
        windows_batch_size=windows,
        seed=42,
        val_check_steps=50,
        patience=6,
        accelerator="gpu"
    )

    # Stage 1: historical early stopping
    steps = select_steps(
        raw,
        cfg,
        seasonal
    )

    # Stage 2: historical policy selection
    cal, cal_limits = forecast(
        raw,
        cfg,
        CAL_ORIGIN,
        steps,
        seasonal
    )

    policy, policy_scores = choose_policy(
        raw,
        cal,
        cal_limits
    )

    cal = v2.apply_policy(
        cal,
        cal_limits,
        policy
    )

    historical_score = v2.rmsle(
        cal,
        raw.truth(CAL_ORIGIN)
    )

    # Stage 3: official validation
    val, val_limits = forecast(
        raw,
        cfg,
        VAL_ORIGIN,
        steps,
        seasonal
    )

    val = v2.apply_policy(
        val,
        val_limits,
        policy
    )

    # Stage 4: final refit
    test, test_limits = forecast(
        raw,
        cfg,
        TEST_ORIGIN,
        steps,
        seasonal
    )

    test = v2.apply_policy(
        test,
        test_limits,
        policy
    )

    validation_score = v2.rmsle(
        val,
        raw.truth(VAL_ORIGIN)
    )

    submission = export_predictions(
        raw,
        name,
        val,
        test
    )

    print(
        name,
        "| Historical RMSLE:",
        historical_score,
        "| Official RMSLE:",
        validation_score,
        flush=True
    )

    return {
        "name": name,
        "steps": steps,
        "policy": policy,
        "policy_scores": policy_scores,
        "historical_score": historical_score,
        "validation_score": validation_score,
        "cal": cal,
        "val": val,
        "test": test,
        "submission": submission
    }


# ============================================================
# CONSERVATIVE LOG-SPACE ENSEMBLE
# ============================================================

def blend(anchor, seasonal, weight):

    joined = v2.exact_join(
        anchor.rename(
            columns={"sales": "anchor"}
        ),
        seasonal.rename(
            columns={"sales": "seasonal"}
        ),
        NF_KEYS
    )

    log_prediction = (
        (1.0 - weight)
        * np.log1p(joined["anchor"])
        + weight
        * np.log1p(joined["seasonal"])
    )

    result = joined[NF_KEYS].copy()

    result["sales"] = np.maximum(
        np.expm1(log_prediction),
        0
    )

    return result


def select_blend_weight(raw, anchor, seasonal):

    truth = raw.truth(CAL_ORIGIN)

    scores = {}

    for weight in BLEND_WEIGHTS:

        prediction = blend(
            anchor["cal"],
            seasonal["cal"],
            weight
        )

        scores[weight] = v2.rmsle(
            prediction,
            truth
        )

    best_weight = min(
        scores,
        key=scores.get
    )

    gain = scores[0.0] - scores[best_weight]

    if gain < MIN_BLEND_GAIN:
        best_weight = 0.0

    print(
        "Historical blend scores:",
        scores,
        flush=True
    )

    print(
        "Frozen seasonal weight:",
        best_weight,
        flush=True
    )

    return best_weight, scores


# ============================================================
# MAIN
# ============================================================

def main():

    raw = v2.load_competition(
        v2.data_path(None)
    )

    # --------------------------------------------------------
    # MODEL A: ORIGINAL TFT V2
    # --------------------------------------------------------

    anchor = run_model(
        raw,
        name="tft_anchor_v4",
        seasonal=False,
        windows=ANCHOR_WINDOWS
    )

    # Save a valid submission immediately.
    # It is retained if the optional model fails.

    anchor["submission"].to_csv(
        OUTPUT / "submission.csv",
        index=False
    )

    metrics = {
        "anchor": {
            "steps": anchor["steps"],
            "policy": anchor["policy"],
            "historical_rmsle":
                anchor["historical_score"],
            "validation_rmsle":
                anchor["validation_score"]
        },
        "seasonal": None,
        "final_validation_rmsle":
            anchor["validation_score"],
        "seasonal_weight": 0.0
    }

    anchor["submission"].to_csv(
        OUTPUT / "pred_test_nghia_deep_v4.csv",
        index=False
    )

    v2.export_frame(
        anchor["val"],
        raw,
        VAL_ORIGIN
    ).to_csv(
        OUTPUT / "pred_val_nghia_deep_v4.csv",
        index=False
    )

    # --------------------------------------------------------
    # MODEL B: ADVANCED TFT SEASONAL
    # --------------------------------------------------------

    try:

        seasonal = run_model(
            raw,
            name="tft_seasonal_v4",
            seasonal=True,
            windows=SEASONAL_WINDOWS
        )

        # Freeze ensemble weight on historical data.
        # Official validation is NOT used to fit weights.

        weight, historical_scores = (
            select_blend_weight(
                raw,
                anchor,
                seasonal
            )
        )

        val = blend(
            anchor["val"],
            seasonal["val"],
            weight
        )

        test = blend(
            anchor["test"],
            seasonal["test"],
            weight
        )

        final_score = v2.rmsle(
            val,
            raw.truth(VAL_ORIGIN)
        )

        submission = export_predictions(
            raw,
            "deep_v4",
            val,
            test
        )

        submission.to_csv(
            OUTPUT / "submission.csv",
            index=False
        )

        metrics.update({
            "seasonal": {
                "steps": seasonal["steps"],
                "policy": seasonal["policy"],
                "historical_rmsle":
                    seasonal["historical_score"],
                "validation_rmsle":
                    seasonal["validation_score"]
            },
            "seasonal_weight": weight,
            "blend_historical_scores":
                historical_scores,
            "final_validation_rmsle":
                final_score
        })

    except Exception as exc:

        traceback.print_exc()

        print(
            "Seasonal model failed. "
            "Keeping verified Anchor output.",
            flush=True
        )

        metrics["seasonal_error"] = (
            str(exc)
        )

        clear_memory()

    with open(
        OUTPUT / "metrics_v4.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    print(
        "Submission:",
        OUTPUT / "submission.csv"
    )


if __name__ == "__main__":
    main()
'''

# ============================================================
# 4. EXECUTE COMPLETE PIPELINE
# ============================================================

worker_path = ENGINE / "train_v4_worker.py"

worker_path.write_text(
    WORKER,
    encoding="utf-8"
)

environment = os.environ.copy()

environment.setdefault(
    "CUBLAS_WORKSPACE_CONFIG",
    ":4096:8"
)

with subprocess.Popen(
    [
        sys.executable,
        "-u",
        str(worker_path)
    ],
    env=environment,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    errors="replace"
) as process:

    for line in process.stdout:
        print(line, end="", flush=True)

    exit_code = process.wait()

    if exit_code != 0:
        raise RuntimeError(
            f"V4 exited with code {exit_code}"
        )

print("\nV4 EXECUTION COMPLETED")
