# Store Sales TFT V2

The entry point is `src/train_tft_v2.py`. One global NeuralForecast TFT forecasts the next 16 daily sales values for each of 1,782 store–family pairs in a single forward pass per batch. Each forecast uses 56 days of observed targets and the covariates available for all 16 future dates.

## Run on Kaggle

Attach the Store Sales competition data. Add the V2 script and requirements file as a code dataset, enable a GPU and allow Internet access for package installation. In the example below, set `code` to the attached directory containing `src/` and `requirements-tft-v2.txt`.

```python
from pathlib import Path
import subprocess, sys

code = Path("/kaggle/input/store-sales-v2-code")
script = code / "src/train_tft_v2.py"
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(code / "requirements-tft-v2.txt")], check=True)
subprocess.run([sys.executable, str(script), "--check-env"], check=True)
subprocess.run([sys.executable, str(script), "--accelerator", "gpu"], check=True)
```

The runtime check prints the installed versions and CUDA status and checks the TFT, fit and predict signatures. Use a GPU runtime reporting `cuda: True`. The script detects both Kaggle competition mounts and writes to `/kaggle/working/tft_v2/`. If GPU memory is insufficient, append `"--windows-batch-size", "64"` to the training command. This changes the optimization batch and is recorded in the metrics. Each run requires fresh output filenames. Use `--output-dir` for another experiment.

V2 pins NeuralForecast 3.4.0. Its wheel requires Python 3.11+, torch 2.9.1+, PyTorch Lightning 2.6.6+ and pandas 2.3.3+. Pip resolves the remaining dependencies. Kaggle publishes its Python and GPU images separately. The live Kaggle GPU run remains unverified. [NeuralForecast release](https://pypi.org/project/neuralforecast/3.4.0/) · [Kaggle images](https://github.com/Kaggle/docker-python)

## Run on Windows

From the project root, use a separate Python 3.11+ environment for V2. The following commands use the project's existing interpreter to create it under the temporary directory.

```powershell
$v2env = Join-Path $env:TEMP 'storesales-tft340'
.\.venv\Scripts\python.exe -m venv $v2env
$v2python = Join-Path $v2env 'Scripts\python.exe'
& $v2python -m pip install -r requirements-tft-v2.txt
& $v2python src/train_tft_v2.py --check-env
& $v2python -m unittest discover -s tests -p test_tft_v2.py -v
& $v2python src/train_tft_v2.py --smoke
```

The default local input is `data/raw/`. A full run uses `& $v2python src/train_tft_v2.py` and writes to `outputs/tft_v2/`. Smoke runs use `outputs/tft_v2_smoke/`. Both take `--data-dir` and `--output-dir`.

## Validation and model selection

| Fit through | Forecast dates (2017, inclusive) | Purpose |
| --- | --- | --- |
| June 27 | June 28 – July 13 | Stop after six checks without improvement. Select the step with the lowest historical log-MSE. |
| July 13 | July 14 – July 29 | Refit for the selected step count. Score three policies against the same raw forecasts. |
| July 30 | July 31 – August 15 | Refit for the frozen step count, apply the frozen policy, then read labels for the official score. |
| August 15 | August 16 – August 31 | Refit on the extended history and apply the same policy to competition test forecasts. |

The initial configuration uses hidden size 96, four attention heads, learning rate 0.001, at most 2,000 optimizer steps, 64 series per batch, 512 sampled training windows and seed 42. The first fit checks historical validation every 50 steps. Its `val_size=16` removes the last 16 dates from optimization. The remaining fits start fresh with `val_size=0`. Training samples contiguous historical windows. All evaluation windows have fixed chronological boundaries.

Training minimizes MSE on `log1p(sales)` with identity scaling, so every observed log error has the same unit across series. Forecasts are transformed with `expm1(max(0, prediction))`. The official score is `sqrt(sum((log1p(pred) - log1p(actual))**2) / 28512)`, calculated once after a one-to-one join on series ID and date.

Policy selection compares the unmodified forecasts, zero for series with 90 consecutive observed zero days immediately before the forecast, and a cap equal to the series' observed historical maximum. Each candidate starts from the same unmodified forecast. Ties follow the order above. The selected rule is frozen, and its inputs are recomputed at each subsequent cutoff.

## Features and missing observations

Only the seven competition CSVs are read. Series membership comes from historical training keys through June 27. Store number, family, city, state, type and cluster receive distinct binary categorical codes. The static codebook uses only historical series and their supplied metadata. Continuous features use fixed transforms. No validation- or test-fitted scaler is needed.

| Inputs | Construction |
| --- | --- |
| Daily panel | Build a complete calendar for each series. Missing historical sales have target placeholder zero and `available_mask=0`, excluding them from loss. Observed zero sales remain valid targets. Compute lag statistics before filling unknown feature values. |
| Holidays | Apply national rows everywhere, regional rows by state and local rows by city. Ignore transferred-out dates. Observe Transfer, Holiday, Additional and Bridge on their actual dates. Events and compensating Work Days have separate flags. |
| Calendar and promotion | Weekly and annual sine/cosine, day of month and paydays on the 15th and month end. Use supplied family–store promotion count and trailing 7/28-day means on the log scale, plus a missing flag. Future promotions are supplied by the competition. |
| Oil and transactions | Forward-fill oil from earlier observations and shift 16 days. Include the lagged price, 7-day mean and missing flag. Store transactions use lag 16, its 28-day mean and a missing flag. |
| Sales history | Log-scaled lags at 16, 21, 28, 35, 42, 56 and 364 days, each with a missing flag. Compute trailing means and population standard deviations over 7/28/56 days of lag-16 sales. The annual window covers days 361–367 before the forecast date, with an incomplete-window flag. |
| Intermittency | Fraction of observed zeros in a 28-day lag-16 window and a 90-day all-zero indicator requiring 90 observed days. Rolling summaries ignore missing observations. Unavailable numeric features receive zero after feature construction. |

The four local reference notebooks informed store-specific holiday handling, promotion windows and annual seasonality. V2 feeds safe lag features to the TFT decoder and masks absent targets on the daily grid.

## Outputs and verification

| File in the run directory | Contents |
| --- | --- |
| `pred_val_nghia_tft_v2.csv` | `date,store_nbr,family,sales` |
| `pred_test_nghia_tft_v2.csv` | `id,sales` |
| `submission.csv` | The same test forecast, checked against sample submission IDs |
| `metrics.json` | Mode, actual runtime and configuration, four cutoffs, internal loss trajectory, selected steps, all three historical policy scores, selected policy, official-window RMSLE and row counts |

Each CSV must have 28,512 rows. The script checks key coverage, duplicates, the daily horizon and finite nonnegative predictions before export. Test IDs are recovered by joining date, store and family. V1 uses separate files and output locations.

The local CPU smoke run used all seven competition CSVs and all output keys with hidden size 8, eight sampled windows, 80 training days per series and one optimizer step per fit. Readback of its CSVs reproduced **3.75094569920444** on the official window. This measures the reduced pipeline only. The full-configuration validation score and Kaggle leaderboard score remain unmeasured.

Regression tests perturb every post-cutoff sale and transaction in a two-series fixture, retrain twice, and compare the actual TFT forward inputs and predictions at zero tolerance. They also test date alignment, holiday scope, missing dates, post-processing and keyed global RMSLE.

On the competition data, replacing all post-July-30 sales and transactions with a large constant left the full-history training frame, decoder frame, static inputs and post-processing statistics byte-identical. Two independent CPU smoke fits on the clean and modified data also produced identical TFT forward-input checksums and identical forecasts for all 28,512 official validation keys.
