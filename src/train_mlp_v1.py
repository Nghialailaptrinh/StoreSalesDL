from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH_SIZE = 4096
EPOCHS = 15
LR = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

KAGGLE_DATA = Path(
    "/kaggle/input/competitions/"
    "store-sales-time-series-forecasting"
)

DATA = (
    KAGGLE_DATA
    if KAGGLE_DATA.exists()
    else Path("data/raw")
)

OUTPUT = (
    Path("/kaggle/working")
    if Path("/kaggle/working").exists()
    else Path("outputs/predictions")
)

OUTPUT.mkdir(parents=True, exist_ok=True)

KEYS = ["date", "store_nbr", "family"]

print("Device:", DEVICE)
print("Data:", DATA)

train = pd.read_csv(
    DATA / "train.csv",
    parse_dates=["date"]
)

test = pd.read_csv(
    DATA / "test.csv",
    parse_dates=["date"]
)

families = sorted(test["family"].unique())
stores = sorted(test["store_nbr"].unique())

family_map = {v: i for i, v in enumerate(families)}
store_map = {v: i for i, v in enumerate(stores)}

pairs = pd.MultiIndex.from_product(
    [stores, families],
    names=["store_nbr", "family"]
)

assert len(pairs) == 1782

print("Train:", train.shape)
print("Test:", test.shape)

def build_features(history, future):
    cutoff = history["date"].max()

    assert future["date"].min() > cutoff
    assert "sales" not in future.columns

    calendar = pd.date_range(
        history["date"].min(),
        future["date"].max(),
        freq="D"
    )

    # Ma trận: ngày × (cửa hàng, nhóm hàng)
    wide = history.pivot(
        index="date",
        columns=["store_nbr", "family"],
        values="sales"
    ).reindex(
        index=calendar,
        columns=pairs
    ).astype("float32")

    # Chỉ bổ sung ngày thiếu trong lịch sử.
    # Không điền doanh số cho tương lai.
    historical_dates = calendar <= cutoff

    wide.loc[historical_dates] = (
        wide.loc[historical_dates].fillna(0)
    )

    fit_rows = history.loc[
        history["date"] >= "2015-01-01"
    ].copy()

    rows = pd.concat(
        [
            fit_rows.drop(columns="sales"),
            future
        ],
        ignore_index=True
    )

    date_index = calendar.get_indexer(
        rows["date"]
    )

    store_index = rows["store_nbr"].map(
        store_map
    ).to_numpy(dtype=np.int64)

    family_index = rows["family"].map(
        family_map
    ).to_numpy(dtype=np.int64)

    pair_index = (
        store_index * len(families)
        + family_index
    )

    def extract(matrix):
        return matrix.to_numpy()[
            date_index,
            pair_index
        ]

    features = {}

    # Lag theo ngày thực, không phải số dòng.
    for lag in [16, 21, 28, 35, 42, 56, 364]:
        value = extract(wide.shift(lag))

        features[f"lag_{lag}"] = np.nan_to_num(
            np.log1p(value),
            nan=0.0
        )

    base = wide.shift(16)

    # Rolling chỉ sử dụng lịch sử hợp lệ.
    for window in [7, 14, 28, 56]:
        value = extract(
            base.rolling(window).mean()
        )

        features[f"mean_{window}"] = (
            np.nan_to_num(
                np.log1p(value),
                nan=0.0
            )
        )

    value = extract(
        wide.shift(361).rolling(7).mean()
    )

    features["yearly_mean"] = np.nan_to_num(
        np.log1p(value),
        nan=0.0
    )

    # Tỷ lệ ngày không bán được hàng.
    zero_rate = (
        (base == 0)
        .astype("float32")
        .rolling(28)
        .mean()
    )

    features["zero_rate"] = np.nan_to_num(
        extract(zero_rate),
        nan=0.0
    )

    # Thông tin lịch và chương trình khuyến mãi.
    date = rows["date"].dt

    features["promo"] = np.log1p(
        rows["onpromotion"].fillna(0).to_numpy()
    )

    features["weekday_sin"] = np.sin(
        2 * np.pi * date.dayofweek / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * date.dayofweek / 7
    )

    features["year_sin"] = np.sin(
        2 * np.pi * date.dayofyear / 365.25
    )

    features["year_cos"] = np.cos(
        2 * np.pi * date.dayofyear / 365.25
    )

    features["day_of_month"] = date.day / 31.0

    features["weekend"] = (
        date.dayofweek >= 5
    ).astype("float32")

    features["payday"] = (
        date.day.isin([1, 2, 15, 16, 17])
        | date.is_month_end
    ).astype("float32")

    features["trend"] = (
        rows["date"] - pd.Timestamp("2013-01-01")
    ).dt.days / 365.25

    x = np.column_stack(
        list(features.values())
    ).astype("float32")

    n = len(fit_rows)

    # Chuẩn hóa chỉ bằng tập train.
    mean = x[:n].mean(axis=0)
    std = x[:n].std(axis=0)

    std = np.maximum(std, 1e-6)

    x = ((x - mean) / std).astype("float32")

    y = np.log1p(
        fit_rows["sales"].to_numpy(
            dtype=np.float32
        )
    )

    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    return (
        x[:n],
        store_index[:n],
        family_index[:n],
        y,
        x[n:],
        store_index[n:],
        family_index[n:]
    )
    
class SalesMLP(nn.Module):

    def __init__(self, num_features):
        super().__init__()

        self.store_embedding = nn.Embedding(
            len(stores), 16
        )

        self.family_embedding = nn.Embedding(
            len(families), 12
        )

        self.network = nn.Sequential(
            nn.Linear(num_features + 28, 256),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1),
            nn.Softplus()
        )

    def forward(self, x, store, family):

        store = self.store_embedding(store)
        family = self.family_embedding(family)

        x = torch.cat(
            [x, store, family],
            dim=1
        )

        return self.network(x).squeeze(-1)
    
def fit_predict(history, future):

    torch.manual_seed(SEED)

    (
        x_train,
        s_train,
        f_train,
        y_train,
        x_future,
        s_future,
        f_future
    ) = build_features(history, future)

    dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(s_train),
        torch.from_numpy(f_train),
        torch.from_numpy(y_train)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = SalesMLP(
        x_train.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    criterion = nn.MSELoss()

    print("Training samples:", len(dataset))

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for x, s, f, y in loader:

            x = x.to(DEVICE)
            s = s.to(DEVICE)
            f = f.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            pred = model(x, s, f)

            loss = criterion(pred, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(x)
            total_samples += len(x)

        scheduler.step()

        train_rmsle = np.sqrt(
            total_loss / total_samples
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS}"
            f" | Train RMSLE: {train_rmsle:.5f}"
        )

    model.eval()

    pred_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_future),
            torch.from_numpy(s_future),
            torch.from_numpy(f_future)
        ),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    predictions = []

    with torch.no_grad():

        for x, s, f in pred_loader:

            pred = model(
                x.to(DEVICE),
                s.to(DEVICE),
                f.to(DEVICE)
            )

            predictions.append(
                pred.cpu().numpy()
            )

    pred_log = np.concatenate(predictions)

    pred_sales = np.clip(
        np.expm1(pred_log.astype(np.float64)),
        0,
        None
    )

    assert np.isfinite(pred_sales).all()

    return pred_sales

def rmsle(y_true, y_pred):

    y_pred = np.clip(y_pred, 0, None)

    return np.sqrt(
        np.mean(
            (
                np.log1p(y_pred)
                - np.log1p(y_true)
            ) ** 2
        )
    )


def main():

    # =================================
    # 1. VALIDATION CHUNG CUA NHOM
    # =================================

    history = train[
        train["date"] <= "2017-07-30"
    ].copy()

    val = train[
        (train["date"] >= "2017-07-31")
        & (train["date"] <= "2017-08-15")
    ].copy()

    assert len(val) == 28512
    assert not val.duplicated(KEYS).any()

    pred_val = fit_predict(
        history,
        val.drop(columns="sales")
    )

    score = rmsle(
        val["sales"].to_numpy(),
        pred_val
    )

    print("=" * 50)
    print("VALIDATION RMSLE:", score)
    print("=" * 50)

    val_output = val[KEYS].copy()
    val_output["sales"] = pred_val

    val_output.to_csv(
        OUTPUT / "pred_val_nghia_mlp_v1.csv",
        index=False
    )

    # =================================
    # 2. TRAIN LAI TOAN BO DU LIEU
    # =================================

    full_history = train[
        train["date"] <= "2017-08-15"
    ].copy()

    pred_test = fit_predict(
        full_history,
        test.copy()
    )

    # =================================
    # 3. XUAT FILE SUBMISSION
    # =================================

    submission = test[["id"]].copy()
    submission["sales"] = pred_test

    submission = submission.sort_values("id")

    sample = pd.read_csv(
        DATA / "sample_submission.csv"
    )

    assert len(submission) == 28512
    assert submission["id"].is_unique
    assert set(submission["id"]) == set(sample["id"])
    assert submission["sales"].notna().all()
    assert (submission["sales"] >= 0).all()
    assert np.isfinite(submission["sales"]).all()

    submission.to_csv(
        OUTPUT / "pred_test_nghia_mlp_v1.csv",
        index=False
    )

    submission.to_csv(
        OUTPUT / "submission.csv",
        index=False
    )

    print("Export completed:", OUTPUT)


if __name__ == "__main__":
    main()