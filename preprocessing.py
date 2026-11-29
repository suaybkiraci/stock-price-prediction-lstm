"""Scale features, build sliding windows and split chronologically into train / val / test."""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from features import BACKCANDLES, FEATURES, TARGET, make_windows

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
CLIP = 5.0  # scaled features are clipped to +-5 std so outliers cannot saturate the LSTM


def main():
    frame = pd.read_pickle("data/frame.pkl")
    frame = frame.dropna(subset=[TARGET])  # last row has no "tomorrow" yet

    n = len(frame)
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    scaler = StandardScaler().fit(frame[FEATURES].iloc[:train_end])
    feats = np.clip(scaler.transform(frame[FEATURES]), -CLIP, CLIP).astype(np.float32)

    # Target: next-day log return, standardised with train statistics so the model is not
    # trained on +-0.02 numbers where predicting a constant already minimises the loss.
    y_raw = frame[TARGET].to_numpy()
    y_mean, y_std = float(y_raw[:train_end].mean()), float(y_raw[:train_end].std())
    y = ((y_raw - y_mean) / y_std).astype(np.float32)

    X = make_windows(feats, BACKCANDLES)          # window i ends at row i + BACKCANDLES - 1
    end_rows = np.arange(BACKCANDLES - 1, n)
    y = y[end_rows]

    split = {
        "train": end_rows < train_end,
        "val": (end_rows >= train_end) & (end_rows < val_end),
        "test": end_rows >= val_end,
    }

    os.makedirs("data", exist_ok=True)
    for name, mask in split.items():
        np.save(f"data/X_{name}.npy", X[mask])
        np.save(f"data/y_{name}.npy", y[mask])
        np.save(f"data/close_{name}.npy", frame["Close"].to_numpy()[end_rows[mask]])
        np.save(f"data/ret_{name}.npy", y_raw[end_rows[mask]])

    joblib.dump(scaler, "scaler.pkl")
    dates = frame.index
    meta = {
        "ticker": "GARAN.IS",
        "features": FEATURES,
        "backcandles": BACKCANDLES,
        "clip": CLIP,
        "y_mean": y_mean,
        "y_std": y_std,
        "train_period": [str(dates[0].date()), str(dates[train_end - 1].date())],
        "val_period": [str(dates[train_end].date()), str(dates[val_end - 1].date())],
        "test_period": [str(dates[val_end].date()), str(dates[-1].date())],
    }
    with open("model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    for name, mask in split.items():
        print(f"{name:5s}: {mask.sum():5d} windows")
    print(f"Features: {len(FEATURES)}, window: {BACKCANDLES} days, y mean {y_mean:.5f} std {y_std:.5f}")


if __name__ == "__main__":
    main()
