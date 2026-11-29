"""
Evaluate on the held-out test period against simple baselines.
A next-day price forecast always looks accurate (tomorrow's price is close to today's),
so the model is judged on returns and direction, compared with:
  - zero return  ("tomorrow = today")
  - train mean return
  - majority direction
"""

import json

import numpy as np
from keras.models import load_model

meta = json.load(open("model_meta.json"))
model = load_model("model.h5", compile=False)

X = np.load("data/X_test.npy")
ret = np.load("data/ret_test.npy")          # actual next-day log returns

pred_ret = model.predict(X, verbose=0).ravel() * meta["y_std"] + meta["y_mean"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mape(pred_r):
    return float(np.mean(np.abs(np.exp(pred_r) - np.exp(ret)) / np.exp(ret)) * 100)


up_share = float((ret > 0).mean())
nonzero = ret != 0
metrics = {
    "test_period": meta["test_period"],
    "n_test": int(len(ret)),
    "return_rmse": {
        "model": rmse(pred_ret, ret),
        "zero": rmse(np.zeros_like(ret), ret),
        "train_mean": rmse(np.full_like(ret, meta["y_mean"]), ret),
    },
    "price_mape_pct": {"model": mape(pred_ret), "zero": mape(np.zeros_like(ret))},
    "direction_accuracy_pct": {
        "model": float((np.sign(pred_ret[nonzero]) == np.sign(ret[nonzero])).mean() * 100),
        "always_majority": float(max(up_share, 1 - up_share) * 100),
    },
    "pred_up_share_pct": float((pred_ret > 0).mean() * 100),
    "pred_return_std": float(pred_ret.std()),
    "actual_return_std": float(ret.std()),
    "corr_pred_actual": float(np.corrcoef(pred_ret, ret)[0, 1]),
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))

try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))
    plt.plot(ret, label="actual return", linewidth=0.7)
    plt.plot(pred_ret, label="predicted return", linewidth=0.9)
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.title("Next-day log return: actual vs predicted (test period)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Figure_1.png", dpi=120)
    print("Saved Figure_1.png")
except ImportError:
    pass
