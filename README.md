# GARAN.IS next-day return forecast with LSTM

An LSTM that predicts the next-day log return of Garanti BBVA (`GARAN.IS`) from technical
indicators and macro data (VIX, US 10Y yield, gold, USD/TRY, Turkish real interest rate).
The trained model is served by the [BlogSite](https://github.com/suaybkiraci/BlogSite) backend
on the `/predict` page.

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 1. Download prices + macro panel, build features | `data.py` | `data/frame.pkl` |
| 2. Scale, window, split train / val / test (70 / 15 / 15, chronological) | `preprocessing.py` | `data/*.npy`, `scaler.pkl`, `model_meta.json` |
| 3. Train (early stopping on the validation set) | `model.py` | `model.h5` |
| 4. Evaluate on the test period against baselines | `test.py` | `metrics.json`, `Figure_1.png` |

`features.py` defines every feature and is shared with the backend (copied there as
`app/ml_features.py`), so training and inference build identical inputs.

```bash
export fredapi=<your FRED API key>
python data.py && python preprocessing.py && python model.py && python test.py
```

To deploy, copy `model.h5`, `scaler.pkl` and `model_meta.json` to `BlogSite/backend/app/`
and `features.py` to `BlogSite/backend/app/ml_features.py`.

## Design notes

The first version predicted almost the same small negative return every day
(“tomorrow = today minus ~0.15%”). Three things caused it:

1. **Non-stationary inputs.** Log price levels, the USD/TRY level and MACD in lira were
   min-max scaled on data up to ~2021. As the lira weakened, live inputs reached 1.6–7× the
   training maximum, far outside anything the network had seen.
2. **Collapsed model.** The target (raw daily log return, about ±0.02) was so small that
   predicting a constant already minimised the loss; 30 of 32 ReLU units in the dense layer
   were dead and the output was essentially the bias.
3. **Leaky, flattering evaluation.** Early stopping watched the test set, and price-level
   R²/MAPE look excellent for any forecast close to yesterday’s price.

This version uses only stationary features (returns, distance to EMAs, RSI, MACD as a share
of price, macro changes), standardises the target, lags macro data by one trading day so it
is available at prediction time, keeps a separate validation set and reports metrics against
naive baselines.

## Results

See `metrics.json` for the latest run. On the 2023-07 → 2026-11 test period the model’s
predictions vary day to day (≈45% “up”), but it does **not** beat the naive baselines:
return RMSE is on par with “tomorrow = today”, direction accuracy is ~52% against ~50% for
always guessing the majority direction, and the correlation between predicted and actual
returns is about zero. That is the expected outcome for daily returns of a liquid stock;
treat the forecast as a demo, not a trading signal.
