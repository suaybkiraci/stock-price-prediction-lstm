"""
Feature engineering shared by training (this repo) and inference (BlogSite backend,
copied there as app/ml_features.py). Keep both copies identical.

Every feature is stationary: returns, ratios and bounded indicators instead of price
or exchange-rate levels. Level features (log price, USD/TRY, raw MACD in TRY) drift out
of the range the scaler saw during training as the lira loses value, which pushed the
old model's inputs far outside [0, 1].
"""

import numpy as np
import pandas as pd

TICKER = "GARAN.IS"
BACKCANDLES = 20

STOCK_FEATURES = [
    "ret_1d",          # log return today
    "ret_5d",          # log return over 5 days
    "ret_20d",         # log return over 20 days
    "vol_20d",         # 20-day std of daily log returns
    "range_hl",        # log(High / Low)
    "body_oc",         # log(Close / Open)
    "dist_ema20",      # Close / EMA20 - 1
    "dist_ema100",
    "dist_ema150",
    "rsi",             # RSI(15) / 100
    "macd_pct",        # MACD(12, 26) / Close
    "macd_hist_pct",   # (MACD - signal(9)) / Close
]

MACRO_FEATURES = [
    "vix_level",        # VIX / 100
    "vix_chg_5d",       # log change over 5 days
    "us10y_chg_5d",     # 5-day change in the US 10Y yield, percentage points
    "gold_ret_1d",
    "gold_ret_5d",
    "usdtry_ret_1d",
    "usdtry_ret_5d",
    "usdtry_ret_20d",
    "tr_real_rate",     # (TR policy rate - TR inflation) / 100
]

FEATURES = STOCK_FEATURES + MACRO_FEATURES
TARGET = "ret_next"  # log(Close[t+1] / Close[t])

# FRED series (fetched by the caller) and Yahoo tickers used for the macro panel
FRED_SERIES = {
    "vix": "VIXCLS",
    "us10y": "DGS10",
    "tr_rate": "INTDSRTRM193N",
    "tr_inflation": "FPCPITOTLZGTUR",
}
YF_MACRO = {"gold": "GC=F", "usdtry": "TRY=X"}


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi_wilder(close: pd.Series, length: int = 15) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(length)
    avg_gain = gain.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _daily_index(index) -> pd.DatetimeIndex:
    return pd.to_datetime(index).tz_localize(None).normalize()


def stock_features(ohlc: pd.DataFrame) -> pd.DataFrame:
    """OHLC frame (yfinance layout, DatetimeIndex) -> stock features + target, indexed by Date."""
    d = _flatten(ohlc)[["Open", "High", "Low", "Close"]].astype(float).copy()
    d.index = _daily_index(d.index)
    d = d[~d.index.duplicated(keep="last")]
    # Yahoo sometimes returns zero/flat placeholder rows; drop non-positive prices
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

    c = d["Close"]
    logc = np.log(c)
    out = pd.DataFrame(index=d.index)
    out["Close"] = c
    out["ret_1d"] = logc.diff()
    out["ret_5d"] = logc.diff(5)
    out["ret_20d"] = logc.diff(20)
    out["vol_20d"] = out["ret_1d"].rolling(20).std()
    out["range_hl"] = np.log(d["High"] / d["Low"])
    out["body_oc"] = np.log(c / d["Open"])
    out["dist_ema20"] = c / ema(c, 20) - 1
    out["dist_ema100"] = c / ema(c, 100) - 1
    out["dist_ema150"] = c / ema(c, 150) - 1
    out["rsi"] = rsi_wilder(c, 15) / 100.0
    macd = ema(c, 12) - ema(c, 26)
    out["macd_pct"] = macd / c
    out["macd_hist_pct"] = (macd - ema(macd, 9)) / c
    out[TARGET] = logc.shift(-1) - logc
    # EMA150 needs a warm-up period before it is meaningful
    return out.iloc[150:]


def macro_features(gold: pd.DataFrame, usdtry: pd.DataFrame, fred: dict) -> pd.DataFrame:
    """
    gold / usdtry: yfinance frames with a Close column.
    fred: {"vix": Series, "us10y": Series, "tr_rate": Series, "tr_inflation": Series}.
    Returns macro features indexed by calendar day (forward-filled), to be joined on stock dates.
    """
    g = _flatten(gold)["Close"].astype(float)
    g.index = _daily_index(g.index)
    u = _flatten(usdtry)["Close"].astype(float)
    u.index = _daily_index(u.index)
    g = g[~g.index.duplicated(keep="last")]
    u = u[~u.index.duplicated(keep="last")]
    u = u[u > 0]

    start = min(g.index.min(), u.index.min())
    end = max(g.index.max(), u.index.max(), *(s.index.max() for s in fred.values() if len(s)))
    days = pd.date_range(start, end, freq="D")

    def on_days(s: pd.Series) -> pd.Series:
        s = s.copy()
        s.index = _daily_index(s.index)
        s = s[~s.index.duplicated(keep="last")].dropna()
        return s.reindex(days, method="ffill")

    vix, us10y = on_days(fred["vix"]), on_days(fred["us10y"])
    tr_rate, tr_inf = on_days(fred["tr_rate"]), on_days(fred["tr_inflation"])

    # Changes are measured on trading days of each series, then spread to calendar days
    out = pd.DataFrame(index=days)
    out["vix_level"] = vix / 100.0
    out["vix_chg_5d"] = np.log(vix).diff(7)          # ~5 trading days
    out["us10y_chg_5d"] = us10y.diff(7)
    out["gold_ret_1d"] = on_days(np.log(g).diff())
    out["gold_ret_5d"] = on_days(np.log(g).diff(5))
    out["usdtry_ret_1d"] = on_days(np.log(u).diff())
    out["usdtry_ret_5d"] = on_days(np.log(u).diff(5))
    out["usdtry_ret_20d"] = on_days(np.log(u).diff(20))
    out["tr_real_rate"] = (tr_rate - tr_inf) / 100.0
    return out


def build_frame(stock: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Join stock and macro features on stock trading days; drop rows with missing features.
    The last row keeps a NaN target (tomorrow is unknown) so it can be used for inference."""
    df = stock.join(macro, how="left")
    # Lag macro data by one trading day: VIX/yields are published after the Istanbul close and
    # gold/USD-TRY settle later in the day, so at prediction time only yesterday's values are final.
    df[MACRO_FEATURES] = df[MACRO_FEATURES].ffill().shift(1)
    df = df.dropna(subset=FEATURES)
    df.index.name = "Date"
    return df


def make_windows(features: np.ndarray, backcandles: int = BACKCANDLES) -> np.ndarray:
    """Window ending at row t (inclusive) for every t >= backcandles - 1."""
    n = len(features)
    return np.stack([features[t - backcandles + 1 : t + 1] for t in range(backcandles - 1, n)])
