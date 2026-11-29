"""Download GARAN.IS prices and the macro panel, build the feature frame -> data/frame.pkl"""

import os

import pandas as pd
import yfinance as yf
from fredapi import Fred

from features import FRED_SERIES, TICKER, YF_MACRO, build_frame, macro_features, stock_features

START = "2003-01-01"


def download(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data for {ticker}")
    return df


def main():
    api_key = os.getenv("fredapi")
    if not api_key:
        raise SystemExit("Set the FRED API key in the 'fredapi' environment variable.")
    fred = Fred(api_key=api_key)

    print(f"Downloading {TICKER}, gold and USD/TRY...")
    stock_raw = download(TICKER)
    gold = download(YF_MACRO["gold"])
    usdtry = download(YF_MACRO["usdtry"])

    print("Downloading FRED series...")
    fred_series = {name: fred.get_series(sid, START) for name, sid in FRED_SERIES.items()}

    frame = build_frame(stock_features(stock_raw), macro_features(gold, usdtry, fred_series))

    os.makedirs("data", exist_ok=True)
    frame.to_pickle("data/frame.pkl")
    print(f"Saved data/frame.pkl: {len(frame)} rows, {frame.index.min().date()} -> {frame.index.max().date()}")


if __name__ == "__main__":
    main()
