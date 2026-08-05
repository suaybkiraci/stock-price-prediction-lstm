import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import pandas_ta as ta

data = yf.download("GARAN.IS", start="1987-01-01", end="2026-02-28")

# Tek sembol çekildiğinde sütunlar MultiIndex oluyor; düzleştir
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data["RSI"] = ta.rsi(data["Close"], length=15)
data["EMAF"] = ta.ema(data["Close"], length=20)
data["EMAM"] = ta.ema(data["Close"], length=100)
data["EMAS"] = ta.ema(data["Close"], length=150)
# ta.macd 3 sütun döner (çizgi, histogram, signal); sadece ana MACD çizgisini alıyoruz
macd_df = ta.macd(data["Close"], fast=12, slow=26, signal=9)
if macd_df is not None and isinstance(macd_df, pd.DataFrame):
    data["MACD"] = macd_df.iloc[:, 0]  # MACD_12_26_9 = ana çizgi
else:
    data["MACD"] = macd_df

data["Target"] = data["Close"] - data["Open"]
data["Target"]= data["Target"].shift(-1)

data["TargetClass"] = (data.Target > 0).astype(int)
data["TargetNextClose"] = data["Close"].shift(-1)

data.dropna(inplace=True)
data.reset_index(inplace=True)
data.drop(['Volume'], axis=1, inplace=True)  # Date bırakıldı (turkiye_data ile merge için)

data.to_csv("garanti.csv", index=False)