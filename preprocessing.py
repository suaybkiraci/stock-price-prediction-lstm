from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
import joblib
import os


df_garanti = pd.read_csv("garanti.csv")
df_turkiye = pd.read_csv("turkiye_data.csv")

if "Date" not in df_garanti.columns:
    raise ValueError("garanti.csv'de Date sütunu yok. Önce data.py çalıştırıp garanti.csv'i yeniden üret.")

df_garanti["Date"] = pd.to_datetime(df_garanti["Date"]).dt.normalize()
df_turkiye["Date"] = pd.to_datetime(df_turkiye["Date"]).dt.normalize()

df = df_garanti.merge(df_turkiye, on="Date", how="inner")
print(f"Merge sonrası satır: {len(df)} (Garanti: {len(df_garanti)}, Türkiye: {len(df_turkiye)})")

price_cols = ["Close", "High", "Low", "Open", "EMAF", "EMAM", "EMAS"]
for col in price_cols:
    df[f"log_{col}"] = np.log(df[col])

df["LogReturnNext"] = np.log(df["TargetNextClose"] / df["Close"])

stock_feature_cols = [f"log_{c}" for c in price_cols] + ["RSI", "MACD"]
macro_cols = [c for c in df_turkiye.columns if c != "Date"]

target_col = "LogReturnNext"
feature_cols = stock_feature_cols + macro_cols
data_set = df[feature_cols + [target_col]]

n_features = len(feature_cols)
backcandles = 10
train_rows = int(0.8 * len(df))
feat_train = data_set.iloc[:train_rows][feature_cols]
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(feat_train)
features_scaled = scaler.transform(data_set[feature_cols])

X = []
for i in range(n_features):
    X.append([])
    for j in range(backcandles, features_scaled.shape[0]):
        X[i].append(features_scaled[j - backcandles : j, i])

X = np.moveaxis(X, [0], [2])
yi = np.array(data_set[target_col].values[backcandles:], dtype=np.float64)
y = np.reshape(yi, (len(yi), 1))

joblib.dump(scaler, "scaler.pkl")

split = train_rows - backcandles
test_last_close = df["Close"].values[backcandles + split : backcandles + len(X)]

print(X.shape, y.shape)

# 4. TRAIN/TEST BÖL VE KAYDET
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

os.makedirs("data", exist_ok=True)
np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)
np.save("data/n_features.npy", np.array(n_features))
np.save("data/test_last_close.npy", test_last_close)

print(f"Feature sayısı: {n_features} (hisse: {len(stock_feature_cols)}, makro: {len(macro_cols)})")
print(f"Hedef: LogReturnNext. Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
