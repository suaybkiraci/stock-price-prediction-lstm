
# FPCPITOTLZGTUR - TURKEY INFLATION (YEARLY)
# INTDSRTRM193N - FAİZ (MONTHLY)
# CCUSMA02TRM618N - USD/TRY EXCHANGE RATE (MONTHLY)
# MYAGM2TRM189N - M2 MONEY SUPPLY (MONTHLY)
# VIXCLS - VIX INDEX (DAILY)
# DGS10 - 10 YEAR TREASURY YIELD (DAILY)

from fredapi import Fred
import yfinance as yf
import pandas as pd
import numpy as np
import os


fred = Fred(api_key=os.getenv("fredapi"))

start_date = "2000-01-01"
end_date = "2026-02-17"

print("FRED verileri çekiliyor...")

turkiye_enflasyon = fred.get_series("FPCPITOTLZGTUR", start_date, end_date)
exchange_rate = fred.get_series("CCUSMA02TRM618N", start_date, end_date)
interest_rate = fred.get_series("INTDSRTRM193N", start_date, end_date)
m2_money_supply = fred.get_series("MYAGM2TRM189N", start_date, end_date)
vix_index = fred.get_series("VIXCLS", start_date, end_date)
ten_year_treasury_yield = fred.get_series("DGS10", start_date, end_date)

print(f"  - Enflasyon: {len(turkiye_enflasyon)} satır (yıllık)")
print(f"  - Exchange Rate: {len(exchange_rate)} satır (aylık)")
print(f"  - Interest Rate: {len(interest_rate)} satır (aylık)")
print(f"  - M2 Money Supply: {len(m2_money_supply)} satır (aylık)")
print(f"  - VIX: {len(vix_index)} satır (günlük)")
print(f"  - 10Y Treasury: {len(ten_year_treasury_yield)} satır (günlük)")

print("\nAltın verisi çekiliyor...")
gold_data = yf.download("GC=F", start=start_date, end=end_date)
gold_data.columns = gold_data.columns.get_level_values(0)
gold_price = gold_data['Close']
print(f"  - Altın: {len(gold_price)} satır (günlük)")

print("\nVeriler birleştiriliyor...")

df = pd.DataFrame(index=gold_price.index)
df.index = pd.to_datetime(df.index).tz_localize(None)
df['gold_price'] = gold_price.values


vix_index.index = pd.to_datetime(vix_index.index).tz_localize(None)
df['vix_index'] = vix_index.reindex(df.index, method='ffill')

ten_year_treasury_yield.index = pd.to_datetime(ten_year_treasury_yield.index).tz_localize(None)
df['us_10y_yield'] = ten_year_treasury_yield.reindex(df.index, method='ffill')


exchange_rate.index = pd.to_datetime(exchange_rate.index).tz_localize(None)
df['usd_try'] = exchange_rate.reindex(df.index, method='ffill')

interest_rate.index = pd.to_datetime(interest_rate.index).tz_localize(None)
df['tr_interest_rate'] = interest_rate.reindex(df.index, method='ffill')

m2_money_supply.index = pd.to_datetime(m2_money_supply.index).tz_localize(None)
df['tr_m2_supply'] = m2_money_supply.reindex(df.index, method='ffill')

turkiye_enflasyon.index = pd.to_datetime(turkiye_enflasyon.index).tz_localize(None)
df['tr_inflation'] = turkiye_enflasyon.reindex(df.index, method='ffill')

df = df.ffill().bfill()

df['vix_change_1d'] = df['vix_index'].pct_change(1)
df['gold_change_1d'] = df['gold_price'].pct_change(1)
df['us_yield_change_1d'] = df['us_10y_yield'].pct_change(1)

df['vix_change_5d'] = df['vix_index'].pct_change(5)
df['gold_change_5d'] = df['gold_price'].pct_change(5)
df['us_yield_change_5d'] = df['us_10y_yield'].pct_change(5)

df['usd_try_change_20d'] = df['usd_try'].pct_change(20)
df['tr_interest_change_20d'] = df['tr_interest_rate'].pct_change(20)
df['tr_m2_growth_20d'] = df['tr_m2_supply'].pct_change(20)


df['tr_inflation_change_250d'] = df['tr_inflation'].pct_change(250)
df['gold_try'] = df['gold_price'] * df['usd_try']
df['gold_try_change_1d'] = df['gold_try'].pct_change(1)
df['tr_real_interest'] = df['tr_interest_rate'] - df['tr_inflation']

df['vix_high'] = (df['vix_index'] > 25).astype(int)
df['vix_extreme'] = (df['vix_index'] > 35).astype(int)

df['us_yield_high'] = (df['us_10y_yield'] > df['us_10y_yield'].rolling(60).mean()).astype(int)

df['vix_sma_20'] = df['vix_index'].rolling(20).mean()
df['vix_above_sma20'] = (df['vix_index'] > df['vix_sma_20']).astype(int)

df['gold_sma_20'] = df['gold_price'].rolling(20).mean()
df['gold_sma_50'] = df['gold_price'].rolling(50).mean()
df['gold_above_sma20'] = (df['gold_price'] > df['gold_sma_20']).astype(int)
df['gold_trend'] = (df['gold_sma_20'] > df['gold_sma_50']).astype(int)

df['usd_try_sma_20'] = df['usd_try'].rolling(20).mean()
df['usd_try_above_sma20'] = (df['usd_try'] > df['usd_try_sma_20']).astype(int)

columns_to_drop = [
    'gold_price',
    'vix_sma_20',
    'gold_sma_20', 'gold_sma_50',
    'usd_try_sma_20',
    'tr_m2_supply',
    'gold_try',
]
df.drop(columns=columns_to_drop, inplace=True)

df = df.iloc[250:]

df = df.dropna()
print(f"\n{'='*50}")
print(f"Toplam satır sayısı: {len(df)}")
print(f"Toplam feature sayısı: {len(df.columns)}")
print(f"Tarih aralığı: {df.index.min().date()} - {df.index.max().date()}")

print(f"\nKolonlar ({len(df.columns)} adet):")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2}. {col}")

print(f"\nNaN kontrolü:")
nan_counts = df.isna().sum()
if nan_counts.sum() == 0:
    print("  ✓ Hiç NaN yok!")
else:
    print(nan_counts[nan_counts > 0])

print("\nİlk 3 satır:")
print(df.head(3).T)  
print("\nSon 3 satır:")
print(df.tail(3).T)
df.to_csv("turkiye_data.csv", index=True, index_label="Date")
print(f"\n✓ turkiye_data.csv kaydedildi! ({len(df)} satır, {len(df.columns)} kolon)")



