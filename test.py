from keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

model = load_model("model.h5")

X_test = np.load("data/X_test.npy")
y_test = np.load("data/y_test.npy")
test_last_close = np.load("data/test_last_close.npy").flatten()

predictions = model.predict(X_test, verbose=0)

log_return_pred = predictions.flatten()
log_return_actual = y_test.flatten()

pred_price = (test_last_close * np.exp(log_return_pred)).reshape(-1, 1)
actual_price = (test_last_close * np.exp(log_return_actual)).reshape(-1, 1)

mse = mean_squared_error(actual_price, pred_price)
rmse = np.sqrt(mse)
mae = mean_absolute_error(actual_price, pred_price)
r2 = r2_score(actual_price, pred_price)
mape = np.mean(np.abs((actual_price - pred_price) / actual_price)) * 100
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2: {r2:.4f}")
print(f"MAPE: {mape:.2f}%")

plt.figure(figsize=(12, 8))
plt.plot(actual_price, label="Actual", color="blue", linewidth=0.8)
plt.plot(pred_price, label="Predicted", color="red", linewidth=0.8)
plt.title("Actual vs Predicted (Price)")
plt.ylabel("Price")
plt.xlabel("Sample")
plt.legend()
plt.tight_layout()
plt.show()
