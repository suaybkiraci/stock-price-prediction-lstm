# Borsa - Stock Price Prediction with LSTM

This project is a stock price prediction pipeline built with Python and TensorFlow/Keras. It focuses on predicting the stock price of Garanti Bankası (`GARAN.IS`) by combining technical indicators with macro-economic data (such as inflation, exchange rates, and gold prices). The project uses a Long Short-Term Memory (LSTM) neural network to predict the logarithmic return of the next day's close price.

## Project Structure

The project consists of several Python scripts that should be executed sequentially:

1. **`data.py`**
   - Downloads historical stock data for `GARAN.IS` from Yahoo Finance.
   - Calculates technical indicators using `pandas_ta` (RSI, EMAs, MACD).
   - Generates the target variables.
   - Outputs: `garanti.csv`

2. **`main2.py`**
   - Fetches macro-economic data using the FRED API (Inflation, Interest Rate, USD/TRY, M2 Money Supply, VIX, US 10Y Treasury Yield).
   - Fetches Gold price data via Yahoo Finance.
   - Merges and processes these variables (calculating daily/weekly/monthly percentage changes, SMAs, etc.).
   - Outputs: `turkiye_data.csv`
   - *Note: Requires a FRED API key set as an environment variable (`fredapi`).*

3. **`preprocessing.py`**
   - Merges the stock data (`garanti.csv`) and the macro data (`turkiye_data.csv`).
   - Calculates the target variable: `LogReturnNext` (Logarithmic return of the next day's closing price).
   - Applies logarithmic transformations to price columns and scales features using `MinMaxScaler`.
   - Creates sequences (window size of 10 days) for the LSTM model.
   - Splits the data into training (80%) and testing (20%) sets.
   - Outputs: `.npy` files in the `data/` directory (`X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, etc.) and `scaler.pkl`.

4. **`model.py`**
   - Builds a Deep Learning model using Keras.
   - Architecture includes multiple LSTM layers with Dropout for regularization, followed by Dense layers.
   - Uses `Huber` loss and `Adam` optimizer.
   - Incorporates callbacks like `EarlyStopping` and `ReduceLROnPlateau`.
   - Outputs: Trained model saved as `model.h5`.

5. **`test.py`**
   - Loads the test data and the trained model (`model.h5`).
   - Makes predictions on the test set.
   - Converts the predicted logarithmic returns back into actual price predictions.
   - Calculates evaluation metrics: MSE, RMSE, MAE, R², and MAPE.
   - Plots the actual vs. predicted prices using Matplotlib.

## How to Run

1. **Set up the FRED API Key:**
   Make sure you have a `.env` file or environment variable named `fredapi` with your FRED API key.
   
2. **Fetch Data:**
   ```bash
   python data.py
   python main2.py
   ```

3. **Preprocess Data:**
   ```bash
   python preprocessing.py
   ```

4. **Train the Model:**
   ```bash
   python model.py
   ```

5. **Test and Evaluate:**
   ```bash
   python test.py
   ```

This will output the evaluation metrics and display a chart comparing the actual vs. predicted prices.
