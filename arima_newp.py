import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================================================
# 1. Load Dataset
# ======================================================
df = pd.read_csv("ghi_with_regressors.csv")

# Convert date column and set index
df['ds'] = pd.to_datetime(df['ds'])
df.set_index('ds', inplace=True)

# Target variable
y = df['y'].dropna()

# ======================================================
# 2. Train-Test Split (Time-Aware)
# ======================================================
train_size = int(len(y) * 0.8)
train = y.iloc[:train_size]
test  = y.iloc[train_size:]

# ======================================================
# 3. Train ARIMA Model
# ======================================================
# Baseline ARIMA (can be tuned later)
model = ARIMA(train, order=(5, 1, 0))
model_fit = model.fit()

# ======================================================
# 4. Forecast
# ======================================================
forecast = model_fit.forecast(steps=len(test))

# ======================================================
# 5. Evaluation Metrics (MATCH PROPHET & RF)
# ======================================================
mae = mean_absolute_error(test, forecast)
mse = mean_squared_error(test, forecast)
rmse = np.sqrt(mse)
r2 = r2_score(test, forecast)

# Safe MAPE
mape = np.mean(
    np.abs((test.values - forecast.values) / np.clip(test.values, 1e-3, None))
) * 100

print("\n ARIMA PERFORMANCE")
print("--------------------")
print(f"MAE   : {mae:.2f}")
print(f"MSE   : {mse:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"R²    : {r2:.3f}")
print(f"MAPE  : {mape:.2f}%")

# ======================================================
# 6. Plot: Actual vs Predicted GHI
# ======================================================
plt.figure(figsize=(10, 5))
plt.plot(train.index, train, label="Training Data", alpha=0.5)
plt.plot(test.index, test, label="Actual GHI", color="black")
plt.plot(test.index, forecast, label="ARIMA Prediction", linestyle="--")

plt.xlabel("Date")
plt.ylabel("GHI")
plt.title("ARIMA: Actual vs Predicted GHI")
plt.legend()
plt.tight_layout()
plt.show()

# ======================================================
# 7. Error Distribution Plot
# ======================================================
errors = test - forecast

plt.figure(figsize=(8, 4))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("ARIMA Prediction Error Distribution")
plt.tight_layout()
plt.show()
