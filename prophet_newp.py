import pandas as pd
from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import joblib

# ---- USER SETTINGS ----
csv_file = "ghi_with_regressors.csv"
model_file = "trained_prophet_model.pkl"

# ---- STEP 1: Load Data ----
print("Loading dataset...")
df = pd.read_csv(csv_file)
df["ds"] = pd.to_datetime(df["ds"])

# ---- STEP 2: Clean & Prepare ----
df = df[["ds", "y", "temperature", "humidity"]].dropna()

# Scale regressors (VERY important for Prophet)
scaler = StandardScaler()
df[["temperature", "humidity"]] = scaler.fit_transform(
    df[["temperature", "humidity"]]
)

# ---- STEP 3: Train-Test Split (80/20) ----
split_index = int(len(df) * 0.8)
train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

print(f"Training: {len(train_df)}, Testing: {len(test_df)}")

# ---- STEP 4: HIGHLY TUNED PROPHET ----
model = Prophet(
    growth="linear",
    changepoint_prior_scale=0.01,        # prevent overfitting
    seasonality_prior_scale=5.0,
    weekly_seasonality=False,
    yearly_seasonality=False,
    daily_seasonality=False,
    interval_width=0.8
)

# Custom DAILY seasonality (solar cycle)
model.add_seasonality(
    name="daily_solar",
    period=1,
    fourier_order=10
)

# Regressors
model.add_regressor("temperature", prior_scale=5.0)
model.add_regressor("humidity", prior_scale=5.0)

# ---- STEP 5: Train ----
print("Training tuned Prophet model...")
model.fit(train_df)

# ---- STEP 6: Predict ----
future = test_df[["ds", "temperature", "humidity"]]
forecast = model.predict(future)

# ---- STEP 7: Evaluation ----
y_true = test_df["y"].values
y_pred = forecast["yhat"].values

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

# Robust MAPE
mape = np.mean(
    np.abs((y_true - y_pred) / np.clip(y_true, 1e-3, None))
) * 100

print("\n PROPHET PERFORMANCE:")
print(f"MAE   : {mae:.2f}")
print(f"MSE   : {mse:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"R²    : {r2:.3f}")
print(f"MAPE  : {mape:.2f}%")

# ---- STEP 8: Plot ----
plt.figure(figsize=(10, 6))
plt.plot(test_df["ds"], y_true, label="Actual GHI", color="black")
plt.plot(test_df["ds"], y_pred, label="Prophet (Tuned)", color="green")
plt.fill_between(
    test_df["ds"],
    forecast["yhat_lower"],
    forecast["yhat_upper"],
    alpha=0.2
)
plt.title("Tuned Prophet – Solar Irradiance Forecast")
plt.xlabel("Date")
plt.ylabel("GHI")
plt.legend()
plt.tight_layout()
plt.show()

# ---- STEP 9: Save Model ----
joblib.dump(model, model_file)
print("Tuned Prophet model saved.")
