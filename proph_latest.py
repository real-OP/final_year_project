import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import requests

# ---------------- USER SETTINGS ----------------
csv_file = "ghi_with_regressors.csv"
LAT, LON = 18.52, 73.85  # Pune

# ----------------------------------------------------------
# STEP 1: Load Data
# ----------------------------------------------------------
df = pd.read_csv(csv_file)
df["ds"] = pd.to_datetime(df["ds"])

# ----------------------------------------------------------
# STEP 2: Fetch cloudcover from Open-Meteo
# ----------------------------------------------------------
start = df["ds"].min().strftime("%Y-%m-%d")
end = df["ds"].max().strftime("%Y-%m-%d")

url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={LAT}&longitude={LON}"
    f"&start_date={start}&end_date={end}"
    f"&daily=cloudcover_mean"
    f"&timezone=auto"
)

data = requests.get(url).json()

cloud_df = pd.DataFrame({
    "ds": pd.to_datetime(data["daily"]["time"]),
    "cloudcover": data["daily"]["cloudcover_mean"]
})

df = df.merge(cloud_df, on="ds", how="left")
df["cloudcover"] = df["cloudcover"].fillna(df["cloudcover"].mean())

df = df[["ds", "y", "cloudcover"]].dropna().reset_index(drop=True)

# ----------------------------------------------------------
# STEP 3: Walk-Forward Validation
# ----------------------------------------------------------
split_index = int(len(df) * 0.8)

history = df.iloc[:split_index].copy()
future_data = df.iloc[split_index:].copy()

predictions = []
actuals = []
dates = []

print("Starting Walk-Forward Forecasting...\n")

for i in range(len(future_data)):
    # Train model on available history
    model = Prophet(
        seasonality_mode="multiplicative",
        yearly_seasonality=10,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.2
    )
    model.add_regressor("cloudcover")
    model.fit(history)

    # Prepare next day input
    next_row = future_data.iloc[i:i+1][["ds", "cloudcover"]]

    forecast = model.predict(next_row)

    y_pred = forecast["yhat"].values[0]
    y_true = future_data.iloc[i]["y"]

    predictions.append(y_pred)
    actuals.append(y_true)
    dates.append(next_row["ds"].values[0])

    # Append actual row to history (simulate passing of time)
    history = pd.concat([history, future_data.iloc[i:i+1]], ignore_index=True)

print("\nWalk-Forward Prediction Complete!")

# ----------------------------------------------------------
# STEP 4: Metrics
# ----------------------------------------------------------
y_true = np.array(actuals)
y_pred = np.array(predictions)

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-3, None))) * 100

print("\nWALK-FORWARD PROPHET PERFORMANCE:")
print(f"MAE   : {mae:.2f}")
print(f"MSE   : {mse:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"R-sq    : {r2:.3f}")
print(f"MAPE  : {mape:.2f}%")

import matplotlib.pyplot as plt

# ----------------------------------------------------------
# STEP 5: Plot Actual vs Predicted
# ----------------------------------------------------------
plt.figure(figsize=(12, 6))

plt.plot(dates, actuals, label="Actual GHI", color="black")
plt.plot(dates, predictions, label="Prophet Prediction", color="blue")

plt.xlabel("Date")
plt.ylabel("GHI")
plt.title("Walk-Forward Prophet: Actual vs Predicted GHI")
plt.legend()
plt.tight_layout()
plt.show()
