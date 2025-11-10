# prophet_train_validate.py

import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import numpy as np
import joblib

# ---- USER SETTINGS ----
csv_file = "ghi_with_regressors.csv"
model_file = "trained_prophet_model.pkl"

# ---- STEP 1: Load Data ----
print(" Loading dataset...")
df = pd.read_csv(csv_file)

# Check basic info
print(df.head())

# Ensure date column is datetime
df["ds"] = pd.to_datetime(df["ds"])

# ---- STEP 2: Prepare Data for Prophet ----
# Prophet requires 'ds' and 'y' columns
# We'll add regressors: temperature, humidity
prophet_df = df[["ds", "y", "temperature", "humidity"]].dropna()

# ---- STEP 3: Train-Test Split (80/20) ----
split_index = int(len(prophet_df) * 0.8)
train_df = prophet_df.iloc[:split_index]
test_df = prophet_df.iloc[split_index:]

print(f"Training on {len(train_df)} rows, testing on {len(test_df)} rows.")

# ---- STEP 4: Initialize Prophet Model ----
model = Prophet(
    daily_seasonality=True,
    yearly_seasonality=True,
    weekly_seasonality=True,
    changepoint_prior_scale=0.05
)

# Add external regressors
model.add_regressor("temperature")
model.add_regressor("humidity")

# ---- STEP 5: Train the Model ----
print(" Training Prophet model...")
model.fit(train_df)

# ---- STEP 6: Make Future DataFrame ----
# Prophet normally predicts future dates, but here we use test_df for validation
future = test_df[["ds", "temperature", "humidity"]]

# ---- STEP 7: Predict on Test Data ----
forecast = model.predict(future)

# ---- STEP 8: Evaluate Model ----
y_true = test_df["y"].values
y_pred = forecast["yhat"].values

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"\n📊 Model Performance:")
print(f"MAE  = {mae:.2f}")
print(f"RMSE = {rmse:.2f}")
print(f"Error = {rmse/np.mean(y_true)*100:.2f}% of mean GHI")

# ---- STEP 9: Plot Forecast vs Actual ----
plt.figure(figsize=(10, 6))
plt.plot(test_df["ds"], y_true, label="Actual GHI", color="black")
plt.plot(test_df["ds"], y_pred, label="Predicted GHI", color="orange")
plt.fill_between(test_df["ds"], forecast["yhat_lower"], forecast["yhat_upper"], color="orange", alpha=0.2)
plt.title("Prophet GHI Forecast vs Actual")
plt.xlabel("Date")
plt.ylabel("Global Horizontal Irradiance (GHI)")
plt.legend()
plt.tight_layout()
plt.show()

# ---- STEP 10: Save the Trained Model ----
joblib.dump(model, model_file)
print(f" Model saved to {model_file}")


#Once we add real LDR data (irradiance_proxy) as a live regressor, accuracy will improve further
# because that will represent local light intensity variations in real time.