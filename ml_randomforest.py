import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ======================================================
# 1. Load Dataset
# ======================================================
df = pd.read_csv("ghi_with_regressors.csv")

# Convert date column
df['ds'] = pd.to_datetime(df['ds'])

# ------------------------------------------------------
# Features and Target
# ------------------------------------------------------
X = df[['temperature', 'humidity', 'irradiance_proxy']]
y = df['y']

# ======================================================
# 2. Train-Test Split (Time-Aware, NOT Random)
# ======================================================
train_size = int(len(df) * 0.8)

X_train = X.iloc[:train_size]
X_test  = X.iloc[train_size:]

y_train = y.iloc[:train_size]
y_test  = y.iloc[train_size:]

dates_test = df['ds'].iloc[train_size:]

# ======================================================
# 3. Train Random Forest Model
# ======================================================
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# ======================================================
# 4. Predict
# ======================================================
y_pred = rf_model.predict(X_test)

# ======================================================
# 5. Evaluation Metrics
# ======================================================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("RANDOM FOREST BASELINE RESULTS")
print("------------------------------")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")

# ======================================================
# 6. Plot: Actual vs Predicted GHI
# ======================================================
plt.figure(figsize=(10, 5))
plt.plot(dates_test, y_test.values, label="Actual GHI", color="black")
plt.plot(dates_test, y_pred, label="RF Prediction", linestyle="--")

plt.xlabel("Date")
plt.ylabel("GHI")
plt.title("Random Forest: Actual vs Predicted GHI")
plt.legend()
plt.tight_layout()
plt.show()

# ======================================================
# 7. Error Distribution Plot
# ======================================================
errors = y_test.values - y_pred

plt.figure(figsize=(8, 4))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Random Forest Prediction Error Distribution")
plt.tight_layout()
plt.show()
