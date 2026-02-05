import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================================================
# 1. Load Dataset
# ======================================================
df = pd.read_csv("ghi_with_regressors.csv")

# Convert date column
df['ds'] = pd.to_datetime(df['ds'])

# ======================================================
# 2. Features and Target (ONLY VALID COLUMNS)
# ======================================================
df = df[['ds', 'temperature', 'humidity', 'y']].dropna()

X = df[['temperature', 'humidity']]
y = df['y']

# ======================================================
# 3. Train-Test Split (Time-Aware)
# ======================================================
train_size = int(len(df) * 0.8)

X_train = X.iloc[:train_size]
X_test  = X.iloc[train_size:]

y_train = y.iloc[:train_size]
y_test  = y.iloc[train_size:]

dates_test = df['ds'].iloc[train_size:]

# ======================================================
# 4. Train Random Forest Model
# ======================================================
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# ======================================================
# 5. Predict
# ======================================================
y_pred = rf_model.predict(X_test)

# ======================================================
# 6. Evaluation Metrics (MATCH PROPHET)
# ======================================================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Safe MAPE (avoids division by zero)
mape = np.mean(
    np.abs((y_test.values - y_pred) / np.clip(y_test.values, 1e-3, None))
) * 100

print("\n RANDOM FOREST PERFORMANCE")
print("----------------------------")
print(f"MAE   : {mae:.2f}")
print(f"MSE   : {mse:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"R²    : {r2:.3f}")
print(f"MAPE  : {mape:.2f}%")

# ======================================================
# 7. Plot: Actual vs Predicted GHI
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
# 8. Error Distribution Plot
# ======================================================
errors = y_test.values - y_pred

plt.figure(figsize=(8, 4))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Random Forest Prediction Error Distribution")
plt.tight_layout()
plt.show()
