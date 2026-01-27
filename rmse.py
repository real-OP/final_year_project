import matplotlib.pyplot as plt

# ===============================
# RMSE values for each model
# ===============================
models = ["Random Forest", "Prophet", "ARIMA"]
rmse_values = [1.89, 2.82, 3.63]

# ===============================
# Plot
# ===============================
plt.figure(figsize=(7, 5))
bars = plt.bar(models, rmse_values)

plt.xlabel("Model")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.title("RMSE Comparison of Forecasting Models")

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()
